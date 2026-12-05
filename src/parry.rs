//! Collision detection for radial heightmaps
//!
//! Implement [`Terrain`] for your heightmap, then create colliders using it with a [`Planet`]. A
//! query dispatcher that handles both planets and standard shapes can be constructed with
//! `PlanetDispatcher.chain(DefaultQueryDispatcher)`.

use std::sync::{Arc, Mutex};
use std::{alloc, ptr};

use glam::UVec2;
use hashbrown::hash_map;
use hashbrown::HashMap;
use lru_slab::LruSlab;
use parry3d_f64::{
    bounding_volume::{Aabb, BoundingSphere, BoundingVolume},
    mass_properties::MassProperties,
    math::{Matrix, Pose, Real, Vec2, Vector},
    query::{
        details::NormalConstraints, ClosestPoints, Contact, ContactManifold,
        ContactManifoldsWorkspace, DefaultQueryDispatcher, NonlinearRigidMotion,
        PersistentQueryDispatcher, PointProjection, PointQuery, QueryDispatcher, Ray, RayCast,
        RayIntersection, ShapeCastHit, ShapeCastOptions, ShapeCastStatus, ShapeDistance,
        ShapeIntersection, TypedWorkspaceData, Unsupported, WorkspaceData,
    },
    shape::{
        CompositeShape, FeatureId, Shape, ShapeType, SubShapeId, Triangle, TrianglePseudoNormals,
        TypedShape,
    },
    utils::PoseOpt,
};

use crate::cubemap::{Coords, Edge, Face};
use crate::triangulation::should_flip_quad;

/// Whether `triangle`'s axis-aligned bounding box overlaps `aabb`.
#[inline]
fn triangle_intersects_aabb(triangle: &Triangle, aabb: &Aabb) -> bool {
    let mins = triangle.a.min(triangle.b).min(triangle.c);
    let maxs = triangle.a.max(triangle.b).max(triangle.c);
    mins.x <= aabb.maxs.x
        && maxs.x >= aabb.mins.x
        && mins.y <= aabb.maxs.y
        && maxs.y >= aabb.mins.y
        && mins.z <= aabb.maxs.z
        && maxs.z >= aabb.mins.z
}

/// Return the `[enter, exit]` TOI interval where `ray` intersects `aabb` within `[0, max_toi]`.
#[inline]
fn ray_aabb_interval(ray: &Ray, aabb: &Aabb, max_toi: f64) -> Option<(f64, f64)> {
    let mut tmin = 0.0f64;
    let mut tmax = max_toi;
    for i in 0..3 {
        let o = ray.origin[i];
        let d = ray.dir[i];
        let min = aabb.mins[i];
        let max = aabb.maxs[i];
        if d == 0.0 {
            if o < min || o > max {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (min - o) * inv;
            let mut t1 = (max - o) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some((tmin, tmax))
}

/// Convert a `parry` vector to the nalgebra type consumed by the `cubemap` module
fn na3f32(v: Vector) -> na::Vector3<f32> {
    na::Vector3::new(v.x as f32, v.y as f32, v.z as f32)
}

/// Height data source for `Planet`
pub trait Terrain: Send + Sync + 'static {
    /// Generate a `resolution * resolution` grid of heights wrt. sea level
    fn sample(&self, coords: &Coords, out: &mut [f32]);
    /// Number of blocks of samples (chunks) along the edge of a cubemap face
    fn face_resolution(&self) -> u32;
    /// Number of samples along the edge of a single chunk. `sample` will be supplied buffers sized
    /// based for this. Must be at least 2.
    fn chunk_resolution(&self) -> u32;
    /// The maximum value that will ever be written by `sample`
    fn max_height(&self) -> f32;
    /// The minimum value that will ever be written by `sample`
    fn min_height(&self) -> f32;
}

/// Trivial `Terrain` impl
#[derive(Debug, Copy, Clone)]
pub struct FlatTerrain {
    face_resolution: u32,
    chunk_resolution: u32,
}

impl FlatTerrain {
    pub fn new(face_resolution: u32, chunk_resolution: u32) -> Self {
        Self {
            face_resolution,
            chunk_resolution,
        }
    }
}

impl Terrain for FlatTerrain {
    fn face_resolution(&self) -> u32 {
        self.face_resolution
    }

    fn chunk_resolution(&self) -> u32 {
        self.chunk_resolution
    }

    fn max_height(&self) -> f32 {
        0.0
    }
    fn min_height(&self) -> f32 {
        0.0
    }

    fn sample(&self, _: &Coords, out: &mut [f32]) {
        for x in out {
            *x = 0.0;
        }
    }
}

/// A fixed-resolution partially-resident radial heightmap
///
/// Generates height data on-demand via `Terrain`, preserving it in a fixed-size LRU cache.
pub struct Planet {
    terrain: Arc<dyn Terrain>,
    radius: f64,
    min_radius: f64,
    max_radius: f64,
    chunk_resolution: u32,
    // Future work: could preallocate an arena for height samples
    cache: Mutex<Cache>,
}

impl Planet {
    /// Construct a new collision shape for a radial heightmap defined by `terrain`
    ///
    /// `terrain` - source of height samples
    /// `cache_size` - maximum number of chunks of height data to keep in memory
    /// `radius` - distance from origin of points with height 0
    pub fn new(terrain: Arc<dyn Terrain>, cache_size: u32, radius: f64) -> Self {
        Self {
            chunk_resolution: terrain.chunk_resolution(),
            min_radius: radius + terrain.min_height() as f64,
            max_radius: radius + terrain.max_height() as f64,
            terrain,
            radius,
            cache: Mutex::new(Cache::new(cache_size)),
        }
    }

    fn max_radius(&self) -> f64 {
        self.max_radius
    }
    fn min_radius(&self) -> f64 {
        self.min_radius
    }

    fn get_chunk(&self, coords: &Coords) -> (u32, Arc<ChunkData>) {
        let recycled = {
            let mut cache = self.cache.lock().unwrap();
            if let Some(&slot) = cache.index.get(coords) {
                return (slot, cache.slots.get_mut(slot).clone());
            }
            cache.spare.take()
        };
        let mut data = recycled.unwrap_or_else(|| ChunkData::new_arc(self.chunk_resolution));
        Arc::get_mut(&mut data)
            .expect("unique chunk buffer")
            .populate(
                *coords,
                self.terrain.face_resolution(),
                self.chunk_resolution,
                self.radius,
                &*self.terrain,
            );
        let cache = &mut *self.cache.lock().unwrap();
        match cache.index.entry(*coords) {
            hash_map::Entry::Occupied(e) => {
                let slot = *e.get();
                if cache.spare.is_none() && Arc::get_mut(&mut data).is_some() {
                    cache.spare = Some(data);
                }
                (slot, cache.slots.get_mut(slot).clone())
            }
            hash_map::Entry::Vacant(e) => {
                let old = if cache.slots.len() == cache.slots.capacity() {
                    let lru = cache.slots.lru().unwrap();
                    let mut evicted = cache.slots.remove(lru);
                    let old_coords = evicted.header.coords;
                    if cache.spare.is_none() && Arc::get_mut(&mut evicted).is_some() {
                        cache.spare = Some(evicted);
                    }
                    Some(old_coords)
                } else {
                    None
                };
                let slot = cache.slots.insert(data.clone());
                e.insert(slot);
                if let Some(old) = old {
                    cache.index.remove(&old);
                }
                (slot, data)
            }
        }
    }

    /// Number of triangles in a single chunk, i.e. the stride between chunk slots in
    /// [`Self::subshape_id`].
    fn triangles_per_chunk(&self) -> u32 {
        2 * (self.chunk_resolution - 1).pow(2)
    }

    /// Identifier of a triangle's part of the shape.
    ///
    /// Unique among the triangles currently cached, though a triangle's ID changes if its chunk
    /// is evicted and reloaded into a different slot.
    fn subshape_id(&self, slot: u32, triangle: u32) -> SubShapeId {
        slot * self.triangles_per_chunk() + triangle
    }

    /// Applies the function `f` to all the triangles intersecting the given sphere. Exits early on
    /// `false` return.
    pub fn map_elements_in_local_sphere(
        &self,
        bounds: &BoundingSphere,
        aabb: &Aabb,
        mut f: impl FnMut(&Coords, u32, u32, &Triangle) -> bool,
    ) {
        self.map_elements_in_local_sphere_with_data(bounds, aabb, |data, slot, index, triangle| {
            f(&data.header.coords, slot, index, triangle)
        });
    }

    fn map_elements_in_local_sphere_with_data(
        &self,
        bounds: &BoundingSphere,
        aabb: &Aabb,
        mut f: impl FnMut(&ChunkData, u32, u32, &Triangle) -> bool,
    ) {
        let dir = bounds.center();
        let distance = dir.length();
        if self.max_radius() + bounds.radius() < distance
            || self.min_radius() - bounds.radius() > distance
        {
            return;
        }
        let face_res = self.terrain.face_resolution();
        let mut visit_chunk = |chunk_coords: Coords| -> bool {
            let (slot, data) = self.get_chunk(&chunk_coords);
            if self.radius + data.header.max as f64 + bounds.radius() < distance
                || self.radius + data.header.min as f64 - bounds.radius() > distance
            {
                // Short-circuit if `other` is way above or below this chunk
                return true;
            }
            let Some((lower, upper)) = data
                .header
                .patch
                .quad_range_within(aabb, self.chunk_resolution)
            else {
                return true;
            };
            data.map_triangles_in_range(lower, upper, self.chunk_resolution, |index, triangle| {
                if !triangle_intersects_aabb(&triangle, aabb) {
                    return true;
                }
                f(&data, slot, index, &triangle)
            })
        };
        // Iterate over each overlapping chunk
        if bounds.radius() >= distance {
            'outer: for face in Face::iter() {
                for y in 0..face_res {
                    for x in 0..face_res {
                        if !visit_chunk(Coords { x, y, face }) {
                            break 'outer;
                        }
                    }
                }
            }
        } else {
            for chunk_coords in Coords::neighborhood(
                face_res,
                na3f32(dir),
                (bounds.radius() / distance).asin() as f32,
            ) {
                if !visit_chunk(chunk_coords) {
                    break;
                }
            }
        }
    }

    /// Visit triangles along a linearly swept AABB corridor `(sweep_ray, half_extents)` over
    /// `[0, *max_toi]`, culling off-corridor chunks *before* loading them into the cache and
    /// tightening the per-chunk quad range to the chunk's `[enter, exit]` ray segment.
    ///
    /// `f` may tighten `*max_toi` when a closer hit is found and returns `false` to exit early.
    fn map_elements_along_sweep(
        &self,
        bounds: &BoundingSphere,
        sweep_ray: &Ray,
        half_extents: Vector,
        max_toi: &mut f64,
        mut f: impl FnMut(&ChunkData, u32, u32, &Triangle, &mut f64) -> bool,
    ) {
        let dir = bounds.center();
        let distance = dir.length();
        if self.max_radius() + bounds.radius() < distance
            || self.min_radius() - bounds.radius() > distance
        {
            return;
        }
        let face_res = self.terrain.face_resolution();
        let min_r = self.min_radius();
        let max_r = self.max_radius();
        let mut visit_chunk = |chunk_coords: Coords| -> bool {
            // Coarse pre-load cull: skip off-corridor chunks before locking the cache or sampling.
            let coarse = Patch::new(&chunk_coords, face_res).conservative_aabb(min_r, max_r);
            let coarse_expanded = Aabb::new(coarse.mins - half_extents, coarse.maxs + half_extents);
            if ray_aabb_interval(sweep_ray, &coarse_expanded, *max_toi).is_none() {
                return true;
            }

            let (slot, data) = self.get_chunk(&chunk_coords);
            // Exact post-load cull using the chunk's actual vertex AABB; also yields the tight
            // `[t_enter, t_exit]` sub-interval where the corridor overlaps this chunk.
            let exact_expanded = Aabb::new(
                data.header.aabb.mins - half_extents,
                data.header.aabb.maxs + half_extents,
            );
            let Some((t_enter, t_exit)) = ray_aabb_interval(sweep_ray, &exact_expanded, *max_toi)
            else {
                return true;
            };
            let p_enter = sweep_ray.point_at(t_enter);
            let p_exit = sweep_ray.point_at(t_exit);
            let chunk_sweep_aabb = Aabb::new(
                p_enter.min(p_exit) - half_extents,
                p_enter.max(p_exit) + half_extents,
            );
            let Some((lower, upper)) = data
                .header
                .patch
                .quad_range_within(&chunk_sweep_aabb, self.chunk_resolution)
            else {
                return true;
            };
            data.map_triangles_in_range(lower, upper, self.chunk_resolution, |index, triangle| {
                let tri_expanded = Aabb::new(
                    triangle.a.min(triangle.b).min(triangle.c) - half_extents,
                    triangle.a.max(triangle.b).max(triangle.c) + half_extents,
                );
                if ray_aabb_interval(sweep_ray, &tri_expanded, *max_toi).is_none() {
                    return true;
                }
                f(&data, slot, index, &triangle, max_toi)
            })
        };

        if bounds.radius() >= distance {
            'outer: for face in Face::iter() {
                for y in 0..face_res {
                    for x in 0..face_res {
                        if !visit_chunk(Coords { x, y, face }) {
                            break 'outer;
                        }
                    }
                }
            }
        } else {
            for chunk_coords in Coords::neighborhood(
                face_res,
                na3f32(dir),
                (bounds.radius() / distance).asin() as f32,
            ) {
                if !visit_chunk(chunk_coords) {
                    break;
                }
            }
        }
    }
}

impl Clone for Planet {
    fn clone(&self) -> Self {
        Self {
            terrain: self.terrain.clone(),
            cache: Mutex::new(self.cache.lock().unwrap().clone()),
            ..*self
        }
    }
}

impl RayCast for Planet {
    fn cast_local_ray_and_get_normal(
        &self,
        ray: &Ray,
        max_toi: Real,
        solid: bool,
    ) -> Option<RayIntersection> {
        // Find the chunk containing the ray origin
        let mut chunk = Coords::from_vector(self.terrain.face_resolution(), &na3f32(ray.origin));
        let mut ray = *ray;
        let mut elapsed_toi = 0.0;

        // Walk along the ray until we hit something
        loop {
            let remaining_toi = max_toi - elapsed_toi;
            if remaining_toi < 0.0 {
                return None;
            }
            let (slot, data) = self.get_chunk(&chunk);
            // Skip walking quads in this chunk if the ray segment stays strictly above the chunk's
            // maximum radius.
            let chunk_corners = [
                data.header.patch.a,
                data.header.patch.b,
                data.header.patch.c,
                data.header.patch.d,
            ];
            let chunk_exit = raycast_quad_edges(&ray, &chunk_corners, remaining_toi);
            let seg_end = chunk_exit.map_or(remaining_toi, |(_, toi)| toi);
            let dir_len_sq = ray.dir.length_squared();
            let t_closest = if dir_len_sq > 0.0 {
                (-ray.origin.dot(ray.dir) / dir_len_sq).clamp(0.0, seg_end)
            } else {
                0.0
            };
            let min_r_sq = (ray.origin + ray.dir * t_closest).length_squared();
            let chunk_max_r = self.radius + f64::from(data.header.max);
            if min_r_sq > chunk_max_r * chunk_max_r {
                match chunk_exit {
                    None => return None,
                    Some((edge, toi)) => {
                        chunk = chunk.neighbors(self.terrain.face_resolution())[edge];
                        ray.origin += ray.dir * toi;
                        elapsed_toi += toi;
                        continue;
                    }
                }
            }
            // FIXME: Rays can sometimes slip between bounding planes and the outer edge of a
            // quad. To avoid this, we should extend the quad to form a narrow skirt around the
            // chunk, or check neighboring chunks when very close to a boundary.

            let mut maybe_hit = None;
            let edge = walk_patch(
                self.chunk_resolution - 1,
                &data.header.patch,
                &ray,
                remaining_toi,
                |quad| {
                    let tris = data
                        .quad(self.chunk_resolution, quad.position.x, quad.position.y)
                        .triangles();
                    let Some((tri, mut hit)) = tris
                        .into_iter()
                        .enumerate()
                        .filter_map(|(i, t)| {
                            Some((
                                i,
                                t.cast_local_ray_and_get_normal(&ray, remaining_toi, solid)?,
                            ))
                        })
                        .min_by(|a, b| a.1.time_of_impact.total_cmp(&b.1.time_of_impact))
                    else {
                        return true;
                    };
                    let index = (quad.index(self.chunk_resolution) << 1) | tri as u32;
                    hit.time_of_impact += elapsed_toi;
                    hit.subshape = self.subshape_id(slot, index);
                    maybe_hit = Some(hit);
                    false
                },
            );

            if let Some(hit) = maybe_hit {
                return Some(hit);
            }

            match edge {
                None => return None,
                Some((edge, toi)) => {
                    chunk = chunk.neighbors(self.terrain.face_resolution())[edge];
                    ray.origin += ray.dir * toi;
                    elapsed_toi += toi;
                }
            }
        }
    }
}

/// `quad` is row-major vectors from the origin
fn raycast_quad_edges(ray: &Ray, [a, b, c, d]: &[Vector; 4], max_toi: f64) -> Option<(Edge, f64)> {
    let edges: [(Edge, [Vector; 2]); 4] = [
        (Edge::Nx, [*c, *a]),
        (Edge::Ny, [*a, *b]),
        (Edge::Px, [*b, *d]),
        (Edge::Py, [*d, *c]),
    ];

    let mut closest = None;
    for (edge, [v1, v2]) in edges {
        // Inward-facing edge plane through the origin (scale-invariant, no normalization needed)
        let normal = v1.cross(v2);
        let denom = normal.dot(ray.dir);
        // Eliminate planes behind the ray
        if denom >= 0.0 {
            continue;
        }
        let num = normal.dot(ray.origin);
        let hit = if num <= 0.0 { 0.0 } else { -num / denom };
        if hit <= max_toi {
            closest = Some(match closest {
                None => (edge, hit),
                Some((_, toi)) if hit < toi => (edge, hit),
                Some(x) => x,
            });
        }
    }
    closest
}

impl PointQuery for Planet {
    fn project_local_point(&self, pt: Vector, solid: bool) -> PointProjection {
        if solid && pt.length_squared() < self.min_radius() * self.min_radius() {
            return PointProjection::new(true, pt);
        }
        // TODO: Handle `solid` near the surface
        self.project_local_point_and_get_feature(pt).0
    }

    fn project_local_point_and_get_feature(&self, pt: Vector) -> (PointProjection, FeatureId) {
        let face_res = self.terrain.face_resolution();
        let quad_res = self.chunk_resolution - 1;
        let seed_dir = if pt == Vector::ZERO { Vector::X } else { pt };
        let seed_coords = Coords::from_vector(face_res, &na3f32(seed_dir));
        let (seed_slot, seed_data) = self.get_chunk(&seed_coords);

        // Seed an upper bound from the single quad directly beneath `pt`.
        let uv = seed_data.header.patch.project(&seed_dir);
        let seed_quad = UVec2::new(
            ((uv.x * f64::from(quad_res)) as u32).min(quad_res - 1),
            ((uv.y * f64::from(quad_res)) as u32).min(quad_res - 1),
        );

        let mut best_slot = seed_slot;
        let mut best_idx = 0u32;
        let mut best_proj = PointProjection::new(false, Vector::ZERO);
        let mut best_feature = FeatureId::Unknown;
        let mut best_d2 = f64::INFINITY;
        seed_data.map_triangles_in_range(
            seed_quad,
            seed_quad,
            self.chunk_resolution,
            |idx, tri| {
                let (proj, feature) = tri.project_local_point_and_get_feature(pt);
                let d2 = proj.point.distance_squared(pt);
                if d2 < best_d2 {
                    best_idx = idx;
                    best_proj = proj;
                    best_feature = feature;
                    best_d2 = d2;
                }
                true
            },
        );
        if best_d2 == 0.0 {
            best_proj.subshape = self.subshape_id(best_slot, best_idx);
            return (best_proj, best_feature);
        }

        // Any closer triangle anywhere on the planet must intersect the sphere of radius `best_d`
        // around `pt`. Tighten both `best_d` and `search_aabb` as closer hits are found.
        let mut best_d = best_d2.sqrt();
        let mut search_aabb = Aabb::from_half_extents(pt, Vector::splat(best_d));
        let distance = pt.length();
        let cone_theta = if best_d >= distance {
            None
        } else {
            // Tighten the cone half-angle using the sphere–sphere cap intersection against
            // `max_radius()` when `pt` is high above the surface.
            let max_r = self.max_radius();
            let d2_minus_b2 = distance * distance - best_d2;
            Some(if d2_minus_b2 > max_r * max_r {
                let cos_theta =
                    ((d2_minus_b2 + max_r * max_r) / (2.0 * distance * max_r)).clamp(-1.0, 1.0);
                cos_theta.acos() as f32
            } else {
                (best_d / distance).asin() as f32
            })
        };

        let mut visit_chunk = |chunk_coords: Coords| {
            let (slot, owned_data);
            let data: &ChunkData = if chunk_coords == seed_coords {
                slot = seed_slot;
                &seed_data
            } else {
                let (s, d) = self.get_chunk(&chunk_coords);
                slot = s;
                owned_data = d;
                &owned_data
            };
            if self.radius + f64::from(data.header.max) + best_d < distance
                || self.radius + f64::from(data.header.min) - best_d > distance
            {
                return;
            }
            let Some((lower, upper)) = data
                .header
                .patch
                .quad_range_within(&search_aabb, self.chunk_resolution)
            else {
                return;
            };
            if chunk_coords == seed_coords && lower == seed_quad && upper == seed_quad {
                return;
            }
            data.map_triangles_in_range(lower, upper, self.chunk_resolution, |idx, tri| {
                if !triangle_intersects_aabb(&tri, &search_aabb) {
                    return true;
                }
                let (proj, feature) = tri.project_local_point_and_get_feature(pt);
                let d2 = proj.point.distance_squared(pt);
                if d2 < best_d2 {
                    best_slot = slot;
                    best_idx = idx;
                    best_proj = proj;
                    best_feature = feature;
                    best_d2 = d2;
                    best_d = d2.sqrt();
                    search_aabb = Aabb::from_half_extents(pt, Vector::splat(best_d));
                    if best_d2 == 0.0 {
                        return false;
                    }
                }
                true
            });
        };

        match cone_theta {
            None => {
                for face in Face::iter() {
                    for y in 0..face_res {
                        for x in 0..face_res {
                            visit_chunk(Coords { x, y, face });
                        }
                    }
                }
            }
            Some(theta) => {
                for chunk_coords in Coords::neighborhood(face_res, na3f32(pt), theta) {
                    visit_chunk(chunk_coords);
                }
            }
        }

        best_proj.subshape = self.subshape_id(best_slot, best_idx);
        (best_proj, best_feature)
    }
}

impl Shape for Planet {
    fn compute_local_aabb(&self) -> Aabb {
        Aabb::from_half_extents(Vector::ZERO, Vector::splat(self.max_radius()))
    }

    fn compute_local_bounding_sphere(&self) -> BoundingSphere {
        BoundingSphere::new(Vector::ZERO, self.max_radius())
    }

    fn mass_properties(&self, density: Real) -> MassProperties {
        parry3d_f64::shape::Ball {
            radius: self.radius,
        }
        .mass_properties(density)
    }

    fn shape_type(&self) -> ShapeType {
        ShapeType::Custom
    }

    fn as_typed_shape(&self) -> TypedShape<'_> {
        TypedShape::Custom(self)
    }

    fn ccd_thickness(&self) -> Real {
        0.0
    }

    fn ccd_angular_thickness(&self) -> Real {
        0.0
    }

    fn clone_dyn(&self) -> Box<dyn Shape> {
        Box::new(self.clone())
    }

    fn scale_dyn(&self, _scale: Vector, _num_subdivisions: u32) -> Option<Box<dyn Shape>> {
        // Non-uniform scale not supported
        None
    }
}

struct Cache {
    slots: LruSlab<Arc<ChunkData>>,
    index: HashMap<Coords, u32>,
    spare: Option<Arc<ChunkData>>,
}

impl Clone for Cache {
    fn clone(&self) -> Self {
        Self {
            slots: self.slots.clone(),
            index: self.index.clone(),
            spare: None,
        }
    }
}

impl Cache {
    pub fn new(capacity: u32) -> Self {
        Self {
            slots: LruSlab::with_capacity(capacity),
            index: HashMap::with_capacity(capacity as usize),
            spare: None,
        }
    }
}

#[derive(Debug)]
#[repr(C)]
struct ChunkHeader {
    patch: Patch,
    aabb: Aabb,
    coords: Coords,
    min: f32,
    max: f32,
    flip_bits: Box<[u64]>,
}

#[derive(Debug)]
#[repr(C)]
struct ChunkData {
    header: ChunkHeader,
    vertices: [Vector],
}

impl ChunkData {
    fn new_arc(chunk_resolution: u32) -> Arc<Self> {
        let vertex_count = (chunk_resolution as usize) * (chunk_resolution as usize);
        let quad_count = ((chunk_resolution - 1) as usize).pow(2);
        let (layout, vertices_offset) = alloc::Layout::new::<ChunkHeader>()
            .extend(alloc::Layout::array::<Vector>(vertex_count).unwrap())
            .unwrap();
        let layout = layout.pad_to_align();
        let boxed = unsafe {
            let mem = alloc::alloc(layout);
            if mem.is_null() {
                alloc::handle_alloc_error(layout);
            }
            mem.cast::<ChunkHeader>().write(ChunkHeader {
                patch: Patch {
                    a: Vector::ZERO,
                    b: Vector::ZERO,
                    c: Vector::ZERO,
                    d: Vector::ZERO,
                },
                aabb: Aabb::new_invalid(),
                coords: Coords {
                    x: 0,
                    y: 0,
                    face: Face::Px,
                },
                min: 0.0,
                max: 0.0,
                flip_bits: vec![0; quad_count.div_ceil(64)].into_boxed_slice(),
            });
            let verts = mem.add(vertices_offset).cast::<Vector>();
            for i in 0..vertex_count {
                verts.add(i).write(Vector::ZERO);
            }
            let ptr = ptr::slice_from_raw_parts_mut(mem, vertex_count) as *mut Self;
            let boxed = Box::from_raw(ptr);
            debug_assert_eq!(alloc::Layout::for_value(&*boxed), layout);
            boxed
        };
        Arc::from(boxed)
    }

    #[inline]
    fn quad_flipped(&self, quad_idx: u32) -> bool {
        let i = quad_idx as usize;
        (self.header.flip_bits[i >> 6] >> (i & 63)) & 1 != 0
    }

    fn populate(
        &mut self,
        coords: Coords,
        face_resolution: u32,
        chunk_resolution: u32,
        radius: f64,
        terrain: &dyn Terrain,
    ) {
        let vertex_count = (chunk_resolution as usize) * (chunk_resolution as usize);
        const STACK_SAMPLES: usize = 33 * 33;
        let mut stack_samples = [0.0f32; STACK_SAMPLES];
        let mut heap_samples;
        let samples: &mut [f32] = if vertex_count <= STACK_SAMPLES {
            &mut stack_samples[..vertex_count]
        } else {
            heap_samples = vec![0.0f32; vertex_count];
            &mut heap_samples
        };

        terrain.sample(&coords, samples);
        let mut iter = samples.iter().copied();
        let first = iter.next().expect("empty sample array");
        let mut min = first;
        let mut max = first;
        for sample in iter {
            if sample < min {
                min = sample;
            } else if sample > max {
                max = sample;
            }
        }

        let patch = Patch::new(&coords, face_resolution);
        let quad_res = chunk_resolution - 1;
        let inv_quad_res = 1.0 / f64::from(quad_res);
        let mut aabb_mins = Vector::splat(f64::INFINITY);
        let mut aabb_maxs = Vector::splat(f64::NEG_INFINITY);
        for y in 0..chunk_resolution {
            let py = f64::from(y) * inv_quad_res;
            let row = (y * chunk_resolution) as usize;
            for x in 0..chunk_resolution {
                let dir = patch.get(&Vec2::new(f64::from(x) * inv_quad_res, py));
                let displacement = samples[row + x as usize];
                let v = dir.normalize() * (radius + f64::from(displacement));
                aabb_mins = aabb_mins.min(v);
                aabb_maxs = aabb_maxs.max(v);
                self.vertices[row + x as usize] = v;
            }
        }

        let bits = &mut *self.header.flip_bits;
        bits.fill(0);
        for y in 0..quad_res {
            let quad_row = y * quad_res;
            for x in 0..quad_res {
                if should_flip_quad(samples, chunk_resolution, x, y) {
                    let i = (quad_row + x) as usize;
                    bits[i >> 6] |= 1u64 << (i & 63);
                }
            }
        }

        self.header.patch = patch;
        self.header.aabb = Aabb::new(aabb_mins, aabb_maxs);
        self.header.coords = coords;
        self.header.min = min;
        self.header.max = max;
    }

    #[inline]
    fn quad(&self, chunk_resolution: u32, x: u32, y: u32) -> DisplacedQuad {
        let row0 = (y * chunk_resolution + x) as usize;
        let row1 = row0 + chunk_resolution as usize;
        let quad_idx = y * (chunk_resolution - 1) + x;
        DisplacedQuad {
            corners: [
                self.vertices[row0],
                self.vertices[row0 + 1],
                self.vertices[row1],
                self.vertices[row1 + 1],
            ],
            flip: self.quad_flipped(quad_idx),
        }
    }

    /// Invoke `f` on every triangle in the inclusive quad range `[lower, upper]`.
    ///
    /// Returns `false` if `f` requested early exit.
    fn map_triangles_in_range(
        &self,
        lower: UVec2,
        upper: UVec2,
        chunk_resolution: u32,
        mut f: impl FnMut(u32, Triangle) -> bool,
    ) -> bool {
        let quad_res = chunk_resolution - 1;
        for y in lower.y..=upper.y {
            let base_row = y * quad_res;
            for x in lower.x..=upper.x {
                let quad = self.quad(chunk_resolution, x, y);
                let base_idx = (base_row + x) << 1;
                for (i, tri) in quad.triangles().into_iter().enumerate() {
                    if !f(base_idx | i as u32, tri) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// A [`PersistentQueryDispatcher`] that handles `Planet` shapes
pub struct PlanetDispatcher;

// TODO: Fill these in
impl QueryDispatcher for PlanetDispatcher {
    fn intersection_test(
        &self,
        pos12: &Pose,
        g1: &dyn Shape,
        g2: &dyn Shape,
    ) -> Result<ShapeIntersection, Unsupported> {
        if let Some(p1) = g1.as_shape::<Planet>() {
            return Ok(intersects(pos12, p1, g2));
        }
        if let Some(p2) = g2.as_shape::<Planet>() {
            return Ok(intersects(&pos12.inverse(), p2, g1).swapped());
        }
        Err(Unsupported)
    }

    fn distance(
        &self,
        _pos12: &Pose,
        _g1: &dyn Shape,
        _g2: &dyn Shape,
    ) -> Result<ShapeDistance, Unsupported> {
        Err(Unsupported)
    }

    fn contact(
        &self,
        _pos12: &Pose,
        _g1: &dyn Shape,
        _g2: &dyn Shape,
        _prediction: Real,
    ) -> Result<Option<Contact>, Unsupported> {
        Err(Unsupported)
    }

    fn closest_points(
        &self,
        _pos12: &Pose,
        _g1: &dyn Shape,
        _g2: &dyn Shape,
        _max_dist: Real,
    ) -> Result<ClosestPoints, Unsupported> {
        Err(Unsupported)
    }

    fn cast_shapes(
        &self,
        pos12: &Pose,
        vel12: Vector,
        g1: &dyn Shape,
        g2: &dyn Shape,
        options: ShapeCastOptions,
    ) -> Result<Option<ShapeCastHit>, Unsupported> {
        if let Some(p1) = g1.as_shape::<Planet>() {
            return Ok(compute_toi(pos12, vel12, p1, g2, options, false));
        }
        if let Some(p2) = g2.as_shape::<Planet>() {
            return Ok(compute_toi(pos12, vel12, p2, g1, options, true));
        }
        Err(Unsupported)
    }

    fn cast_shapes_nonlinear(
        &self,
        motion1: &NonlinearRigidMotion,
        g1: &dyn Shape,
        motion2: &NonlinearRigidMotion,
        g2: &dyn Shape,
        start_time: Real,
        end_time: Real,
        stop_at_penetration: bool,
    ) -> Result<Option<ShapeCastHit>, Unsupported> {
        if let Some(p1) = g1.as_shape::<Planet>() {
            return Ok(compute_nonlinear_toi(
                motion1,
                p1,
                motion2,
                g2,
                start_time,
                end_time,
                stop_at_penetration,
                false,
            ));
        }
        if let Some(p2) = g2.as_shape::<Planet>() {
            return Ok(compute_nonlinear_toi(
                motion2,
                p2,
                motion1,
                g1,
                start_time,
                end_time,
                stop_at_penetration,
                true,
            ));
        }
        Err(Unsupported)
    }
}

/// Reports whether `other` intersects `planet`, along with the sub-shapes of both that intersect.
fn intersects(pos12: &Pose, planet: &Planet, other: &dyn Shape) -> ShapeIntersection {
    // TODO after https://github.com/dimforge/parry/issues/8
    let dispatcher = DefaultQueryDispatcher;
    let bounds = other.compute_bounding_sphere(pos12);
    let aabb = other.compute_aabb(pos12);
    let mut hit = ShapeIntersection::new(false);
    planet.map_elements_in_local_sphere(&bounds, &aabb, |_, slot, index, triangle| {
        match dispatcher.intersection_test(pos12, triangle, other) {
            Ok(mut result) if result.intersecting => {
                // The triangle is shape 1 and `other` is shape 2, so `result.subshape2` already
                // identifies the part of `other` that was hit, if it's a composite shape.
                result.subshape1 = planet.subshape_id(slot, index);
                hit = result;
                false
            }
            _ => true,
        }
    });
    hit
}

fn compute_toi(
    pos12: &Pose,
    vel12: Vector,
    planet: &Planet,
    other: &dyn Shape,
    options: ShapeCastOptions,
    flipped: bool,
) -> Option<ShapeCastHit> {
    // TODO after https://github.com/dimforge/parry/issues/8
    let dispatcher = DefaultQueryDispatcher;
    // TODO: Walk chunks front-to-back along the swept corridor instead of querying
    // `initial_aabb.bounding_sphere()` in arbitrary order.
    let (pos_planet_other, vel_in_planet) = if flipped {
        let pos_planet_other = pos12.inverse();
        (pos_planet_other, -(pos_planet_other.rotation * vel12))
    } else {
        (*pos12, vel12)
    };
    let start_aabb = other.compute_aabb(&pos_planet_other);
    let half_extents = start_aabb.half_extents();
    let sweep_ray = Ray::new(start_aabb.center(), vel_in_planet);
    let initial_aabb = {
        let end = start_aabb.transform_by(&Pose::from_translation(
            options.max_time_of_impact * vel_in_planet,
        ));
        start_aabb.merged(&end)
    };
    let mut options = options;
    let mut max_toi = options.max_time_of_impact;
    let mut closest = None::<ShapeCastHit>;
    planet.map_elements_along_sweep(
        &initial_aabb.bounding_sphere(),
        &sweep_ray,
        half_extents,
        &mut max_toi,
        |_, slot, index, triangle, max_toi| {
            options.max_time_of_impact = *max_toi;
            let impact = if flipped {
                dispatcher.cast_shapes(pos12, vel12, other, triangle, options)
            } else {
                dispatcher.cast_shapes(pos12, vel12, triangle, other, options)
            };
            if let Ok(Some(mut impact)) = impact {
                let subshape = planet.subshape_id(slot, index);
                if flipped {
                    impact.subshape2 = subshape;
                } else {
                    impact.subshape1 = subshape;
                }
                if closest.is_none_or(|x| impact.time_of_impact < x.time_of_impact) {
                    *max_toi = impact.time_of_impact;
                    closest = Some(impact);
                    if impact.time_of_impact == 0.0 {
                        return false;
                    }
                }
            }
            true
        },
    );
    closest
}

#[allow(clippy::too_many_arguments)] // that's just what it takes
fn compute_nonlinear_toi(
    motion_planet: &NonlinearRigidMotion,
    planet: &Planet,
    motion_other: &NonlinearRigidMotion,
    other: &dyn Shape,
    start_time: Real,
    end_time: Real,
    stop_at_penetration: bool,
    flipped: bool,
) -> Option<ShapeCastHit> {
    // TODO after https://github.com/dimforge/parry/issues/8
    let dispatcher = DefaultQueryDispatcher;
    let start_pos = motion_planet.position_at_time(start_time).inverse()
        * motion_other.position_at_time(start_time);
    let pure_translation =
        motion_other.angvel == Vector::ZERO && motion_planet.angvel == Vector::ZERO;
    let start_aabb = pure_translation.then(|| other.compute_aabb(&start_pos));
    let rot_bounds = (!pure_translation).then(|| {
        let bs = other.compute_local_bounding_sphere();
        let r = (bs.center() - motion_other.local_center).length() + bs.radius();
        let c_start = start_pos * motion_other.local_center;
        (r, c_start)
    });
    let compute_swept_aabb = |t_end: Real| -> Aabb {
        let end_pos =
            motion_planet.position_at_time(t_end).inverse() * motion_other.position_at_time(t_end);
        if let Some(start) = start_aabb {
            let end = other.compute_aabb(&end_pos);
            start.merged(&end)
        } else {
            // Account for rotational sweep around `local_center` (and curved relative paths when
            // the planet itself is rotating).
            let (r, c_start) = rot_bounds.unwrap();
            let c_end = end_pos * motion_other.local_center;
            let planet_theta = motion_planet.angvel.length() * (t_end - start_time).abs();
            if planet_theta == 0.0 {
                Aabb::new(c_start.min(c_end), c_start.max(c_end)).loosened(r)
            } else {
                let d_max = (c_start - motion_planet.local_center)
                    .length()
                    .max((c_end - motion_planet.local_center).length());
                if planet_theta >= std::f64::consts::PI {
                    Aabb::from_half_extents(motion_planet.local_center, Vector::splat(d_max + r))
                } else {
                    let arc_pad = 2.0 * d_max * (0.25 * planet_theta).sin();
                    Aabb::new(c_start.min(c_end), c_start.max(c_end)).loosened(r + arc_pad)
                }
            }
        }
    };
    // When the planet isn't rotating, `other`'s bounding box / bounding sphere sweeps linearly in
    // planet-local space, so we can cull off-corridor triangles with a Minkowski-sum ray slab test.
    let linear_sweep = (motion_planet.angvel == Vector::ZERO).then(|| {
        let vel_rel =
            motion_planet.start.rotation.inverse() * (motion_other.linvel - motion_planet.linvel);
        if let Some(start) = start_aabb {
            (Ray::new(start.center(), vel_rel), start.half_extents())
        } else {
            let (r, c_start) = rot_bounds.unwrap();
            (Ray::new(c_start, vel_rel), Vector::splat(r))
        }
    });
    let initial_aabb = compute_swept_aabb(end_time);
    let mut closest = None::<ShapeCastHit>;
    let mut test_triangle =
        |slot: u32, index: u32, triangle: &Triangle, cur_end: &mut Real| -> bool {
            let impact = if flipped {
                dispatcher.cast_shapes_nonlinear(
                    motion_other,
                    other,
                    motion_planet,
                    triangle,
                    start_time,
                    *cur_end,
                    stop_at_penetration,
                )
            } else {
                dispatcher.cast_shapes_nonlinear(
                    motion_planet,
                    triangle,
                    motion_other,
                    other,
                    start_time,
                    *cur_end,
                    stop_at_penetration,
                )
            };
            if let Ok(Some(mut impact)) = impact {
                let subshape = planet.subshape_id(slot, index);
                if flipped {
                    impact.subshape2 = subshape;
                } else {
                    impact.subshape1 = subshape;
                }
                let is_better = match closest {
                    None => true,
                    Some(x) if x.status == ShapeCastStatus::Failed => {
                        impact.status != ShapeCastStatus::Failed
                            || impact.time_of_impact < x.time_of_impact
                    }
                    Some(x) => {
                        impact.status != ShapeCastStatus::Failed
                            && impact.time_of_impact < x.time_of_impact
                    }
                };
                if is_better {
                    closest = Some(impact);
                    if impact.status != ShapeCastStatus::Failed {
                        if impact.time_of_impact < *cur_end {
                            *cur_end = impact.time_of_impact;
                        }
                        if impact.time_of_impact <= start_time {
                            return false;
                        }
                    }
                }
            }
            true
        };

    if let Some((sweep_ray, half_extents)) = linear_sweep {
        let mut max_dt = end_time - start_time;
        planet.map_elements_along_sweep(
            &initial_aabb.bounding_sphere(),
            &sweep_ray,
            half_extents,
            &mut max_dt,
            |_, slot, index, triangle, max_dt| {
                let mut cur_end = start_time + *max_dt;
                let cont = test_triangle(slot, index, triangle, &mut cur_end);
                *max_dt = (cur_end - start_time).max(0.0);
                cont
            },
        );
    } else {
        let mut swept_aabb = initial_aabb;
        let mut cur_end = end_time;
        planet.map_elements_in_local_sphere(
            &initial_aabb.bounding_sphere(),
            &initial_aabb,
            |_, slot, index, triangle| {
                if !triangle_intersects_aabb(triangle, &swept_aabb) {
                    return true;
                }
                let prev_end = cur_end;
                let cont = test_triangle(slot, index, triangle, &mut cur_end);
                if cur_end < prev_end {
                    swept_aabb = compute_swept_aabb(cur_end);
                }
                cont
            },
        );
    }
    closest
}

impl<ManifoldData, ContactData> PersistentQueryDispatcher<ManifoldData, ContactData>
    for PlanetDispatcher
where
    ManifoldData: Default + Clone + Send + Sync,
    ContactData: Default + Copy + Send + Sync,
{
    fn contact_manifolds(
        &self,
        pos12: &Pose,
        g1: &dyn Shape,
        g2: &dyn Shape,
        prediction: Real,
        manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
        workspace: &mut Option<ContactManifoldsWorkspace>,
    ) -> Result<(), Unsupported> {
        if let Some(p1) = g1.as_shape::<Planet>() {
            if let Some(composite) = g2.as_composite_shape() {
                compute_manifolds_vs_composite(
                    pos12, p1, composite, prediction, manifolds, workspace, false,
                );
            } else {
                compute_manifolds(pos12, p1, g2, prediction, manifolds, workspace, false);
            }
            return Ok(());
        }
        if let Some(p2) = g2.as_shape::<Planet>() {
            if let Some(composite) = g1.as_composite_shape() {
                compute_manifolds_vs_composite(
                    pos12, p2, composite, prediction, manifolds, workspace, true,
                );
            } else {
                compute_manifolds(pos12, p2, g1, prediction, manifolds, workspace, true);
            }
            return Ok(());
        }
        Err(Unsupported)
    }

    fn contact_manifold_convex_convex(
        &self,
        _pos12: &Pose,
        _g1: &dyn Shape,
        _g2: &dyn Shape,
        _normal_constraints1: Option<&dyn NormalConstraints>,
        _normal_constraints2: Option<&dyn NormalConstraints>,
        _prediction: Real,
        _manifold: &mut ContactManifold<ManifoldData, ContactData>,
    ) -> Result<(), Unsupported> {
        // Planets aren't guaranteed to be convex, so we have no cases to handle here
        Err(Unsupported)
    }
}

fn compute_manifolds<ManifoldData, ContactData>(
    pos12: &Pose,
    planet: &Planet,
    other: &dyn Shape,
    prediction: Real,
    manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
    workspace: &mut Option<ContactManifoldsWorkspace>,
    flipped: bool,
) where
    ManifoldData: Default + Clone + Send + Sync,
    ContactData: Default + Copy + Send + Sync,
{
    let workspace = workspace
        .get_or_insert_with(|| ContactManifoldsWorkspace(Box::<Workspace>::default()))
        .0
        .downcast_mut::<Workspace>()
        .unwrap();
    let dispatcher = DefaultQueryDispatcher; // TODO after https://github.com/dimforge/parry/issues/8

    workspace.phase ^= true;
    let phase = workspace.phase;

    let pos_planet_other = if flipped { pos12.inverse() } else { *pos12 };
    let bounds = other
        .compute_bounding_sphere(&pos_planet_other)
        .loosened(prediction);
    let aabb = other.compute_aabb(&pos_planet_other).loosened(prediction);
    let mut old_manifolds = std::mem::take(manifolds);
    planet.map_elements_in_local_sphere_with_data(
        &bounds,
        &aabb,
        |chunk, slot, index, triangle| {
            let coords = chunk.header.coords;
            let tri_state = match workspace.state.entry((coords, index)) {
                hash_map::Entry::Occupied(e) => {
                    let tri_state = e.into_mut();

                    let mut manifold = old_manifolds[tri_state.manifold_index].take();
                    let subshape = planet.subshape_id(slot, index);
                    if flipped {
                        manifold.subshape2 = subshape;
                    } else {
                        manifold.subshape1 = subshape;
                    }
                    tri_state.manifold_index = manifolds.len();
                    tri_state.phase = phase;
                    manifolds.push(manifold);

                    tri_state
                }
                hash_map::Entry::Vacant(e) => {
                    let tri_state = TriangleState {
                        manifold_index: manifolds.len(),
                        phase,
                    };

                    let subshape = planet.subshape_id(slot, index);
                    // `other`'s subshape is 0 because only composite shapes have subshapes, and those
                    // take the `compute_manifolds_vs_composite` path. TODO: Supporting other shapes
                    // with subshapes (height fields, voxels) would mean dispatching through
                    // `contact_manifolds` so that `other` can report its own subshape IDs.
                    let (subshape1, subshape2) = if flipped {
                        (0, subshape)
                    } else {
                        (subshape, 0)
                    };
                    manifolds.push(ContactManifold::with_data(
                        subshape1,
                        subshape2,
                        ManifoldData::default(),
                    ));

                    e.insert(tri_state)
                }
            };

            let manifold = &mut manifolds[tri_state.manifold_index];
            let tri_constraints = planet.triangle_pseudo_normals(chunk, index, triangle);
            let tri_constraints = tri_constraints
                .as_ref()
                .map(|c| c as &dyn NormalConstraints);

            if flipped {
                let _ = dispatcher.contact_manifold_convex_convex(
                    pos12,
                    other,
                    triangle,
                    None,
                    tri_constraints,
                    prediction,
                    manifold,
                );
            } else {
                let _ = dispatcher.contact_manifold_convex_convex(
                    pos12,
                    triangle,
                    other,
                    tri_constraints,
                    None,
                    prediction,
                    manifold,
                );
            }
            true
        },
    );

    workspace.state.retain(|_, x| x.phase == phase);
}

/// Narrow-phase collision detection state for `Planet`
#[derive(Default, Clone)]
pub struct Workspace {
    state: HashMap<(Coords, u32), TriangleState>,
    phase: bool,
}

impl WorkspaceData for Workspace {
    fn as_typed_workspace_data(&self) -> TypedWorkspaceData<'_> {
        TypedWorkspaceData::Custom
    }

    fn clone_dyn(&self) -> Box<dyn WorkspaceData> {
        Box::new(self.clone())
    }
}

#[derive(Clone)]
struct TriangleState {
    manifold_index: usize,
    phase: bool,
}

fn compute_manifolds_vs_composite<ManifoldData, ContactData>(
    pos12: &Pose,
    planet: &Planet,
    other: &dyn CompositeShape,
    prediction: Real,
    manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
    workspace: &mut Option<ContactManifoldsWorkspace>,
    flipped: bool,
) where
    ManifoldData: Default + Clone + Send + Sync,
    ContactData: Default + Copy + Send + Sync,
{
    let workspace = workspace
        .get_or_insert_with(|| ContactManifoldsWorkspace(Box::<WorkspaceVsComposite>::default()))
        .0
        .downcast_mut::<WorkspaceVsComposite>()
        .unwrap();
    let dispatcher = DefaultQueryDispatcher; // TODO after https://github.com/dimforge/parry/issues/8

    workspace.phase ^= true;
    let phase = workspace.phase;

    let bvh = other.bvh();

    let (pos_planet_other, pos_other_planet) = if flipped {
        (pos12.inverse(), *pos12)
    } else {
        (*pos12, pos12.inverse())
    };
    let bounds = bvh
        .root_aabb()
        .bounding_sphere()
        .transform_by(&pos_planet_other)
        .loosened(prediction);
    let aabb = bvh
        .root_aabb()
        .transform_by(&pos_planet_other)
        .loosened(prediction);
    let mut old_manifolds = std::mem::take(manifolds);
    planet.map_elements_in_local_sphere_with_data(
        &bounds,
        &aabb,
        |chunk, slot, index, triangle| {
            let coords = chunk.header.coords;
            let tri_aabb = triangle
                .compute_aabb(&pos_other_planet)
                .loosened(prediction);
            let mut tri_constraints_slot = None;

            for composite_subshape in bvh.intersect_aabb(&tri_aabb) {
                let tri_constraints = tri_constraints_slot
                    .get_or_insert_with(|| planet.triangle_pseudo_normals(chunk, index, triangle))
                    .as_ref()
                    .map(|c| c as &dyn NormalConstraints);
                other.map_part_at(
                    composite_subshape,
                    &mut |composite_part_pos, composite_part_shape, normal_constraints| {
                        let key = CompositeKey {
                            chunk_coords: coords,
                            triangle: index,
                            composite_subshape,
                        };
                        // TODO: Dedup wrt. convex case
                        let tri_state = match workspace.state.entry(key) {
                            hash_map::Entry::Occupied(e) => {
                                let tri_state = e.into_mut();

                                let mut manifold = old_manifolds[tri_state.manifold_index].take();
                                let subshape = planet.subshape_id(slot, index);
                                if flipped {
                                    manifold.subshape2 = subshape;
                                } else {
                                    manifold.subshape1 = subshape;
                                }
                                tri_state.manifold_index = manifolds.len();
                                tri_state.phase = phase;
                                manifolds.push(manifold);

                                tri_state
                            }
                            hash_map::Entry::Vacant(e) => {
                                let mut manifold = ContactManifold::new();
                                let subshape = planet.subshape_id(slot, index);
                                if flipped {
                                    manifold.subshape1 = composite_subshape;
                                    manifold.subshape2 = subshape;
                                    manifold.set_subshape_pos1(composite_part_pos.copied());
                                } else {
                                    manifold.subshape1 = subshape;
                                    manifold.subshape2 = composite_subshape;
                                    manifold.set_subshape_pos2(composite_part_pos.copied());
                                };

                                let tri_state = TriangleState {
                                    manifold_index: manifolds.len(),
                                    phase,
                                };
                                manifolds.push(manifold);
                                e.insert(tri_state)
                            }
                        };

                        let manifold = &mut manifolds[tri_state.manifold_index];

                        if flipped {
                            let _ = dispatcher.contact_manifold_convex_convex(
                                &composite_part_pos.inv_mul(pos12),
                                composite_part_shape,
                                triangle,
                                normal_constraints,
                                tri_constraints,
                                prediction,
                                manifold,
                            );
                        } else {
                            let _ = dispatcher.contact_manifold_convex_convex(
                                &composite_part_pos.prepend_to(pos12),
                                triangle,
                                composite_part_shape,
                                tri_constraints,
                                normal_constraints,
                                prediction,
                                manifold,
                            );
                        }
                    },
                );
            }

            true
        },
    );

    workspace.state.retain(|_, x| x.phase == phase);
}

/// Narrow-phase collision detection state for `Planet`
#[derive(Default, Clone)]
pub struct WorkspaceVsComposite {
    state: HashMap<CompositeKey, TriangleState>,
    phase: bool,
}

#[derive(Eq, PartialEq, Hash, Copy, Clone)]
struct CompositeKey {
    chunk_coords: Coords,
    triangle: u32,
    composite_subshape: u32,
}

impl WorkspaceData for WorkspaceVsComposite {
    fn as_typed_workspace_data(&self) -> TypedWorkspaceData<'_> {
        TypedWorkspaceData::Custom
    }

    fn clone_dyn(&self) -> Box<dyn WorkspaceData> {
        Box::new(self.clone())
    }
}

/// Direction on a face at `[0..1]^2` coordinates within a chunk
fn corner(coords: &Coords, face_resolution: u32, uv: [f64; 2]) -> Vector {
    let dir = coords
        .direction(face_resolution, &na::Point2::from(uv))
        .into_inner();
    Vector::new(dir.x, dir.y, dir.z)
}

/// Quad defined by a chunk pre-displacement
///
/// Generally neither flat nor square.
#[derive(Copy, Clone, Debug)]
struct Patch {
    // (0, 0) a--b
    //        |\ |
    //        | \|
    //        c--d (1,1)
    a: Vector,
    b: Vector,
    c: Vector,
    d: Vector,
}

impl Patch {
    pub fn new(coords: &Coords, face_resolution: u32) -> Self {
        Self {
            a: corner(coords, face_resolution, [0.0, 0.0]),
            b: corner(coords, face_resolution, [1.0, 0.0]),
            c: corner(coords, face_resolution, [0.0, 1.0]),
            d: corner(coords, face_resolution, [1.0, 1.0]),
        }
    }

    /// Conservative 3D AABB enclosing the spherical shell `[min_r, max_r]` over this patch.
    fn conservative_aabb(&self, min_r: f64, max_r: f64) -> Aabb {
        let corners = [self.a, self.b, self.c, self.d];
        let mut mins = Vector::splat(f64::INFINITY);
        let mut maxs = Vector::splat(f64::NEG_INFINITY);
        for c in corners {
            let lo = c * min_r;
            let hi = c * max_r;
            mins = mins.min(lo).min(hi);
            maxs = maxs.max(lo).max(hi);
        }
        // Account for outward spherical bulge beyond the flat chord of the four corners.
        let center = (self.a + self.b + self.c + self.d).normalize();
        let min_cos = corners.iter().map(|c| c.dot(center)).fold(1.0f64, f64::min);
        let sagitta = max_r * (1.0 - min_cos).max(0.0);
        Aabb::new(mins, maxs).loosened(sagitta)
    }

    /// Map a point from patch space to a direction in sphere space
    fn get(&self, p: &Vec2) -> Vector {
        // Extend the triangle into a parallelogram, then bilinearly interpolate. This guarantees a
        // numerically exact result at each vertex, because in that case every vertex's contribution
        // is multiplied by 0 or 1 exactly and then summed. This precision ensures that there won't
        // be cracks between patches.
        let (b, c) = if p.x > p.y {
            (self.b, self.a + self.d - self.b)
        } else {
            (self.a + self.d - self.c, self.c)
        };
        let y0 = self.a * (1.0 - p.x) + b * p.x;
        let y1 = c * (1.0 - p.x) + self.d * p.x;
        y0 * (1.0 - p.y) + y1 * p.y
    }

    /// Map a direction in sphere space to an unclamped point in patch space, returning `None` if
    /// `dir` is coplanar with the patch or points into the opposite hemisphere (`t <= 0`).
    #[inline(always)]
    fn try_project_unclamped(&self, dir: &Vector) -> Option<Vec2> {
        // Project onto each triangle, then select the in-bounds result
        #[inline(always)]
        fn project(p: Vector, x: Vector, y: Vector, dir: Vector) -> Option<Vec2> {
            // t * dir = p + u * x + v * y
            // -p = x * u + y * v - t * dir
            //    = [x y dir] [u v -t]^T
            // [u v -t]^T = [x y dir]^-1 . -p
            let m = Matrix::from_cols(x, y, dir);
            let inv = m.try_inverse()?;
            let sol = -(inv * p);
            // `sol.z` is `-t`, so `t > 0` iff `sol.z < 0`.
            (sol.z < 0.0).then(|| sol.truncate())
        }

        let left = project(self.a, self.d - self.c, self.c - self.a, *dir)?;
        if left.x <= left.y {
            Some(left)
        } else {
            project(self.a, self.b - self.a, self.d - self.b, *dir)
        }
    }

    /// Map a direction in sphere space to a point in patch space
    #[inline(always)]
    fn project(&self, dir: &Vector) -> Vec2 {
        self.try_project_unclamped(dir)
            .unwrap_or(Vec2::ZERO)
            .clamp(Vec2::ZERO, Vec2::ONE)
    }

    fn quad_range_within(&self, aabb: &Aabb, chunk_resolution: u32) -> Option<(UVec2, UVec2)> {
        let quad_resolution = chunk_resolution - 1;
        let verts = aabb.vertices();
        let mut lower = Vec2::splat(f64::INFINITY);
        let mut upper = Vec2::splat(f64::NEG_INFINITY);
        let mut all_valid = true;
        for v in &verts {
            if let Some(p) = self.try_project_unclamped(v) {
                lower = lower.min(p);
                upper = upper.max(p);
            } else {
                all_valid = false;
                break;
            }
        }
        if all_valid {
            if lower.x > 1.0 || lower.y > 1.0 || upper.x < 0.0 || upper.y < 0.0 {
                return None;
            }
            let discretize = |x: f64| {
                ((x.clamp(0.0, 1.0) * quad_resolution as f64) as u32).min(quad_resolution - 1)
            };
            Some((
                UVec2::new(discretize(lower.x), discretize(lower.y)),
                UVec2::new(discretize(upper.x), discretize(upper.y)),
            ))
        } else {
            // At least one AABB corner is coplanar with or behind the patch; fall back to the full
            // chunk conservatively.
            Some((UVec2::ZERO, UVec2::splat(quad_resolution - 1)))
        }
    }
}

/// Identifies a pair of triangles within a patch
struct Quad {
    /// Row-major order
    corners: [Vector; 4],
    position: UVec2,
}

impl Quad {
    fn new(patch: &Patch, resolution: u32, position: UVec2) -> Self {
        let offsets = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let position_f = position.as_dvec2();
        Self {
            corners: offsets
                .map(|x| patch.get(&((position_f + Vec2::from(x)) / f64::from(resolution)))),
            position,
        }
    }

    fn index(&self, chunk_resolution: u32) -> u32 {
        self.position.y * (chunk_resolution - 1) + self.position.x
    }
}

struct DisplacedQuad {
    /// Row-major order
    corners: [Vector; 4],
    /// Whether to split along `p1–p2` instead of the default `p0–p3`
    flip: bool,
}

impl DisplacedQuad {
    fn triangles(&self) -> [Triangle; 2] {
        let [p0, p1, p2, p3] = self.corners;
        if self.flip {
            [Triangle::new(p0, p1, p2), Triangle::new(p1, p3, p2)]
        } else {
            [Triangle::new(p0, p1, p3), Triangle::new(p3, p2, p0)]
        }
    }
}

impl Planet {
    /// Compute [`TrianglePseudoNormals`] for a terrain triangle from its adjacent triangles so
    /// flat and concave internal seams do not cause ghost collisions.
    fn triangle_pseudo_normals(
        &self,
        chunk: &ChunkData,
        index: u32,
        triangle: &Triangle,
    ) -> Option<TrianglePseudoNormals> {
        let face = triangle.normal()?;
        let chunk_res = self.chunk_resolution;
        let quad_res = chunk_res - 1;
        let quad_idx = index >> 1;
        let tri_in_quad = (index & 1) as usize;
        let qx = quad_idx % quad_res;
        let qy = quad_idx / quad_res;

        let flip = chunk.quad_flipped(quad_idx);

        // Directed CCW edges `(v0, v1)` of `triangle` and the grid-local coordinates of the
        // diagonal neighbor's opposite vertex.
        let (diag_v0, diag_v1, diag_opp_xy, edge_specs) = match (flip, tri_in_quad) {
            // Triangle::new(p0, p1, p3)
            (false, 0) => (
                triangle.c,
                triangle.a,
                (qx, qy + 1),
                [
                    (triangle.a, triangle.b, Edge::Ny),
                    (triangle.b, triangle.c, Edge::Px),
                ],
            ),
            // Triangle::new(p3, p2, p0)
            (false, 1) => (
                triangle.c,
                triangle.a,
                (qx + 1, qy),
                [
                    (triangle.a, triangle.b, Edge::Py),
                    (triangle.b, triangle.c, Edge::Nx),
                ],
            ),
            // Triangle::new(p0, p1, p2)
            (true, 0) => (
                triangle.b,
                triangle.c,
                (qx + 1, qy + 1),
                [
                    (triangle.a, triangle.b, Edge::Ny),
                    (triangle.c, triangle.a, Edge::Nx),
                ],
            ),
            // Triangle::new(p1, p3, p2)
            (true, 1) => (
                triangle.c,
                triangle.a,
                (qx, qy),
                [
                    (triangle.a, triangle.b, Edge::Px),
                    (triangle.b, triangle.c, Edge::Py),
                ],
            ),
            _ => unreachable!(),
        };

        let edge_pn = |v0: Vector, v1: Vector, v_opp: Vector| -> Vector {
            if (v_opp - v0).dot(face) >= 0.0 {
                // Flat or concave seam: clamp contact normal to the triangle's face normal.
                face
            } else {
                // Convex ridge/rim: bisect face and neighbor normals.
                let n_adj = (v0 - v1).cross(v_opp - v1).try_normalize().unwrap_or(face);
                (face + n_adj).try_normalize().unwrap_or(face)
            }
        };

        let mut grid_pns = [face; 2];
        for (slot, (v0, v1, edge)) in grid_pns.iter_mut().zip(edge_specs) {
            let v_opp = self.neighbor_opp_vertex(chunk, qx, qy, edge, v0, v1);
            *slot = edge_pn(v0, v1, v_opp);
        }

        let diag_opp = chunk.vertices[(diag_opp_xy.1 * chunk_res + diag_opp_xy.0) as usize];
        let diag_pn = edge_pn(diag_v0, diag_v1, diag_opp);

        Some(TrianglePseudoNormals {
            face,
            edges: [diag_pn, grid_pns[0], grid_pns[1]],
            two_sided: false,
        })
    }

    /// Return the opposite vertex of the adjacent triangle sharing `edge` of quad `(qx, qy)`,
    /// crossing into the neighboring chunk (including across cubemap face boundaries) when `edge`
    /// lies on the chunk border.
    fn neighbor_opp_vertex(
        &self,
        chunk: &ChunkData,
        qx: u32,
        qy: u32,
        edge: Edge,
        v0: Vector,
        v1: Vector,
    ) -> Vector {
        let chunk_res = self.chunk_resolution;
        let quad_res = chunk_res - 1;
        let intra = match edge {
            Edge::Nx => qx.checked_sub(1).map(|nx| (nx, qy, Edge::Px)),
            Edge::Ny => qy.checked_sub(1).map(|ny| (qx, ny, Edge::Py)),
            Edge::Px => (qx + 1 < quad_res).then_some((qx + 1, qy, Edge::Nx)),
            Edge::Py => (qy + 1 < quad_res).then_some((qx, qy + 1, Edge::Ny)),
        };

        let owned_neighbor;
        let (nchunk, nx, ny, shared_on_neighbor): (&ChunkData, u32, u32, Edge) =
            if let Some((nx, ny, shared)) = intra {
                (chunk, nx, ny, shared)
            } else {
                let face_res = self.terrain.face_resolution();
                let ncoords = chunk.header.coords.neighbors(face_res)[edge];
                let (_, ndata) = self.get_chunk(&ncoords);
                owned_neighbor = ndata;

                // Project the shared edge's midpoint onto the neighbor patch to locate the
                // matching border edge and quad regardless of face-boundary axis rotation.
                let uv = owned_neighbor.header.patch.project(&(v0 + v1));
                let quad_res_f = f64::from(quad_res);
                let disc = |t: f64| ((t * quad_res_f) as u32).min(quad_res - 1);
                let dists = [
                    (uv.x, Edge::Nx),
                    (uv.y, Edge::Ny),
                    (1.0 - uv.x, Edge::Px),
                    (1.0 - uv.y, Edge::Py),
                ];
                let shared = dists
                    .into_iter()
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .unwrap()
                    .1;
                let (nx, ny) = match shared {
                    Edge::Nx => (0, disc(uv.y)),
                    Edge::Ny => (disc(uv.x), 0),
                    Edge::Px => (quad_res - 1, disc(uv.y)),
                    Edge::Py => (disc(uv.x), quad_res - 1),
                };
                (&owned_neighbor, nx, ny, shared)
            };

        let n_flip = nchunk.quad_flipped(ny * quad_res + nx);
        let (vx, vy) = match (shared_on_neighbor, n_flip) {
            (Edge::Ny, false) => (nx + 1, ny + 1),
            (Edge::Ny, true) => (nx, ny + 1),
            (Edge::Py, false) => (nx, ny),
            (Edge::Py, true) => (nx + 1, ny),
            (Edge::Nx, false) => (nx + 1, ny + 1),
            (Edge::Nx, true) => (nx + 1, ny),
            (Edge::Px, false) => (nx, ny),
            (Edge::Px, true) => (nx, ny + 1),
        };
        nchunk.vertices[(vy * chunk_res + vx) as usize]
    }
}

/// Invoke `f` on the row-major corners of every quad in `patch` along `ray`, which much originate
/// within `patch`. Returns the patch edge reached and the ray toi at which the edge was reached, if
/// any.
///
/// - `ray` must start within `patch`
/// - `f` returns whether to continue
fn walk_patch(
    quad_resolution: u32,
    patch: &Patch,
    ray: &Ray,
    max_toi: f64,
    mut f: impl FnMut(&Quad) -> bool,
) -> Option<(Edge, f64)> {
    let quad_resolution_f = quad_resolution as f64;
    let start = patch.project(&ray.origin);
    let mut quad = (start * quad_resolution_f)
        .trunc()
        .clamp(Vec2::ZERO, Vec2::splat(quad_resolution_f - 1.0));
    loop {
        let candidate = Quad::new(patch, quad_resolution, quad.as_uvec2());
        if !f(&candidate) {
            return None;
        }
        // Find the next quad along the ray
        let (edge, toi) = raycast_quad_edges(ray, &candidate.corners, max_toi)?;
        let step: na::Vector2<f64> = edge.direction().into_inner();
        quad += Vec2::new(step.x, step.y);
        if quad.x >= quad_resolution_f
            || quad.y >= quad_resolution_f
            || quad.x < 0.0
            || quad.y < 0.0
        {
            // Reached the edge of the patch
            return Some((edge, toi));
        }
    }
}

#[cfg(test)]
mod tests {
    use approx::{assert_abs_diff_eq, assert_relative_eq};
    use parry3d_f64::{
        math::Rotation,
        query::ShapeCastStatus,
        shape::{Ball, Cuboid, TriMesh},
    };

    use crate::cubemap::Face;

    use super::*;

    #[test]
    fn triangles() {
        let planet = Planet::new(Arc::new(FlatTerrain::new(1, 2)), 32, 1.0);
        let coords = Coords {
            x: 0,
            y: 0,
            face: Face::Pz,
        };
        let (_, data) = planet.get_chunk(&coords);
        let expected = 1.0 / 3.0f64.sqrt();
        let mut count = 0;
        data.map_triangles_in_range(
            UVec2::ZERO,
            UVec2::ZERO,
            planet.chunk_resolution,
            |_, tri| {
                count += 1;
                assert!(tri.normal().unwrap().z > 0.0);
                for vert in &[tri.a, tri.b, tri.c] {
                    assert!(vert.z > 0.0);
                    for coord in vert.to_array() {
                        assert_eq!(coord.abs(), expected);
                    }
                    assert_relative_eq!(vert.length(), 1.0);
                }
                true
            },
        );
        assert_eq!(count, 2);

        // Interior vertices of a subdivided chunk should also lie on the sphere.
        let subdivided = Planet::new(Arc::new(FlatTerrain::new(1, 5)), 32, 6371e3);
        let (_, data) = subdivided.get_chunk(&coords);
        data.map_triangles_in_range(
            UVec2::ZERO,
            UVec2::splat(subdivided.chunk_resolution - 2),
            subdivided.chunk_resolution,
            |_, tri| {
                for vert in [tri.a, tri.b, tri.c] {
                    assert_relative_eq!(vert.length(), subdivided.radius, epsilon = 1e-6);
                }
                true
            },
        );
    }

    #[test]
    fn flipped_quad_winding_matches_default() {
        let planet = Planet::new(Arc::new(FlatTerrain::new(1, 2)), 32, 1.0);
        let coords = Coords {
            x: 0,
            y: 0,
            face: Face::Pz,
        };
        let (_, data) = planet.get_chunk(&coords);
        let default_quad = data.quad(planet.chunk_resolution, 0, 0);
        assert!(!default_quad.flip);
        let flipped_quad = DisplacedQuad {
            corners: default_quad.corners,
            flip: true,
        };

        for tri in default_quad.triangles() {
            let n = tri.normal().unwrap();
            assert!(n.z > 0.0, "default triangle normal must point outward: {n}");
        }
        for tri in flipped_quad.triangles() {
            let n = tri.normal().unwrap();
            assert!(n.z > 0.0, "flipped triangle normal must point outward: {n}");
        }
    }

    #[test]
    fn parry_ridge_uses_flipped_diagonal() {
        /// Terrain with a sharp ridge along the `p1–p2` diagonal (`x + y == 3`) on a 5×5 chunk.
        struct RidgeTerrain;
        impl Terrain for RidgeTerrain {
            fn sample(&self, _: &Coords, out: &mut [f32]) {
                let res = self.chunk_resolution();
                for y in 0..res {
                    for x in 0..res {
                        let d = (x as i32 + y as i32 - 3).abs() as f32;
                        out[(y * res + x) as usize] = 100.0 - 50.0 * d;
                    }
                }
            }
            fn face_resolution(&self) -> u32 {
                256
            }
            fn chunk_resolution(&self) -> u32 {
                5
            }
            fn max_height(&self) -> f32 {
                100.0
            }
            fn min_height(&self) -> f32 {
                -200.0
            }
        }

        const RADIUS: f64 = 10_000.0;
        let planet = Planet::new(Arc::new(RidgeTerrain), 32, RADIUS);
        let coords = Coords {
            x: 128,
            y: 128,
            face: Face::Pz,
        };
        let patch = Patch::new(&coords, 256);

        // Quad (1, 1) spans [0.25, 0.5] × [0.25, 0.5] in patch space. Its center (0.375, 0.375)
        // lies directly on the p1–p2 ridge (height 100), whereas an unflipped p0–p3 diagonal would
        // interpolate between h00=50 and h11=50 (height 50).
        let dir = patch.get(&Vec2::new(0.375, 0.375)).normalize();
        let origin = dir * (RADIUS + 200.0);
        let hit = planet
            .cast_local_ray_and_get_normal(&Ray::new(origin, -dir), 500.0, true)
            .expect("ray should hit ridge");

        let hit_radius = (origin - dir * hit.time_of_impact).length();
        assert_relative_eq!(hit_radius, RADIUS + 100.0, epsilon = 0.5);
        assert!(hit.normal.dot(dir) > 0.0, "hit normal must face outward");
    }

    fn ball_contacts(planet: &Planet, pos: Vector, radius: Real) -> usize {
        let dispatcher = PlanetDispatcher.chain(DefaultQueryDispatcher);
        let ball = Ball { radius };
        let mut manifolds = Vec::<ContactManifold<(), ()>>::new();
        let mut workspace = None;
        dispatcher
            .contact_manifolds(
                &Pose::translation(pos.x, pos.y, pos.z),
                planet,
                &ball,
                0.0,
                &mut manifolds,
                &mut workspace,
            )
            .unwrap();
        manifolds.iter().map(|m| m.contacts().len()).sum()
    }

    #[test]
    fn end_to_end() {
        const PLANET_RADIUS: f64 = 6371e3;

        let planet = Planet::new(
            Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
            32,
            PLANET_RADIUS,
        );

        // We add 0.1 to PLANET_RADIUS in positive tests below to hack around the issue in
        // https://github.com/dimforge/parry/pull/148. Can be removed once fix is released.
        assert!(ball_contacts(&planet, Vector::new(2.0, PLANET_RADIUS + 0.1, 0.0), 1.0) >= 2,
                "a ball lying on an axis of a planet with an even number of chunks per face overlaps with at least four triangles");
        assert_eq!(
            ball_contacts(&planet, Vector::new(0.0, PLANET_RADIUS + 2.0, 0.0), 1.0),
            0
        );
        assert!(ball_contacts(&planet, Vector::new(-1.0, PLANET_RADIUS + 0.1, 0.0), 1.0) > 0);

        for i in 0..10 {
            use std::f64;
            let rot =
                Rotation::from_axis_angle(Vector::Z, (i as f64 / 1000.0) * f64::consts::PI * 1e-4);
            let pos = rot * Vector::new(0.0, PLANET_RADIUS + 0.1, 0.0);
            assert!(ball_contacts(&planet, dbg!(pos), 1.0) > 0);
        }
    }

    // Ensure absence of a collision hole arising from mistakenly considering chunk centers *not* to
    // be offset by 0.5 / face_resolution from edges of cubemap faces.
    #[test]
    fn coordinate_center_regression() {
        const PLANET_RADIUS: f64 = 6371e3;
        const BALL_RADIUS: f64 = 50.0;
        let planet = Planet::new(
            Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
            32,
            PLANET_RADIUS,
        );

        let pos =
            Vector::new(-5_195_083.148, 3_582_099.812, -877_091.267).normalize() * PLANET_RADIUS;

        assert!(ball_contacts(&planet, pos, BALL_RADIUS) > 0);
    }

    #[test]
    fn cast_shape_smoke() {
        const PLANET_RADIUS: f64 = 6371e3;
        const DISTANCE: f64 = 10.0;
        let ball = Ball { radius: 1.0 };
        let planet = Planet::new(
            Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
            32,
            PLANET_RADIUS,
        );

        let impact = PlanetDispatcher
            .cast_shapes(
                &Pose::translation(PLANET_RADIUS + DISTANCE, 0.0, 0.0),
                Vector::new(-1.0, 0.0, 0.0),
                &planet,
                &ball,
                ShapeCastOptions {
                    max_time_of_impact: 100.0,
                    stop_at_penetration: false,
                    ..Default::default()
                },
            )
            .unwrap()
            .expect("toi not found");
        assert_eq!(impact.status, ShapeCastStatus::Converged);
        assert_relative_eq!(impact.time_of_impact, DISTANCE - ball.radius);
        assert_relative_eq!(impact.witness1, Vector::new(PLANET_RADIUS, 0.0, 0.0));
        assert_relative_eq!(impact.witness2, Vector::new(-ball.radius, 0.0, 0.0));
        assert_relative_eq!(impact.normal1, Vector::X);
        assert_relative_eq!(impact.normal2, -Vector::X);

        // Flipped order (ball as g1, planet as g2) with a 90-degree relative rotation:
        // Ball is at (PLANET_RADIUS + DISTANCE, 0, 0) in planet space, rotated +90 deg around Z.
        // Moving toward the planet (-X in planet space) corresponds to planet moving +Y in ball's frame.
        let pos_planet_ball = Pose::from_parts(
            Vector::new(PLANET_RADIUS + DISTANCE, 0.0, 0.0),
            Rotation::from_axis_angle(Vector::Z, std::f64::consts::FRAC_PI_2),
        );
        let pos_ball_planet = pos_planet_ball.inverse();
        let impact = PlanetDispatcher
            .cast_shapes(
                &pos_ball_planet,
                Vector::new(0.0, -1.0, 0.0),
                &ball,
                &planet,
                ShapeCastOptions {
                    max_time_of_impact: 100.0,
                    stop_at_penetration: false,
                    ..Default::default()
                },
            )
            .unwrap()
            .expect("flipped rotated toi not found");
        assert_eq!(impact.status, ShapeCastStatus::Converged);
        assert_relative_eq!(
            impact.time_of_impact,
            DISTANCE - ball.radius,
            epsilon = 1e-9
        );
        assert_relative_eq!(
            impact.witness1,
            Vector::new(0.0, ball.radius, 0.0),
            epsilon = 1e-9
        );
        assert_relative_eq!(
            impact.witness2,
            Vector::new(PLANET_RADIUS, 0.0, 0.0),
            epsilon = 1e-9
        );
        assert_relative_eq!(impact.normal1, Vector::Y, epsilon = 1e-9);
        assert_relative_eq!(impact.normal2, Vector::X, epsilon = 1e-9);
    }

    #[test]
    fn subshape_id_unique() {
        let planet = Planet::new(Arc::new(FlatTerrain::new(2u32.pow(12), 17)), 32, 1.0);
        let stride = planet.triangles_per_chunk();
        assert_eq!(planet.subshape_id(1, 0) - planet.subshape_id(0, 0), stride);
        // The last triangle of one chunk must not alias the first triangle of the next.
        assert!(planet.subshape_id(0, stride - 1) < planet.subshape_id(1, 0));

        let coords = Coords {
            x: 0,
            y: 0,
            face: Face::Pz,
        };
        let (_, data) = planet.get_chunk(&coords);
        let mut seen = vec![false; stride as usize];
        data.map_triangles_in_range(
            UVec2::ZERO,
            UVec2::splat(planet.chunk_resolution - 2),
            planet.chunk_resolution,
            |idx, _| {
                assert!(
                    idx < stride,
                    "triangle index {idx} exceeds triangles_per_chunk {stride}"
                );
                assert!(!seen[idx as usize], "duplicate triangle index {idx}");
                seen[idx as usize] = true;
                true
            },
        );
        assert!(seen.into_iter().all(|x| x));
    }

    #[test]
    fn subshapes_consistent() {
        const PLANET_RADIUS: f64 = 6371e3;
        const DISTANCE: f64 = 10.0;
        let planet = Planet::new(
            Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
            32,
            PLANET_RADIUS,
        );
        // A point well within a single triangle, away from chunk and triangle edges.
        let point = Vector::new(PLANET_RADIUS, 123.0, 456.0);
        let (proj, _) = planet.project_local_point_and_get_feature(point);
        let hit = planet
            .cast_local_ray_and_get_normal(
                &Ray {
                    origin: point + Vector::X * DISTANCE,
                    dir: -Vector::X,
                },
                100.0,
                true,
            )
            .expect("hit not found");
        assert_eq!(hit.subshape, proj.subshape);
        assert!(hit.subshape < planet.triangles_per_chunk() * 32);
    }

    #[test]
    fn project_point_finds_neighboring_chunk_cliff_and_handles_extremes() {
        /// Terrain where chunk (1, 0) on Face::Pz is raised by 500 m, creating a vertical cliff
        /// along the shared boundary with chunk (0, 0).
        struct CliffTerrain;
        impl Terrain for CliffTerrain {
            fn sample(&self, coords: &Coords, out: &mut [f32]) {
                let h = if coords.face == Face::Pz && coords.x == 1 && coords.y == 0 {
                    500.0
                } else {
                    0.0
                };
                out.fill(h);
            }
            fn face_resolution(&self) -> u32 {
                2
            }
            fn chunk_resolution(&self) -> u32 {
                5
            }
            fn max_height(&self) -> f32 {
                500.0
            }
            fn min_height(&self) -> f32 {
                0.0
            }
        }

        const RADIUS: f64 = 10_000.0;
        let planet = Planet::new(Arc::new(CliffTerrain), 32, RADIUS);

        // Point slightly inside chunk (0, 0) at height +490 m: the floor directly beneath it is
        // 490 m away, while the raised neighbor chunk (1, 0) is only ~10 m away across the border.
        let pt = Vector::new(-10.0, -5000.0, 10_000.0).normalize() * (RADIUS + 490.0);
        let (proj, _) = planet.project_local_point_and_get_feature(pt);
        let dist = proj.point.distance(pt);
        assert!(
            dist < 50.0,
            "expected projection onto nearby neighbor cliff (< 50 m), got dist={dist}"
        );

        // Origin and high-altitude points must project cleanly without panicking.
        let (origin_proj, _) = planet.project_local_point_and_get_feature(Vector::ZERO);
        assert!(origin_proj.point.length() >= RADIUS * 0.5);

        let high_pt = Vector::new(0.0, 0.0, RADIUS + 100_000.0);
        let (high_proj, _) = planet.project_local_point_and_get_feature(high_pt);
        assert!(high_proj.point.distance(high_pt) < 100_100.0);
    }

    #[test]
    fn no_ghost_normals_on_seams() {
        const PLANET_RADIUS: f64 = 6371e3;
        let planet = Planet::new(
            Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
            32,
            PLANET_RADIUS,
        );
        let coords = Coords {
            x: 2048,
            y: 2048,
            face: Face::Pz,
        };
        let patch = Patch::new(&coords, 2u32.pow(12));

        // Pick an interior quad edge (between quads (4, 4) and (5, 4)), the diagonal seam inside
        // quad (4, 4), a same-face chunk boundary (between chunks (2048, 2048) and (2049, 2048)),
        // and a cross-face cubemap boundary (edge of Face::Pz meeting Face::Px).
        let edge_pt = patch.get(&Vec2::new(5.0 / 16.0, 4.5 / 16.0)).normalize() * PLANET_RADIUS;
        let diag_pt = patch.get(&Vec2::new(4.5 / 16.0, 4.5 / 16.0)).normalize() * PLANET_RADIUS;
        let chunk_seam_pt = patch.get(&Vec2::new(1.0, 4.5 / 16.0)).normalize() * PLANET_RADIUS;
        let face_edge_patch = Patch::new(
            &Coords {
                x: 2u32.pow(12) - 1,
                y: 2048,
                face: Face::Pz,
            },
            2u32.pow(12),
        );
        let face_seam_pt =
            face_edge_patch.get(&Vec2::new(1.0, 4.5 / 16.0)).normalize() * PLANET_RADIUS;
        let ball = Ball { radius: 1.0 };

        for (seam_pt, tangent) in [
            (edge_pt, Vector::X),
            (diag_pt, Vector::X),
            (chunk_seam_pt, Vector::X),
            (face_seam_pt, Vector::new(1.0, 0.0, -1.0).normalize()),
        ] {
            let radial = seam_pt.normalize();
            let center = seam_pt + radial * 0.95 + tangent * 0.2;
            let mut manifolds = Vec::<ContactManifold<(), ()>>::new();
            let mut workspace = None;
            PlanetDispatcher
                .contact_manifolds(
                    &Pose::translation(center.x, center.y, center.z),
                    &planet,
                    &ball,
                    0.0,
                    &mut manifolds,
                    &mut workspace,
                )
                .unwrap();

            let active: Vec<_> = manifolds
                .iter()
                .filter(|m| !m.contacts().is_empty())
                .collect();
            assert!(
                !active.is_empty(),
                "expected contacts near seam at {seam_pt:?}"
            );
            for m in active {
                // On a flat sphere, every contact normal should be nearly radial (no ~12 deg
                // horizontal ghost kick from the adjacent triangle's edge).
                let alignment = m.local_n1.dot(radial);
                assert!(
                    alignment > 0.9999,
                    "ghost collision normal {:?} tilted away from radial {:?} (dot={alignment})",
                    m.local_n1,
                    radial
                );
            }
        }
    }

    #[test]
    fn persistent_manifold_refreshes_subshape_after_eviction() {
        const PLANET_RADIUS: f64 = 6371e3;
        let planet = Planet::new(
            Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
            2,
            PLANET_RADIUS,
        );
        let ball = Ball { radius: 1.0 };
        let pos = Pose::translation(PLANET_RADIUS + 0.1, 500.0, 500.0);
        let mut manifolds = Vec::<ContactManifold<(), ()>>::new();
        let mut workspace = None;

        PlanetDispatcher
            .contact_manifolds(&pos, &planet, &ball, 0.0, &mut manifolds, &mut workspace)
            .unwrap();
        let old_slot = manifolds
            .iter()
            .find(|m| !m.contacts().is_empty())
            .expect("expected initial contact")
            .subshape1
            / planet.triangles_per_chunk();

        // Evict the chunk and occupy its old slot so reloading moves it to the other slot.
        let _ = planet.project_local_point(Vector::new(-PLANET_RADIUS, 0.0, 0.0), false);
        let _ = planet.project_local_point(Vector::new(0.0, PLANET_RADIUS, 0.0), false);

        PlanetDispatcher
            .contact_manifolds(&pos, &planet, &ball, 0.0, &mut manifolds, &mut workspace)
            .unwrap();
        let refreshed = manifolds
            .iter()
            .find(|m| !m.contacts().is_empty())
            .expect("expected persistent contact");
        let new_slot = refreshed.subshape1 / planet.triangles_per_chunk();

        let (proj, _) = planet.project_local_point_and_get_feature(pos.translation);
        let expected_slot = proj.subshape / planet.triangles_per_chunk();
        assert_ne!(old_slot, expected_slot, "chunk should have moved slots");
        assert_eq!(new_slot, expected_slot);
    }

    #[test]
    fn intersection_subshapes() {
        const PLANET_RADIUS: f64 = 6371e3;
        let planet = Planet::new(
            Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
            32,
            PLANET_RADIUS,
        );
        // The first triangle hovers above the surface; the second pierces it.
        let mesh = TriMesh::new(
            vec![
                Vector::new(PLANET_RADIUS + 500.0, -10.0, -10.0),
                Vector::new(PLANET_RADIUS + 500.0, 10.0, -10.0),
                Vector::new(PLANET_RADIUS + 500.0, 0.0, 10.0),
                Vector::new(PLANET_RADIUS - 10.0, -10.0, -10.0),
                Vector::new(PLANET_RADIUS - 10.0, 10.0, -10.0),
                Vector::new(PLANET_RADIUS + 10.0, 0.0, 0.0),
            ],
            vec![[0, 1, 2], [3, 4, 5]],
        )
        .unwrap();

        let planet_first = PlanetDispatcher
            .intersection_test(&Pose::identity(), &planet, &mesh)
            .unwrap();
        assert!(planet_first.intersecting);
        // The mesh's own subshape must survive when the planet's is filled in.
        assert_eq!(planet_first.subshape2, 1);
        assert!(planet_first.subshape1 < planet.triangles_per_chunk() * 32);

        let mesh_first = PlanetDispatcher
            .intersection_test(&Pose::identity(), &mesh, &planet)
            .unwrap();
        assert!(mesh_first.intersecting);
        assert_eq!(mesh_first.subshape1, 1);
        assert!(mesh_first.subshape2 < planet.triangles_per_chunk() * 32);
    }

    #[test]
    fn contact_manifolds_vs_composite_both_orders() {
        const PLANET_RADIUS: f64 = 6371e3;
        let planet = Planet::new(
            Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
            32,
            PLANET_RADIUS,
        );
        let mesh = TriMesh::new(
            vec![
                Vector::new(PLANET_RADIUS - 1.0, -5.0, -5.0),
                Vector::new(PLANET_RADIUS - 1.0, 5.0, -5.0),
                Vector::new(PLANET_RADIUS + 1.0, 0.0, 5.0),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap();

        let mut manifolds_p1 = Vec::<ContactManifold<(), ()>>::new();
        let mut ws_p1 = None;
        PlanetDispatcher
            .contact_manifolds(
                &Pose::identity(),
                &planet,
                &mesh,
                0.0,
                &mut manifolds_p1,
                &mut ws_p1,
            )
            .unwrap();
        let contacts_p1: usize = manifolds_p1.iter().map(|m| m.contacts().len()).sum();
        assert!(contacts_p1 > 0);

        let mut manifolds_p2 = Vec::<ContactManifold<(), ()>>::new();
        let mut ws_p2 = None;
        PlanetDispatcher
            .contact_manifolds(
                &Pose::identity(),
                &mesh,
                &planet,
                0.0,
                &mut manifolds_p2,
                &mut ws_p2,
            )
            .unwrap();
        let contacts_p2: usize = manifolds_p2.iter().map(|m| m.contacts().len()).sum();
        assert!(contacts_p2 > 0);
        for m in manifolds_p2.iter().filter(|m| !m.contacts().is_empty()) {
            assert_eq!(m.subshape1, 0);
            assert!(m.subshape2 < planet.triangles_per_chunk() * 32);
        }
    }

    #[test]
    fn ray_direct() {
        const PLANET_RADIUS: f64 = 6371e3;
        const DISTANCE: f64 = 10.0;
        let planet = Planet::new(
            Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
            32,
            PLANET_RADIUS,
        );
        let hit = planet
            .cast_local_ray_and_get_normal(
                &Ray {
                    origin: Vector::new(PLANET_RADIUS + DISTANCE, 1.0, 1.0),
                    dir: -Vector::X,
                },
                100.0,
                true,
            )
            .expect("hit not found");
        assert_relative_eq!(hit.time_of_impact, DISTANCE, epsilon = 1e-3);
        assert_relative_eq!(hit.normal, Vector::X, epsilon = 1e-3);

        let hit = planet.cast_local_ray_and_get_normal(
            &Ray {
                origin: Vector::new(PLANET_RADIUS + DISTANCE, 1.0, 1.0),
                dir: Vector::X,
            },
            100.0,
            true,
        );
        assert!(hit.is_none());
    }

    #[test]
    fn ray_perp() {
        const PLANET_RADIUS: f64 = 6371e3;
        const DISTANCE: f64 = 10.0;
        let planet = Planet::new(
            Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
            32,
            PLANET_RADIUS,
        );

        for &dir in [Vector::X, Vector::Y, -Vector::X, -Vector::Y].iter() {
            let hit = planet.cast_local_ray_and_get_normal(
                &Ray {
                    origin: Vector::new(1.0, 1.0, PLANET_RADIUS + DISTANCE),
                    dir,
                },
                10000.0,
                true,
            );
            assert!(hit.is_none());
        }
    }

    #[test]
    fn ray_glancing() {
        const PLANET_RADIUS: f64 = 6371e3;
        const DISTANCE: f64 = 1000.0;
        let planet = Planet::new(
            Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
            32,
            PLANET_RADIUS,
        );
        let ray = Ray {
            origin: Vector::new(1.0, 1.0, PLANET_RADIUS + DISTANCE),
            dir: Vector::new(1.5, 1.6, -0.3).normalize(),
        };
        let hit = planet
            .cast_local_ray_and_get_normal(&ray, 1e5, true)
            .expect("hit not found");
        // Verify time_of_impact is measured from the original ray origin even after crossing
        // chunk boundaries: the hit point must lie on the sphere of radius PLANET_RADIUS.
        assert!(hit.time_of_impact > 5000.0);
        let hit_point = ray.point_at(hit.time_of_impact);
        assert_relative_eq!(hit_point.length(), PLANET_RADIUS, epsilon = 1.0);

        // Casting with a max_toi shorter than the multi-chunk hit distance must return None.
        assert!(planet
            .cast_local_ray_and_get_normal(&ray, hit.time_of_impact - 10.0, true)
            .is_none());
    }

    #[test]
    fn large_sphere_cone_and_origin_query() {
        // Sphere with r/d = 0.7: atan2(0.7, 1) ≈ 35° would miss chunks between 35° and 44.4°
        // (asin(0.7)), whereas asin includes them.
        const RADIUS: f64 = 10.0;
        let planet = Planet::new(Arc::new(FlatTerrain::new(8, 3)), 512, RADIUS);
        let center = Vector::new(RADIUS, 0.0, 0.0);
        let sphere_radius = 7.0;
        let bounds = BoundingSphere::new(center, sphere_radius);
        let aabb = Aabb::from_half_extents(center, Vector::splat(sphere_radius));

        let mut max_angle = 0.0f64;
        planet.map_elements_in_local_sphere(&bounds, &aabb, |_, _, _, tri| {
            for v in [tri.a, tri.b, tri.c] {
                let angle = (v.normalize().dot(Vector::X)).clamp(-1.0, 1.0).acos();
                max_angle = max_angle.max(angle);
            }
            true
        });
        assert!(
            max_angle > (0.7f64).atan(),
            "expected visited triangles past atan2 cone angle, got max_angle={max_angle}"
        );

        // Sphere centered at the origin (distance == 0) must not panic or produce NaN.
        let origin_bounds = BoundingSphere::new(Vector::ZERO, RADIUS + 1.0);
        let origin_aabb = Aabb::from_half_extents(Vector::ZERO, Vector::splat(RADIUS + 1.0));
        let mut count = 0usize;
        planet.map_elements_in_local_sphere(&origin_bounds, &origin_aabb, |_, _, _, _| {
            count += 1;
            true
        });
        assert!(count > 0);
    }

    #[test]
    fn intersects_smoke() {
        const PLANET_RADIUS: f64 = 6371e3;
        let ball = Ball { radius: 1.0 };
        let planet = Planet::new(
            Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
            32,
            PLANET_RADIUS,
        );

        assert!(
            PlanetDispatcher
                .intersection_test(&Pose::translation(PLANET_RADIUS, 0.0, 0.0), &planet, &ball,)
                .unwrap()
                .intersecting
        );
        assert!(
            !PlanetDispatcher
                .intersection_test(
                    &Pose::translation(PLANET_RADIUS + ball.radius * 2.0, 0.0, 0.0),
                    &planet,
                    &ball,
                )
                .unwrap()
                .intersecting
        );
    }

    #[test]
    fn cast_shape_nonlinear_smoke() {
        const PLANET_RADIUS: f64 = 6371e3;
        let ball = Ball { radius: 1.0 };
        let planet = Planet::new(
            Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
            32,
            PLANET_RADIUS,
        );

        let toi = PlanetDispatcher
            .cast_shapes_nonlinear(
                &NonlinearRigidMotion::constant_position(Pose::identity()),
                &planet,
                &NonlinearRigidMotion {
                    start: Pose::translation(PLANET_RADIUS + ball.radius + 0.5, 0.0, 0.0),
                    local_center: Vector::ZERO,
                    linvel: -Vector::X,
                    angvel: Vector::ZERO,
                },
                &ball,
                0.0,
                1.0,
                true,
            )
            .unwrap()
            .expect("no hit");
        assert_eq!(toi.status, ShapeCastStatus::Converged);
        assert_relative_eq!(toi.time_of_impact, 0.5);
        assert_relative_eq!(toi.witness1, Vector::new(PLANET_RADIUS, 0.0, 0.0));
        assert_relative_eq!(toi.witness2, Vector::new(-ball.radius, 0.0, 0.0));
        assert_relative_eq!(toi.normal1, Vector::X);
        assert_relative_eq!(toi.normal2, -Vector::X);

        // Same configuration as above, but too far to hit within the allotted time
        let toi = PlanetDispatcher
            .cast_shapes_nonlinear(
                &NonlinearRigidMotion::constant_position(Pose::identity()),
                &planet,
                &NonlinearRigidMotion {
                    start: Pose::translation(PLANET_RADIUS + ball.radius + 1.5, 0.0, 0.0),
                    local_center: Vector::ZERO,
                    linvel: -Vector::X,
                    angvel: Vector::ZERO,
                },
                &ball,
                0.0,
                1.0,
                true,
            )
            .unwrap();
        assert!(toi.is_none());

        // Flipped argument order (ball as g1, planet as g2) must preserve witness/normal/subshape order
        let toi = PlanetDispatcher
            .cast_shapes_nonlinear(
                &NonlinearRigidMotion {
                    start: Pose::translation(PLANET_RADIUS + ball.radius + 0.5, 0.0, 0.0),
                    local_center: Vector::ZERO,
                    linvel: -Vector::X,
                    angvel: Vector::ZERO,
                },
                &ball,
                &NonlinearRigidMotion::constant_position(Pose::identity()),
                &planet,
                0.0,
                1.0,
                true,
            )
            .unwrap()
            .expect("no hit");
        assert_eq!(toi.status, ShapeCastStatus::Converged);
        assert_relative_eq!(toi.time_of_impact, 0.5);
        assert_relative_eq!(toi.witness1, Vector::new(-ball.radius, 0.0, 0.0));
        assert_relative_eq!(toi.witness2, Vector::new(PLANET_RADIUS, 0.0, 0.0));
        assert_relative_eq!(toi.normal1, -Vector::X);
        assert_relative_eq!(toi.normal2, Vector::X);
        assert_eq!(toi.subshape1, 0);
        assert!(toi.subshape2 < planet.triangles_per_chunk() * 32);

        // Rotating cuboid: horizontal at t=0 and t=1 (above the surface at both endpoints),
        // sweeping vertically into the surface at t=0.5.
        let beam = Cuboid::new(Vector::new(0.2, 5.0, 0.2));
        let toi = PlanetDispatcher
            .cast_shapes_nonlinear(
                &NonlinearRigidMotion::constant_position(Pose::identity()),
                &planet,
                &NonlinearRigidMotion {
                    start: Pose::translation(PLANET_RADIUS + 2.0, 0.0, 0.0),
                    local_center: Vector::ZERO,
                    linvel: Vector::ZERO,
                    angvel: Vector::new(0.0, 0.0, std::f64::consts::PI),
                },
                &beam,
                0.0,
                1.0,
                true,
            )
            .unwrap()
            .expect("rotating beam should hit planet");
        assert!(toi.time_of_impact > 0.0 && toi.time_of_impact < 0.5);
    }

    #[test]
    fn patch_interpolation() {
        let res = 2u32.pow(12);
        let chunk = Coords {
            x: 12,
            y: 47,
            face: Face::Px,
        };
        let patch = Patch::new(&chunk, res);

        // Verify that the corners are consistent. All other points won't be, since
        // `Coords::direction` interpolates on the sphere.
        for coords in [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]] {
            // Exact equality is intended here, as a prerequisite for neighboring patches to be
            // seamless.
            assert_eq!(patch.get(&Vec2::from(coords)), corner(&chunk, res, coords));
        }
    }

    #[test]
    fn patch_projection() {
        let res = 2u32.pow(12);
        let chunk = Coords {
            x: 12,
            y: 47,
            face: Face::Px,
        };
        let patch = Patch::new(&chunk, res);

        let coords = [0.1, 0.4];
        assert_abs_diff_eq!(
            patch.project(&patch.get(&Vec2::from(coords))),
            Vec2::from(coords),
            epsilon = 1e-4
        );

        let coords = [0.9, 0.7];
        assert_abs_diff_eq!(
            patch.project(&patch.get(&Vec2::from(coords))),
            Vec2::from(coords),
            epsilon = 1e-4
        );
    }

    #[test]
    fn patch_projection_2() {
        // Regression test for a case that needs the second quadratic solution
        let patch = Patch {
            a: [1.0, 1.1, 0.0].into(),
            b: [1.0, 1.2, 1.3].into(),
            c: [1.0, -0.1, -0.1].into(),
            d: [1.0, 0.0, 1.0].into(),
        };

        let p = patch.project(&Vector::new(1.0, 0.1, 0.1));
        assert!(p.x >= 0.0 && p.x <= 1.0);
        assert!(p.y >= 0.0 && p.y <= 1.0);
    }

    #[test]
    fn patch_projection_3() {
        // Regression test for a case that needs the second quadratic solution
        let patch = Patch {
            a: [1.0, 2.0, 1.0].into(),
            b: [1.0, 2.0, 2.0].into(),
            c: [1.0, 1.0, 1.0].into(),
            d: [1.0, 1.0, 2.0].into(),
        };

        assert_abs_diff_eq!(
            patch.project(&Vector::new(1.0, 1.1, 1.1)),
            Vec2::new(0.1, 0.9)
        );
        assert_abs_diff_eq!(patch.get(&Vec2::new(0.1, 0.9)), Vector::new(1.0, 1.1, 1.1));
    }

    #[test]
    fn patch_quads_within_edge_cases() {
        let patch = Patch {
            a: [0.0, 0.0, 1.0].into(),
            b: [1.0, 0.0, 1.0].into(),
            c: [0.0, 1.0, 1.0].into(),
            d: [1.0, 1.0, 1.0].into(),
        };

        // Zero-thickness AABB lying directly on the x == 1.0 boundary must not be culled.
        let boundary = Aabb::new(Vector::new(1.0, 0.2, 1.0), Vector::new(1.0, 0.8, 1.0));
        assert!(patch.quad_range_within(&boundary, 5).is_some());

        // AABB with vertices coplanar with the patch (z == 0) or behind the origin (z < 0) must
        // not panic and should fall back to all quads.
        let coplanar = Aabb::new(Vector::new(0.0, 0.0, 0.0), Vector::new(1.0, 1.0, 1.0));
        assert_eq!(
            patch.quad_range_within(&coplanar, 5),
            Some((UVec2::ZERO, UVec2::splat(3)))
        );

        let behind = Aabb::new(Vector::new(0.0, 0.0, -1.0), Vector::new(1.0, 1.0, 1.0));
        assert_eq!(
            patch.quad_range_within(&behind, 5),
            Some((UVec2::ZERO, UVec2::splat(3)))
        );
    }

    #[test]
    fn patch_raycast() {
        const RESOLUTION: u32 = 2;
        const Z: f64 = 1e6;
        // RESOLUTION x RESOLUTION square at z=1
        let patch = Patch {
            a: [0.0, 0.0, Z].into(),
            b: [RESOLUTION as f64, 0.0, Z].into(),
            c: [0.0, RESOLUTION as f64, Z].into(),
            d: [RESOLUTION as f64, RESOLUTION as f64, Z].into(),
        };

        let check_ray =
            |origin: Vector, direction: Vector, expected_quads: &[UVec2], expected_edge| {
                let mut i = 0;
                let result = walk_patch(
                    RESOLUTION,
                    &patch,
                    &Ray::new(origin, direction),
                    100.0,
                    |quad| {
                        let expected =
                            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]].map(|offset| {
                                let q = expected_quads[i].as_dvec2() + Vec2::from(offset);
                                Vector::new(q.x, q.y, Z)
                            });
                        i += 1;
                        for (actual, expected) in quad.corners.into_iter().zip(&expected) {
                            assert_abs_diff_eq!(actual, *expected);
                        }
                        true
                    },
                );
                assert_eq!(result.map(|x| x.0), expected_edge);
            };

        check_ray(
            Vector::new(0.5, 0.5, Z),
            Vector::new(1.0, 0.0, 0.0),
            &[UVec2::new(0, 0), UVec2::new(1, 0)],
            Some(Edge::Px),
        );
        check_ray(
            Vector::new(0.5, 0.5, Z),
            Vector::new(-1.0, 0.0, 0.0),
            &[UVec2::new(0, 0)],
            Some(Edge::Nx),
        );
        check_ray(
            Vector::new(1.5, 0.5, Z),
            Vector::new(-1.0, 0.0, 0.0),
            &[UVec2::new(1, 0), UVec2::new(0, 0)],
            Some(Edge::Nx),
        );
        check_ray(
            Vector::new(1.5, 1.5, Z),
            Vector::new(-1.0, 0.0, 0.0),
            &[UVec2::new(1, 1), UVec2::new(0, 1)],
            Some(Edge::Nx),
        );
        check_ray(
            Vector::new(1.5, 1.5, Z),
            Vector::new(0.0, 1.0, 0.0),
            &[UVec2::new(1, 1)],
            Some(Edge::Py),
        );
        check_ray(
            Vector::new(1.5, 1.5, Z),
            Vector::new(0.0, -1.0, 0.0),
            &[UVec2::new(1, 1), UVec2::new(1, 0)],
            Some(Edge::Ny),
        );
    }
}
