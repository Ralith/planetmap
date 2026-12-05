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

    #[cfg(test)]
    fn sample(&self, coords: &Coords) -> Box<[f32]> {
        let mut samples =
            vec![0.0; self.chunk_resolution as usize * self.chunk_resolution as usize]
                .into_boxed_slice();
        self.terrain.sample(coords, &mut samples[..]);
        samples
    }

    fn get_chunk(&self, coords: &Coords) -> (u32, Arc<ChunkData>) {
        let recycled = {
            let mut cache = self.cache.lock().unwrap();
            if let Some(&slot) = cache.index.get(coords) {
                return (slot, cache.slots.get_mut(slot).clone());
            }
            cache.spare.take()
        };
        let mut data = recycled.unwrap_or_else(|| {
            ChunkData::new_arc(self.chunk_resolution as usize * self.chunk_resolution as usize)
        });
        Arc::get_mut(&mut data)
            .expect("unique chunk buffer")
            .populate(*coords, self.terrain.face_resolution(), &*self.terrain);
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
            data.header.patch.map_triangles_in_range(
                lower,
                upper,
                self.radius,
                self.chunk_resolution,
                &data.samples,
                |index, triangle| {
                    if !triangle_intersects_aabb(&triangle, aabb) {
                        return true;
                    }
                    f(&data, slot, index, &triangle)
                },
            )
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
                    let tris = quad
                        .displace(self.radius, self.chunk_resolution, &data.samples)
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
        seed_data.header.patch.map_triangles_in_range(
            seed_quad,
            seed_quad,
            self.radius,
            self.chunk_resolution,
            &seed_data.samples,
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
            data.header.patch.map_triangles_in_range(
                lower,
                upper,
                self.radius,
                self.chunk_resolution,
                &data.samples,
                |idx, tri| {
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
                },
            );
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

#[derive(Debug, Copy, Clone)]
#[repr(C)]
struct ChunkHeader {
    patch: Patch,
    coords: Coords,
    min: f32,
    max: f32,
}

#[derive(Debug)]
#[repr(C)]
struct ChunkData {
    header: ChunkHeader,
    samples: [f32],
}

impl ChunkData {
    fn new_arc(sample_count: usize) -> Arc<Self> {
        let (layout, samples_offset) = alloc::Layout::new::<ChunkHeader>()
            .extend(alloc::Layout::array::<f32>(sample_count).unwrap())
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
                coords: Coords {
                    x: 0,
                    y: 0,
                    face: Face::Px,
                },
                min: 0.0,
                max: 0.0,
            });
            mem.add(samples_offset)
                .cast::<f32>()
                .write_bytes(0, sample_count);
            let ptr = ptr::slice_from_raw_parts_mut(mem, sample_count) as *mut Self;
            let boxed = Box::from_raw(ptr);
            debug_assert_eq!(alloc::Layout::for_value(&*boxed), layout);
            boxed
        };
        Arc::from(boxed)
    }

    fn populate(&mut self, coords: Coords, face_resolution: u32, terrain: &dyn Terrain) {
        terrain.sample(&coords, &mut self.samples);
        let mut iter = self.samples.iter().copied();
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
        self.header = ChunkHeader {
            patch: Patch::new(&coords, face_resolution),
            coords,
            min,
            max,
        };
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
    // TODO: Raycast vs. minkowski sum of chunk bounds and bounding sphere?
    let (pos_planet_other, vel_in_planet) = if flipped {
        let pos_planet_other = pos12.inverse();
        (pos_planet_other, -(pos_planet_other.rotation * vel12))
    } else {
        (*pos12, vel12)
    };
    let start_aabb = other.compute_aabb(&pos_planet_other);
    let initial_aabb = {
        let end = start_aabb.transform_by(&Pose::from_translation(
            options.max_time_of_impact * vel_in_planet,
        ));
        start_aabb.merged(&end)
    };
    let mut swept_aabb = initial_aabb;
    let mut options = options;
    let mut closest = None::<ShapeCastHit>;
    planet.map_elements_in_local_sphere(
        &initial_aabb.bounding_sphere(),
        &initial_aabb,
        |_, slot, index, triangle| {
            if !triangle_intersects_aabb(triangle, &swept_aabb) {
                return true;
            }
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
                    options.max_time_of_impact = impact.time_of_impact;
                    let end = start_aabb.transform_by(&Pose::from_translation(
                        options.max_time_of_impact * vel_in_planet,
                    ));
                    swept_aabb = start_aabb.merged(&end);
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
    // TODO: Select chunks/triangles more conservatively, as discussed in compute_toi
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
    let initial_aabb = compute_swept_aabb(end_time);
    let mut swept_aabb = initial_aabb;
    let mut end_time = end_time;
    let mut closest = None::<ShapeCastHit>;
    planet.map_elements_in_local_sphere(
        &initial_aabb.bounding_sphere(),
        &initial_aabb,
        |_, slot, index, triangle| {
            if !triangle_intersects_aabb(triangle, &swept_aabb) {
                return true;
            }
            let impact = if flipped {
                dispatcher.cast_shapes_nonlinear(
                    motion_other,
                    other,
                    motion_planet,
                    triangle,
                    start_time,
                    end_time,
                    stop_at_penetration,
                )
            } else {
                dispatcher.cast_shapes_nonlinear(
                    motion_planet,
                    triangle,
                    motion_other,
                    other,
                    start_time,
                    end_time,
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
                        if impact.time_of_impact < end_time {
                            end_time = impact.time_of_impact;
                            swept_aabb = compute_swept_aabb(end_time);
                        }
                        if impact.time_of_impact <= start_time {
                            return false;
                        }
                    }
                }
            }
            true
        },
    );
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

    #[cfg(test)]
    fn quads(&self, chunk_resolution: u32) -> impl Iterator<Item = Quad> + '_ {
        let quad_resolution = chunk_resolution - 1;
        (0..quad_resolution).flat_map(move |y| {
            (0..quad_resolution).map(move |x| Quad::new(self, quad_resolution, UVec2::new(x, y)))
        })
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

    /// Invoke `f` on every triangle in the inclusive quad range `[lower, upper]`, deduplicating
    /// vertex interpolation and normalization across shared quad corners.
    ///
    /// Returns `false` if `f` requested early exit.
    fn map_triangles_in_range(
        &self,
        lower: UVec2,
        upper: UVec2,
        radius: f64,
        chunk_resolution: u32,
        samples: &[f32],
        mut f: impl FnMut(u32, Triangle) -> bool,
    ) -> bool {
        let quad_resolution = chunk_resolution - 1;
        let inv_quad_res = 1.0 / f64::from(quad_resolution);

        // Fast path for a single quad: avoid filling a vertex grid buffer.
        if lower == upper {
            let quad = Quad::new(self, quad_resolution, lower);
            let base_idx = quad.index(chunk_resolution) << 1;
            for (i, tri) in quad
                .displace(radius, chunk_resolution, samples)
                .triangles()
                .into_iter()
                .enumerate()
            {
                if !f(base_idx | i as u32, tri) {
                    return false;
                }
            }
            return true;
        }

        let vx_count = (upper.x - lower.x + 2) as usize;
        let vy_count = (upper.y - lower.y + 2) as usize;

        const STACK_ROW_CAP: usize = 65;
        let mut stack_buf = [Vector::ZERO; STACK_ROW_CAP * 2];
        let mut heap_buf;
        let (mut prev_row, mut curr_row): (&mut [Vector], &mut [Vector]) =
            if vx_count <= STACK_ROW_CAP {
                let (a, b) = stack_buf.split_at_mut(STACK_ROW_CAP);
                (&mut a[..vx_count], &mut b[..vx_count])
            } else {
                heap_buf = vec![Vector::ZERO; vx_count * 2];
                heap_buf.split_at_mut(vx_count)
            };

        let fill_row = |sy: u32, row: &mut [Vector]| {
            let py = f64::from(sy) * inv_quad_res;
            let sample_row = (sy * chunk_resolution) as usize;
            for (dx, dst) in row.iter_mut().enumerate() {
                let sx = lower.x + dx as u32;
                let dir = self.get(&Vec2::new(f64::from(sx) * inv_quad_res, py));
                let displacement = samples[sample_row + sx as usize];
                *dst = dir.normalize() * (radius + f64::from(displacement));
            }
        };

        fill_row(lower.y, prev_row);
        for dy in 0..(vy_count - 1) {
            let y = lower.y + dy as u32;
            fill_row(y + 1, curr_row);
            for dx in 0..(vx_count - 1) {
                let x = lower.x + dx as u32;
                let quad = DisplacedQuad {
                    corners: [
                        prev_row[dx],
                        prev_row[dx + 1],
                        curr_row[dx],
                        curr_row[dx + 1],
                    ],
                    flip: should_flip_quad(samples, chunk_resolution, x, y),
                };
                let base_idx = (y * quad_resolution + x) << 1;
                for (i, tri) in quad.triangles().into_iter().enumerate() {
                    if !f(base_idx | i as u32, tri) {
                        return false;
                    }
                }
            }
            std::mem::swap(&mut prev_row, &mut curr_row);
        }

        true
    }

    #[cfg(test)]
    fn triangles<'a>(
        &'a self,
        radius: f64,
        chunk_resolution: u32,
        samples: &'a [f32],
    ) -> impl Iterator<Item = (u32, Triangle)> + 'a {
        self.quads(chunk_resolution).flat_map(move |quad| {
            let index = quad.index(chunk_resolution);
            quad.displace(radius, chunk_resolution, samples)
                .triangles()
                .into_iter()
                .enumerate()
                .map(move |(i, tri)| ((index << 1) | i as u32, tri))
        })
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

    fn displace(&self, radius: f64, chunk_resolution: u32, chunk_samples: &[f32]) -> DisplacedQuad {
        let offsets = [[0, 0], [1, 0], [0, 1], [1, 1]];
        let mut result = self.corners;
        for (v, offset) in result.iter_mut().zip(offsets) {
            let sample = self.position + UVec2::from(offset);
            let displacement = chunk_samples[(sample.y * chunk_resolution + sample.x) as usize];
            *v = v.normalize() * (radius + f64::from(displacement));
        }
        DisplacedQuad {
            corners: result,
            flip: should_flip_quad(
                chunk_samples,
                chunk_resolution,
                self.position.x,
                self.position.y,
            ),
        }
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

#[inline]
fn displaced_vertex(chunk: &ChunkData, radius: f64, chunk_res: u32, vx: u32, vy: u32) -> Vector {
    let inv_quad_res = 1.0 / f64::from(chunk_res - 1);
    let dir = chunk.header.patch.get(&Vec2::new(
        f64::from(vx) * inv_quad_res,
        f64::from(vy) * inv_quad_res,
    ));
    let displacement = chunk.samples[(vy * chunk_res + vx) as usize];
    dir.normalize() * (radius + f64::from(displacement))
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

        let flip = should_flip_quad(&chunk.samples, chunk_res, qx, qy);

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

        let diag_opp =
            displaced_vertex(chunk, self.radius, chunk_res, diag_opp_xy.0, diag_opp_xy.1);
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

        let n_flip = should_flip_quad(&nchunk.samples, chunk_res, nx, ny);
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
        displaced_vertex(nchunk, self.radius, chunk_res, vx, vy)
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
        let samples = planet.sample(&coords);
        let patch = Patch::new(&coords, planet.terrain.face_resolution());
        assert_eq!(
            patch
                .triangles(planet.radius, planet.chunk_resolution, &samples)
                .count(),
            2
        );
        let expected = 1.0 / 3.0f64.sqrt();
        for (_, tri) in patch.triangles(planet.radius, planet.chunk_resolution, &samples) {
            assert!(tri.normal().unwrap().z > 0.0);
            for vert in &[tri.a, tri.b, tri.c] {
                assert!(vert.z > 0.0);
                for coord in vert.to_array() {
                    assert_eq!(coord.abs(), expected);
                }
                assert_relative_eq!(vert.length(), 1.0);
            }
        }

        // Interior vertices of a subdivided chunk should also lie on the sphere.
        let subdivided = Planet::new(Arc::new(FlatTerrain::new(1, 5)), 32, 6371e3);
        let samples = subdivided.sample(&coords);
        let patch = Patch::new(&coords, subdivided.terrain.face_resolution());
        for (_, tri) in patch.triangles(subdivided.radius, subdivided.chunk_resolution, &samples) {
            for vert in [tri.a, tri.b, tri.c] {
                assert_relative_eq!(vert.length(), subdivided.radius, epsilon = 1e-6);
            }
        }
    }

    #[test]
    fn flipped_quad_winding_matches_default() {
        let coords = Coords {
            x: 0,
            y: 0,
            face: Face::Pz,
        };
        let patch = Patch::new(&coords, 1);
        let quad = Quad::new(&patch, 1, UVec2::ZERO);
        let flat_samples = [0.0f32; 4];
        let default_quad = quad.displace(1.0, 2, &flat_samples);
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
        assert_relative_eq!(impact.time_of_impact, DISTANCE - ball.radius);
        assert_relative_eq!(impact.witness1, Vector::new(0.0, ball.radius, 0.0));
        assert_relative_eq!(impact.witness2, Vector::new(PLANET_RADIUS, 0.0, 0.0));
        assert_relative_eq!(impact.normal1, Vector::Y);
        assert_relative_eq!(impact.normal2, Vector::X);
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
        let samples = planet.sample(&coords);
        let patch = Patch::new(&coords, planet.terrain.face_resolution());
        let mut seen = vec![false; stride as usize];
        for (idx, _) in patch.triangles(planet.radius, planet.chunk_resolution, &samples) {
            assert!(
                idx < stride,
                "triangle index {idx} exceeds triangles_per_chunk {stride}"
            );
            assert!(!seen[idx as usize], "duplicate triangle index {idx}");
            seen[idx as usize] = true;
        }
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
