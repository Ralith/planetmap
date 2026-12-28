use hashbrown::{HashMap, HashSet};
use std::ops::{Index, IndexMut};

use slab::Slab;

use crate::cubemap::{Edge, Face};
use crate::Chunk;

struct Slot {
    chunk: Chunk,
    bounds: SubdivisionBounds,
    /// Whether the slot is ready for reading
    ready: bool,
    /// Sequence number of the most recent frame this slot was visited in, or 0 if never visited
    in_frame: u32,
    /// Sequence number of the most recent view walk in which this slot was rendered (`walk_id`)
    /// or subdivided (`walk_id + 1`), or 0 if never visited
    rendered_in_walk: u32,
}

#[derive(Debug, Clone)]
pub struct Config {
    /// Upper bound for `Neighborhood` fields
    ///
    /// Should be set to the base 2 logarithm of the number of quads along the edge of a chunk to
    /// reduce stitching artifacts across extreme LoD boundaries.
    pub max_neighbor_delta: u8,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_neighbor_delta: u8::MAX,
        }
    }
}

/// Minimum [`Lod::split_factor`] that keeps LoD deltas across chunk edges at most 1.
///
/// Equals `1.30 * sqrt(2.5) ≈ 2.0555`, just above the ~2.027 analytical minimum on the warped
/// cubemap.
///
/// Callers using continuous distance-based geomorphing may want a higher value (for example
/// `>= 3.0`) so that their vertex morph ramp `[d_start, d_end]` fits cleanly between a child
/// chunk's outer corner distance and its parent's inner corner distance.
pub const MIN_UNIT_DELTA_SPLIT_FACTOR: f64 = 2.055_480_479_109_446_6;

/// Distance-based LoD parameters for a [`View`].
///
/// # Split predicate
///
/// A chunk at `depth < max_depth` subdivides if and only if the squared Euclidean distance from
/// its unit-sphere center (`chunk.origin::<f64>()`) to `origin` is at most
/// `split_factor^2 * chunk.spherical_area()` (equivalently,
/// `||center - origin|| <= split_factor * sqrt(chunk.spherical_area())`).
///
/// ## Geomorphing bounds
///
/// Writing `width = sqrt(chunk.spherical_area())`, the split test is center-based with
/// threshold `R = split_factor * width`, and every point on a chunk lies within
/// `r_max <= Chunk::MAX_CORNER_RATIO * width` of its center:
///
/// - When a parent chunk at depth `d - 1` does **not** subdivide, every point on it is at
///   distance at least
///   `R_parent - r_max_parent >= (split_factor - Chunk::MAX_CORNER_RATIO) * width_parent`,
///   which is at least
///   `(split_factor - Chunk::MAX_CORNER_RATIO) * edge_length(d - 1) * Chunk::MIN_WIDTH_FACTOR`.
/// - When a child chunk at depth `d` **does** subdivide, every point on it is at distance at
///   most
///   `R_child + r_max_child <= (split_factor + Chunk::MAX_CORNER_RATIO) * width_child`,
///   which is at most
///   `(split_factor + Chunk::MAX_CORNER_RATIO) * edge_length(d) * Chunk::MAX_WIDTH_FACTOR`.
///
/// Placing a vertex morph ramp `[d_start, d_end]` for depth `d` inside
/// `[R_child + r_max_child, R_parent - r_max_parent]` guarantees that vertices finish morphing
/// before their parent merges and remain unmorphed while their own chunk is subdivided. For a
/// tighter local-scale ramp evaluated at each vertex or corner direction `dir`, use
/// `cubemap::area_factor(&dir).sqrt()` ([`crate::cubemap::area_factor`]) in place of the
/// global `MIN_WIDTH_FACTOR` / `MAX_WIDTH_FACTOR` bounds.
#[derive(Debug, Copy, Clone)]
pub struct Lod {
    /// Camera position in planet-centered unit-sphere coordinates.
    pub origin: na::Point3<f64>,
    /// Subdivision distance threshold in units of `sqrt(chunk.spherical_area())`.
    ///
    /// Larger values subdivide farther from `origin`, increasing detail and slot usage as
    /// `O(split_factor^2)` per depth. Values below `~2.027` may produce LoD deltas greater
    /// than 1 across chunk edges; use at least [`MIN_UNIT_DELTA_SPLIT_FACTOR`] to keep edge
    /// LoD deltas `<= 1`.
    pub split_factor: f64,
}

/// A spherical cap (circle on the unit sphere) defined by a center direction and angular radius.
#[derive(Debug, Copy, Clone)]
pub struct SphericalCap {
    /// Center direction of the cap on the unit sphere.
    pub direction: na::Unit<na::Vector3<f64>>,
    /// Angular radius of the cap in radians.
    pub half_angle: f64,
}

impl SphericalCap {
    /// Compute a bounding cap covering everything visible above the unit-sphere horizon from
    /// `origin`, accounting for features up to `max_height` above the unit sphere (i.e. radius
    /// `1.0 + max_height`).
    ///
    /// Assumes the planet occludes everything behind a sphere of radius `1.0`; if terrain can dip
    /// below `1.0`, scale `origin` and `max_height` relative to the minimum occluding radius.
    ///
    /// Returns `None` if `origin` is at the planet center, `max_height` is `NaN`, or the
    /// resulting cap covers the entire sphere.
    pub fn horizon(origin: na::Point3<f64>, max_height: f64) -> Option<Self> {
        if max_height.is_nan() {
            return None;
        }
        let (direction, r) = na::Unit::try_new_and_get(origin.coords, 0.0)?;
        let camera_angle = (1.0 / r.max(1.0)).acos();
        let feature_angle = (1.0 / (1.0 + max_height.max(0.0))).acos();
        let half_angle = camera_angle + feature_angle;
        if half_angle >= std::f64::consts::PI || half_angle.is_nan() {
            return None;
        }
        Some(Self {
            direction,
            half_angle,
        })
    }
}

/// Parameters for updating a [`View`], determining which chunks are selected.
#[derive(Debug, Copy, Clone)]
pub struct ViewParams {
    /// Maximum quadtree depth to subdivide to.
    pub max_depth: u8,
    /// Optional distance-based LoD.
    ///
    /// When `Some`, chunks subdivide based on distance to `origin` and `split_factor`. When
    /// `None`, all chunks within `bounds` (or the full sphere) subdivide uniformly to `max_depth`.
    pub lod: Option<Lod>,
    /// Optional bounding spherical cap.
    ///
    /// When `Some`, chunks outside the cap are culled (neither rendered nor transferred). When
    /// `None`, the entire sphere is covered.
    pub bounds: Option<SphericalCap>,
}

/// Lower bound on the local spherical surface area factor on `[-1, 1]^2`, attained at face edge
/// midpoints `(±1, 0)` and `(0, ±1)` where it equals ~0.4630495.
const MIN_AREA_FACTOR: f64 = Chunk::MIN_WIDTH_FACTOR * Chunk::MIN_WIDTH_FACTOR;

/// Upper bound on the bounding-cap angular radius (in radians) of any chunk at `depth`.
#[inline]
fn max_chunk_radius(depth: u8) -> f64 {
    // Upper bound on `2^depth * r_max(depth)` for chunk bounding-cap radii; approaches
    // `sqrt(2/3) * dwarp(1) ≈ 1.434316` near cube corners.
    const MAX_RADIUS_SCALE: f64 = 1.435;
    // Exact bounding-cap radius of a depth-0 root face: acos(1 / sqrt(3)).
    const ROOT_RADIUS: f64 = 0.955_316_618_124_509_3;
    (MAX_RADIUS_SCALE * 2.0_f64.powi(-i32::from(depth))).min(ROOT_RADIUS)
}

/// Upper bound on the number of slots needed for a single view with the given `max_depth`,
/// optional `split_factor` (`None` for uniform `max_depth`), and optional bounding cap
/// `half_angle` in radians (`None` for the full sphere), independent of camera position (at or
/// above the unit sphere's surface) and cap direction.
pub fn slots_needed(max_depth: u8, split_factor: Option<f64>, half_angle: Option<f64>) -> usize {
    if let Some(h) = half_angle {
        if h < 0.0 || h.is_nan() {
            return 0;
        }
    }

    let cap_slots = |d: u8, level_cap: usize| -> usize {
        let Some(h) = half_angle else {
            return level_cap;
        };
        let bound_angle = h + 2.0 * max_chunk_radius(d);
        if bound_angle >= std::f64::consts::PI {
            level_cap
        } else {
            let sin_half = (0.5 * bound_angle).sin();
            let cap_area = 4.0 * std::f64::consts::PI * sin_half * sin_half;
            let min_chunk_area = MIN_AREA_FACTOR * 4.0_f64.powi(1 - i32::from(d));
            let count = (cap_area / min_chunk_area).ceil();
            if count >= level_cap as f64 {
                level_cap
            } else {
                count as usize
            }
        }
    };

    // Depth 0: root faces intersecting the cap (or all 6 when unbounded).
    let mut total_slots = cap_slots(0, 6);
    if max_depth == 0 {
        return total_slots;
    }

    if let Some(k) = split_factor {
        if k <= 0.0 || k.is_nan() {
            return total_slots;
        }
    }

    // For each parent depth `d < max_depth`, every subdivided parent keeps all 4 of its children
    // resident (including out-of-bounds siblings under a bounded view, to prevent ancestor
    // collapse when the view moves). Thus at most `4 * parents` slots are used at depth `d + 1`,
    // where `parents` is bounded by `cap_slots(d)` and, when `split_factor` is `Some`, by the
    // Archimedes hat-box distance bound `PI * r_bound^2 / (MIN_AREA_FACTOR * L_d^2)`.
    for d in 0..max_depth {
        let parent_cap = 6usize.checked_shl(2 * u32::from(d)).unwrap_or(usize::MAX);
        let cap_parents = cap_slots(d, parent_cap);
        let parents = match split_factor {
            None => cap_parents,
            Some(split_factor) => {
                let edge_length = 2.0_f64.powi(1 - i32::from(d));
                let r_center = split_factor * edge_length * Chunk::MAX_WIDTH_FACTOR;
                let c_max = 2.0 * (0.5 * max_chunk_radius(d)).sin();
                let r_bound = (r_center + c_max).min(2.0);
                let cap_area = std::f64::consts::PI * r_bound * r_bound;
                let min_chunk_area = MIN_AREA_FACTOR * edge_length * edge_length;
                let count = (cap_area / min_chunk_area).floor();
                let dist_parents = if count >= parent_cap as f64 {
                    parent_cap
                } else {
                    count as usize
                };
                dist_parents.min(cap_parents)
            }
        };
        total_slots = total_slots.saturating_add(parents.saturating_mul(4));
    }
    total_slots
}

/// Renderable chunk list for a single view
#[derive(Debug, Default, Clone)]
pub struct View {
    render: Vec<(Chunk, Neighborhood, u32)>,
}

impl View {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a `View` with preallocated capacity for `slots` renderable chunks
    pub fn with_capacity(slots: usize) -> Self {
        Self {
            render: Vec::with_capacity(slots),
        }
    }

    /// Chunks that can be rendered immediately, with their LoD neighborhood and slot index
    ///
    /// Returned slot indices remain valid to read until the next [`Manager::update`].
    #[inline]
    pub fn renderable(&self) -> &[(Chunk, Neighborhood, u32)] {
        &self.render
    }
}

/// Helper for streaming `Chunk`-oriented LoD into a fixed-size cache
pub struct Manager {
    chunks: Slab<Slot>,
    index: HashMap<Chunk, u32>,
    /// Deduplication set for transfer requests when multiple views are updated in a single pass
    requested: HashSet<Chunk>,
    /// Scratch buffer of eviction candidates `(in_frame, Reverse(depth), slot_idx)` reused across
    /// updates to select the oldest (and deepest, on ties) unused slots without per-frame allocation
    evict: Vec<(u32, std::cmp::Reverse<u8>, u32)>,
    config: Config,
    /// Frame counter used to update `Slot.in_frame` (1-indexed so 0 represents "never visited")
    frame: u32,
    /// Per-view walk counter used to update `Slot.rendered_in_walk` (2-indexed, step 2)
    walk: u32,
}

impl Manager {
    /// Create a manager for a cache of `slots` slots
    pub fn new(slots: usize, config: Config) -> Self {
        Self {
            chunks: Slab::with_capacity(slots),
            index: HashMap::with_capacity(slots),
            requested: HashSet::new(),
            evict: Vec::new(),
            config,
            frame: 1,
            walk: 2,
        }
    }

    /// Begin an update pass to compute renderable chunks for one or more [`View`]s, and to collect
    /// unavailable chunks needed for target quality into `transfer`.
    ///
    /// Call [`Update::view`] for each active view. When the returned [`Update`] handle is dropped
    /// (or [`Update::finish`] is called), unused slots are evicted and `transfer` is sorted by
    /// depth and truncated to available cache capacity.
    pub fn update<'m, 't>(&'m mut self, transfer: &'t mut Vec<Chunk>) -> Update<'m, 't> {
        transfer.clear();
        self.requested.clear();
        Update {
            manager: Some(self),
            transfer,
            view_count: 0,
        }
    }

    /// Allocate a slot for writing
    ///
    /// Determines where in the cache to transfer chunk data to. Returns `None` if the cache is
    /// full.
    pub fn allocate(&mut self, chunk: Chunk) -> Option<u32> {
        if self.chunks.len() == self.chunks.capacity() {
            return None;
        }
        let slot = self.chunks.insert(Slot {
            chunk,
            bounds: SubdivisionBounds::new(&chunk),
            ready: false,
            in_frame: 0,
            rendered_in_walk: 0,
        }) as u32;
        let old = self.index.insert(chunk, slot);
        debug_assert!(
            old.is_none(),
            "a slot has already been allocated for this chunk"
        );
        Some(slot)
    }

    /// Indicate that a previously `allocate`d slot can now be safely read or reused
    pub fn release(&mut self, slot: u32) {
        debug_assert!(
            !self.chunks[slot as usize].ready,
            "slot must be allocated to be released"
        );
        self.chunks[slot as usize].ready = true;
    }

    /// Look up the readable slot associated with `chunk`, if any
    ///
    /// Guaranteed to return `Some` for any chunk returned from [`View::renderable`] and its
    /// ancestors from the most recent [`Manager::update`]. Returned slots remain valid to read
    /// until the next [`Manager::update`].
    pub fn get(&self, chunk: &Chunk) -> Option<u32> {
        self.index
            .get(chunk)
            .copied()
            .filter(|&slot| self.chunks[slot as usize].ready)
    }

    fn next_walk_id(&mut self) -> u32 {
        if let Some(next) = self.walk.checked_add(2) {
            let id = self.walk;
            self.walk = next;
            id
        } else {
            for (_, slot) in self.chunks.iter_mut() {
                slot.rendered_in_walk = 0;
            }
            self.walk = 4;
            2
        }
    }

    fn advance_frame(&mut self) {
        match self.frame.checked_add(1) {
            Some(next) => self.frame = next,
            None => {
                for (_, slot) in self.chunks.iter_mut() {
                    slot.in_frame = 0;
                }
                self.frame = 1;
            }
        }
    }

    #[inline]
    fn record_miss(&mut self, chunk: Chunk, dedup: bool, transfers: &mut Vec<Chunk>) {
        if !dedup || self.requested.insert(chunk) {
            transfers.push(chunk);
        }
    }

    fn walk(
        &mut self,
        view: &mut View,
        params: ViewParams,
        dedup: bool,
        transfers: &mut Vec<Chunk>,
    ) {
        view.render.clear();
        let cap = match params.bounds {
            Some(cap) if cap.half_angle < 0.0 || cap.half_angle.is_nan() => return,
            Some(cap) => Some(CapBounds::new(cap, params.max_depth)),
            None => None,
        };

        // Even IDs mark rendered leaf chunks; `walk_id + 1` marks subdivided internal nodes so
        // the neighborhood pass can stop immediately upon hitting a subdivided neighbor/ancestor.
        let walk_id = self.next_walk_id();
        let (origin, split_factor_sq, effective_max_depth, check_distance) = match params.lod {
            Some(lod) if lod.split_factor > 0.0 => (
                lod.origin,
                lod.split_factor * lod.split_factor,
                params.max_depth,
                true,
            ),
            Some(lod) => (lod.origin, 0.0, 0, true),
            None => (na::Point3::origin(), 0.0, params.max_depth, false),
        };
        let ctx = WalkContext {
            origin,
            split_factor_sq,
            max_depth: effective_max_depth,
            walk_id,
            dedup,
        };
        let mut needs_neighborhood = false;

        match (&cap, check_distance) {
            (None, true) => self.walk_roots::<_, true>(
                &ctx,
                &Unbounded,
                &mut needs_neighborhood,
                view,
                transfers,
            ),
            (None, false) => self.walk_roots::<_, false>(
                &ctx,
                &Unbounded,
                &mut needs_neighborhood,
                view,
                transfers,
            ),
            (Some(cap), true) => {
                self.walk_roots::<_, true>(&ctx, cap, &mut needs_neighborhood, view, transfers)
            }
            (Some(cap), false) => {
                self.walk_roots::<_, false>(&ctx, cap, &mut needs_neighborhood, view, transfers)
            }
        }

        if !needs_neighborhood {
            return;
        }

        // Compute the neighborhood of each rendered chunk in this view.
        const CORNER_EDGES: [(Edge, Edge); 4] = [
            (Edge::Nx, Edge::Ny),
            (Edge::Px, Edge::Ny),
            (Edge::Nx, Edge::Py),
            (Edge::Px, Edge::Py),
        ];
        for &mut (chunk, ref mut neighborhood, _) in &mut view.render {
            let mut edge_lod = [CornerLod::Same; 4];
            for (edge, neighbor) in Edge::iter().zip(chunk.neighbors().iter()) {
                for x in neighbor.path() {
                    let slot = match self.index.get(&x) {
                        None => continue,
                        Some(&x) => x,
                    };
                    let state = &self.chunks[slot as usize];
                    if state.rendered_in_walk == walk_id {
                        let delta = chunk.depth - x.depth;
                        if delta > 0 {
                            neighborhood[edge] = delta.min(self.config.max_neighbor_delta);
                            edge_lod[edge as usize] = CornerLod::Coarser;
                        }
                        break;
                    } else if state.rendered_in_walk == walk_id + 1 {
                        if x.depth == chunk.depth {
                            edge_lod[edge as usize] = CornerLod::Finer;
                        }
                        break;
                    }
                }
            }

            let mut corners = [CornerLod::Same; 4];
            let mut any_non_coarser = false;
            for (i, &(e0, e1)) in CORNER_EDGES.iter().enumerate() {
                let lod = edge_lod[e0 as usize].merge(edge_lod[e1 as usize]);
                corners[i] = lod;
                any_non_coarser |= lod != CornerLod::Coarser;
            }

            if any_non_coarser {
                for (i, diag) in chunk.diagonal_neighbors().into_iter().enumerate() {
                    if corners[i] == CornerLod::Coarser {
                        continue;
                    }
                    let Some(diag) = diag else {
                        continue;
                    };
                    for x in diag.path() {
                        let slot = match self.index.get(&x) {
                            None => continue,
                            Some(&x) => x,
                        };
                        let state = &self.chunks[slot as usize];
                        if state.rendered_in_walk == walk_id {
                            if x.depth < chunk.depth {
                                corners[i] = CornerLod::Coarser;
                            }
                            break;
                        } else if state.rendered_in_walk == walk_id + 1 {
                            if x.depth == chunk.depth {
                                corners[i] = corners[i].merge(CornerLod::Finer);
                            }
                            break;
                        }
                    }
                }
            }

            for (i, &lod) in corners.iter().enumerate() {
                if lod != CornerLod::Same {
                    neighborhood.corners.set(i, lod);
                }
            }
        }
    }

    fn walk_roots<B: Bounds, const CHECK_DISTANCE: bool>(
        &mut self,
        ctx: &WalkContext,
        bounds: &B,
        needs_neighborhood: &mut bool,
        view: &mut View,
        transfers: &mut Vec<Chunk>,
    ) {
        let depth_state = bounds.depth_state(0);
        for chunk in Face::iter().map(Chunk::root) {
            let slot = self.index.get(&chunk).copied();
            if !bounds.intersects(self, &chunk, slot, depth_state) {
                continue;
            }
            let state = ChunkState {
                chunk,
                slot,
                renderable: slot.is_some_and(|idx| self.chunks[idx as usize].ready),
            };
            self.walk_chunk::<B, CHECK_DISTANCE>(
                ctx,
                bounds,
                needs_neighborhood,
                view,
                transfers,
                state,
            );
        }
    }

    /// Walk the quadtree below `chunk`, recording chunks to render and transfer.
    fn walk_chunk<B: Bounds, const CHECK_DISTANCE: bool>(
        &mut self,
        ctx: &WalkContext,
        bounds: &B,
        needs_neighborhood: &mut bool,
        view: &mut View,
        transfers: &mut Vec<Chunk>,
        chunk: ChunkState,
    ) {
        // If this chunk is already associated with a cache slot, preserve that slot; otherwise,
        // tell the caller we want it.
        let sub_bounds = if let Some(idx) = chunk.slot {
            let slot = &mut self.chunks[idx as usize];
            slot.in_frame = self.frame;
            Some(slot.bounds)
        } else {
            self.record_miss(chunk.chunk, ctx.dedup, transfers);
            None
        };

        let subdivide = chunk.chunk.depth < ctx.max_depth
            && (!CHECK_DISTANCE || {
                let sub_bounds = sub_bounds.unwrap_or_else(|| SubdivisionBounds::new(&chunk.chunk));
                sub_bounds.contains(&ctx.origin, ctx.split_factor_sq)
            });
        if !subdivide {
            if chunk.renderable {
                let slot_idx = chunk.slot.unwrap();
                self.chunks[slot_idx as usize].rendered_in_walk = ctx.walk_id;
                view.render
                    .push((chunk.chunk, Neighborhood::default(), slot_idx));
                *needs_neighborhood |= chunk.chunk.depth < ctx.max_depth;
            }
            return;
        }

        let children = chunk.chunk.children();
        let depth_state = bounds.depth_state(chunk.chunk.depth + 1);
        let mut child_slots = [None; 4];
        let mut visible_mask = 0u8;
        let mut all_children_ready = chunk.renderable;

        // Under a bounded view, require all 4 children of a subdividing parent to be resident and
        // ready — even out-of-bounds siblings — while only recursing into / rendering visible ones.
        // If out-of-bounds siblings were skipped here, a moving cap that first overlaps an unloaded
        // sibling would flip readiness to false and collapse the coarse parent (wiping out its
        // already-loaded fine subtree inside the visible region and causing depth-delta > 1 snaps)
        // until that sibling finishes streaming.
        for (i, (&child, dst)) in children.iter().zip(child_slots.iter_mut()).enumerate() {
            let slot = self.index.get(&child).copied();
            if !B::IS_UNBOUNDED && bounds.intersects(self, &child, slot, depth_state) {
                visible_mask |= 1 << i;
            }
            all_children_ready &= slot.is_some_and(|x| self.chunks[x as usize].ready);
            *dst = slot;
        }
        if !B::IS_UNBOUNDED && visible_mask == 0 {
            return;
        }

        let before_render_len = view.render.len();
        if chunk.renderable && !all_children_ready {
            let slot_idx = chunk.slot.unwrap();
            self.chunks[slot_idx as usize].rendered_in_walk = ctx.walk_id;
            view.render
                .push((chunk.chunk, Neighborhood::default(), slot_idx));
            *needs_neighborhood = true;
        }

        for (i, (&child, &slot)) in children.iter().zip(child_slots.iter()).enumerate() {
            if !B::IS_UNBOUNDED && visible_mask & (1 << i) == 0 {
                // Keep out-of-bounds siblings of a subdivided parent resident/requested at depth
                // `d + 1` without recursing further or rendering them.
                if let Some(idx) = slot {
                    self.chunks[idx as usize].in_frame = self.frame;
                } else {
                    self.record_miss(child, ctx.dedup, transfers);
                }
                continue;
            }
            self.walk_chunk::<B, CHECK_DISTANCE>(
                ctx,
                bounds,
                needs_neighborhood,
                view,
                transfers,
                ChunkState {
                    chunk: child,
                    renderable: all_children_ready,
                    slot,
                },
            );
        }

        // Only mark this node as subdivided in this walk if at least one descendant actually
        // rendered; under a bounded view, all children's subtrees may be culled at deeper levels.
        if chunk.renderable
            && all_children_ready
            && (B::IS_UNBOUNDED || view.render.len() > before_render_len)
        {
            let slot_idx = chunk.slot.unwrap();
            self.chunks[slot_idx as usize].rendered_in_walk = ctx.walk_id + 1;
        }
    }
}

trait Bounds {
    const IS_UNBOUNDED: bool;
    type DepthState: Copy;

    fn depth_state(&self, depth: u8) -> Self::DepthState;
    fn intersects(
        &self,
        mgr: &Manager,
        chunk: &Chunk,
        slot: Option<u32>,
        state: Self::DepthState,
    ) -> bool;
}

struct Unbounded;

impl Bounds for Unbounded {
    const IS_UNBOUNDED: bool = true;
    type DepthState = ();

    #[inline]
    fn depth_state(&self, _: u8) {}

    #[inline]
    fn intersects(&self, _: &Manager, _: &Chunk, _: Option<u32>, _: ()) -> bool {
        true
    }
}

impl Bounds for CapBounds {
    const IS_UNBOUNDED: bool = false;
    type DepthState = f64;

    #[inline]
    fn depth_state(&self, depth: u8) -> f64 {
        self.cos_threshold(depth)
    }

    #[inline]
    fn intersects(
        &self,
        mgr: &Manager,
        chunk: &Chunk,
        slot: Option<u32>,
        cos_threshold: f64,
    ) -> bool {
        if cos_threshold < -1.0 {
            return true;
        }
        let center = match slot {
            Some(idx) => mgr.chunks[idx as usize].bounds.center,
            None => chunk.origin::<f64>().into_inner(),
        };
        center.dot(&self.direction) >= cos_threshold
    }
}

struct CapBounds {
    direction: na::Vector3<f64>,
    half_angle: f64,
    /// Per-depth lower bound `cos(half_angle + max_chunk_radius(d))` on `center.dot(direction)` for
    /// a chunk at depth `d` to intersect the cap, or `-2.0` when the expanded angle is `>= PI` (no
    /// culling).
    cos_thresholds: [f64; 32],
}

impl CapBounds {
    fn new(cap: SphericalCap, max_depth: u8) -> Self {
        let mut cos_thresholds = [-2.0; 32];
        for (d, threshold) in cos_thresholds
            .iter_mut()
            .enumerate()
            .take(usize::from(max_depth).min(31) + 1)
        {
            let angle = cap.half_angle + max_chunk_radius(d as u8);
            if angle < std::f64::consts::PI {
                *threshold = angle.cos();
            }
        }
        Self {
            direction: cap.direction.into_inner(),
            half_angle: cap.half_angle,
            cos_thresholds,
        }
    }

    #[inline]
    fn cos_threshold(&self, depth: u8) -> f64 {
        self.cos_thresholds
            .get(usize::from(depth))
            .copied()
            .unwrap_or_else(|| {
                let angle = self.half_angle + max_chunk_radius(depth);
                if angle >= std::f64::consts::PI {
                    -2.0
                } else {
                    angle.cos()
                }
            })
    }
}

struct WalkContext {
    origin: na::Point3<f64>,
    split_factor_sq: f64,
    max_depth: u8,
    walk_id: u32,
    dedup: bool,
}

/// RAII handle for a single cache update pass across one or more [`View`]s
pub struct Update<'m, 't> {
    manager: Option<&'m mut Manager>,
    transfer: &'t mut Vec<Chunk>,
    view_count: usize,
}

impl<'m, 't> Update<'m, 't> {
    /// Compute the renderable chunks for `view` according to `params`, recording any unavailable
    /// chunks needed for target quality.
    pub fn view(&mut self, view: &mut View, params: ViewParams) {
        let manager = self.manager.as_deref_mut().unwrap();
        // A single quadtree walk visits each chunk at most once, so only pay for transfer
        // deduplication once a second view is added to this update pass.
        let dedup = match self.view_count {
            0 => false,
            1 => {
                manager.requested.extend(self.transfer.iter().copied());
                true
            }
            _ => true,
        };
        self.view_count += 1;
        manager.walk(view, params, dedup, self.transfer);
    }

    /// Finalize the update, evicting unused slots and finalizing the transfer list.
    ///
    /// Returns an iterator over the slot indices evicted during this update. Dropping this handle
    /// performs the same finalization without returning the evicted slots.
    pub fn finish(mut self) -> Evicted<'m> {
        let manager = self.manager.take().unwrap();
        let evict_count = Self::finish_inner(manager, self.transfer);
        Evicted {
            inner: manager.evict[..evict_count].iter(),
        }
    }

    fn finish_inner(manager: &mut Manager, transfer: &mut Vec<Chunk>) -> usize {
        // Make room for transfers by discarding the least-recently-used chunks that we don't
        // currently need, breaking ties by evicting finer (deeper) chunks first.
        let mut available = manager.chunks.capacity() - manager.chunks.len();
        let need = transfer.len().saturating_sub(available);
        let mut evict_count = 0;
        if need > 0 {
            manager.evict.clear();
            for (idx, slot) in manager.chunks.iter() {
                if slot.ready && slot.in_frame != manager.frame {
                    manager.evict.push((
                        slot.in_frame,
                        std::cmp::Reverse(slot.chunk.depth),
                        idx as u32,
                    ));
                }
            }
            evict_count = need.min(manager.evict.len());
            if evict_count > 0 {
                if evict_count < manager.evict.len() {
                    manager.evict.select_nth_unstable(evict_count - 1);
                }
                for &(_, _, idx) in &manager.evict[..evict_count] {
                    let old = manager.chunks.remove(idx as usize);
                    manager.index.remove(&old.chunk);
                }
                available += evict_count;
            }
        }

        // Prioritize transfers by chunk size to minimize uneven LoD and outright missing chunks.
        transfer.sort_unstable_by_key(|t| t.depth);
        transfer.truncate(available);
        manager.advance_frame();
        evict_count
    }
}

impl Drop for Update<'_, '_> {
    fn drop(&mut self) {
        if let Some(manager) = self.manager.take() {
            Self::finish_inner(manager, self.transfer);
        }
    }
}

/// Iterator over slot indices evicted during a cache [`Update`]
#[derive(Debug, Clone)]
pub struct Evicted<'a> {
    inner: std::slice::Iter<'a, (u32, std::cmp::Reverse<u8>, u32)>,
}

impl Iterator for Evicted<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        self.inner.next().map(|&(_, _, idx)| idx)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl DoubleEndedIterator for Evicted<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<u32> {
        self.inner.next_back().map(|&(_, _, idx)| idx)
    }
}

impl ExactSizeIterator for Evicted<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl std::iter::FusedIterator for Evicted<'_> {}

/// Relative LoD of neighboring chunks touching a corner of a rendered chunk in the same [`View`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
#[repr(u8)]
pub enum CornerLod {
    /// All rendered/subdivided neighbors touching this corner are at the same depth (or culled /
    /// absent from this view).
    #[default]
    Same = 0,
    /// At least one edge or diagonal neighbor touching this corner is rendered at a coarser depth
    /// (`neighbor.depth < chunk.depth`). Takes priority over [`Finer`](Self::Finer) if both occur.
    Coarser = 1,
    /// No touching neighbor is coarser, and at least one edge or diagonal neighbor touching this
    /// corner is subdivided finer (`neighbor.depth > chunk.depth`) in this view.
    Finer = 2,
}

impl CornerLod {
    #[inline]
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Coarser, _) | (_, Self::Coarser) => Self::Coarser,
            (Self::Finer, _) | (_, Self::Finer) => Self::Finer,
            (Self::Same, Self::Same) => Self::Same,
        }
    }
}

/// Packed per-corner [`CornerLod`] values for a chunk in row-major `[c00, c10, c01, c11]` order
/// (matching [`Chunk::samples`]`(2)` and [`Chunk::diagonal_neighbors`], i.e.
/// `[(Nx, Ny), (Px, Ny), (Nx, Py), (Px, Py)]`).
#[derive(Copy, Clone, Eq, PartialEq, Default)]
pub struct CornerLods(u8);

impl CornerLods {
    /// Relative LoD of the neighbors touching corner `index` (`0..4`).
    #[inline]
    pub fn get(self, index: usize) -> CornerLod {
        assert!(index < 4, "corner index out of bounds: {index}");
        match (self.0 >> (index * 2)) & 0b11 {
            1 => CornerLod::Coarser,
            2 => CornerLod::Finer,
            _ => CornerLod::Same,
        }
    }

    /// Unpack all 4 corners in row-major `[c00, c10, c01, c11]` order.
    #[inline]
    pub fn to_array(self) -> [CornerLod; 4] {
        std::array::from_fn(|i| self.get(i))
    }

    /// Set the relative LoD for corner `index` (`0..4`).
    #[inline]
    pub fn set(&mut self, index: usize, lod: CornerLod) {
        assert!(index < 4, "corner index out of bounds: {index}");
        let shift = index * 2;
        self.0 = (self.0 & !(0b11 << shift)) | ((lod as u8) << shift);
    }
}

impl From<[CornerLod; 4]> for CornerLods {
    #[inline]
    fn from(corners: [CornerLod; 4]) -> Self {
        let mut packed = Self::default();
        for (i, lod) in corners.into_iter().enumerate() {
            packed.set(i, lod);
        }
        packed
    }
}

impl Index<usize> for CornerLods {
    type Output = CornerLod;

    #[inline]
    fn index(&self, index: usize) -> &CornerLod {
        assert!(index < 4, "corner index out of bounds: {index}");
        match (self.0 >> (index * 2)) & 0b11 {
            1 => &CornerLod::Coarser,
            2 => &CornerLod::Finer,
            _ => &CornerLod::Same,
        }
    }
}

impl std::fmt::Debug for CornerLods {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.to_array()).finish()
    }
}

/// For each edge of a particular chunk, this represents the number of LoD levels higher that chunk
/// is than its neighbor on that edge, along with per-corner neighbor LoD classification for
/// geomorphing.
///
/// Smoothly interpolating across chunk boundaries requires careful attention to these values. In
/// particular, any visualization of chunk data should take care to be continuous at the edge with
/// regard to an adjacent lower-detail level if discontinuities are undesirable. For example,
/// terrain using heightmapped tiles should weld together a subset of the vertices on an edge shared
/// with a lower-detail chunk.
///
/// Edge fields (`nx`, `ny`, `px`, `py`) only represent decreases in LoD (coarser neighbors); it is
/// always the responsibility of the higher-detail chunk to account for neighboring lower-detail
/// chunks. [`corners`](Self::corners) reports [`CornerLod::Coarser`], [`CornerLod::Finer`], or
/// [`CornerLod::Same`] across both edge and diagonal neighbors touching each corner in this view.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub struct Neighborhood {
    /// Decrease in LoD in the local -X direction
    pub nx: u8,
    /// Decrease in LoD in the local -Y direction
    pub ny: u8,
    /// Decrease in LoD in the local +X direction
    pub px: u8,
    /// Decrease in LoD in the local +Y direction
    pub py: u8,
    /// Relative LoD of neighbors touching each corner in row-major `[c00, c10, c01, c11]` order
    pub corners: CornerLods,
}

impl Index<Edge> for Neighborhood {
    type Output = u8;
    fn index(&self, edge: Edge) -> &u8 {
        use Edge::*;
        match edge {
            Nx => &self.nx,
            Ny => &self.ny,
            Px => &self.px,
            Py => &self.py,
        }
    }
}

impl IndexMut<Edge> for Neighborhood {
    fn index_mut(&mut self, edge: Edge) -> &mut u8 {
        use Edge::*;
        match edge {
            Nx => &mut self.nx,
            Ny => &mut self.ny,
            Px => &mut self.px,
            Py => &mut self.py,
        }
    }
}

struct ChunkState {
    chunk: Chunk,
    /// Cache slot associated with this chunk, whether or not it's ready
    slot: Option<u32>,
    /// Whether the subtree at this chunk will be rendered
    renderable: bool,
}

#[derive(Copy, Clone)]
struct SubdivisionBounds {
    center: na::Vector3<f64>,
    /// Local spherical area `edge_length^2 * J` at `center`.
    area: f64,
}

impl SubdivisionBounds {
    fn new(chunk: &Chunk) -> Self {
        let (center, area) = chunk.center_and_area();
        Self { center, area }
    }

    #[inline]
    fn contains(&self, viewpoint: &na::Point3<f64>, split_factor_sq: f64) -> bool {
        (self.center - viewpoint.coords).norm_squared() <= self.area * split_factor_sq
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn needs_subdivision(chunk: &Chunk, viewpoint: &na::Point3<f64>, split_factor: f64) -> bool {
        split_factor > 0.0
            && SubdivisionBounds::new(chunk).contains(viewpoint, split_factor * split_factor)
    }

    fn perspective(origin: na::Point3<f64>, max_depth: u8) -> ViewParams {
        ViewParams {
            max_depth,
            lod: Some(Lod {
                origin,
                split_factor: MIN_UNIT_DELTA_SPLIT_FACTOR,
            }),
            bounds: None,
        }
    }

    fn uniform_cap(
        direction: na::Unit<na::Vector3<f64>>,
        half_angle: f64,
        max_depth: u8,
    ) -> ViewParams {
        ViewParams {
            max_depth,
            lod: None,
            bounds: Some(SphericalCap {
                direction,
                half_angle,
            }),
        }
    }

    fn update_single(
        mgr: &mut Manager,
        view: &mut View,
        params: ViewParams,
        transfers: &mut Vec<Chunk>,
    ) {
        let mut update = mgr.update(transfers);
        update.view(view, params);
    }

    #[test]
    fn transfer_completeness() {
        let mut mgr = Manager::new(2048, Config::default());
        let mut view = View::new();
        let mut transfers = Vec::new();
        let params = perspective(na::Point3::from(na::Vector3::z()), 12);
        update_single(&mut mgr, &mut view, params, &mut transfers);
        assert_eq!(view.renderable().len(), 0);
        for &transfer in &transfers {
            let slot = mgr.allocate(transfer).unwrap();
            mgr.release(slot);
        }
        update_single(&mut mgr, &mut view, params, &mut transfers);
        assert_eq!(transfers.len(), 0);
        assert_ne!(view.renderable().len(), 0);
    }

    #[test]
    fn slots_needed_unbounded() {
        assert_eq!(slots_needed(12, Some(0.0), None), 6);
        assert_eq!(slots_needed(12, Some(-1.0), None), 6);
        assert_eq!(slots_needed(12, Some(f64::NAN), None), 6);
        assert_eq!(slots_needed(0, Some(MIN_UNIT_DELTA_SPLIT_FACTOR), None), 6);
        // Uniform full sphere at depth 2: 6 + 24 + 96 = 126
        assert_eq!(slots_needed(2, None, None), 126);

        let viewpoints = [
            // Cube corner
            na::Point3::from(na::Vector3::new(1.0, 1.0, 1.0).normalize()),
            // Face edge
            na::Point3::from(na::Vector3::new(0.0, 1.0, 1.0).normalize()),
            // Face center
            na::Point3::from(na::Vector3::new(0.0, 0.0, 1.0)),
            // Irregular surface viewpoints
            na::Point3::from(na::Vector3::new(0.2873, 1.0, 1.0).normalize()),
            na::Point3::from(na::Vector3::new(0.66, 0.66, 1.0).normalize()),
            na::Point3::from(na::Vector3::new(0.25, 0.75, 1.0).normalize()),
            na::Point3::from(na::Vector3::new(0.0, 0.99, 1.0).normalize()),
            // High orbit above face center, edge, and corner
            na::Point3::from(na::Vector3::new(0.0, 0.0, 1.0) * 1.5),
            na::Point3::from(na::Vector3::new(0.0, 1.0, 1.0).normalize() * 2.0),
            na::Point3::from(na::Vector3::new(1.0, 1.0, 1.0).normalize() * 3.0),
        ];
        let factors = [
            0.5,
            1.0,
            MIN_UNIT_DELTA_SPLIT_FACTOR,
            MIN_UNIT_DELTA_SPLIT_FACTOR * 1.5,
            MIN_UNIT_DELTA_SPLIT_FACTOR * 2.0,
        ];

        for &split_factor in &factors {
            for max_depth in 0..=10 {
                let needed = slots_needed(max_depth, Some(split_factor), None);
                let mut max_transfers = 0;
                for &viewpoint in &viewpoints {
                    let params = ViewParams {
                        max_depth,
                        lod: Some(Lod {
                            origin: viewpoint,
                            split_factor,
                        }),
                        bounds: None,
                    };
                    // Stream to full convergence in a cache sized strictly to `needed`
                    let mut mgr = Manager::new(needed, Config::default());
                    let mut view = View::new();
                    let mut transfers = Vec::new();
                    update_single(&mut mgr, &mut view, params, &mut transfers);
                    assert!(
                        transfers.len() <= needed,
                        "split_factor={split_factor}, max_depth={max_depth}, viewpoint={viewpoint:?}: needed {needed}, got {}",
                        transfers.len()
                    );
                    max_transfers = max_transfers.max(transfers.len());
                    for chunk in transfers.drain(..) {
                        let slot = mgr.allocate(chunk).unwrap();
                        mgr.release(slot);
                    }
                    update_single(&mut mgr, &mut view, params, &mut transfers);
                    assert!(
                        transfers.is_empty(),
                        "split_factor={split_factor}, max_depth={max_depth}, viewpoint={viewpoint:?}: did not converge in {needed} slots"
                    );
                }
                // Verify the bound stays reasonably tight (within 2.5x of observed max for
                // deep levels at >= default split_factor)
                if max_depth >= 4 && split_factor >= MIN_UNIT_DELTA_SPLIT_FACTOR {
                    assert!(
                        needed <= max_transfers * 5 / 2,
                        "split_factor={split_factor}, max_depth={max_depth}: bound {needed} is too loose for observed max {max_transfers}"
                    );
                }
            }
        }
    }

    #[test]
    fn perspective_split_factor_edge_cases_and_multi_view() {
        // Non-positive or NaN split_factor disables subdivision (only the 6 root faces)
        for &bad_factor in &[0.0, -1.0, f64::NAN] {
            let mut mgr = Manager::new(6, Config::default());
            let mut view = View::new();
            let mut transfers = Vec::new();
            let params = ViewParams {
                max_depth: 8,
                lod: Some(Lod {
                    origin: na::Point3::from(na::Vector3::z()),
                    split_factor: bad_factor,
                }),
                bounds: None,
            };
            update_single(&mut mgr, &mut view, params, &mut transfers);
            assert_eq!(transfers.len(), 6);
            assert!(transfers.iter().all(|c| c.depth == 0));
            for chunk in transfers.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
            update_single(&mut mgr, &mut view, params, &mut transfers);
            assert!(transfers.is_empty());
            assert_eq!(view.renderable().len(), 6);
        }

        // Uniform full sphere (`lod: None, bounds: None`) at depth 2 -> 96 rendered chunks
        let mut mgr = Manager::new(slots_needed(2, None, None), Config::default());
        let mut view = View::new();
        let mut transfers = Vec::new();
        let uniform_params = ViewParams {
            max_depth: 2,
            lod: None,
            bounds: None,
        };
        loop {
            update_single(&mut mgr, &mut view, uniform_params, &mut transfers);
            if transfers.is_empty() {
                break;
            }
            for chunk in transfers.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }
        assert_eq!(view.renderable().len(), 6 * 4 * 4);
        assert!(view
            .renderable()
            .iter()
            .all(|&(c, n, _)| c.depth == 2 && n == Neighborhood::default()));

        // Two perspective views with different split factors sharing one Manager
        let depth = 6;
        let hi_factor = MIN_UNIT_DELTA_SPLIT_FACTOR * 1.5;
        let lo_factor = 1.0;
        let slots =
            slots_needed(depth, Some(hi_factor), None) + slots_needed(depth, Some(lo_factor), None);
        let mut mgr = Manager::new(
            slots,
            Config {
                max_neighbor_delta: 4,
            },
        );
        let mut hi_view = View::new();
        let mut lo_view = View::new();
        let mut transfers = Vec::new();
        let origin = na::Point3::from(na::Vector3::new(1.0, 1.0, 1.0).normalize());
        let hi_params = ViewParams {
            max_depth: depth,
            lod: Some(Lod {
                origin,
                split_factor: hi_factor,
            }),
            bounds: None,
        };
        let lo_params = ViewParams {
            max_depth: depth,
            lod: Some(Lod {
                origin,
                split_factor: lo_factor,
            }),
            bounds: None,
        };

        loop {
            {
                let mut update = mgr.update(&mut transfers);
                update.view(&mut hi_view, hi_params);
                update.view(&mut lo_view, lo_params);
            }
            assert_neighborhood_invariant(&mgr, &hi_view, false);
            assert_neighborhood_invariant(&mgr, &lo_view, false);
            if transfers.is_empty() {
                break;
            }
            for chunk in transfers.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }
        assert_neighborhood_invariant(&mgr, &hi_view, true);
        assert_neighborhood_invariant(&mgr, &lo_view, true);
        assert!(
            hi_view.renderable().len() > lo_view.renderable().len(),
            "higher split_factor ({hi_factor}) should render more chunks than lower ({lo_factor}): {} vs {}",
            hi_view.renderable().len(),
            lo_view.renderable().len()
        );
    }

    #[test]
    fn bounded_perspective_lod_and_no_horizon_culling() {
        // Large spherical cap with finite split_factor: chunks outside the cap are culled, chunks
        // inside use distance-based LoD, and slots_needed is tighter than uniform-depth cap.
        let direction = na::Unit::new_normalize(na::Vector3::z());
        let half_angle = 0.6;
        let max_depth = 8;
        let split_factor = MIN_UNIT_DELTA_SPLIT_FACTOR;

        let bounded_lod_slots = slots_needed(max_depth, Some(split_factor), Some(half_angle));
        let uniform_cap_slots = slots_needed(max_depth, None, Some(half_angle));
        assert!(
            bounded_lod_slots < uniform_cap_slots,
            "bounded LoD slots ({bounded_lod_slots}) should be smaller than uniform cap ({uniform_cap_slots})"
        );

        let mut mgr = Manager::new(
            bounded_lod_slots,
            Config {
                max_neighbor_delta: 4,
            },
        );
        let mut view = View::new();
        let mut transfers = Vec::new();
        let params = ViewParams {
            max_depth,
            lod: Some(Lod {
                origin: na::Point3::from(direction.into_inner()),
                split_factor,
            }),
            bounds: Some(SphericalCap {
                direction,
                half_angle,
            }),
        };

        loop {
            update_single(&mut mgr, &mut view, params, &mut transfers);
            assert_neighborhood_invariant(&mgr, &view, false);
            // Opposite face (-Z) must be culled
            assert!(view
                .renderable()
                .iter()
                .all(|(c, _, _)| c.coords.face != Face::Nz));
            if transfers.is_empty() {
                break;
            }
            for &chunk in transfers.iter().take(11) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }
        assert_neighborhood_invariant(&mgr, &view, false);
        assert!(view
            .renderable()
            .iter()
            .any(|&(c, _, _)| c.depth == max_depth));
        assert!(view
            .renderable()
            .iter()
            .any(|&(c, _, _)| c.depth < max_depth));

        // Explicit bounds skip horizon culling: place `origin` in the opposite hemisphere (-Z)
        // with a cap around +Z and a large enough split_factor to reach across the sphere.
        let cap_pz = SphericalCap {
            direction: na::Unit::new_normalize(na::Vector3::z()),
            half_angle: 0.2,
        };
        let depth = 3;
        let far_origin = na::Point3::from(-na::Vector3::z());
        let reach_factor = 10.0;
        let slots = slots_needed(depth, Some(reach_factor), Some(cap_pz.half_angle));
        let mut mgr = Manager::new(slots, Config::default());
        let params = ViewParams {
            max_depth: depth,
            lod: Some(Lod {
                origin: far_origin,
                split_factor: reach_factor,
            }),
            bounds: Some(cap_pz),
        };
        loop {
            update_single(&mut mgr, &mut view, params, &mut transfers);
            if transfers.is_empty() {
                break;
            }
            for chunk in transfers.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }
        // Chunks on +Z have center.dot(far_origin) < 0, yet must subdivide because explicit bounds
        // skip horizon culling.
        assert!(
            view.renderable().iter().any(|&(c, _, _)| c.depth > 0),
            "expected bounded view to subdivide despite center.dot(origin) < 0"
        );
        assert!(view
            .renderable()
            .iter()
            .all(|&(c, _, _)| c.origin::<f64>().dot(&far_origin.coords) < 0.0));
    }

    #[test]
    fn neighborhood() {
        use crate::cubemap::Coords;
        let mut mgr = Manager::new(2048, Config::default());
        let mut view = View::new();
        let params = perspective(
            na::Point3::from(na::Vector3::new(1.0, 1.0, 1.0).normalize()),
            12,
        );
        let mut transfers = Vec::new();
        update_single(&mut mgr, &mut view, params, &mut transfers);
        assert_eq!(view.renderable().len(), 0);
        // Get +X to LoD 1, +Y to LoD 0
        for &chunk in &[
            Chunk {
                coords: Coords {
                    x: 0,
                    y: 0,
                    face: Face::Px,
                },
                depth: 0,
            },
            Chunk {
                coords: Coords {
                    x: 0,
                    y: 0,
                    face: Face::Py,
                },
                depth: 0,
            },
            Chunk {
                coords: Coords {
                    x: 0,
                    y: 0,
                    face: Face::Px,
                },
                depth: 1,
            },
            Chunk {
                coords: Coords {
                    x: 0,
                    y: 1,
                    face: Face::Px,
                },
                depth: 1,
            },
            Chunk {
                coords: Coords {
                    x: 1,
                    y: 0,
                    face: Face::Px,
                },
                depth: 1,
            },
            Chunk {
                coords: Coords {
                    x: 1,
                    y: 1,
                    face: Face::Px,
                },
                depth: 1,
            },
        ] {
            assert!(transfers.contains(&chunk));
            let slot = mgr.allocate(chunk).unwrap();
            mgr.release(slot);
        }

        // Validate output
        let mut transfers = Vec::new();
        update_single(&mut mgr, &mut view, params, &mut transfers);
        assert_eq!(view.renderable().len(), 5);
        use std::collections::HashMap;
        let neighbors = view
            .renderable()
            .iter()
            .map(|&(chunk, neighbors, _slot)| (chunk, neighbors))
            .collect::<HashMap<_, _>>();
        let neighborhood = *neighbors
            .get(&Chunk {
                coords: Coords {
                    x: 0,
                    y: 0,
                    face: Face::Px,
                },
                depth: 1,
            })
            .unwrap();
        assert_ne!(neighborhood, Neighborhood::default());
    }

    #[test]
    fn incremental_transfer() {
        let mut mgr = Manager::new(2048, Config::default());
        let mut view = View::new();
        let params = perspective(na::Point3::from(na::Vector3::new(0.0, 1.0, 0.0)), 12);
        let mut transfers = Vec::new();
        update_single(&mut mgr, &mut view, params, &mut transfers);
        let expected = transfers.len();
        const BATCH_SIZE: usize = 17;
        let mut actual = 0;
        while !transfers.is_empty() {
            for &chunk in transfers.iter().take(BATCH_SIZE) {
                actual += 1;
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
            update_single(&mut mgr, &mut view, params, &mut transfers);
            assert_eq!(transfers.len(), expected - actual);
        }
    }

    #[test]
    fn subdivision_sanity() {
        let chunk = Chunk {
            depth: 10,
            coords: crate::cubemap::Coords {
                x: 12,
                y: 34,
                face: Face::Px,
            },
        };
        // Verify that a chunk containing the viewpoint gets subdivided
        assert!(needs_subdivision(
            &chunk,
            &na::Point3::from(chunk.direction(&[0.5; 2].into()).into_inner()),
            MIN_UNIT_DELTA_SPLIT_FACTOR,
        ));
    }

    fn assert_corner_lod_invariant(view: &View) {
        const CORNER_EDGES: [(Edge, Edge); 4] = [
            (Edge::Nx, Edge::Ny),
            (Edge::Px, Edge::Ny),
            (Edge::Nx, Edge::Py),
            (Edge::Px, Edge::Py),
        ];

        let rendered: HashSet<Chunk> = view.renderable().iter().map(|&(c, _, _)| c).collect();
        let mut subdivided: HashSet<Chunk> = HashSet::new();
        for &c in &rendered {
            for anc in c.path().skip(1) {
                subdivided.insert(anc);
            }
        }

        let classify = |nb: Chunk| -> CornerLod {
            if nb.path().skip(1).any(|anc| rendered.contains(&anc)) {
                CornerLod::Coarser
            } else if rendered.contains(&nb) {
                CornerLod::Same
            } else if subdivided.contains(&nb) {
                CornerLod::Finer
            } else {
                CornerLod::Same
            }
        };

        for &(chunk, n, _) in view.renderable() {
            let edge_neighbors = chunk.neighbors();
            let diag_neighbors = chunk.diagonal_neighbors();
            let edge_lods: [CornerLod; 4] = std::array::from_fn(|e| classify(edge_neighbors[e]));
            for (i, &(e0, e1)) in CORNER_EDGES.iter().enumerate() {
                let mut expected = edge_lods[e0 as usize].merge(edge_lods[e1 as usize]);
                if let Some(diag) = diag_neighbors[i] {
                    expected = expected.merge(classify(diag));
                }
                assert_eq!(
                    n.corners[i],
                    expected,
                    "chunk {chunk:?} corner {i}: got {:?}, expected {expected:?} (edge_lods={edge_lods:?}, diag={:?})",
                    n.corners[i],
                    diag_neighbors[i],
                );
            }
            assert_eq!(
                n.corners.to_array(),
                [
                    n.corners.get(0),
                    n.corners.get(1),
                    n.corners.get(2),
                    n.corners.get(3),
                ]
            );
        }
    }

    fn assert_neighborhood_invariant(mgr: &Manager, view: &View, all_roots_loaded: bool) {
        use std::collections::HashMap;
        let rendered: HashMap<Chunk, Neighborhood> = view
            .renderable()
            .iter()
            .map(|&(chunk, n, _)| (chunk, n))
            .collect();

        for (&chunk, &n) in &rendered {
            for (edge, neighbor) in Edge::iter().zip(chunk.neighbors().iter()) {
                // Find if neighbor or any ancestor of neighbor is in `rendered`
                let rendered_ancestor = neighbor.path().find(|x| rendered.contains_key(x));
                let expected = match rendered_ancestor {
                    Some(anc) => (chunk.depth - anc.depth).min(mgr.config.max_neighbor_delta),
                    None => {
                        if all_roots_loaded {
                            // Neighbor must be subdivided into finer rendered descendants
                            assert!(
                                rendered.keys().any(|r| {
                                    r.depth > neighbor.depth && r.path().any(|a| a == *neighbor)
                                }),
                                "chunk {chunk:?} edge {edge:?}: neighbor {neighbor:?} has neither rendered ancestor nor rendered descendant"
                            );
                        }
                        0
                    }
                };
                assert_eq!(
                    n[edge], expected,
                    "chunk {chunk:?} edge {edge:?}: neighborhood has {}, expected {expected} (neighbor {neighbor:?}, rendered ancestor {rendered_ancestor:?})",
                    n[edge]
                );
            }
        }
        assert_corner_lod_invariant(view);
    }

    #[test]
    fn neighborhood_invariant_north_pole() {
        let max_depth = 12;
        let config = Config {
            max_neighbor_delta: 4,
        };
        let mut mgr = Manager::new(
            slots_needed(max_depth, Some(MIN_UNIT_DELTA_SPLIT_FACTOR), None),
            config,
        );
        let mut view = View::new();
        let dir = na::Vector3::new(1e-3f64, 1.0, 1e-3).normalize();
        let params = perspective(
            na::Point3::from(dir * (1.0 + 3000.0 / 6_371_000.0)),
            max_depth,
        );

        let mut transfer = Vec::new();
        loop {
            update_single(&mut mgr, &mut view, params, &mut transfer);
            assert_neighborhood_invariant(&mgr, &view, false);
            if transfer.is_empty() {
                break;
            }
            for chunk in transfer.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }
        assert_neighborhood_invariant(&mgr, &view, true);
    }

    #[test]
    fn neighborhood_invariant_sweep() {
        let directions = [
            na::Vector3::new(1.0, 0.0, 0.0),
            na::Vector3::new(-1.0, 0.0, 0.0),
            na::Vector3::new(0.0, 1.0, 0.0),
            na::Vector3::new(0.0, -1.0, 0.0),
            na::Vector3::new(0.0, 0.0, 1.0),
            na::Vector3::new(0.0, 0.0, -1.0),
            // Face edges (cross-face boundaries)
            na::Vector3::new(1.0, 1.0, 0.0),
            na::Vector3::new(0.0, 1.0, -1.0),
            na::Vector3::new(-1.0, 0.0, 1.0),
            na::Vector3::new(0.2873, 1.0, 1.0),
            na::Vector3::new(0.415, 1.0, 1.0),
            // Cube corners
            na::Vector3::new(1.0, 1.0, 1.0),
            na::Vector3::new(-1.0, -1.0, 1.0),
        ];
        let altitudes = [1.0, 1.0 + 3000.0 / 6_371_000.0, 1.05];

        for &(max_depth, max_neighbor_delta, batch_size) in &[(6, 4, 7), (10, 2, usize::MAX)] {
            let config = Config { max_neighbor_delta };
            let slots = slots_needed(max_depth, Some(MIN_UNIT_DELTA_SPLIT_FACTOR), None);
            let mut mgr = Manager::new(slots, config);
            let mut view = View::new();
            let mut transfer = Vec::new();

            // Sweep viewpoints on the same manager to also exercise eviction and re-streaming
            for dir in &directions {
                let unit = dir.normalize();
                for &alt in &altitudes {
                    let viewpoint = na::Point3::from(unit * alt);
                    let params = perspective(viewpoint, max_depth);
                    loop {
                        update_single(&mut mgr, &mut view, params, &mut transfer);
                        assert_neighborhood_invariant(&mgr, &view, false);
                        if transfer.is_empty() {
                            break;
                        }
                        for &chunk in transfer.iter().take(batch_size) {
                            let slot = mgr.allocate(chunk).unwrap();
                            mgr.release(slot);
                        }
                    }
                    assert_neighborhood_invariant(&mgr, &view, true);
                    for &(chunk, n, _) in view.renderable() {
                        assert!(
                            chunk.depth == max_depth
                                || !needs_subdivision(
                                    &chunk,
                                    &viewpoint,
                                    MIN_UNIT_DELTA_SPLIT_FACTOR,
                                ),
                            "cache ran out of slots before reaching target LoD for {viewpoint:?} at max_depth={max_depth}"
                        );
                        for edge in Edge::iter() {
                            assert!(
                                n[edge] <= 1,
                                "chunk {chunk:?} edge {edge:?} has LoD delta {} > 1 for {viewpoint:?}",
                                n[edge]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn spherical_cap_culling_and_coverage() {
        let mut mgr = Manager::new(4096, Config::default());
        let mut view = View::new();
        let mut transfers = Vec::new();

        let direction = na::Unit::new_normalize(na::Vector3::new(0.0, 0.0, 1.0));
        let half_angle = 0.15; // ~8.6 degrees, well inside +Z face
        let depth = 5;
        let params = uniform_cap(direction, half_angle, depth);

        // Stream incrementally to verify fallback rendering & neighborhoods at every step
        loop {
            update_single(&mut mgr, &mut view, params, &mut transfers);
            assert_neighborhood_invariant(&mgr, &view, false);
            // Far faces must never be requested or rendered
            assert!(
                transfers.iter().all(|c| c.coords.face == Face::Pz),
                "unexpected non-+Z chunks requested for small +Z cap: {transfers:?}"
            );
            assert!(
                view.renderable()
                    .iter()
                    .all(|(c, _, _)| c.coords.face == Face::Pz),
                "unexpected non-+Z chunks rendered for small +Z cap"
            );
            if transfers.is_empty() {
                break;
            }
            for &chunk in transfers.iter().take(7) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }

        // Once converged, every rendered chunk is at `depth` with zero neighbor deltas
        assert!(!view.renderable().is_empty());
        let rendered_set: HashSet<Chunk> = view.renderable().iter().map(|&(c, _, _)| c).collect();
        for &(chunk, n, _) in view.renderable() {
            assert_eq!(chunk.depth, depth);
            assert_eq!(n, Neighborhood::default());
        }

        // Every chunk at `depth` whose center lies inside the cap must be rendered
        let res = 1u32 << depth;
        let cos_h = half_angle.cos();
        for face in Face::iter() {
            for y in 0..res {
                for x in 0..res {
                    let chunk = Chunk {
                        coords: crate::cubemap::Coords { x, y, face },
                        depth,
                    };
                    if chunk.origin::<f64>().dot(&direction) >= cos_h {
                        assert!(
                            rendered_set.contains(&chunk),
                            "chunk {chunk:?} inside spherical cap was missed"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn spherical_cap_edge_cases() {
        let mut mgr = Manager::new(4096, Config::default());
        let mut view = View::new();
        let mut transfers = Vec::new();

        // Negative half_angle -> empty
        let params = uniform_cap(
            na::Unit::new_normalize(na::Vector3::new(1.0, 1.0, 1.0)),
            -0.1,
            3,
        );
        update_single(&mut mgr, &mut view, params, &mut transfers);
        assert!(transfers.is_empty());
        assert!(view.renderable().is_empty());

        // Zero half_angle -> includes the chunk containing the direction
        let dir = na::Unit::new_normalize(na::Vector3::new(1.0, 1.0, 1.0));
        let params = uniform_cap(dir, 0.0, 3);
        loop {
            update_single(&mut mgr, &mut view, params, &mut transfers);
            if transfers.is_empty() {
                break;
            }
            for chunk in transfers.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }
        let target = Chunk::from_vector(3, &dir.cast::<f32>());
        assert!(view.renderable().iter().any(|&(c, _, _)| c == target));
        assert!(view.renderable().iter().all(|&(c, _, _)| c.depth == 3));

        // half_angle >= PI -> covers the entire sphere (6 * 4^2 = 96 chunks at depth 2)
        let params = uniform_cap(dir, std::f64::consts::PI, 2);
        loop {
            update_single(&mut mgr, &mut view, params, &mut transfers);
            if transfers.is_empty() {
                break;
            }
            for chunk in transfers.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }
        assert_eq!(view.renderable().len(), 6 * 4 * 4);
        assert!(view.renderable().iter().all(|&(c, _, _)| c.depth == 2));
    }

    #[test]
    fn multi_view_isolation_and_deduplication() {
        let mut mgr = Manager::new(
            4096,
            Config {
                max_neighbor_delta: 4,
            },
        );
        let mut main_view = View::new();
        let mut minimap_view = View::new();
        let mut transfers = Vec::new();

        let dir = na::Unit::new_normalize(na::Vector3::new(1.0, 1.0, 1.0));
        let main_params = perspective(na::Point3::from(dir.into_inner()), 8);
        let minimap_params = uniform_cap(dir, 0.25, 3);

        loop {
            {
                let mut update = mgr.update(&mut transfers);
                update.view(&mut main_view, main_params);
                update.view(&mut minimap_view, minimap_params);
            }

            // Transfers must not contain duplicates even though both views overlap heavily
            let unique: HashSet<Chunk> = transfers.iter().copied().collect();
            assert_eq!(
                unique.len(),
                transfers.len(),
                "duplicate chunks in transfers"
            );

            assert_neighborhood_invariant(&mgr, &main_view, false);
            assert_neighborhood_invariant(&mgr, &minimap_view, false);

            if transfers.is_empty() {
                break;
            }
            for &chunk in transfers.iter().take(13) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }

        assert_neighborhood_invariant(&mgr, &main_view, true);
        assert_neighborhood_invariant(&mgr, &minimap_view, false);

        // Main view reaches depth 8 near the viewpoint
        assert!(main_view.renderable().iter().any(|&(c, _, _)| c.depth == 8));
        // Minimap renders strictly at depth 3 with 0 neighbor deltas, unaffected by main_view's
        // deeper subdivisions of the same region
        assert!(!minimap_view.renderable().is_empty());
        for &(chunk, n, _) in minimap_view.renderable() {
            assert_eq!(chunk.depth, 3);
            assert_eq!(n, Neighborhood::default());
        }
        // Minimap should only touch the 3 faces meeting at (1, 1, 1)
        for &(chunk, _, _) in minimap_view.renderable() {
            assert!(matches!(chunk.coords.face, Face::Px | Face::Py | Face::Pz));
        }
    }

    #[test]
    fn eviction_after_dropping_view() {
        // Tight cache that can hold one perspective view at depth 4, or one cap, but not two
        // antipodal views simultaneously without evicting an inactive one.
        let depth = 4;
        let slots = slots_needed(depth, Some(MIN_UNIT_DELTA_SPLIT_FACTOR), None);
        let mut mgr = Manager::new(slots, Config::default());
        let mut view_a = View::new();
        let mut view_b = View::new();
        let mut transfers = Vec::new();

        let params_a = perspective(na::Point3::from(na::Vector3::z()), depth);
        let params_b = perspective(na::Point3::from(-na::Vector3::z()), depth);

        // Fully populate view_a
        loop {
            update_single(&mut mgr, &mut view_a, params_a, &mut transfers);
            if transfers.is_empty() {
                break;
            }
            for chunk in transfers.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }
        assert!(view_a
            .renderable()
            .iter()
            .any(|&(c, _, _)| c.depth == depth));

        // Stop updating view_a and switch to view_b; view_a's unused slots must be evicted to
        // make room for view_b to fully converge.
        loop {
            update_single(&mut mgr, &mut view_b, params_b, &mut transfers);
            if transfers.is_empty() {
                break;
            }
            for chunk in transfers.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }
        assert!(view_b
            .renderable()
            .iter()
            .any(|&(c, _, _)| c.depth == depth));
    }

    #[test]
    fn spherical_cap_slots_needed_bound() {
        assert_eq!(slots_needed(6, None, Some(-0.1)), 0);
        assert_eq!(slots_needed(6, None, Some(f64::NAN)), 0);
        // Full sphere at depth 2: 6 + 24 + 96 = 126
        assert_eq!(slots_needed(2, None, Some(std::f64::consts::PI)), 126);

        let directions = [
            na::Unit::new_normalize(na::Vector3::new(0.0, 0.0, 1.0)),
            na::Unit::new_normalize(na::Vector3::new(1.0, 0.0, 1.0)),
            na::Unit::new_normalize(na::Vector3::new(1.0, 1.0, 1.0)),
            na::Unit::new_normalize(na::Vector3::new(0.2873, 1.0, 1.0)),
            na::Unit::new_normalize(na::Vector3::new(0.66, 0.66, 1.0)),
            na::Unit::new_normalize(na::Vector3::new(0.0, 0.99, 1.0)),
        ];
        let angles = [0.0, 0.01, 0.05, 0.15, 0.5, 1.2, std::f64::consts::PI];

        for max_depth in 0..=6 {
            for &half_angle in &angles {
                let needed = slots_needed(max_depth, None, Some(half_angle));
                let mut mgr = Manager::new(needed.max(1), Config::default());
                let mut view = View::new();
                let mut transfers = Vec::new();
                for &direction in &directions {
                    let params = uniform_cap(direction, half_angle, max_depth);
                    // Stream to convergence in a fresh manager sized exactly to `needed`
                    let mut fresh = Manager::new(needed.max(1), Config::default());
                    update_single(&mut fresh, &mut view, params, &mut transfers);
                    assert!(
                        transfers.len() <= needed,
                        "max_depth={max_depth}, half_angle={half_angle}, dir={direction:?}: needed {needed}, got {}",
                        transfers.len()
                    );
                    for chunk in transfers.drain(..) {
                        let slot = fresh.allocate(chunk).unwrap();
                        fresh.release(slot);
                    }
                    update_single(&mut fresh, &mut view, params, &mut transfers);
                    assert!(
                        transfers.is_empty(),
                        "max_depth={max_depth}, half_angle={half_angle}: did not converge in {needed} slots"
                    );
                }
                // Also verify eviction/reuse on a single manager sized to `needed`
                for &direction in &directions {
                    let params = uniform_cap(direction, half_angle, max_depth);
                    update_single(&mut mgr, &mut view, params, &mut transfers);
                    for chunk in transfers.drain(..) {
                        let slot = mgr.allocate(chunk).unwrap();
                        mgr.release(slot);
                    }
                    update_single(&mut mgr, &mut view, params, &mut transfers);
                    assert!(transfers.is_empty());
                }
            }
        }
    }

    #[test]
    fn lru_eviction_order() {
        // Three disjoint small caps on +X, +Y, +Z faces. Size the cache to hold exactly 2 caps,
        // visit A then B (so A is older than B), then visit C: A must be evicted while B stays
        // resident (0 transfers upon returning to B).
        let depth = 3;
        let half_angle = 0.05;
        let cap_a = uniform_cap(na::Unit::new_normalize(na::Vector3::x()), half_angle, depth);
        let cap_b = uniform_cap(na::Unit::new_normalize(na::Vector3::y()), half_angle, depth);
        let cap_c = uniform_cap(na::Unit::new_normalize(na::Vector3::z()), half_angle, depth);

        // Measure exact slot count for one cap
        let mut probe = Manager::new(1024, Config::default());
        let mut view = View::new();
        let mut transfers = Vec::new();
        update_single(&mut probe, &mut view, cap_a, &mut transfers);
        let cap_slots = transfers.len();
        assert!(cap_slots > 0);

        let mut mgr = Manager::new(cap_slots * 2, Config::default());
        let stream_all = |mgr: &mut Manager, view: &mut View, params: ViewParams| {
            let mut t = Vec::new();
            loop {
                update_single(mgr, view, params, &mut t);
                if t.is_empty() {
                    break;
                }
                for chunk in t.drain(..) {
                    let slot = mgr.allocate(chunk).unwrap();
                    mgr.release(slot);
                }
            }
        };

        // Populate A (older), then B (more recent), then C (forces eviction of 1 cap's worth)
        stream_all(&mut mgr, &mut view, cap_a);
        stream_all(&mut mgr, &mut view, cap_b);
        stream_all(&mut mgr, &mut view, cap_c);

        // B was more recently used than A, so B must still be completely resident
        update_single(&mut mgr, &mut view, cap_b, &mut transfers);
        assert!(
            transfers.is_empty(),
            "more recently used cap B should not have been evicted; missing {transfers:?}"
        );
    }

    #[test]
    fn lru_eviction_prefers_deeper_on_tie() {
        // Two chunks (depth 0 and depth 1) last used in the same frame; when 1 slot must be
        // evicted, the depth-1 chunk should be evicted before the depth-0 chunk.
        let mut mgr = Manager::new(2, Config::default());
        let mut view = View::new();
        let mut transfers = Vec::new();

        let root_pz = Chunk::root(Face::Pz);
        let child_pz = root_pz.children()[0];
        let s0 = mgr.allocate(root_pz).unwrap();
        mgr.release(s0);
        let s1 = mgr.allocate(child_pz).unwrap();
        mgr.release(s1);

        // Touch both in the same frame via a zero-radius cap centered on `child_pz`.
        let cap_child = uniform_cap(child_pz.origin::<f64>(), 0.0, 1);
        update_single(&mut mgr, &mut view, cap_child, &mut transfers);
        assert_eq!(
            mgr.chunks[s0 as usize].in_frame,
            mgr.chunks[s1 as usize].in_frame
        );

        // Now request 1 chunk on the opposite face (-Z at depth 0), forcing 1 eviction.
        let cap_nz = uniform_cap(na::Unit::new_normalize(-na::Vector3::z()), 0.0, 0);
        update_single(&mut mgr, &mut view, cap_nz, &mut transfers);
        assert_eq!(transfers, [Chunk::root(Face::Nz)]);
        // Depth-0 root_pz must survive; depth-1 child_pz must have been evicted.
        assert!(mgr.get(&root_pz).is_some());
        assert!(mgr.get(&child_pz).is_none());
    }

    #[test]
    fn get_hides_unreleased_slots() {
        let mut mgr = Manager::new(8, Config::default());
        let root = Chunk::root(Face::Pz);
        assert_eq!(mgr.get(&root), None);
        let slot = mgr.allocate(root).unwrap();
        assert_eq!(mgr.get(&root), None);
        mgr.release(slot);
        assert_eq!(mgr.get(&root), Some(slot));
    }

    #[test]
    fn finish_reports_evicted_slots() {
        let mut mgr = Manager::new(2, Config::default());
        let mut view = View::new();
        let mut transfers = Vec::new();

        let root_pz = Chunk::root(Face::Pz);
        let root_px = Chunk::root(Face::Px);
        let s_pz = mgr.allocate(root_pz).unwrap();
        mgr.release(s_pz);
        let s_px = mgr.allocate(root_px).unwrap();
        mgr.release(s_px);

        // Touch +Z only (no eviction needed)
        let cap_pz = uniform_cap(na::Unit::new_normalize(na::Vector3::z()), 0.0, 0);
        let mut update = mgr.update(&mut transfers);
        update.view(&mut view, cap_pz);
        let evicted: Vec<u32> = update.finish().collect();
        assert!(evicted.is_empty());

        // Touch -Z while +Z is also in view: must evict +X (`s_px`), and `transfers` must be
        // readable while iterating evicted slots.
        let cap_nz = uniform_cap(na::Unit::new_normalize(-na::Vector3::z()), 0.0, 0);
        let mut update = mgr.update(&mut transfers);
        update.view(&mut view, cap_pz);
        update.view(&mut view, cap_nz);
        let evicted_iter = update.finish();
        assert_eq!(transfers, [Chunk::root(Face::Nz)]);
        let evicted: Vec<u32> = evicted_iter.collect();
        assert_eq!(evicted, [s_px]);

        // Subsequent non-evicting update must report no evicted slots (no stale scratch data).
        let mut update = mgr.update(&mut transfers);
        update.view(&mut view, cap_pz);
        assert_eq!(update.finish().len(), 0);
    }

    #[test]
    fn spherical_cap_horizon() {
        use approx::assert_abs_diff_eq;

        // Degenerate / invalid cases
        assert!(SphericalCap::horizon(na::Point3::origin(), 0.0).is_none());
        assert!(SphericalCap::horizon(na::Point3::new(0.0, 0.0, 2.0), f64::NAN).is_none());
        assert!(
            SphericalCap::horizon(na::Point3::new(0.0, 0.0, f64::INFINITY), f64::INFINITY)
                .is_none()
        );

        // On surface with flat horizon: half_angle = 0
        let cap = SphericalCap::horizon(na::Point3::new(0.0, 0.0, 1.0), 0.0).unwrap();
        assert_eq!(cap.direction, na::Vector3::z_axis());
        assert_abs_diff_eq!(cap.half_angle, 0.0, epsilon = 1e-12);

        // Below surface clamps camera angle to 0
        let cap = SphericalCap::horizon(na::Point3::new(0.0, 0.0, 0.5), 0.0).unwrap();
        assert_abs_diff_eq!(cap.half_angle, 0.0, epsilon = 1e-12);

        // Exact analytical values: r = 2 -> acos(0.5) = PI/3; max_height = 1 -> acos(0.5) = PI/3
        let cap = SphericalCap::horizon(na::Point3::new(0.0, 0.0, 2.0), 0.0).unwrap();
        assert_abs_diff_eq!(cap.half_angle, std::f64::consts::FRAC_PI_3, epsilon = 1e-12);

        let cap = SphericalCap::horizon(na::Point3::new(0.0, 0.0, 2.0), 1.0).unwrap();
        assert_abs_diff_eq!(
            cap.half_angle,
            2.0 * std::f64::consts::FRAC_PI_3,
            epsilon = 1e-12
        );

        // Geometric tangency check: the line segment from camera at (0, 0, r) to a peak at radius
        // `1 + h` and angle `cap.half_angle` must be tangent to the unit sphere (distance 1.0).
        for &(r, h) in &[(1.01, 0.002), (1.5, 0.05), (3.0, 0.25)] {
            let origin = na::Point3::new(0.0, 0.0, r);
            let cap = SphericalCap::horizon(origin, h).unwrap();
            let peak = na::Vector3::new(
                (1.0 + h) * cap.half_angle.sin(),
                0.0,
                (1.0 + h) * cap.half_angle.cos(),
            );
            let a = origin.coords;
            let ab = peak - a;
            let t = (-a.dot(&ab) / ab.norm_squared()).clamp(0.0, 1.0);
            let closest_dist = (a + ab * t).norm();
            assert_abs_diff_eq!(closest_dist, 1.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn moving_bounded_view_does_not_collapse_subtrees() {
        let max_depth = 8;
        let split_factor = MIN_UNIT_DELTA_SPLIT_FACTOR;
        let half_angle = 0.08;
        let slots = slots_needed(max_depth, Some(split_factor), Some(half_angle)) * 2;
        let mut mgr = Manager::new(
            slots,
            Config {
                max_neighbor_delta: 4,
            },
        );
        let mut view = View::new();
        let mut pending = Vec::new();

        let make_params = |x: f64| {
            let dir = na::Unit::new_normalize(na::Vector3::new(x, 0.02, 1.0));
            ViewParams {
                max_depth,
                lod: Some(Lod {
                    origin: na::Point3::from(dir.into_inner()),
                    split_factor,
                }),
                bounds: Some(SphericalCap {
                    direction: dir,
                    half_angle,
                }),
            }
        };

        // Fully converge at the starting position (strictly inside the +x quadrant of +Z).
        let start_x = 0.12;
        let initial = make_params(start_x);
        loop {
            update_single(&mut mgr, &mut view, initial, &mut pending);
            if pending.is_empty() {
                break;
            }
            for chunk in pending.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }
        assert!(view
            .renderable()
            .iter()
            .any(|&(c, _, _)| c.depth == max_depth));

        let mut prev_rendered: Vec<Chunk> = view.renderable().iter().map(|&(c, _, _)| c).collect();

        // Sweep smoothly across x = 0 (crossing depth-1, depth-2, ... sibling boundaries) with
        // 1-frame transfer latency: transfers requested on frame t - 1 become ready on frame t.
        const STEPS: usize = 40;
        for step in 1..=STEPS {
            for chunk in pending.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
            let t = step as f64 / STEPS as f64;
            let x = start_x * (1.0 - 2.0 * t);
            let params = make_params(x);
            let origin = params.lod.unwrap().origin;
            update_single(&mut mgr, &mut view, params, &mut pending);
            assert_neighborhood_invariant(&mgr, &view, false);

            let rendered: HashSet<Chunk> = view.renderable().iter().map(|&(c, _, _)| c).collect();
            for &prev in &prev_rendered {
                // If an ancestor of a previously rendered chunk is rendered on this frame, it may
                // only be because the ancestor genuinely moved outside the split distance — never
                // because it collapsed while still wanting to subdivide.
                for anc in prev.path().skip(1) {
                    if rendered.contains(&anc) {
                        assert!(
                            !needs_subdivision(&anc, &origin, split_factor),
                            "step {step} (x={x:.4}): ancestor {anc:?} collapsed over previously rendered descendant {prev:?} while still wanting to subdivide"
                        );
                    }
                }
            }
            prev_rendered = view.renderable().iter().map(|&(c, _, _)| c).collect();
        }
    }

    #[test]
    fn corner_lod_perspective() {
        // Unbounded perspective LoD: verify all three CornerLod states occur (including
        // diagonal-only Coarser and Finer) and match the exact rendered-tree oracle.
        let max_depth = 8;
        let slots = slots_needed(max_depth, Some(MIN_UNIT_DELTA_SPLIT_FACTOR), None);
        let mut mgr = Manager::new(
            slots,
            Config {
                max_neighbor_delta: 4,
            },
        );
        let mut view = View::new();
        let mut transfers = Vec::new();
        let params = perspective(
            na::Point3::from(na::Vector3::new(0.2873, 1.0, 1.0).normalize()),
            max_depth,
        );
        loop {
            update_single(&mut mgr, &mut view, params, &mut transfers);
            assert_neighborhood_invariant(&mgr, &view, false);
            if transfers.is_empty() {
                break;
            }
            for chunk in transfers.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }
        assert_neighborhood_invariant(&mgr, &view, true);

        let rendered: HashSet<Chunk> = view.renderable().iter().map(|&(c, _, _)| c).collect();
        let mut saw_same = false;
        let mut saw_coarser = false;
        let mut saw_finer = false;
        let mut saw_diag_only_finer = false;
        let mut saw_diag_only_coarser = false;
        const CORNER_EDGES: [(Edge, Edge); 4] = [
            (Edge::Nx, Edge::Ny),
            (Edge::Px, Edge::Ny),
            (Edge::Nx, Edge::Py),
            (Edge::Px, Edge::Py),
        ];
        for &(chunk, n, _) in view.renderable() {
            for (i, &(e0, e1)) in CORNER_EDGES.iter().enumerate() {
                match n.corners[i] {
                    CornerLod::Same => saw_same = true,
                    CornerLod::Coarser => {
                        saw_coarser = true;
                        if n[e0] == 0 && n[e1] == 0 {
                            saw_diag_only_coarser = true;
                        }
                    }
                    CornerLod::Finer => {
                        saw_finer = true;
                        if n[e0] == 0 && n[e1] == 0 {
                            let edges = chunk.neighbors();
                            if rendered.contains(&edges[e0]) && rendered.contains(&edges[e1]) {
                                saw_diag_only_finer = true;
                            }
                        }
                    }
                }
            }
        }
        assert!(saw_same && saw_coarser && saw_finer);
        assert!(
            saw_diag_only_coarser,
            "expected at least one diagonal-only Coarser corner"
        );
        assert!(
            saw_diag_only_finer,
            "expected at least one diagonal-only Finer corner"
        );
    }

    #[test]
    fn corner_lod_bounded_cap() {
        // Bounded SphericalCap view where out-of-bounds siblings remain resident (and were
        // even subdivided by a wider view in the same cache): culled neighbors must report Same,
        // never Finer or Coarser.
        let dir = na::Unit::new_normalize(na::Vector3::new(0.2873, 1.0, 1.0));
        let wide_params = perspective(na::Point3::from(dir.into_inner()), 8);
        let narrow_cap = ViewParams {
            max_depth: 5,
            lod: None,
            bounds: Some(SphericalCap {
                direction: dir,
                half_angle: 0.05,
            }),
        };
        let slots = slots_needed(8, Some(MIN_UNIT_DELTA_SPLIT_FACTOR), None)
            + slots_needed(5, None, Some(0.05));
        let mut mgr = Manager::new(
            slots,
            Config {
                max_neighbor_delta: 4,
            },
        );
        let mut wide_view = View::new();
        let mut narrow_view = View::new();
        let mut transfers = Vec::new();
        loop {
            {
                let mut update = mgr.update(&mut transfers);
                update.view(&mut wide_view, wide_params);
                update.view(&mut narrow_view, narrow_cap);
            }
            assert_neighborhood_invariant(&mgr, &wide_view, false);
            assert_neighborhood_invariant(&mgr, &narrow_view, false);
            if transfers.is_empty() {
                break;
            }
            for chunk in transfers.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }
        assert_neighborhood_invariant(&mgr, &wide_view, true);
        assert_neighborhood_invariant(&mgr, &narrow_view, false);
        assert!(!narrow_view.renderable().is_empty());
        for &(_, n, _) in narrow_view.renderable() {
            assert_eq!(n.corners.to_array(), [CornerLod::Same; 4]);
        }
    }

    #[test]
    fn corner_lod_multi_view_isolation() {
        // Two perspective views with different max_depth sharing one Manager: the coarser view's
        // corners must not see Finer from the finer view's subdivisions.
        let dir = na::Unit::new_normalize(na::Vector3::new(0.2873, 1.0, 1.0));
        let fine_params = perspective(na::Point3::from(dir.into_inner()), 8);
        let coarse_params = perspective(na::Point3::from(dir.into_inner()), 3);
        let slots = slots_needed(8, Some(MIN_UNIT_DELTA_SPLIT_FACTOR), None)
            + slots_needed(3, Some(MIN_UNIT_DELTA_SPLIT_FACTOR), None);
        let mut mgr = Manager::new(
            slots,
            Config {
                max_neighbor_delta: 4,
            },
        );
        let mut fine_view = View::new();
        let mut coarse_view = View::new();
        let mut transfers = Vec::new();
        loop {
            {
                let mut update = mgr.update(&mut transfers);
                update.view(&mut fine_view, fine_params);
                update.view(&mut coarse_view, coarse_params);
            }
            if transfers.is_empty() {
                break;
            }
            for chunk in transfers.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
        }
        assert_neighborhood_invariant(&mgr, &fine_view, true);
        assert_neighborhood_invariant(&mgr, &coarse_view, true);
        let mut saw_coarse_max = false;
        for &(c, n, _) in coarse_view.renderable() {
            if c.depth == 3 {
                saw_coarse_max = true;
                assert!(
                    n.corners
                        .to_array()
                        .iter()
                        .all(|&lod| lod != CornerLod::Finer),
                    "depth-3 chunk {c:?} in coarse_view leaked Finer from finer view: {:?}",
                    n.corners
                );
            }
        }
        assert!(saw_coarse_max);
    }
}
