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

/// Minimum [`ViewKind::Perspective::split_factor`] that keeps LoD deltas across chunk edges at
/// most 1 (except against hemisphere-culled root faces).
///
/// Equals `1.30 * sqrt(2.5) ≈ 2.0555`, just above the ~2.027 analytical minimum on the warped
/// cubemap.
///
/// Callers using continuous distance-based geomorphing may want a higher value (for example
/// `>= 3.0`) so that their vertex morph ramp `[d_start, d_end]` fits cleanly between a child
/// chunk's outer corner distance and its parent's inner corner distance.
pub const MIN_UNIT_DELTA_SPLIT_FACTOR: f64 = 2.055_480_479_109_446_6;

/// Geometry of a [`View`], determining which chunks are selected
#[derive(Debug, Copy, Clone)]
#[non_exhaustive]
pub enum ViewKind {
    /// Perspective camera at `origin`, scaled such that points on the unit sphere's surface are
    /// 1.0 units from the origin.
    ///
    /// Covers the entire sphere, subdividing chunks near `origin` up to the view's maximum depth.
    ///
    /// # Split predicate
    ///
    /// A chunk at `depth < max_depth` subdivides if and only if both:
    ///
    /// 1. Its center lies on the camera-facing hemisphere: `center.dot(origin) >= 0.0`, where
    ///    `center = chunk.origin::<f64>()`.
    /// 2. The squared Euclidean distance from `center` to `origin` is at most
    ///    `split_factor^2 * chunk.spherical_area()` (equivalently,
    ///    `||center - origin|| <= split_factor * sqrt(chunk.spherical_area())`).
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
    Perspective {
        /// Camera position in planet-centered unit-sphere coordinates.
        origin: na::Point3<f64>,
        /// Subdivision distance threshold in units of `sqrt(chunk.spherical_area())`.
        ///
        /// Larger values subdivide farther from `origin`, increasing detail and slot usage as
        /// `O(split_factor^2)` per depth. Values below `~2.027` may produce LoD deltas greater
        /// than 1 across chunk edges; use at least [`MIN_UNIT_DELTA_SPLIT_FACTOR`] to keep edge
        /// LoD deltas `<= 1`.
        split_factor: f64,
    },
    /// Uniform-depth region covering a spherical cap centered on `direction` with angular radius
    /// `half_angle` (in radians).
    ///
    /// Chunks outside the cap are culled and neither rendered nor transferred.
    SphericalCap {
        direction: na::Unit<na::Vector3<f64>>,
        half_angle: f64,
    },
}

/// Lower bound on the local spherical surface area factor on `[-1, 1]^2`, attained at face edge
/// midpoints `(±1, 0)` and `(0, ±1)` where it equals ~0.4630495.
const MIN_AREA_FACTOR: f64 = Chunk::MIN_WIDTH_FACTOR * Chunk::MIN_WIDTH_FACTOR;

/// Upper bound on the number of slots needed to represent maximum detail for a single worst-case
/// [`ViewKind::Perspective`] viewpoint at or above the unit sphere's surface with the given
/// `max_depth` and `split_factor`.
///
/// Scales conservatively as `O(split_factor^2)` per depth level.
pub fn perspective_slots_needed(max_depth: u8, split_factor: f64) -> usize {
    // The 6 depth-0 root faces are always visited.
    let mut total_slots = 6usize;
    if max_depth == 0 || split_factor <= 0.0 || split_factor.is_nan() {
        return total_slots;
    }

    // For each parent depth `d < max_depth`, bound the number of chunks whose centers satisfy both
    // `center.dot(origin) >= 0` and `||center - origin|| <= split_factor * L_d * sqrt(J)`.
    //
    // For any viewpoint `origin` with `||origin|| >= 1`, the worst case is on the unit sphere
    // (`||origin|| == 1`). Every point of every subdivided depth-`d` chunk lies within Euclidean
    // chord distance `r_bound = min(2, min(sqrt(2), split_factor * L_d * Chunk::MAX_WIDTH_FACTOR) +
    // c_max(d))` of `origin`. By Archimedes' hat-box theorem, that spherical cap has exact surface
    // area `PI * r_bound^2`, and each disjoint chunk at depth `d` has spherical area at least
    // `MIN_AREA_FACTOR * L_d^2`. Each subdivided parent adds 4 child slots at depth `d + 1`.
    for d in 0..max_depth {
        let parent_cap = if d == 0 {
            // At most 5 root faces can satisfy `center.dot(origin) >= 0` for `||origin|| >= 1`.
            5usize
        } else {
            6usize.checked_shl(2 * u32::from(d)).unwrap_or(usize::MAX)
        };
        let edge_length = 2.0_f64.powi(1 - i32::from(d));
        let r_center =
            (split_factor * edge_length * Chunk::MAX_WIDTH_FACTOR).min(std::f64::consts::SQRT_2);
        let c_max = 2.0 * (0.5 * max_chunk_radius(d)).sin();
        let r_bound = (r_center + c_max).min(2.0);
        let cap_area = std::f64::consts::PI * r_bound * r_bound;
        let min_chunk_area = MIN_AREA_FACTOR * edge_length * edge_length;
        let count = (cap_area / min_chunk_area).floor();
        let subdivided = if count >= parent_cap as f64 {
            parent_cap
        } else {
            count as usize
        };
        total_slots = total_slots.saturating_add(subdivided.saturating_mul(4));
    }
    total_slots
}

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

/// Upper bound on the number of slots needed for a single [`ViewKind::SphericalCap`] view with the
/// given `half_angle` (in radians) and `max_depth`, independent of direction.
pub fn spherical_cap_slots_needed(half_angle: f64, max_depth: u8) -> usize {
    if half_angle < 0.0 || half_angle.is_nan() {
        return 0;
    }

    let mut total_slots = 0usize;
    for d in 0..=max_depth {
        let level_cap = 6usize.checked_shl(2 * u32::from(d)).unwrap_or(usize::MAX);
        let r_max = max_chunk_radius(d);
        // Every point of every visited chunk lies within `half_angle + 2 * r_max` of the cap
        // direction by the triangle inequality, so their disjoint areas pack inside that cap.
        let bound_angle = half_angle + 2.0 * r_max;
        let level_slots = if bound_angle >= std::f64::consts::PI {
            level_cap
        } else {
            let sin_half = (0.5 * bound_angle).sin();
            let cap_area = 4.0 * std::f64::consts::PI * sin_half * sin_half;
            let min_chunk_area = MIN_AREA_FACTOR * 4.0_f64.powi(1 - i32::from(d));
            let count = (cap_area / min_chunk_area).ceil();
            if count >= usize::MAX as f64 {
                level_cap
            } else {
                (count as usize).min(level_cap)
            }
        };
        total_slots = total_slots.saturating_add(level_slots);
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
        kind: ViewKind,
        max_depth: u8,
        dedup: bool,
        transfers: &mut Vec<Chunk>,
    ) {
        view.render.clear();
        // Even IDs mark rendered leaf chunks; `walk_id + 1` marks subdivided internal nodes so
        // the neighborhood pass can stop immediately upon hitting a subdivided neighbor/ancestor.
        let walk_id = self.next_walk_id();

        let needs_neighborhood = match kind {
            ViewKind::Perspective {
                origin,
                split_factor,
            } => {
                let effective_max_depth = if split_factor > 0.0 { max_depth } else { 0 };
                let ctx = PerspectiveWalk {
                    origin,
                    split_factor_sq: split_factor * split_factor,
                    max_depth: effective_max_depth,
                    walk_id,
                    dedup,
                };
                for chunk in Face::iter().map(Chunk::root) {
                    let slot = self.index.get(&chunk).copied();
                    self.walk_perspective(
                        &ctx,
                        view,
                        transfers,
                        ChunkState {
                            chunk,
                            slot,
                            renderable: slot.is_some_and(|idx| self.chunks[idx as usize].ready),
                        },
                    );
                }
                true
            }
            ViewKind::SphericalCap {
                direction,
                half_angle,
            } => {
                if half_angle < 0.0 || half_angle.is_nan() {
                    return;
                }
                let mut cos_thresholds = [-2.0; 32];
                for (d, threshold) in cos_thresholds
                    .iter_mut()
                    .enumerate()
                    .take(usize::from(max_depth).min(31) + 1)
                {
                    let angle = half_angle + max_chunk_radius(d as u8);
                    if angle < std::f64::consts::PI {
                        *threshold = angle.cos();
                    }
                }
                let mut ctx = CapWalk {
                    direction: direction.into_inner(),
                    half_angle,
                    cos_thresholds,
                    max_depth,
                    walk_id,
                    dedup,
                    needs_neighborhood: false,
                };
                for chunk in Face::iter().map(Chunk::root) {
                    let slot = self.index.get(&chunk).copied();
                    if !self.intersects_cap(&chunk, slot, &ctx.direction, ctx.cos_thresholds[0]) {
                        continue;
                    }
                    self.walk_cap(
                        &mut ctx,
                        view,
                        transfers,
                        ChunkState {
                            chunk,
                            slot,
                            renderable: slot.is_some_and(|idx| self.chunks[idx as usize].ready),
                        },
                    );
                }
                ctx.needs_neighborhood
            }
        };

        if !needs_neighborhood {
            return;
        }

        // Compute the neighborhood of each rendered chunk in this view.
        for &mut (chunk, ref mut neighborhood, _) in &mut view.render {
            for (edge, neighbor) in Edge::iter().zip(chunk.neighbors().iter()) {
                for x in neighbor.path() {
                    let slot = match self.index.get(&x) {
                        None => continue,
                        Some(&x) => x,
                    };
                    let state = &self.chunks[slot as usize];
                    if state.rendered_in_walk == walk_id {
                        neighborhood[edge] =
                            (chunk.depth - x.depth).min(self.config.max_neighbor_delta);
                        break;
                    } else if state.rendered_in_walk == walk_id + 1 {
                        break;
                    }
                }
            }
        }
    }

    #[inline]
    fn intersects_cap(
        &self,
        chunk: &Chunk,
        slot: Option<u32>,
        direction: &na::Vector3<f64>,
        cos_threshold: f64,
    ) -> bool {
        if cos_threshold < -1.0 {
            return true;
        }
        let center = match slot {
            Some(idx) => self.chunks[idx as usize].bounds.center,
            None => chunk.origin::<f64>().into_inner(),
        };
        center.dot(direction) >= cos_threshold
    }

    /// Walk the quadtree below `chunk` for a perspective view, recording chunks to render and
    /// transfer.
    fn walk_perspective(
        &mut self,
        ctx: &PerspectiveWalk,
        view: &mut View,
        transfers: &mut Vec<Chunk>,
        chunk: ChunkState,
    ) {
        // If this chunk is already associated with a cache slot, preserve that slot; otherwise,
        // tell the caller we want it.
        let bounds = if let Some(idx) = chunk.slot {
            let slot = &mut self.chunks[idx as usize];
            slot.in_frame = self.frame;
            Some(slot.bounds)
        } else {
            self.record_miss(chunk.chunk, ctx.dedup, transfers);
            None
        };

        let subdivide = chunk.chunk.depth < ctx.max_depth && {
            let bounds = bounds.unwrap_or_else(|| SubdivisionBounds::new(&chunk.chunk));
            bounds.contains(&ctx.origin, ctx.split_factor_sq)
        };
        if !subdivide {
            if chunk.renderable {
                let slot_idx = chunk.slot.unwrap();
                self.chunks[slot_idx as usize].rendered_in_walk = ctx.walk_id;
                view.render
                    .push((chunk.chunk, Neighborhood::default(), slot_idx));
            }
            return;
        }

        let children = chunk.chunk.children();
        let child_slots = [
            self.index.get(&children[Edge::Nx]).copied(),
            self.index.get(&children[Edge::Ny]).copied(),
            self.index.get(&children[Edge::Px]).copied(),
            self.index.get(&children[Edge::Py]).copied(),
        ];
        // The children of this chunk might be rendered if:
        let children_renderable = chunk.renderable // this subtree should be rendered at all, and
            && child_slots // every child is already resident in the cache
                .iter()
                .all(|slot| slot.is_some_and(|x| self.chunks[x as usize].ready));
        // If this subtree should be rendered and the children can't be rendered, this chunk must be rendered.
        if chunk.renderable {
            let slot_idx = chunk.slot.unwrap();
            if !children_renderable {
                self.chunks[slot_idx as usize].rendered_in_walk = ctx.walk_id;
                view.render
                    .push((chunk.chunk, Neighborhood::default(), slot_idx));
            } else {
                self.chunks[slot_idx as usize].rendered_in_walk = ctx.walk_id + 1;
            }
        }
        // Recurse into the children
        for (&child, &slot) in children.iter().zip(child_slots.iter()) {
            self.walk_perspective(
                ctx,
                view,
                transfers,
                ChunkState {
                    chunk: child,
                    renderable: children_renderable,
                    slot,
                },
            );
        }
    }

    /// Walk the quadtree below `chunk` for a spherical-cap view, culling chunks outside the cap.
    fn walk_cap(
        &mut self,
        ctx: &mut CapWalk,
        view: &mut View,
        transfers: &mut Vec<Chunk>,
        chunk: ChunkState,
    ) {
        if let Some(idx) = chunk.slot {
            self.chunks[idx as usize].in_frame = self.frame;
        } else {
            self.record_miss(chunk.chunk, ctx.dedup, transfers);
        }

        if chunk.chunk.depth >= ctx.max_depth {
            if chunk.renderable {
                let slot_idx = chunk.slot.unwrap();
                self.chunks[slot_idx as usize].rendered_in_walk = ctx.walk_id;
                view.render
                    .push((chunk.chunk, Neighborhood::default(), slot_idx));
            }
            return;
        }

        let child_depth = chunk.chunk.depth + 1;
        let cos_threshold = ctx
            .cos_thresholds
            .get(usize::from(child_depth))
            .copied()
            .unwrap_or_else(|| {
                let angle = ctx.half_angle + max_chunk_radius(child_depth);
                if angle >= std::f64::consts::PI {
                    -2.0
                } else {
                    angle.cos()
                }
            });

        let children = chunk.chunk.children();
        let mut child_states = [None; 4];
        let mut any_visible = false;
        let mut all_visible_ready = chunk.renderable;

        for (dst, &child) in child_states.iter_mut().zip(children.iter()) {
            let slot = self.index.get(&child).copied();
            if !self.intersects_cap(&child, slot, &ctx.direction, cos_threshold) {
                continue;
            }
            any_visible = true;
            let ready = slot.is_some_and(|x| self.chunks[x as usize].ready);
            all_visible_ready &= ready;
            *dst = Some((child, slot));
        }

        if !any_visible {
            return;
        }

        if chunk.renderable {
            let slot_idx = chunk.slot.unwrap();
            if !all_visible_ready {
                self.chunks[slot_idx as usize].rendered_in_walk = ctx.walk_id;
                view.render
                    .push((chunk.chunk, Neighborhood::default(), slot_idx));
                ctx.needs_neighborhood = true;
            } else {
                self.chunks[slot_idx as usize].rendered_in_walk = ctx.walk_id + 1;
            }
        }

        for (child, slot) in child_states.into_iter().flatten() {
            self.walk_cap(
                ctx,
                view,
                transfers,
                ChunkState {
                    chunk: child,
                    renderable: all_visible_ready,
                    slot,
                },
            );
        }
    }
}

struct PerspectiveWalk {
    origin: na::Point3<f64>,
    split_factor_sq: f64,
    max_depth: u8,
    walk_id: u32,
    dedup: bool,
}

struct CapWalk {
    direction: na::Vector3<f64>,
    half_angle: f64,
    /// Per-depth lower bound `cos(half_angle + max_chunk_radius(d))` on `center.dot(direction)` for
    /// a chunk at depth `d` to intersect the cap, or `-2.0` when the expanded angle is `>= PI` (no
    /// culling).
    cos_thresholds: [f64; 32],
    max_depth: u8,
    walk_id: u32,
    dedup: bool,
    /// Set if any coarser fallback chunk was rendered; when false, all rendered chunks are at
    /// `max_depth` (so all neighbor deltas are 0) and the neighborhood pass can be skipped.
    needs_neighborhood: bool,
}

/// RAII handle for a single cache update pass across one or more [`View`]s
pub struct Update<'m, 't> {
    manager: Option<&'m mut Manager>,
    transfer: &'t mut Vec<Chunk>,
    view_count: usize,
}

impl<'m, 't> Update<'m, 't> {
    /// Compute the renderable chunks for `view` according to `kind` up to `max_depth`, recording
    /// any unavailable chunks needed for target quality.
    pub fn view(&mut self, view: &mut View, kind: ViewKind, max_depth: u8) {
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
        manager.walk(view, kind, max_depth, dedup, self.transfer);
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

/// For each edge of a particular chunk, this represents the number of LoD levels higher that chunk
/// is than its neighbor on that edge.
///
/// Smoothly interpolating across chunk boundaries requires careful attention to these values. In
/// particular, any visualization of chunk data should take care to be continuous at the edge with
/// regard to an adjacent lower-detail level if discontinuities are undesirable. For example,
/// terrain using heightmapped tiles should weld together a subset of the vertices on an edge shared
/// with a lower-detail chunk.
///
/// Note that increases in LoD are not represented here; it is always the responsibility of the
/// higher-detail chunk to account for neighboring lower-detail chunks.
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
        self.center.dot(&viewpoint.coords) >= 0.0
            && (self.center - viewpoint.coords).norm_squared() <= self.area * split_factor_sq
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn needs_subdivision(chunk: &Chunk, viewpoint: &na::Point3<f64>, split_factor: f64) -> bool {
        split_factor > 0.0
            && SubdivisionBounds::new(chunk).contains(viewpoint, split_factor * split_factor)
    }

    fn perspective(origin: na::Point3<f64>) -> ViewKind {
        ViewKind::Perspective {
            origin,
            split_factor: MIN_UNIT_DELTA_SPLIT_FACTOR,
        }
    }

    fn update_single(
        mgr: &mut Manager,
        view: &mut View,
        kind: ViewKind,
        max_depth: u8,
        transfers: &mut Vec<Chunk>,
    ) {
        let mut update = mgr.update(transfers);
        update.view(view, kind, max_depth);
    }

    #[test]
    fn transfer_completeness() {
        let mut mgr = Manager::new(2048, Config::default());
        let mut view = View::new();
        let mut transfers = Vec::new();
        let kind = perspective(na::Point3::from(na::Vector3::z()));
        update_single(&mut mgr, &mut view, kind, 12, &mut transfers);
        assert_eq!(view.renderable().len(), 0);
        for &transfer in &transfers {
            let slot = mgr.allocate(transfer).unwrap();
            mgr.release(slot);
        }
        update_single(&mut mgr, &mut view, kind, 12, &mut transfers);
        assert_eq!(transfers.len(), 0);
        assert_ne!(view.renderable().len(), 0);
    }

    #[test]
    fn slots_needed() {
        assert_eq!(perspective_slots_needed(12, 0.0), 6);
        assert_eq!(perspective_slots_needed(12, -1.0), 6);
        assert_eq!(perspective_slots_needed(12, f64::NAN), 6);
        assert_eq!(perspective_slots_needed(0, MIN_UNIT_DELTA_SPLIT_FACTOR), 6);
        // Infinite split_factor saturates at full hemisphere/tree upper bound
        assert!(perspective_slots_needed(3, f64::INFINITY) >= 6 + 5 * 4);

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
                let needed = perspective_slots_needed(max_depth, split_factor);
                let mut max_transfers = 0;
                for &viewpoint in &viewpoints {
                    let kind = ViewKind::Perspective {
                        origin: viewpoint,
                        split_factor,
                    };
                    // Stream to full convergence in a cache sized strictly to `needed`
                    let mut mgr = Manager::new(needed, Config::default());
                    let mut view = View::new();
                    let mut transfers = Vec::new();
                    update_single(&mut mgr, &mut view, kind, max_depth, &mut transfers);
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
                    update_single(&mut mgr, &mut view, kind, max_depth, &mut transfers);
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
            let kind = ViewKind::Perspective {
                origin: na::Point3::from(na::Vector3::z()),
                split_factor: bad_factor,
            };
            update_single(&mut mgr, &mut view, kind, 8, &mut transfers);
            assert_eq!(transfers.len(), 6);
            assert!(transfers.iter().all(|c| c.depth == 0));
            for chunk in transfers.drain(..) {
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
            update_single(&mut mgr, &mut view, kind, 8, &mut transfers);
            assert!(transfers.is_empty());
            assert_eq!(view.renderable().len(), 6);
        }

        // Two perspective views with different split factors sharing one Manager
        let depth = 6;
        let hi_factor = MIN_UNIT_DELTA_SPLIT_FACTOR * 1.5;
        let lo_factor = 1.0;
        let slots =
            perspective_slots_needed(depth, hi_factor) + perspective_slots_needed(depth, lo_factor);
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
        let hi_kind = ViewKind::Perspective {
            origin,
            split_factor: hi_factor,
        };
        let lo_kind = ViewKind::Perspective {
            origin,
            split_factor: lo_factor,
        };

        loop {
            {
                let mut update = mgr.update(&mut transfers);
                update.view(&mut hi_view, hi_kind, depth);
                update.view(&mut lo_view, lo_kind, depth);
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
    fn neighborhood() {
        use crate::cubemap::Coords;
        let mut mgr = Manager::new(2048, Config::default());
        let mut view = View::new();
        let kind = perspective(na::Point3::from(
            na::Vector3::new(1.0, 1.0, 1.0).normalize(),
        ));
        let mut transfers = Vec::new();
        update_single(&mut mgr, &mut view, kind, 12, &mut transfers);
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
        update_single(&mut mgr, &mut view, kind, 12, &mut transfers);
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
        assert_ne!(
            neighborhood,
            Neighborhood {
                nx: 0,
                ny: 0,
                px: 0,
                py: 0
            }
        );
    }

    #[test]
    fn incremental_transfer() {
        let mut mgr = Manager::new(2048, Config::default());
        let mut view = View::new();
        let kind = perspective(na::Point3::from(na::Vector3::new(0.0, 1.0, 0.0)));
        let mut transfers = Vec::new();
        update_single(&mut mgr, &mut view, kind, 12, &mut transfers);
        let expected = transfers.len();
        const BATCH_SIZE: usize = 17;
        let mut actual = 0;
        while !transfers.is_empty() {
            for &chunk in transfers.iter().take(BATCH_SIZE) {
                actual += 1;
                let slot = mgr.allocate(chunk).unwrap();
                mgr.release(slot);
            }
            update_single(&mut mgr, &mut view, kind, 12, &mut transfers);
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
    }

    #[test]
    fn neighborhood_invariant_north_pole() {
        let max_depth = 12;
        let config = Config {
            max_neighbor_delta: 4,
        };
        let mut mgr = Manager::new(
            perspective_slots_needed(max_depth, MIN_UNIT_DELTA_SPLIT_FACTOR),
            config,
        );
        let mut view = View::new();
        let dir = na::Vector3::new(1e-3f64, 1.0, 1e-3).normalize();
        let kind = perspective(na::Point3::from(dir * (1.0 + 3000.0 / 6_371_000.0)));

        let mut transfer = Vec::new();
        loop {
            update_single(&mut mgr, &mut view, kind, max_depth, &mut transfer);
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
            let slots = perspective_slots_needed(max_depth, MIN_UNIT_DELTA_SPLIT_FACTOR);
            let mut mgr = Manager::new(slots, config);
            let mut view = View::new();
            let mut transfer = Vec::new();

            // Sweep viewpoints on the same manager to also exercise eviction and re-streaming
            for dir in &directions {
                let unit = dir.normalize();
                for &alt in &altitudes {
                    let viewpoint = na::Point3::from(unit * alt);
                    let kind = perspective(viewpoint);
                    loop {
                        update_single(&mut mgr, &mut view, kind, max_depth, &mut transfer);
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
                                || !needs_subdivision(&chunk, &viewpoint, MIN_UNIT_DELTA_SPLIT_FACTOR),
                            "cache ran out of slots before reaching target LoD for {viewpoint:?} at max_depth={max_depth}"
                        );
                        for (edge, neighbor) in Edge::iter().zip(chunk.neighbors().iter()) {
                            // Root faces can be culled by the hemisphere check even while an
                            // adjacent face's depth-1 child subdivides along the shared edge.
                            if n[edge] > 1 {
                                let anc = neighbor
                                    .path()
                                    .find(|x| view.renderable().iter().any(|&(r, _, _)| r == *x))
                                    .unwrap();
                                assert!(
                                    anc.origin::<f64>().dot(&viewpoint.coords) < 0.0,
                                    "chunk {chunk:?} edge {edge:?} has LoD delta {} > 1 against non-culled ancestor {anc:?} for {viewpoint:?}",
                                    n[edge]
                                );
                            }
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
        let kind = ViewKind::SphericalCap {
            direction,
            half_angle,
        };

        // Stream incrementally to verify fallback rendering & neighborhoods at every step
        loop {
            update_single(&mut mgr, &mut view, kind, depth, &mut transfers);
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
        let kind = ViewKind::SphericalCap {
            direction: na::Unit::new_normalize(na::Vector3::new(1.0, 1.0, 1.0)),
            half_angle: -0.1,
        };
        update_single(&mut mgr, &mut view, kind, 3, &mut transfers);
        assert!(transfers.is_empty());
        assert!(view.renderable().is_empty());

        // Zero half_angle -> includes the chunk containing the direction
        let dir = na::Unit::new_normalize(na::Vector3::new(1.0, 1.0, 1.0));
        let kind = ViewKind::SphericalCap {
            direction: dir,
            half_angle: 0.0,
        };
        loop {
            update_single(&mut mgr, &mut view, kind, 3, &mut transfers);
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
        let kind = ViewKind::SphericalCap {
            direction: dir,
            half_angle: std::f64::consts::PI,
        };
        loop {
            update_single(&mut mgr, &mut view, kind, 2, &mut transfers);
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
        let main_kind = ViewKind::Perspective {
            origin: na::Point3::from(dir.into_inner()),
            split_factor: MIN_UNIT_DELTA_SPLIT_FACTOR,
        };
        let minimap_kind = ViewKind::SphericalCap {
            direction: dir,
            half_angle: 0.25,
        };

        loop {
            {
                let mut update = mgr.update(&mut transfers);
                update.view(&mut main_view, main_kind, 8);
                update.view(&mut minimap_view, minimap_kind, 3);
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
        let slots = perspective_slots_needed(depth, MIN_UNIT_DELTA_SPLIT_FACTOR);
        let mut mgr = Manager::new(slots, Config::default());
        let mut view_a = View::new();
        let mut view_b = View::new();
        let mut transfers = Vec::new();

        let kind_a = ViewKind::Perspective {
            origin: na::Point3::from(na::Vector3::z()),
            split_factor: MIN_UNIT_DELTA_SPLIT_FACTOR,
        };
        let kind_b = ViewKind::Perspective {
            origin: na::Point3::from(-na::Vector3::z()),
            split_factor: MIN_UNIT_DELTA_SPLIT_FACTOR,
        };

        // Fully populate view_a
        loop {
            update_single(&mut mgr, &mut view_a, kind_a, depth, &mut transfers);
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
            update_single(&mut mgr, &mut view_b, kind_b, depth, &mut transfers);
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
        assert_eq!(spherical_cap_slots_needed(-0.1, 6), 0);
        assert_eq!(spherical_cap_slots_needed(f64::NAN, 6), 0);
        // Full sphere at depth 2: 6 + 24 + 96 = 126
        assert_eq!(spherical_cap_slots_needed(std::f64::consts::PI, 2), 126);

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
                let needed = spherical_cap_slots_needed(half_angle, max_depth);
                let mut mgr = Manager::new(needed.max(1), Config::default());
                let mut view = View::new();
                let mut transfers = Vec::new();
                for &direction in &directions {
                    let kind = ViewKind::SphericalCap {
                        direction,
                        half_angle,
                    };
                    // Stream to convergence in a fresh manager sized exactly to `needed`
                    let mut fresh = Manager::new(needed.max(1), Config::default());
                    update_single(&mut fresh, &mut view, kind, max_depth, &mut transfers);
                    assert!(
                        transfers.len() <= needed,
                        "max_depth={max_depth}, half_angle={half_angle}, dir={direction:?}: needed {needed}, got {}",
                        transfers.len()
                    );
                    for chunk in transfers.drain(..) {
                        let slot = fresh.allocate(chunk).unwrap();
                        fresh.release(slot);
                    }
                    update_single(&mut fresh, &mut view, kind, max_depth, &mut transfers);
                    assert!(
                        transfers.is_empty(),
                        "max_depth={max_depth}, half_angle={half_angle}: did not converge in {needed} slots"
                    );
                }
                // Also verify eviction/reuse on a single manager sized to `needed`
                for &direction in &directions {
                    let kind = ViewKind::SphericalCap {
                        direction,
                        half_angle,
                    };
                    update_single(&mut mgr, &mut view, kind, max_depth, &mut transfers);
                    for chunk in transfers.drain(..) {
                        let slot = mgr.allocate(chunk).unwrap();
                        mgr.release(slot);
                    }
                    update_single(&mut mgr, &mut view, kind, max_depth, &mut transfers);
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
        let cap_a = ViewKind::SphericalCap {
            direction: na::Unit::new_normalize(na::Vector3::x()),
            half_angle,
        };
        let cap_b = ViewKind::SphericalCap {
            direction: na::Unit::new_normalize(na::Vector3::y()),
            half_angle,
        };
        let cap_c = ViewKind::SphericalCap {
            direction: na::Unit::new_normalize(na::Vector3::z()),
            half_angle,
        };

        // Measure exact slot count for one cap
        let mut probe = Manager::new(1024, Config::default());
        let mut view = View::new();
        let mut transfers = Vec::new();
        update_single(&mut probe, &mut view, cap_a, depth, &mut transfers);
        let cap_slots = transfers.len();
        assert!(cap_slots > 0);

        let mut mgr = Manager::new(cap_slots * 2, Config::default());
        let stream_all = |mgr: &mut Manager, view: &mut View, kind: ViewKind| {
            let mut t = Vec::new();
            loop {
                update_single(mgr, view, kind, depth, &mut t);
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
        update_single(&mut mgr, &mut view, cap_b, depth, &mut transfers);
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
        let cap_child = ViewKind::SphericalCap {
            direction: child_pz.origin::<f64>(),
            half_angle: 0.0,
        };
        update_single(&mut mgr, &mut view, cap_child, 1, &mut transfers);
        assert_eq!(
            mgr.chunks[s0 as usize].in_frame,
            mgr.chunks[s1 as usize].in_frame
        );

        // Now request 1 chunk on the opposite face (-Z at depth 0), forcing 1 eviction.
        let cap_nz = ViewKind::SphericalCap {
            direction: na::Unit::new_normalize(-na::Vector3::z()),
            half_angle: 0.0,
        };
        update_single(&mut mgr, &mut view, cap_nz, 0, &mut transfers);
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
        let cap_pz = ViewKind::SphericalCap {
            direction: na::Unit::new_normalize(na::Vector3::z()),
            half_angle: 0.0,
        };
        let mut update = mgr.update(&mut transfers);
        update.view(&mut view, cap_pz, 0);
        let evicted: Vec<u32> = update.finish().collect();
        assert!(evicted.is_empty());

        // Touch -Z while +Z is also in view: must evict +X (`s_px`), and `transfers` must be
        // readable while iterating evicted slots.
        let cap_nz = ViewKind::SphericalCap {
            direction: na::Unit::new_normalize(-na::Vector3::z()),
            half_angle: 0.0,
        };
        let mut update = mgr.update(&mut transfers);
        update.view(&mut view, cap_pz, 0);
        update.view(&mut view, cap_nz, 0);
        let evicted_iter = update.finish();
        assert_eq!(transfers, [Chunk::root(Face::Nz)]);
        let evicted: Vec<u32> = evicted_iter.collect();
        assert_eq!(evicted, [s_px]);

        // Subsequent non-evicting update must report no evicted slots (no stale scratch data).
        let mut update = mgr.update(&mut transfers);
        update.view(&mut view, cap_pz, 0);
        assert_eq!(update.finish().len(), 0);
    }
}
