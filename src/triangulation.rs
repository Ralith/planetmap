//! Adaptive heightfield quad triangulation
//!
//! Choosing a fixed diagonal across every quad of a heightfield grid causes sharp ridges,
//! V-gullies, and cliff rims running along the opposite diagonal to be cut across by every quad,
//! creating sawtooth artifacts in both rendering and collision detection.
//!
//! This module provides [`should_flip_quad`] and [`adaptive_grid_indices`] so that collision
//! detection (`parry`) and downstream renderers can agree on the exact same per-quad diagonal
//! choice.

/// Decide whether quad `(x, y)` in a row-major `resolution × resolution` height grid should use
/// the flipped `p1–p2` diagonal instead of the default `p0–p3` diagonal.
///
/// For quad `(x, y)` with row-major corners:
/// - `p0 = (x, y)` (height `h00`)
/// - `p1 = (x + 1, y)` (height `h10`)
/// - `p2 = (x, y + 1)` (height `h01`)
/// - `p3 = (x + 1, y + 1)` (height `h11`)
///
/// Let `sample(sx, sy)` clamp `(sx, sy)` to `[0, resolution - 1]` on both axes and return the
/// height at `(cx, cy)`. The two candidate diagonals are scored as:
/// - Default diagonal A (`p0–p3`):
///   - `curv_a = |sample(x - 1, y - 1) - h00 - h11 + sample(x + 2, y + 2)|`
///   - `cost_a = 2 * |h00 - h11| + curv_a`
/// - Flipped diagonal B (`p1–p2`):
///   - `curv_b = |sample(x + 2, y - 1) - h10 - h01 + sample(x - 1, y + 2)|`
///   - `cost_b = 2 * |h10 - h01| + curv_b`
///
/// Returns `true` iff `cost_b < cost_a`, tying to the default (`false`) on equality.
///
/// # Numeric types and quantization
///
/// Heights are converted losslessly to `f64` via `Into<f64>`, supporting both floating-point
/// (`f32`, `f64`) and integer (`u16`, `i16`, `u32`, `i32`, etc.) height arrays with identical
/// arithmetic. Note that if a renderer quantizes `f32` heights to `u16` before calling this
/// predicate while collision uses unquantized `f32` heights, quads very close to a tie
/// (`cost_a ≈ cost_b`) may occasionally disagree due to quantization rounding; pass the same
/// height representation to both sides if bit-exact agreement on near-ties is required.
///
/// # Panics
///
/// Panics if `resolution < 2`, `x >= resolution - 1`, `y >= resolution - 1`, or
/// `heights.len() < (resolution as usize) * (resolution as usize)`.
#[inline]
pub fn should_flip_quad<T: Copy + Into<f64>>(
    heights: &[T],
    resolution: u32,
    x: u32,
    y: u32,
) -> bool {
    assert!(resolution >= 2, "resolution must be at least 2");
    let quad_count = resolution - 1;
    assert!(
        x < quad_count && y < quad_count,
        "quad ({x}, {y}) out of bounds for resolution {resolution}"
    );
    let stride = resolution as usize;
    assert!(
        heights.len() >= stride * stride,
        "heights slice length {} is too small for resolution {resolution}",
        heights.len()
    );

    let max = i64::from(quad_count);
    let sample = |sx: i64, sy: i64| -> f64 {
        let cx = sx.clamp(0, max) as usize;
        let cy = sy.clamp(0, max) as usize;
        heights[cy * stride + cx].into()
    };

    let ix = i64::from(x);
    let iy = i64::from(y);

    let h00 = sample(ix, iy);
    let h10 = sample(ix + 1, iy);
    let h01 = sample(ix, iy + 1);
    let h11 = sample(ix + 1, iy + 1);

    // Group each endpoint difference before summing so the curvature term is symmetric under
    // swapping diagonal ends and avoids cancellation on large constant height offsets.
    let curv_a = ((sample(ix - 1, iy - 1) - h00) + (sample(ix + 2, iy + 2) - h11)).abs();
    let cost_a = 2.0 * (h00 - h11).abs() + curv_a;

    let curv_b = ((sample(ix + 2, iy - 1) - h10) + (sample(ix - 1, iy + 2) - h01)).abs();
    let cost_b = 2.0 * (h10 - h01).abs() + curv_b;

    cost_b < cost_a
}

/// Generate triangle-list vertex indices for a row-major `resolution × resolution` height grid
/// using [`should_flip_quad`] for each quad.
///
/// Emits `6 * (resolution - 1) * (resolution - 1)` indices in row-major quad order (`y` outer,
/// `x` inner), matching the winding order of `planetmap::parry`:
/// - Default (`!flip`, diagonal `p0–p3`): `[p0, p1, p3, p3, p2, p0]`
/// - Flipped (`flip`, diagonal `p1–p2`): `[p0, p1, p2, p1, p3, p2]`
///
/// # Panics
///
/// Panics if `resolution < 2`, `resolution > 256` (whose vertices exceed `u16::MAX`), or
/// `heights.len() < (resolution as usize) * (resolution as usize)`.
pub fn adaptive_grid_indices<T: Copy + Into<f64>>(heights: &[T], resolution: u32) -> Vec<u16> {
    assert!(resolution >= 2, "resolution must be at least 2");
    assert!(
        resolution <= 256,
        "resolution {resolution} exceeds maximum 256 for u16 indices"
    );
    let stride = resolution as usize;
    assert!(
        heights.len() >= stride * stride,
        "heights slice length {} is too small for resolution {resolution}",
        heights.len()
    );

    let quad_count = resolution - 1;
    let mut indices = Vec::with_capacity((quad_count as usize) * (quad_count as usize) * 6);

    for y in 0..quad_count {
        for x in 0..quad_count {
            let p0 = (y * resolution + x) as u16;
            let p1 = p0 + 1;
            let p2 = p0 + resolution as u16;
            let p3 = p2 + 1;
            if should_flip_quad(heights, resolution, x, y) {
                indices.extend_from_slice(&[p0, p1, p2, p1, p3, p2]);
            } else {
                indices.extend_from_slice(&[p0, p1, p3, p3, p2, p0]);
            }
        }
    }

    indices
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_grid<T>(resolution: u32, mut f: impl FnMut(u32, u32) -> T) -> Vec<T> {
        let mut out = Vec::with_capacity((resolution * resolution) as usize);
        for y in 0..resolution {
            for x in 0..resolution {
                out.push(f(x, y));
            }
        }
        out
    }

    #[test]
    fn diagonal_cliff_flip() {
        const RES: u32 = 5;
        // Cliff running along p1–p2 (x + y = const) should flip on the straddling quad (1, 1)
        let cliff_p1_p2_f32 = make_grid(RES, |x, y| if x + y >= 3 { 10.0f32 } else { 0.0 });
        assert!(should_flip_quad(&cliff_p1_p2_f32, RES, 1, 1));

        let cliff_p1_p2_u16 = make_grid(RES, |x, y| if x + y >= 3 { 1000u16 } else { 0 });
        assert!(should_flip_quad(&cliff_p1_p2_u16, RES, 1, 1));

        // Cliff running along p0–p3 (x - y = const) should NOT flip on the straddling quad (1, 1)
        let cliff_p0_p3_f32 = make_grid(RES, |x, y| if x >= y { 10.0f32 } else { 0.0 });
        assert!(!should_flip_quad(&cliff_p0_p3_f32, RES, 1, 1));

        let cliff_p0_p3_u16 = make_grid(RES, |x, y| if x >= y { 1000u16 } else { 0 });
        assert!(!should_flip_quad(&cliff_p0_p3_u16, RES, 1, 1));
    }

    #[test]
    fn symmetric_diagonal_ridge_and_gully() {
        const RES: u32 = 5;

        // Symmetric ridge along p1–p2 (x + y == 3): h00 == h11 and h10 == h01, so only curvature
        // breaks the tie in favor of flipping.
        let ridge_p1_p2 = make_grid(RES, |x, y| {
            let d = (x as i32 + y as i32 - 3).abs();
            10.0f32 - d as f32
        });
        assert!(should_flip_quad(&ridge_p1_p2, RES, 1, 1));

        let ridge_p1_p2_u16 = make_grid(RES, |x, y| {
            let d = (x as i32 + y as i32 - 3).unsigned_abs() as u16;
            1000u16 - d * 100
        });
        assert!(should_flip_quad(&ridge_p1_p2_u16, RES, 1, 1));

        // Symmetric ridge along p0–p3 (x == y): must stay on default diagonal.
        let ridge_p0_p3 = make_grid(RES, |x, y| {
            let d = (x as i32 - y as i32).abs();
            10.0f32 - d as f32
        });
        assert!(!should_flip_quad(&ridge_p0_p3, RES, 1, 1));

        // Symmetric V-gully along p1–p2 (x + y == 3): must flip.
        let gully_p1_p2 = make_grid(RES, |x, y| (x as i32 + y as i32 - 3).abs() as f32);
        assert!(should_flip_quad(&gully_p1_p2, RES, 1, 1));

        let gully_p1_p2_u16 = make_grid(RES, |x, y| {
            (x as i32 + y as i32 - 3).unsigned_abs() as u16 * 100
        });
        assert!(should_flip_quad(&gully_p1_p2_u16, RES, 1, 1));

        // Symmetric V-gully along p0–p3 (x == y): must stay on default diagonal.
        let gully_p0_p3 = make_grid(RES, |x, y| (x as i32 - y as i32).abs() as f32);
        assert!(!should_flip_quad(&gully_p0_p3, RES, 1, 1));
    }

    #[test]
    fn planar_slopes_tie_break_to_default() {
        const RES: u32 = 6;
        let quad_count = RES - 1;

        // Flat plane
        let flat = vec![42.0f32; (RES * RES) as usize];
        for y in 0..quad_count {
            for x in 0..quad_count {
                assert!(!should_flip_quad(&flat, RES, x, y));
            }
        }

        // Axis-aligned slopes along X and Y (including large constant offset to check fp symmetry)
        let slope_x = make_grid(RES, |x, _y| 10_000.0f32 + 0.3 * x as f32);
        let slope_y = make_grid(RES, |_x, y| 10_000.0f32 - 0.7 * y as f32);
        let slope_x_u16 = make_grid(RES, |x, _y| 500u16 + 17 * x as u16);
        for y in 0..quad_count {
            for x in 0..quad_count {
                assert!(!should_flip_quad(&slope_x, RES, x, y));
                assert!(!should_flip_quad(&slope_y, RES, x, y));
                assert!(!should_flip_quad(&slope_x_u16, RES, x, y));
            }
        }
    }

    #[test]
    fn border_quads_clamp_cleanly() {
        // Minimum possible resolution: 2×2 grid (single quad at (0, 0), all neighbors clamp)
        let res2_flip = vec![0.0f32, 10.0, 10.0, 0.0];
        // h00 == h11 == 0, h10 == h01 == 10; clamped corners:
        // s(-1,-1)=h00=0, s(2,2)=h11=0 -> curv_a = 0, cost_a = 0
        // s(2,-1)=h10=10, s(-1,2)=h01=10 -> curv_b = 0, cost_b = 0
        assert!(!should_flip_quad(&res2_flip, 2, 0, 0));

        // Step on 2×2 grid along p1–p2: h00=0, h10=10, h01=10, h11=10 -> flips
        let res2_step = vec![0.0f32, 10.0, 10.0, 10.0];
        assert!(should_flip_quad(&res2_step, 2, 0, 0));

        // Exercise every border quad on a larger grid without panicking
        const RES: u32 = 5;
        let quad_count = RES - 1;
        let grid = make_grid(RES, |x, y| ((x * 3 + y * 5) % 7) as f32);
        for y in 0..quad_count {
            for x in 0..quad_count {
                if x == 0 || x == quad_count - 1 || y == 0 || y == quad_count - 1 {
                    let _ = should_flip_quad(&grid, RES, x, y);
                }
            }
        }
    }

    #[test]
    fn adaptive_grid_indices_matches_predicate() {
        const RES: u32 = 5;
        let heights = make_grid(RES, |x, y| {
            let d = (x as i32 + y as i32 - 3).abs();
            10.0f32 - d as f32
        });
        let indices = adaptive_grid_indices(&heights, RES);
        let quad_count = RES - 1;
        assert_eq!(indices.len(), (quad_count * quad_count * 6) as usize);

        let mut offset = 0;
        for y in 0..quad_count {
            for x in 0..quad_count {
                let p0 = (y * RES + x) as u16;
                let p1 = p0 + 1;
                let p2 = p0 + RES as u16;
                let p3 = p2 + 1;
                let expected = if should_flip_quad(&heights, RES, x, y) {
                    [p0, p1, p2, p1, p3, p2]
                } else {
                    [p0, p1, p3, p3, p2, p0]
                };
                assert_eq!(&indices[offset..offset + 6], &expected);
                offset += 6;
            }
        }
    }
}
