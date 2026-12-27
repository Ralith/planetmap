#[cfg(feature = "fearless_simd")]
use fearless_simd::Simd;
use na::RealField;

#[cfg(feature = "fearless_simd")]
use crate::cubemap::SampleIterSimd;
use crate::cubemap::{Coords, Edge, Face, SampleIter};

/// A node of a quadtree on a particular cubemap face
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct Chunk {
    /// Coordinates within the set of nodes at this depth in the quadtree
    pub coords: Coords,
    /// Depth in the quadtree
    pub depth: u8,
}

impl Chunk {
    /// Lower bound on `sqrt(self.spherical_area()) / self.edge_length()`, attained at face edge
    /// midpoints.
    pub const MIN_WIDTH_FACTOR: f64 = 0.680_477;

    /// Upper bound on `sqrt(self.spherical_area()) / self.edge_length()`, attained at cube
    /// corners.
    pub const MAX_WIDTH_FACTOR: f64 = 0.770_64;

    /// Upper bound on the Euclidean distance from a chunk's center ([`origin`](Self::origin)) to
    /// any of its corners, divided by `sqrt(self.spherical_area())`, attained near cube corners.
    pub const MAX_CORNER_RATIO: f64 = 0.931;

    /// The top-level chunk corresponding to a particular cubemap face
    pub fn root(face: Face) -> Self {
        Self {
            coords: Coords { x: 0, y: 0, face },
            depth: 0,
        }
    }

    /// Compute the chunk at `depth` that intersects the vector from the origin towards `dir`
    pub fn from_vector(depth: u8, dir: &na::Vector3<f32>) -> Self {
        Self {
            coords: Coords::from_vector(2u32.pow(depth as u32), dir),
            depth,
        }
    }

    /// Select all `Chunk`s of a certain depth intersecting a cone opening towards `direction` with
    /// half-angle `theta`
    pub fn neighborhood(
        depth: u8,
        direction: na::Vector3<f32>,
        theta: f32,
    ) -> impl Iterator<Item = Self> {
        Coords::neighborhood(2u32.pow(depth.into()), direction, theta)
            .map(move |coords| Self { coords, depth })
    }

    /// The smallest chunk that contains this chunk
    pub fn parent(&self) -> Option<Self> {
        let depth = self.depth.checked_sub(1)?;
        Some(Self {
            coords: Coords {
                x: self.coords.x / 2,
                y: self.coords.y / 2,
                face: self.coords.face,
            },
            depth,
        })
    }

    /// Iterator over the path from this chunk to the root, inclusive
    pub fn path(self) -> Path {
        Path { chunk: Some(self) }
    }

    /// The largest chunks contained by this chunk
    pub fn children(&self) -> [Self; 4] {
        let depth = self.depth + 1;
        let (x, y) = (self.coords.x * 2, self.coords.y * 2);
        let face = self.coords.face;
        [
            Chunk {
                coords: Coords { x, y, face },
                depth,
            },
            Chunk {
                coords: Coords { x, y: y + 1, face },
                depth,
            },
            Chunk {
                coords: Coords { x: x + 1, y, face },
                depth,
            },
            Chunk {
                coords: Coords {
                    x: x + 1,
                    y: y + 1,
                    face,
                },
                depth,
            },
        ]
    }

    /// Chunks that share an edge with this chunk
    pub fn neighbors(&self) -> [Self; 4] {
        let x = self.coords.neighbors(self.resolution());
        let depth = self.depth;
        [
            Chunk {
                coords: x[Edge::Nx],
                depth,
            },
            Chunk {
                coords: x[Edge::Ny],
                depth,
            },
            Chunk {
                coords: x[Edge::Px],
                depth,
            },
            Chunk {
                coords: x[Edge::Py],
                depth,
            },
        ]
    }

    /// Chunks that share only a corner with this chunk, in row-major `[(-x, -y), (+x, -y),
    /// (-x, +y), (+x, +y)]` order (matching [`samples`](Self::samples)`(2)`).
    ///
    /// Returns `None` for any corner that lies on a cube corner, where only 3 chunks meet.
    pub fn diagonal_neighbors(&self) -> [Option<Self>; 4] {
        let depth = self.depth;
        self.coords
            .diagonal_neighbors(self.resolution())
            .map(|coords| coords.map(|coords| Chunk { coords, depth }))
    }

    /// Length of one of this chunk's edges before mapping onto the sphere
    pub fn edge_length<N: RealField>(&self) -> N {
        Coords::edge_length(self.resolution())
    }

    /// Approximate surface area of this chunk on the unit sphere (in steradians), evaluated via
    /// the local area Jacobian at the chunk's center
    ///
    /// Its square root (the side length of an equal-area square on the unit sphere) always lies
    /// within `[edge_length * Self::MIN_WIDTH_FACTOR, edge_length * Self::MAX_WIDTH_FACTOR]`.
    pub fn spherical_area(&self) -> f64 {
        self.center_and_area().1
    }

    /// Unit-sphere center and local spherical area (`edge_length^2 * J`) of this chunk.
    pub(crate) fn center_and_area(&self) -> (na::Vector3<f64>, f64) {
        let edge_length = self.edge_length::<f64>();
        let u = (f64::from(self.coords.x) + 0.5) * edge_length - 1.0;
        let v = (f64::from(self.coords.y) + 0.5) * edge_length - 1.0;
        let wu = crate::cubemap::warp(u);
        let wv = crate::cubemap::warp(v);
        let r2 = wu * wu + wv * wv + 1.0;
        let r = r2.sqrt();
        let center = self.coords.face.basis() * na::Vector3::new(wu / r, wv / r, 1.0 / r);
        let jacobian = crate::cubemap::dwarp(u) * crate::cubemap::dwarp(v) / (r2 * r);
        (center, edge_length * edge_length * jacobian)
    }

    /// Location of the center of this chunk on the surface of the sphere
    ///
    /// Shorthand for `direction(&[0.5; 2].into())`.
    pub fn origin<N: RealField + Copy>(&self) -> na::Unit<na::Vector3<N>> {
        let size = self.edge_length::<N>();
        let vec = na::Vector2::new(self.coords.x, self.coords.y)
            .map(f64::from)
            .cast::<N>()
            .map(|x| (x + na::convert(0.5)) * size - na::convert(1.0))
            .map(crate::cubemap::warp);
        self.coords.face.basis() * na::Unit::new_normalize(vec.push(na::convert(1.0)))
    }

    /// Returns a grid of resolution^2 directions contained by the chunk, in scan-line order
    pub fn samples<N: RealField + Copy>(&self, resolution: u32) -> SampleIter<N> {
        self.coords.samples(self.resolution(), resolution)
    }

    /// Returns a grid of resolution^2 directions contained by the chunk, in scan-line order
    ///
    /// Because this returns data in batches of `S::VF32_WIDTH`, a few excess values will be
    /// computed at the end for any `resolution` whose square is not a multiple of the batch size.
    #[cfg(feature = "fearless_simd")]
    pub fn samples_ps<S: Simd>(&self, simd: S, resolution: u32) -> SampleIterSimd<S> {
        self.coords.samples_ps(simd, self.resolution(), resolution)
    }

    /// Compute the direction identified by a [0..1]^2 vector on this chunk
    pub fn direction<N: RealField + Copy>(
        &self,
        coords: &na::Point2<N>,
    ) -> na::Unit<na::Vector3<N>> {
        self.coords.direction(self.resolution(), coords)
    }

    /// Number of chunks at this depth along a cubemap edge, i.e. 2^depth
    pub fn resolution(&self) -> u32 {
        2u32.pow(self.depth as u32)
    }
}

pub struct Path {
    chunk: Option<Chunk>,
}

impl Iterator for Path {
    type Item = Chunk;
    fn next(&mut self) -> Option<Chunk> {
        let chunk = self.chunk?;
        self.chunk = chunk.parent();
        Some(chunk)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len(), Some(self.len()))
    }
}

impl ExactSizeIterator for Path {
    fn len(&self) -> usize {
        self.chunk.map_or(0, |x| x.depth as usize + 1)
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use approx::*;

    #[test]
    fn neighbors() {
        use self::Face::*;
        // Every face chunk's neighbors are the face's neighbors
        for face in Face::iter() {
            for (&(neighbor_face, _, _), &neighbor_chunk) in
                face.neighbors().iter().zip(&Chunk::root(face).neighbors())
            {
                assert_eq!(Chunk::root(neighbor_face), neighbor_chunk);
            }
        }

        let chunk = Chunk::root(Face::Pz).children()[0];
        assert_eq!(
            chunk.neighbors()[0],
            Chunk {
                coords: Coords {
                    x: 0,
                    y: 1,
                    face: Nx
                },
                depth: 1,
            }
        );
        assert_eq!(
            chunk.neighbors()[1],
            Chunk {
                coords: Coords {
                    x: 0,
                    y: 1,
                    face: Ny
                },
                depth: 1,
            }
        );
        assert_eq!(
            chunk.neighbors()[2],
            Chunk {
                coords: Coords {
                    x: 1,
                    y: 0,
                    face: Pz
                },
                depth: 1,
            }
        );
        assert_eq!(
            chunk.neighbors()[3],
            Chunk {
                coords: Coords {
                    x: 0,
                    y: 1,
                    face: Pz
                },
                depth: 1,
            }
        );

        let chunk = Chunk {
            depth: 1,
            coords: Coords {
                x: 1,
                y: 0,
                face: Px,
            },
        };
        assert_eq!(chunk.neighbors()[0b01].neighbors()[0b10], chunk);

        // Every chunk is its neighbor's neighbor
        // Depth 2 to ensure we get all the interesting cases
        for grandparent in Face::iter().map(Chunk::root) {
            for parent in grandparent.children().iter() {
                for chunk in parent.children().iter() {
                    for &neighbor in chunk.neighbors().iter() {
                        assert!(neighbor.neighbors().iter().any(|x| x == chunk));
                    }
                }
            }
        }
    }

    #[test]
    fn diagonal_neighbors() {
        let corner_coord = 1.0 / 3.0f64.sqrt();

        // Depth 0: every corner of every root face is a cube corner -> all None
        for face in Face::iter() {
            assert_eq!(Chunk::root(face).diagonal_neighbors(), [None; 4]);
        }

        // Depths 1..=3: exhaustively verify every chunk across all 6 faces
        for depth in 1..=3 {
            let res = 1u32 << depth;
            let mut none_count = 0usize;
            for face in Face::iter() {
                for y in 0..res {
                    for x in 0..res {
                        let chunk = Chunk {
                            coords: Coords { x, y, face },
                            depth,
                        };
                        let edge_neighbors = chunk.neighbors();
                        let diag_neighbors = chunk.diagonal_neighbors();
                        let corners: Vec<_> = chunk.samples::<f64>(2).collect();
                        assert_eq!(corners.len(), 4);

                        for (i, (&diag, &corner)) in diag_neighbors.iter().zip(&corners).enumerate()
                        {
                            match diag {
                                Some(other) => {
                                    assert_ne!(other, chunk);
                                    assert!(!edge_neighbors.contains(&other));
                                    // Must share the exact corner vertex at index `i`
                                    let shared = other
                                        .samples::<f64>(2)
                                        .filter(|c| {
                                            (c.into_inner() - corner.into_inner()).norm() < 1e-12
                                        })
                                        .count();
                                    assert_eq!(
                                        shared, 1,
                                        "chunk {chunk:?} corner {i}: diagonal neighbor {other:?} does not share corner {corner:?}"
                                    );
                                    // Symmetry: `other` must list `chunk` among its diagonal neighbors
                                    assert!(
                                        other.diagonal_neighbors().contains(&Some(chunk)),
                                        "chunk {chunk:?} corner {i}: diagonal neighbor {other:?} is not symmetric"
                                    );
                                }
                                None => {
                                    none_count += 1;
                                    // Only cube corners have no diagonal neighbor
                                    assert_abs_diff_eq!(
                                        corner.x.abs(),
                                        corner_coord,
                                        epsilon = 1e-12
                                    );
                                    assert_abs_diff_eq!(
                                        corner.y.abs(),
                                        corner_coord,
                                        epsilon = 1e-12
                                    );
                                    assert_abs_diff_eq!(
                                        corner.z.abs(),
                                        corner_coord,
                                        epsilon = 1e-12
                                    );
                                }
                            }
                        }
                    }
                }
            }
            // 8 cube corners * 3 chunks meeting at each corner = 24
            assert_eq!(none_count, 24);
        }
    }

    #[test]
    fn parents() {
        for grandparent in Face::iter().map(Chunk::root) {
            for &parent in grandparent.children().iter() {
                assert_eq!(parent.parent(), Some(grandparent));
                for chunk in parent.children().iter() {
                    assert_eq!(chunk.parent(), Some(parent));
                }
            }
        }
    }

    #[test]
    fn sample_count() {
        let chunk = Chunk::root(Face::Pz);
        for i in 0..4 {
            assert_eq!(chunk.samples::<f32>(i).count(), (i * i) as usize);
        }
    }

    #[test]
    fn sample_sanity() {
        assert_eq!(
            Chunk::root(Face::Pz).samples::<f32>(1).next().unwrap(),
            na::Vector3::z_axis()
        );

        let chunk = Chunk::root(Face::Pz).children()[1];
        assert!(chunk.samples::<f32>(2).any(|x| x == na::Vector3::z_axis()));

        // Every face's
        for face in Face::iter() {
            // immediate children
            for chunk in &Chunk::root(face).children() {
                // each have one sample at exactly the center of the face
                assert_eq!(
                    chunk
                        .samples::<f32>(2)
                        .filter(|&x| x == face.basis() * na::Vector3::z_axis())
                        .count(),
                    1
                );
                // and another at a corner
                let corner = 1.0 / 3.0f32.sqrt();
                assert_eq!(
                    chunk
                        .samples::<f32>(2)
                        .filter(|&x| abs_diff_eq!(x.x.abs(), corner)
                            && abs_diff_eq!(x.y.abs(), corner)
                            && abs_diff_eq!(x.z.abs(), corner))
                        .count(),
                    1
                );
            }
        }
    }

    #[test]
    fn sample_lod_boundaries() {
        let chunk = Chunk {
            depth: 10,
            coords: Coords {
                x: 12,
                y: 34,
                face: Face::Pz,
            },
        };
        let children = chunk.children();
        let neighbor = chunk.neighbors()[0];
        assert_eq!(
            children[0]
                .samples::<f32>(5)
                .map(|child_vert| neighbor
                    .samples(5)
                    .filter(|&neighbor_vert| neighbor_vert == child_vert)
                    .count())
                .sum::<usize>(),
            3
        );
    }

    #[test]
    fn origin_sanity() {
        assert_eq!(Chunk::root(Face::Pz).origin::<f32>(), na::Vector3::z_axis());

        let chunk = Chunk {
            coords: Coords {
                x: 12,
                y: 47,
                face: Face::Px,
            },
            depth: 12,
        };
        assert_eq!(
            chunk,
            Chunk::from_vector(chunk.depth, chunk.origin().as_ref())
        );

        assert_abs_diff_eq!(chunk.origin(), chunk.direction(&na::Point2::new(0.5, 0.5)));
    }

    #[test]
    #[cfg(feature = "fearless_simd")]
    fn simd_samples() {
        use fearless_simd::{Fallback, SimdBase};

        let chunk = Chunk::root(Face::Pz);

        let mut samples = chunk.samples(5);
        for coords in chunk.samples_ps(Fallback::new(), 5) {
            let [x, y, z] = coords.map(<[f32; <Fallback as Simd>::f32s::LEN]>::from);
            for i in 0..<Fallback as Simd>::f32s::LEN {
                let reference = if let Some(v) = samples.next() {
                    v
                } else {
                    break;
                };
                assert_relative_eq!(x[i], reference.x, epsilon = 1e-4);
                assert_relative_eq!(y[i], reference.y, epsilon = 1e-4);
                assert_relative_eq!(z[i], reference.z, epsilon = 1e-4);
            }
        }
    }

    #[test]
    fn path() {
        let leaf = Chunk {
            coords: Coords {
                x: 1,
                y: 1,
                face: Face::Py,
            },
            depth: 1,
        };
        assert_eq!(
            leaf.path().collect::<Vec<_>>(),
            [leaf, leaf.parent().unwrap()]
        );
    }

    #[test]
    fn width_factor_bounds() {
        // Directly validate `Chunk::MIN_WIDTH_FACTOR` and `Chunk::MAX_WIDTH_FACTOR` over [0, 1]^2
        // including exact boundary points (edge midpoints and cube corners), which covers [-1, 1]^2
        // by symmetry.
        const STEPS: u32 = 256;
        let mut min_j = f64::INFINITY;
        let mut max_j = 0.0f64;
        for iy in 0..=STEPS {
            let v = f64::from(iy) / f64::from(STEPS);
            let wv = crate::cubemap::warp(v);
            let dwv = crate::cubemap::dwarp(v);
            for ix in 0..=STEPS {
                let u = f64::from(ix) / f64::from(STEPS);
                let wu = crate::cubemap::warp(u);
                let dwu = crate::cubemap::dwarp(u);
                let r2 = wu * wu + wv * wv + 1.0;
                let j = dwu * dwv / (r2 * r2.sqrt());
                min_j = min_j.min(j);
                max_j = max_j.max(j);
            }
        }
        let min_sqrt_j = min_j.sqrt();
        let max_sqrt_j = max_j.sqrt();
        assert!(
            (Chunk::MIN_WIDTH_FACTOR..Chunk::MIN_WIDTH_FACTOR + 1e-5).contains(&min_sqrt_j),
            "Chunk::MIN_WIDTH_FACTOR ({}) does not tightly bound min sqrt(J) ({min_sqrt_j})",
            Chunk::MIN_WIDTH_FACTOR
        );
        assert!(
            max_sqrt_j <= Chunk::MAX_WIDTH_FACTOR && max_sqrt_j > Chunk::MAX_WIDTH_FACTOR - 1e-5,
            "Chunk::MAX_WIDTH_FACTOR ({}) does not tightly bound max sqrt(J) ({max_sqrt_j})",
            Chunk::MAX_WIDTH_FACTOR
        );

        let depth = 6;
        let res = 1u32 << depth;
        for y in 0..res {
            for x in 0..res {
                let chunk = Chunk {
                    coords: Coords {
                        x,
                        y,
                        face: Face::Pz,
                    },
                    depth,
                };
                let edge_length = chunk.edge_length::<f64>();
                let width = chunk.spherical_area().sqrt();
                assert!(width >= edge_length * Chunk::MIN_WIDTH_FACTOR);
                assert!(width <= edge_length * Chunk::MAX_WIDTH_FACTOR);
            }
        }
    }

    #[test]
    fn corner_ratio_bounds() {
        let depth = 6;
        let res = 1u32 << depth;
        let mut max_corner_ratio = 0.0f64;
        for y in 0..res {
            for x in 0..res {
                let chunk = Chunk {
                    coords: Coords {
                        x,
                        y,
                        face: Face::Pz,
                    },
                    depth,
                };
                let width = chunk.spherical_area().sqrt();
                let center = chunk.origin::<f64>().into_inner();
                for &(cx, cy) in &[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                    let corner = chunk
                        .direction::<f64>(&na::Point2::new(cx, cy))
                        .into_inner();
                    let ratio = (corner - center).norm() / width;
                    max_corner_ratio = max_corner_ratio.max(ratio);
                }
            }
        }
        assert!(
            max_corner_ratio <= Chunk::MAX_CORNER_RATIO
                && max_corner_ratio > Chunk::MAX_CORNER_RATIO - 1e-2,
            "Chunk::MAX_CORNER_RATIO ({}) does not tightly bound max corner ratio ({max_corner_ratio})",
            Chunk::MAX_CORNER_RATIO
        );
    }
}
