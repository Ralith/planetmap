use std::cmp::Ordering;
use std::marker::PhantomData;
use std::ops::{Index, IndexMut, Neg};
use std::{alloc, fmt, mem, ptr};

#[cfg(feature = "fearless_simd")]
use fearless_simd::{Simd, SimdBase, SimdElement, SimdFloat};
use na::{RealField, SimdRealField};

/// A dense, fixed-resolution, warped cube map
///
/// Useful for storing and manipulating moderate-resolution samplings of radial functions such as
/// spherical heightmaps. Warped to improve spacing of slots compared to a naive cube map, based on
/// the 5th order polynomial method described in "Cube-to-sphere Projections for Procedural
/// Texturing and Beyond" (Zucker, Higashi).
///
/// For addressing purposes, slots along the edges and at the corners of a face do *not* overlap
/// with their neighbors. Note that `Coords::samples` nonetheless *does* produce samples that will
/// overlap along the edges of neighboring `Coords`.
#[derive(Debug)]
#[repr(C)]
pub struct CubeMap<T> {
    resolution: u32,
    data: [T],
}

impl<T> CubeMap<T> {
    /// Access a cubemap in existing memory
    ///
    /// # Safety
    ///
    /// `ptr` must address a `u32` containing the cubemap's resolution, positioned just before the
    /// cubemap's data. The addressed memory must outlive `'a` and have no outstanding unique
    /// borrows.
    pub unsafe fn from_raw<'a>(ptr: *const u32) -> &'a Self {
        let dim = ptr.read() as usize;
        let len = dim * dim * 6;
        &*(ptr::slice_from_raw_parts(ptr, len) as *const Self)
    }

    /// Uniquely access a cubemap in existing memory
    ///
    /// # Safety
    ///
    /// `ptr` must address a `u32` containing the cubemap's resolution, positioned just before the
    /// cubemap's data. The addressed memory must outlive `'a` and have no outstanding borrows.
    pub unsafe fn from_raw_mut<'a>(ptr: *mut u32) -> &'a mut Self {
        let dim = ptr.read() as usize;
        let len = dim * dim * 6;
        &mut *(ptr::slice_from_raw_parts_mut(ptr, len) as *mut Self)
    }

    /// Construct a cube map with faces containing `resolution * resolution` slots, each initialized
    /// to `value`.
    pub fn new(resolution: u32, value: T) -> Box<Self>
    where
        T: Clone,
    {
        let payload_len = resolution as usize * resolution as usize * 6;
        let header_layout = alloc::Layout::new::<u32>();
        let (layout, offset) = header_layout
            .extend(
                alloc::Layout::from_size_align(
                    mem::size_of::<T>() * payload_len,
                    mem::align_of::<T>(),
                )
                .unwrap(),
            )
            .unwrap();
        let layout = layout.pad_to_align();
        unsafe {
            let mem = alloc::alloc(layout);
            mem.cast::<u32>().write(resolution);
            let payload = mem.add(offset).cast::<T>();
            for i in 0..payload_len {
                payload.add(i).write(value.clone());
            }
            Box::from_raw(ptr::slice_from_raw_parts_mut(mem, payload_len) as *mut Self)
        }
    }

    /// Copy a cube map from a contiguous slice of `resolution` by `resolution` data, in +X, -X, +Y,
    /// -Y, +Z, -Z order.
    ///
    /// Returns `None` if `data.len()` isn't correct for `resolution`, i.e. `resolution * resolution
    /// * 6`.
    pub fn from_slice(resolution: u32, data: &[T]) -> Option<Box<Self>>
    where
        T: Copy,
    {
        let payload_len = resolution as usize * resolution as usize * 6;
        if data.len() != payload_len {
            return None;
        }

        let align = mem::align_of::<T>().max(4); // Also the size of the header with padding
        let layout =
            alloc::Layout::from_size_align(align + mem::size_of::<T>() * payload_len, align)
                .unwrap();
        unsafe {
            let mem = alloc::alloc(layout);
            mem.cast::<u32>().write(resolution);
            let payload = mem.add(align).cast::<T>();
            for (i, &x) in data.iter().enumerate() {
                payload.add(i).write(x);
            }
            Some(Box::from_raw(
                ptr::slice_from_raw_parts_mut(mem, payload_len) as *mut Self,
            ))
        }
    }

    /// Compute a cube map based on the direction of each slot
    pub fn from_fn(
        resolution: u32,
        mut f: impl FnMut(na::Unit<na::Vector3<f32>>) -> T,
    ) -> Box<Self> {
        let payload_len = resolution as usize * resolution as usize * 6;
        let align = mem::align_of::<T>().max(4); // Also the size of the header with padding
        let layout =
            alloc::Layout::from_size_align(align + mem::size_of::<T>() * payload_len, align)
                .unwrap();
        unsafe {
            let mem = alloc::alloc(layout);
            mem.cast::<u32>().write(resolution);
            let payload = mem.add(align).cast::<T>();
            for i in 0..payload_len {
                payload.add(i).write(f(get_dir(resolution, i).unwrap()));
            }
            Box::from_raw(ptr::slice_from_raw_parts_mut(mem, payload_len) as *mut Self)
        }
    }

    pub fn resolution(&self) -> u32 {
        self.resolution
    }

    pub fn iter(&self) -> Iter<'_, T> {
        self.into_iter()
    }

    pub fn iter_mut(&mut self) -> IterMut<'_, T> {
        self.into_iter()
    }
}

impl<T> AsRef<[T]> for CubeMap<T> {
    fn as_ref(&self) -> &[T] {
        &self.data
    }
}

impl<T> AsMut<[T]> for CubeMap<T> {
    fn as_mut(&mut self) -> &mut [T] {
        &mut self.data
    }
}

impl<T> Index<Face> for CubeMap<T> {
    type Output = [T];
    fn index(&self, face: Face) -> &[T] {
        let face_size = self.resolution as usize * self.resolution as usize;
        let offset = face_size * face as usize;
        &self.data[offset..offset + face_size]
    }
}

impl<T> IndexMut<Face> for CubeMap<T> {
    fn index_mut(&mut self, face: Face) -> &mut [T] {
        let face_size = self.resolution as usize * self.resolution as usize;
        let offset = face_size * face as usize;
        &mut self.data[offset..offset + face_size]
    }
}

impl<T> Index<Coords> for CubeMap<T> {
    type Output = T;
    fn index(&self, coord: Coords) -> &T {
        let face_size = self.resolution as usize * self.resolution as usize;
        let offset = face_size * coord.face as usize;
        &self.data[offset + self.resolution as usize * coord.y as usize + coord.x as usize]
    }
}

impl<T> IndexMut<Coords> for CubeMap<T> {
    fn index_mut(&mut self, coord: Coords) -> &mut T {
        let face_size = self.resolution as usize * self.resolution as usize;
        let offset = face_size * coord.face as usize;
        &mut self.data[offset + self.resolution as usize * coord.y as usize + coord.x as usize]
    }
}

impl<'a, T> Index<&'a na::Vector3<f32>> for CubeMap<T> {
    type Output = T;
    fn index(&self, x: &'a na::Vector3<f32>) -> &T {
        &self.data[index(self.resolution, x)]
    }
}

impl<'a, T> IndexMut<&'a na::Vector3<f32>> for CubeMap<T> {
    fn index_mut(&mut self, x: &'a na::Vector3<f32>) -> &mut T {
        &mut self.data[index(self.resolution, x)]
    }
}

fn index(resolution: u32, x: &na::Vector3<f32>) -> usize {
    let resolution = resolution as usize;
    let (face, coords) = Face::coords(x);
    let texcoords = coords * 0.5 + na::Vector2::new(0.5, 0.5);
    let texel = discretize(resolution, texcoords);
    face as usize * resolution * resolution + texel.1 * resolution + texel.0
}

impl<'a, T> IntoIterator for &'a CubeMap<T> {
    type Item = (na::Unit<na::Vector3<f32>>, &'a T);
    type IntoIter = Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        Iter {
            resolution: self.resolution,
            data: &self.data,
            index: 0,
        }
    }
}

pub struct Iter<'a, T> {
    resolution: u32,
    data: &'a [T],
    index: usize,
}

impl<'a, T> Iterator for Iter<'a, T> {
    type Item = (na::Unit<na::Vector3<f32>>, &'a T);
    fn next(&mut self) -> Option<Self::Item> {
        let dir = get_dir(self.resolution, self.index)?;
        let value = &self.data[self.index];
        self.index += 1;
        Some((dir, value))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let total = self.resolution as usize * self.resolution as usize;
        let remaining = total - self.index;
        (remaining, Some(remaining))
    }
}

impl<T> ExactSizeIterator for Iter<'_, T> {
    fn len(&self) -> usize {
        let total = self.resolution as usize * self.resolution as usize;
        total - self.index
    }
}

impl<'a, T> IntoIterator for &'a mut CubeMap<T> {
    type Item = (na::Unit<na::Vector3<f32>>, &'a mut T);
    type IntoIter = IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        IterMut {
            resolution: self.resolution,
            data: &mut self.data,
            index: 0,
        }
    }
}

pub struct IterMut<'a, T> {
    resolution: u32,
    data: &'a mut [T],
    index: usize,
}

impl<'a, T> Iterator for IterMut<'a, T> {
    type Item = (na::Unit<na::Vector3<f32>>, &'a mut T);
    fn next(&mut self) -> Option<Self::Item> {
        let dir = get_dir(self.resolution, self.index)?;
        let value = &mut self.data[self.index] as *mut T;
        self.index += 1;
        // We promise calling next twice won't yield the same reference.
        Some((dir, unsafe { &mut *value }))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let total = self.resolution as usize * self.resolution as usize;
        let remaining = total - self.index;
        (remaining, Some(remaining))
    }
}

impl<T> ExactSizeIterator for IterMut<'_, T> {
    fn len(&self) -> usize {
        let total = self.resolution as usize * self.resolution as usize;
        total - self.index
    }
}

fn get_dir(resolution: u32, index: usize) -> Option<na::Unit<na::Vector3<f32>>> {
    let face_size = resolution as usize * resolution as usize;
    if index >= face_size * 6 {
        return None;
    }
    let face = [Face::Px, Face::Nx, Face::Py, Face::Ny, Face::Pz, Face::Nz][index / face_size];
    let rem = index % face_size;
    let y = (rem / resolution as usize) as u32;
    let x = (rem % resolution as usize) as u32;
    Some(Coords { x, y, face }.center(resolution))
}

/// Face of a cube map, identified by direction
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum Face {
    /// The face in the +X direction
    Px,
    /// The face in the -X direction
    Nx,
    /// The face in the +Y direction
    Py,
    /// The face in the -Y direction
    Ny,
    /// The face in the +Z direction
    Pz,
    /// The face in the -Z direction
    Nz,
}

impl fmt::Display for Face {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        use self::Face::*;
        let s = match *self {
            Px => "+X",
            Nx => "-X",
            Py => "+Y",
            Ny => "-Y",
            Pz => "+Z",
            Nz => "-Z",
        };
        f.write_str(s)
    }
}

impl Neg for Face {
    type Output = Self;
    fn neg(self) -> Self {
        use self::Face::*;
        match self {
            Px => Nx,
            Py => Ny,
            Pz => Nz,
            Nx => Px,
            Ny => Py,
            Nz => Pz,
        }
    }
}

impl Face {
    /// Find the face that intersects a vector originating at the center of a cube
    pub fn from_vector<N: RealField + PartialOrd + Copy>(x: &na::Vector3<N>) -> Self {
        let (&value, &axis) = x
            .iter()
            .zip(&[Face::Px, Face::Py, Face::Pz])
            .max_by(|(l, _), (r, _)| l.abs().partial_cmp(&r.abs()).unwrap_or(Ordering::Less))
            .unwrap();
        if value.is_sign_negative() {
            -axis
        } else {
            axis
        }
    }

    /// Compute which `Face` a vector intersects, and where the intersection lies in [-1..1]^2
    pub fn coords<N: RealField + Copy>(x: &na::Vector3<N>) -> (Face, na::Point2<N>) {
        let face = Self::from_vector(x);
        let wrt_face = face.basis().inverse_transform_vector(x);
        (
            face,
            na::Point2::from(wrt_face.xy() / wrt_face.z).map(unwarp),
        )
    }

    /// Transform from face space (facing +Z) to sphere space (facing the named axis).
    pub fn basis<N: RealField>(self) -> na::Rotation3<N> {
        use self::Face::*;
        let (x, y, z) = match self {
            Px => (na::Vector3::z(), -na::Vector3::y(), na::Vector3::x()),
            Nx => (-na::Vector3::z(), -na::Vector3::y(), -na::Vector3::x()),
            Py => (na::Vector3::x(), -na::Vector3::z(), na::Vector3::y()),
            Ny => (na::Vector3::x(), na::Vector3::z(), -na::Vector3::y()),
            Pz => (na::Vector3::x(), na::Vector3::y(), na::Vector3::z()),
            Nz => (-na::Vector3::x(), na::Vector3::y(), -na::Vector3::z()),
        };
        na::Rotation3::from_basis_unchecked(&[x, y, z])
    }

    /// Iterator over all `Face`s
    pub fn iter() -> impl Iterator<Item = Face> {
        [Face::Px, Face::Nx, Face::Py, Face::Ny, Face::Pz, Face::Nz].into_iter()
    }

    /// Neighboring faces wrt. local axes [-x, -y, +x, +y].
    ///
    /// Returns the neighboring face, the edge of that face, and whether the axis shared with that face is parallel or antiparallel.
    ///
    /// Index by `sign << 1 | axis`.
    pub(crate) fn neighbors(self) -> &'static [(Face, Edge, bool); 4] {
        use self::Face::*;
        match self {
            Px => &[
                (Nz, Edge::Nx, false),
                (Py, Edge::Px, false),
                (Pz, Edge::Px, false),
                (Ny, Edge::Px, true),
            ],
            Nx => &[
                (Pz, Edge::Nx, false),
                (Py, Edge::Nx, true),
                (Nz, Edge::Px, false),
                (Ny, Edge::Nx, false),
            ],
            Py => &[
                (Nx, Edge::Ny, true),
                (Pz, Edge::Py, true),
                (Px, Edge::Ny, false),
                (Nz, Edge::Py, false),
            ],
            Ny => &[
                (Nx, Edge::Py, false),
                (Nz, Edge::Ny, false),
                (Px, Edge::Py, true),
                (Pz, Edge::Ny, true),
            ],
            Pz => &[
                (Nx, Edge::Nx, false),
                (Ny, Edge::Py, true),
                (Px, Edge::Px, false),
                (Py, Edge::Ny, true),
            ],
            Nz => &[
                (Px, Edge::Nx, false),
                (Ny, Edge::Ny, false),
                (Nx, Edge::Px, false),
                (Py, Edge::Py, false),
            ],
        }
    }

    /// Compute the direction identified by a [-1..1]^2 vector on this face
    pub fn direction<N: RealField + Copy>(
        self,
        coords: &na::Point2<N>,
    ) -> na::Unit<na::Vector3<N>> {
        let coords = coords.map(warp);
        let dir_z = na::Unit::new_normalize(na::Vector3::new(coords.x, coords.y, N::one()));
        self.basis() * dir_z
    }
}

/// Coordinates in a discretized cubemap
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct Coords {
    pub x: u32,
    pub y: u32,
    pub face: Face,
}

impl Coords {
    pub fn from_vector(resolution: u32, vector: &na::Vector3<f32>) -> Self {
        Self::from_vector_with_coords(resolution, vector).0
    }

    /// Compute the coordinates of the cell containing `vector`, and its [0..1]^2 coordinates within
    /// that cell
    pub fn from_vector_with_coords(
        resolution: u32,
        vector: &na::Vector3<f32>,
    ) -> (Self, na::Point2<f32>) {
        let (face, coords) = Face::coords(vector);
        let coords = coords * 0.5 + na::Vector2::new(0.5, 0.5);
        let (x, y) = discretize(resolution as usize, coords);
        (
            Self {
                x: x as u32,
                y: y as u32,
                face,
            },
            coords,
        )
    }

    pub fn neighbors(&self, resolution: u32) -> [Self; 4] {
        let Coords { x, y, face } = *self;
        let max = resolution - 1;
        let neighbor_chunk = |face: Face, edge: Edge| {
            let (neighboring_face, neighbor_edge, parallel_axis) = face.neighbors()[edge];
            let other = match edge {
                Edge::Nx | Edge::Px => y,
                Edge::Ny | Edge::Py => x,
            };
            let other = if parallel_axis { other } else { max - other };
            let (x, y) = match neighbor_edge {
                Edge::Nx => (0, other),
                Edge::Ny => (other, 0),
                Edge::Px => (max, other),
                Edge::Py => (other, max),
            };
            Coords {
                x,
                y,
                face: neighboring_face,
            }
        };
        [
            if x == 0 {
                neighbor_chunk(face, Edge::Nx)
            } else {
                Coords { x: x - 1, y, face }
            },
            if y == 0 {
                neighbor_chunk(face, Edge::Ny)
            } else {
                Coords { x, y: y - 1, face }
            },
            if x == max {
                neighbor_chunk(face, Edge::Px)
            } else {
                Coords { x: x + 1, y, face }
            },
            if y == max {
                neighbor_chunk(face, Edge::Py)
            } else {
                Coords { x, y: y + 1, face }
            },
        ]
    }

    /// Coordinates sharing only a corner with this cell, in row-major `[(-x, -y), (+x, -y),
    /// (-x, +y), (+x, +y)]` order (matching [`samples`](Self::samples)`(2)`).
    ///
    /// Returns `None` for any corner that lies on a cube corner, where only 3 cells meet.
    pub fn diagonal_neighbors(&self, resolution: u32) -> [Option<Self>; 4] {
        let Coords { x, y, face } = *self;
        let max = resolution - 1;
        let cross_edge = |edge: Edge, other: u32| {
            let (neighboring_face, neighbor_edge, parallel_axis) = face.neighbors()[edge];
            let other = if parallel_axis { other } else { max - other };
            let (nx, ny) = match neighbor_edge {
                Edge::Nx => (0, other),
                Edge::Ny => (other, 0),
                Edge::Px => (max, other),
                Edge::Py => (other, max),
            };
            Coords {
                x: nx,
                y: ny,
                face: neighboring_face,
            }
        };
        let diag = |edge_x: Edge, nx: Option<u32>, edge_y: Edge, ny: Option<u32>| match (nx, ny) {
            (Some(nx), Some(ny)) => Some(Coords { x: nx, y: ny, face }),
            (None, Some(ny)) => Some(cross_edge(edge_x, ny)),
            (Some(nx), None) => Some(cross_edge(edge_y, nx)),
            (None, None) => None,
        };
        let nx = x.checked_sub(1);
        let px = (x < max).then_some(x + 1);
        let ny = y.checked_sub(1);
        let py = (y < max).then_some(y + 1);
        [
            diag(Edge::Nx, nx, Edge::Ny, ny),
            diag(Edge::Px, px, Edge::Ny, ny),
            diag(Edge::Nx, nx, Edge::Py, py),
            diag(Edge::Px, px, Edge::Py, py),
        ]
    }

    /// Select all `Coords` intersecting a cone opening towards `direction` with half-angle `theta`
    pub fn neighborhood(
        resolution: u32,
        direction: na::Vector3<f32>,
        theta: f32,
    ) -> impl Iterator<Item = Self> {
        /// Map [-1, 1] to [0, 1]
        fn remap(x: f32) -> f32 {
            (na::clamp(x, -1.0, 1.0) + 1.0) / 2.0
        }
        Face::iter()
            .filter_map(move |face| {
                let basis = face.basis();
                if (basis * na::Vector3::z()).dot(&direction) <= 0.0 {
                    // TODO: Handle theta ≥ π/2
                    return None;
                }
                let local = basis.inverse_transform_vector(&direction);
                let rot_x = na::UnitQuaternion::from_axis_angle(&na::Vector3::y_axis(), theta);
                let rot_y = na::UnitQuaternion::from_axis_angle(&na::Vector3::x_axis(), -theta);
                let coords_with = |r| {
                    let w: na::Vector3<f32> = r * local;
                    w.xy() / w.z
                };
                let lower_x = coords_with(rot_x.inverse()).x;
                if lower_x > 1.0 {
                    return None;
                }
                let lower_y = coords_with(rot_y.inverse()).y;
                if lower_y > 1.0 {
                    return None;
                }
                let lower = na::Vector2::new(lower_x, lower_y);

                let upper_x = coords_with(rot_x).x;
                if upper_x < -1.0 {
                    return None;
                }
                let upper_y = coords_with(rot_y).y;
                if upper_y < -1.0 {
                    return None;
                }
                let upper = na::Vector2::new(upper_x, upper_y);

                Some((face, lower.map(unwarp), upper.map(unwarp)))
            })
            .flat_map(move |(face, lower, upper)| {
                let (x_lower, y_lower) =
                    discretize(resolution as usize, na::Point2::from(lower.map(remap)));
                let (x_upper, y_upper) =
                    discretize(resolution as usize, na::Point2::from(upper.map(remap)));
                (y_lower..=y_upper).flat_map(move |y| {
                    (x_lower..=x_upper).map(move |x| Self {
                        x: x as u32,
                        y: y as u32,
                        face,
                    })
                })
            })
    }

    /// The approximate direction represented by these coordinates
    pub fn center<N: RealField + Copy>(&self, resolution: u32) -> na::Unit<na::Vector3<N>> {
        let texcoord = if resolution == 1 {
            na::Point2::new(0.5, 0.5)
        } else {
            na::Point2::new(self.x as f64, self.y as f64) / ((resolution - 1) as f64)
        };
        let on_z = texcoord * 2.0 - na::Vector2::new(1.0, 1.0);
        self.face.direction(&on_z.cast())
    }

    /// Compute the direction identified by a point in the [0..1]^2 area covered by these
    /// coordinates
    pub fn direction<N: RealField + Copy>(
        &self,
        resolution: u32,
        coords: &na::Point2<N>,
    ) -> na::Unit<na::Vector3<N>> {
        let edge_length = Self::edge_length::<N>(resolution);
        let origin_on_face =
            na::Point2::from(na::Vector2::new(self.x as f64, self.y as f64).cast() * edge_length)
                - na::Vector2::new(1.0, 1.0).cast();
        let pos_on_face = origin_on_face + coords.coords * edge_length;
        self.face.direction(&pos_on_face)
    }

    /// Length of an edge of the bounding square of the cubemap-space area covered by a coordinate
    /// in a cubemap with a particular `resolution`
    pub fn edge_length<N: RealField>(resolution: u32) -> N {
        na::convert::<_, N>(2.0) / na::convert::<_, N>(resolution as f64)
    }

    /// Approximate surface area of this cell on the unit sphere (in steradians), evaluated via
    /// the local area Jacobian at the cell's center
    ///
    /// Its square root (the side length of an equal-area square on the unit sphere) always lies
    /// within `[edge_length * Chunk::MIN_WIDTH_FACTOR, edge_length * Chunk::MAX_WIDTH_FACTOR]`
    /// (see [`crate::Chunk`]).
    pub fn spherical_area(&self, resolution: u32) -> f64 {
        let edge_length = Self::edge_length::<f64>(resolution);
        let u = (f64::from(self.x) + 0.5) * edge_length - 1.0;
        let v = (f64::from(self.y) + 0.5) * edge_length - 1.0;
        let (_, jacobian) = direction_and_jacobian(u, v);
        edge_length * edge_length * jacobian
    }

    /// Unit-sphere center and local spherical area (`edge_length^2 * J`) of this cell.
    pub(crate) fn center_and_area(&self, resolution: u32) -> (na::Vector3<f64>, f64) {
        let edge_length = Self::edge_length::<f64>(resolution);
        let u = (f64::from(self.x) + 0.5) * edge_length - 1.0;
        let v = (f64::from(self.y) + 0.5) * edge_length - 1.0;
        let (dir, jacobian) = direction_and_jacobian(u, v);
        (
            self.face.basis() * dir,
            edge_length * edge_length * jacobian,
        )
    }

    /// Returns a grid of resolution^2 directions contained by these coords, in scan-line order
    ///
    /// - `face_resolution` represents the number of coordinates along an edge of the cubemap
    /// - `chunk_resolution` represents the number of samples along an edge of this specific coordinate
    ///
    /// Edge/corner samples lie *directly* on the edge/corner, and hence are *not* the centers of
    /// traditionally addressed texels. In other words, the first sample has position (0, 0), not
    /// (0.5/w, 0.5/h), and the last has position (1, 1), not (1 - 0.5/w, 1 - 0.5/h). This allows
    /// for seamless interpolation in the neighborhood of chunk edges/corners without needing access
    /// to data for neighboring chunks.
    pub fn samples<N: RealField + Copy>(
        &self,
        face_resolution: u32,
        chunk_resolution: u32,
    ) -> SampleIter<N> {
        SampleIter {
            coords: *self,
            face_resolution,
            chunk_resolution,
            index: 0,
            _marker: PhantomData,
        }
    }

    /// SIMD variant of `samples`.
    ///
    /// Because this returns data in batches of `S::VF32_WIDTH`, a few excess values will be
    /// computed at the end for any `resolution` whose square is not a multiple of the batch size.
    #[cfg(feature = "fearless_simd")]
    pub fn samples_ps<S: Simd>(
        &self,
        simd: S,
        face_resolution: u32,
        chunk_resolution: u32,
    ) -> SampleIterSimd<S> {
        SampleIterSimd {
            coords: *self,
            face_resolution,
            chunk_resolution,
            index: 0,
            simd,
        }
    }
}

#[inline]
fn area_jacobian(u: f64, v: f64, inv_r: f64) -> f64 {
    dwarp(u) * dwarp(v) * inv_r * inv_r * inv_r
}

/// Compute the local unit-sphere direction `(wu/r, wv/r, 1/r)` in face space and the local
/// spherical area Jacobian at face coordinates `(u, v)` in `[-1, 1]^2`.
#[inline]
pub(crate) fn direction_and_jacobian(u: f64, v: f64) -> (na::Vector3<f64>, f64) {
    let wu = warp(u);
    let wv = warp(v);
    let inv_r = (wu * wu + wv * wv + 1.0).sqrt().recip();
    let jacobian = area_jacobian(u, v, inv_r);
    (na::Vector3::new(wu * inv_r, wv * inv_r, inv_r), jacobian)
}

/// Ratio of surface area on the unit sphere to cube-face area at an arbitrary unit direction
/// `dir` (i.e. how much projecting a small cube-face patch onto the unit sphere scales its area).
///
/// Equals `coords.spherical_area(resolution) / Coords::edge_length(resolution)^2` at a cell's
/// center (and equivalently `chunk.spherical_area() / chunk.edge_length()^2`). Because the
/// cubemap projection is symmetric across faces, this function is continuous across cubemap face
/// edges and cube corners, and its square root always lies in `[Chunk::MIN_WIDTH_FACTOR,
/// Chunk::MAX_WIDTH_FACTOR]` (see [`crate::Chunk`]).
pub fn area_factor(dir: &na::Unit<na::Vector3<f64>>) -> f64 {
    let (ax, ay, az) = (dir.x.abs(), dir.y.abs(), dir.z.abs());
    let (m, wu, wv) = if ax >= ay && ax >= az {
        (ax, ay / ax, az / ax)
    } else if ay >= az {
        (ay, ax / ay, az / ay)
    } else {
        (az, ax / az, ay / az)
    };
    area_jacobian(unwarp(wu), unwarp(wv), m)
}

/// Distort a [-1..1] cube face coordinate such that, when projected onto a sphere, area is close
/// to equal
pub(crate) fn warp<N: SimdRealField + Copy>(x: N) -> N {
    // 5th-order polynomial from "Cube-to-sphere Projections for Procedural Texturing and Beyond"
    // (Zucker, Higashi).
    let x2 = x * x;
    (na::convert::<_, N>(0.745558715593)
        + (na::convert::<_, N>(0.130546850193) + na::convert::<_, N>(0.123894434214) * x2) * x2)
        * x
}

/// See `warp`
#[cfg(feature = "fearless_simd")]
fn warp_ps<S: Simd, N: RealField + SimdElement, F: SimdFloat<S, Element = N>>(x: F) -> F {
    let x2 = x * x;
    x * ((x2 * na::convert::<_, N>(0.123894434214) + na::convert::<_, N>(0.130546850193)) * x2
        + na::convert::<_, N>(0.745558715593))
}

/// Derivative of `warp`
fn dwarp<N: RealField + Copy>(x: N) -> N {
    let x2 = x * x;
    (na::convert::<_, N>(0.61947217107) * x2 + na::convert::<_, N>(0.391640550579)) * x2
        + na::convert::<_, N>(0.745558715593)
}

/// Inverse of `warp`
fn unwarp<N: RealField + Copy>(x: N) -> N {
    let x2 = x * x;

    // Approximate inverse using a numerically fit curve
    let mut estimate = (na::convert::<_, N>(1.34318229552)
        + (na::convert::<_, N>(-0.486514066449) + na::convert::<_, N>(0.143331770927) * x2) * x2)
        * x;

    // Refine estimate with newton's method
    for _ in 0..2 {
        estimate -= (warp(estimate) - x) / dwarp(estimate);
    }

    estimate
}

/// Edge of a quad
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
#[repr(u8)]
pub enum Edge {
    Nx = 0,
    Ny = 1,
    Px = 2,
    Py = 3,
}

impl Edge {
    /// Iterator over all `Edge`s
    pub fn iter() -> impl Iterator<Item = Edge> {
        [Edge::Nx, Edge::Ny, Edge::Px, Edge::Py].into_iter()
    }

    /// Unit vector across the edge
    pub fn direction<N: RealField>(self) -> na::UnitVector2<N> {
        let x = match self {
            Edge::Nx => [-1.0, 0.0],
            Edge::Ny => [0.0, -1.0],
            Edge::Px => [1.0, 0.0],
            Edge::Py => [0.0, 1.0],
        };
        na::Unit::new_unchecked(na::Vector2::from(x).cast())
    }
}

impl Neg for Edge {
    type Output = Self;
    fn neg(self) -> Self {
        use self::Edge::*;
        match self {
            Px => Nx,
            Py => Ny,
            Nx => Px,
            Ny => Py,
        }
    }
}

impl<T> Index<Edge> for [T] {
    type Output = T;
    fn index(&self, edge: Edge) -> &T {
        &self[edge as usize]
    }
}

impl<T> IndexMut<Edge> for [T] {
    fn index_mut(&mut self, edge: Edge) -> &mut T {
        &mut self[edge as usize]
    }
}

/// Iterator over sample points distributed in a regular grid across a chunk, including its edges
#[derive(Debug)]
pub struct SampleIter<N> {
    coords: Coords,
    face_resolution: u32,
    chunk_resolution: u32,
    index: u32,
    _marker: PhantomData<fn() -> N>,
}

impl<N: RealField + Copy> Iterator for SampleIter<N> {
    type Item = na::Unit<na::Vector3<N>>;
    fn next(&mut self) -> Option<na::Unit<na::Vector3<N>>> {
        if self.index >= self.chunk_resolution * self.chunk_resolution {
            return None;
        }
        let max = self.chunk_resolution - 1;
        let coords = if max == 0 {
            na::Point2::new(0.5, 0.5).cast::<N>()
        } else {
            let step = 1.0 / max as f64;
            let (x, y) = (
                self.index % self.chunk_resolution,
                self.index / self.chunk_resolution,
            );
            na::Point2::new(x as f64, y as f64).cast::<N>() * na::convert::<f64, N>(step)
        };
        let dir = self.coords.direction(self.face_resolution, &coords);
        self.index += 1;
        Some(dir)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let total = self.chunk_resolution * self.chunk_resolution;
        let remaining = (total - self.index) as usize;
        (remaining, Some(remaining))
    }
}

impl<N: RealField + Copy> ExactSizeIterator for SampleIter<N> {
    fn len(&self) -> usize {
        let total = self.chunk_resolution * self.chunk_resolution;
        (total - self.index) as usize
    }
}

/// Iterator over sample points distributed in a regular grid across a chunk, including its edges
///
/// Hand-vectorized, returning batches of each dimension in a separate register.
#[derive(Debug)]
#[cfg(feature = "fearless_simd")]
pub struct SampleIterSimd<S> {
    coords: Coords,
    face_resolution: u32,
    chunk_resolution: u32,
    index: u32,
    simd: S,
}

#[cfg(feature = "fearless_simd")]
impl<S: Simd> Iterator for SampleIterSimd<S> {
    type Item = [S::f32s; 3];
    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.chunk_resolution * self.chunk_resolution {
            return None;
        }
        {
            let edge_length = Coords::edge_length::<f32>(self.face_resolution);
            let origin_on_face_x = (self.coords.x as f32).mul_add(edge_length, -1.0);
            let origin_on_face_y = (self.coords.y as f32).mul_add(edge_length, -1.0);
            let max = self.chunk_resolution - 1;
            let (offset_x, offset_y) = if max == 0 {
                let v = S::f32s::splat(self.simd, 0.5 * edge_length);
                (v, v)
            } else {
                let step = edge_length / max as f32;
                let mut xs = S::f32s::splat(self.simd, 0.0);
                for (i, x) in xs.as_mut_slice().iter_mut().enumerate() {
                    *x = ((self.index + i as u32) % self.chunk_resolution) as f32;
                }
                let mut ys = S::f32s::splat(self.simd, 0.0);
                for (i, y) in ys.as_mut_slice().iter_mut().enumerate() {
                    *y = ((self.index + i as u32) / self.chunk_resolution) as f32;
                }
                (xs * step, ys * step)
            };
            let pos_on_face_x = offset_x + origin_on_face_x;
            let pos_on_face_y = offset_y + origin_on_face_y;

            let warped_x = warp_ps(pos_on_face_x);
            let warped_y = warp_ps(pos_on_face_y);

            let len = warped_y
                .mul_add(warped_y, warped_x.mul_add(warped_x, 1.0))
                .sqrt();
            let dir_x = warped_x / len;
            let dir_y = warped_y / len;
            let dir_z = S::f32s::splat(self.simd, 1.0) / len;

            let basis = self.coords.face.basis::<f32>();
            let basis = basis.matrix();
            let x = S::f32s::splat(self.simd, basis.m11).mul_add(
                dir_x,
                S::f32s::splat(self.simd, basis.m12).mul_add(dir_y, dir_z * basis.m13),
            );
            let y = S::f32s::splat(self.simd, basis.m21).mul_add(
                dir_x,
                S::f32s::splat(self.simd, basis.m22).mul_add(dir_y, dir_z * basis.m23),
            );
            let z = S::f32s::splat(self.simd, basis.m31).mul_add(
                dir_x,
                S::f32s::splat(self.simd, basis.m32).mul_add(dir_y, dir_z * basis.m33),
            );

            self.index += S::f32s::LEN as u32;
            Some([x, y, z])
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let total = self.chunk_resolution * self.chunk_resolution;
        let remaining = (total - self.index) as usize;
        let x = remaining.div_ceil(S::f32s::LEN);
        (x, Some(x))
    }
}

#[cfg(feature = "fearless_simd")]
impl<S: Simd> ExactSizeIterator for SampleIterSimd<S> {
    fn len(&self) -> usize {
        self.size_hint().0
    }
}

/// Map real coordinates in [0, 1)^2 to integer coordinates in [0, n)^2 such that each integer
/// covers exactly the same distance
fn discretize(resolution: usize, texcoords: na::Point2<f32>) -> (usize, usize) {
    let texcoords = texcoords * resolution as f32;
    let max = resolution - 1;
    (
        na::clamp(texcoords.x as usize, 0, max),
        na::clamp(texcoords.y as usize, 0, max),
    )
}

#[cfg(test)]
mod test {
    use super::*;
    use approx::*;

    #[test]
    fn index_sanity() {
        const RES: u32 = 2048;
        assert_eq!(
            index(RES, &na::Vector3::x_axis()) as u32,
            (RES / 2) * (RES + 1)
        );
    }

    #[test]
    fn iter() {
        for res in 0..8 {
            let map = CubeMap::new(res, 0);
            assert_eq!(map.iter().count() as u32, res * res * 6);
        }
    }

    #[test]
    fn addressing_roundtrip() {
        const RES: u32 = 2049; // must be odd for there to be a point exactly on the axes
        for dir in &[
            na::Vector3::x_axis(),
            na::Vector3::y_axis(),
            na::Vector3::z_axis(),
            -na::Vector3::x_axis(),
            -na::Vector3::y_axis(),
            -na::Vector3::z_axis(),
            na::Unit::new_normalize(na::Vector3::new(1.0, 1.0, 1.0)),
        ] {
            let index = index(RES, dir);
            let out = get_dir(RES, index).unwrap();
            assert_eq!(dir, &out);
        }
    }

    #[test]
    fn face_neighbors() {
        // Opposite faces are incident to opposite edges
        assert_eq!(Face::Px.neighbors()[0b00].1, -Face::Nx.neighbors()[0b10].1);
        assert_eq!(Face::Px.neighbors()[0b01].1, -Face::Nx.neighbors()[0b01].1);
        assert_eq!(Face::Px.neighbors()[0b10].1, -Face::Nx.neighbors()[0b00].1);
        assert_eq!(Face::Px.neighbors()[0b11].1, -Face::Nx.neighbors()[0b11].1);

        assert_eq!(Face::Py.neighbors()[0b00].1, -Face::Ny.neighbors()[0b00].1);
        assert_eq!(Face::Py.neighbors()[0b01].1, -Face::Ny.neighbors()[0b11].1);
        assert_eq!(Face::Py.neighbors()[0b10].1, -Face::Ny.neighbors()[0b10].1);
        assert_eq!(Face::Py.neighbors()[0b11].1, -Face::Ny.neighbors()[0b01].1);

        assert_eq!(Face::Pz.neighbors()[0b00].1, -Face::Nz.neighbors()[0b10].1);
        assert_eq!(Face::Pz.neighbors()[0b01].1, -Face::Nz.neighbors()[0b01].1);
        assert_eq!(Face::Pz.neighbors()[0b10].1, -Face::Nz.neighbors()[0b00].1);
        assert_eq!(Face::Pz.neighbors()[0b11].1, -Face::Nz.neighbors()[0b11].1);
    }

    #[test]
    fn face_neighbor_axes() {
        // Neighboring faces correctly track whether the axes they intersect on in their local
        // reference frames are parallel or antiparallel
        for face in Face::iter() {
            for (edge, &(neighbor, neighbor_edge, parallel)) in Edge::iter().zip(face.neighbors()) {
                let local = face.basis()
                    * match edge {
                        Edge::Px | Edge::Nx => na::Vector3::y(),
                        Edge::Py | Edge::Ny => na::Vector3::x(),
                    };
                let neighbor = neighbor.basis()
                    * match neighbor_edge {
                        Edge::Px | Edge::Nx => na::Vector3::y(),
                        Edge::Py | Edge::Ny => na::Vector3::x(),
                    };
                let sign = if parallel { 1.0 } else { -1.0 };
                assert_eq!(local, sign * neighbor);
            }
        }
    }

    #[test]
    fn face_coord_sanity() {
        let o = na::Point2::<f32>::origin();
        assert_eq!(Face::coords(&na::Vector3::x()), (Face::Px, o));
        assert_eq!(Face::coords(&na::Vector3::y()), (Face::Py, o));
        assert_eq!(Face::coords(&na::Vector3::z()), (Face::Pz, o));
        assert_eq!(Face::coords(&-na::Vector3::x()), (Face::Nx, o));
        assert_eq!(Face::coords(&-na::Vector3::y()), (Face::Ny, o));
        assert_eq!(Face::coords(&-na::Vector3::z()), (Face::Nz, o));
    }

    #[test]
    fn coord_neighborhood() {
        use Face::*;
        for face in Face::iter() {
            let center = face.basis() * na::Vector3::z();
            assert_eq!(
                Coords::neighborhood(1, center, 0.1).collect::<Vec<_>>(),
                vec![Coords { x: 0, y: 0, face }]
            );
            assert_eq!(
                Coords::neighborhood(3, center, 0.1).collect::<Vec<_>>(),
                vec![Coords { x: 1, y: 1, face }]
            );
            let xs = Coords::neighborhood(2, center, 0.1).collect::<Vec<_>>();
            assert_eq!(xs.len(), 4);
            for expected in (0..2).flat_map(|y| (0..2).map(move |x| Coords { x, y, face })) {
                assert!(xs.contains(&expected));
            }
        }
        assert_eq!(
            Coords::neighborhood(1, na::Vector3::new(1.0, 1.0, 1.0), 0.1).collect::<Vec<_>>(),
            vec![
                Coords {
                    x: 0,
                    y: 0,
                    face: Px
                },
                Coords {
                    x: 0,
                    y: 0,
                    face: Py
                },
                Coords {
                    x: 0,
                    y: 0,
                    face: Pz
                }
            ]
        );
        assert_eq!(
            Coords::neighborhood(1, na::Vector3::new(1.0, 1.0, 0.0), 0.1).collect::<Vec<_>>(),
            vec![
                Coords {
                    x: 0,
                    y: 0,
                    face: Px
                },
                Coords {
                    x: 0,
                    y: 0,
                    face: Py
                },
            ]
        );
        assert_eq!(
            Coords::neighborhood(5, na::Vector3::new(1.0, 1.0, 1.0), 0.1).count(),
            3
        );
    }

    #[test]
    fn discretize_sanity() {
        assert_eq!(discretize(100, na::Point2::new(1.0, 1.0)), (99, 99));
        assert_eq!(discretize(100, na::Point2::new(0.0, 0.0)), (0, 0));
        assert_eq!(discretize(100, na::Point2::new(0.990, 0.990)), (99, 99));
        assert_eq!(discretize(100, na::Point2::new(0.989, 0.989)), (98, 98));
        assert_eq!(discretize(100, na::Point2::new(0.010, 0.010)), (1, 1));
        assert_eq!(discretize(100, na::Point2::new(0.009, 0.009)), (0, 0));

        assert_eq!(discretize(2, na::Point2::new(0.49, 0.49)), (0, 0));
        assert_eq!(discretize(2, na::Point2::new(0.50, 0.50)), (1, 1));
    }

    #[test]
    fn from_raw() {
        let data = [1, 0, 1, 2, 3, 4, 5];
        let x = unsafe { CubeMap::<u32>::from_raw(data.as_ptr()) };
        assert_eq!(x.resolution(), 1);
        assert_eq!(x.as_ref().len(), 6);
        for i in 0..6 {
            assert_eq!(x.as_ref()[i], data[i + 1]);
        }
    }

    #[test]
    fn samples_sanity() {
        const COORDS: Coords = Coords {
            x: 0,
            y: 0,
            face: Face::Py,
        };
        assert_abs_diff_eq!(
            COORDS.samples::<f32>(1, 1).next().unwrap(),
            na::Vector3::y_axis()
        );
        let corners = COORDS
            .samples(1, 2)
            .map(|x| x.into_inner())
            .collect::<Vec<_>>();
        let corner = na::Unit::new_normalize(na::Vector3::new(1.0, 1.0, 1.0));
        assert_abs_diff_eq!(
            corners[..],
            [
                na::Vector3::new(-corner.x, corner.y, corner.z),
                na::Vector3::new(corner.x, corner.y, corner.z),
                na::Vector3::new(-corner.x, corner.y, -corner.z),
                na::Vector3::new(corner.x, corner.y, -corner.z),
            ][..]
        );
    }

    #[test]
    fn neighboring_samples_align() {
        const LEFT: Coords = Coords {
            x: 0,
            y: 0,
            face: Face::Pz,
        };
        const RIGHT: Coords = Coords {
            x: 1,
            y: 0,
            face: Face::Pz,
        };
        let left = LEFT.samples::<f32>(2, 2).collect::<Vec<_>>();
        let right = RIGHT.samples::<f32>(2, 2).collect::<Vec<_>>();
        assert_abs_diff_eq!(left[1], right[0]);
        assert_abs_diff_eq!(left[3], right[2]);
    }

    #[test]
    #[cfg(feature = "fearless_simd")]
    fn simd_samples_consistent() {
        use fearless_simd::Fallback;

        const COORDS: Coords = Coords {
            x: 0,
            y: 0,
            face: Face::Py,
        };
        const FACE_RES: u32 = 1;
        const CHUNK_RES: u32 = 17;
        let mut scalar = COORDS.samples(FACE_RES, CHUNK_RES);
        let simd = COORDS.samples_ps(Fallback::new(), FACE_RES, CHUNK_RES);
        assert_eq!(
            simd.len(),
            scalar.len().div_ceil(<Fallback as Simd>::f32s::LEN)
        );
        for vs in simd {
            for i in 0..<Fallback as Simd>::f32s::LEN {
                let [x, y, z] = vs.map(|c| c.as_slice()[i]);
                let Some(scalar) = scalar.next() else {
                    break;
                };
                let simd = na::Unit::new_unchecked(na::Vector3::new(x, y, z));
                assert_abs_diff_eq!(scalar, simd);
            }
        }
    }

    #[test]
    fn warp_roundtrip() {
        for i in -100..100 {
            let x = i as f32 / 100.0;
            dbg!(i);
            assert_abs_diff_eq!(x, unwarp(warp(x)));
        }
    }

    #[test]
    fn direction_roundtrip() {
        for face in Face::iter() {
            for y in -10..10 {
                for x in -10..10 {
                    let p = na::Point2::new(x as f32 / 11.0, y as f32 / 11.0);
                    let v = face.direction(&p);
                    let (actual_face, actual_p) = Face::coords(&v);
                    assert_eq!(face, actual_face);
                    assert_abs_diff_eq!(p, actual_p);
                }
            }
        }
    }

    #[test]
    fn neighborhood_consistency() {
        let dir = na::Vector3::new(-5_195_083.148, 3_582_099.8, -877_091.25);
        assert_eq!(
            Coords::from_vector(4096, &dir),
            Coords::neighborhood(4096, dir, 0.0).next().unwrap()
        );
    }

    #[test]
    fn coords_spherical_area_matches_chunk() {
        use crate::Chunk;

        for depth in 0..=4 {
            let res = 1u32 << depth;
            for face in Face::iter() {
                for y in 0..res {
                    for x in 0..res {
                        let coords = Coords { x, y, face };
                        let chunk = Chunk { coords, depth };
                        assert_eq!(coords.spherical_area(res), chunk.spherical_area());
                    }
                }
            }
        }
    }

    #[test]
    fn coords_spherical_area_matches_area_factor() {
        use crate::Chunk;

        for &res in &[1u32, 3, 5, 17, 64] {
            let edge_length = Coords::edge_length::<f64>(res);
            for y in 0..res {
                for x in 0..res {
                    let coords = Coords {
                        x,
                        y,
                        face: Face::Pz,
                    };
                    let area = coords.spherical_area(res);
                    let width = area.sqrt();
                    assert!(width >= edge_length * Chunk::MIN_WIDTH_FACTOR);
                    assert!(width <= edge_length * Chunk::MAX_WIDTH_FACTOR);

                    let center = coords.direction::<f64>(res, &na::Point2::new(0.5, 0.5));
                    assert_relative_eq!(
                        area,
                        area_factor(&center) * edge_length * edge_length,
                        max_relative = 1e-11
                    );
                }
            }
        }
    }

    #[test]
    fn coords_spherical_area_sums_to_sphere() {
        for &res in &[17u32, 64] {
            let mut face_area = 0.0;
            for y in 0..res {
                for x in 0..res {
                    let coords = Coords {
                        x,
                        y,
                        face: Face::Pz,
                    };
                    face_area += coords.spherical_area(res);
                }
            }
            assert_relative_eq!(
                6.0 * face_area,
                4.0 * std::f64::consts::PI,
                max_relative = 1e-3
            );
        }
    }

    #[test]
    fn area_factor_matches_chunk_spherical_area() {
        use crate::Chunk;

        for depth in 0..=4 {
            let res = 1u32 << depth;
            for face in Face::iter() {
                for y in 0..res {
                    for x in 0..res {
                        let chunk = Chunk {
                            coords: Coords { x, y, face },
                            depth,
                        };
                        let origin = chunk.origin::<f64>();
                        let af = area_factor(&origin);
                        let wf = af.sqrt();
                        assert!(
                            (Chunk::MIN_WIDTH_FACTOR..=Chunk::MAX_WIDTH_FACTOR).contains(&wf),
                            "sqrt(area_factor) {wf} out of documented bounds for {chunk:?}"
                        );
                        let expected_area = af * chunk.edge_length::<f64>().powi(2);
                        assert_relative_eq!(
                            chunk.spherical_area(),
                            expected_area,
                            max_relative = 1e-11
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn area_factor_continuity_across_seams() {
        use crate::Chunk;

        let eps = 1e-6;
        // Face edges: perturb across each edge between adjacent faces
        for &t in &[-0.9, -0.5, 0.0, 0.37, 0.9] {
            let on_edge = na::Unit::new_normalize(na::Vector3::new(1.0, t, 1.0));
            let side_a = na::Unit::new_normalize(na::Vector3::new(1.0 + eps, t, 1.0));
            let side_b = na::Unit::new_normalize(na::Vector3::new(1.0, t, 1.0 + eps));
            let af = area_factor(&on_edge);
            let af_a = area_factor(&side_a);
            let af_b = area_factor(&side_b);
            assert!((Chunk::MIN_WIDTH_FACTOR..=Chunk::MAX_WIDTH_FACTOR).contains(&af.sqrt()));
            assert_abs_diff_eq!(af, af_a, epsilon = 1e-5);
            assert_abs_diff_eq!(af, af_b, epsilon = 1e-5);
            assert_abs_diff_eq!(af_a, af_b, epsilon = 1e-10);
        }

        // Cube corners: perturb into each of the 3 meeting faces
        for &sx in &[-1.0, 1.0] {
            for &sy in &[-1.0, 1.0] {
                for &sz in &[-1.0, 1.0] {
                    let corner = na::Unit::new_normalize(na::Vector3::new(sx, sy, sz));
                    let af = area_factor(&corner);
                    assert!(
                        (Chunk::MIN_WIDTH_FACTOR..=Chunk::MAX_WIDTH_FACTOR).contains(&af.sqrt())
                    );
                    let af_x = area_factor(&na::Unit::new_normalize(na::Vector3::new(
                        sx * (1.0 + eps),
                        sy,
                        sz,
                    )));
                    let af_y = area_factor(&na::Unit::new_normalize(na::Vector3::new(
                        sx,
                        sy * (1.0 + eps),
                        sz,
                    )));
                    let af_z = area_factor(&na::Unit::new_normalize(na::Vector3::new(
                        sx,
                        sy,
                        sz * (1.0 + eps),
                    )));
                    assert_abs_diff_eq!(af, af_x, epsilon = 1e-5);
                    assert_abs_diff_eq!(af_x, af_y, epsilon = 1e-12);
                    assert_abs_diff_eq!(af_y, af_z, epsilon = 1e-12);
                }
            }
        }
    }
}
