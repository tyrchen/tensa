//! N-dimensional tensor [`Shape`] and strided [`Layout`] with O(1) zero-copy views and
//! NumPy/PyTorch broadcasting (`clade:DES-497`, M1-PR1).
#![forbid(unsafe_code)]

use std::fmt;

use crate::error::{Result, TensorError};

/// Maximum tensor rank supported directly by GPU strided/broadcast kernels.
pub const MAX_RANK: usize = 8;

/// Multi-dimensional tensor shape (0D scalar up to arbitrary rank).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape(Vec<usize>);

impl Shape {
    /// Constructs a shape from a slice of dimensions.
    #[must_use]
    pub fn new(dims: impl Into<Vec<usize>>) -> Self {
        Self(dims.into())
    }

    /// Scalar 0D shape `[]`.
    #[must_use]
    pub const fn scalar() -> Self {
        Self(Vec::new())
    }

    /// Dimension slice.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    /// Tensor rank (number of axes).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Total number of logical elements (`1` for a 0D scalar).
    #[must_use]
    pub fn numel(&self) -> usize {
        self.0
            .iter()
            .copied()
            .try_fold(1_usize, usize::checked_mul)
            .unwrap_or(0)
    }

    /// Normalizes a possibly negative axis index (`-1` = last axis) against this shape's rank.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DimOutOfRange`] if out of bounds.
    pub fn normalize_dim(&self, dim: i32) -> Result<usize> {
        let rank = self.0.len();
        let rank_i = i32::try_from(rank).map_err(|_| TensorError::DimOutOfRange { dim, rank })?;
        let d = if dim < 0 { dim + rank_i } else { dim };
        if d < 0 || d >= rank_i {
            return Err(TensorError::DimOutOfRange { dim, rank });
        }
        Ok(d as usize)
    }

    /// Computes canonical row-major (C-contiguous) strides for this shape.
    #[must_use]
    pub fn contiguous_strides(&self) -> Vec<usize> {
        let mut strides = vec![1_usize; self.0.len()];
        let mut stride = 1_usize;
        for i in (0..self.0.len()).rev() {
            strides[i] = stride;
            stride = stride.saturating_mul(self.0[i].max(1));
        }
        strides
    }

    /// Computes the NumPy/PyTorch broadcast output shape of `lhs` and `rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if trailing dimensions are incompatible.
    pub fn broadcast(lhs: &[usize], rhs: &[usize]) -> Result<Self> {
        let out_rank = lhs.len().max(rhs.len());
        let mut out = vec![1_usize; out_rank];
        for i in 0..out_rank {
            let l = lhs.len().checked_sub(1 + i).map_or(1, |idx| lhs[idx]);
            let r = rhs.len().checked_sub(1 + i).map_or(1, |idx| rhs[idx]);
            if l == r {
                out[out_rank - 1 - i] = l;
            } else if l == 1 {
                out[out_rank - 1 - i] = r;
            } else if r == 1 {
                out[out_rank - 1 - i] = l;
            } else {
                return Err(TensorError::Shape(format!(
                    "cannot broadcast shapes {lhs:?} and {rhs:?}"
                )));
            }
        }
        Ok(Self(out))
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

impl From<&[usize]> for Shape {
    fn from(s: &[usize]) -> Self {
        Self(s.to_vec())
    }
}

impl From<Vec<usize>> for Shape {
    fn from(v: Vec<usize>) -> Self {
        Self(v)
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(arr: [usize; N]) -> Self {
        Self(arr.to_vec())
    }
}

/// Strided memory layout describing an O(1) view over a flat backing device buffer.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Layout {
    shape: Shape,
    strides: Vec<usize>,
    offset_elems: usize,
}

impl Layout {
    /// Creates a row-major contiguous layout at offset `0`.
    #[must_use]
    pub fn contiguous(shape: impl Into<Shape>) -> Self {
        let shape = shape.into();
        let strides = shape.contiguous_strides();
        Self {
            shape,
            strides,
            offset_elems: 0,
        }
    }

    /// Creates a layout with explicit strides and element offset.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `strides.len() != shape.rank()`.
    pub fn from_parts(shape: Shape, strides: Vec<usize>, offset_elems: usize) -> Result<Self> {
        if strides.len() != shape.rank() {
            return Err(TensorError::Shape(format!(
                "strides len {} != shape rank {}",
                strides.len(),
                shape.rank()
            )));
        }
        Ok(Self {
            shape,
            strides,
            offset_elems,
        })
    }

    /// Tensor shape.
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Dimension slice.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    /// Element strides per axis.
    #[must_use]
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Element offset from the beginning of the backing storage.
    #[must_use]
    pub const fn offset_elems(&self) -> usize {
        self.offset_elems
    }

    /// Rank (number of dimensions).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Total logical element count.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Returns `true` when elements are packed strictly contiguously in row-major order (ignoring
    /// size-1 dimensions).
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        if self.numel() <= 1 {
            return true;
        }
        let mut expected = 1_usize;
        for (&dim, &stride) in self.dims().iter().rev().zip(self.strides.iter().rev()) {
            if dim == 1 {
                continue;
            }
            if stride != expected {
                return false;
            }
            expected *= dim;
        }
        true
    }

    /// Returns `true` when the layout is contiguous and starts at offset `0`.
    #[must_use]
    pub fn is_zero_offset_contiguous(&self) -> bool {
        self.offset_elems == 0 && self.is_contiguous()
    }

    /// Returns the minimum backing element capacity needed to cover all valid coordinates.
    #[must_use]
    pub fn required_storage_elems(&self) -> usize {
        if self.numel() == 0 {
            return 0;
        }
        let mut max_off = self.offset_elems;
        for (&dim, &stride) in self.dims().iter().zip(&self.strides) {
            max_off = max_off.saturating_add(dim.saturating_sub(1).saturating_mul(stride));
        }
        max_off.saturating_add(1)
    }

    /// Zero-copy `reshape` / `view` when contiguous.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `numel` mismatches or the tensor is non-contiguous.
    pub fn view(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let new_shape = new_shape.into();
        if new_shape.numel() != self.numel() {
            return Err(TensorError::Shape(format!(
                "cannot view shape {} ({} elems) as {} ({} elems)",
                self.shape,
                self.numel(),
                new_shape,
                new_shape.numel()
            )));
        }
        if !self.is_contiguous() {
            return Err(TensorError::Shape(format!(
                "cannot zero-copy view non-contiguous layout {:?} (call contiguous() first)",
                self.shape
            )));
        }
        let strides = new_shape.contiguous_strides();
        Ok(Self {
            shape: new_shape,
            strides,
            offset_elems: self.offset_elems,
        })
    }

    /// Zero-copy swap of two axes `dim0` and `dim1`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DimOutOfRange`] on invalid axes.
    pub fn transpose(&self, dim0: i32, dim1: i32) -> Result<Self> {
        let d0 = self.shape.normalize_dim(dim0)?;
        let d1 = self.shape.normalize_dim(dim1)?;
        let mut dims = self.dims().to_vec();
        let mut strides = self.strides.clone();
        dims.swap(d0, d1);
        strides.swap(d0, d1);
        Ok(Self {
            shape: Shape(dims),
            strides,
            offset_elems: self.offset_elems,
        })
    }

    /// Zero-copy arbitrary axis permutation.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `order` is not a valid permutation of `0..rank`.
    pub fn permute(&self, order: &[usize]) -> Result<Self> {
        let rank = self.rank();
        if order.len() != rank {
            return Err(TensorError::Shape(format!(
                "permute order {order:?} length != rank {rank}"
            )));
        }
        let mut seen = vec![false; rank];
        let mut dims = Vec::with_capacity(rank);
        let mut strides = Vec::with_capacity(rank);
        for &ax in order {
            if ax >= rank || seen[ax] {
                return Err(TensorError::Shape(format!(
                    "invalid permute order {order:?} for rank {rank}"
                )));
            }
            seen[ax] = true;
            dims.push(self.dims()[ax]);
            strides.push(self.strides[ax]);
        }
        Ok(Self {
            shape: Shape(dims),
            strides,
            offset_elems: self.offset_elems,
        })
    }

    /// Zero-copy insertion of a size-1 dimension at `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DimOutOfRange`] if `dim` is out of `-(rank+1)..=rank`.
    pub fn unsqueeze(&self, dim: i32) -> Result<Self> {
        let new_rank = self.rank() + 1;
        let rank_i = i32::try_from(new_rank).map_err(|_| TensorError::DimOutOfRange {
            dim,
            rank: self.rank(),
        })?;
        let d = if dim < 0 { dim + rank_i } else { dim };
        if d < 0 || d >= rank_i {
            return Err(TensorError::DimOutOfRange {
                dim,
                rank: self.rank(),
            });
        }
        let idx = d as usize;
        let mut dims = self.dims().to_vec();
        let mut strides = self.strides.clone();
        let new_stride = if idx < self.rank() {
            self.strides[idx] * self.dims()[idx].max(1)
        } else {
            1
        };
        dims.insert(idx, 1);
        strides.insert(idx, new_stride);
        Ok(Self {
            shape: Shape(dims),
            strides,
            offset_elems: self.offset_elems,
        })
    }

    /// Zero-copy removal of a size-1 dimension `dim` (or all size-1 dimensions when `None`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if the specified axis is not size `1`.
    pub fn squeeze(&self, dim: Option<i32>) -> Result<Self> {
        match dim {
            Some(d) => {
                let ax = self.shape.normalize_dim(d)?;
                if self.dims()[ax] != 1 {
                    return Err(TensorError::Shape(format!(
                        "cannot squeeze dim {ax} of size {}",
                        self.dims()[ax]
                    )));
                }
                let mut dims = self.dims().to_vec();
                let mut strides = self.strides.clone();
                dims.remove(ax);
                strides.remove(ax);
                Ok(Self {
                    shape: Shape(dims),
                    strides,
                    offset_elems: self.offset_elems,
                })
            }
            None => {
                let mut dims = Vec::with_capacity(self.rank());
                let mut strides = Vec::with_capacity(self.rank());
                for (&sz, &st) in self.dims().iter().zip(&self.strides) {
                    if sz != 1 {
                        dims.push(sz);
                        strides.push(st);
                    }
                }
                Ok(Self {
                    shape: Shape(dims),
                    strides,
                    offset_elems: self.offset_elems,
                })
            }
        }
    }

    /// Zero-copy slice along `dim` covering `start..start + len`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] on out-of-bounds range.
    pub fn narrow(&self, dim: i32, start: usize, len: usize) -> Result<Self> {
        let ax = self.shape.normalize_dim(dim)?;
        let size = self.dims()[ax];
        let end = start.checked_add(len).ok_or_else(|| {
            TensorError::Shape(format!("narrow start={start} + len={len} overflows"))
        })?;
        if end > size {
            return Err(TensorError::Shape(format!(
                "narrow {start}..{end} exceeds dim {ax} size {size}"
            )));
        }
        let mut dims = self.dims().to_vec();
        dims[ax] = len;
        let offset_elems = self
            .offset_elems
            .checked_add(start.saturating_mul(self.strides[ax]))
            .ok_or_else(|| TensorError::Shape("narrow offset overflow".to_owned()))?;
        Ok(Self {
            shape: Shape(dims),
            strides: self.strides.clone(),
            offset_elems,
        })
    }

    /// Zero-copy NumPy/PyTorch broadcast view onto `target` (setting stride `0` on expanded axes).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `self` cannot broadcast to `target`.
    pub fn broadcast_to(&self, target: &[usize]) -> Result<Self> {
        if target.len() < self.rank() {
            return Err(TensorError::Shape(format!(
                "cannot broadcast shape {} to lower-rank {target:?}",
                self.shape
            )));
        }
        let lead = target.len() - self.rank();
        let mut strides = vec![0_usize; target.len()];
        for i in 0..self.rank() {
            let src_dim = self.dims()[i];
            let dst_dim = target[lead + i];
            if src_dim == dst_dim {
                strides[lead + i] = self.strides[i];
            } else if src_dim == 1 {
                strides[lead + i] = 0;
            } else {
                return Err(TensorError::Shape(format!(
                    "cannot broadcast shape {} to {target:?}",
                    self.shape
                )));
            }
        }
        Ok(Self {
            shape: Shape(target.to_vec()),
            strides,
            offset_elems: self.offset_elems,
        })
    }

    /// Maps a flat logical index `0..numel()` to its physical element index in the backing buffer.
    #[inline]
    #[must_use]
    pub fn physical_index(&self, mut flat_idx: usize) -> usize {
        let mut off = self.offset_elems;
        for i in (0..self.rank()).rev() {
            let dim = self.dims()[i];
            let coord = flat_idx % dim;
            flat_idx /= dim;
            off += coord * self.strides[i];
        }
        off
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_support_zero_copy_views_and_broadcasting() {
        let l = Layout::contiguous([2, 3, 4]);
        assert!(l.is_contiguous());
        assert_eq!(l.strides(), &[12, 4, 1]);

        let t = l.transpose(1, 2).unwrap();
        assert_eq!(t.dims(), &[2, 4, 3]);
        assert_eq!(t.strides(), &[12, 1, 4]);
        assert!(!t.is_contiguous());

        let b = Layout::contiguous([1, 4]).broadcast_to(&[3, 2, 4]).unwrap();
        assert_eq!(b.dims(), &[3, 2, 4]);
        assert_eq!(b.strides(), &[0, 0, 1]);
        assert_eq!(b.physical_index(0), 0);
        assert_eq!(b.physical_index(5), 1);

        let n = l.narrow(1, 1, 2).unwrap();
        assert_eq!(n.dims(), &[2, 2, 4]);
        assert_eq!(n.offset_elems(), 4);
    }
}
