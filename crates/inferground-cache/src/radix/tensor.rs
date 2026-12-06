//! Host-side stand-in for the `tch::Tensor` subset the ported tree core uses.
//!
//! Upstream (`rust/sglang-radix-tree`) carries KV slot indices as int64
//! libtorch tensors that it slices, concatenates, copies and compares; the
//! tree core never runs arithmetic on them. This type keeps the same method
//! names and value semantics over a shared `u32` buffer so the ported code
//! stays a line-for-line copy of upstream with only the `use` lines changed.
//!
//! Semantics kept from libtorch, because upstream tests pin them:
//! - `narrow` / `shallow_clone` alias storage, `copy` detaches it, and an
//!   in-place write (`fill_`) is visible through every alias;
//! - shape (0-D, 1-D, 2-D) and the element-kind tag are tracked so that
//!   validation paths that reject a 2-D or float tensor still reject it.
//!
//! Deviations from libtorch, recorded in `UPSTREAM.md`:
//! - storage is `u32` (page/slot indices); building from a value outside
//!   `0..=u32::MAX` panics instead of storing it;
//! - `device` is a tag only: no data moves when it changes.

use std::borrow::Borrow;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// Element-kind tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Int64,
    Int32,
    Float,
}

/// Device tag. The tree core only compares devices for equality.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu,
    Cuda(usize),
}

/// Up to two dimensions; that is all the tree core and its tests build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    ndim: u8,
    dims: [usize; 2],
}

impl Shape {
    const fn vector(n: usize) -> Self {
        Shape {
            ndim: 1,
            dims: [n, 0],
        }
    }

    fn numel(self) -> usize {
        self.dims[..self.ndim as usize].iter().product()
    }

    fn to_vec(self) -> Vec<i64> {
        self.dims[..self.ndim as usize]
            .iter()
            .map(|&d| d as i64)
            .collect()
    }
}

/// An index tensor backed by shared `u32` storage.
#[derive(Clone)]
pub struct Tensor {
    data: Arc<[AtomicU32]>,
    offset: usize,
    shape: Shape,
    kind: Kind,
    device: Device,
}

/// Values accepted by `Tensor::from_slice`.
pub trait IndexElement: Copy {
    const KIND: Kind;
    fn to_index(self) -> u32;
}

macro_rules! impl_index_element {
    ($kind:expr => $($t:ty),*) => {$(
        impl IndexElement for $t {
            const KIND: Kind = $kind;
            #[inline]
            fn to_index(self) -> u32 {
                u32::try_from(self).unwrap_or_else(|_| {
                    panic!("index value {self} does not fit in u32")
                })
            }
        }
    )*};
}
impl_index_element!(Kind::Int64 => i64, u64, usize, isize);
impl_index_element!(Kind::Int32 => i32, u32);

impl IndexElement for f32 {
    const KIND: Kind = Kind::Float;
    fn to_index(self) -> u32 {
        assert!(
            self >= 0.0 && self <= u32::MAX as f32 && self.fract() == 0.0,
            "float value {self} is not an index"
        );
        self as u32
    }
}

impl Default for Tensor {
    fn default() -> Self {
        Tensor::empty([0], (Kind::Int64, Device::Cpu))
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("values", &self.to_vec())
            .field("shape", &self.size())
            .field("kind", &self.kind)
            .field("device", &self.device)
            .finish()
    }
}

impl Tensor {
    fn from_vec(values: Vec<u32>, kind: Kind, device: Device) -> Self {
        let shape = Shape::vector(values.len());
        Tensor {
            data: values.into_iter().map(AtomicU32::new).collect(),
            offset: 0,
            shape,
            kind,
            device,
        }
    }

    #[inline]
    fn cells(&self) -> &[AtomicU32] {
        &self.data[self.offset..self.offset + self.shape.numel()]
    }

    /// Build a CPU tensor from a slice; `i64` elements tag it `Int64`.
    pub fn from_slice<T: IndexElement>(values: &[T]) -> Self {
        Self::from_vec(
            values.iter().map(|v| v.to_index()).collect(),
            T::KIND,
            Device::Cpu,
        )
    }

    /// Build a 1-D tensor that owns `values`, tagged with the given options.
    pub fn from_indices(values: Vec<u32>, options: (Kind, Device)) -> Self {
        Self::from_vec(values, options.0, options.1)
    }

    /// An empty 1-D tensor. `size` must describe zero elements.
    pub fn empty<S: AsRef<[i64]>>(size: S, options: (Kind, Device)) -> Self {
        let size = size.as_ref();
        assert!(
            size.len() == 1 && size[0] == 0,
            "only empty 1-D tensors are supported, got {size:?}"
        );
        Self::from_vec(Vec::new(), options.0, options.1)
    }

    /// `[0, end)` as a 1-D tensor.
    pub fn arange(end: i64, options: (Kind, Device)) -> Self {
        let end = u32::try_from(end).expect("arange end must fit in u32");
        Self::from_vec((0..end).collect(), options.0, options.1)
    }

    /// Concatenate 1-D tensors along dim 0 into fresh storage.
    pub fn cat<T: Borrow<Tensor>>(tensors: &[T], dim: i64) -> Self {
        assert_eq!(dim, 0, "only dim 0 concatenation is supported");
        let Some(first) = tensors.first() else {
            panic!("torch.cat(): expected a non-empty list of Tensors");
        };
        let first = first.borrow();
        let total = tensors.iter().map(|t| t.borrow().numel()).sum();
        let mut values = Vec::with_capacity(total);
        for t in tensors {
            let t = t.borrow();
            assert_eq!(t.shape.ndim, 1, "torch.cat(): only 1-D inputs are supported");
            values.extend(t.iter());
        }
        Self::from_vec(values, first.kind, first.device)
    }

    /// The viewed values, in order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        self.cells().iter().map(|c| c.load(Ordering::Relaxed))
    }

    /// A copy of the viewed values.
    pub fn to_vec(&self) -> Vec<u32> {
        self.iter().collect()
    }

    /// A handle sharing storage with `self` (libtorch `shallow_clone`).
    #[inline]
    pub fn shallow_clone(&self) -> Self {
        self.clone()
    }

    /// A deep copy with fresh storage (libtorch `copy`).
    pub fn copy(&self) -> Self {
        Tensor {
            data: self.iter().map(AtomicU32::new).collect(),
            offset: 0,
            ..self.clone()
        }
    }

    /// Write `value` to every viewed element, through shared storage.
    pub fn fill_(&mut self, value: i64) -> Tensor {
        let value = value.to_index();
        for cell in self.cells() {
            cell.store(value, Ordering::Relaxed);
        }
        self.shallow_clone()
    }

    /// A view of `length` elements starting at `start` along dim 0 of a 1-D tensor.
    pub fn narrow(&self, dim: i64, start: i64, length: i64) -> Self {
        assert_eq!(dim, 0, "only dim 0 narrowing is supported");
        assert_eq!(self.shape.ndim, 1, "only 1-D narrowing is supported");
        let len = self.numel() as i64;
        let start = if start < 0 { start + len } else { start };
        assert!(
            start >= 0 && length >= 0 && start + length <= len,
            "narrow(): start ({start}) + length ({length}) exceeds dimension size ({len})"
        );
        Tensor {
            data: Arc::clone(&self.data),
            offset: self.offset + start as usize,
            shape: Shape::vector(length as usize),
            kind: self.kind,
            device: self.device,
        }
    }

    /// A view with a new shape of the same element count.
    pub fn reshape<S: AsRef<[i64]>>(&self, shape: S) -> Self {
        let shape = shape.as_ref();
        assert!(shape.len() <= 2, "at most 2-D shapes are supported");
        let mut dims = [0usize; 2];
        for (d, &s) in dims.iter_mut().zip(shape) {
            *d = usize::try_from(s).expect("reshape dims must be non-negative");
        }
        let new = Shape {
            ndim: shape.len() as u8,
            dims,
        };
        assert_eq!(new.numel(), self.numel(), "reshape must keep the element count");
        Tensor {
            shape: new,
            ..self.clone()
        }
    }

    /// Insert a size-1 dimension at `dim` (0-D -> `[1]`, `[n]` -> `[1, n]`).
    pub fn unsqueeze(&self, dim: i64) -> Self {
        assert_eq!(dim, 0, "only unsqueeze(0) is supported");
        let shape = match self.shape.ndim {
            0 => Shape::vector(1),
            1 => Shape {
                ndim: 2,
                dims: [1, self.shape.dims[0]],
            },
            _ => panic!("unsqueeze(0) on a 2-D tensor is not supported"),
        };
        Tensor {
            shape,
            ..self.clone()
        }
    }

    /// Drop every size-1 dimension.
    pub fn squeeze(&self) -> Self {
        let kept: Vec<usize> = self.shape.dims[..self.shape.ndim as usize]
            .iter()
            .copied()
            .filter(|&d| d != 1)
            .collect();
        let mut dims = [0usize; 2];
        dims[..kept.len()].copy_from_slice(&kept);
        Tensor {
            shape: Shape {
                ndim: kept.len() as u8,
                dims,
            },
            ..self.clone()
        }
    }

    /// Collapse to one dimension.
    pub fn flatten(&self, _start_dim: i64, _end_dim: i64) -> Self {
        Tensor {
            shape: Shape::vector(self.numel()),
            ..self.clone()
        }
    }

    /// Sort a 1-D tensor; returns (values, original positions).
    pub fn sort(&self, dim: i64, descending: bool) -> (Tensor, Tensor) {
        assert!(dim == 0 || dim == -1, "only dim 0 sorting is supported");
        let mut pairs: Vec<(u32, u32)> = self
            .iter()
            .enumerate()
            .map(|(i, v)| (v, i as u32))
            .collect();
        // Stable, like torch.sort(stable=True); upstream only reads the values.
        if descending {
            pairs.sort_by_key(|p| std::cmp::Reverse(p.0));
        } else {
            pairs.sort_by_key(|p| p.0);
        }
        let values = pairs.iter().map(|p| p.0).collect();
        let positions = pairs.iter().map(|p| p.1).collect();
        (
            Self::from_vec(values, self.kind, self.device),
            Self::from_vec(positions, Kind::Int64, self.device),
        )
    }

    /// Shape of the tensor.
    pub fn size(&self) -> Vec<i64> {
        self.shape.to_vec()
    }

    /// Number of elements.
    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Retag the element kind; values are unchanged.
    pub fn to_kind(&self, kind: Kind) -> Self {
        Tensor {
            kind,
            ..self.clone()
        }
    }

    /// Retag the device; values are unchanged.
    pub fn to(&self, device: Device) -> Self {
        Tensor {
            device,
            ..self.clone()
        }
    }

    /// Whether both tensors have the same shape and values (libtorch `equal`).
    pub fn equal(&self, other: &Tensor) -> bool {
        self.shape == other.shape && self.iter().eq(other.iter())
    }

    /// The element at `index` (one index per dimension; none for 0-D).
    pub fn int64_value(&self, index: &[i64]) -> i64 {
        assert_eq!(
            index.len(),
            self.shape.ndim as usize,
            "int64_value takes one index per dimension"
        );
        let mut flat = 0usize;
        for (axis, &i) in index.iter().enumerate() {
            let n = self.shape.dims[axis] as i64;
            let i = if i < 0 { i + n } else { i };
            assert!(i >= 0 && i < n, "index {i} out of range for size {n}");
            flat = flat * self.shape.dims[axis] + i as usize;
        }
        i64::from(self.cells()[flat].load(Ordering::Relaxed))
    }
}

impl std::ops::Add<i64> for &Tensor {
    type Output = Tensor;

    /// Element-wise `self + rhs` into fresh storage.
    fn add(self, rhs: i64) -> Tensor {
        let values = self
            .iter()
            .map(|v| (i64::from(v) + rhs).to_index())
            .collect();
        Tensor {
            shape: self.shape,
            ..Tensor::from_vec(values, self.kind, self.device)
        }
    }
}

impl std::ops::Add<i64> for Tensor {
    type Output = Tensor;

    fn add(self, rhs: i64) -> Tensor {
        &self + rhs
    }
}

/// Error type of the `Vec<i64>` conversions.
#[derive(Debug)]
pub struct TensorConversionError(String);

impl fmt::Display for TensorConversionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TensorConversionError {}

impl TryFrom<&Tensor> for Vec<i64> {
    type Error = TensorConversionError;

    /// Like tch: only 1-D tensors convert to a flat vector.
    fn try_from(t: &Tensor) -> Result<Self, Self::Error> {
        if t.shape.ndim != 1 {
            return Err(TensorConversionError(format!(
                "expected a 1-D tensor, got shape {:?}",
                t.size()
            )));
        }
        Ok(t.iter().map(i64::from).collect())
    }
}

impl TryFrom<Tensor> for Vec<i64> {
    type Error = TensorConversionError;

    fn try_from(t: Tensor) -> Result<Self, Self::Error> {
        Vec::<i64>::try_from(&t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_aliases_and_copy_detaches() {
        let mut t = Tensor::from_slice(&[1i64, 2, 3, 4]);
        let v = t.narrow(0, 1, 2);
        let c = v.copy();
        assert_eq!(v.to_vec(), vec![2, 3]);
        let _ = t.fill_(9);
        assert_eq!(v.to_vec(), vec![9, 9]);
        assert_eq!(c.to_vec(), vec![2, 3]);
        assert_eq!(v.narrow(0, 1, 1).int64_value(&[0]), 9);
    }

    #[test]
    fn cat_shape_and_conversion() {
        let e = Tensor::empty([0], (Kind::Int64, Device::Cpu));
        let a = Tensor::from_slice(&[5i64]);
        let b = Tensor::from_slice(&[6i64, 7]);
        let c = Tensor::cat(&[&e, &a, &b], 0);
        assert_eq!(c.to_vec(), vec![5, 6, 7]);
        assert_eq!(c.size(), vec![3]);
        assert_eq!(Vec::<i64>::try_from(&c).unwrap(), vec![5, 6, 7]);
        let m = Tensor::from_slice(&[1i64, 2, 3, 4]).reshape([2, 2]);
        assert_eq!(m.size(), vec![2, 2]);
        assert_eq!(m.int64_value(&[1, 0]), 3);
        assert!(Vec::<i64>::try_from(&m).is_err());
        let s = Tensor::from_slice(&[3i64]).squeeze();
        assert_eq!(s.size(), Vec::<i64>::new());
        assert_eq!(s.unsqueeze(0).size(), vec![1]);
        assert_eq!((&b + 10).to_vec(), vec![16, 17]);
        assert_eq!(Tensor::from_slice(&[1.0f32]).kind(), Kind::Float);
    }

    #[test]
    #[should_panic(expected = "does not fit in u32")]
    fn negative_index_rejected() {
        let _ = Tensor::from_slice(&[-1i64]);
    }
}
