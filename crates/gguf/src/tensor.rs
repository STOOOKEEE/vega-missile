//! Tensor descriptors.

use crate::ggml_type::GgmlType;

/// A tensor of the model. `dims` are in ggml order: `dims[0]` is the
/// contiguous row length, `dims[1]` the number of rows, `dims[2]` experts.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Index of the split file holding the data.
    pub(crate) file: usize,
    /// Absolute byte offset of the data in that file.
    pub(crate) offset: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    /// Number of rows: product of every dimension but the first.
    pub fn n_rows(&self) -> u64 {
        self.dims.iter().skip(1).product()
    }

    /// Elements per row (`dims[0]`, 1 for a 0-d tensor).
    pub fn row_len(&self) -> usize {
        self.dims.first().map_or(1, |&d| d as usize)
    }

    /// Size of the tensor data in bytes.
    pub fn n_bytes(&self) -> usize {
        self.ty.row_bytes(self.row_len()) * self.n_rows() as usize
    }

    /// Index of the split file holding the data (0 for single files).
    pub fn file_index(&self) -> usize {
        self.file
    }
}
