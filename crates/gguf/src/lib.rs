//! GGUF v2/v3 reader: memory-mapped files (including `-0000N-of-0000M` splits),
//! typed metadata and tensor index.

mod byte_reader;
mod ggml_type;
mod meta;
mod model;
mod parse;
mod split;
mod tensor;

pub use ggml_type::GgmlType;
pub use meta::MetaValue;
pub use model::GgufModel;
pub use tensor::TensorInfo;
