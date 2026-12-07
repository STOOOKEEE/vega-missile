//! A GGUF model: memory-mapped parts, merged metadata and tensor index.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use memmap2::{Advice, Mmap};

use crate::meta::MetaValue;
use crate::parse::{parse_file, ParsedFile};
use crate::split::split_paths;
use crate::tensor::TensorInfo;

const ARCHITECTURE_KEY: &str = "general.architecture";
const SPLIT_COUNT_KEY: &str = "split.count";

/// A memory-mapped GGUF model, possibly made of several split files.
pub struct GgufModel {
    paths: Vec<PathBuf>,
    mmaps: Vec<Mmap>,
    metadata: BTreeMap<String, MetaValue>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
}

impl GgufModel {
    /// Opens a model. If the file name follows the split naming
    /// (`<prefix>-0000N-of-0000M.gguf`, any part), every part is opened.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        match split_paths(path) {
            Some(parts) => Self::open_parts(&parts),
            None => Self::open_single(path),
        }
    }

    /// Opens exactly one file, ignoring split naming.
    pub fn open_single(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_parts(&[path.as_ref().to_path_buf()])
    }

    fn open_parts(paths: &[PathBuf]) -> Result<Self> {
        let mut model = Self {
            paths: paths.to_vec(),
            mmaps: Vec::with_capacity(paths.len()),
            metadata: BTreeMap::new(),
            tensors: Vec::new(),
            tensor_index: HashMap::new(),
        };
        for (file_index, path) in paths.iter().enumerate() {
            let mmap = map_file(path)?;
            let parsed = parse_file(&mmap, file_index)
                .with_context(|| format!("parsing {}", path.display()))?;
            model.merge(parsed, path)?;
            model.mmaps.push(mmap);
        }
        model.check_split_count()?;
        Ok(model)
    }

    /// Adds a part: metadata already present (from earlier parts) wins.
    fn merge(&mut self, parsed: ParsedFile, path: &Path) -> Result<()> {
        for (key, value) in parsed.metadata {
            self.metadata.entry(key).or_insert(value);
        }
        for tensor in parsed.tensors {
            let index = self.tensors.len();
            if self.tensor_index.insert(tensor.name.clone(), index).is_some() {
                bail!("duplicate tensor {} in {}", tensor.name, path.display());
            }
            self.tensors.push(tensor);
        }
        Ok(())
    }

    fn check_split_count(&self) -> Result<()> {
        let n_files = self.paths.len();
        if n_files > 1 {
            let declared = self.get_u64(SPLIT_COUNT_KEY)?;
            ensure!(
                declared == n_files as u64,
                "{SPLIT_COUNT_KEY} = {declared} but {n_files} split files were opened"
            );
        }
        Ok(())
    }

    /// Replaces tensors by those of the GGUF at `path` (same name and shape, any type), e.g. a
    /// fine-tune or an ablation shipped as a few changed tensors; the base metadata is kept.
    /// Returns the number of replaced tensors.
    pub fn apply_patch(&mut self, path: impl AsRef<Path>) -> Result<usize> {
        let path = path.as_ref();
        let mmap = map_file(path)?;
        let file_index = self.mmaps.len();
        let parsed = parse_file(&mmap, file_index).with_context(|| format!("parsing {}", path.display()))?;
        let replaced = parsed.tensors.len();
        for tensor in parsed.tensors {
            let &index = self.tensor_index.get(&tensor.name).with_context(|| format!("patch tensor {} is not in the model", tensor.name))?;
            let base = &self.tensors[index];
            ensure!(base.dims == tensor.dims, "patch tensor {}: shape {:?}, model has {:?}", tensor.name, tensor.dims, base.dims);
            self.tensors[index] = tensor;
        }
        self.paths.push(path.to_path_buf());
        self.mmaps.push(mmap);
        Ok(replaced)
    }

    /// Paths of the opened files: split parts in order, then applied patches.
    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    /// All metadata, sorted by key.
    pub fn metadata(&self) -> impl Iterator<Item = (&str, &MetaValue)> {
        self.metadata.iter().map(|(k, v)| (k.as_str(), v))
    }

    fn require(&self, key: &str) -> Result<&MetaValue> {
        self.meta(key)
            .with_context(|| format!("missing metadata key {key}"))
    }

    fn typed<'a, T>(
        &'a self,
        key: &str,
        expected: &str,
        convert: impl FnOnce(&'a MetaValue) -> Option<T>,
    ) -> Result<T> {
        let value = self.require(key)?;
        convert(value).with_context(|| format!("metadata {key}: expected {expected}, got {value:?}"))
    }

    fn typed_array<'a, T>(
        &'a self,
        key: &str,
        expected: &str,
        convert: impl Fn(&'a MetaValue) -> Option<T>,
    ) -> Result<Vec<T>> {
        let items = self.typed(key, "an array", MetaValue::as_array)?;
        items
            .iter()
            .enumerate()
            .map(|(i, item)| {
                convert(item).with_context(|| {
                    format!("metadata {key}[{i}]: expected {expected}, got {item:?}")
                })
            })
            .collect()
    }

    /// Any integer value ≥ 0.
    pub fn get_u64(&self, key: &str) -> Result<u64> {
        self.typed(key, "a non-negative integer", MetaValue::as_u64)
    }

    /// Any integer value fitting in i64.
    pub fn get_i64(&self, key: &str) -> Result<i64> {
        self.typed(key, "an integer", MetaValue::as_i64)
    }

    pub fn get_f32(&self, key: &str) -> Result<f32> {
        self.typed(key, "a float", MetaValue::as_f32)
    }

    pub fn get_bool(&self, key: &str) -> Result<bool> {
        self.typed(key, "a bool", MetaValue::as_bool)
    }

    pub fn get_str(&self, key: &str) -> Result<&str> {
        self.typed(key, "a string", MetaValue::as_str)
    }

    pub fn get_u64_array(&self, key: &str) -> Result<Vec<u64>> {
        self.typed_array(key, "a non-negative integer", MetaValue::as_u64)
    }

    pub fn get_i64_array(&self, key: &str) -> Result<Vec<i64>> {
        self.typed_array(key, "an integer", MetaValue::as_i64)
    }

    pub fn get_f32_array(&self, key: &str) -> Result<Vec<f32>> {
        self.typed_array(key, "a float", MetaValue::as_f32)
    }

    pub fn get_bool_array(&self, key: &str) -> Result<Vec<bool>> {
        self.typed_array(key, "a bool", MetaValue::as_bool)
    }

    pub fn get_str_array(&self, key: &str) -> Result<Vec<&str>> {
        self.typed_array(key, "a string", MetaValue::as_str)
    }

    /// `general.architecture`.
    pub fn architecture(&self) -> Result<&str> {
        self.get_str(ARCHITECTURE_KEY)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Tensors in file order (split parts in order).
    pub fn tensors(&self) -> impl Iterator<Item = &TensorInfo> {
        self.tensors.iter()
    }

    /// Raw bytes of a tensor (bounds checked at open time).
    ///
    /// # Panics
    /// If `t` does not come from this model.
    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        &self.mmaps[t.file][t.offset..t.offset + t.n_bytes()]
    }

    /// Tells the kernel that `t` is read at scattered rows (no read-ahead around each access)
    /// and will be needed soon (it starts loading it into the page cache in the background).
    ///
    /// # Panics
    /// If `t` does not come from this model.
    pub fn prefetch_for_random_reads(&self, t: &TensorInfo) -> Result<()> {
        let mmap = &self.mmaps[t.file];
        for advice in [Advice::Random, Advice::WillNeed] {
            mmap.advise_range(advice, t.offset, t.n_bytes()).with_context(|| format!("madvise {advice:?} on {}", t.name))?;
        }
        Ok(())
    }
}

fn map_file(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let len = file
        .metadata()
        .with_context(|| format!("reading size of {}", path.display()))?
        .len();
    ensure!(len > 0, "{} is empty: truncated GGUF file", path.display());
    // SAFETY: the file is opened read-only; like every mmap-based model loader we
    // assume it is not modified while mapped.
    unsafe { Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))
}
