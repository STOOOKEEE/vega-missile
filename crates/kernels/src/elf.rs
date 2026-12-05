//! Minimal ELF64 reader for AMDGPU code objects: target check and kernel symbols.
//!
//! Also compiled into `build.rs` (via `#[path]`), so it depends on `anyhow` only.

use anyhow::{bail, ensure, Context, Result};

/// `e_machine` of AMDGPU code objects.
pub const EM_AMDGPU: u16 = 0xe0;
/// `EF_AMDGPU_MACH_AMDGCN_GFX906` (low byte of `e_flags`).
pub const EF_AMDGPU_MACH_GFX906: u32 = 0x2f;
const EF_AMDGPU_MACH_MASK: u32 = 0xff;

const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
const ELF_CLASS_64: u8 = 2;
const ELF_DATA_LITTLE_ENDIAN: u8 = 1;
const EI_CLASS: usize = 4;
const EI_DATA: usize = 5;
const E_MACHINE: usize = 18;
const E_SHOFF: usize = 40;
const E_FLAGS: usize = 48;
const E_SHENTSIZE: usize = 58;
const E_SHNUM: usize = 60;
const ELF64_HEADER_SIZE: usize = 64;

const SH_TYPE: usize = 4;
const SH_OFFSET: usize = 24;
const SH_SIZE: usize = 32;
const SH_LINK: usize = 40;
const SHT_SYMTAB: u32 = 2;
const SHT_DYNSYM: u32 = 11;
const SYMBOL_SIZE: usize = 24;
const ST_NAME: usize = 0;

/// Suffix of the kernel descriptor symbol emitted for every kernel.
const KERNEL_DESCRIPTOR_SUFFIX: &str = ".kd";

/// Returns the AMDGPU machine (`EF_AMDGPU_MACH_*`) of an AMDGPU ELF image.
pub fn amdgpu_mach(image: &[u8]) -> Result<u32> {
    check_header(image)?;
    ensure!(
        read_u16(image, E_MACHINE)? == EM_AMDGPU,
        "ELF image is not an AMDGPU code object"
    );
    Ok(read_u32(image, E_FLAGS)? & EF_AMDGPU_MACH_MASK)
}

/// Sorted, deduplicated names of the kernels (symbols with a `.kd` descriptor).
pub fn kernel_names(image: &[u8]) -> Result<Vec<String>> {
    check_header(image)?;
    let mut names = Vec::new();
    for section in section_headers(image)? {
        let section_type = read_u32(section, SH_TYPE)?;
        if section_type != SHT_SYMTAB && section_type != SHT_DYNSYM {
            continue;
        }
        let symbols = section_data(image, section)?;
        let strings = section_data(image, section_header(image, read_u32(section, SH_LINK)?)?)?;
        for symbol_offset in (0..symbols.len()).step_by(SYMBOL_SIZE) {
            let name = string_at(strings, read_u32(symbols, symbol_offset + ST_NAME)?)?;
            if let Some(kernel) = name.strip_suffix(KERNEL_DESCRIPTOR_SUFFIX) {
                names.push(kernel.to_string());
            }
        }
    }
    names.sort();
    names.dedup();
    Ok(names)
}

fn check_header(image: &[u8]) -> Result<()> {
    ensure!(
        image.len() >= ELF64_HEADER_SIZE,
        "image too small for an ELF header"
    );
    ensure!(image.starts_with(ELF_MAGIC), "image is not an ELF file");
    ensure!(image[EI_CLASS] == ELF_CLASS_64, "image is not ELF64");
    ensure!(
        image[EI_DATA] == ELF_DATA_LITTLE_ENDIAN,
        "image is not little-endian"
    );
    Ok(())
}

fn section_headers(image: &[u8]) -> Result<Vec<&[u8]>> {
    let count = usize::from(read_u16(image, E_SHNUM)?);
    (0..count)
        .map(|index| section_header(image, index as u32))
        .collect()
}

fn section_header(image: &[u8], index: u32) -> Result<&[u8]> {
    let offset = to_usize(read_u64(image, E_SHOFF)?)?;
    let entry_size = usize::from(read_u16(image, E_SHENTSIZE)?);
    let start = offset + entry_size * index as usize;
    slice(image, start, entry_size).with_context(|| format!("section header {index}"))
}

fn section_data<'a>(image: &'a [u8], header: &[u8]) -> Result<&'a [u8]> {
    let offset = to_usize(read_u64(header, SH_OFFSET)?)?;
    let size = to_usize(read_u64(header, SH_SIZE)?)?;
    slice(image, offset, size).context("section data")
}

fn string_at(strings: &[u8], offset: u32) -> Result<&str> {
    let tail = strings
        .get(offset as usize..)
        .context("symbol name offset out of the string table")?;
    let Some(end) = tail.iter().position(|&byte| byte == 0) else {
        bail!("unterminated symbol name");
    };
    std::str::from_utf8(&tail[..end]).context("symbol name is not UTF-8")
}

fn slice(bytes: &[u8], start: usize, len: usize) -> Result<&[u8]> {
    start
        .checked_add(len)
        .and_then(|end| bytes.get(start..end))
        .with_context(|| format!("range {start}+{len} outside the {}-byte image", bytes.len()))
}

fn read_u16(bytes: &[u8], at: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(slice(bytes, at, 2)?.try_into()?))
}

fn read_u32(bytes: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(slice(bytes, at, 4)?.try_into()?))
}

fn read_u64(bytes: &[u8], at: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(slice(bytes, at, 8)?.try_into()?))
}

fn to_usize(value: u64) -> Result<usize> {
    usize::try_from(value).context("ELF offset does not fit in usize")
}
