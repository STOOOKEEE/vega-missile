//! Checks the embedded code object without a GPU.

use std::mem::size_of;

use missile_kernels::elf::{amdgpu_mach, kernel_names as elf_kernel_names, EF_AMDGPU_MACH_GFX906};
use missile_kernels::{kernel_names, SmokeAxpyArgs, CODE_OBJECT};

const ELF_MAGIC: &[u8] = b"\x7fELF";
const SMOKE_KERNEL: &str = "vm_smoke_axpy";
/// Parts of the target id recorded in the AMDGPU metadata note
/// (`amdgcn-amd-amdhsa-unknown-gfx906` or `amdgcn-amd-amdhsa--gfx906` depending on clang).
const TARGET_TRIPLE: &[u8] = b"amdgcn-amd-amdhsa-";
const TARGET_PROCESSOR: &[u8] = b"-gfx906";
/// `sizeof(SmokeAxpyArgs)` asserted in smoke.hip.
const SMOKE_ARGS_C_SIZE: usize = 56;

fn code_object() -> &'static [u8] {
    CODE_OBJECT.expect("no code object: build.rs found no AMDGPU clang (see cargo warnings)")
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

#[test]
fn code_object_is_gfx906_elf() {
    let image = code_object();
    assert!(image.starts_with(ELF_MAGIC));
    assert_eq!(amdgpu_mach(image).unwrap(), EF_AMDGPU_MACH_GFX906);
    assert!(
        contains(image, TARGET_TRIPLE),
        "amdhsa triple missing from notes"
    );
    assert!(
        contains(image, TARGET_PROCESSOR),
        "gfx906 target missing from notes"
    );
}

#[test]
fn smoke_kernel_is_exported() {
    assert!(kernel_names().contains(&SMOKE_KERNEL));
    assert_eq!(elf_kernel_names(code_object()).unwrap(), kernel_names());
}

#[test]
fn argument_struct_matches_c_layout() {
    assert_eq!(size_of::<SmokeAxpyArgs>(), SMOKE_ARGS_C_SIZE);
}

#[test]
fn elf_reader_rejects_garbage() {
    assert!(amdgpu_mach(b"not an elf").is_err());
    assert!(elf_kernel_names(&[0u8; 128]).is_err());
}
