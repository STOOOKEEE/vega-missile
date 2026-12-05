// Kernel argument structs, mirrored field for field by `#[repr(C)]` structs in
// crates/kernels/src/args (size and offset tests on the Rust side).
#pragma once

#include "args/core.h"
#include "args/gdn_attn.h"
#include "args/loop.h"
#include "args/moe_ple.h"
