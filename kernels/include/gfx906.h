// Self-contained device header for gfx906 (MI50/MI60) kernels.
//
// Compiled with `clang -x hip --offload-arch=gfx906 --cuda-device-only -nogpulib -nogpuinc`:
// no ROCm header is available, so everything below maps directly to clang builtins.
// Kernels are launched through hipModuleLaunchKernel with ONE by-value argument struct
// whose layout is mirrored by a `#[repr(C)]` struct in crates/kernels.
#pragma once

#if !defined(__HIP_DEVICE_COMPILE__) || !defined(__gfx906__)
#error "gfx906.h must be compiled for the gfx906 device (see crates/kernels/build.rs)"
#endif

// ---------------------------------------------------------------------------------------
// Basic types
// ---------------------------------------------------------------------------------------
typedef __INT8_TYPE__ int8_t;
typedef __UINT8_TYPE__ uint8_t;
typedef __INT16_TYPE__ int16_t;
typedef __UINT16_TYPE__ uint16_t;
typedef __INT32_TYPE__ int32_t;
typedef __UINT32_TYPE__ uint32_t;
typedef __INT64_TYPE__ int64_t;
typedef __UINT64_TYPE__ uint64_t;
typedef __SIZE_TYPE__ size_t;

typedef _Float16 half;
typedef _Float16 half2 __attribute__((ext_vector_type(2)));
typedef uint16_t bf16;
typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef int32_t int4 __attribute__((ext_vector_type(4)));

// ---------------------------------------------------------------------------------------
// HIP language keywords
// ---------------------------------------------------------------------------------------
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __inline__ __attribute__((always_inline))
// Declares the maximum block size so the compiler can budget registers accordingly.
#define __launch_bounds__(max_threads) __attribute__((amdgpu_flat_work_group_size(1, max_threads)))
// Requests at least `min_waves` waves per SIMD (caps VGPRs at 256 / min_waves).
#define OPTI_MIN_WAVES_PER_EU(min_waves) __attribute__((amdgpu_waves_per_eu(min_waves)))
// Entry point: unmangled name, found by hipModuleGetFunction.
#define OPTI_KERNEL extern "C" __global__
#define OPTI_DEVICE static __device__ __forceinline__

#define OPTI_WAVE_SIZE 64
#define OPTI_LDS_BYTES 65536

// ---------------------------------------------------------------------------------------
// Thread / block indices (sizes come from the HSA dispatch packet, via clang builtins)
// ---------------------------------------------------------------------------------------
OPTI_DEVICE uint32_t thread_x() { return __builtin_amdgcn_workitem_id_x(); }
OPTI_DEVICE uint32_t thread_y() { return __builtin_amdgcn_workitem_id_y(); }
OPTI_DEVICE uint32_t thread_z() { return __builtin_amdgcn_workitem_id_z(); }
OPTI_DEVICE uint32_t block_x() { return __builtin_amdgcn_workgroup_id_x(); }
OPTI_DEVICE uint32_t block_y() { return __builtin_amdgcn_workgroup_id_y(); }
OPTI_DEVICE uint32_t block_z() { return __builtin_amdgcn_workgroup_id_z(); }
OPTI_DEVICE uint32_t block_dim_x() { return __builtin_amdgcn_workgroup_size_x(); }
OPTI_DEVICE uint32_t block_dim_y() { return __builtin_amdgcn_workgroup_size_y(); }
OPTI_DEVICE uint32_t block_dim_z() { return __builtin_amdgcn_workgroup_size_z(); }
// Grid size in blocks (the dispatch packet stores it in work-items).
OPTI_DEVICE uint32_t grid_dim_x() { return __builtin_amdgcn_grid_size_x() / block_dim_x(); }
OPTI_DEVICE uint32_t grid_dim_y() { return __builtin_amdgcn_grid_size_y() / block_dim_y(); }
OPTI_DEVICE uint32_t grid_dim_z() { return __builtin_amdgcn_grid_size_z() / block_dim_z(); }
OPTI_DEVICE uint32_t global_thread_x() { return block_x() * block_dim_x() + thread_x(); }

// ---------------------------------------------------------------------------------------
// Barriers and fences
// ---------------------------------------------------------------------------------------
// Block-wide barrier that also orders LDS and global accesses within the workgroup.
OPTI_DEVICE void __syncthreads() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}
OPTI_DEVICE void fence_device() { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "agent"); }
OPTI_DEVICE void fence_system() { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, ""); }

// ---------------------------------------------------------------------------------------
// Bit casts
// ---------------------------------------------------------------------------------------
OPTI_DEVICE uint32_t as_uint(float x) { return __builtin_bit_cast(uint32_t, x); }
OPTI_DEVICE int32_t as_int(float x) { return __builtin_bit_cast(int32_t, x); }
OPTI_DEVICE float as_float(uint32_t x) { return __builtin_bit_cast(float, x); }
OPTI_DEVICE float as_float(int32_t x) { return __builtin_bit_cast(float, x); }

// ---------------------------------------------------------------------------------------
// Wave64 helpers
// ---------------------------------------------------------------------------------------
OPTI_DEVICE uint32_t lane_id() {
    return __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));
}
OPTI_DEVICE uint32_t wave_id() { return thread_x() / OPTI_WAVE_SIZE; }

// Value of lane 0 (or the first active lane), as a scalar register.
OPTI_DEVICE int32_t wave_uniform(int32_t x) { return __builtin_amdgcn_readfirstlane(x); }
OPTI_DEVICE float wave_uniform(float x) { return as_float(__builtin_amdgcn_readfirstlane(as_int(x))); }
OPTI_DEVICE int32_t wave_read_lane(int32_t x, uint32_t lane) { return __builtin_amdgcn_readlane(x, lane); }
OPTI_DEVICE float wave_read_lane(float x, uint32_t lane) {
    return as_float(__builtin_amdgcn_readlane(as_int(x), lane));
}

// Arbitrary lane shuffle through LDS hardware (no LDS allocation needed).
OPTI_DEVICE int32_t wave_shuffle(int32_t x, uint32_t src_lane) {
    return __builtin_amdgcn_ds_bpermute((int32_t)(src_lane << 2), x);
}
OPTI_DEVICE float wave_shuffle(float x, uint32_t src_lane) {
    return as_float(wave_shuffle(as_int(x), src_lane));
}
OPTI_DEVICE float wave_shuffle_xor(float x, uint32_t mask) { return wave_shuffle(x, lane_id() ^ mask); }

// ds_swizzle in bit mode: lane ^ XOR_MASK within each group of 32 lanes (XOR_MASK < 32).
#define OPTI_SWIZZLE_BITMODE_AND_ALL 0x1f
template <int XOR_MASK>
OPTI_DEVICE int32_t swizzle_xor(int32_t x) {
    static_assert(XOR_MASK > 0 && XOR_MASK < 32, "ds_swizzle xor works within 32 lanes");
    return __builtin_amdgcn_ds_swizzle(x, (XOR_MASK << 10) | OPTI_SWIZZLE_BITMODE_AND_ALL);
}
template <int XOR_MASK>
OPTI_DEVICE float swizzle_xor(float x) {
    return as_float(swizzle_xor<XOR_MASK>(as_int(x)));
}

// DPP controls (GFX9) used by the wave reductions.
#define OPTI_DPP_QUAD_PERM_XOR1 0xb1   // quad_perm:[1,0,3,2]
#define OPTI_DPP_QUAD_PERM_XOR2 0x4e   // quad_perm:[2,3,0,1]
#define OPTI_DPP_ROW_HALF_MIRROR 0x141 // reverse within 8 lanes
#define OPTI_DPP_ROW_MIRROR 0x140      // reverse within 16 lanes
#define OPTI_DPP_ROW_BCAST15 0x142     // lane 15 of each row -> next row
#define OPTI_DPP_ROW_BCAST31 0x143     // lane 31 -> rows 2 and 3
#define OPTI_DPP_ALL_ROWS 0xf
#define OPTI_DPP_ALL_BANKS 0xf
#define OPTI_DPP_ODD_ROWS 0xa
#define OPTI_DPP_UPPER_ROWS 0xc

// Moves `x` across lanes with DPP control CTRL; lanes masked off by ROW_MASK get `identity`.
template <int CTRL, int ROW_MASK = OPTI_DPP_ALL_ROWS>
OPTI_DEVICE int32_t dpp_move(int32_t x, int32_t identity) {
    return __builtin_amdgcn_update_dpp(identity, x, CTRL, ROW_MASK, OPTI_DPP_ALL_BANKS, false);
}
template <int CTRL, int ROW_MASK = OPTI_DPP_ALL_ROWS>
OPTI_DEVICE float dpp_move(float x, float identity) {
    return as_float(dpp_move<CTRL, ROW_MASK>(as_int(x), as_int(identity)));
}

struct OpSum {
    template <typename T> OPTI_DEVICE T apply(T a, T b) { return a + b; }
};
struct OpMax {
    template <typename T> OPTI_DEVICE T apply(T a, T b) { return a > b ? a : b; }
};

// Full wave64 reduction with DPP (requires all 64 lanes active); result in every lane.
template <typename Op, typename T>
OPTI_DEVICE T wave_reduce(T x, T identity) {
    Op op;
    x = op.apply(x, dpp_move<OPTI_DPP_QUAD_PERM_XOR1>(x, identity));
    x = op.apply(x, dpp_move<OPTI_DPP_QUAD_PERM_XOR2>(x, identity));
    x = op.apply(x, dpp_move<OPTI_DPP_ROW_HALF_MIRROR>(x, identity));
    x = op.apply(x, dpp_move<OPTI_DPP_ROW_MIRROR>(x, identity));
    // Every lane of a row now holds the row total; chain rows so lane 63 holds the total.
    x = op.apply(x, dpp_move<OPTI_DPP_ROW_BCAST15, OPTI_DPP_ODD_ROWS>(x, identity));
    x = op.apply(x, dpp_move<OPTI_DPP_ROW_BCAST31, OPTI_DPP_UPPER_ROWS>(x, identity));
    return wave_read_lane(x, OPTI_WAVE_SIZE - 1);
}
OPTI_DEVICE float wave_sum(float x) { return wave_reduce<OpSum>(x, 0.0f); }
OPTI_DEVICE int32_t wave_sum(int32_t x) { return wave_reduce<OpSum>(x, 0); }
OPTI_DEVICE float wave_max(float x) { return wave_reduce<OpMax>(x, -__builtin_inff()); }

// ---------------------------------------------------------------------------------------
// Dot products
// ---------------------------------------------------------------------------------------
// acc + sum of the four signed int8 products of a and b (v_dot4_i32_i8).
OPTI_DEVICE int32_t dot4_i8(int32_t a, int32_t b, int32_t acc) {
    return __builtin_amdgcn_sdot4(a, b, acc, false);
}
// acc + a.x*b.x + a.y*b.y with f32 accumulation (v_dot2_f32_f16).
OPTI_DEVICE float dot2_f16(half2 a, half2 b, float acc) {
    return __builtin_amdgcn_fdot2(a, b, acc, false);
}

// ---------------------------------------------------------------------------------------
// Fast math (hardware approximations, ~1 ulp)
// ---------------------------------------------------------------------------------------
#define OPTI_LOG2E 1.4426950408889634f
#define OPTI_LN2 0.6931471805599453f
OPTI_DEVICE float fast_rsqrt(float x) { return __builtin_amdgcn_rsqf(x); }
OPTI_DEVICE float fast_rcp(float x) { return __builtin_amdgcn_rcpf(x); }
OPTI_DEVICE float fast_exp2(float x) { return __builtin_amdgcn_exp2f(x); }
OPTI_DEVICE float fast_exp(float x) { return fast_exp2(x * OPTI_LOG2E); }
OPTI_DEVICE float fast_log2(float x) { return __builtin_amdgcn_logf(x); }
OPTI_DEVICE float fast_log(float x) { return fast_log2(x) * OPTI_LN2; }
OPTI_DEVICE float fast_sigmoid(float x) { return fast_rcp(1.0f + fast_exp(-x)); }
OPTI_DEVICE float fast_silu(float x) { return x * fast_sigmoid(x); }

// ---------------------------------------------------------------------------------------
// f16 / bf16 conversions
// ---------------------------------------------------------------------------------------
#define OPTI_BF16_SHIFT 16
#define OPTI_BF16_ROUND_BIAS 0x7fffu
#define OPTI_F32_EXP_MASK 0x7f800000u
#define OPTI_F32_MANTISSA_MASK 0x007fffffu
#define OPTI_BF16_QUIET_NAN 0x7fc0u

OPTI_DEVICE float f16_to_f32(half x) { return (float)x; }
OPTI_DEVICE half f32_to_f16(float x) { return (half)x; }
OPTI_DEVICE half f16_from_bits(uint16_t bits) { return __builtin_bit_cast(half, bits); }
OPTI_DEVICE float bf16_to_f32(bf16 x) { return as_float((uint32_t)x << OPTI_BF16_SHIFT); }
// Round-to-nearest-even; NaN stays NaN.
OPTI_DEVICE bf16 f32_to_bf16(float x) {
    uint32_t bits = as_uint(x);
    bool is_nan = (bits & OPTI_F32_EXP_MASK) == OPTI_F32_EXP_MASK && (bits & OPTI_F32_MANTISSA_MASK);
    if (is_nan) return OPTI_BF16_QUIET_NAN;
    uint32_t lsb = (bits >> OPTI_BF16_SHIFT) & 1u;
    return (bf16)((bits + OPTI_BF16_ROUND_BIAS + lsb) >> OPTI_BF16_SHIFT);
}

// ---------------------------------------------------------------------------------------
// Global atomics
// ---------------------------------------------------------------------------------------
OPTI_DEVICE float atomic_add(float* p, float v) {
    return __hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
OPTI_DEVICE uint32_t atomic_add(uint32_t* p, uint32_t v) {
    return __hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
OPTI_DEVICE int32_t atomic_add(int32_t* p, int32_t v) {
    return __hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
OPTI_DEVICE uint32_t atomic_max(uint32_t* p, uint32_t v) {
    return __hip_atomic_fetch_max(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// System-scope flag (visible to the peer GPU / host): release store, acquire load.
OPTI_DEVICE void flag_store_release(uint32_t* p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
OPTI_DEVICE uint32_t flag_load_acquire(const uint32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// ---------------------------------------------------------------------------------------
// Non-temporal (streaming) memory access: weights read once per token.
// ---------------------------------------------------------------------------------------
template <typename T>
OPTI_DEVICE T load_nontemporal(const T* p) { return __builtin_nontemporal_load(p); }
template <typename T>
OPTI_DEVICE void store_nontemporal(T* p, T v) { __builtin_nontemporal_store(v, p); }
