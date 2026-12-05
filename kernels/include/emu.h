// Host (CPU) emulation of gfx906.h: same names and signatures, so kernel sources compile
// unchanged with -DOPTI_EMULATE and run under the launcher of crates/kernels (emu feature).
//
// Model: a launch runs on one OS thread; every thread of a block is a fiber (ucontext),
// switched cooperatively at barriers, wave operations and flag polls. Blocks run one after
// another. `__shared__` is `static` storage (each emulated device compiles its own copy of
// the kernels, launches on one device are serialized). Wave operations are a per-wave
// barrier around a shared lane buffer: they must be reached by every live lane of the
// wave, as on the hardware.
#pragma once

#if defined(__HIP_DEVICE_COMPILE__)
#error "emu.h is the host emulation header; device builds use gfx906.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <thread>
#include <type_traits>

// ---------------------------------------------------------------------------------------
// Basic types
// ---------------------------------------------------------------------------------------
typedef _Float16 half;
typedef _Float16 half2 __attribute__((ext_vector_type(2)));
typedef uint16_t bf16;
typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef int32_t int4 __attribute__((ext_vector_type(4)));

// ---------------------------------------------------------------------------------------
// HIP language keywords
// ---------------------------------------------------------------------------------------
#define __global__
#define __device__
#define __host__
#define __shared__ static
#define __constant__
#define __forceinline__ inline
#define __launch_bounds__(max_threads)
#define VM_MIN_WAVES_PER_EU(min_waves)
#define VM_KERNEL
#define VM_DEVICE static inline

#define VM_WAVE_SIZE 64
#define VM_LDS_BYTES 65536

// ---------------------------------------------------------------------------------------
// Emulator state (shared by every emulated device)
// ---------------------------------------------------------------------------------------
namespace vm_emu {

constexpr uint32_t kWaveSize = VM_WAVE_SIZE;
constexpr uint32_t kMaxBlockThreads = 1024;
constexpr uint32_t kMaxWaves = kMaxBlockThreads / kWaveSize;

struct Dim3 {
    uint32_t x, y, z;
};

// Suspends the current fiber; the launcher resumes the other threads of the block.
void fiber_yield();

// Barrier releases on this OS thread (the launcher detects deadlocks with it).
inline thread_local uint64_t barrier_releases = 0;

// Reusable barrier of the fibers of a block; participants may leave (threads that
// returned from the kernel).
class Barrier {
public:
    void reset(uint32_t participants) {
        expected_ = participants;
        arrived_ = 0;
    }

    void arrive_and_wait() {
        const uint64_t generation = generation_;
        if (++arrived_ == expected_) {
            release();
            return;
        }
        while (generation_ == generation) fiber_yield();
    }

    void arrive_and_drop() {
        --expected_;
        if (arrived_ > 0 && arrived_ == expected_) release();
    }

private:
    void release() {
        arrived_ = 0;
        ++generation_;
        ++barrier_releases;
    }

    uint32_t expected_ = 0;
    uint32_t arrived_ = 0;
    uint64_t generation_ = 0;
};

struct Wave {
    Barrier barrier;
    uint64_t lanes[kWaveSize];
    bool live[kWaveSize];
};

struct Block {
    Barrier barrier;
    Wave waves[kMaxWaves];
};

struct ThreadState {
    Dim3 thread, block, block_dim, grid_dim;
    uint32_t lane;
    Wave* wave;
    Block* block_ctx;
};

// State of the running fiber, set by the launcher before resuming it.
inline thread_local ThreadState* current = nullptr;

// Kernel registry entry: runs one thread of one block with the argument struct at `args`.
struct KernelEntry {
    const char* name;
    void (*run)(const void* args);
    size_t args_size;
};

template <typename F>
struct KernelArg;
template <typename A>
struct KernelArg<void (*)(A)> {
    using type = std::remove_cv_t<A>;
};

template <auto KERNEL>
void run_kernel(const void* args) {
    using Args = typename KernelArg<decltype(KERNEL)>::type;
    KERNEL(*static_cast<const Args*>(args));
}

template <auto KERNEL>
constexpr KernelEntry make_entry(const char* name) {
    return {name, &run_kernel<KERNEL>, sizeof(typename KernelArg<decltype(KERNEL)>::type)};
}

template <typename T>
inline T lane_value(const Wave& wave, uint32_t lane) {
    static_assert(sizeof(T) <= sizeof(uint64_t), "wave exchange of at most 8 bytes");
    T value;
    std::memcpy(&value, &wave.lanes[lane], sizeof(T));
    return value;
}

inline bool lane_live(const Wave& wave, uint32_t lane) {
    return lane < kWaveSize && wave.live[lane];
}

// Publishes `x`, waits for the wave, evaluates `read(wave)`, waits again (buffer reuse).
template <typename T, typename Read>
inline T wave_exchange(T x, Read read) {
    Wave& wave = *current->wave;
    std::memcpy(&wave.lanes[current->lane], &x, sizeof(T));
    wave.barrier.arrive_and_wait();
    const T result = read(static_cast<const Wave&>(wave));
    wave.barrier.arrive_and_wait();
    return result;
}

// Value of `src` in the exchange buffer, or `fallback` if that lane is not live.
template <typename T>
inline T lane_or(const Wave& wave, uint32_t src, T fallback) {
    return lane_live(wave, src) ? lane_value<T>(wave, src) : fallback;
}

}  // namespace vm_emu

// ---------------------------------------------------------------------------------------
// Thread / block indices
// ---------------------------------------------------------------------------------------
VM_DEVICE uint32_t thread_x() { return vm_emu::current->thread.x; }
VM_DEVICE uint32_t thread_y() { return vm_emu::current->thread.y; }
VM_DEVICE uint32_t thread_z() { return vm_emu::current->thread.z; }
VM_DEVICE uint32_t block_x() { return vm_emu::current->block.x; }
VM_DEVICE uint32_t block_y() { return vm_emu::current->block.y; }
VM_DEVICE uint32_t block_z() { return vm_emu::current->block.z; }
VM_DEVICE uint32_t block_dim_x() { return vm_emu::current->block_dim.x; }
VM_DEVICE uint32_t block_dim_y() { return vm_emu::current->block_dim.y; }
VM_DEVICE uint32_t block_dim_z() { return vm_emu::current->block_dim.z; }
VM_DEVICE uint32_t grid_dim_x() { return vm_emu::current->grid_dim.x; }
VM_DEVICE uint32_t grid_dim_y() { return vm_emu::current->grid_dim.y; }
VM_DEVICE uint32_t grid_dim_z() { return vm_emu::current->grid_dim.z; }
VM_DEVICE uint32_t global_thread_x() { return block_x() * block_dim_x() + thread_x(); }

// ---------------------------------------------------------------------------------------
// Barriers and fences
// ---------------------------------------------------------------------------------------
VM_DEVICE void __syncthreads() { vm_emu::current->block_ctx->barrier.arrive_and_wait(); }
VM_DEVICE void fence_device() { std::atomic_thread_fence(std::memory_order_seq_cst); }
VM_DEVICE void fence_system() { std::atomic_thread_fence(std::memory_order_seq_cst); }

// ---------------------------------------------------------------------------------------
// Bit casts
// ---------------------------------------------------------------------------------------
VM_DEVICE uint32_t as_uint(float x) { return __builtin_bit_cast(uint32_t, x); }
VM_DEVICE int32_t as_int(float x) { return __builtin_bit_cast(int32_t, x); }
VM_DEVICE float as_float(uint32_t x) { return __builtin_bit_cast(float, x); }
VM_DEVICE float as_float(int32_t x) { return __builtin_bit_cast(float, x); }

// ---------------------------------------------------------------------------------------
// Wave64 helpers
// ---------------------------------------------------------------------------------------
VM_DEVICE uint32_t lane_id() { return vm_emu::current->lane; }
VM_DEVICE uint32_t wave_id() { return thread_x() / VM_WAVE_SIZE; }

template <typename T>
VM_DEVICE T vm_emu_first_live(T x) {
    return vm_emu::wave_exchange(x, [](const vm_emu::Wave& wave) {
        uint32_t lane = 0;
        while (!vm_emu::lane_live(wave, lane)) ++lane;
        return vm_emu::lane_value<T>(wave, lane);
    });
}
template <typename T>
VM_DEVICE T vm_emu_read_lane(T x, uint32_t lane) {
    return vm_emu::wave_exchange(x, [lane](const vm_emu::Wave& wave) {
        return vm_emu::lane_or(wave, lane % VM_WAVE_SIZE, T{});
    });
}

VM_DEVICE int32_t wave_uniform(int32_t x) { return vm_emu_first_live(x); }
VM_DEVICE float wave_uniform(float x) { return vm_emu_first_live(x); }
VM_DEVICE int32_t wave_read_lane(int32_t x, uint32_t lane) { return vm_emu_read_lane(x, lane); }
VM_DEVICE float wave_read_lane(float x, uint32_t lane) { return vm_emu_read_lane(x, lane); }

// ds_bpermute: the source lane is taken modulo 64; an inactive source reads 0.
VM_DEVICE int32_t wave_shuffle(int32_t x, uint32_t src_lane) {
    const uint32_t src = src_lane % VM_WAVE_SIZE;
    return vm_emu::wave_exchange(x, [src](const vm_emu::Wave& wave) {
        return vm_emu::lane_or(wave, src, int32_t{0});
    });
}
VM_DEVICE float wave_shuffle(float x, uint32_t src_lane) {
    return as_float(wave_shuffle(as_int(x), src_lane));
}
VM_DEVICE float wave_shuffle_xor(float x, uint32_t mask) { return wave_shuffle(x, lane_id() ^ mask); }

#define VM_SWIZZLE_BITMODE_AND_ALL 0x1f
template <int XOR_MASK>
VM_DEVICE int32_t swizzle_xor(int32_t x) {
    static_assert(XOR_MASK > 0 && XOR_MASK < 32, "ds_swizzle xor works within 32 lanes");
    return wave_shuffle(x, lane_id() ^ XOR_MASK);
}
template <int XOR_MASK>
VM_DEVICE float swizzle_xor(float x) {
    return as_float(swizzle_xor<XOR_MASK>(as_int(x)));
}

#define VM_DPP_QUAD_PERM_XOR1 0xb1
#define VM_DPP_QUAD_PERM_XOR2 0x4e
#define VM_DPP_ROW_HALF_MIRROR 0x141
#define VM_DPP_ROW_MIRROR 0x140
#define VM_DPP_ROW_BCAST15 0x142
#define VM_DPP_ROW_BCAST31 0x143
#define VM_DPP_ALL_ROWS 0xf
#define VM_DPP_ALL_BANKS 0xf
#define VM_DPP_ODD_ROWS 0xa
#define VM_DPP_UPPER_ROWS 0xc

namespace vm_emu {

constexpr uint32_t kDppRowSize = 16;
constexpr uint32_t kDppHalfRowSize = 8;
constexpr uint32_t kDppQuadSize = 4;
constexpr int kDppQuadPermLast = 0xff;
constexpr int kDppRowShl = 0x100;
constexpr int kDppRowShr = 0x110;
constexpr int kDppRowRor = 0x120;
constexpr int kDppShiftMask = 0xf;
constexpr int kDppWaveShl1 = 0x130;
constexpr int kDppWaveRol1 = 0x134;
constexpr int kDppWaveShr1 = 0x138;
constexpr int kDppWaveRor1 = 0x13c;
constexpr int kDppNoSource = -1;

// Source lane of DPP control `ctrl` for destination `lane`, or kDppNoSource.
constexpr int dpp_source(int ctrl, uint32_t lane) {
    const int l = static_cast<int>(lane);
    const int row_base = l & ~static_cast<int>(kDppRowSize - 1);
    const int in_row = l & static_cast<int>(kDppRowSize - 1);
    const int row_len = static_cast<int>(kDppRowSize);
    const int shift = ctrl & kDppShiftMask;
    if (ctrl <= kDppQuadPermLast) {
        const int quad = l & static_cast<int>(kDppQuadSize - 1);
        return (l & ~static_cast<int>(kDppQuadSize - 1)) | ((ctrl >> (2 * quad)) & 3);
    }
    if (ctrl > kDppRowShl && ctrl <= kDppRowShl + kDppShiftMask)
        return in_row + shift < row_len ? l + shift : kDppNoSource;
    if (ctrl > kDppRowShr && ctrl <= kDppRowShr + kDppShiftMask)
        return in_row >= shift ? l - shift : kDppNoSource;
    if (ctrl > kDppRowRor && ctrl <= kDppRowRor + kDppShiftMask)
        return row_base | ((in_row - shift) & (row_len - 1));
    switch (ctrl) {
        case kDppWaveShl1: return l + 1 < static_cast<int>(kWaveSize) ? l + 1 : kDppNoSource;
        case kDppWaveRol1: return (l + 1) % static_cast<int>(kWaveSize);
        case kDppWaveShr1: return l >= 1 ? l - 1 : kDppNoSource;
        case kDppWaveRor1: return (l + static_cast<int>(kWaveSize) - 1) % static_cast<int>(kWaveSize);
        case VM_DPP_ROW_MIRROR: return row_base | (row_len - 1 - in_row);
        case VM_DPP_ROW_HALF_MIRROR: {
            const int half = static_cast<int>(kDppHalfRowSize);
            return (l & ~(half - 1)) | (half - 1 - (l & (half - 1)));
        }
        case VM_DPP_ROW_BCAST15: return row_base > 0 ? row_base - 1 : kDppNoSource;
        case VM_DPP_ROW_BCAST31: return row_base >= 2 * row_len ? 2 * row_len - 1 : kDppNoSource;
        default: return kDppNoSource;
    }
}

}  // namespace vm_emu

// Lanes outside ROW_MASK, or whose source is invalid or inactive, get `identity`.
template <int CTRL, int ROW_MASK = VM_DPP_ALL_ROWS>
VM_DEVICE int32_t dpp_move(int32_t x, int32_t identity) {
    const uint32_t lane = lane_id();
    const bool row_enabled = (ROW_MASK >> (lane / vm_emu::kDppRowSize)) & 1;
    const int src = vm_emu::dpp_source(CTRL, lane);
    return vm_emu::wave_exchange(x, [=](const vm_emu::Wave& wave) {
        if (!row_enabled || src == vm_emu::kDppNoSource) return identity;
        return vm_emu::lane_or(wave, static_cast<uint32_t>(src), identity);
    });
}
template <int CTRL, int ROW_MASK = VM_DPP_ALL_ROWS>
VM_DEVICE float dpp_move(float x, float identity) {
    return as_float(dpp_move<CTRL, ROW_MASK>(as_int(x), as_int(identity)));
}

struct OpSum {
    template <typename T> T apply(T a, T b) { return a + b; }
};
struct OpMax {
    template <typename T> T apply(T a, T b) { return a > b ? a : b; }
};

// Same result as the DPP reduction of gfx906.h (summation order may differ in rounding).
template <typename Op, typename T>
VM_DEVICE T wave_reduce(T x, T identity) {
    return vm_emu::wave_exchange(x, [identity](const vm_emu::Wave& wave) {
        Op op;
        T acc = identity;
        for (uint32_t lane = 0; lane < vm_emu::kWaveSize; ++lane)
            if (vm_emu::lane_live(wave, lane)) acc = op.apply(acc, vm_emu::lane_value<T>(wave, lane));
        return acc;
    });
}
VM_DEVICE float wave_sum(float x) { return wave_reduce<OpSum>(x, 0.0f); }
VM_DEVICE int32_t wave_sum(int32_t x) { return wave_reduce<OpSum>(x, 0); }
VM_DEVICE float wave_max(float x) { return wave_reduce<OpMax>(x, -__builtin_inff()); }

// ---------------------------------------------------------------------------------------
// Dot products
// ---------------------------------------------------------------------------------------
VM_DEVICE int32_t dot4_i8(int32_t a, int32_t b, int32_t acc) {
    constexpr int kBytes = 4;
    constexpr int kBitsPerByte = 8;
    for (int k = 0; k < kBytes; ++k) {
        const int8_t ab = static_cast<int8_t>(static_cast<uint32_t>(a) >> (kBitsPerByte * k));
        const int8_t bb = static_cast<int8_t>(static_cast<uint32_t>(b) >> (kBitsPerByte * k));
        acc += static_cast<int32_t>(ab) * static_cast<int32_t>(bb);
    }
    return acc;
}
VM_DEVICE float dot2_f16(half2 a, half2 b, float acc) {
    return acc + static_cast<float>(a.x) * static_cast<float>(b.x) +
           static_cast<float>(a.y) * static_cast<float>(b.y);
}

// ---------------------------------------------------------------------------------------
// Fast math (libm stands in for the hardware approximations)
// ---------------------------------------------------------------------------------------
#define VM_LOG2E 1.4426950408889634f
#define VM_LN2 0.6931471805599453f
VM_DEVICE float fast_rsqrt(float x) { return 1.0f / std::sqrt(x); }
VM_DEVICE float fast_rcp(float x) { return 1.0f / x; }
VM_DEVICE float fast_exp2(float x) { return std::exp2(x); }
VM_DEVICE float fast_exp(float x) { return fast_exp2(x * VM_LOG2E); }
VM_DEVICE float fast_log2(float x) { return std::log2(x); }
VM_DEVICE float fast_log(float x) { return fast_log2(x) * VM_LN2; }
VM_DEVICE float fast_sigmoid(float x) { return fast_rcp(1.0f + fast_exp(-x)); }
VM_DEVICE float fast_silu(float x) { return x * fast_sigmoid(x); }

// ---------------------------------------------------------------------------------------
// f16 / bf16 conversions
// ---------------------------------------------------------------------------------------
#define VM_BF16_SHIFT 16
#define VM_BF16_ROUND_BIAS 0x7fffu
#define VM_F32_EXP_MASK 0x7f800000u
#define VM_F32_MANTISSA_MASK 0x007fffffu
#define VM_BF16_QUIET_NAN 0x7fc0u

VM_DEVICE float f16_to_f32(half x) { return (float)x; }
VM_DEVICE half f32_to_f16(float x) { return (half)x; }
VM_DEVICE half f16_from_bits(uint16_t bits) { return __builtin_bit_cast(half, bits); }
VM_DEVICE float bf16_to_f32(bf16 x) { return as_float((uint32_t)x << VM_BF16_SHIFT); }
VM_DEVICE bf16 f32_to_bf16(float x) {
    uint32_t bits = as_uint(x);
    bool is_nan = (bits & VM_F32_EXP_MASK) == VM_F32_EXP_MASK && (bits & VM_F32_MANTISSA_MASK);
    if (is_nan) return VM_BF16_QUIET_NAN;
    uint32_t lsb = (bits >> VM_BF16_SHIFT) & 1u;
    return (bf16)((bits + VM_BF16_ROUND_BIAS + lsb) >> VM_BF16_SHIFT);
}

// ---------------------------------------------------------------------------------------
// Global atomics
// ---------------------------------------------------------------------------------------
namespace vm_emu {
template <typename T, typename Update>
inline T atomic_update(T* p, Update update) {
    T old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (!__atomic_compare_exchange_n(p, &old, update(old), true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
    return old;
}
}  // namespace vm_emu

VM_DEVICE float atomic_add(float* p, float v) {
    uint32_t* bits = reinterpret_cast<uint32_t*>(p);
    return as_float(vm_emu::atomic_update(bits, [v](uint32_t old) { return as_uint(as_float(old) + v); }));
}
VM_DEVICE uint32_t atomic_add(uint32_t* p, uint32_t v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
VM_DEVICE int32_t atomic_add(int32_t* p, int32_t v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
VM_DEVICE uint32_t atomic_max(uint32_t* p, uint32_t v) {
    return vm_emu::atomic_update(p, [v](uint32_t old) { return old > v ? old : v; });
}
VM_DEVICE void flag_store_release(uint32_t* p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
// Yields so that a kernel spinning on a flag lets the other threads of its block and the
// peer emulated device progress.
VM_DEVICE uint32_t flag_load_acquire(const uint32_t* p) {
    const uint32_t v = __atomic_load_n(p, __ATOMIC_ACQUIRE);
    vm_emu::fiber_yield();
    std::this_thread::yield();
    return v;
}

// ---------------------------------------------------------------------------------------
// Non-temporal memory access (plain on the host)
// ---------------------------------------------------------------------------------------
template <typename T>
VM_DEVICE T load_nontemporal(const T* p) { return *p; }
template <typename T>
VM_DEVICE void store_nontemporal(T* p, T v) { *p = v; }
