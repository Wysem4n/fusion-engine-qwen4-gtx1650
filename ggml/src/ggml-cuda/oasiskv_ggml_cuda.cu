#include "oasiskv_ggml.h"
#include "oasiskv_gpu_compat.cuh"  // CUDA / ROCm-HIP headers, oasis_bf16, 32-lane warp helpers
#if !OASIS_HIP
#include <mma.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

namespace oasiskv {
namespace {

constexpr int32_t kMaxSparseSlots    = 2048;  // Up to 32,768 sparse tokens/head at B=16
constexpr int32_t kMaxTransferCap    = 64;    // Max C admitted blocks/head/step
constexpr int32_t kPrefillTileBlocks = 256;   // Non-UVA pinned-staging tile size (4096 tokens @ B=16)

// Exact outward-rounding Quest INT8 scale factor: (1 + 2^-20) / 127
// Paired with __fdiv_rn + __fmul_rn 1-ULP guard below so q_min * s_min <= k_min
// and q_max * s_max >= k_max strictly in IEEE-754 float32.
constexpr float kQuestInt8ScaleFactor =
    static_cast<float>((1.0 + (1.0 / 1048576.0)) / 127.0);

// 2-group head-aware bitmask helper (bit h == 1 => retrieval head, bit h == 0 => local-only head).
// Heads >= 64 default to retrieval so ~0ULL preserves 100% default behavior.
__host__ __device__ __forceinline__ bool is_retrieval_head(uint64_t mask, int32_t h) {
    return (h < 0 || h >= 64) ? true : (((mask >> static_cast<uint32_t>(h)) & 1ULL) != 0ULL);
}

inline int32_t count_retrieval_heads(uint64_t mask, int32_t h_kv) noexcept {
    int32_t cnt = 0;
    for (int32_t h = 0; h < h_kv; ++h) {
        if (is_retrieval_head(mask, h)) ++cnt;
    }
    return cnt;
}

inline void build_head_slot_maps(
    const OasisGgmlConfig& cfg,
    int32_t final_n_blks,
    int32_t new_last_blk,
    std::vector<int32_t>& slot_to_blk_ret,
    std::vector<int32_t>& slot_to_blk_loc
) {
    const int32_t W = cfg.resident_blocks();
    slot_to_blk_ret.assign(static_cast<size_t>(W), -1);
    slot_to_blk_loc.assign(static_cast<size_t>(W), -1);
    const int32_t sink = cfg.sink_blocks;
    const int32_t sparse = cfg.sparse_blocks;
    const int32_t local = cfg.local_blocks;
    const int32_t local_only = cfg.effective_local_only_blocks();
    const int32_t lstart = cfg.local_slot_start();
    const int32_t loc_lstart = W - local_only;
    const int32_t tail_slot = cfg.tail_slot();
    int32_t ring_start_blk = final_n_blks - local;
    if (ring_start_blk < sink) ring_start_blk = sink;
    int32_t loc_ring_start_blk = final_n_blks - local_only;
    if (loc_ring_start_blk < sink) loc_ring_start_blk = sink;

    const int32_t sink_end = std::min(final_n_blks, sink);
    for (int32_t b = 0; b < sink_end; ++b) {
        slot_to_blk_ret[static_cast<size_t>(b)] = b;
        slot_to_blk_loc[static_cast<size_t>(b)] = b;
    }
    if (sparse > 0 && ring_start_blk > sink) {
        int32_t sp_start = ring_start_blk - sparse;
        if (sp_start < sink) sp_start = sink;
        for (int32_t b = sp_start; b < ring_start_blk; ++b) {
            int32_t sp_slot = sink + ((b - sink) % sparse);
            slot_to_blk_ret[static_cast<size_t>(sp_slot)] = b;
        }
    }
    if (local > 1 && new_last_blk > ring_start_blk) {
        int32_t ring_cap = local - 1;
        for (int32_t b = ring_start_blk; b < new_last_blk; ++b) {
            int32_t r_slot = lstart + ((b - sink) % ring_cap);
            slot_to_blk_ret[static_cast<size_t>(r_slot)] = b;
        }
    }
    if (local_only > 1 && new_last_blk > loc_ring_start_blk) {
        int32_t ring_cap = local_only - 1;
        for (int32_t b = loc_ring_start_blk; b < new_last_blk; ++b) {
            int32_t r_slot = loc_lstart + ((b - sink) % ring_cap);
            slot_to_blk_loc[static_cast<size_t>(r_slot)] = b;
        }
    }
    if (new_last_blk >= sink) {
        slot_to_blk_ret[static_cast<size_t>(tail_slot)] = new_last_blk;
        slot_to_blk_loc[static_cast<size_t>(tail_slot)] = new_last_blk;
    }
}

// Payload for CUDA stream host callback (`cudaLaunchHostFunc`) used by the non-UVA
// async double-buffered gather ring. Owned by `NonUvaPackTracker` on the pool (never freed
// inside the callback) so CUDA error suppression cannot leak memory and destroy() reclaims all.
struct NonUvaPackArgs {
    const int32_t* plan_src;
    const int32_t* plan_dst;
    const uint8_t* plan_valid;
    const int8_t*  host_k_i8;
    const int8_t*  host_v_i8;
    const float*   host_k_scale;
    const float*   host_v_scale;
    int8_t*        dst_host_k_i8;
    int8_t*        dst_host_v_i8;
    float*         dst_host_k_scale;
    float*         dst_host_v_scale;
    int32_t*       dst_host_h;
    int32_t*       dst_host_slot;
    int32_t        n_plan_tasks;
    int32_t        n_h2d_tasks;
    int32_t        eff_cap;
    int32_t        H_kv;
    int32_t        M;
    int32_t        W;
    size_t         blk_elems;
    size_t         blk_sc_elems;
    std::atomic<bool> done{false};
};

struct NonUvaPackTracker {
    std::mutex mu;
    std::vector<std::unique_ptr<NonUvaPackArgs>> active;

    NonUvaPackArgs* add(std::unique_ptr<NonUvaPackArgs> ptr) {
        std::lock_guard<std::mutex> lock(mu);
        active.erase(
            std::remove_if(active.begin(), active.end(), [](const std::unique_ptr<NonUvaPackArgs>& p) {
                return !p || p->done.load(std::memory_order_acquire);
            }),
            active.end());
        NonUvaPackArgs* raw = ptr.get();
        active.push_back(std::move(ptr));
        return raw;
    }

    void remove_unsubmitted(NonUvaPackArgs* raw) {
        std::lock_guard<std::mutex> lock(mu);
        active.erase(
            std::remove_if(active.begin(), active.end(), [raw](const std::unique_ptr<NonUvaPackArgs>& p) {
                return p.get() == raw;
            }),
            active.end());
    }

    void clear_after_sync() {
        std::lock_guard<std::mutex> lock(mu);
        active.clear();
    }
};

static void CUDART_CB non_uva_pack_host_fn(void* user_data) {
    auto* a = static_cast<NonUvaPackArgs*>(user_data);
    int32_t n_valid = 0;
    for (int32_t t = 0; t < a->n_plan_tasks && n_valid < a->n_h2d_tasks; ++t) {
        if (!a->plan_valid[t]) continue;
        const int32_t h = t / a->eff_cap;
        const int32_t src_b = a->plan_src[t];
        const int32_t dst_s = a->plan_dst[t];
        if (h < 0 || h >= a->H_kv || src_b < 0 || src_b >= a->M || dst_s < 0 || dst_s >= a->W) {
            continue;
        }
        const size_t src_blk_idx = static_cast<size_t>(h) * static_cast<size_t>(a->M) + static_cast<size_t>(src_b);
        const size_t dst_idx = static_cast<size_t>(n_valid);
        std::memcpy(a->dst_host_k_i8 + dst_idx * a->blk_elems,
                    a->host_k_i8 + src_blk_idx * a->blk_elems,
                    a->blk_elems * sizeof(int8_t));
        std::memcpy(a->dst_host_v_i8 + dst_idx * a->blk_elems,
                    a->host_v_i8 + src_blk_idx * a->blk_elems,
                    a->blk_elems * sizeof(int8_t));
        std::memcpy(a->dst_host_k_scale + dst_idx * a->blk_sc_elems,
                    a->host_k_scale + src_blk_idx * a->blk_sc_elems,
                    a->blk_sc_elems * sizeof(float));
        std::memcpy(a->dst_host_v_scale + dst_idx * a->blk_sc_elems,
                    a->host_v_scale + src_blk_idx * a->blk_sc_elems,
                    a->blk_sc_elems * sizeof(float));
        a->dst_host_h[dst_idx] = h;
        a->dst_host_slot[dst_idx] = dst_s;
        ++n_valid;
    }
    for (int32_t t = n_valid; t < a->n_h2d_tasks; ++t) {
        a->dst_host_h[t] = -1;
        a->dst_host_slot[t] = -1;
    }
    a->done.store(true, std::memory_order_release);
}

// ----------------------------------------------------------------------------
// Multi-GPU RAII Device Affinity Guard
// ----------------------------------------------------------------------------
struct ScopedCudaDevice {
    int prev_device = -1;
    bool switched = false;
    cudaError_t err = cudaSuccess;

    explicit ScopedCudaDevice(int target_device) {
        if (target_device < 0) return;
        err = cudaGetDevice(&prev_device);
        if (err != cudaSuccess) return;
        if (prev_device != target_device) {
            err = cudaSetDevice(target_device);
            if (err == cudaSuccess) switched = true;
        }
    }

    ~ScopedCudaDevice() {
        if (switched && prev_device >= 0) {
            (void) cudaSetDevice(prev_device);
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
    bool ok() const { return err == cudaSuccess; }
};

// ----------------------------------------------------------------------------
// Device Type Conversion Helpers (UB-free via memcpy, SM >= 70 compatible)
// ----------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ float to_f32(T x);

template <>
__device__ __forceinline__ float to_f32<__half>(__half x) {
    return __half2float(x);
}

template <>
__device__ __forceinline__ float to_f32<oasis_bf16>(oasis_bf16 x) {
    return __bfloat162float(x);
}

template <>
__device__ __forceinline__ float to_f32<float>(float x) {
    return x;
}

template <typename T>
__device__ __forceinline__ T from_f32(float x);

template <>
__device__ __forceinline__ __half from_f32<__half>(float x) {
    return __float2half(x);
}

template <>
__device__ __forceinline__ oasis_bf16 from_f32<oasis_bf16>(float x) {
    return __float2bfloat16(x);
}

template <typename HOT_T>
__device__ __forceinline__ HOT_T dequant_i8_to_hot(int8_t q, float s) {
    float v = __fmul_rn(static_cast<float>(q), s);
#if OASIS_HIP
    // Zero-cost register barrier: prevents AMDGPU DAG combiner from fusing
    // (fptrunc (fmul f32, f32) to f16) into single-rounded v_fma_mixlo_f16,
    // keeping UVA, non-UVA staging, and CPU reference 100% bit-identical on ties.
    asm volatile("" : "+v"(v));
#endif
    return from_f32<HOT_T>(v);
}

template <typename HOT_T, typename IN_T>
__device__ __forceinline__ HOT_T convert_elem(IN_T x) {
    if constexpr (std::is_same_v<HOT_T, IN_T>) {
        return x;
    } else {
        return from_f32<HOT_T>(to_f32<IN_T>(x));
    }
}

inline bool is_supported_sphere_dim(int32_t D) noexcept {
    return D == 64 || D == 128 || D == 192 || D == 256 || D == 320 || D == 512;
}

// ----------------------------------------------------------------------------
// SphereIndex INT4 WHT Device Helpers (verified 1:1 with sphere_index_cuda.py)
// ----------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ float2 load_pair_f32(const T* ptr) {
    return make_float2(to_f32(ptr[0]), to_f32(ptr[1]));
}

template <>
__device__ __forceinline__ float2 load_pair_f32<__half>(const __half* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        __half2 h2 = *reinterpret_cast<const __half2*>(ptr);
        return __half22float2(h2);
    }
    return make_float2(__half2float(ptr[0]), __half2float(ptr[1]));
}

template <>
__device__ __forceinline__ float2 load_pair_f32<oasis_bf16>(const oasis_bf16* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        oasis_bf162 b2 = *reinterpret_cast<const oasis_bf162*>(ptr);
        return __bfloat1622float2(b2);
    }
    return make_float2(__bfloat162float(ptr[0]), __bfloat162float(ptr[1]));
}

template <>
__device__ __forceinline__ float2 load_pair_f32<float>(const float* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        return *reinterpret_cast<const float2*>(ptr);
    }
    return make_float2(ptr[0], ptr[1]);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += oasis_shfl_down_32(v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max_all_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = oasis_shfl_xor_32(v, offset);
        if (isnan(other) || other > v) v = other;
    }
    return v;
}

// In-register orthonormal Walsh-Hadamard Transform across a 32-thread warp (zero shared memory).
// Power-of-2 D in {64, 128, 256, 512}: full-D WHT (1 / sqrt(D)).
// Non-power-of-2 D in {192, 320}: 64-element block-diagonal WHT (1 / 8).
template <int D_CONST>
__device__ __forceinline__ void warp_wht_inplace(float* v, int lane) {
    constexpr int C = D_CONST / 64;

    // Stage 0 (bit 0, h = 1): intra-register pair butterfly
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float a = v[2 * c];
        float b = v[2 * c + 1];
        v[2 * c]     = a + b;
        v[2 * c + 1] = a - b;
    }

    // Stages 1..5 (bits 1..5, h = 2, 4, 8, 16, 32): warp-shuffle butterflies
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 2 * C; ++i) {
            float x = v[i];
            float other = oasis_shfl_xor_32(x, mask);
            v[i] = hi ? (other - x) : (x + other);
        }
    }

    // Cross-chunk stages for power-of-2 D > 64 (purely in registers)
    if constexpr (D_CONST == 128) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a = v[r];
            float b = v[2 + r];
            v[r]     = a + b;
            v[2 + r] = a - b;
        }
    } else if constexpr (D_CONST == 256) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a0 = v[0 + r];
            float b0 = v[2 + r];
            v[0 + r] = a0 + b0;
            v[2 + r] = a0 - b0;

            float a1 = v[4 + r];
            float b1 = v[6 + r];
            v[4 + r] = a1 + b1;
            v[6 + r] = a1 - b1;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float a = v[r];
            float b = v[4 + r];
            v[r]     = a + b;
            v[4 + r] = a - b;
        }
    } else if constexpr (D_CONST == 512) {
        // Stage 6 (bit 6, chunk stride 1: c ^ 1 -> pairs (0,1), (2,3), (4,5), (6,7))
        #pragma unroll
        for (int base = 0; base < 16; base += 4) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                float a = v[base + r];
                float b = v[base + 2 + r];
                v[base + r]     = a + b;
                v[base + 2 + r] = a - b;
            }
        }
        // Stage 7 (bit 7, chunk stride 2: c ^ 2 -> pairs (0,2), (1,3), (4,6), (5,7))
        #pragma unroll
        for (int base = 0; base < 16; base += 8) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float a = v[base + r];
                float b = v[base + 4 + r];
                v[base + r]     = a + b;
                v[base + 4 + r] = a - b;
            }
        }
        // Stage 8 (bit 8, chunk stride 4: c ^ 4 -> pairs (0,4), (1,5), (2,6), (3,7))
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float a = v[r];
            float b = v[8 + r];
            v[r]     = a + b;
            v[8 + r] = a - b;
        }
    }

    constexpr float inv_sqrt =
        (D_CONST == 512) ? 0.04419417382415922f :
        (D_CONST == 256) ? 0.0625f :
        (D_CONST == 128) ? 0.08838834764831845f :
                           0.125f;
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        v[i] *= inv_sqrt;
    }
}

// Warp-level sealing of one (B, D) key block (with arbitrary token stride for HND/NHD)
// into packed INT4 (D/2 uint8) + FP32 scale + FP16 (r_rope, r_nope) radii.
template <typename T, int D_CONST>
__device__ __forceinline__ void sphere_seal_one_block_strided_warp(
    const T* __restrict__ k_blk,       // token t at k_blk + t * tok_stride, contiguous in d
    int64_t tok_stride,
    const float* __restrict__ signs,   // [D]
    int32_t B,
    int32_t rope_dim,
    uint8_t* __restrict__ dst_packed,  // [D/2]
    float* __restrict__ dst_scale,     // [1]
    __half* __restrict__ dst_radii,    // [2]
    int lane
) {
    constexpr int C = D_CONST / 64;
    float mu[2 * C];
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        mu[i] = 0.0f;
    }

    // Pass 1: centroid mu = mean_{t=0..B-1} K[t] in FP32
    for (int32_t t = 0; t < B; ++t) {
        const T* k_row = k_blk + static_cast<int64_t>(t) * tok_stride;
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            int d0 = c * 64 + 2 * lane;
            float2 p = load_pair_f32<T>(k_row + d0);
            mu[2 * c]     += p.x;
            mu[2 * c + 1] += p.y;
        }
    }

    const float inv_B = 1.0f / static_cast<float>(B);
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        mu[i] *= inv_B;
    }

    // Pass 2: Euclidean radii r_rope, r_nope = max_t ||K[t] - mu||_2 (0 when B == 1)
    float max_sq_rope = 0.0f;
    float max_sq_nope = 0.0f;
    if (B > 1) {
        for (int32_t t = 0; t < B; ++t) {
            const T* k_row = k_blk + static_cast<int64_t>(t) * tok_stride;
            float sq_rope = 0.0f;
            float sq_nope = 0.0f;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 p = load_pair_f32<T>(k_row + d0);
                float df0 = p.x - mu[2 * c];
                float df1 = p.y - mu[2 * c + 1];
                if (d0 < rope_dim) {
                    sq_rope = fmaf(df0, df0, sq_rope);
                } else {
                    sq_nope = fmaf(df0, df0, sq_nope);
                }
                if (d0 + 1 < rope_dim) {
                    sq_rope = fmaf(df1, df1, sq_rope);
                } else {
                    sq_nope = fmaf(df1, df1, sq_nope);
                }
            }
            sq_rope = warp_sum_f32(sq_rope);
            sq_nope = warp_sum_f32(sq_nope);
            if (lane == 0) {
                if (isnan(sq_rope) || sq_rope > max_sq_rope) max_sq_rope = sq_rope;
                if (isnan(sq_nope) || sq_nope > max_sq_nope) max_sq_nope = sq_nope;
            }
        }
    }
    if (lane == 0) {
        float r_rope = fminf(fmaxf(sqrtf(max_sq_rope), 0.0f), 65504.0f);
        float r_nope = fminf(fmaxf(sqrtf(max_sq_nope), 0.0f), 65504.0f);
        dst_radii[0] = __float2half(r_rope);
        dst_radii[1] = __float2half(r_nope);
    }

    // Pass 3: randomized WHT on mu + symmetric INT4 packing
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 s = load_pair_f32<float>(signs + d0);
        mu[2 * c]     *= s.x;
        mu[2 * c + 1] *= s.y;
    }

    warp_wht_inplace<D_CONST>(mu, lane);

    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(mu[i]);
        if (isnan(a) || a > local_max) local_max = a;
    }
    float max_abs = warp_max_all_f32(local_max);
    float scale = fmaxf(max_abs / 7.0f, 1e-30f);
    if (lane == 0) {
        *dst_scale = scale;
    }

    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float f0 = fminf(fmaxf(rintf(mu[2 * c] / scale), -7.0f), 7.0f);
        float f1 = fminf(fmaxf(rintf(mu[2 * c + 1] / scale), -7.0f), 7.0f);
        int q0 = static_cast<int>(f0);
        int q1 = static_cast<int>(f1);
        uint8_t packed_byte = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
        dst_packed[c * 32 + lane] = packed_byte;
    }
}

__device__ __forceinline__ void unpack_u32_to_8f(uint32_t w, float* dst) {
    dst[0] = static_cast<float>(static_cast<int>((w      ) & 0xFu) - 8);
    dst[1] = static_cast<float>(static_cast<int>((w >>  4) & 0xFu) - 8);
    dst[2] = static_cast<float>(static_cast<int>((w >>  8) & 0xFu) - 8);
    dst[3] = static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8);
    dst[4] = static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8);
    dst[5] = static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8);
    dst[6] = static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8);
    dst[7] = static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8);
}

// Tiny device-scalar setters & fused q_staging copy + step increment (stream-ordered, zero host sync)
__global__ void set_i32_scalar_kernel(int32_t* __restrict__ dst, int32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = val;
}

__global__ void clamp_seq_len_if_rollback_ok_kernel(int32_t* __restrict__ dst, int32_t new_seq_len, int32_t B) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int32_t cur = *dst;
        if (new_seq_len > 0 && cur > new_seq_len) {
            const int32_t cur_open_blk = (cur - 1) / B;
            const int32_t new_last_blk = (new_seq_len - 1) / B;
            if (cur_open_blk <= new_last_blk + 1) {
                *dst = new_seq_len;
            }
        }
    }
}

__global__ void set_i64_scalar_kernel(int64_t* __restrict__ dst, int64_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = val;
}

template <typename Q_T>
__global__ void stage_q_and_inc_step_kernel(
    Q_T* __restrict__ dst_q,
    const Q_T* __restrict__ src_q,
    int32_t n_elems,
    int64_t* __restrict__ d_step
) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n_elems; i += static_cast<int32_t>(blockDim.x)) {
        dst_q[i] = src_q[i];
    }
    if (threadIdx.x == 0 && d_step != nullptr) {
        *d_step = (*d_step) + 1;
    }
}

// Valid score predicate for Radix Top-K: retains +INFINITY (ranks highest for BF16/F16 overflow),
// excludes NaN and -INFINITY (ineligible / masked blocks).
__device__ __forceinline__ bool is_valid_quest_score(float sc) {
    return !isnan(sc) && (sc != -INFINITY);
}

// Effective block score with optional 1-hop successor (`b + 1`) co-fetch.
// Reads immutable `score_row[b - 1]` so propagation never smears past 1 hop and never
// promotes an ineligible (`-INFINITY` or `NaN`) block into a valid score.
__device__ __forceinline__ float read_effective_quest_score(
    const float* __restrict__ score_row,
    int32_t b,
    int32_t elig_start,
    bool successor_cofetch
) {
    float sc = score_row[b];
    if (!successor_cofetch || b <= elig_start || !is_valid_quest_score(sc)) {
        return sc;
    }
    float prev = score_row[b - 1];
    if (isfinite(prev)) {
        float prop = nextafterf(prev, -INFINITY);
        if (prop > sc) sc = prop;
    }
    return sc;
}

// IEEE-754 float -> order-preserving uint32_t (larger float => larger uint32_t).
// Canonicalizes -0.0f to +0.0f so zero has a single key. +INFINITY maps to 0xff800000u (> FLT_MAX).
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ bool topk_comes_before(
    uint32_t u_a, int32_t blk_a,
    uint32_t u_b, int32_t blk_b
) {
    if (blk_a < 0) return false;
    if (blk_b < 0) return true;
    return (u_a > u_b) || (u_a == u_b && blk_a < blk_b);
}

// ----------------------------------------------------------------------------
// In-Place Page-Table Bijection Rebind (Single KV Head)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void rebind_slot_one_head(
    int32_t* __restrict__ g2c,
    int32_t* __restrict__ c2g,
    int32_t W,
    int32_t M,
    int32_t slot,
    int32_t new_blk
) {
    if (slot < 0 || slot >= W) return;
    int32_t old_cpu = g2c[slot];
    if (old_cpu >= 0 && old_cpu < M && c2g[old_cpu] == slot) {
        c2g[old_cpu] = -1;
    }
    if (new_blk >= 0 && new_blk < M) {
        int32_t prev_slot = c2g[new_blk];
        if (prev_slot >= 0 && prev_slot < W && prev_slot != slot) {
            g2c[prev_slot] = -1;
        }
        c2g[new_blk] = slot;
    }
    g2c[slot] = new_blk;
}

// ----------------------------------------------------------------------------
// Strict Outward-Rounding INT8 Quest Index Sealer (warp 0 min, warp 1 max)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void seal_int8_index_one_head(
    const float* __restrict__ tail_k_min,  // [D]
    const float* __restrict__ tail_k_max,  // [D]
    int8_t* __restrict__ idx_k_min,        // [D]
    int8_t* __restrict__ idx_k_max,        // [D]
    float* __restrict__ idx_k_min_scale,   // scalar
    float* __restrict__ idx_k_max_scale,   // scalar
    int32_t D,
    int warp_id,
    int lane
) {
    if (warp_id == 0) {
        float mx = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            float a = fabsf(tail_k_min[d]);
            if (a > mx) mx = a;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float o = oasis_shfl_xor_32(mx, offset);
            if (o > mx) mx = o;
        }
        float scale = fmaxf(mx * kQuestInt8ScaleFactor, 1e-30f);
        if (lane == 0) *idx_k_min_scale = scale;
        for (int32_t d = lane; d < D; d += 32) {
            float x = tail_k_min[d];
            float q = fminf(fmaxf(floorf(__fdiv_rn(x, scale)), -127.0f), 127.0f);
            // 1-ULP guard guarantees __fmul_rn(q, scale) <= x strictly
            if (__fmul_rn(q, scale) > x && q > -127.0f) q -= 1.0f;
            idx_k_min[d] = static_cast<int8_t>(q);
        }
    } else if (warp_id == 1) {
        float mx = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            float a = fabsf(tail_k_max[d]);
            if (a > mx) mx = a;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float o = oasis_shfl_xor_32(mx, offset);
            if (o > mx) mx = o;
        }
        float scale = fmaxf(mx * kQuestInt8ScaleFactor, 1e-30f);
        if (lane == 0) *idx_k_max_scale = scale;
        for (int32_t d = lane; d < D; d += 32) {
            float x = tail_k_max[d];
            float q = fminf(fmaxf(ceilf(__fdiv_rn(x, scale)), -127.0f), 127.0f);
            // 1-ULP guard guarantees __fmul_rn(q, scale) >= x strictly
            if (__fmul_rn(q, scale) < x && q < 127.0f) q += 1.0f;
            idx_k_max[d] = static_cast<int8_t>(q);
        }
    }
}

// ----------------------------------------------------------------------------
// Per-Token Symmetric INT8 Quantization Helper (1 warp handles 1 token of length D)
// ----------------------------------------------------------------------------
template <typename IN_T>
__device__ __forceinline__ void quantize_token_to_int8_warp(
    const IN_T* __restrict__ tk,
    const IN_T* __restrict__ tv,
    int8_t* __restrict__ dtk,
    int8_t* __restrict__ dtv,
    float* __restrict__ out_sk,
    float* __restrict__ out_sv,
    int32_t D,
    int lane
) {
    float mk = 0.0f;
    float mv = 0.0f;
    for (int32_t d = lane; d < D; d += 32) {
        float fk = fabsf(to_f32(tk[d]));
        float fv = fabsf(to_f32(tv[d]));
        if (fk > mk) mk = fk;
        if (fv > mv) mv = fv;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ok = oasis_shfl_xor_32(mk, offset);
        float ov = oasis_shfl_xor_32(mv, offset);
        if (ok > mk) mk = ok;
        if (ov > mv) mv = ov;
    }
    float sk = fmaxf(__fdiv_rn(mk, 127.0f), 1e-7f);
    float sv = fmaxf(__fdiv_rn(mv, 127.0f), 1e-7f);
    float inv_sk = __fdiv_rn(1.0f, sk);
    float inv_sv = __fdiv_rn(1.0f, sv);
    if (lane == 0) {
        *out_sk = sk;
        *out_sv = sv;
    }
    if ((D & 3) == 0 &&
        (((reinterpret_cast<uintptr_t>(dtk) | reinterpret_cast<uintptr_t>(dtv)) & 3u) == 0u)) {
        int32_t vecs = D >> 2;
        uint32_t* dk4 = reinterpret_cast<uint32_t*>(dtk);
        uint32_t* dv4 = reinterpret_cast<uint32_t*>(dtv);
        for (int32_t v = lane; v < vecs; v += 32) {
            int32_t base = v << 2;
            int8_t ck[4];
            ck[0] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[base + 0]) * inv_sk), -127.0f), 127.0f));
            ck[1] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[base + 1]) * inv_sk), -127.0f), 127.0f));
            ck[2] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[base + 2]) * inv_sk), -127.0f), 127.0f));
            ck[3] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[base + 3]) * inv_sk), -127.0f), 127.0f));
            uint32_t pk = 0u;
            memcpy(&pk, ck, sizeof(pk));
            dk4[v] = pk;

            int8_t cv[4];
            cv[0] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[base + 0]) * inv_sv), -127.0f), 127.0f));
            cv[1] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[base + 1]) * inv_sv), -127.0f), 127.0f));
            cv[2] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[base + 2]) * inv_sv), -127.0f), 127.0f));
            cv[3] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[base + 3]) * inv_sv), -127.0f), 127.0f));
            uint32_t pv = 0u;
            memcpy(&pv, cv, sizeof(pv));
            dv4[v] = pv;
        }
    } else {
        for (int32_t d = lane; d < D; d += 32) {
            dtk[d] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[d]) * inv_sk), -127.0f), 127.0f));
            dtv[d] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[d]) * inv_sv), -127.0f), 127.0f));
        }
    }
}

// ----------------------------------------------------------------------------
// Per-Token Randomized WHT + Symmetric INT4 Quantization / Dequantization
// (Zero shared memory, 1 warp handles 1 token of length D_CONST in {64,128,192,256,320})
// ----------------------------------------------------------------------------
template <typename IN_T, int D_CONST>
__device__ __forceinline__ void quantize_vec_wht_int4_warp(
    const IN_T* __restrict__ src,
    const float* __restrict__ signs,
    uint8_t* __restrict__ dst_packed,
    float* __restrict__ out_scale,
    int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 p = load_pair_f32<IN_T>(src + d0);
        float2 s = load_pair_f32<float>(signs + d0);
        v[2 * c]     = p.x * s.x;
        v[2 * c + 1] = p.y * s.y;
    }

    warp_wht_inplace<D_CONST>(v, lane);

    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(v[i]);
        if (isnan(a) || a > local_max) local_max = a;
    }
    float max_abs = warp_max_all_f32(local_max);
    float scale = fmaxf(max_abs / 7.0f, 1e-30f);
    if (lane == 0) {
        *out_scale = scale;
    }

    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float f0 = fminf(fmaxf(rintf(v[2 * c] / scale), -7.0f), 7.0f);
        float f1 = fminf(fmaxf(rintf(v[2 * c + 1] / scale), -7.0f), 7.0f);
        int q0 = static_cast<int>(f0);
        int q1 = static_cast<int>(f1);
        dst_packed[c * 32 + lane] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

template <typename IN_T, int D_CONST>
__device__ __forceinline__ void quantize_token_to_wht_int4_warp(
    const IN_T* __restrict__ tk,
    const IN_T* __restrict__ tv,
    const float* __restrict__ signs,
    uint8_t* __restrict__ dtk,
    uint8_t* __restrict__ dtv,
    float* __restrict__ out_sk,
    float* __restrict__ out_sv,
    int lane
) {
    quantize_vec_wht_int4_warp<IN_T, D_CONST>(tk, signs, dtk, out_sk, lane);
    quantize_vec_wht_int4_warp<IN_T, D_CONST>(tv, signs, dtv, out_sv, lane);
}

template <typename OUT_T, int D_CONST>
__device__ __forceinline__ void dequantize_vec_wht_int4_warp(
    const uint8_t* __restrict__ src_packed,
    float scale,
    const float* __restrict__ signs,
    OUT_T* __restrict__ dst,
    int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        uint8_t b = src_packed[c * 32 + lane];
        int q0 = static_cast<int>(b & 0xFu) - 8;
        int q1 = static_cast<int>((b >> 4) & 0xFu) - 8;
        v[2 * c]     = static_cast<float>(q0) * scale;
        v[2 * c + 1] = static_cast<float>(q1) * scale;
    }

    warp_wht_inplace<D_CONST>(v, lane);

    #pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 s = load_pair_f32<float>(signs + d0);
        dst[d0]     = from_f32<OUT_T>(v[2 * c] * s.x);
        dst[d0 + 1] = from_f32<OUT_T>(v[2 * c + 1] * s.y);
    }
}

template <typename OUT_T, int D_CONST>
__device__ __forceinline__ void dequantize_token_from_wht_int4_warp(
    const uint8_t* __restrict__ stk,
    const uint8_t* __restrict__ stv,
    float sk,
    float sv,
    const float* __restrict__ signs,
    OUT_T* __restrict__ dtk,
    OUT_T* __restrict__ dtv,
    int lane
) {
    dequantize_vec_wht_int4_warp<OUT_T, D_CONST>(stk, sk, signs, dtk, lane);
    dequantize_vec_wht_int4_warp<OUT_T, D_CONST>(stv, sv, signs, dtv, lane);
}

// ----------------------------------------------------------------------------
// 1. Bank-Conflict-Free Shrunk-Box Quest Scorer (Fast Path: D in {128, 256})
// ----------------------------------------------------------------------------
// Grid: ((M + 31) / 32, H_kv), Block: 256 (8 warps, 4 blocks/warp = 32 blocks/CTA)
// Supports Q_T in {__half, oasis_bf16, float}.
template <typename Q_T, int D_CONST>
__global__ OASIS_LAUNCH_BOUNDS(256, 4) void quest_score_int8_fast_kernel(
    const Q_T* __restrict__ q,              // [H_q, D]
    const int8_t* __restrict__ k_min,       // [H_kv, M, D]
    const int8_t* __restrict__ k_max,       // [H_kv, M, D]
    const float* __restrict__ k_min_scale,  // [H_kv, M]
    const float* __restrict__ k_max_scale,  // [H_kv, M]
    float* __restrict__ scores_out,         // [H_kv, M]
    int32_t H_q,
    int32_t H_kv,
    int32_t M,
    int32_t B,
    int32_t local_blocks,
    int32_t elig_start,
    int32_t elig_end,
    const int32_t* __restrict__ d_seq_len_ptr,
    float quest_alpha,
    int32_t gqa_reduce_mode,                // 0 = max, 1 = mean
    uint64_t retrieval_head_mask
) {
    constexpr int kNumWarps      = 8;
    constexpr int kBlocksPerWarp = 4;
    constexpr int kBlocksPerCta  = kNumWarps * kBlocksPerWarp;
    constexpr int kKW            = D_CONST / 32;  // 8 for D=256, 4 for D=128
    constexpr int kSmemHalf      = 2048;

    int32_t h = static_cast<int32_t>(blockIdx.y);
    int32_t tile_start = static_cast<int32_t>(blockIdx.x) * kBlocksPerCta;
    if (h >= H_kv || tile_start >= M) return;
    int32_t tile_end = tile_start + kBlocksPerCta;
    if (tile_end > M) tile_end = M;

    int tid = threadIdx.x;
    float* out_row = scores_out + static_cast<int64_t>(h) * M;
    if (!is_retrieval_head(retrieval_head_mask, h)) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = (sl > 0) ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }

    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    __shared__ __align__(16) float smem_q_hi[kSmemHalf];
    __shared__ __align__(16) float smem_q_lo[kSmemHalf];

    int32_t G = H_q / H_kv;
    float c_hi = 0.5f * (1.0f + quest_alpha);
    float c_lo = 0.5f * (1.0f - quest_alpha);
    const Q_T* q_base = q + static_cast<int64_t>(h) * G * D_CONST;

    int32_t q_elems = G * D_CONST;
    for (int32_t idx = tid; idx < q_elems; idx += 256) {
        int32_t g = idx / D_CONST;
        int32_t d = idx - g * D_CONST;
        int32_t l = d / kKW;
        int32_t k = d - l * kKW;
        float qf = to_f32(q_base[idx]);
        float qp = isnan(qf) ? qf : ((qf > 0.0f) ? qf : 0.0f);
        float qn = isnan(qf) ? qf : ((qf < 0.0f) ? qf : 0.0f);
        int32_t smem_idx = (g * kKW + k) * 32 + l;
        smem_q_hi[smem_idx] = c_hi * qp + c_lo * qn;
        smem_q_lo[smem_idx] = c_hi * qn + c_lo * qp;
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    const int8_t* kmin_base = k_min + static_cast<int64_t>(h) * M * D_CONST;
    const int8_t* kmax_base = k_max + static_cast<int64_t>(h) * M * D_CONST;
    const float* smin_base = k_min_scale + static_cast<int64_t>(h) * M;
    const float* smax_base = k_max_scale + static_cast<int64_t>(h) * M;
    float inv_g = 1.0f / static_cast<float>(G);

    #pragma unroll 1
    for (int it = 0; it < kBlocksPerWarp; ++it) {
        int32_t b = tile_start + it * kNumWarps + warp_id;
        if (b >= tile_end) continue;
        if (b < elig_start || b >= elig_end) {
            if (lane == 0) out_row[b] = -INFINITY;
            continue;
        }

        const int8_t* kmn = kmin_base + static_cast<int64_t>(b) * D_CONST;
        const int8_t* kmx = kmax_base + static_cast<int64_t>(b) * D_CONST;
        float s_min = smin_base[b];
        float s_max = smax_base[b];
        float fn[kKW];
        float fx[kKW];

        if constexpr (D_CONST == 256) {
            uint2 vn = reinterpret_cast<const uint2*>(kmn)[lane];
            uint2 vx = reinterpret_cast<const uint2*>(kmx)[lane];
            int8_t cn[8];
            int8_t cx[8];
            memcpy(cn, &vn, sizeof(cn));
            memcpy(cx, &vx, sizeof(cx));
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                fn[k] = static_cast<float>(cn[k]) * s_min;
                fx[k] = static_cast<float>(cx[k]) * s_max;
            }
        } else {
            uint32_t vn = reinterpret_cast<const uint32_t*>(kmn)[lane];
            uint32_t vx = reinterpret_cast<const uint32_t*>(kmx)[lane];
            int8_t cn[4];
            int8_t cx[4];
            memcpy(cn, &vn, sizeof(cn));
            memcpy(cx, &vx, sizeof(cx));
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                fn[k] = static_cast<float>(cn[k]) * s_min;
                fx[k] = static_cast<float>(cx[k]) * s_max;
            }
        }

        float best = (gqa_reduce_mode == 0) ? -INFINITY : 0.0f;
        for (int32_t g = 0; g < G; ++g) {
            float acc = 0.0f;
            int32_t base_s = g * kKW * 32 + lane;
            #pragma unroll
            for (int k = 0; k < kKW; ++k) {
                acc = fmaf(smem_q_hi[base_s + k * 32], fx[k], acc);
                acc = fmaf(smem_q_lo[base_s + k * 32], fn[k], acc);
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc += oasis_shfl_down_32(acc, offset);
            }
            if (lane == 0) {
                if (gqa_reduce_mode == 0) {
                    if (g == 0 || isnan(acc) || acc > best) best = acc;
                } else {
                    best += acc;
                }
            }
        }
        if (lane == 0) {
            out_row[b] = (gqa_reduce_mode == 0) ? best : (best * inv_g);
        }
    }
}

// ----------------------------------------------------------------------------
// 1b. General Fallback Shrunk-Box Quest Scorer (arbitrary D <= 2048, arbitrary G)
// ----------------------------------------------------------------------------
template <typename Q_T>
__global__ void quest_score_int8_general_kernel(
    const Q_T* __restrict__ q,              // [H_q, D]
    const int8_t* __restrict__ k_min,       // [H_kv, M, D]
    const int8_t* __restrict__ k_max,       // [H_kv, M, D]
    const float* __restrict__ k_min_scale,  // [H_kv, M]
    const float* __restrict__ k_max_scale,  // [H_kv, M]
    float* __restrict__ scores_out,         // [H_kv, M]
    int32_t H_q,
    int32_t H_kv,
    int32_t M,
    int32_t B,
    int32_t local_blocks,
    int32_t D,
    int32_t elig_start,
    int32_t elig_end,
    const int32_t* __restrict__ d_seq_len_ptr,
    float quest_alpha,
    int32_t gqa_reduce_mode,
    uint64_t retrieval_head_mask
) {
    constexpr int kNumWarps      = 8;
    constexpr int kBlocksPerWarp = 4;
    constexpr int kBlocksPerCta  = kNumWarps * kBlocksPerWarp;
    constexpr int kSmemHalf      = 2048;

    int32_t h = static_cast<int32_t>(blockIdx.y);
    int32_t tile_start = static_cast<int32_t>(blockIdx.x) * kBlocksPerCta;
    if (h >= H_kv || tile_start >= M) return;
    int32_t tile_end = tile_start + kBlocksPerCta;
    if (tile_end > M) tile_end = M;

    int tid = threadIdx.x;
    float* out_row = scores_out + static_cast<int64_t>(h) * M;
    if (!is_retrieval_head(retrieval_head_mask, h)) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = (sl > 0) ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }

    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    __shared__ __align__(16) float smem_q_hi[kSmemHalf];
    __shared__ __align__(16) float smem_q_lo[kSmemHalf];

    int32_t G = H_q / H_kv;
    int32_t g_chunk_max = kSmemHalf / D;
    if (g_chunk_max > 8) g_chunk_max = 8;
    if (g_chunk_max < 1) g_chunk_max = 1;

    float c_hi = 0.5f * (1.0f + quest_alpha);
    float c_lo = 0.5f * (1.0f - quest_alpha);
    int warp_id = tid >> 5;
    int lane = tid & 31;

    const int8_t* kmin_base = k_min + static_cast<int64_t>(h) * M * D;
    const int8_t* kmax_base = k_max + static_cast<int64_t>(h) * M * D;
    const float* smin_base = k_min_scale + static_cast<int64_t>(h) * M;
    const float* smax_base = k_max_scale + static_cast<int64_t>(h) * M;
    const Q_T* q_base = q + static_cast<int64_t>(h) * G * D;

    float out_val[kBlocksPerWarp];
    #pragma unroll
    for (int it = 0; it < kBlocksPerWarp; ++it) {
        out_val[it] = (gqa_reduce_mode == 0) ? -INFINITY : 0.0f;
    }

    for (int32_t g0 = 0; g0 < G; g0 += g_chunk_max) {
        int32_t g_cnt = G - g0;
        if (g_cnt > g_chunk_max) g_cnt = g_chunk_max;
        int32_t q_elems = g_cnt * D;
        for (int32_t idx = tid; idx < q_elems; idx += 256) {
            float qf = to_f32(q_base[static_cast<int64_t>(g0) * D + idx]);
            float qp = isnan(qf) ? qf : ((qf > 0.0f) ? qf : 0.0f);
            float qn = isnan(qf) ? qf : ((qf < 0.0f) ? qf : 0.0f);
            smem_q_hi[idx] = c_hi * qp + c_lo * qn;
            smem_q_lo[idx] = c_hi * qn + c_lo * qp;
        }
        __syncthreads();

        #pragma unroll
        for (int it = 0; it < kBlocksPerWarp; ++it) {
            int32_t b = tile_start + it * kNumWarps + warp_id;
            if (b >= elig_start && b < elig_end) {
                const int8_t* kmn = kmin_base + static_cast<int64_t>(b) * D;
                const int8_t* kmx = kmax_base + static_cast<int64_t>(b) * D;
                float s_min = smin_base[b];
                float s_max = smax_base[b];
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int32_t d = lane; d < D; d += 32) {
                    float fn = static_cast<float>(kmn[d]) * s_min;
                    float fx = static_cast<float>(kmx[d]) * s_max;
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        if (g < g_cnt) {
                            float a = acc[g];
                            a = fmaf(smem_q_hi[g * D + d], fx, a);
                            a = fmaf(smem_q_lo[g * D + d], fn, a);
                            acc[g] = a;
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (g < g_cnt) {
                        float val = acc[g];
                        #pragma unroll
                        for (int offset = 16; offset > 0; offset >>= 1) {
                            val += oasis_shfl_down_32(val, offset);
                        }
                        if (lane == 0) {
                            if (gqa_reduce_mode == 0) {
                                if ((g0 == 0 && g == 0) || isnan(val) || val > out_val[it]) {
                                    out_val[it] = val;
                                }
                            } else {
                                out_val[it] += val;
                            }
                        }
                    }
                }
            }
        }
        if (g0 + g_chunk_max < G) {
            __syncthreads();
        }
    }

    if (lane == 0) {
        float inv_g = 1.0f / static_cast<float>(G);
        #pragma unroll
        for (int it = 0; it < kBlocksPerWarp; ++it) {
            int32_t b = tile_start + it * kNumWarps + warp_id;
            if (b < tile_end) {
                if (b < elig_start || b >= elig_end) {
                    out_row[b] = -INFINITY;
                } else {
                    out_row[b] = (gqa_reduce_mode == 0) ? out_val[it] : (out_val[it] * inv_g);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 1c. Fused SphereIndex INT4 WHT Scorer (D in {64, 128, 192, 256, 320, 512})
//     In-register warp-shuffle query RWHT + (qn_rope, qn_nope) norms +
//     vectorized uint4/uint2/uint32_t INT4 sub-warp dot products +
//     beta * (qn_rope * r_rope + qn_nope * r_nope) + GQA MAX/MEAN reduction.
// ----------------------------------------------------------------------------
// Grid: ((M + 63) / 64, H_kv), Block: 256 (8 warps)
template <typename Q_T, int D_CONST, int MIN_BLOCKS = (D_CONST == 512 ? 2 : 4)>
__global__ OASIS_LAUNCH_BOUNDS(256, MIN_BLOCKS) void sphere_score_blocks_int4_kernel(
    const Q_T* __restrict__ q,          // [H_q, D]
    const uint8_t* __restrict__ packed, // [H_kv, M, D/2]
    const float* __restrict__ scale,    // [H_kv, M]
    const __half* __restrict__ radii,   // [H_kv, M, 2]
    const float* __restrict__ signs,    // [D]
    float* __restrict__ scores_out,     // [H_kv, M]
    int32_t H_q,
    int32_t H_kv,
    int32_t M,
    int32_t B,
    int32_t local_blocks,
    int32_t rope_dim,
    int32_t elig_start,
    int32_t elig_end,
    const int32_t* __restrict__ d_seq_len_ptr,
    float beta,
    int32_t gqa_reduce_mode,            // 0 = max, 1 = mean
    uint64_t retrieval_head_mask
) {
    constexpr int NUM_WARPS = 8;
    constexpr int C = D_CONST / 64;
    constexpr int SUBWARP = (D_CONST == 64 || D_CONST == 128) ? 4 : (D_CONST == 512 ? 16 : 8);
    constexpr int SUBWARPS_PER_WARP = 32 / SUBWARP;
    constexpr int SUBWARPS_PER_CTA = NUM_WARPS * SUBWARPS_PER_WARP;
    constexpr int BLOCKS_PER_CTA = 64;
    constexpr int ITERS_PER_SUBWARP = BLOCKS_PER_CTA / SUBWARPS_PER_CTA;  // 1, 2, or 4
    constexpr int ELEMS_PER_LANE = D_CONST / SUBWARP;  // 16, 32, 24, 32, 40, 32
    constexpr int Q_TILE =
        (D_CONST <= 128) ? 32 :
        (D_CONST <= 256) ? 16 :
        (D_CONST == 320) ? 12 :
                           8;

    const int32_t tile_start = static_cast<int32_t>(blockIdx.x) * BLOCKS_PER_CTA;
    const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
    if (h_kv >= H_kv || tile_start >= M) return;

    int32_t tile_end = tile_start + BLOCKS_PER_CTA;
    if (tile_end > M) tile_end = M;

    const int tid = threadIdx.x;
    float* __restrict__ out_row = scores_out + static_cast<int64_t>(h_kv) * M;

    if (!is_retrieval_head(retrieval_head_mask, h_kv)) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = (sl > 0) ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }

    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    __shared__ float smem_q[Q_TILE * D_CONST];
    __shared__ float smem_qn_rope[Q_TILE];
    __shared__ float smem_qn_nope[Q_TILE];

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int subwarp_id = tid / SUBWARP;
    const int gl = tid & (SUBWARP - 1);
    // CUDA participation mask of this lane's SUBWARP group. Sub-warps diverge on `b` in Stage 2,
    // so CUDA needs the partial mask; HIP ignores it (see oasis_shfl_xor_width).
    const unsigned int sub_mask =
        ((1u << SUBWARP) - 1u) << ((lane / SUBWARP) * SUBWARP);

    const int32_t G = H_q / H_kv;
    const float inv_g = 1.0f / static_cast<float>(G);
    const bool use_beta = (beta != 0.0f);

    const uint8_t* __restrict__ packed_base = packed + (static_cast<int64_t>(h_kv) * M) * (D_CONST / 2);
    const float* __restrict__ scale_base = scale + static_cast<int64_t>(h_kv) * M;
    const __half* __restrict__ radii_base = radii + (static_cast<int64_t>(h_kv) * M) * 2;

    float best[ITERS_PER_SUBWARP];
    #pragma unroll
    for (int it = 0; it < ITERS_PER_SUBWARP; ++it) {
        best[it] = (gqa_reduce_mode == 0) ? -INFINITY : 0.0f;
    }

    for (int32_t q0 = 0; q0 < G; q0 += Q_TILE) {
        int q_n = G - q0;
        if (q_n > Q_TILE) q_n = Q_TILE;

        // Stage 1: Warps transform q[q0 .. q0 + q_n) in registers and stage into transposed smem_q
        for (int ql = warp_id; ql < q_n; ql += NUM_WARPS) {
            int32_t g = q0 + ql;
            const Q_T* q_vec = q + static_cast<int64_t>(h_kv * G + g) * D_CONST;

            float v[2 * C];
            float sq_rope = 0.0f;
            float sq_nope = 0.0f;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 pq = load_pair_f32<Q_T>(q_vec + d0);
                if (use_beta) {
                    if (d0 < rope_dim) {
                        sq_rope = fmaf(pq.x, pq.x, sq_rope);
                    } else {
                        sq_nope = fmaf(pq.x, pq.x, sq_nope);
                    }
                    if (d0 + 1 < rope_dim) {
                        sq_rope = fmaf(pq.y, pq.y, sq_rope);
                    } else {
                        sq_nope = fmaf(pq.y, pq.y, sq_nope);
                    }
                }
                float2 ps = load_pair_f32<float>(signs + d0);
                v[2 * c]     = pq.x * ps.x;
                v[2 * c + 1] = pq.y * ps.y;
            }

            if (use_beta) {
                sq_rope = warp_sum_f32(sq_rope);
                sq_nope = warp_sum_f32(sq_nope);
                if (lane == 0) {
                    smem_qn_rope[ql] = sqrtf(sq_rope);
                    smem_qn_nope[ql] = sqrtf(sq_nope);
                }
            }

            warp_wht_inplace<D_CONST>(v, lane);

            float* sq_dst = smem_q + ql * D_CONST;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int d = d0 + r;
                    int dst_gl;
                    int dst_k;
                    if constexpr (D_CONST == 64) {
                        dst_gl = d >> 4;
                        dst_k = d & 15;
                    } else if constexpr (D_CONST == 128 || D_CONST == 256 || D_CONST == 512) {
                        dst_gl = d >> 5;
                        dst_k = d & 31;
                    } else {
                        dst_gl = (d >> 3) & 7;
                        dst_k = ((d >> 6) << 3) | (d & 7);
                    }
                    sq_dst[dst_k * SUBWARP + dst_gl] = v[2 * c + r];
                }
            }
        }
        __syncthreads();

        // Stage 2: Score each sub-warp's blocks against ql in [0, q_n)
        #pragma unroll
        for (int it = 0; it < ITERS_PER_SUBWARP; ++it) {
            int32_t b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
            if (b >= tile_end) continue;
            if (b < elig_start || b >= elig_end) {
                if (q0 == 0 && gl == 0) {
                    out_row[b] = -INFINITY;
                }
                continue;
            }

            const uint8_t* p_blk = packed_base + static_cast<int64_t>(b) * (D_CONST / 2);
            float kv[ELEMS_PER_LANE];

            if constexpr (D_CONST == 64) {
                const uint8_t* p = p_blk + gl * 8;
                uint2 raw;
                if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
                    raw = *reinterpret_cast<const uint2*>(p);
                } else {
                    memcpy(&raw, p, sizeof(raw));
                }
                unpack_u32_to_8f(raw.x, kv + 0);
                unpack_u32_to_8f(raw.y, kv + 8);
            } else if constexpr (D_CONST == 128 || D_CONST == 256 || D_CONST == 512) {
                const uint8_t* p = p_blk + gl * 16;
                uint4 raw;
                if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
                    raw = *reinterpret_cast<const uint4*>(p);
                } else {
                    memcpy(&raw, p, sizeof(raw));
                }
                unpack_u32_to_8f(raw.x, kv + 0);
                unpack_u32_to_8f(raw.y, kv + 8);
                unpack_u32_to_8f(raw.z, kv + 16);
                unpack_u32_to_8f(raw.w, kv + 24);
            } else {
                #pragma unroll
                for (int u = 0; u < C; ++u) {
                    const uint8_t* p = p_blk + (u * 8 + gl) * 4;
                    uint32_t w;
                    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
                        w = *reinterpret_cast<const uint32_t*>(p);
                    } else {
                        memcpy(&w, p, sizeof(w));
                    }
                    unpack_u32_to_8f(w, kv + u * 8);
                }
            }

            float sc = 0.0f;
            float r_rope = 0.0f;
            float r_nope = 0.0f;
            if (gl == 0) {
                sc = scale_base[b];
                if (use_beta) {
                    const __half* rp = radii_base + static_cast<int64_t>(b) * 2;
                    if ((reinterpret_cast<uintptr_t>(rp) & 3u) == 0u) {
                        float2 r2 = __half22float2(*reinterpret_cast<const __half2*>(rp));
                        r_rope = r2.x;
                        r_nope = r2.y;
                    } else {
                        r_rope = __half2float(rp[0]);
                        r_nope = __half2float(rp[1]);
                    }
                }
            }

            float cur_best = best[it];
            for (int ql = 0; ql < q_n; ++ql) {
                const float* sq_ptr = smem_q + ql * D_CONST + gl;
                float acc = 0.0f;
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_LANE; ++k) {
                    acc = fmaf(sq_ptr[k * SUBWARP], kv[k], acc);
                }
                #pragma unroll
                // xor tree: lane gl == 0 sums in exactly the same order as the previous
                // __shfl_down_sync tree ((a0 + a_{w/2}) + ...), so the score is bit-identical.
                for (int offset = SUBWARP >> 1; offset > 0; offset >>= 1) {
                    acc += oasis_shfl_xor_width(acc, offset, SUBWARP, sub_mask);
                }
                if (gl == 0) {
                    float score = acc * sc;
                    if (use_beta) {
                        score = fmaf(
                            beta,
                            fmaf(smem_qn_rope[ql], r_rope, smem_qn_nope[ql] * r_nope),
                            score
                        );
                    }
                    if (gqa_reduce_mode == 0) {
                        if ((q0 == 0 && ql == 0) || isnan(score) || score > cur_best) {
                            cur_best = score;
                        }
                    } else {
                        cur_best += score;
                    }
                }
            }
            best[it] = cur_best;
        }

        if (q0 + Q_TILE < G) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int it = 0; it < ITERS_PER_SUBWARP; ++it) {
        int32_t b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
        if (b < tile_end && b >= elig_start && b < elig_end && gl == 0) {
            out_row[b] = (gqa_reduce_mode == 0) ? best[it] : (best[it] * inv_g);
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Fused 1-Launch Radix Top-K + Bitonic Sort + SMEM-Staged Delta Select &
//    Capped LRS Eviction + In-Place Page-Table Rebind (ZERO external libs!)
// ----------------------------------------------------------------------------
// Grid: (H_kv), Block: 256 (8 warps)
// Static shared memory: ~33 KB (fits all SM architectures with headroom).
__device__ __forceinline__ bool lrs_victim_better(
    int32_t a_rel, int32_t a_empty, int64_t a_lrs,
    int32_t b_rel, int32_t b_empty, int64_t b_lrs
) {
    if (a_rel < 0) return false;
    if (b_rel < 0) return true;
    if (a_empty != b_empty) return a_empty > b_empty;
    if (a_empty) return a_rel < b_rel;
    if (a_lrs != b_lrs) return a_lrs < b_lrs;
    return a_rel < b_rel;
}

__global__ void topk_delta_select_evict_rebind_kernel(
    const float* __restrict__ scores,          // [H_kv, M]
    int32_t* __restrict__ gpu_to_cpu,          // [H_kv, W] updated in place
    int32_t* __restrict__ cpu_to_gpu,          // [H_kv, M] updated in place
    int64_t* __restrict__ last_selected_step,  // [H_kv, W] updated in place
    int32_t* __restrict__ src_cpu_blocks,      // [H_kv, C] output
    int32_t* __restrict__ dst_gpu_slots,       // [H_kv, C] output
    uint8_t* __restrict__ admit_valid,         // [H_kv, C] output
    int32_t* __restrict__ topk_out,            // optional [H_kv, K] output (may be nullptr)
    uint64_t* __restrict__ admitted_counter,   // optional [1] atomic counter
    int32_t H_kv,
    int32_t M,
    int32_t W,
    int32_t B,
    int32_t local_blocks,
    int32_t sink,
    int32_t lstart,
    int32_t elig_start,
    int32_t elig_end,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr,
    int32_t C,
    int64_t step,
    uint64_t retrieval_head_mask,
    bool successor_cofetch = false
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = (sl > 0) ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }
    if (d_step_ptr != nullptr) {
        step = *d_step_ptr;
    }

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int32_t s_cnt = lstart - sink;

    // Zero outputs
    for (int32_t j = tid; j < C; j += 256) {
        src_cpu_blocks[h * C + j] = -1;
        dst_gpu_slots[h * C + j] = -1;
        admit_valid[h * C + j] = 0;
    }
    if (topk_out != nullptr) {
        for (int32_t j = tid; j < s_cnt; j += 256) {
            topk_out[h * s_cnt + j] = -1;
        }
    }

    // 2-group local-only head skip: retain only sink + recent local ring, zero host gather/eviction
    if (!is_retrieval_head(retrieval_head_mask, h)) return;

    int32_t n_elig = elig_end - elig_start;
    if (n_elig <= 0 || s_cnt <= 0) return;

    int32_t K_req = (s_cnt < n_elig) ? s_cnt : n_elig;
    if (K_req > kMaxSparseSlots) K_req = kMaxSparseSlots;

    // Union s_top_u (live during radix/sort) with s_sparse_g2c (live during eviction)
    // to keep total static shared memory <= 43 KB while staging all sparse metadata in SMEM.
    union SharedStage {
        uint32_t top_u[kMaxSparseSlots];
        int32_t  sparse_g2c[kMaxSparseSlots];
    };
    __shared__ SharedStage s_stage;
    __shared__ int32_t  s_top_blk[kMaxSparseSlots];
    __shared__ int32_t  s_top_slot[kMaxSparseSlots];
    __shared__ int64_t  s_sparse_lrs[kMaxSparseSlots];
    __shared__ uint32_t s_prot[64];
    __shared__ int32_t  s_misses[kMaxTransferCap];
    __shared__ int32_t  s_n_miss;
    __shared__ int32_t  s_best_rel;
    __shared__ int32_t  s_red_rel[8];
    __shared__ int32_t  s_red_empty[8];
    __shared__ int64_t  s_red_lrs[8];
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t  s_warp_gt[8];
    __shared__ int32_t  s_warp_eq[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ uint32_t s_remaining;
    __shared__ uint32_t s_n_greater;
    __shared__ uint32_t s_total_valid;
    __shared__ int32_t  s_gt_offset;
    __shared__ int32_t  s_eq_offset;
    __shared__ int32_t  s_chunk_gt_base;
    __shared__ int32_t  s_chunk_eq_base;

    const float* score_row = scores + static_cast<int64_t>(h) * M;

    // Pass 0 (bits 24..31) + total valid (non-NaN, != -INFINITY) count
    s_hist[tid] = 0u;
    __syncthreads();
    for (int32_t b = elig_start + tid; b < elig_end; b += 256) {
        float sc = read_effective_quest_score(score_row, b, elig_start, successor_cofetch);
        if (is_valid_quest_score(sc)) {
            uint32_t u = float_to_ordered_u32(sc);
            atomicAdd(&s_hist[u >> 24], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t tot = 0u;
        for (int bin = 255; bin >= 0; --bin) {
            tot += s_hist[bin];
        }
        s_total_valid = tot;
        s_prefix = 0u;
        s_mask = 0u;
        s_n_greater = 0u;
        s_remaining = static_cast<uint32_t>(K_req);
        if (tot > static_cast<uint32_t>(K_req)) {
            uint32_t acc = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t cnt = s_hist[bin];
                if (acc + cnt >= static_cast<uint32_t>(K_req)) {
                    s_n_greater = acc;
                    s_remaining = static_cast<uint32_t>(K_req) - acc;
                    s_prefix = static_cast<uint32_t>(bin) << 24;
                    s_mask = 0xff000000u;
                    break;
                }
                acc += cnt;
            }
        }
    }
    __syncthreads();

    uint32_t total_valid = s_total_valid;
    if (total_valid == 0u) return;

    int32_t K_eff = 0;
    if (total_valid <= static_cast<uint32_t>(K_req)) {
        // Collect all valid elements directly in ascending block order
        K_eff = static_cast<int32_t>(total_valid);
        if (tid == 0) s_gt_offset = 0;
        __syncthreads();

        for (int32_t base = elig_start; base < elig_end; base += 256) {
            int32_t b = base + tid;
            bool valid = false;
            uint32_t u = 0u;
            if (b < elig_end) {
                float sc = read_effective_quest_score(score_row, b, elig_start, successor_cofetch);
                if (is_valid_quest_score(sc)) {
                    valid = true;
                    u = float_to_ordered_u32(sc);
                }
            }
            uint32_t wmask = oasis_ballot_32(valid);
            uint32_t lane_mask = (1u << lane) - 1u;
            int32_t intra = __popc(wmask & lane_mask);
            if (lane == 0) s_warp_gt[warp_id] = __popc(wmask);
            __syncthreads();
            if (tid == 0) {
                int32_t sum = 0;
                for (int w = 0; w < 8; ++w) {
                    int32_t c = s_warp_gt[w];
                    s_warp_gt[w] = sum;
                    sum += c;
                }
                s_chunk_gt_base = s_gt_offset;
                s_gt_offset += sum;
            }
            __syncthreads();
            if (valid) {
                int32_t dst = s_chunk_gt_base + s_warp_gt[warp_id] + intra;
                if (dst < K_eff) {
                    s_stage.top_u[dst] = u;
                    s_top_blk[dst] = b;
                }
            }
            __syncthreads();
        }
    } else {
        // Passes 1, 2, 3 (bits 16..23, 8..15, 0..7)
        K_eff = K_req;
        #pragma unroll
        for (int pass = 1; pass < 4; ++pass) {
            int shift = 24 - pass * 8;
            s_hist[tid] = 0u;
            __syncthreads();
            uint32_t cur_mask = s_mask;
            uint32_t cur_prefix = s_prefix;
            for (int32_t b = elig_start + tid; b < elig_end; b += 256) {
                float sc = read_effective_quest_score(score_row, b, elig_start, successor_cofetch);
                if (is_valid_quest_score(sc)) {
                    uint32_t u = float_to_ordered_u32(sc);
                    if ((u & cur_mask) == cur_prefix) {
                        atomicAdd(&s_hist[(u >> shift) & 0xffu], 1u);
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
                uint32_t rem = s_remaining;
                for (int bin = 255; bin >= 0; --bin) {
                    uint32_t cnt = s_hist[bin];
                    if (acc + cnt >= rem) {
                        s_n_greater += acc;
                        s_remaining = rem - acc;
                        s_prefix |= (static_cast<uint32_t>(bin) << shift);
                        s_mask |= (0xffu << shift);
                        break;
                    }
                    acc += cnt;
                }
            }
            __syncthreads();
        }

        uint32_t thresh_u = s_prefix;
        int32_t n_gt = static_cast<int32_t>(s_n_greater);
        int32_t n_eq_need = K_eff - n_gt;

        if (tid == 0) {
            s_gt_offset = 0;
            s_eq_offset = 0;
        }
        __syncthreads();

        for (int32_t base = elig_start; base < elig_end; base += 256) {
            int32_t b = base + tid;
            bool is_gt = false;
            bool is_eq = false;
            uint32_t u = 0u;
            if (b < elig_end) {
                float sc = read_effective_quest_score(score_row, b, elig_start, successor_cofetch);
                if (is_valid_quest_score(sc)) {
                    u = float_to_ordered_u32(sc);
                    is_gt = (u > thresh_u);
                    is_eq = (u == thresh_u);
                }
            }
            uint32_t m_gt = oasis_ballot_32(is_gt);
            uint32_t m_eq = oasis_ballot_32(is_eq);
            uint32_t lane_mask = (1u << lane) - 1u;
            int32_t intra_gt = __popc(m_gt & lane_mask);
            int32_t intra_eq = __popc(m_eq & lane_mask);
            if (lane == 0) {
                s_warp_gt[warp_id] = __popc(m_gt);
                s_warp_eq[warp_id] = __popc(m_eq);
            }
            __syncthreads();
            if (tid == 0) {
                int32_t sum_gt = 0;
                int32_t sum_eq = 0;
                for (int w = 0; w < 8; ++w) {
                    int32_t cg = s_warp_gt[w];
                    int32_t ce = s_warp_eq[w];
                    s_warp_gt[w] = sum_gt;
                    s_warp_eq[w] = sum_eq;
                    sum_gt += cg;
                    sum_eq += ce;
                }
                s_chunk_gt_base = s_gt_offset;
                s_gt_offset += sum_gt;
                s_chunk_eq_base = s_eq_offset;
                s_eq_offset += sum_eq;
            }
            __syncthreads();
            if (is_gt) {
                int32_t dst = s_chunk_gt_base + s_warp_gt[warp_id] + intra_gt;
                if (dst < n_gt) {
                    s_stage.top_u[dst] = u;
                    s_top_blk[dst] = b;
                }
            }
            if (is_eq) {
                int32_t eq_idx = s_chunk_eq_base + s_warp_eq[warp_id] + intra_eq;
                if (eq_idx < n_eq_need) {
                    int32_t dst = n_gt + eq_idx;
                    s_stage.top_u[dst] = u;
                    s_top_blk[dst] = b;
                }
            }
            __syncthreads();
        }
    }

    // Parallel Bitonic Sort of s_stage.top_u / s_top_blk [0..P-1]
    // Order: descending score (u), tie-break ascending block index (blk).
    int32_t P = 1;
    while (P < K_eff) P <<= 1;
    for (int32_t i = K_eff + tid; i < P; i += 256) {
        s_stage.top_u[i] = 0u;
        s_top_blk[i] = -1;
    }
    __syncthreads();

    for (int32_t k = 2; k <= P; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            for (int32_t idx = tid; idx < P; idx += 256) {
                int32_t ixj = idx ^ j;
                if (ixj > idx) {
                    bool asc_dir = ((idx & k) == 0);
                    uint32_t ua = s_stage.top_u[idx];
                    int32_t  ba = s_top_blk[idx];
                    uint32_t ub = s_stage.top_u[ixj];
                    int32_t  bb = s_top_blk[ixj];
                    bool should_swap = asc_dir
                        ? topk_comes_before(ub, bb, ua, ba)
                        : topk_comes_before(ua, ba, ub, bb);
                    if (should_swap) {
                        s_stage.top_u[idx] = ub;
                        s_top_blk[idx] = bb;
                        s_stage.top_u[ixj] = ua;
                        s_top_blk[ixj] = ba;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (topk_out != nullptr) {
        for (int32_t i = tid; i < K_eff; i += 256) {
            topk_out[h * s_cnt + i] = s_top_blk[i];
        }
    }

    // Ensure all threads finished reading s_stage.top_u before reusing union as s_stage.sparse_g2c
    __syncthreads();

    // Stage sparse-region gpu_to_cpu and last_selected_step in shared memory (coalesced 256-thread load)
    int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
    int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
    int64_t* lrs_row = last_selected_step + static_cast<int64_t>(h) * W;

    for (int32_t rel = tid; rel < s_cnt; rel += 256) {
        s_stage.sparse_g2c[rel] = g2c[sink + rel];
        s_sparse_lrs[rel] = lrs_row[sink + rel];
    }
    __syncthreads();

    // Parallel Delta Selection + Capped LRS Eviction + In-Place Page-Table Rebind
    // Preserves exact sequential tie-breaking while eliminating single-thread DRAM & SMEM bottlenecks.
    int n_words = (s_cnt + 31) >> 5;
    if (n_words > 64) n_words = 64;
    if (tid < n_words) {
        s_prot[tid] = 0u;
    }
    __syncthreads();

    // 1) Parallel c2g lookup across all 256 threads + parallel hit protection & LRS refresh.
    //    Distinct s_top_blk[i] values map to distinct resident slots, so s_sparse_lrs[rel] writes
    //    are disjoint and atomicOr on s_prot is race-free.
    for (int32_t i = tid; i < K_eff; i += 256) {
        int32_t blk = s_top_blk[i];
        int32_t slot = (blk >= 0 && blk < M) ? c2g[blk] : INT32_MIN;
        s_top_slot[i] = slot;
        if (slot >= sink && slot < lstart) {
            int32_t rel = slot - sink;
            if (rel < kMaxSparseSlots) {
                atomicOr(&s_prot[rel >> 5], 1u << (rel & 31));
                s_sparse_lrs[rel] = step;
            }
        }
    }
    __syncthreads();

    // Gather up to max_c misses in exact descending Top-K order from SMEM (no global loads)
    if (tid == 0) {
        int32_t max_c = (C < kMaxTransferCap) ? C : kMaxTransferCap;
        int32_t n_miss = 0;
        for (int32_t i = 0; i < K_eff && n_miss < max_c; ++i) {
            int32_t slot = s_top_slot[i];
            if (slot < 0 && slot != INT32_MIN) {
                s_misses[n_miss++] = s_top_blk[i];
            }
        }
        s_n_miss = n_miss;
    }
    __syncthreads();

    // 2) For each miss, run a 256-thread parallel argmin over unprotected sparse slots in SMEM:
    //    empty slots beat occupied (tie-break: smallest rel); occupied tie-break: oldest LRS, then smallest rel.
    const int32_t n_miss_total = s_n_miss;
    uint64_t admitted_local = 0u;
    for (int32_t j = 0; j < n_miss_total; ++j) {
        int32_t my_rel = -1;
        int32_t my_empty = 0;
        int64_t my_lrs = (1LL << 62);

        for (int32_t rel = tid; rel < s_cnt; rel += 256) {
            if (rel < kMaxSparseSlots && (s_prot[rel >> 5] & (1u << (rel & 31)))) continue;
            int32_t cur_cpu = s_stage.sparse_g2c[rel];
            int32_t cand_empty = (cur_cpu < 0) ? 1 : 0;
            int64_t cand_lrs = cand_empty ? 0LL : s_sparse_lrs[rel];
            if (lrs_victim_better(rel, cand_empty, cand_lrs, my_rel, my_empty, my_lrs)) {
                my_rel = rel;
                my_empty = cand_empty;
                my_lrs = cand_lrs;
            }
        }

        // Intra-warp reduction
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            int32_t o_rel = oasis_shfl_down_32(my_rel, offset);
            int32_t o_empty = oasis_shfl_down_32(my_empty, offset);
            int64_t o_lrs = static_cast<int64_t>(
                oasis_shfl_down_32(static_cast<long long>(my_lrs), offset)
            );
            if (lrs_victim_better(o_rel, o_empty, o_lrs, my_rel, my_empty, my_lrs)) {
                my_rel = o_rel;
                my_empty = o_empty;
                my_lrs = o_lrs;
            }
        }

        if (lane == 0) {
            s_red_rel[warp_id] = my_rel;
            s_red_empty[warp_id] = my_empty;
            s_red_lrs[warp_id] = my_lrs;
        }
        __syncthreads();

        if (tid == 0) {
            int32_t best_rel = -1;
            int32_t best_empty = 0;
            int64_t best_lrs = (1LL << 62);
            for (int w = 0; w < 8; ++w) {
                if (lrs_victim_better(s_red_rel[w], s_red_empty[w], s_red_lrs[w],
                                      best_rel, best_empty, best_lrs)) {
                    best_rel = s_red_rel[w];
                    best_empty = s_red_empty[w];
                    best_lrs = s_red_lrs[w];
                }
            }
            s_best_rel = best_rel;
            if (best_rel >= 0) {
                int32_t best_slot = sink + best_rel;
                if (best_rel < kMaxSparseSlots) {
                    s_prot[best_rel >> 5] |= (1u << (best_rel & 31));
                }
                int32_t old_cpu = s_stage.sparse_g2c[best_rel];
                if (old_cpu >= 0 && old_cpu < M) {
                    c2g[old_cpu] = -1;
                }
                int32_t new_cpu = s_misses[j];
                s_stage.sparse_g2c[best_rel] = new_cpu;
                c2g[new_cpu] = best_slot;
                s_sparse_lrs[best_rel] = step;

                src_cpu_blocks[h * C + j] = new_cpu;
                dst_gpu_slots[h * C + j] = best_slot;
                admit_valid[h * C + j] = 1;
                admitted_local++;
            }
        }
        __syncthreads();
        if (s_best_rel < 0) break;
    }

    if (tid == 0 && admitted_local > 0u && admitted_counter != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(admitted_counter),
                  static_cast<unsigned long long>(admitted_local));
    }
    __syncthreads();

    // Coalesced write-back of updated sparse gpu_to_cpu and last_selected_step to global memory
    for (int32_t rel = tid; rel < s_cnt; rel += 256) {
        g2c[sink + rel] = s_stage.sparse_g2c[rel];
        lrs_row[sink + rel] = s_sparse_lrs[rel];
    }
}

// ----------------------------------------------------------------------------
// 3. Zero-Copy UVA Pinned Host INT8 -> GPU Hot Slab Gather (HND & NHD unified)
// ----------------------------------------------------------------------------
// Grid: (H_kv * C), Block: 256
template <typename F>
__global__ void uva_gather_hot_slab_int8_kernel(
    const int8_t* __restrict__ cpu_k,          // [H_kv, M, B, D] UVA device ptr
    const int8_t* __restrict__ cpu_v,          // [H_kv, M, B, D] UVA device ptr
    const float* __restrict__ cpu_k_scale,     // [H_kv, M, B] UVA device ptr
    const float* __restrict__ cpu_v_scale,     // [H_kv, M, B] UVA device ptr
    F* __restrict__ hot_k,                     // HND [H_kv, W, B, D] or NHD [W, B, H_kv, D]
    F* __restrict__ hot_v,
    const int32_t* __restrict__ src_cpu_blocks, // [H_kv, C]
    const int32_t* __restrict__ dst_gpu_slots,  // [H_kv, C]
    const uint8_t* __restrict__ admit_valid,    // [H_kv, C]
    int32_t H_kv,
    int32_t C,
    int32_t M,
    int32_t W,
    int32_t B,
    int32_t D,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !admit_valid[task]) return;

    int32_t h = task / C;
    int32_t src_b = src_cpu_blocks[task];
    int32_t dst_s = dst_gpu_slots[task];
    if (h >= H_kv || src_b < 0 || src_b >= M || dst_s < 0 || dst_s >= W) return;

    int64_t block_elems = static_cast<int64_t>(B) * D;
    int64_t src_blk_idx = static_cast<int64_t>(h) * M + src_b;
    const int8_t* src_k = cpu_k + src_blk_idx * block_elems;
    const int8_t* src_v = cpu_v + src_blk_idx * block_elems;
    const float* sk_ptr = cpu_k_scale + src_blk_idx * B;
    const float* sv_ptr = cpu_v_scale + src_blk_idx * B;

    int64_t dst_base = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(dst_s) * hot_slot_stride;
    F* dst_k_base = hot_k + dst_base;
    F* dst_v_base = hot_v + dst_base;

    // Coalesced 32-bit (4x int8) PCIe reads when D % 4 == 0 and aligned
    if ((D & 3) == 0 &&
        (((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v)) & 3u) == 0u)) {
        int64_t vecs = block_elems >> 2;
        const uint32_t* sk4 = reinterpret_cast<const uint32_t*>(src_k);
        const uint32_t* sv4 = reinterpret_cast<const uint32_t*>(src_v);
        for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
            int64_t base = v << 2;
            int64_t tok = base / D;
            int64_t d0 = base - tok * D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];

            uint32_t pk = sk4[v];
            uint32_t pv = sv4[v];
            int8_t ck[4];
            int8_t cv[4];
            memcpy(ck, &pk, sizeof(ck));
            memcpy(cv, &pv, sizeof(cv));

            int64_t dst_off = tok * hot_tok_stride + d0;
            dst_k_base[dst_off + 0] = from_f32<F>(static_cast<float>(ck[0]) * ks);
            dst_k_base[dst_off + 1] = from_f32<F>(static_cast<float>(ck[1]) * ks);
            dst_k_base[dst_off + 2] = from_f32<F>(static_cast<float>(ck[2]) * ks);
            dst_k_base[dst_off + 3] = from_f32<F>(static_cast<float>(ck[3]) * ks);

            dst_v_base[dst_off + 0] = from_f32<F>(static_cast<float>(cv[0]) * vs);
            dst_v_base[dst_off + 1] = from_f32<F>(static_cast<float>(cv[1]) * vs);
            dst_v_base[dst_off + 2] = from_f32<F>(static_cast<float>(cv[2]) * vs);
            dst_v_base[dst_off + 3] = from_f32<F>(static_cast<float>(cv[3]) * vs);
        }
    } else {
        for (int64_t idx = threadIdx.x; idx < block_elems; idx += blockDim.x) {
            int64_t tok = idx / D;
            int64_t d = idx - tok * D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];
            int64_t dst_off = tok * hot_tok_stride + d;
            dst_k_base[dst_off] = from_f32<F>(static_cast<float>(src_k[idx]) * ks);
            dst_v_base[dst_off] = from_f32<F>(static_cast<float>(src_v[idx]) * vs);
        }
    }
}

// Non-UVA fallback: dequantize packed GPU-staged INT8 blocks -> hot slab (bit-identical to UVA gather)
// Grid: (n_valid), Block: 256
template <typename F>
__global__ void staged_gather_hot_slab_int8_kernel(
    const int8_t* __restrict__ stage_k,        // [n_valid, B * D] GPU staging
    const int8_t* __restrict__ stage_v,        // [n_valid, B * D] GPU staging
    const float* __restrict__ stage_k_scale,   // [n_valid, B] GPU staging
    const float* __restrict__ stage_v_scale,   // [n_valid, B] GPU staging
    const int32_t* __restrict__ task_h,        // [n_valid]
    const int32_t* __restrict__ task_dst_slot, // [n_valid]
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int32_t n_valid,
    int32_t H_kv,
    int32_t W,
    int32_t B,
    int32_t D,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;

    int32_t h = task_h[task];
    int32_t dst_s = task_dst_slot[task];
    if (h < 0 || h >= H_kv || dst_s < 0 || dst_s >= W) return;

    int64_t block_elems = static_cast<int64_t>(B) * D;
    const int8_t* src_k = stage_k + static_cast<int64_t>(task) * block_elems;
    const int8_t* src_v = stage_v + static_cast<int64_t>(task) * block_elems;
    const float* sk_ptr = stage_k_scale + static_cast<int64_t>(task) * B;
    const float* sv_ptr = stage_v_scale + static_cast<int64_t>(task) * B;

    int64_t dst_base = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(dst_s) * hot_slot_stride;
    F* dst_k_base = hot_k + dst_base;
    F* dst_v_base = hot_v + dst_base;

    if ((D & 3) == 0 &&
        (((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v)) & 3u) == 0u)) {
        int64_t vecs = block_elems >> 2;
        const uint32_t* sk4 = reinterpret_cast<const uint32_t*>(src_k);
        const uint32_t* sv4 = reinterpret_cast<const uint32_t*>(src_v);
        for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
            int64_t base = v << 2;
            int64_t tok = base / D;
            int64_t d0 = base - tok * D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];

            uint32_t pk = sk4[v];
            uint32_t pv = sv4[v];
            int8_t ck[4];
            int8_t cv[4];
            memcpy(ck, &pk, sizeof(ck));
            memcpy(cv, &pv, sizeof(cv));

            int64_t dst_off = tok * hot_tok_stride + d0;
            dst_k_base[dst_off + 0] = from_f32<F>(static_cast<float>(ck[0]) * ks);
            dst_k_base[dst_off + 1] = from_f32<F>(static_cast<float>(ck[1]) * ks);
            dst_k_base[dst_off + 2] = from_f32<F>(static_cast<float>(ck[2]) * ks);
            dst_k_base[dst_off + 3] = from_f32<F>(static_cast<float>(ck[3]) * ks);

            dst_v_base[dst_off + 0] = from_f32<F>(static_cast<float>(cv[0]) * vs);
            dst_v_base[dst_off + 1] = from_f32<F>(static_cast<float>(cv[1]) * vs);
            dst_v_base[dst_off + 2] = from_f32<F>(static_cast<float>(cv[2]) * vs);
            dst_v_base[dst_off + 3] = from_f32<F>(static_cast<float>(cv[3]) * vs);
        }
    } else {
        for (int64_t idx = threadIdx.x; idx < block_elems; idx += blockDim.x) {
            int64_t tok = idx / D;
            int64_t d = idx - tok * D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];
            int64_t dst_off = tok * hot_tok_stride + d;
            dst_k_base[dst_off] = from_f32<F>(static_cast<float>(src_k[idx]) * ks);
            dst_v_base[dst_off] = from_f32<F>(static_cast<float>(src_v[idx]) * vs);
        }
    }
}

// ----------------------------------------------------------------------------
// 3b. Zero-Copy UVA & Staged Pinned Host WHT-INT4 -> GPU Hot Slab Gather
// ----------------------------------------------------------------------------
// Grid: (H_kv * C), Block: 256 (8 warps)
template <typename F, int D_CONST>
__global__ void uva_gather_hot_slab_wht_int4_kernel(
    const int8_t* __restrict__ cpu_k,          // [H_kv, M, B, D_CONST/2] UVA device ptr
    const int8_t* __restrict__ cpu_v,          // [H_kv, M, B, D_CONST/2] UVA device ptr
    const float* __restrict__ cpu_k_scale,     // [H_kv, M, B] UVA device ptr
    const float* __restrict__ cpu_v_scale,     // [H_kv, M, B] UVA device ptr
    const float* __restrict__ wht_signs,       // [D_CONST]
    F* __restrict__ hot_k,                     // HND [H_kv, W, B, D] or NHD [W, B, H_kv, D]
    F* __restrict__ hot_v,
    const int32_t* __restrict__ src_cpu_blocks, // [H_kv, C]
    const int32_t* __restrict__ dst_gpu_slots,  // [H_kv, C]
    const uint8_t* __restrict__ admit_valid,    // [H_kv, C]
    int32_t H_kv,
    int32_t C,
    int32_t M,
    int32_t W,
    int32_t B,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !admit_valid[task]) return;

    int32_t h = task / C;
    int32_t src_b = src_cpu_blocks[task];
    int32_t dst_s = dst_gpu_slots[task];
    if (h >= H_kv || src_b < 0 || src_b >= M || dst_s < 0 || dst_s >= W) return;

    constexpr int32_t D_HALF = D_CONST / 2;
    int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
    int64_t src_blk_idx = static_cast<int64_t>(h) * M + src_b;
    const uint8_t* src_k = reinterpret_cast<const uint8_t*>(cpu_k) + src_blk_idx * block_bytes;
    const uint8_t* src_v = reinterpret_cast<const uint8_t*>(cpu_v) + src_blk_idx * block_bytes;
    const float* sk_ptr = cpu_k_scale + src_blk_idx * B;
    const float* sv_ptr = cpu_v_scale + src_blk_idx * B;

    int64_t dst_base = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(dst_s) * hot_slot_stride;
    F* dst_k_base = hot_k + dst_base;
    F* dst_v_base = hot_v + dst_base;

    int warp_id = static_cast<int>(threadIdx.x) >> 5;
    int lane = static_cast<int>(threadIdx.x) & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_from_wht_int4_warp<F, D_CONST>(
            src_k + static_cast<int64_t>(tok) * D_HALF,
            src_v + static_cast<int64_t>(tok) * D_HALF,
            sk_ptr[tok],
            sv_ptr[tok],
            wht_signs,
            dst_k_base + static_cast<int64_t>(tok) * hot_tok_stride,
            dst_v_base + static_cast<int64_t>(tok) * hot_tok_stride,
            lane
        );
    }
}

// Non-UVA fallback: dequantize GPU-staged WHT-INT4 blocks -> hot slab
// Grid: (n_valid), Block: 256 (8 warps)
template <typename F, int D_CONST>
__global__ void staged_gather_hot_slab_wht_int4_kernel(
    const int8_t* __restrict__ stage_k,        // [n_valid, B * D_CONST/2]
    const int8_t* __restrict__ stage_v,        // [n_valid, B * D_CONST/2]
    const float* __restrict__ stage_k_scale,   // [n_valid, B]
    const float* __restrict__ stage_v_scale,   // [n_valid, B]
    const float* __restrict__ wht_signs,       // [D_CONST]
    const int32_t* __restrict__ task_h,        // [n_valid]
    const int32_t* __restrict__ task_dst_slot, // [n_valid]
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int32_t n_valid,
    int32_t H_kv,
    int32_t W,
    int32_t B,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;

    int32_t h = task_h[task];
    int32_t dst_s = task_dst_slot[task];
    if (h < 0 || h >= H_kv || dst_s < 0 || dst_s >= W) return;

    constexpr int32_t D_HALF = D_CONST / 2;
    int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
    const uint8_t* src_k = reinterpret_cast<const uint8_t*>(stage_k) + static_cast<int64_t>(task) * block_bytes;
    const uint8_t* src_v = reinterpret_cast<const uint8_t*>(stage_v) + static_cast<int64_t>(task) * block_bytes;
    const float* sk_ptr = stage_k_scale + static_cast<int64_t>(task) * B;
    const float* sv_ptr = stage_v_scale + static_cast<int64_t>(task) * B;

    int64_t dst_base = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(dst_s) * hot_slot_stride;
    F* dst_k_base = hot_k + dst_base;
    F* dst_v_base = hot_v + dst_base;

    int warp_id = static_cast<int>(threadIdx.x) >> 5;
    int lane = static_cast<int>(threadIdx.x) & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_from_wht_int4_warp<F, D_CONST>(
            src_k + static_cast<int64_t>(tok) * D_HALF,
            src_v + static_cast<int64_t>(tok) * D_HALF,
            sk_ptr[tok],
            sv_ptr[tok],
            wht_signs,
            dst_k_base + static_cast<int64_t>(tok) * hot_tok_stride,
            dst_v_base + static_cast<int64_t>(tok) * hot_tok_stride,
            lane
        );
    }
}

// ----------------------------------------------------------------------------
// 4. 1-Launch Block-Boundary Flush (INT8) + Ring Copy + Zero + Seal + Rebind
//    Supports BOTH static eager mode (d_seq_len_ptr == nullptr) AND CUDA-graph
//    dynamic mode (d_seq_len_ptr != nullptr: early-exits when pos == 0 or pos % B != 0).
// ----------------------------------------------------------------------------
// Grid: (H_kv), Block: 256 (8 warps)
template <typename F>
__global__ void flush_rotate_zero_seal_rebind_kernel(
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int8_t* __restrict__ cpu_k_dev,           // [H_kv, cpu_M, B, D]
    int8_t* __restrict__ cpu_v_dev,           // [H_kv, cpu_M, B, D]
    float* __restrict__ cpu_k_scale_dev,      // [H_kv, cpu_M, B]
    float* __restrict__ cpu_v_scale_dev,      // [H_kv, cpu_M, B]
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    const float* __restrict__ tail_k_min,     // [H_kv, D]
    const float* __restrict__ tail_k_max,     // [H_kv, D]
    int8_t* __restrict__ idx_k_min,           // [H_kv, M, D]
    int8_t* __restrict__ idx_k_max,           // [H_kv, M, D]
    float* __restrict__ idx_k_min_scale,      // [H_kv, M]
    float* __restrict__ idx_k_max_scale,      // [H_kv, M]
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D,
    int32_t max_seq_len,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t lstart,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t prev_slot,
    int32_t prev_blk,
    int32_t cpu_M,
    int32_t cpu_dst_blk,
    int32_t ring_slot,
    int32_t new_slot,
    int32_t new_blk,
    int64_t step,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr,
    uint64_t retrieval_head_mask,
    int32_t local_only_blocks
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    const bool is_ret = is_retrieval_head(retrieval_head_mask, h);
    const int32_t head_local_blocks = is_ret ? local_blocks : local_only_blocks;
    const int32_t head_lstart = is_ret ? lstart : (W - head_local_blocks);

    if (d_seq_len_ptr != nullptr) {
        int32_t pos = *d_seq_len_ptr;
        if (pos <= 0 || pos >= max_seq_len) return;
        int32_t dyn_blk = pos / B;
        if (pos != dyn_blk * B) return;
        new_blk = dyn_blk;
        prev_blk = dyn_blk - 1;
        new_slot = (new_blk < sink_blocks) ? new_blk : (W - 1);
        if (prev_blk < sink_blocks) {
            prev_slot = prev_blk;
            ring_slot = -1;
        } else {
            prev_slot = W - 1;
            ring_slot = (head_local_blocks > 1)
                ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
                : -1;
        }
        cpu_dst_blk = prev_blk;
        if (d_step_ptr != nullptr) step = *d_step_ptr;
    } else if (!is_ret && new_blk >= 0 && prev_blk >= sink_blocks) {
        ring_slot = (head_local_blocks > 1)
            ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
            : -1;
    }

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int64_t block_elems = static_cast<int64_t>(B) * D;
    int64_t head_base = static_cast<int64_t>(h) * hot_head_stride;

    // Step 1: Flush prev_slot -> pinned host INT8 KV (UVA) or GPU flush staging (non-UVA)
    //         Always flushed for EVERY head so truncate, continuation prefill, and OKVS1 stay lossless.
    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M &&
        cpu_dst_blk >= 0 && cpu_dst_blk < cpu_M) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + cpu_dst_blk;
        int8_t* dst_k = cpu_k_dev + dst_blk_idx * block_elems;
        int8_t* dst_v = cpu_v_dev + dst_blk_idx * block_elems;
        float* sk_ptr = cpu_k_scale_dev + dst_blk_idx * B;
        float* sv_ptr = cpu_v_scale_dev + dst_blk_idx * B;

        for (int32_t t = warp_id; t < B; t += 8) {
            const F* tk = hot_k + src_base + static_cast<int64_t>(t) * hot_tok_stride;
            const F* tv = hot_v + src_base + static_cast<int64_t>(t) * hot_tok_stride;
            quantize_token_to_int8_warp<F>(
                tk, tv,
                dst_k + static_cast<int64_t>(t) * D,
                dst_v + static_cast<int64_t>(t) * D,
                sk_ptr + t,
                sv_ptr + t,
                D, lane
            );
        }
    }

    // Step 2: Copy prev_slot -> ring_slot (if rotating into local ring)
    if (ring_slot >= 0 && ring_slot < W &&
        prev_slot >= 0 && prev_slot < W &&
        ring_slot != prev_slot) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t dst_base = head_base + static_cast<int64_t>(ring_slot) * hot_slot_stride;
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D;
            int64_t d = idx - t * D;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = hot_k[src_base + off];
            hot_v[dst_base + off] = hot_v[src_base + off];
        }
    }

    // Wait for all reads of prev_slot to finish before zeroing new_slot (often prev_slot == new_slot!)
    __syncthreads();

    // Step 3: Zero new_slot
    if (new_slot >= 0 && new_slot < W) {
        int64_t dst_base = head_base + static_cast<int64_t>(new_slot) * hot_slot_stride;
        F zf = from_f32<F>(0.0f);
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D;
            int64_t d = idx - t * D;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = zf;
            hot_v[dst_base + off] = zf;
        }
    }

    // Step 4: Seal completed open-tail exact FP32 extrema into INT8 Quest index
    //         Sealed for every head so OKVS1 checkpoints remain portable across head-group masks.
    if (prev_blk >= 0 && prev_blk < M && tail_k_min != nullptr && idx_k_min != nullptr) {
        int64_t blk_idx = static_cast<int64_t>(h) * M + prev_blk;
        seal_int8_index_one_head(
            tail_k_min + static_cast<int64_t>(h) * D,
            tail_k_max + static_cast<int64_t>(h) * D,
            idx_k_min + blk_idx * D,
            idx_k_max + blk_idx * D,
            idx_k_min_scale + blk_idx,
            idx_k_max_scale + blk_idx,
            D, warp_id, lane
        );
    }

    // Step 5: In-place page-table rebind (ring slot first, then new open slot)
    if (tid == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

// ----------------------------------------------------------------------------
// 4a-wht. 1-Launch Block-Boundary Flush (WHT-INT4) + Ring Copy + Zero + Quest Seal + Rebind
// ----------------------------------------------------------------------------
template <typename F, int D_CONST>
__global__ void flush_rotate_zero_seal_quest_wht_int4_kernel(
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int8_t* __restrict__ cpu_k_dev,           // [H_kv, cpu_M, B, D_CONST/2]
    int8_t* __restrict__ cpu_v_dev,           // [H_kv, cpu_M, B, D_CONST/2]
    float* __restrict__ cpu_k_scale_dev,      // [H_kv, cpu_M, B]
    float* __restrict__ cpu_v_scale_dev,      // [H_kv, cpu_M, B]
    const float* __restrict__ wht_signs,      // [D_CONST]
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    const float* __restrict__ tail_k_min,     // [H_kv, D_CONST]
    const float* __restrict__ tail_k_max,     // [H_kv, D_CONST]
    int8_t* __restrict__ idx_k_min,           // [H_kv, M, D_CONST]
    int8_t* __restrict__ idx_k_max,           // [H_kv, M, D_CONST]
    float* __restrict__ idx_k_min_scale,      // [H_kv, M]
    float* __restrict__ idx_k_max_scale,      // [H_kv, M]
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t max_seq_len,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t lstart,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t prev_slot,
    int32_t prev_blk,
    int32_t cpu_M,
    int32_t cpu_dst_blk,
    int32_t ring_slot,
    int32_t new_slot,
    int32_t new_blk,
    int64_t step,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr,
    uint64_t retrieval_head_mask,
    int32_t local_only_blocks
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    const bool is_ret = is_retrieval_head(retrieval_head_mask, h);
    const int32_t head_local_blocks = is_ret ? local_blocks : local_only_blocks;
    const int32_t head_lstart = is_ret ? lstart : (W - head_local_blocks);

    if (d_seq_len_ptr != nullptr) {
        int32_t pos = *d_seq_len_ptr;
        if (pos <= 0 || pos >= max_seq_len) return;
        int32_t dyn_blk = pos / B;
        if (pos != dyn_blk * B) return;
        new_blk = dyn_blk;
        prev_blk = dyn_blk - 1;
        new_slot = (new_blk < sink_blocks) ? new_blk : (W - 1);
        if (prev_blk < sink_blocks) {
            prev_slot = prev_blk;
            ring_slot = -1;
        } else {
            prev_slot = W - 1;
            ring_slot = (head_local_blocks > 1)
                ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
                : -1;
        }
        cpu_dst_blk = prev_blk;
        if (d_step_ptr != nullptr) step = *d_step_ptr;
    } else if (!is_ret && new_blk >= 0 && prev_blk >= sink_blocks) {
        ring_slot = (head_local_blocks > 1)
            ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
            : -1;
    }

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    constexpr int32_t D_HALF = D_CONST / 2;
    int64_t block_elems = static_cast<int64_t>(B) * D_CONST;
    int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
    int64_t head_base = static_cast<int64_t>(h) * hot_head_stride;

    // Step 1: Flush prev_slot -> pinned host WHT-INT4 KV (UVA) or GPU flush staging (non-UVA)
    //         Always flushed for EVERY head so truncate, continuation prefill, and OKVS1 stay lossless.
    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M &&
        cpu_dst_blk >= 0 && cpu_dst_blk < cpu_M) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + cpu_dst_blk;
        uint8_t* dst_k = reinterpret_cast<uint8_t*>(cpu_k_dev) + dst_blk_idx * block_bytes;
        uint8_t* dst_v = reinterpret_cast<uint8_t*>(cpu_v_dev) + dst_blk_idx * block_bytes;
        float* sk_ptr = cpu_k_scale_dev + dst_blk_idx * B;
        float* sv_ptr = cpu_v_scale_dev + dst_blk_idx * B;

        for (int32_t t = warp_id; t < B; t += 8) {
            const F* tk = hot_k + src_base + static_cast<int64_t>(t) * hot_tok_stride;
            const F* tv = hot_v + src_base + static_cast<int64_t>(t) * hot_tok_stride;
            quantize_token_to_wht_int4_warp<F, D_CONST>(
                tk, tv, wht_signs,
                dst_k + static_cast<int64_t>(t) * D_HALF,
                dst_v + static_cast<int64_t>(t) * D_HALF,
                sk_ptr + t,
                sv_ptr + t,
                lane
            );
        }
    }

    // Step 2: Copy prev_slot -> ring_slot (if rotating into local ring)
    if (ring_slot >= 0 && ring_slot < W &&
        prev_slot >= 0 && prev_slot < W &&
        ring_slot != prev_slot) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t dst_base = head_base + static_cast<int64_t>(ring_slot) * hot_slot_stride;
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D_CONST;
            int64_t d = idx - t * D_CONST;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = hot_k[src_base + off];
            hot_v[dst_base + off] = hot_v[src_base + off];
        }
    }

    __syncthreads();

    // Step 3: Zero new_slot
    if (new_slot >= 0 && new_slot < W) {
        int64_t dst_base = head_base + static_cast<int64_t>(new_slot) * hot_slot_stride;
        F zf = from_f32<F>(0.0f);
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D_CONST;
            int64_t d = idx - t * D_CONST;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = zf;
            hot_v[dst_base + off] = zf;
        }
    }

    // Step 4: Seal completed open-tail exact FP32 extrema into INT8 Quest index
    //         Sealed for every head so OKVS1 checkpoints remain portable across head-group masks.
    if (prev_blk >= 0 && prev_blk < M && tail_k_min != nullptr && idx_k_min != nullptr) {
        int64_t blk_idx = static_cast<int64_t>(h) * M + prev_blk;
        seal_int8_index_one_head(
            tail_k_min + static_cast<int64_t>(h) * D_CONST,
            tail_k_max + static_cast<int64_t>(h) * D_CONST,
            idx_k_min + blk_idx * D_CONST,
            idx_k_max + blk_idx * D_CONST,
            idx_k_min_scale + blk_idx,
            idx_k_max_scale + blk_idx,
            D_CONST, warp_id, lane
        );
    }

    // Step 5: In-place page-table rebind (ring slot first, then new open slot)
    if (tid == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

// ----------------------------------------------------------------------------
// 4b. 1-Launch Block-Boundary Flush (INT8 or WHT-INT4) + Ring Copy + SphereIndex Seal + Zero + Rebind
//     CRITICAL: SphereIndex sealing reads hot_k[prev_slot] BEFORE __syncthreads()
//     and BEFORE zeroing new_slot (since prev_slot == new_slot == tail_slot!).
// ----------------------------------------------------------------------------
// Grid: (H_kv), Block: 256 (8 warps)
template <typename F, int D_CONST, bool HOST_WHT_INT4 = false>
__global__ void flush_rotate_zero_seal_sphere_kernel(
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int8_t* __restrict__ cpu_k_dev,           // [H_kv, cpu_M, B, host_kv_dim]
    int8_t* __restrict__ cpu_v_dev,           // [H_kv, cpu_M, B, host_kv_dim]
    float* __restrict__ cpu_k_scale_dev,      // [H_kv, cpu_M, B]
    float* __restrict__ cpu_v_scale_dev,      // [H_kv, cpu_M, B]
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    const float* __restrict__ wht_signs,      // [D_CONST]
    uint8_t* __restrict__ sphere_packed,      // [H_kv, M, D_CONST/2]
    float* __restrict__ sphere_scale,         // [H_kv, M]
    __half* __restrict__ sphere_radii,        // [H_kv, M, 2]
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t rope_dim,
    int32_t max_seq_len,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t lstart,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t prev_slot,
    int32_t prev_blk,
    int32_t cpu_M,
    int32_t cpu_dst_blk,
    int32_t ring_slot,
    int32_t new_slot,
    int32_t new_blk,
    int64_t step,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr,
    uint64_t retrieval_head_mask,
    int32_t local_only_blocks
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    const bool is_ret = is_retrieval_head(retrieval_head_mask, h);
    const int32_t head_local_blocks = is_ret ? local_blocks : local_only_blocks;
    const int32_t head_lstart = is_ret ? lstart : (W - head_local_blocks);

    if (d_seq_len_ptr != nullptr) {
        int32_t pos = *d_seq_len_ptr;
        if (pos <= 0 || pos >= max_seq_len) return;
        int32_t dyn_blk = pos / B;
        if (pos != dyn_blk * B) return;
        new_blk = dyn_blk;
        prev_blk = dyn_blk - 1;
        new_slot = (new_blk < sink_blocks) ? new_blk : (W - 1);
        if (prev_blk < sink_blocks) {
            prev_slot = prev_blk;
            ring_slot = -1;
        } else {
            prev_slot = W - 1;
            ring_slot = (head_local_blocks > 1)
                ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
                : -1;
        }
        cpu_dst_blk = prev_blk;
        if (d_step_ptr != nullptr) step = *d_step_ptr;
    } else if (!is_ret && new_blk >= 0 && prev_blk >= sink_blocks) {
        ring_slot = (head_local_blocks > 1)
            ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
            : -1;
    }

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int64_t block_elems = static_cast<int64_t>(B) * D_CONST;
    int64_t head_base = static_cast<int64_t>(h) * hot_head_stride;

    // Step 1: Flush prev_slot -> pinned host KV (INT8 or WHT-INT4) or GPU flush staging (non-UVA)
    //         Always flushed for EVERY head so truncate, continuation prefill, and OKVS1 stay lossless.
    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M &&
        cpu_dst_blk >= 0 && cpu_dst_blk < cpu_M) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + cpu_dst_blk;
        float* sk_ptr = cpu_k_scale_dev + dst_blk_idx * B;
        float* sv_ptr = cpu_v_scale_dev + dst_blk_idx * B;

        if constexpr (HOST_WHT_INT4) {
            constexpr int32_t D_HALF = D_CONST / 2;
            int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
            uint8_t* dst_k = reinterpret_cast<uint8_t*>(cpu_k_dev) + dst_blk_idx * block_bytes;
            uint8_t* dst_v = reinterpret_cast<uint8_t*>(cpu_v_dev) + dst_blk_idx * block_bytes;
            for (int32_t t = warp_id; t < B; t += 8) {
                const F* tk = hot_k + src_base + static_cast<int64_t>(t) * hot_tok_stride;
                const F* tv = hot_v + src_base + static_cast<int64_t>(t) * hot_tok_stride;
                quantize_token_to_wht_int4_warp<F, D_CONST>(
                    tk, tv, wht_signs,
                    dst_k + static_cast<int64_t>(t) * D_HALF,
                    dst_v + static_cast<int64_t>(t) * D_HALF,
                    sk_ptr + t,
                    sv_ptr + t,
                    lane
                );
            }
        } else {
            int8_t* dst_k = cpu_k_dev + dst_blk_idx * block_elems;
            int8_t* dst_v = cpu_v_dev + dst_blk_idx * block_elems;
            for (int32_t t = warp_id; t < B; t += 8) {
                const F* tk = hot_k + src_base + static_cast<int64_t>(t) * hot_tok_stride;
                const F* tv = hot_v + src_base + static_cast<int64_t>(t) * hot_tok_stride;
                quantize_token_to_int8_warp<F>(
                    tk, tv,
                    dst_k + static_cast<int64_t>(t) * D_CONST,
                    dst_v + static_cast<int64_t>(t) * D_CONST,
                    sk_ptr + t,
                    sv_ptr + t,
                    D_CONST, lane
                );
            }
        }
    }

    // Step 2: Copy prev_slot -> ring_slot (if rotating into local ring)
    if (ring_slot >= 0 && ring_slot < W &&
        prev_slot >= 0 && prev_slot < W &&
        ring_slot != prev_slot) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t dst_base = head_base + static_cast<int64_t>(ring_slot) * hot_slot_stride;
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D_CONST;
            int64_t d = idx - t * D_CONST;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = hot_k[src_base + off];
            hot_v[dst_base + off] = hot_v[src_base + off];
        }
    }

    // Step 3: Seal completed prev_slot directly into SphereIndex INT4 WHT (BEFORE zeroing new_slot!)
    //         Sealed for every head so OKVS1 checkpoints remain portable across head-group masks.
    if (warp_id == 0 && prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t blk_idx = static_cast<int64_t>(h) * M + prev_blk;
        sphere_seal_one_block_strided_warp<F, D_CONST>(
            hot_k + src_base,
            hot_tok_stride,
            wht_signs,
            B,
            rope_dim,
            sphere_packed + blk_idx * (D_CONST / 2),
            sphere_scale + blk_idx,
            sphere_radii + blk_idx * 2,
            lane
        );
    }

    // Wait for ALL reads of prev_slot (Steps 1, 2, AND 3) before zeroing new_slot!
    __syncthreads();

    // Step 4: Zero new_slot
    if (new_slot >= 0 && new_slot < W) {
        int64_t dst_base = head_base + static_cast<int64_t>(new_slot) * hot_slot_stride;
        F zf = from_f32<F>(0.0f);
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D_CONST;
            int64_t d = idx - t * D_CONST;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = zf;
            hot_v[dst_base + off] = zf;
        }
    }

    // Step 5: In-place page-table rebind (ring slot first, then new open slot)
    if (tid == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Single-Token Decode Append + Optional Exact FP32 Open-Tail Extrema Update
//    Supports IN_T in {HOT_T, float} (native llama.cpp F32 k_cur / v_cur).
//    When tail_k_min == nullptr (SphereIndex), skips tail extrema tracking.
// ----------------------------------------------------------------------------
template <typename HOT_T, typename IN_T>
__global__ void append_decode_token_kernel(
    HOT_T* __restrict__ hot_k,
    HOT_T* __restrict__ hot_v,
    float* __restrict__ tail_k_min,           // [H_kv, D] or nullptr (SphereIndex)
    float* __restrict__ tail_k_max,           // [H_kv, D] or nullptr (SphereIndex)
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    const IN_T* __restrict__ k_new,           // [H_kv, D]
    const IN_T* __restrict__ v_new,           // [H_kv, D]
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t D,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t blk,
    int32_t off,
    int32_t dst_slot,
    int64_t step
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(H_kv) * D;
    if (idx >= total) return;

    int32_t h = static_cast<int32_t>(idx / D);
    int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);

    IN_T kin = k_new[idx];
    IN_T vin = v_new[idx];
    HOT_T kv = convert_elem<HOT_T, IN_T>(kin);
    HOT_T vv = convert_elem<HOT_T, IN_T>(vin);
    int64_t dst_idx = static_cast<int64_t>(h) * hot_head_stride +
                      static_cast<int64_t>(dst_slot) * hot_slot_stride +
                      static_cast<int64_t>(off) * hot_tok_stride + d;
    hot_k[dst_idx] = kv;
    hot_v[dst_idx] = vv;

    if (off == 0) {
        if (tail_k_min != nullptr) {
            float f_new = to_f32(kv);
            tail_k_min[idx] = f_new;
            tail_k_max[idx] = f_new;
        }
        if (d == 0) {
            int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
            int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
            rebind_slot_one_head(g2c, c2g, W, M, dst_slot, blk);
            last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
        }
    } else if (tail_k_min != nullptr) {
        float f_new = to_f32(kv);
        tail_k_min[idx] = fminf(tail_k_min[idx], f_new);
        tail_k_max[idx] = fmaxf(tail_k_max[idx], f_new);
    }
}

// Single-CTA CUDA-graph-safe decode append: reads `*d_seq_len` and `*d_step`,
// writes hot_k/hot_v (+ optional Quest tail extrema), rebinds on off == 0,
// and advances `*d_seq_len = pos + 1` after __syncthreads() with zero cross-CTA races.
// Grid: (1), Block: (256)
template <typename HOT_T, typename IN_T>
__global__ void append_decode_token_dynamic_kernel(
    HOT_T* __restrict__ hot_k,
    HOT_T* __restrict__ hot_v,
    float* __restrict__ tail_k_min,           // [H_kv, D] or nullptr
    float* __restrict__ tail_k_max,           // [H_kv, D] or nullptr
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    const IN_T* __restrict__ k_new,           // [H_kv, D]
    const IN_T* __restrict__ v_new,           // [H_kv, D]
    int32_t* __restrict__ d_seq_len,          // [1] read pos, write pos + 1
    const int64_t* __restrict__ d_step,       // [1] read step
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D,
    int32_t max_seq_len,
    int32_t sink_blocks,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t pos = *d_seq_len;
    if (pos < 0 || pos >= max_seq_len) return;
    int64_t step = (d_step != nullptr) ? (*d_step) : 0;

    int32_t blk = pos / B;
    int32_t off = pos - blk * B;
    int32_t dst_slot = (blk < sink_blocks) ? blk : (W - 1);
    int64_t total = static_cast<int64_t>(H_kv) * D;

    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < total; idx += static_cast<int64_t>(blockDim.x)) {
        int32_t h = static_cast<int32_t>(idx / D);
        int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);

        HOT_T kv = convert_elem<HOT_T, IN_T>(k_new[idx]);
        HOT_T vv = convert_elem<HOT_T, IN_T>(v_new[idx]);
        int64_t dst_idx = static_cast<int64_t>(h) * hot_head_stride +
                          static_cast<int64_t>(dst_slot) * hot_slot_stride +
                          static_cast<int64_t>(off) * hot_tok_stride + d;
        hot_k[dst_idx] = kv;
        hot_v[dst_idx] = vv;

        if (off == 0) {
            if (tail_k_min != nullptr) {
                float f_new = to_f32(kv);
                tail_k_min[idx] = f_new;
                tail_k_max[idx] = f_new;
            }
            if (d == 0) {
                int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
                int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
                rebind_slot_one_head(g2c, c2g, W, M, dst_slot, blk);
                last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
            }
        } else if (tail_k_min != nullptr) {
            float f_new = to_f32(kv);
            tail_k_min[idx] = fminf(tail_k_min[idx], f_new);
            tail_k_max[idx] = fmaxf(tail_k_max[idx], f_new);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        *d_seq_len = pos + 1;
    }
}

// ----------------------------------------------------------------------------
// 5b. Shared-KV Tail Layer Kernels (Gemma 4 E2B/E4B, Gemma 3n):
//     Shared layers alias the owner's host cold pool & block index while
//     maintaining their own GPU hot slab and independent sparse selection.
// ----------------------------------------------------------------------------
// Grid: (H_kv), Block: 256 — Ring rotate + zero new_slot + page-table rebind
// WITHOUT flushing to host or sealing index (already done by owner layer).
template <typename F>
__global__ void rotate_zero_rebind_shared_kernel(
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D,
    int32_t max_seq_len,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t lstart,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t prev_slot,
    int32_t prev_blk,
    int32_t ring_slot,
    int32_t new_slot,
    int32_t new_blk,
    int64_t step,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr,
    uint64_t retrieval_head_mask,
    int32_t local_only_blocks
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    const bool is_ret = is_retrieval_head(retrieval_head_mask, h);
    const int32_t head_local_blocks = is_ret ? local_blocks : local_only_blocks;
    const int32_t head_lstart = is_ret ? lstart : (W - head_local_blocks);

    if (d_seq_len_ptr != nullptr) {
        int32_t pos = *d_seq_len_ptr;
        if (pos <= 0 || pos >= max_seq_len) return;
        int32_t dyn_blk = pos / B;
        if (pos != dyn_blk * B) return;
        new_blk = dyn_blk;
        prev_blk = dyn_blk - 1;
        new_slot = (new_blk < sink_blocks) ? new_blk : (W - 1);
        if (prev_blk < sink_blocks) {
            prev_slot = prev_blk;
            ring_slot = -1;
        } else {
            prev_slot = W - 1;
            ring_slot = (head_local_blocks > 1)
                ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
                : -1;
        }
        if (d_step_ptr != nullptr) step = *d_step_ptr;
    } else if (!is_ret && new_blk >= 0 && prev_blk >= sink_blocks) {
        ring_slot = (head_local_blocks > 1)
            ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
            : -1;
    }

    int tid = threadIdx.x;
    int64_t block_elems = static_cast<int64_t>(B) * D;
    int64_t head_base = static_cast<int64_t>(h) * hot_head_stride;

    // Copy prev_slot -> ring_slot (if rotating into local ring)
    if (ring_slot >= 0 && ring_slot < W &&
        prev_slot >= 0 && prev_slot < W &&
        ring_slot != prev_slot) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t dst_base = head_base + static_cast<int64_t>(ring_slot) * hot_slot_stride;
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D;
            int64_t d = idx - t * D;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = hot_k[src_base + off];
            hot_v[dst_base + off] = hot_v[src_base + off];
        }
    }

    __syncthreads();

    // Zero new_slot
    if (new_slot >= 0 && new_slot < W) {
        int64_t dst_base = head_base + static_cast<int64_t>(new_slot) * hot_slot_stride;
        F zf = from_f32<F>(0.0f);
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D;
            int64_t d = idx - t * D;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = zf;
            hot_v[dst_base + off] = zf;
        }
    }

    // In-place page-table rebind
    if (tid == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

// Copy single newly appended decode token from owner's hot_k/hot_v into shared layer's hot_k/hot_v.
template <typename HOT_T>
__global__ void append_decode_token_shared_kernel(
    HOT_T* __restrict__ hot_k,
    HOT_T* __restrict__ hot_v,
    const HOT_T* __restrict__ src_hot_k,
    const HOT_T* __restrict__ src_hot_v,
    int32_t* __restrict__ gpu_to_cpu,
    int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t D,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t blk,
    int32_t off,
    int32_t dst_slot,
    int64_t step
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(H_kv) * D;
    if (idx >= total) return;

    int32_t h = static_cast<int32_t>(idx / D);
    int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);

    int64_t elem_off = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(dst_slot) * hot_slot_stride +
                       static_cast<int64_t>(off) * hot_tok_stride + d;
    hot_k[elem_off] = src_hot_k[elem_off];
    hot_v[elem_off] = src_hot_v[elem_off];

    if (off == 0 && d == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        rebind_slot_one_head(g2c, c2g, W, M, dst_slot, blk);
        last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
    }
}

// Single-CTA CUDA-graph-safe shared-layer decode append: mirrors owner's token at `dst_slot, off`
// and advances `*d_seq_len = pos + 1` after __syncthreads().
template <typename HOT_T>
__global__ void append_decode_token_shared_dynamic_kernel(
    HOT_T* __restrict__ hot_k,
    HOT_T* __restrict__ hot_v,
    const HOT_T* __restrict__ src_hot_k,
    const HOT_T* __restrict__ src_hot_v,
    int32_t* __restrict__ gpu_to_cpu,
    int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    int32_t* __restrict__ d_seq_len,
    const int64_t* __restrict__ d_step,
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D,
    int32_t max_seq_len,
    int32_t sink_blocks,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t pos = *d_seq_len;
    if (pos < 0 || pos >= max_seq_len) return;
    int64_t step = (d_step != nullptr) ? (*d_step) : 0;

    int32_t blk = pos / B;
    int32_t off = pos - blk * B;
    int32_t dst_slot = (blk < sink_blocks) ? blk : (W - 1);
    int64_t total = static_cast<int64_t>(H_kv) * D;

    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < total; idx += static_cast<int64_t>(blockDim.x)) {
        int32_t h = static_cast<int32_t>(idx / D);
        int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);

        int64_t elem_off = static_cast<int64_t>(h) * hot_head_stride +
                           static_cast<int64_t>(dst_slot) * hot_slot_stride +
                           static_cast<int64_t>(off) * hot_tok_stride + d;
        hot_k[elem_off] = src_hot_k[elem_off];
        hot_v[elem_off] = src_hot_v[elem_off];

        if (off == 0 && d == 0) {
            int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
            int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
            rebind_slot_one_head(g2c, c2g, W, M, dst_slot, blk);
            last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        *d_seq_len = pos + 1;
    }
}

// ----------------------------------------------------------------------------
// 6. Prefill Helpers: Partial Block Append, Full Block Quant+Index, Hot-Slab Sync
//    All support IN_T in {HOT_T, float} (native llama.cpp F32 prefill tensors).
// ----------------------------------------------------------------------------

template <typename HOT_T, typename IN_T>
__global__ void append_partial_block_kernel(
    HOT_T* __restrict__ hot_k,
    HOT_T* __restrict__ hot_v,
    float* __restrict__ tail_k_min,    // [H_kv, D]
    float* __restrict__ tail_k_max,    // [H_kv, D]
    int32_t* __restrict__ gpu_to_cpu,  // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,  // [H_kv, M]
    int64_t* __restrict__ last_selected_step,
    const IN_T* __restrict__ k_in,
    const IN_T* __restrict__ v_in,
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t in_tok_start,
    int32_t blk,
    int32_t off_start,
    int32_t count,
    int32_t dst_slot,
    bool zero_unused_tail,
    int64_t step
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(H_kv) * D;
    if (idx >= total) return;

    int32_t h = static_cast<int32_t>(idx / D);
    int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);

    int64_t dst_base = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(dst_slot) * hot_slot_stride + d;
    int64_t in_base = static_cast<int64_t>(h) * in_head_stride + d;

    const bool track_tail = (tail_k_min != nullptr);
    float mn = (track_tail && off_start > 0) ? tail_k_min[idx] : INFINITY;
    float mx = (track_tail && off_start > 0) ? tail_k_max[idx] : -INFINITY;

    for (int32_t i = 0; i < count; ++i) {
        int64_t src_idx = in_base + static_cast<int64_t>(in_tok_start + i) * in_tok_stride;
        HOT_T kv = convert_elem<HOT_T, IN_T>(k_in[src_idx]);
        HOT_T vv = convert_elem<HOT_T, IN_T>(v_in[src_idx]);
        int64_t dst_idx = dst_base + static_cast<int64_t>(off_start + i) * hot_tok_stride;
        hot_k[dst_idx] = kv;
        hot_v[dst_idx] = vv;
        if (track_tail) {
            float fk = to_f32(kv);
            if (fk < mn) mn = fk;
            if (fk > mx) mx = fk;
        }
    }
    if (track_tail) {
        tail_k_min[idx] = mn;
        tail_k_max[idx] = mx;
    }

    if (zero_unused_tail) {
        HOT_T zf = from_f32<HOT_T>(0.0f);
        for (int32_t t = off_start + count; t < B; ++t) {
            int64_t dst_idx = dst_base + static_cast<int64_t>(t) * hot_tok_stride;
            hot_k[dst_idx] = zf;
            hot_v[dst_idx] = zf;
        }
    }

    if (d == 0 && off_start == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        rebind_slot_one_head(g2c, c2g, W, M, dst_slot, blk);
        last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
    }
}

// Parallel prefill kernel: quantizes `n_full` full blocks -> pinned host INT8 KV (or GPU tile staging)
// AND computes + seals strict outward-rounded INT8 Quest index in ONE launch.
// Grid: (n_full, H_kv), Block: 256 (8 warps)
template <typename IN_T>
__global__ void prefill_full_blocks_host_and_index_kernel(
    const IN_T* __restrict__ k_in,
    const IN_T* __restrict__ v_in,
    int8_t* __restrict__ cpu_k_dev,        // [H_kv, cpu_M, B, D]
    int8_t* __restrict__ cpu_v_dev,        // [H_kv, cpu_M, B, D]
    float* __restrict__ cpu_k_scale_dev,   // [H_kv, cpu_M, B]
    float* __restrict__ cpu_v_scale_dev,   // [H_kv, cpu_M, B]
    int8_t* __restrict__ idx_k_min,        // [H_kv, M, D]
    int8_t* __restrict__ idx_k_max,        // [H_kv, M, D]
    float* __restrict__ idx_k_min_scale,   // [H_kv, M]
    float* __restrict__ idx_k_max_scale,   // [H_kv, M]
    int32_t H_kv,
    int32_t M,
    int32_t cpu_M,
    int32_t B,
    int32_t D,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int32_t in_tok_start,
    int32_t b_first,
    int32_t cpu_b_first,
    int32_t n_full,
    uint64_t retrieval_head_mask
) {
    int32_t rel_b = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    if (rel_b >= n_full || h >= H_kv) return;

    int32_t blk = b_first + rel_b;
    int32_t cpu_blk = cpu_b_first + rel_b;
    if (blk < 0 || blk >= M || cpu_blk < 0 || cpu_blk >= cpu_M) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int64_t block_elems = static_cast<int64_t>(B) * D;
    int64_t dst_blk_idx = static_cast<int64_t>(h) * M + blk;
    int64_t cpu_blk_idx = static_cast<int64_t>(h) * cpu_M + cpu_blk;

    int8_t* dst_k = cpu_k_dev + cpu_blk_idx * block_elems;
    int8_t* dst_v = cpu_v_dev + cpu_blk_idx * block_elems;
    float* sk_ptr = cpu_k_scale_dev + cpu_blk_idx * B;
    float* sv_ptr = cpu_v_scale_dev + cpu_blk_idx * B;

    int64_t in_head_base = static_cast<int64_t>(h) * in_head_stride;
    int32_t blk_tok_base = in_tok_start + rel_b * B;

    // 1) Quantize all B tokens to pinned host INT8 (8 warps in parallel)
    for (int32_t t = warp_id; t < B; t += 8) {
        const IN_T* tk = k_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
        const IN_T* tv = v_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
        quantize_token_to_int8_warp<IN_T>(
            tk, tv,
            dst_k + static_cast<int64_t>(t) * D,
            dst_v + static_cast<int64_t>(t) * D,
            sk_ptr + t,
            sv_ptr + t,
            D, lane
        );
    }

    // 2) Compute exact FP32 block k_min / k_max into shared memory (D <= 2048)
    //    (Sealed for all heads; local-only heads still skip scoring/Top-K/gather during decode.)
    (void)retrieval_head_mask;
    __shared__ float smem_kmin[2048];
    __shared__ float smem_kmax[2048];
    for (int32_t d = tid; d < D; d += 256) {
        float mn = INFINITY;
        float mx = -INFINITY;
        for (int32_t t = 0; t < B; ++t) {
            float fk = to_f32(k_in[in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride + d]);
            if (fk < mn) mn = fk;
            if (fk > mx) mx = fk;
        }
        smem_kmin[d] = mn;
        smem_kmax[d] = mx;
    }
    __syncthreads();

    // 3) Seal strict outward-rounded INT8 Quest index (warps 0 and 1)
    seal_int8_index_one_head(
        smem_kmin,
        smem_kmax,
        idx_k_min + dst_blk_idx * D,
        idx_k_max + dst_blk_idx * D,
        idx_k_min_scale + dst_blk_idx,
        idx_k_max_scale + dst_blk_idx,
        D, warp_id, lane
    );
}

// Parallel prefill kernel for Quest INT8 index + WHT-INT4 host KV compression.
// Grid: (n_full, H_kv), Block: 256 (8 warps)
template <typename IN_T, int D_CONST>
__global__ void prefill_full_blocks_wht_int4_and_quest_kernel(
    const IN_T* __restrict__ k_in,
    const IN_T* __restrict__ v_in,
    int8_t* __restrict__ cpu_k_dev,        // [H_kv, cpu_M, B, D_CONST/2]
    int8_t* __restrict__ cpu_v_dev,        // [H_kv, cpu_M, B, D_CONST/2]
    float* __restrict__ cpu_k_scale_dev,   // [H_kv, cpu_M, B]
    float* __restrict__ cpu_v_scale_dev,   // [H_kv, cpu_M, B]
    const float* __restrict__ wht_signs,   // [D_CONST]
    int8_t* __restrict__ idx_k_min,        // [H_kv, M, D_CONST]
    int8_t* __restrict__ idx_k_max,        // [H_kv, M, D_CONST]
    float* __restrict__ idx_k_min_scale,   // [H_kv, M]
    float* __restrict__ idx_k_max_scale,   // [H_kv, M]
    int32_t H_kv,
    int32_t M,
    int32_t cpu_M,
    int32_t B,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int32_t in_tok_start,
    int32_t b_first,
    int32_t cpu_b_first,
    int32_t n_full,
    uint64_t retrieval_head_mask
) {
    int32_t rel_b = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    if (rel_b >= n_full || h >= H_kv) return;

    int32_t blk = b_first + rel_b;
    int32_t cpu_blk = cpu_b_first + rel_b;
    if (blk < 0 || blk >= M || cpu_blk < 0 || cpu_blk >= cpu_M) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    constexpr int32_t D_HALF = D_CONST / 2;
    int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
    int64_t dst_blk_idx = static_cast<int64_t>(h) * M + blk;
    int64_t cpu_blk_idx = static_cast<int64_t>(h) * cpu_M + cpu_blk;

    uint8_t* dst_k = reinterpret_cast<uint8_t*>(cpu_k_dev) + cpu_blk_idx * block_bytes;
    uint8_t* dst_v = reinterpret_cast<uint8_t*>(cpu_v_dev) + cpu_blk_idx * block_bytes;
    float* sk_ptr = cpu_k_scale_dev + cpu_blk_idx * B;
    float* sv_ptr = cpu_v_scale_dev + cpu_blk_idx * B;

    int64_t in_head_base = static_cast<int64_t>(h) * in_head_stride;
    int32_t blk_tok_base = in_tok_start + rel_b * B;

    // 1) Quantize all B tokens to pinned host WHT-INT4 (8 warps in parallel)
    for (int32_t t = warp_id; t < B; t += 8) {
        const IN_T* tk = k_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
        const IN_T* tv = v_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
        quantize_token_to_wht_int4_warp<IN_T, D_CONST>(
            tk, tv, wht_signs,
            dst_k + static_cast<int64_t>(t) * D_HALF,
            dst_v + static_cast<int64_t>(t) * D_HALF,
            sk_ptr + t,
            sv_ptr + t,
            lane
        );
    }

    // 2) Compute exact FP32 block k_min / k_max into shared memory
    (void)retrieval_head_mask;
    __shared__ float smem_kmin[D_CONST];
    __shared__ float smem_kmax[D_CONST];
    for (int32_t d = tid; d < D_CONST; d += 256) {
        float mn = INFINITY;
        float mx = -INFINITY;
        for (int32_t t = 0; t < B; ++t) {
            float fk = to_f32(k_in[in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride + d]);
            if (fk < mn) mn = fk;
            if (fk > mx) mx = fk;
        }
        smem_kmin[d] = mn;
        smem_kmax[d] = mx;
    }
    __syncthreads();

    // 3) Seal strict outward-rounded INT8 Quest index (warps 0 and 1)
    seal_int8_index_one_head(
        smem_kmin,
        smem_kmax,
        idx_k_min + dst_blk_idx * D_CONST,
        idx_k_max + dst_blk_idx * D_CONST,
        idx_k_min_scale + dst_blk_idx,
        idx_k_max_scale + dst_blk_idx,
        D_CONST, warp_id, lane
    );
}

// Parallel prefill kernel for SphereIndex INT4 WHT: quantizes `n_full` full blocks ->
// pinned host KV (INT8 or WHT-INT4) AND seals SphereIndex INT4 + FP32 scale +
// FP16 (r_rope, r_nope) radii in ONE launch with zero shared memory.
// Grid: (n_full, H_kv), Block: 256 (8 warps)
template <typename IN_T, int D_CONST, bool HOST_WHT_INT4 = false>
__global__ void prefill_full_blocks_host_and_sphere_kernel(
    const IN_T* __restrict__ k_in,
    const IN_T* __restrict__ v_in,
    int8_t* __restrict__ cpu_k_dev,        // [H_kv, cpu_M, B, host_kv_dim]
    int8_t* __restrict__ cpu_v_dev,        // [H_kv, cpu_M, B, host_kv_dim]
    float* __restrict__ cpu_k_scale_dev,   // [H_kv, cpu_M, B]
    float* __restrict__ cpu_v_scale_dev,   // [H_kv, cpu_M, B]
    const float* __restrict__ wht_signs,   // [D_CONST]
    uint8_t* __restrict__ sphere_packed,   // [H_kv, M, D_CONST/2]
    float* __restrict__ sphere_scale,      // [H_kv, M]
    __half* __restrict__ sphere_radii,     // [H_kv, M, 2]
    int32_t H_kv,
    int32_t M,
    int32_t cpu_M,
    int32_t B,
    int32_t rope_dim,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int32_t in_tok_start,
    int32_t b_first,
    int32_t cpu_b_first,
    int32_t n_full,
    uint64_t retrieval_head_mask
) {
    int32_t rel_b = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    if (rel_b >= n_full || h >= H_kv) return;

    int32_t blk = b_first + rel_b;
    int32_t cpu_blk = cpu_b_first + rel_b;
    if (blk < 0 || blk >= M || cpu_blk < 0 || cpu_blk >= cpu_M) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int64_t dst_blk_idx = static_cast<int64_t>(h) * M + blk;
    int64_t cpu_blk_idx = static_cast<int64_t>(h) * cpu_M + cpu_blk;

    float* sk_ptr = cpu_k_scale_dev + cpu_blk_idx * B;
    float* sv_ptr = cpu_v_scale_dev + cpu_blk_idx * B;

    int64_t in_head_base = static_cast<int64_t>(h) * in_head_stride;
    int32_t blk_tok_base = in_tok_start + rel_b * B;

    // 1) Quantize all B tokens to pinned host KV (INT8 or WHT-INT4, 8 warps in parallel)
    if constexpr (HOST_WHT_INT4) {
        constexpr int32_t D_HALF = D_CONST / 2;
        int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
        uint8_t* dst_k = reinterpret_cast<uint8_t*>(cpu_k_dev) + cpu_blk_idx * block_bytes;
        uint8_t* dst_v = reinterpret_cast<uint8_t*>(cpu_v_dev) + cpu_blk_idx * block_bytes;
        for (int32_t t = warp_id; t < B; t += 8) {
            const IN_T* tk = k_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
            const IN_T* tv = v_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
            quantize_token_to_wht_int4_warp<IN_T, D_CONST>(
                tk, tv, wht_signs,
                dst_k + static_cast<int64_t>(t) * D_HALF,
                dst_v + static_cast<int64_t>(t) * D_HALF,
                sk_ptr + t,
                sv_ptr + t,
                lane
            );
        }
    } else {
        int64_t block_elems = static_cast<int64_t>(B) * D_CONST;
        int8_t* dst_k = cpu_k_dev + cpu_blk_idx * block_elems;
        int8_t* dst_v = cpu_v_dev + cpu_blk_idx * block_elems;
        for (int32_t t = warp_id; t < B; t += 8) {
            const IN_T* tk = k_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
            const IN_T* tv = v_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
            quantize_token_to_int8_warp<IN_T>(
                tk, tv,
                dst_k + static_cast<int64_t>(t) * D_CONST,
                dst_v + static_cast<int64_t>(t) * D_CONST,
                sk_ptr + t,
                sv_ptr + t,
                D_CONST, lane
            );
        }
    }

    // 2) Seal SphereIndex INT4 WHT + FP16 (r_rope, r_nope) radii directly from k_in (warp 0)
    //    Sealed for all heads so OKVS1 checkpoints remain deterministic and portable across masks.
    (void)retrieval_head_mask;
    if (warp_id == 0) {
        const IN_T* k_blk = k_in + in_head_base + static_cast<int64_t>(blk_tok_base) * in_tok_stride;
        sphere_seal_one_block_strided_warp<IN_T, D_CONST>(
            k_blk,
            in_tok_stride,
            wht_signs,
            B,
            rope_dim,
            sphere_packed + dst_blk_idx * (D_CONST / 2),
            sphere_scale + dst_blk_idx,
            sphere_radii + dst_blk_idx * 2,
            lane
        );
    }
}

template <typename HOT_T, typename IN_T>
__device__ __forceinline__ void copy_and_bind_prefill_block(
    const IN_T* __restrict__ k_in,
    const IN_T* __restrict__ v_in,
    HOT_T* __restrict__ hot_k,
    HOT_T* __restrict__ hot_v,
    int32_t* __restrict__ g2c,
    int32_t* __restrict__ c2g,
    int64_t* __restrict__ lrs,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D,
    int64_t in_head_base,
    int64_t in_tok_stride,
    int64_t hot_head_base,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t in_tok_start,
    int32_t b_first,
    int32_t blk,
    int32_t dst_slot,
    int64_t step,
    int tid
) {
    int32_t rel_b = blk - b_first;
    int32_t tok_base = in_tok_start + rel_b * B;
    int64_t block_elems = static_cast<int64_t>(B) * D;
    int64_t dst_base = hot_head_base + static_cast<int64_t>(dst_slot) * hot_slot_stride;
    for (int64_t idx = tid; idx < block_elems; idx += 256) {
        int64_t t = idx / D;
        int64_t d = idx - t * D;
        int64_t src_off = in_head_base + static_cast<int64_t>(tok_base + t) * in_tok_stride + d;
        int64_t dst_off = dst_base + t * hot_tok_stride + d;
        hot_k[dst_off] = convert_elem<HOT_T, IN_T>(k_in[src_off]);
        hot_v[dst_off] = convert_elem<HOT_T, IN_T>(v_in[src_off]);
    }
    if (tid == 0) {
        rebind_slot_one_head(g2c, c2g, W, M, dst_slot, blk);
        lrs[dst_slot] = step;
    }
    __syncthreads();
}

// Copies full blocks from a prefill chunk into their designated hot-slab slots
// (sink, initial sparse fill, local ring, and optional tail if trail == 0) and
// atomically updates `gpu_to_cpu`, `cpu_to_gpu`, `last_selected_step`, and
// `tail_k_min/max` (when `trail == 0`).
// Grid: (H_kv), Block: 256
template <typename HOT_T, typename IN_T>
__global__ void prefill_populate_hot_slab_kernel(
    const IN_T* __restrict__ k_in,
    const IN_T* __restrict__ v_in,
    HOT_T* __restrict__ hot_k,
    HOT_T* __restrict__ hot_v,
    float* __restrict__ tail_k_min,
    float* __restrict__ tail_k_max,
    int32_t* __restrict__ gpu_to_cpu,
    int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D,
    int32_t sink_blocks,
    int32_t sparse_blocks,
    int32_t local_blocks,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t in_tok_start,
    int32_t b_first,
    int32_t n_full,
    int32_t final_n_blks,
    int32_t trail,
    int64_t step,
    uint64_t retrieval_head_mask,
    int32_t local_only_blocks
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    int tid = threadIdx.x;
    const bool is_ret = is_retrieval_head(retrieval_head_mask, h);
    const int32_t head_local = is_ret ? local_blocks : local_only_blocks;
    const int32_t lstart = is_ret ? (sink_blocks + sparse_blocks) : (W - head_local);
    int32_t tail_slot = W - 1;
    int32_t last_blk = final_n_blks - 1;
    int32_t ring_start_blk = final_n_blks - head_local;
    if (ring_start_blk < sink_blocks) ring_start_blk = sink_blocks;

    int32_t b_end = b_first + n_full;
    int64_t in_head_base = static_cast<int64_t>(h) * in_head_stride;
    int64_t hot_head_base = static_cast<int64_t>(h) * hot_head_stride;

    int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
    int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
    int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;

    // 1) Sink blocks in [b_first, min(b_end, sink_blocks))
    int32_t sink_end = (b_end < sink_blocks) ? b_end : sink_blocks;
    for (int32_t b = b_first; b < sink_end; ++b) {
        copy_and_bind_prefill_block<HOT_T, IN_T>(
            k_in, v_in, hot_k, hot_v, g2c, c2g, lrs, W, M, B, D,
            in_head_base, in_tok_stride, hot_head_base, hot_slot_stride, hot_tok_stride,
            in_tok_start, b_first, b, b, step, tid
        );
    }

    // 2) Initial sparse slots: retrieval heads only (local-only heads leave sparse slots empty/-INF).
    //    Populate most recent up to `sparse_blocks` eligible blocks within
    //    [max(b_first, sink_blocks), min(b_end, ring_start_blk)).
    //    On continuation chunks / multi-turn prompts (b_first > 0), only fill empty sparse slots
    //    so Quest-primed sparse blocks from prior turns/chunks are not clobbered.
    if (is_ret && sparse_blocks > 0 && ring_start_blk > sink_blocks) {
        int32_t sp_end = (b_end < ring_start_blk) ? b_end : ring_start_blk;
        int32_t sp_start = ring_start_blk - sparse_blocks;
        if (sp_start < sink_blocks) sp_start = sink_blocks;
        if (sp_start < b_first) sp_start = b_first;
        for (int32_t b = sp_start; b < sp_end; ++b) {
            int32_t sp_slot = sink_blocks + ((b - sink_blocks) % sparse_blocks);
            if (b_first > 0 && g2c[sp_slot] >= 0) {
                continue;
            }
            copy_and_bind_prefill_block<HOT_T, IN_T>(
                k_in, v_in, hot_k, hot_v, g2c, c2g, lrs, W, M, B, D,
                in_head_base, in_tok_stride, hot_head_base, hot_slot_stride, hot_tok_stride,
                in_tok_start, b_first, b, sp_slot, step, tid
            );
        }
    }

    // 3) Local ring blocks in [max(b_first, ring_start_blk), min(b_end, last_blk))
    if (head_local > 1 && last_blk > ring_start_blk) {
        int32_t r_start = (b_first > ring_start_blk) ? b_first : ring_start_blk;
        int32_t r_end = (b_end < last_blk) ? b_end : last_blk;
        int32_t ring_cap = head_local - 1;
        for (int32_t b = r_start; b < r_end; ++b) {
            int32_t r_slot = lstart + ((b - sink_blocks) % ring_cap);
            copy_and_bind_prefill_block<HOT_T, IN_T>(
                k_in, v_in, hot_k, hot_v, g2c, c2g, lrs, W, M, B, D,
                in_head_base, in_tok_stride, hot_head_base, hot_slot_stride, hot_tok_stride,
                in_tok_start, b_first, b, r_slot, step, tid
            );
        }
    }

    // 4) If trail == 0, `last_blk = b_end - 1` stays as active open block.
    //    Populate exact FP32 `tail_k_min`/`tail_k_max` so subsequent `begin_new_block` seals cleanly.
    if (trail == 0 && last_blk >= b_first && last_blk < b_end) {
        if (last_blk >= sink_blocks) {
            copy_and_bind_prefill_block<HOT_T, IN_T>(
                k_in, v_in, hot_k, hot_v, g2c, c2g, lrs, W, M, B, D,
                in_head_base, in_tok_stride, hot_head_base, hot_slot_stride, hot_tok_stride,
                in_tok_start, b_first, last_blk, tail_slot, step, tid
            );
        }
        if (tail_k_min != nullptr) {
            int32_t rel_b = last_blk - b_first;
            int32_t tok_base = in_tok_start + rel_b * B;
            float* tmin = tail_k_min + static_cast<int64_t>(h) * D;
            float* tmax = tail_k_max + static_cast<int64_t>(h) * D;
            for (int32_t d = tid; d < D; d += 256) {
                float mn = INFINITY;
                float mx = -INFINITY;
                for (int32_t t = 0; t < B; ++t) {
                    HOT_T kv = convert_elem<HOT_T, IN_T>(
                        k_in[in_head_base + static_cast<int64_t>(tok_base + t) * in_tok_stride + d]
                    );
                    float fk = to_f32(kv);
                    if (fk < mn) mn = fk;
                    if (fk > mx) mx = fk;
                }
                tmin[d] = mn;
                tmax[d] = mx;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 6b. Exact Chunked-Prefill Materialization into Shared 1-Layer GPU Scratch
// ----------------------------------------------------------------------------
// Materializes ALL prior tokens `[0 .. start_pos)` from pinned host INT8 UVA
// (plus any unsealed open-tail tokens `[full_blks * B .. start_pos)` from
// `hot_k`/`hot_v`) AND converts/appends `k_cur`/`v_cur` `[start_pos .. start_pos + n_tokens)`
// (zeroing padding `[start_pos + n_tokens .. total_kv_len)`) into contiguous
// GGML_HND `[H_kv, total_kv_len, D]` (`HOT_T`) scratch buffers.
template <typename HOT_T, typename IN_T>
__global__ void materialize_full_prefix_and_append_cur_kernel(
    const int8_t* __restrict__ cpu_k_dev,       // [H_kv, M, B, D]
    const int8_t* __restrict__ cpu_v_dev,       // [H_kv, M, B, D]
    const float*  __restrict__ cpu_k_scale_dev, // [H_kv, M, B]
    const float*  __restrict__ cpu_v_scale_dev, // [H_kv, M, B]
    const HOT_T*  __restrict__ hot_k,
    const HOT_T*  __restrict__ hot_v,
    const IN_T*   __restrict__ k_cur,
    const IN_T*   __restrict__ v_cur,
    HOT_T*        __restrict__ dst_k,           // [H_kv, total_kv_len, D]
    HOT_T*        __restrict__ dst_v,           // [H_kv, total_kv_len, D]
    int32_t H_kv,
    int32_t M,
    int32_t B,
    int32_t D,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t total_kv_len,
    int32_t full_prefix_tokens,
    int32_t open_slot,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int64_t in_head_stride,
    int64_t in_tok_stride
) {
    const int64_t total_elems = static_cast<int64_t>(H_kv) * total_kv_len * D;
    const int64_t stride_h_dst = static_cast<int64_t>(total_kv_len) * D;
    const int32_t end_pos = start_pos + n_tokens;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t d = static_cast<int32_t>(idx % D);
        const int64_t ht = idx / D;
        const int32_t t = static_cast<int32_t>(ht % total_kv_len);
        const int32_t h = static_cast<int32_t>(ht / total_kv_len);

        HOT_T kv;
        HOT_T vv;
        if (t < full_prefix_tokens) {
            const int32_t blk = t / B;
            const int32_t off = t - blk * B;
            const int64_t tok_idx = (static_cast<int64_t>(h) * M + blk) * B + off;
            const int64_t elem_idx = tok_idx * D + d;
            const float ks = cpu_k_scale_dev[tok_idx];
            const float vs = cpu_v_scale_dev[tok_idx];
            kv = dequant_i8_to_hot<HOT_T>(cpu_k_dev[elem_idx], ks);
            vv = dequant_i8_to_hot<HOT_T>(cpu_v_dev[elem_idx], vs);
        } else if (t < start_pos) {
            const int32_t off = t - full_prefix_tokens;
            const int64_t src_off = static_cast<int64_t>(h) * hot_head_stride +
                                    static_cast<int64_t>(open_slot) * hot_slot_stride +
                                    static_cast<int64_t>(off) * hot_tok_stride + d;
            kv = hot_k[src_off];
            vv = hot_v[src_off];
        } else if (t < end_pos) {
            const int32_t tok = t - start_pos;
            const int64_t in_off = static_cast<int64_t>(h) * in_head_stride +
                                   static_cast<int64_t>(tok) * in_tok_stride + d;
            kv = convert_elem<HOT_T, IN_T>(k_cur[in_off]);
            vv = convert_elem<HOT_T, IN_T>(v_cur[in_off]);
        } else {
            kv = from_f32<HOT_T>(0.0f);
            vv = from_f32<HOT_T>(0.0f);
        }

        const int64_t dst_off = static_cast<int64_t>(h) * stride_h_dst +
                                static_cast<int64_t>(t) * D + d;
        dst_k[dst_off] = kv;
        dst_v[dst_off] = vv;
    }
}

// Vectorized 16-element (128-bit UVA INT8 load, 16x fewer scale loads, 2x128-bit HOT_T store)
// specialization for D % 16 == 0 and 16-byte aligned base pointers. Bit-identical to scalar.
template <typename HOT_T, typename IN_T>
__global__ void materialize_full_prefix_and_append_cur_vec16_kernel(
    const int8_t* __restrict__ cpu_k_dev,       // [H_kv, M, B, D] (16B aligned)
    const int8_t* __restrict__ cpu_v_dev,       // [H_kv, M, B, D] (16B aligned)
    const float*  __restrict__ cpu_k_scale_dev, // [H_kv, M, B]
    const float*  __restrict__ cpu_v_scale_dev, // [H_kv, M, B]
    const HOT_T*  __restrict__ hot_k,
    const HOT_T*  __restrict__ hot_v,
    const IN_T*   __restrict__ k_cur,
    const IN_T*   __restrict__ v_cur,
    HOT_T*        __restrict__ dst_k,           // [H_kv, total_kv_len, D] (16B aligned)
    HOT_T*        __restrict__ dst_v,           // [H_kv, total_kv_len, D] (16B aligned)
    int32_t H_kv,
    int32_t M,
    int32_t B,
    int32_t D,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t total_kv_len,
    int32_t full_prefix_tokens,
    int32_t open_slot,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int64_t in_head_stride,
    int64_t in_tok_stride
) {
    const int32_t D16 = D >> 4;
    const int64_t total_vecs = static_cast<int64_t>(H_kv) * total_kv_len * D16;
    const int64_t stride_h_dst = static_cast<int64_t>(total_kv_len) * D;
    const int32_t end_pos = start_pos + n_tokens;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vecs;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t d16 = static_cast<int32_t>(idx % D16);
        const int32_t d = d16 << 4;
        const int64_t ht = idx / D16;
        const int32_t t = static_cast<int32_t>(ht % total_kv_len);
        const int32_t h = static_cast<int32_t>(ht / total_kv_len);

        HOT_T out_k[16];
        HOT_T out_v[16];

        if (t < full_prefix_tokens) {
            const int32_t blk = t / B;
            const int32_t off = t - blk * B;
            const int64_t tok_idx = (static_cast<int64_t>(h) * M + blk) * B + off;
            const int64_t elem_idx = tok_idx * D + d;
            const uint4 k_pack = reinterpret_cast<const uint4*>(cpu_k_dev + elem_idx)[0];
            const uint4 v_pack = reinterpret_cast<const uint4*>(cpu_v_dev + elem_idx)[0];
            const float ks = cpu_k_scale_dev[tok_idx];
            const float vs = cpu_v_scale_dev[tok_idx];

            const uint32_t kw[4] = { k_pack.x, k_pack.y, k_pack.z, k_pack.w };
            const uint32_t vw[4] = { v_pack.x, v_pack.y, v_pack.z, v_pack.w };
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t ku = kw[w];
                const uint32_t vu = vw[w];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int8_t kb = static_cast<int8_t>((ku >> (b * 8)) & 0xFFu);
                    const int8_t vb = static_cast<int8_t>((vu >> (b * 8)) & 0xFFu);
                    out_k[w * 4 + b] = dequant_i8_to_hot<HOT_T>(kb, ks);
                    out_v[w * 4 + b] = dequant_i8_to_hot<HOT_T>(vb, vs);
                }
            }
        } else if (t < start_pos) {
            const int32_t off = t - full_prefix_tokens;
            const int64_t src_off = static_cast<int64_t>(h) * hot_head_stride +
                                    static_cast<int64_t>(open_slot) * hot_slot_stride +
                                    static_cast<int64_t>(off) * hot_tok_stride + d;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                out_k[i] = hot_k[src_off + i];
                out_v[i] = hot_v[src_off + i];
            }
        } else if (t < end_pos) {
            const int32_t tok = t - start_pos;
            const int64_t in_off = static_cast<int64_t>(h) * in_head_stride +
                                   static_cast<int64_t>(tok) * in_tok_stride + d;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                out_k[i] = convert_elem<HOT_T, IN_T>(k_cur[in_off + i]);
                out_v[i] = convert_elem<HOT_T, IN_T>(v_cur[in_off + i]);
            }
        } else {
            const HOT_T z = from_f32<HOT_T>(0.0f);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                out_k[i] = z;
                out_v[i] = z;
            }
        }

        const int64_t dst_off = static_cast<int64_t>(h) * stride_h_dst +
                                static_cast<int64_t>(t) * D + d;
        uint4 k_lo, k_hi, v_lo, v_hi;
        memcpy(&k_lo, &out_k[0], 16);
        memcpy(&k_hi, &out_k[8], 16);
        memcpy(&v_lo, &out_v[0], 16);
        memcpy(&v_hi, &out_v[8], 16);
        uint4* dst_k_v4 = reinterpret_cast<uint4*>(dst_k + dst_off);
        uint4* dst_v_v4 = reinterpret_cast<uint4*>(dst_v + dst_off);
        dst_k_v4[0] = k_lo;
        dst_k_v4[1] = k_hi;
        dst_v_v4[0] = v_lo;
        dst_v_v4[1] = v_hi;
    }
}

// Non-UVA fallback: dequantize one GPU-staged prefix tile `[tile_b_start .. tile_b_start + tile_n_blks)`
// into `[H_kv, total_kv_len, D]` scratch K/V.
template <typename HOT_T>
__global__ void dequant_prefix_tile_to_scratch_kernel(
    const int8_t* __restrict__ tile_k_i8,    // [H_kv, tile_n_blks, B, D]
    const int8_t* __restrict__ tile_v_i8,    // [H_kv, tile_n_blks, B, D]
    const float*  __restrict__ tile_k_scale, // [H_kv, tile_n_blks, B]
    const float*  __restrict__ tile_v_scale, // [H_kv, tile_n_blks, B]
    HOT_T*        __restrict__ dst_k,        // [H_kv, total_kv_len, D]
    HOT_T*        __restrict__ dst_v,        // [H_kv, total_kv_len, D]
    int32_t H_kv,
    int32_t tile_n_blks,
    int32_t tile_tok_start,
    int32_t B,
    int32_t D,
    int32_t total_kv_len
) {
    const int32_t tile_tokens = tile_n_blks * B;
    const int64_t total_elems = static_cast<int64_t>(H_kv) * tile_tokens * D;
    const int64_t stride_h_dst = static_cast<int64_t>(total_kv_len) * D;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t d = static_cast<int32_t>(idx % D);
        const int64_t ht = idx / D;
        const int32_t lt = static_cast<int32_t>(ht % tile_tokens);
        const int32_t h = static_cast<int32_t>(ht / tile_tokens);

        const int64_t tok_idx = static_cast<int64_t>(h) * tile_tokens + lt;
        const int64_t elem_idx = tok_idx * D + d;
        const float ks = tile_k_scale[tok_idx];
        const float vs = tile_v_scale[tok_idx];

        const int64_t dst_off = static_cast<int64_t>(h) * stride_h_dst +
                                static_cast<int64_t>(tile_tok_start + lt) * D + d;
        dst_k[dst_off] = dequant_i8_to_hot<HOT_T>(tile_k_i8[elem_idx], ks);
        dst_v[dst_off] = dequant_i8_to_hot<HOT_T>(tile_v_i8[elem_idx], vs);
    }
}

// UVA WHT-INT4 prefix dequantizer: dequantizes `[0 .. full_prefix_tokens)` from pinned host
// WHT-INT4 UVA into `[H_kv, total_kv_len, D_CONST]` scratch K/V (1 warp per token, zero SMEM).
// Paired with `materialize_tail_and_cur_kernel` for `[full_prefix_tokens .. total_kv_len)`.
template <typename HOT_T, int D_CONST>
__global__ void dequant_prefix_uva_wht_int4_to_scratch_kernel(
    const int8_t* __restrict__ cpu_k_dev,       // [H_kv, M, B, D_CONST/2]
    const int8_t* __restrict__ cpu_v_dev,       // [H_kv, M, B, D_CONST/2]
    const float*  __restrict__ cpu_k_scale_dev, // [H_kv, M, B]
    const float*  __restrict__ cpu_v_scale_dev, // [H_kv, M, B]
    const float*  __restrict__ wht_signs,       // [D_CONST]
    HOT_T*        __restrict__ dst_k,           // [H_kv, total_kv_len, D_CONST]
    HOT_T*        __restrict__ dst_v,           // [H_kv, total_kv_len, D_CONST]
    int32_t H_kv,
    int32_t M,
    int32_t B,
    int32_t full_prefix_tokens,
    int32_t total_kv_len
) {
    if (full_prefix_tokens <= 0) return;
    constexpr int32_t D_HALF = D_CONST / 2;
    const int64_t total_toks = static_cast<int64_t>(H_kv) * full_prefix_tokens;
    const int64_t stride_h_dst = static_cast<int64_t>(total_kv_len) * D_CONST;
    const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t warps_per_cta = static_cast<int64_t>(blockDim.x >> 5);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * warps_per_cta;
    const uint8_t* cpu_k_u8 = reinterpret_cast<const uint8_t*>(cpu_k_dev);
    const uint8_t* cpu_v_u8 = reinterpret_cast<const uint8_t*>(cpu_v_dev);

    for (int64_t tok_global = static_cast<int64_t>(blockIdx.x) * warps_per_cta + warp_in_cta;
         tok_global < total_toks;
         tok_global += total_warps) {
        const int32_t h = static_cast<int32_t>(tok_global / full_prefix_tokens);
        const int32_t t = static_cast<int32_t>(tok_global - static_cast<int64_t>(h) * full_prefix_tokens);
        const int32_t blk = t / B;
        const int32_t off = t - blk * B;
        const int64_t src_tok_idx = (static_cast<int64_t>(h) * M + blk) * B + off;
        const int64_t dst_base = static_cast<int64_t>(h) * stride_h_dst + static_cast<int64_t>(t) * D_CONST;

        dequantize_token_from_wht_int4_warp<HOT_T, D_CONST>(
            cpu_k_u8 + src_tok_idx * D_HALF,
            cpu_v_u8 + src_tok_idx * D_HALF,
            cpu_k_scale_dev[src_tok_idx],
            cpu_v_scale_dev[src_tok_idx],
            wht_signs,
            dst_k + dst_base,
            dst_v + dst_base,
            lane
        );
    }
}

// Non-UVA fallback: dequantize one GPU-staged WHT-INT4 prefix tile -> `[H_kv, total_kv_len, D_CONST]`
template <typename HOT_T, int D_CONST>
__global__ void dequant_prefix_tile_wht_int4_to_scratch_kernel(
    const int8_t* __restrict__ tile_k_i8,    // [H_kv, tile_n_blks, B, D_CONST/2]
    const int8_t* __restrict__ tile_v_i8,    // [H_kv, tile_n_blks, B, D_CONST/2]
    const float*  __restrict__ tile_k_scale, // [H_kv, tile_n_blks, B]
    const float*  __restrict__ tile_v_scale, // [H_kv, tile_n_blks, B]
    const float*  __restrict__ wht_signs,    // [D_CONST]
    HOT_T*        __restrict__ dst_k,        // [H_kv, total_kv_len, D_CONST]
    HOT_T*        __restrict__ dst_v,        // [H_kv, total_kv_len, D_CONST]
    int32_t H_kv,
    int32_t tile_n_blks,
    int32_t tile_tok_start,
    int32_t B,
    int32_t total_kv_len
) {
    const int32_t tile_tokens = tile_n_blks * B;
    if (tile_tokens <= 0) return;
    constexpr int32_t D_HALF = D_CONST / 2;
    const int64_t total_toks = static_cast<int64_t>(H_kv) * tile_tokens;
    const int64_t stride_h_dst = static_cast<int64_t>(total_kv_len) * D_CONST;
    const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t warps_per_cta = static_cast<int64_t>(blockDim.x >> 5);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * warps_per_cta;
    const uint8_t* tile_k_u8 = reinterpret_cast<const uint8_t*>(tile_k_i8);
    const uint8_t* tile_v_u8 = reinterpret_cast<const uint8_t*>(tile_v_i8);

    for (int64_t tok_global = static_cast<int64_t>(blockIdx.x) * warps_per_cta + warp_in_cta;
         tok_global < total_toks;
         tok_global += total_warps) {
        const int32_t h = static_cast<int32_t>(tok_global / tile_tokens);
        const int32_t lt = static_cast<int32_t>(tok_global - static_cast<int64_t>(h) * tile_tokens);
        const int64_t dst_base = static_cast<int64_t>(h) * stride_h_dst +
                                 static_cast<int64_t>(tile_tok_start + lt) * D_CONST;

        dequantize_token_from_wht_int4_warp<HOT_T, D_CONST>(
            tile_k_u8 + tok_global * D_HALF,
            tile_v_u8 + tok_global * D_HALF,
            tile_k_scale[tok_global],
            tile_v_scale[tok_global],
            wht_signs,
            dst_k + dst_base,
            dst_v + dst_base,
            lane
        );
    }
}

// Non-UVA fallback: materialize open-tail `[full_prefix_tokens .. start_pos)`,
// current chunk `[start_pos .. start_pos + n_tokens)`, and zero pad `[start_pos + n_tokens .. total_kv_len)`.
template <typename HOT_T, typename IN_T>
__global__ void materialize_tail_and_cur_kernel(
    const HOT_T* __restrict__ hot_k,
    const HOT_T* __restrict__ hot_v,
    const IN_T*  __restrict__ k_cur,
    const IN_T*  __restrict__ v_cur,
    HOT_T*       __restrict__ dst_k, // [H_kv, total_kv_len, D]
    HOT_T*       __restrict__ dst_v, // [H_kv, total_kv_len, D]
    int32_t H_kv,
    int32_t D,
    int32_t full_prefix_tokens,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t total_kv_len,
    int32_t open_slot,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int64_t in_head_stride,
    int64_t in_tok_stride
) {
    const int32_t rem_tokens = total_kv_len - full_prefix_tokens;
    if (rem_tokens <= 0) return;
    const int64_t total_elems = static_cast<int64_t>(H_kv) * rem_tokens * D;
    const int64_t stride_h_dst = static_cast<int64_t>(total_kv_len) * D;
    const int32_t end_pos = start_pos + n_tokens;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t d = static_cast<int32_t>(idx % D);
        const int64_t ht = idx / D;
        const int32_t rel_t = static_cast<int32_t>(ht % rem_tokens);
        const int32_t h = static_cast<int32_t>(ht / rem_tokens);
        const int32_t t = full_prefix_tokens + rel_t;

        HOT_T kv;
        HOT_T vv;
        if (t < start_pos) {
            const int32_t off = t - full_prefix_tokens;
            const int64_t src_off = static_cast<int64_t>(h) * hot_head_stride +
                                    static_cast<int64_t>(open_slot) * hot_slot_stride +
                                    static_cast<int64_t>(off) * hot_tok_stride + d;
            kv = hot_k[src_off];
            vv = hot_v[src_off];
        } else if (t < end_pos) {
            const int32_t tok = t - start_pos;
            const int64_t in_off = static_cast<int64_t>(h) * in_head_stride +
                                   static_cast<int64_t>(tok) * in_tok_stride + d;
            kv = convert_elem<HOT_T, IN_T>(k_cur[in_off]);
            vv = convert_elem<HOT_T, IN_T>(v_cur[in_off]);
        } else {
            kv = from_f32<HOT_T>(0.0f);
            vv = from_f32<HOT_T>(0.0f);
        }

        const int64_t dst_off = static_cast<int64_t>(h) * stride_h_dst +
                                static_cast<int64_t>(t) * D + d;
        dst_k[dst_off] = kv;
        dst_v[dst_off] = vv;
    }
}

// ----------------------------------------------------------------------------
// 7. GQA-Aware FP16 Attention Mask Builder for Unmodified `ggml_flash_attn_ext`
// ----------------------------------------------------------------------------
// Grid: (mask_heads), Block: 256
// `ggml_flash_attn_ext` indexes the mask head as `iq2 % mask->ne[2]` (NOT `iq2 / G`).
// - Shared mode (`mask_heads == 1`, default when `layer_retrieval_head_masks` is empty):
//   All KV heads share identical slot occupancy, so we read head 0 and emit
//   C row-major [1, mask_n_q_pad, W * B] <=> ggml ne = [W * B, mask_n_q_pad, 1, 1]
//   (unlocks `gqa_opt_applies == true` for D=512 MMA FlashAttention and indexed bias).
// - Per-head mode (`mask_heads == H_q`, when `layer_retrieval_head_masks` is active):
//   Expand KV head `h_kv = iq / G` across all `H_q` query heads:
//   C row-major [H_q, mask_n_q_pad, W * B] <=> ggml ne = [W * B, mask_n_q_pad, H_q, 1].
__global__ void build_hot_slab_mask_f16_kernel(
    const int32_t* __restrict__ gpu_to_cpu,  // [H_kv, W]
    __half* __restrict__ mask_f16,           // [mask_heads, mask_n_q_pad, W * B]
    int32_t mask_heads,
    int32_t H_q,
    int32_t H_kv,
    int32_t W,
    int32_t B,
    int32_t mask_n_q_pad,
    int32_t seq_len,
    const int32_t* __restrict__ d_seq_len_ptr
) {
    int32_t iq = static_cast<int32_t>(blockIdx.x);
    if (iq >= mask_heads) return;

    if (d_seq_len_ptr != nullptr) {
        seq_len = *d_seq_len_ptr;
    }

    int32_t h_kv = 0;
    if (mask_heads > 1) {
        int32_t G = H_q / H_kv;
        h_kv = iq / G;
    }
    int32_t kv_len = W * B;
    int32_t open_blk = (seq_len > 0) ? ((seq_len - 1) / B) : -1;
    int32_t open_valid = (seq_len > 0) ? (seq_len - open_blk * B) : 0;

    const int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h_kv) * W;
    __half* head_out = mask_f16 + static_cast<int64_t>(iq) * mask_n_q_pad * kv_len;

    __half h_zero = __float2half(0.0f);
    __half h_ninf = __float2half(-INFINITY);

    for (int32_t idx = threadIdx.x; idx < kv_len; idx += blockDim.x) {
        int32_t slot = idx / B;
        int32_t off = idx - slot * B;
        int32_t blk = g2c[slot];
        bool valid = (blk >= 0) && ((blk != open_blk) || (off < open_valid));
        __half val = valid ? h_zero : h_ninf;
        if (mask_n_q_pad == 1) {
            // Single-token decode fast path: 1 row per mask head (saves 64x mask VRAM & writes)
            head_out[idx] = val;
        } else {
            for (int32_t r = 0; r < mask_n_q_pad; ++r) {
                head_out[static_cast<int64_t>(r) * kv_len + idx] = val;
            }
        }
    }
}

// CUDA-graph-safe indexed relative-position table builder for Inkling 2 / relative-bias models.
// Grid: (1), Block: 256
// Writes `hot_rel_pos[W * B]` (int32_t, ggml ne = [W * B, 1]):
//   - Sparse slots `slot in [sink_blocks, lstart)` -> `n_relative_extent` (head-invariant overflow bin)
//   - Sink + local-ring + open-block slots -> head-0 `blk = gpu_to_cpu[slot]`; if unfilled or past
//     `open_valid` on `open_blk`, writes `n_relative_extent`; otherwise `dist = (seq_len - 1) - (blk*B + off)`
//     clamped to `n_relative_extent` whenever `dist < 0 || dist >= n_relative_extent`.
__global__ void build_hot_rel_pos_kernel(
    const int32_t* __restrict__ gpu_to_cpu,   // [H_kv, W] (head 0 read for head-invariant sink + local)
    int32_t* __restrict__ hot_rel_pos,        // [W * B]
    int32_t W,
    int32_t B,
    int32_t sink_blocks,
    int32_t lstart,
    int32_t n_relative_extent,
    int32_t seq_len,
    const int32_t* __restrict__ d_seq_len_ptr
) {
    if (d_seq_len_ptr != nullptr) {
        seq_len = *d_seq_len_ptr;
    }

    const int32_t kv_len = W * B;
    const int32_t q_pos = seq_len - 1;
    const int32_t open_blk = (seq_len > 0) ? ((seq_len - 1) / B) : -1;
    const int32_t open_valid = (seq_len > 0) ? (seq_len - open_blk * B) : 0;

    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < kv_len; idx += static_cast<int32_t>(blockDim.x)) {
        if (seq_len <= 0) {
            hot_rel_pos[idx] = n_relative_extent;
            continue;
        }
        const int32_t slot = idx / B;
        const int32_t off = idx - slot * B;
        if (slot >= sink_blocks && slot < lstart) {
            hot_rel_pos[idx] = n_relative_extent;
            continue;
        }
        const int32_t blk = gpu_to_cpu[slot];
        if (blk < 0 || (blk == open_blk && off >= open_valid)) {
            hot_rel_pos[idx] = n_relative_extent;
            continue;
        }
        const int32_t tok_pos = blk * B + off;
        const int32_t dist = q_pos - tok_pos;
        hot_rel_pos[idx] = (dist >= 0 && dist < n_relative_extent) ? dist : n_relative_extent;
    }
}

// ----------------------------------------------------------------------------
// 7b. Truncation Helpers: Re-seed Hot Slab, Zero Tail & Recompute Extrema, Zero Stale Index
// ----------------------------------------------------------------------------

// Grid: (H_kv), Block: 256
__global__ void apply_reseeded_tables_kernel(
    const int32_t* __restrict__ gpu_to_cpu,   // [H_kv, W] (already populated)
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M] (pre-filled with -1)
    int64_t* __restrict__ last_selected_step, // [H_kv, W] (pre-zeroed)
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int64_t step
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;
    const int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
    int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
    int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
    for (int32_t s = static_cast<int32_t>(threadIdx.x); s < W; s += static_cast<int32_t>(blockDim.x)) {
        int32_t blk = g2c[s];
        if (blk >= 0 && blk < M) {
            c2g[blk] = s;
            lrs[s] = step;
        }
    }
}

// Grid: (W, H_kv), Block: 256 — UVA fast path for re-seeding hot slab from pinned host INT8
template <typename F>
__global__ void reseed_hot_slab_uva_kernel(
    const int8_t* __restrict__ cpu_k,
    const int8_t* __restrict__ cpu_v,
    const float*  __restrict__ cpu_k_scale,
    const float*  __restrict__ cpu_v_scale,
    const int32_t* __restrict__ gpu_to_cpu,
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int32_t H_kv,
    int32_t M,
    int32_t max_valid_blk,
    int32_t W,
    int32_t B,
    int32_t D,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t slot = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;

    int32_t src_b = gpu_to_cpu[static_cast<int64_t>(h) * W + slot];
    if (src_b < 0 || src_b >= M || src_b >= max_valid_blk) return;

    int64_t block_elems = static_cast<int64_t>(B) * D;
    int64_t src_blk_idx = static_cast<int64_t>(h) * M + src_b;
    const int8_t* src_k = cpu_k + src_blk_idx * block_elems;
    const int8_t* src_v = cpu_v + src_blk_idx * block_elems;
    const float* sk_ptr = cpu_k_scale + src_blk_idx * B;
    const float* sv_ptr = cpu_v_scale + src_blk_idx * B;

    int64_t dst_base = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(slot) * hot_slot_stride;
    F* dst_k_base = hot_k + dst_base;
    F* dst_v_base = hot_v + dst_base;

    if ((D & 3) == 0 &&
        (((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v)) & 3u) == 0u)) {
        int64_t vecs = block_elems >> 2;
        const uint32_t* sk4 = reinterpret_cast<const uint32_t*>(src_k);
        const uint32_t* sv4 = reinterpret_cast<const uint32_t*>(src_v);
        for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
            int64_t base = v << 2;
            int64_t tok = base / D;
            int64_t d0 = base - tok * D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];

            uint32_t pk = sk4[v];
            uint32_t pv = sv4[v];
            int8_t ck[4];
            int8_t cv[4];
            memcpy(ck, &pk, sizeof(ck));
            memcpy(cv, &pv, sizeof(cv));

            int64_t dst_off = tok * hot_tok_stride + d0;
            dst_k_base[dst_off + 0] = from_f32<F>(static_cast<float>(ck[0]) * ks);
            dst_k_base[dst_off + 1] = from_f32<F>(static_cast<float>(ck[1]) * ks);
            dst_k_base[dst_off + 2] = from_f32<F>(static_cast<float>(ck[2]) * ks);
            dst_k_base[dst_off + 3] = from_f32<F>(static_cast<float>(ck[3]) * ks);

            dst_v_base[dst_off + 0] = from_f32<F>(static_cast<float>(cv[0]) * vs);
            dst_v_base[dst_off + 1] = from_f32<F>(static_cast<float>(cv[1]) * vs);
            dst_v_base[dst_off + 2] = from_f32<F>(static_cast<float>(cv[2]) * vs);
            dst_v_base[dst_off + 3] = from_f32<F>(static_cast<float>(cv[3]) * vs);
        }
    } else {
        for (int64_t idx = threadIdx.x; idx < block_elems; idx += blockDim.x) {
            int64_t tok = idx / D;
            int64_t d = idx - tok * D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];
            int64_t dst_off = tok * hot_tok_stride + d;
            dst_k_base[dst_off] = from_f32<F>(static_cast<float>(src_k[idx]) * ks);
            dst_v_base[dst_off] = from_f32<F>(static_cast<float>(src_v[idx]) * vs);
        }
    }
}

// Grid: (W, H_kv), Block: 256 (8 warps) — UVA fast path for re-seeding hot slab from pinned host WHT-INT4
template <typename F, int D_CONST>
__global__ void reseed_hot_slab_uva_wht_int4_kernel(
    const int8_t* __restrict__ cpu_k,
    const int8_t* __restrict__ cpu_v,
    const float*  __restrict__ cpu_k_scale,
    const float*  __restrict__ cpu_v_scale,
    const float*  __restrict__ wht_signs,
    const int32_t* __restrict__ gpu_to_cpu,
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int32_t H_kv,
    int32_t M,
    int32_t max_valid_blk,
    int32_t W,
    int32_t B,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t slot = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;

    int32_t src_b = gpu_to_cpu[static_cast<int64_t>(h) * W + slot];
    if (src_b < 0 || src_b >= M || src_b >= max_valid_blk) return;

    constexpr int32_t D_HALF = D_CONST / 2;
    int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
    int64_t src_blk_idx = static_cast<int64_t>(h) * M + src_b;
    const uint8_t* src_k = reinterpret_cast<const uint8_t*>(cpu_k) + src_blk_idx * block_bytes;
    const uint8_t* src_v = reinterpret_cast<const uint8_t*>(cpu_v) + src_blk_idx * block_bytes;
    const float* sk_ptr = cpu_k_scale + src_blk_idx * B;
    const float* sv_ptr = cpu_v_scale + src_blk_idx * B;

    int64_t dst_base = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(slot) * hot_slot_stride;
    F* dst_k_base = hot_k + dst_base;
    F* dst_v_base = hot_v + dst_base;

    int warp_id = static_cast<int>(threadIdx.x) >> 5;
    int lane = static_cast<int>(threadIdx.x) & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_from_wht_int4_warp<F, D_CONST>(
            src_k + static_cast<int64_t>(tok) * D_HALF,
            src_v + static_cast<int64_t>(tok) * D_HALF,
            sk_ptr[tok],
            sv_ptr[tok],
            wht_signs,
            dst_k_base + static_cast<int64_t>(tok) * hot_tok_stride,
            dst_v_base + static_cast<int64_t>(tok) * hot_tok_stride,
            lane
        );
    }
}

// Grid: (H_kv), Block: 256 (8 warps) — Pure-GPU fast rollback for Case 1 (same open block)
// AND Case 1b (1-block boundary rollback, `cur_open_blk == new_last_blk + 1`), reading `*d_seq_len`
// directly on device with ZERO host syncs and ZERO full-slab wipes/re-downloads!
// Preserves 100% of sparse slots and restores the single evicted local-ring block from pinned host UVA
// (or moves it if already resident in a sparse slot) so the bijection stays exact.
// deliberate: on a 1-block boundary rollback, `prev_blk` is restored in lossless FP16/BF16 from `r_slot`
// whenever `local_blocks >= 2`, while the single evicted oldest ring block (`restore_blk`, or `prev_blk`
// when `local_blocks == 1`) is dequantized from pinned host INT8/WHT-INT4 rather than maintaining a
// duplicate FP16 backup slab — matching `truncate_layer` Case 2 and BasinKV's cold-KV representation.
template <typename F, bool HOST_WHT_INT4 = false, int D_CONST = 0>
__global__ void rollback_one_block_uva_kernel(
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    const int8_t* __restrict__ cpu_k_dev,
    const int8_t* __restrict__ cpu_v_dev,
    const float*  __restrict__ cpu_k_scale_dev,
    const float*  __restrict__ cpu_v_scale_dev,
    const float*  __restrict__ wht_signs,
    float* __restrict__ tail_k_min,           // [H_kv, D] or nullptr (shared layer)
    float* __restrict__ tail_k_max,           // [H_kv, D] or nullptr (shared layer)
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    const int32_t* __restrict__ d_seq_len,    // [1] current seq_len on device
    const int64_t* __restrict__ d_step,       // [1] current step on device
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D_arg,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t lstart,
    uint64_t retrieval_head_mask,
    int32_t local_only_blocks,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t new_seq_len
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    const int32_t cur_len = *d_seq_len;
    if (new_seq_len <= 0 || new_seq_len >= cur_len) return;

    const int32_t D = HOST_WHT_INT4 ? D_CONST : D_arg;
    const int32_t cur_open_blk = (cur_len - 1) / B;
    const int32_t new_last_blk = (new_seq_len - 1) / B;
    const int32_t open_valid   = new_seq_len - new_last_blk * B;  // in [1 .. B]
    if (cur_open_blk < new_last_blk || cur_open_blk > new_last_blk + 1) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t head_base = static_cast<int64_t>(h) * hot_head_stride;
    const int64_t block_elems = static_cast<int64_t>(B) * D;
    const F zf = from_f32<F>(0.0f);
    const bool track_tail = (tail_k_min != nullptr);

    auto recompute_tail_and_zero = [&](int32_t slot) {
        const int64_t s_base = head_base + static_cast<int64_t>(slot) * hot_slot_stride;
        float* tmin = track_tail ? (tail_k_min + static_cast<int64_t>(h) * D) : nullptr;
        float* tmax = track_tail ? (tail_k_max + static_cast<int64_t>(h) * D) : nullptr;
        for (int32_t d = tid; d < D; d += static_cast<int32_t>(blockDim.x)) {
            if (track_tail) {
                float mn = INFINITY;
                float mx = -INFINITY;
                for (int32_t t = 0; t < open_valid; ++t) {
                    float fk = to_f32(hot_k[s_base + static_cast<int64_t>(t) * hot_tok_stride + d]);
                    if (fk < mn) mn = fk;
                    if (fk > mx) mx = fk;
                }
                tmin[d] = (open_valid > 0) ? mn : 0.0f;
                tmax[d] = (open_valid > 0) ? mx : 0.0f;
            }
            for (int32_t t = open_valid; t < B; ++t) {
                const int64_t off = s_base + static_cast<int64_t>(t) * hot_tok_stride + d;
                hot_k[off] = zf;
                hot_v[off] = zf;
            }
        }
    };

    auto uva_load_block_to_slot = [&](int32_t src_b, int32_t dst_slot) {
        if (src_b < 0 || src_b >= M || dst_slot < 0 || dst_slot >= W) return;
        const int64_t dst_base = head_base + static_cast<int64_t>(dst_slot) * hot_slot_stride;
        F* dst_k_base = hot_k + dst_base;
        F* dst_v_base = hot_v + dst_base;
        const int64_t src_blk_idx = static_cast<int64_t>(h) * M + src_b;
        const float* sk_ptr = cpu_k_scale_dev + src_blk_idx * B;
        const float* sv_ptr = cpu_v_scale_dev + src_blk_idx * B;
        if constexpr (HOST_WHT_INT4) {
            constexpr int32_t D_HALF = D_CONST / 2;
            const int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
            const uint8_t* src_k = reinterpret_cast<const uint8_t*>(cpu_k_dev) + src_blk_idx * block_bytes;
            const uint8_t* src_v = reinterpret_cast<const uint8_t*>(cpu_v_dev) + src_blk_idx * block_bytes;
            for (int32_t tok = warp_id; tok < B; tok += 8) {
                dequantize_token_from_wht_int4_warp<F, D_CONST>(
                    src_k + static_cast<int64_t>(tok) * D_HALF,
                    src_v + static_cast<int64_t>(tok) * D_HALF,
                    sk_ptr[tok], sv_ptr[tok], wht_signs,
                    dst_k_base + static_cast<int64_t>(tok) * hot_tok_stride,
                    dst_v_base + static_cast<int64_t>(tok) * hot_tok_stride,
                    lane);
            }
        } else {
            const int8_t* src_k = cpu_k_dev + src_blk_idx * block_elems;
            const int8_t* src_v = cpu_v_dev + src_blk_idx * block_elems;
            if ((D & 3) == 0 &&
                (((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v)) & 3u) == 0u)) {
                const int64_t vecs = block_elems >> 2;
                const uint32_t* sk4 = reinterpret_cast<const uint32_t*>(src_k);
                const uint32_t* sv4 = reinterpret_cast<const uint32_t*>(src_v);
                for (int64_t v = tid; v < vecs; v += static_cast<int64_t>(blockDim.x)) {
                    const int64_t base = v << 2;
                    const int64_t tok = base / D;
                    const int64_t d0 = base - tok * D;
                    const float ks = sk_ptr[tok];
                    const float vs = sv_ptr[tok];
                    const uint32_t pk = sk4[v];
                    const uint32_t pv = sv4[v];
                    int8_t ck[4], cv[4];
                    memcpy(ck, &pk, sizeof(ck));
                    memcpy(cv, &pv, sizeof(cv));
                    const int64_t dst_off = tok * hot_tok_stride + d0;
                    dst_k_base[dst_off + 0] = from_f32<F>(static_cast<float>(ck[0]) * ks);
                    dst_k_base[dst_off + 1] = from_f32<F>(static_cast<float>(ck[1]) * ks);
                    dst_k_base[dst_off + 2] = from_f32<F>(static_cast<float>(ck[2]) * ks);
                    dst_k_base[dst_off + 3] = from_f32<F>(static_cast<float>(ck[3]) * ks);
                    dst_v_base[dst_off + 0] = from_f32<F>(static_cast<float>(cv[0]) * vs);
                    dst_v_base[dst_off + 1] = from_f32<F>(static_cast<float>(cv[1]) * vs);
                    dst_v_base[dst_off + 2] = from_f32<F>(static_cast<float>(cv[2]) * vs);
                    dst_v_base[dst_off + 3] = from_f32<F>(static_cast<float>(cv[3]) * vs);
                }
            } else {
                for (int64_t idx = tid; idx < block_elems; idx += static_cast<int64_t>(blockDim.x)) {
                    const int64_t tok = idx / D;
                    const int64_t d = idx - tok * D;
                    const int64_t dst_off = tok * hot_tok_stride + d;
                    dst_k_base[dst_off] = from_f32<F>(static_cast<float>(src_k[idx]) * sk_ptr[tok]);
                    dst_v_base[dst_off] = from_f32<F>(static_cast<float>(src_v[idx]) * sv_ptr[tok]);
                }
            }
        }
    };

    // Case 1: Same active open block — zero [open_valid .. B) and recompute tail extrema
    if (cur_open_blk == new_last_blk) {
        const int32_t open_slot = (new_last_blk < sink_blocks) ? new_last_blk : (W - 1);
        recompute_tail_and_zero(open_slot);
        return;
    }

    // Case 1b: 1-block boundary rollback (cur_open_blk == new_last_blk + 1)
    const int32_t prev_blk = new_last_blk;
    int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
    int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
    int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
    const int64_t step = (d_step != nullptr) ? (*d_step) : 0;

    if (prev_blk < sink_blocks) {
        // prev_blk stayed in sink slot `prev_blk`; cur_open_blk occupied `cur_open_slot`.
        const int32_t cur_open_slot = (cur_open_blk < sink_blocks) ? cur_open_blk : (W - 1);
        const int64_t cur_base = head_base + static_cast<int64_t>(cur_open_slot) * hot_slot_stride;
        for (int64_t idx = tid; idx < block_elems; idx += static_cast<int64_t>(blockDim.x)) {
            const int64_t t = idx / D;
            const int64_t d = idx - t * D;
            const int64_t off = cur_base + t * hot_tok_stride + d;
            hot_k[off] = zf;
            hot_v[off] = zf;
        }
        recompute_tail_and_zero(prev_blk);
        __syncthreads();
        if (tid == 0) {
            if (g2c[cur_open_slot] == cur_open_blk) {
                g2c[cur_open_slot] = -1;
                lrs[cur_open_slot] = 0;
            }
            if (cur_open_blk >= 0 && cur_open_blk < M && c2g[cur_open_blk] == cur_open_slot) {
                c2g[cur_open_blk] = -1;
            }
            g2c[prev_blk] = prev_blk;
            c2g[prev_blk] = prev_blk;
            lrs[prev_blk] = step;
        }
        return;
    }

    // prev_blk >= sink_blocks: prev_blk was rotated from tail_slot (W - 1) into r_slot
    const bool is_ret = is_retrieval_head(retrieval_head_mask, h);
    const int32_t head_local_blocks = is_ret ? local_blocks : local_only_blocks;
    const int32_t head_lstart = is_ret ? lstart : (W - head_local_blocks);
    const int32_t ring_cap = head_local_blocks - 1;
    const int32_t tail_slot = W - 1;
    const int32_t r_slot = (ring_cap > 0)
        ? (head_lstart + ((prev_blk - sink_blocks) % ring_cap))
        : -1;

    // Step 1: Move prev_blk back into tail_slot [0..open_valid) and zero [open_valid..B)
    const int32_t r_slot_blk = (r_slot >= 0 && r_slot < W) ? g2c[r_slot] : -1;
    if (r_slot >= 0 && r_slot_blk == prev_blk) {
        const int64_t src_base = head_base + static_cast<int64_t>(r_slot) * hot_slot_stride;
        const int64_t dst_base = head_base + static_cast<int64_t>(tail_slot) * hot_slot_stride;
        const int64_t valid_elems = static_cast<int64_t>(open_valid) * D;
        for (int64_t idx = tid; idx < valid_elems; idx += static_cast<int64_t>(blockDim.x)) {
            const int64_t t = idx / D;
            const int64_t d = idx - t * D;
            const int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = hot_k[src_base + off];
            hot_v[dst_base + off] = hot_v[src_base + off];
        }
    } else {
        uva_load_block_to_slot(prev_blk, tail_slot);
    }
    __syncthreads();
    recompute_tail_and_zero(tail_slot);
    __syncthreads();

    // Step 2: Restore r_slot to `restore_blk = prev_blk - ring_cap` (or empty if ring wasn't full yet)
    if (r_slot >= 0 && r_slot < W) {
        const int32_t restore_blk = prev_blk - ring_cap;
        const int64_t r_base = head_base + static_cast<int64_t>(r_slot) * hot_slot_stride;
        if (restore_blk >= sink_blocks && restore_blk < M) {
            const int32_t old_s = c2g[restore_blk];
            if (old_s >= 0 && old_s < W && old_s != r_slot && old_s != tail_slot) {
                const int64_t old_base = head_base + static_cast<int64_t>(old_s) * hot_slot_stride;
                for (int64_t idx = tid; idx < block_elems; idx += static_cast<int64_t>(blockDim.x)) {
                    const int64_t t = idx / D;
                    const int64_t d = idx - t * D;
                    const int64_t off = t * hot_tok_stride + d;
                    hot_k[r_base + off] = hot_k[old_base + off];
                    hot_v[r_base + off] = hot_v[old_base + off];
                }
                __syncthreads();
                for (int64_t idx = tid; idx < block_elems; idx += static_cast<int64_t>(blockDim.x)) {
                    const int64_t t = idx / D;
                    const int64_t d = idx - t * D;
                    const int64_t off = t * hot_tok_stride + d;
                    hot_k[old_base + off] = zf;
                    hot_v[old_base + off] = zf;
                }
                __syncthreads();
                if (tid == 0) {
                    if (r_slot_blk >= 0 && r_slot_blk < M && r_slot_blk != prev_blk && r_slot_blk != restore_blk &&
                        c2g[r_slot_blk] == r_slot) {
                        c2g[r_slot_blk] = -1;
                    }
                    if (g2c[old_s] == restore_blk) {
                        g2c[old_s] = -1;
                        lrs[old_s] = 0;
                    }
                    g2c[r_slot] = restore_blk;
                    c2g[restore_blk] = r_slot;
                    lrs[r_slot] = step;
                }
            } else {
                if (old_s != r_slot) {
                    uva_load_block_to_slot(restore_blk, r_slot);
                }
                __syncthreads();
                if (tid == 0) {
                    if (r_slot_blk >= 0 && r_slot_blk < M && r_slot_blk != prev_blk && r_slot_blk != restore_blk &&
                        c2g[r_slot_blk] == r_slot) {
                        c2g[r_slot_blk] = -1;
                    }
                    g2c[r_slot] = restore_blk;
                    c2g[restore_blk] = r_slot;
                    lrs[r_slot] = step;
                }
            }
        } else {
            for (int64_t idx = tid; idx < block_elems; idx += static_cast<int64_t>(blockDim.x)) {
                const int64_t t = idx / D;
                const int64_t d = idx - t * D;
                const int64_t off = t * hot_tok_stride + d;
                hot_k[r_base + off] = zf;
                hot_v[r_base + off] = zf;
            }
            __syncthreads();
            if (tid == 0) {
                if (r_slot_blk >= 0 && r_slot_blk < M && r_slot_blk != prev_blk && c2g[r_slot_blk] == r_slot) {
                    c2g[r_slot_blk] = -1;
                }
                g2c[r_slot] = -1;
                lrs[r_slot] = 0;
            }
        }
    }

    // Step 3: Update page tables for cur_open_blk (unbind) and prev_blk (now at tail_slot)
    __syncthreads();
    if (tid == 0) {
        if (cur_open_blk >= 0 && cur_open_blk < M && c2g[cur_open_blk] == tail_slot) {
            c2g[cur_open_blk] = -1;
        }
        const int32_t old_prev_s = (prev_blk >= 0 && prev_blk < M) ? c2g[prev_blk] : -1;
        if (old_prev_s >= 0 && old_prev_s < W && old_prev_s != r_slot && old_prev_s != tail_slot &&
            g2c[old_prev_s] == prev_blk) {
            g2c[old_prev_s] = -1;
            lrs[old_prev_s] = 0;
        }
        g2c[tail_slot] = prev_blk;
        c2g[prev_blk] = tail_slot;
        lrs[tail_slot] = step;
    }
}

// Grid: (H_kv), Block: 256 — Zeroes open_slot tokens [open_valid .. B) and recomputes
// exact FP32 tail_k_min / tail_k_max strictly over [0 .. open_valid).
template <typename F>
__global__ void truncate_open_slot_and_recompute_tail_kernel(
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    float* __restrict__ tail_k_min, // [H_kv, D]
    float* __restrict__ tail_k_max, // [H_kv, D]
    int32_t H_kv,
    int32_t B,
    int32_t D,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t open_slot,
    int32_t open_valid
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    int64_t slot_base = static_cast<int64_t>(h) * hot_head_stride +
                        static_cast<int64_t>(open_slot) * hot_slot_stride;
    const bool track_tail = (tail_k_min != nullptr);
    float* tmin = track_tail ? (tail_k_min + static_cast<int64_t>(h) * D) : nullptr;
    float* tmax = track_tail ? (tail_k_max + static_cast<int64_t>(h) * D) : nullptr;
    F zf = from_f32<F>(0.0f);

    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D; d += static_cast<int32_t>(blockDim.x)) {
        if (track_tail) {
            float mn = INFINITY;
            float mx = -INFINITY;
            for (int32_t t = 0; t < open_valid; ++t) {
                float fk = to_f32(hot_k[slot_base + static_cast<int64_t>(t) * hot_tok_stride + d]);
                if (fk < mn) mn = fk;
                if (fk > mx) mx = fk;
            }
            tmin[d] = (open_valid > 0) ? mn : 0.0f;
            tmax[d] = (open_valid > 0) ? mx : 0.0f;
        }

        for (int32_t t = open_valid; t < B; ++t) {
            int64_t off = slot_base + static_cast<int64_t>(t) * hot_tok_stride + d;
            hot_k[off] = zf;
            hot_v[off] = zf;
        }
    }
}

// Grid: (n_blks, H_kv), Block: 256 — Zeroes stale GPU SphereIndex entries for truncated blocks [b_start .. b_start+n_blks)
__global__ void zero_sphere_index_range_kernel(
    uint8_t* __restrict__ sphere_packed,
    float*   __restrict__ sphere_scale,
    __half*  __restrict__ sphere_radii,
    int32_t H_kv,
    int32_t M,
    int32_t D,
    int32_t b_start,
    int32_t n_blks,
    const int32_t* __restrict__ d_seq_len_ptr = nullptr,
    int32_t new_seq_len = 0,
    int32_t B = 0
) {
    if (d_seq_len_ptr != nullptr) {
        const int32_t cur = *d_seq_len_ptr;
        if (new_seq_len <= 0 || cur <= new_seq_len) return;
        const int32_t cur_open_blk = (cur - 1) / B;
        const int32_t new_last_blk = (new_seq_len - 1) / B;
        if (cur_open_blk < new_last_blk || cur_open_blk > new_last_blk + 1) return;
    }
    int32_t rel_b = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    if (rel_b >= n_blks || h >= H_kv) return;
    int32_t blk = b_start + rel_b;
    if (blk < 0 || blk >= M) return;

    int64_t blk_idx = static_cast<int64_t>(h) * M + blk;
    int32_t d_half = D >> 1;
    uint8_t* p = sphere_packed + blk_idx * d_half;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < d_half; i += static_cast<int32_t>(blockDim.x)) {
        p[i] = 0u;
    }
    if (threadIdx.x == 0) {
        sphere_scale[blk_idx] = 0.0f;
        sphere_radii[blk_idx * 2 + 0] = __float2half(0.0f);
        sphere_radii[blk_idx * 2 + 1] = __float2half(0.0f);
    }
}

// Grid: (n_blks, H_kv), Block: 256 — Zeroes stale GPU Quest index entries for truncated blocks [b_start .. b_start+n_blks)
__global__ void zero_quest_index_range_kernel(
    int8_t* __restrict__ idx_k_min,
    int8_t* __restrict__ idx_k_max,
    float*  __restrict__ idx_k_min_scale,
    float*  __restrict__ idx_k_max_scale,
    int32_t H_kv,
    int32_t M,
    int32_t D,
    int32_t b_start,
    int32_t n_blks,
    const int32_t* __restrict__ d_seq_len_ptr = nullptr,
    int32_t new_seq_len = 0,
    int32_t B = 0
) {
    if (d_seq_len_ptr != nullptr) {
        const int32_t cur = *d_seq_len_ptr;
        if (new_seq_len <= 0 || cur <= new_seq_len) return;
        const int32_t cur_open_blk = (cur - 1) / B;
        const int32_t new_last_blk = (new_seq_len - 1) / B;
        if (cur_open_blk < new_last_blk || cur_open_blk > new_last_blk + 1) return;
    }
    int32_t rel_b = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    if (rel_b >= n_blks || h >= H_kv) return;
    int32_t blk = b_start + rel_b;
    if (blk < 0 || blk >= M) return;

    int64_t blk_idx = static_cast<int64_t>(h) * M + blk;
    int8_t* kmn = idx_k_min + blk_idx * D;
    int8_t* kmx = idx_k_max + blk_idx * D;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D; d += static_cast<int32_t>(blockDim.x)) {
        kmn[d] = 0;
        kmx[d] = 0;
    }
    if (threadIdx.x == 0) {
        idx_k_min_scale[blk_idx] = 0.0f;
        idx_k_max_scale[blk_idx] = 0.0f;
    }
}

// ----------------------------------------------------------------------------
// Helper to fill int32 buffer with -1 on GPU
// ----------------------------------------------------------------------------
__global__ void fill_i32_kernel(int32_t* __restrict__ dst, int64_t n, int32_t val) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

inline void launch_fill_i32(int32_t* dst, int64_t n, int32_t val, cudaStream_t stream) {
    if (n <= 0) return;
    unsigned int threads = 256;
    unsigned int blocks = static_cast<unsigned int>((n + threads - 1) / threads);
    fill_i32_kernel<<<blocks, threads, 0, stream>>>(dst, n, val);
}

// ----------------------------------------------------------------------------
// Explicit Template Dispatch Helpers (avoids <<<...>>> in generic lambdas)
// ----------------------------------------------------------------------------

template <typename F>
inline void dispatch_flush_rotate(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const float* d_wht_signs,
    int8_t* cpu_k_dev,
    int8_t* cpu_v_dev,
    float* cpu_k_scale_dev,
    float* cpu_v_scale_dev,
    int32_t prev_slot,
    int32_t prev_blk,
    int32_t cpu_M,
    int32_t cpu_dst_blk,
    int32_t ring_slot,
    int32_t new_slot,
    int32_t new_blk,
    const int32_t* d_seq_len_ptr,
    const int64_t* d_step_ptr,
    uint64_t retrieval_head_mask,
    cudaStream_t stream
) {
    const unsigned int grid_x = static_cast<unsigned int>(cfg.n_head_kv);
    const bool is_wht4 = (cfg.host_quant == OasisHostQuantMode::WHT_INT4);
    const int32_t local_only_blocks = cfg.effective_local_only_blocks();
    if (cfg.index_mode == OasisIndexMode::SPHERE_INT4) {
        __half* radii_h = reinterpret_cast<__half*>(st.sphere_radii);
        #define LAUNCH_FLUSH_SPHERE(D_CONST, WHT4_FLAG)                                        \
            flush_rotate_zero_seal_sphere_kernel<F, D_CONST, WHT4_FLAG><<<grid_x, 256, 0, stream>>>( \
                reinterpret_cast<F*>(st.hot_k), reinterpret_cast<F*>(st.hot_v),                \
                cpu_k_dev, cpu_v_dev, cpu_k_scale_dev, cpu_v_scale_dev,                        \
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,                           \
                d_wht_signs, st.sphere_packed, st.sphere_scale, radii_h,                       \
                cfg.n_head_kv, cfg.resident_blocks(), cfg.max_blocks(), cfg.block_size,        \
                cfg.rope_dim, cfg.max_seq_len, cfg.sink_blocks, cfg.local_blocks,              \
                cfg.local_slot_start(),                                                        \
                cfg.hot_head_stride(), cfg.hot_slot_stride(), cfg.hot_tok_stride(),            \
                prev_slot, prev_blk, cpu_M, cpu_dst_blk, ring_slot, new_slot, new_blk,         \
                st.step, d_seq_len_ptr, d_step_ptr, retrieval_head_mask, local_only_blocks)
        if (is_wht4) {
            if (cfg.head_dim == 64)       { LAUNCH_FLUSH_SPHERE(64, true); }
            else if (cfg.head_dim == 128) { LAUNCH_FLUSH_SPHERE(128, true); }
            else if (cfg.head_dim == 192) { LAUNCH_FLUSH_SPHERE(192, true); }
            else if (cfg.head_dim == 256) { LAUNCH_FLUSH_SPHERE(256, true); }
            else if (cfg.head_dim == 320) { LAUNCH_FLUSH_SPHERE(320, true); }
            else if (cfg.head_dim == 512) { LAUNCH_FLUSH_SPHERE(512, true); }
        } else {
            if (cfg.head_dim == 64)       { LAUNCH_FLUSH_SPHERE(64, false); }
            else if (cfg.head_dim == 128) { LAUNCH_FLUSH_SPHERE(128, false); }
            else if (cfg.head_dim == 192) { LAUNCH_FLUSH_SPHERE(192, false); }
            else if (cfg.head_dim == 256) { LAUNCH_FLUSH_SPHERE(256, false); }
            else if (cfg.head_dim == 320) { LAUNCH_FLUSH_SPHERE(320, false); }
            else if (cfg.head_dim == 512) { LAUNCH_FLUSH_SPHERE(512, false); }
        }
        #undef LAUNCH_FLUSH_SPHERE
        return;
    }

    if (is_wht4) {
        #define LAUNCH_FLUSH_QUEST_WHT4(D_CONST)                                               \
            flush_rotate_zero_seal_quest_wht_int4_kernel<F, D_CONST><<<grid_x, 256, 0, stream>>>( \
                reinterpret_cast<F*>(st.hot_k), reinterpret_cast<F*>(st.hot_v),                \
                cpu_k_dev, cpu_v_dev, cpu_k_scale_dev, cpu_v_scale_dev, d_wht_signs,           \
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,                           \
                st.tail_k_min, st.tail_k_max, st.idx_k_min, st.idx_k_max,                      \
                st.idx_k_min_scale, st.idx_k_max_scale,                                        \
                cfg.n_head_kv, cfg.resident_blocks(), cfg.max_blocks(), cfg.block_size,        \
                cfg.max_seq_len, cfg.sink_blocks, cfg.local_blocks, cfg.local_slot_start(),    \
                cfg.hot_head_stride(), cfg.hot_slot_stride(), cfg.hot_tok_stride(),            \
                prev_slot, prev_blk, cpu_M, cpu_dst_blk, ring_slot, new_slot, new_blk,         \
                st.step, d_seq_len_ptr, d_step_ptr, retrieval_head_mask, local_only_blocks)
        if (cfg.head_dim == 64)       { LAUNCH_FLUSH_QUEST_WHT4(64); }
        else if (cfg.head_dim == 128) { LAUNCH_FLUSH_QUEST_WHT4(128); }
        else if (cfg.head_dim == 192) { LAUNCH_FLUSH_QUEST_WHT4(192); }
        else if (cfg.head_dim == 256) { LAUNCH_FLUSH_QUEST_WHT4(256); }
        else if (cfg.head_dim == 320) { LAUNCH_FLUSH_QUEST_WHT4(320); }
        else if (cfg.head_dim == 512) { LAUNCH_FLUSH_QUEST_WHT4(512); }
        #undef LAUNCH_FLUSH_QUEST_WHT4
        return;
    }

    flush_rotate_zero_seal_rebind_kernel<F><<<grid_x, 256, 0, stream>>>(
        reinterpret_cast<F*>(st.hot_k),
        reinterpret_cast<F*>(st.hot_v),
        cpu_k_dev,
        cpu_v_dev,
        cpu_k_scale_dev,
        cpu_v_scale_dev,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        st.tail_k_min,
        st.tail_k_max,
        st.idx_k_min,
        st.idx_k_max,
        st.idx_k_min_scale,
        st.idx_k_max_scale,
        cfg.n_head_kv,
        cfg.resident_blocks(),
        cfg.max_blocks(),
        cfg.block_size,
        cfg.head_dim,
        cfg.max_seq_len,
        cfg.sink_blocks,
        cfg.local_blocks,
        cfg.local_slot_start(),
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride(),
        prev_slot,
        prev_blk,
        cpu_M,
        cpu_dst_blk,
        ring_slot,
        new_slot,
        new_blk,
        st.step,
        d_seq_len_ptr,
        d_step_ptr,
        retrieval_head_mask,
        local_only_blocks
    );
}

template <typename HOT_T, typename IN_T>
inline void dispatch_append_decode_dynamic(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const void* k_new_dev,
    const void* v_new_dev,
    cudaStream_t stream
) {
    append_decode_token_dynamic_kernel<HOT_T, IN_T><<<1, 256, 0, stream>>>(
        reinterpret_cast<HOT_T*>(st.hot_k),
        reinterpret_cast<HOT_T*>(st.hot_v),
        st.tail_k_min,
        st.tail_k_max,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        reinterpret_cast<const IN_T*>(k_new_dev),
        reinterpret_cast<const IN_T*>(v_new_dev),
        st.d_seq_len,
        st.d_step,
        cfg.n_head_kv,
        cfg.resident_blocks(),
        cfg.max_blocks(),
        cfg.block_size,
        cfg.head_dim,
        cfg.max_seq_len,
        cfg.sink_blocks,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride()
    );
}

template <typename HOT_T, typename IN_T>
inline void dispatch_append_decode(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const void* k_new_dev,
    const void* v_new_dev,
    int32_t blk,
    int32_t off,
    int32_t dst_slot,
    unsigned int blocks,
    unsigned int threads,
    cudaStream_t stream
) {
    append_decode_token_kernel<HOT_T, IN_T><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<HOT_T*>(st.hot_k),
        reinterpret_cast<HOT_T*>(st.hot_v),
        st.tail_k_min,
        st.tail_k_max,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        reinterpret_cast<const IN_T*>(k_new_dev),
        reinterpret_cast<const IN_T*>(v_new_dev),
        cfg.n_head_kv,
        cfg.resident_blocks(),
        cfg.max_blocks(),
        cfg.head_dim,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride(),
        blk,
        off,
        dst_slot,
        st.step
    );
}

template <typename HOT_T, typename IN_T>
inline void dispatch_append_partial(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const void* k_dev,
    const void* v_dev,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int32_t in_tok_start,
    int32_t blk,
    int32_t off_start,
    int32_t count,
    int32_t dst_slot,
    bool zero_tail,
    unsigned int blocks,
    unsigned int threads,
    cudaStream_t stream
) {
    append_partial_block_kernel<HOT_T, IN_T><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<HOT_T*>(st.hot_k),
        reinterpret_cast<HOT_T*>(st.hot_v),
        st.tail_k_min,
        st.tail_k_max,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        reinterpret_cast<const IN_T*>(k_dev),
        reinterpret_cast<const IN_T*>(v_dev),
        cfg.n_head_kv,
        cfg.resident_blocks(),
        cfg.max_blocks(),
        cfg.block_size,
        cfg.head_dim,
        in_head_stride,
        in_tok_stride,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride(),
        in_tok_start,
        blk,
        off_start,
        count,
        dst_slot,
        zero_tail,
        st.step
    );
}

template <typename IN_T>
inline void dispatch_prefill_full(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const float* d_wht_signs,
    int8_t* cpu_k_dev,
    int8_t* cpu_v_dev,
    float* cpu_k_scale_dev,
    float* cpu_v_scale_dev,
    int32_t cpu_M,
    const void* k_dev,
    const void* v_dev,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int32_t in_off,
    int32_t b_first,
    int32_t cpu_b_first,
    int32_t n_full,
    cudaStream_t stream
) {
    dim3 grid_full(static_cast<unsigned int>(n_full), static_cast<unsigned int>(cfg.n_head_kv));
    const bool is_wht4 = (cfg.host_quant == OasisHostQuantMode::WHT_INT4);
    if (cfg.index_mode == OasisIndexMode::SPHERE_INT4) {
        __half* radii_h = reinterpret_cast<__half*>(st.sphere_radii);
        #define LAUNCH_PREFILL_SPHERE(D_CONST, WHT4_FLAG)                                      \
            prefill_full_blocks_host_and_sphere_kernel<IN_T, D_CONST, WHT4_FLAG><<<grid_full, 256, 0, stream>>>( \
                reinterpret_cast<const IN_T*>(k_dev), reinterpret_cast<const IN_T*>(v_dev),    \
                cpu_k_dev, cpu_v_dev, cpu_k_scale_dev, cpu_v_scale_dev,                        \
                d_wht_signs, st.sphere_packed, st.sphere_scale, radii_h,                       \
                cfg.n_head_kv, cfg.max_blocks(), cpu_M, cfg.block_size, cfg.rope_dim,          \
                in_head_stride, in_tok_stride, in_off, b_first, cpu_b_first, n_full,           \
                st.retrieval_head_mask)
        if (is_wht4) {
            if (cfg.head_dim == 64)       { LAUNCH_PREFILL_SPHERE(64, true); }
            else if (cfg.head_dim == 128) { LAUNCH_PREFILL_SPHERE(128, true); }
            else if (cfg.head_dim == 192) { LAUNCH_PREFILL_SPHERE(192, true); }
            else if (cfg.head_dim == 256) { LAUNCH_PREFILL_SPHERE(256, true); }
            else if (cfg.head_dim == 320) { LAUNCH_PREFILL_SPHERE(320, true); }
            else if (cfg.head_dim == 512) { LAUNCH_PREFILL_SPHERE(512, true); }
        } else {
            if (cfg.head_dim == 64)       { LAUNCH_PREFILL_SPHERE(64, false); }
            else if (cfg.head_dim == 128) { LAUNCH_PREFILL_SPHERE(128, false); }
            else if (cfg.head_dim == 192) { LAUNCH_PREFILL_SPHERE(192, false); }
            else if (cfg.head_dim == 256) { LAUNCH_PREFILL_SPHERE(256, false); }
            else if (cfg.head_dim == 320) { LAUNCH_PREFILL_SPHERE(320, false); }
            else if (cfg.head_dim == 512) { LAUNCH_PREFILL_SPHERE(512, false); }
        }
        #undef LAUNCH_PREFILL_SPHERE
        return;
    }

    if (is_wht4) {
        #define LAUNCH_PREFILL_QUEST_WHT4(D_CONST)                                             \
            prefill_full_blocks_wht_int4_and_quest_kernel<IN_T, D_CONST><<<grid_full, 256, 0, stream>>>( \
                reinterpret_cast<const IN_T*>(k_dev), reinterpret_cast<const IN_T*>(v_dev),    \
                cpu_k_dev, cpu_v_dev, cpu_k_scale_dev, cpu_v_scale_dev, d_wht_signs,           \
                st.idx_k_min, st.idx_k_max, st.idx_k_min_scale, st.idx_k_max_scale,            \
                cfg.n_head_kv, cfg.max_blocks(), cpu_M, cfg.block_size,                        \
                in_head_stride, in_tok_stride, in_off, b_first, cpu_b_first, n_full,           \
                st.retrieval_head_mask)
        if (cfg.head_dim == 64)       { LAUNCH_PREFILL_QUEST_WHT4(64); }
        else if (cfg.head_dim == 128) { LAUNCH_PREFILL_QUEST_WHT4(128); }
        else if (cfg.head_dim == 192) { LAUNCH_PREFILL_QUEST_WHT4(192); }
        else if (cfg.head_dim == 256) { LAUNCH_PREFILL_QUEST_WHT4(256); }
        else if (cfg.head_dim == 320) { LAUNCH_PREFILL_QUEST_WHT4(320); }
        else if (cfg.head_dim == 512) { LAUNCH_PREFILL_QUEST_WHT4(512); }
        #undef LAUNCH_PREFILL_QUEST_WHT4
        return;
    }

    prefill_full_blocks_host_and_index_kernel<IN_T><<<grid_full, 256, 0, stream>>>(
        reinterpret_cast<const IN_T*>(k_dev),
        reinterpret_cast<const IN_T*>(v_dev),
        cpu_k_dev,
        cpu_v_dev,
        cpu_k_scale_dev,
        cpu_v_scale_dev,
        st.idx_k_min,
        st.idx_k_max,
        st.idx_k_min_scale,
        st.idx_k_max_scale,
        cfg.n_head_kv,
        cfg.max_blocks(),
        cpu_M,
        cfg.block_size,
        cfg.head_dim,
        in_head_stride,
        in_tok_stride,
        in_off,
        b_first,
        cpu_b_first,
        n_full,
        st.retrieval_head_mask
    );
}

template <typename HOT_T, typename IN_T>
inline void dispatch_prefill_populate(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const void* k_dev,
    const void* v_dev,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int32_t in_off,
    int32_t b_first,
    int32_t n_full,
    int32_t final_n_blks,
    int32_t trail,
    cudaStream_t stream
) {
    prefill_populate_hot_slab_kernel<HOT_T, IN_T><<<static_cast<unsigned int>(cfg.n_head_kv), 256, 0, stream>>>(
        reinterpret_cast<const IN_T*>(k_dev),
        reinterpret_cast<const IN_T*>(v_dev),
        reinterpret_cast<HOT_T*>(st.hot_k),
        reinterpret_cast<HOT_T*>(st.hot_v),
        st.tail_k_min,
        st.tail_k_max,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        cfg.n_head_kv,
        cfg.resident_blocks(),
        cfg.max_blocks(),
        cfg.block_size,
        cfg.head_dim,
        cfg.sink_blocks,
        cfg.sparse_blocks,
        cfg.local_blocks,
        in_head_stride,
        in_tok_stride,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride(),
        in_off,
        b_first,
        n_full,
        final_n_blks,
        trail,
        st.step,
        st.retrieval_head_mask,
        cfg.effective_local_only_blocks()
    );
}

template <typename Q_T>
inline void dispatch_quest_score(
    const OasisGgmlConfig& cfg,
    const OasisGgmlLayerState& st,
    const void* q_dev,
    float* scores_out_dev,
    int32_t elig_start,
    int32_t elig_end,
    const int32_t* d_seq_len_ptr,
    int32_t gqa_mode,
    cudaStream_t stream
) {
    const int32_t H_q = cfg.n_head_q;
    const int32_t H_kv = cfg.n_head_kv;
    const int32_t M = cfg.max_blocks();
    const int32_t B = cfg.block_size;
    const int32_t D = cfg.head_dim;
    const int32_t G = H_q / H_kv;
    const dim3 grid(static_cast<unsigned int>((M + 31) / 32), static_cast<unsigned int>(H_kv));
    const dim3 block(256);
    const Q_T* qp = reinterpret_cast<const Q_T*>(q_dev);

    if (D == 256 && G <= 8) {
        quest_score_int8_fast_kernel<Q_T, 256><<<grid, block, 0, stream>>>(
            qp, st.idx_k_min, st.idx_k_max, st.idx_k_min_scale, st.idx_k_max_scale,
            scores_out_dev, H_q, H_kv, M, B, cfg.local_blocks, elig_start, elig_end,
            d_seq_len_ptr, cfg.quest_alpha, gqa_mode, st.retrieval_head_mask
        );
    } else if (D == 128 && G <= 16) {
        quest_score_int8_fast_kernel<Q_T, 128><<<grid, block, 0, stream>>>(
            qp, st.idx_k_min, st.idx_k_max, st.idx_k_min_scale, st.idx_k_max_scale,
            scores_out_dev, H_q, H_kv, M, B, cfg.local_blocks, elig_start, elig_end,
            d_seq_len_ptr, cfg.quest_alpha, gqa_mode, st.retrieval_head_mask
        );
    } else {
        quest_score_int8_general_kernel<Q_T><<<grid, block, 0, stream>>>(
            qp, st.idx_k_min, st.idx_k_max, st.idx_k_min_scale, st.idx_k_max_scale,
            scores_out_dev, H_q, H_kv, M, B, cfg.local_blocks, D, elig_start, elig_end,
            d_seq_len_ptr, cfg.quest_alpha, gqa_mode, st.retrieval_head_mask
        );
    }
}

template <typename Q_T>
inline void dispatch_sphere_score(
    const OasisGgmlConfig& cfg,
    const OasisGgmlLayerState& st,
    const float* d_wht_signs,
    const void* q_dev,
    float* scores_out_dev,
    int32_t elig_start,
    int32_t elig_end,
    const int32_t* d_seq_len_ptr,
    int32_t gqa_mode,
    cudaStream_t stream
) {
    const int32_t H_q = cfg.n_head_q;
    const int32_t H_kv = cfg.n_head_kv;
    const int32_t M = cfg.max_blocks();
    const int32_t B = cfg.block_size;
    const int32_t D = cfg.head_dim;
    const dim3 grid(static_cast<unsigned int>((M + 63) / 64), static_cast<unsigned int>(H_kv));
    const dim3 block(256);
    const Q_T* qp = reinterpret_cast<const Q_T*>(q_dev);
    const __half* radii_h = reinterpret_cast<const __half*>(st.sphere_radii);

    #define LAUNCH_SPHERE_SCORE(D_CONST)                                                    \
        sphere_score_blocks_int4_kernel<Q_T, D_CONST><<<grid, block, 0, stream>>>(          \
            qp, st.sphere_packed, st.sphere_scale, radii_h, d_wht_signs, scores_out_dev,    \
            H_q, H_kv, M, B, cfg.local_blocks, cfg.rope_dim, elig_start, elig_end,          \
            d_seq_len_ptr, cfg.sphere_beta, gqa_mode, st.retrieval_head_mask)

    if (D == 64) {
        LAUNCH_SPHERE_SCORE(64);
    } else if (D == 128) {
        LAUNCH_SPHERE_SCORE(128);
    } else if (D == 192) {
        LAUNCH_SPHERE_SCORE(192);
    } else if (D == 256) {
        LAUNCH_SPHERE_SCORE(256);
    } else if (D == 320) {
        LAUNCH_SPHERE_SCORE(320);
    } else if (D == 512) {
        LAUNCH_SPHERE_SCORE(512);
    }
    #undef LAUNCH_SPHERE_SCORE
}

template <typename F>
inline void dispatch_uva_gather(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const float* d_wht_signs,
    int32_t eff_cap,
    cudaStream_t stream
) {
    if (eff_cap <= 0) return;
    dim3 gather_grid(static_cast<unsigned int>(cfg.n_head_kv * eff_cap));
    if (cfg.host_quant == OasisHostQuantMode::WHT_INT4) {
        #define LAUNCH_UVA_GATHER_WHT4(D_CONST)                                                \
            uva_gather_hot_slab_wht_int4_kernel<F, D_CONST><<<gather_grid, 256, 0, stream>>>(  \
                st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,  \
                d_wht_signs, reinterpret_cast<F*>(st.hot_k), reinterpret_cast<F*>(st.hot_v),   \
                st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid,                           \
                cfg.n_head_kv, eff_cap, cfg.max_blocks(), cfg.resident_blocks(),               \
                cfg.block_size, cfg.hot_head_stride(), cfg.hot_slot_stride(), cfg.hot_tok_stride())
        if (cfg.head_dim == 64)       { LAUNCH_UVA_GATHER_WHT4(64); }
        else if (cfg.head_dim == 128) { LAUNCH_UVA_GATHER_WHT4(128); }
        else if (cfg.head_dim == 192) { LAUNCH_UVA_GATHER_WHT4(192); }
        else if (cfg.head_dim == 256) { LAUNCH_UVA_GATHER_WHT4(256); }
        else if (cfg.head_dim == 320) { LAUNCH_UVA_GATHER_WHT4(320); }
        else if (cfg.head_dim == 512) { LAUNCH_UVA_GATHER_WHT4(512); }
        #undef LAUNCH_UVA_GATHER_WHT4
        return;
    }
    uva_gather_hot_slab_int8_kernel<F><<<gather_grid, 256, 0, stream>>>(
        st.dev_host_k_i8,
        st.dev_host_v_i8,
        st.dev_host_k_scale,
        st.dev_host_v_scale,
        reinterpret_cast<F*>(st.hot_k),
        reinterpret_cast<F*>(st.hot_v),
        st.src_cpu_blocks,
        st.dst_gpu_slots,
        st.admit_valid,
        cfg.n_head_kv,
        eff_cap,
        cfg.max_blocks(),
        cfg.resident_blocks(),
        cfg.block_size,
        cfg.head_dim,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride()
    );
}

template <typename F>
inline void dispatch_staged_gather(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const float* d_wht_signs,
    const int8_t* stage_k,
    const int8_t* stage_v,
    const float* stage_k_scale,
    const float* stage_v_scale,
    const int32_t* task_h,
    const int32_t* task_dst_slot,
    int32_t n_valid,
    cudaStream_t stream
) {
    if (n_valid <= 0) return;
    if (cfg.host_quant == OasisHostQuantMode::WHT_INT4) {
        #define LAUNCH_STAGED_GATHER_WHT4(D_CONST)                                             \
            staged_gather_hot_slab_wht_int4_kernel<F, D_CONST><<<static_cast<unsigned int>(n_valid), 256, 0, stream>>>( \
                stage_k, stage_v, stage_k_scale, stage_v_scale, d_wht_signs,                   \
                task_h, task_dst_slot, reinterpret_cast<F*>(st.hot_k), reinterpret_cast<F*>(st.hot_v), \
                n_valid, cfg.n_head_kv, cfg.resident_blocks(), cfg.block_size,                 \
                cfg.hot_head_stride(), cfg.hot_slot_stride(), cfg.hot_tok_stride())
        if (cfg.head_dim == 64)       { LAUNCH_STAGED_GATHER_WHT4(64); }
        else if (cfg.head_dim == 128) { LAUNCH_STAGED_GATHER_WHT4(128); }
        else if (cfg.head_dim == 192) { LAUNCH_STAGED_GATHER_WHT4(192); }
        else if (cfg.head_dim == 256) { LAUNCH_STAGED_GATHER_WHT4(256); }
        else if (cfg.head_dim == 320) { LAUNCH_STAGED_GATHER_WHT4(320); }
        else if (cfg.head_dim == 512) { LAUNCH_STAGED_GATHER_WHT4(512); }
        #undef LAUNCH_STAGED_GATHER_WHT4
        return;
    }
    staged_gather_hot_slab_int8_kernel<F><<<static_cast<unsigned int>(n_valid), 256, 0, stream>>>(
        stage_k,
        stage_v,
        stage_k_scale,
        stage_v_scale,
        task_h,
        task_dst_slot,
        reinterpret_cast<F*>(st.hot_k),
        reinterpret_cast<F*>(st.hot_v),
        n_valid,
        cfg.n_head_kv,
        cfg.resident_blocks(),
        cfg.block_size,
        cfg.head_dim,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride()
    );
}

template <typename HOT_T>
inline void dispatch_dequant_prefix_tile(
    const OasisGgmlConfig& cfg,
    const float* d_wht_signs,
    const int8_t* tile_k_i8,
    const int8_t* tile_v_i8,
    const float* tile_k_scale,
    const float* tile_v_scale,
    int32_t tile_n_blks,
    int32_t tile_tok_start,
    int32_t total_kv_len,
    void* dst_k_dev,
    void* dst_v_dev,
    cudaStream_t stream
) {
    if (cfg.host_quant == OasisHostQuantMode::WHT_INT4) {
        const int64_t total_toks = static_cast<int64_t>(cfg.n_head_kv) * tile_n_blks * cfg.block_size;
        if (total_toks <= 0) return;
        const unsigned int blocks = static_cast<unsigned int>(
            std::min<int64_t>((total_toks + 7) / 8, 65535));
        #define LAUNCH_DEQUANT_TILE_WHT4(D_CONST)                                              \
            dequant_prefix_tile_wht_int4_to_scratch_kernel<HOT_T, D_CONST><<<blocks, 256, 0, stream>>>( \
                tile_k_i8, tile_v_i8, tile_k_scale, tile_v_scale, d_wht_signs,                 \
                reinterpret_cast<HOT_T*>(dst_k_dev), reinterpret_cast<HOT_T*>(dst_v_dev),      \
                cfg.n_head_kv, tile_n_blks, tile_tok_start, cfg.block_size, total_kv_len)
        if (cfg.head_dim == 64)       { LAUNCH_DEQUANT_TILE_WHT4(64); }
        else if (cfg.head_dim == 128) { LAUNCH_DEQUANT_TILE_WHT4(128); }
        else if (cfg.head_dim == 192) { LAUNCH_DEQUANT_TILE_WHT4(192); }
        else if (cfg.head_dim == 256) { LAUNCH_DEQUANT_TILE_WHT4(256); }
        else if (cfg.head_dim == 320) { LAUNCH_DEQUANT_TILE_WHT4(320); }
        else if (cfg.head_dim == 512) { LAUNCH_DEQUANT_TILE_WHT4(512); }
        #undef LAUNCH_DEQUANT_TILE_WHT4
        return;
    }
    const int64_t total_elems = static_cast<int64_t>(cfg.n_head_kv) * tile_n_blks * cfg.block_size * cfg.head_dim;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<int64_t>((total_elems + threads - 1) / threads, 65535));
    dequant_prefix_tile_to_scratch_kernel<HOT_T><<<blocks, threads, 0, stream>>>(
        tile_k_i8,
        tile_v_i8,
        tile_k_scale,
        tile_v_scale,
        reinterpret_cast<HOT_T*>(dst_k_dev),
        reinterpret_cast<HOT_T*>(dst_v_dev),
        cfg.n_head_kv,
        tile_n_blks,
        tile_tok_start,
        cfg.block_size,
        cfg.head_dim,
        total_kv_len
    );
}

template <typename HOT_T, typename IN_T>
inline void dispatch_materialize_tail_and_cur(
    const OasisGgmlConfig& cfg,
    const OasisGgmlLayerState& st,
    const IN_T* k_cur,
    const IN_T* v_cur,
    int32_t full_prefix_tokens,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t total_kv_len,
    int32_t open_slot,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    void* dst_k_dev,
    void* dst_v_dev,
    cudaStream_t stream
) {
    const int32_t rem_tokens = total_kv_len - full_prefix_tokens;
    if (rem_tokens <= 0) return;
    const int64_t total_elems = static_cast<int64_t>(cfg.n_head_kv) * rem_tokens * cfg.head_dim;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<int64_t>((total_elems + threads - 1) / threads, 65535));
    materialize_tail_and_cur_kernel<HOT_T, IN_T><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const HOT_T*>(st.hot_k),
        reinterpret_cast<const HOT_T*>(st.hot_v),
        k_cur,
        v_cur,
        reinterpret_cast<HOT_T*>(dst_k_dev),
        reinterpret_cast<HOT_T*>(dst_v_dev),
        cfg.n_head_kv,
        cfg.head_dim,
        full_prefix_tokens,
        start_pos,
        n_tokens,
        total_kv_len,
        open_slot,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride(),
        in_head_stride,
        in_tok_stride
    );
}

template <typename F>
inline void dispatch_reseed_uva(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const float* d_wht_signs,
    int32_t max_valid_blk,
    cudaStream_t stream
) {
    dim3 grid(static_cast<unsigned int>(cfg.resident_blocks()), static_cast<unsigned int>(cfg.n_head_kv));
    if (cfg.host_quant == OasisHostQuantMode::WHT_INT4) {
        #define LAUNCH_RESEED_UVA_WHT4(D_CONST)                                                \
            reseed_hot_slab_uva_wht_int4_kernel<F, D_CONST><<<grid, 256, 0, stream>>>(         \
                st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,  \
                d_wht_signs, st.gpu_to_cpu, reinterpret_cast<F*>(st.hot_k), reinterpret_cast<F*>(st.hot_v), \
                cfg.n_head_kv, cfg.max_blocks(), max_valid_blk, cfg.resident_blocks(),         \
                cfg.block_size, cfg.hot_head_stride(), cfg.hot_slot_stride(), cfg.hot_tok_stride())
        if (cfg.head_dim == 64)       { LAUNCH_RESEED_UVA_WHT4(64); }
        else if (cfg.head_dim == 128) { LAUNCH_RESEED_UVA_WHT4(128); }
        else if (cfg.head_dim == 192) { LAUNCH_RESEED_UVA_WHT4(192); }
        else if (cfg.head_dim == 256) { LAUNCH_RESEED_UVA_WHT4(256); }
        else if (cfg.head_dim == 320) { LAUNCH_RESEED_UVA_WHT4(320); }
        else if (cfg.head_dim == 512) { LAUNCH_RESEED_UVA_WHT4(512); }
        #undef LAUNCH_RESEED_UVA_WHT4
        return;
    }
    reseed_hot_slab_uva_kernel<F><<<grid, 256, 0, stream>>>(
        st.dev_host_k_i8,
        st.dev_host_v_i8,
        st.dev_host_k_scale,
        st.dev_host_v_scale,
        st.gpu_to_cpu,
        reinterpret_cast<F*>(st.hot_k),
        reinterpret_cast<F*>(st.hot_v),
        cfg.n_head_kv,
        cfg.max_blocks(),
        max_valid_blk,
        cfg.resident_blocks(),
        cfg.block_size,
        cfg.head_dim,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride()
    );
}

template <typename F>
inline void dispatch_rollback_one_block_uva(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const float* d_wht_signs,
    int32_t new_seq_len,
    cudaStream_t stream
) {
    const unsigned int grid = static_cast<unsigned int>(cfg.n_head_kv);
    if (cfg.host_quant == OasisHostQuantMode::WHT_INT4) {
        #define LAUNCH_ROLLBACK_1BLK_WHT4(D_CONST)                                                   \
            rollback_one_block_uva_kernel<F, true, D_CONST><<<grid, 256, 0, stream>>>(               \
                reinterpret_cast<F*>(st.hot_k), reinterpret_cast<F*>(st.hot_v),                      \
                st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,        \
                d_wht_signs, st.tail_k_min, st.tail_k_max,                                           \
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,                                 \
                st.d_seq_len, st.d_step,                                                             \
                cfg.n_head_kv, cfg.resident_blocks(), cfg.max_blocks(), cfg.block_size,              \
                cfg.head_dim, cfg.sink_blocks, cfg.local_blocks, cfg.local_slot_start(),             \
                st.retrieval_head_mask, cfg.effective_local_only_blocks(),                           \
                cfg.hot_head_stride(), cfg.hot_slot_stride(), cfg.hot_tok_stride(), new_seq_len)
        if (cfg.head_dim == 64)       { LAUNCH_ROLLBACK_1BLK_WHT4(64); }
        else if (cfg.head_dim == 128) { LAUNCH_ROLLBACK_1BLK_WHT4(128); }
        else if (cfg.head_dim == 192) { LAUNCH_ROLLBACK_1BLK_WHT4(192); }
        else if (cfg.head_dim == 256) { LAUNCH_ROLLBACK_1BLK_WHT4(256); }
        else if (cfg.head_dim == 320) { LAUNCH_ROLLBACK_1BLK_WHT4(320); }
        else if (cfg.head_dim == 512) { LAUNCH_ROLLBACK_1BLK_WHT4(512); }
        #undef LAUNCH_ROLLBACK_1BLK_WHT4
        return;
    }
    rollback_one_block_uva_kernel<F, false, 0><<<grid, 256, 0, stream>>>(
        reinterpret_cast<F*>(st.hot_k), reinterpret_cast<F*>(st.hot_v),
        st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
        nullptr, st.tail_k_min, st.tail_k_max,
        st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
        st.d_seq_len, st.d_step,
        cfg.n_head_kv, cfg.resident_blocks(), cfg.max_blocks(), cfg.block_size,
        cfg.head_dim, cfg.sink_blocks, cfg.local_blocks, cfg.local_slot_start(),
        st.retrieval_head_mask, cfg.effective_local_only_blocks(),
        cfg.hot_head_stride(), cfg.hot_slot_stride(), cfg.hot_tok_stride(), new_seq_len);
}

template <typename F>
inline void dispatch_truncate_open_slot(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    int32_t open_slot,
    int32_t open_valid,
    cudaStream_t stream
) {
    truncate_open_slot_and_recompute_tail_kernel<F><<<static_cast<unsigned int>(cfg.n_head_kv), 256, 0, stream>>>(
        reinterpret_cast<F*>(st.hot_k),
        reinterpret_cast<F*>(st.hot_v),
        st.tail_k_min,
        st.tail_k_max,
        cfg.n_head_kv,
        cfg.block_size,
        cfg.head_dim,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride(),
        open_slot,
        open_valid
    );
}

template <typename HOT_T, typename IN_T>
inline void dispatch_prefill_materialize(
    const OasisGgmlConfig& cfg,
    const OasisGgmlLayerState& st,
    const float* d_wht_signs,
    const IN_T* k_cur,
    const IN_T* v_cur,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t total_kv_len,
    int32_t full_prefix_tokens,
    int32_t open_slot,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    void* dst_k_dev,
    void* dst_v_dev,
    cudaStream_t stream
) {
    if (cfg.host_quant == OasisHostQuantMode::WHT_INT4) {
        if (full_prefix_tokens > 0) {
            const int64_t total_toks = static_cast<int64_t>(cfg.n_head_kv) * full_prefix_tokens;
            const unsigned int blocks = static_cast<unsigned int>(
                std::min<int64_t>((total_toks + 7) / 8, 65535));
            #define LAUNCH_DEQUANT_UVA_WHT4(D_CONST)                                           \
                dequant_prefix_uva_wht_int4_to_scratch_kernel<HOT_T, D_CONST><<<blocks, 256, 0, stream>>>( \
                    st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale, \
                    d_wht_signs, reinterpret_cast<HOT_T*>(dst_k_dev), reinterpret_cast<HOT_T*>(dst_v_dev), \
                    cfg.n_head_kv, cfg.max_blocks(), cfg.block_size, full_prefix_tokens, total_kv_len)
            if (cfg.head_dim == 64)       { LAUNCH_DEQUANT_UVA_WHT4(64); }
            else if (cfg.head_dim == 128) { LAUNCH_DEQUANT_UVA_WHT4(128); }
            else if (cfg.head_dim == 192) { LAUNCH_DEQUANT_UVA_WHT4(192); }
            else if (cfg.head_dim == 256) { LAUNCH_DEQUANT_UVA_WHT4(256); }
            else if (cfg.head_dim == 320) { LAUNCH_DEQUANT_UVA_WHT4(320); }
            else if (cfg.head_dim == 512) { LAUNCH_DEQUANT_UVA_WHT4(512); }
            #undef LAUNCH_DEQUANT_UVA_WHT4
        }
        dispatch_materialize_tail_and_cur<HOT_T, IN_T>(
            cfg, st, k_cur, v_cur, full_prefix_tokens, start_pos, n_tokens,
            total_kv_len, open_slot, in_head_stride, in_tok_stride, dst_k_dev, dst_v_dev, stream);
        return;
    }
    const unsigned int threads = 256;
    const bool vec16_ok =
        (cfg.head_dim % 16 == 0) &&
        ((reinterpret_cast<uintptr_t>(st.dev_host_k_i8) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(st.dev_host_v_i8) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_k_dev) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_v_dev) & 15u) == 0u);
    if (vec16_ok) {
        const int64_t total_vecs =
            static_cast<int64_t>(cfg.n_head_kv) * total_kv_len * (cfg.head_dim >> 4);
        const unsigned int blocks = static_cast<unsigned int>(
            std::min<int64_t>((total_vecs + threads - 1) / threads, 65535));
        materialize_full_prefix_and_append_cur_vec16_kernel<HOT_T, IN_T><<<blocks, threads, 0, stream>>>(
            st.dev_host_k_i8,
            st.dev_host_v_i8,
            st.dev_host_k_scale,
            st.dev_host_v_scale,
            reinterpret_cast<const HOT_T*>(st.hot_k),
            reinterpret_cast<const HOT_T*>(st.hot_v),
            k_cur,
            v_cur,
            reinterpret_cast<HOT_T*>(dst_k_dev),
            reinterpret_cast<HOT_T*>(dst_v_dev),
            cfg.n_head_kv,
            cfg.max_blocks(),
            cfg.block_size,
            cfg.head_dim,
            start_pos,
            n_tokens,
            total_kv_len,
            full_prefix_tokens,
            open_slot,
            cfg.hot_head_stride(),
            cfg.hot_slot_stride(),
            cfg.hot_tok_stride(),
            in_head_stride,
            in_tok_stride
        );
        return;
    }
    const int64_t total_elems = static_cast<int64_t>(cfg.n_head_kv) * total_kv_len * cfg.head_dim;
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<int64_t>((total_elems + threads - 1) / threads, 65535));
    materialize_full_prefix_and_append_cur_kernel<HOT_T, IN_T><<<blocks, threads, 0, stream>>>(
        st.dev_host_k_i8,
        st.dev_host_v_i8,
        st.dev_host_k_scale,
        st.dev_host_v_scale,
        reinterpret_cast<const HOT_T*>(st.hot_k),
        reinterpret_cast<const HOT_T*>(st.hot_v),
        k_cur,
        v_cur,
        reinterpret_cast<HOT_T*>(dst_k_dev),
        reinterpret_cast<HOT_T*>(dst_v_dev),
        cfg.n_head_kv,
        cfg.max_blocks(),
        cfg.block_size,
        cfg.head_dim,
        start_pos,
        n_tokens,
        total_kv_len,
        full_prefix_tokens,
        open_slot,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride(),
        in_head_stride,
        in_tok_stride
    );
}

inline bool validate_config(const OasisGgmlConfig& cfg, std::string& err) {
    if (cfg.n_full_layers <= 0) {
        err = "n_full_layers must be > 0";
        return false;
    }
    if (cfg.n_head_kv <= 0 || cfg.n_head_q <= 0 || (cfg.n_head_q % cfg.n_head_kv) != 0) {
        err = "n_head_q must be a positive multiple of n_head_kv";
        return false;
    }
    if (cfg.head_dim < 16 || cfg.head_dim > 2048) {
        err = "head_dim must be in [16, 2048]";
        return false;
    }
    if (cfg.block_size <= 0) {
        err = "block_size must be > 0";
        return false;
    }
    if (cfg.sink_blocks < 0 || cfg.sparse_blocks < 0 || cfg.local_blocks < 1) {
        err = "sink_blocks >= 0, sparse_blocks >= 0, local_blocks >= 1 required";
        return false;
    }
    if (cfg.sparse_blocks > kMaxSparseSlots) {
        err = "sparse_blocks exceeds max supported (2048)";
        return false;
    }
    const int64_t res_blocks64 =
        static_cast<int64_t>(cfg.sink_blocks) +
        static_cast<int64_t>(cfg.sparse_blocks) +
        static_cast<int64_t>(cfg.local_blocks);
    const int64_t blk64_top = static_cast<int64_t>(cfg.block_size);
    if (res_blocks64 <= 0 || res_blocks64 > INT32_MAX ||
        res_blocks64 > static_cast<int64_t>(INT32_MAX) / blk64_top) {
        err = "resident_blocks * block_size overflows int32";
        return false;
    }
    if (cfg.max_seq_len <= 0) {
        err = "max_seq_len must accommodate at least resident_blocks * block_size tokens";
        return false;
    }
    const int64_t max_blocks64 =
        (static_cast<int64_t>(cfg.max_seq_len) + blk64_top - 1LL) / blk64_top;
    if (max_blocks64 > INT32_MAX || max_blocks64 < res_blocks64) {
        err = "max_seq_len must accommodate at least resident_blocks * block_size tokens";
        return false;
    }
    if (cfg.transfer_cap_c < 0 || cfg.transfer_cap_c > kMaxTransferCap) {
        err = "transfer_cap_c must be in [0, 64]";
        return false;
    }
    if (!std::isfinite(cfg.quest_alpha) || cfg.quest_alpha < 0.0f || cfg.quest_alpha > 1.0f) {
        err = "quest_alpha must be finite and in [0.0, 1.0]";
        return false;
    }
    if (cfg.index_mode != OasisIndexMode::QUEST_INT8 &&
        cfg.index_mode != OasisIndexMode::SPHERE_INT4) {
        err = "index_mode must be QUEST_INT8 or SPHERE_INT4";
        return false;
    }
    if (cfg.host_quant != OasisHostQuantMode::INT8 &&
        cfg.host_quant != OasisHostQuantMode::WHT_INT4) {
        err = "host_quant must be INT8 or WHT_INT4";
        return false;
    }
    if (cfg.index_mode == OasisIndexMode::SPHERE_INT4) {
        if (!is_supported_sphere_dim(cfg.head_dim)) {
            err = "SphereIndex INT4 WHT requires head_dim in {64, 128, 192, 256, 320, 512}";
            return false;
        }
        if (!std::isfinite(cfg.sphere_beta) || cfg.sphere_beta < 0.0f) {
            err = "sphere_beta must be finite and >= 0.0";
            return false;
        }
    }
    if (cfg.host_quant == OasisHostQuantMode::WHT_INT4) {
        if (!is_supported_sphere_dim(cfg.head_dim)) {
            err = "WHT-INT4 host KV compression requires head_dim in {64, 128, 192, 256, 320, 512}";
            return false;
        }
    }
    if (cfg.rope_dim < -1 || cfg.rope_dim > cfg.head_dim) {
        err = "rope_dim must be -1 (auto) or in [0, head_dim]";
        return false;
    }
    if (cfg.kv_dtype != OasisGgmlDType::F16 && cfg.kv_dtype != OasisGgmlDType::BF16) {
        err = "kv_dtype for GPU hot slab must be F16 or BF16 (use *_f32 methods for F32 inputs)";
        return false;
    }
    if (cfg.mask_n_q_pad < 1) {
        err = "mask_n_q_pad must be >= 1";
        return false;
    }
    if (cfg.n_relative_extent < 0) {
        err = "n_relative_extent must be >= 0";
        return false;
    }
    if (cfg.n_relative_extent > 0) {
        if (cfg.has_per_head_mask()) {
            err = "n_relative_extent > 0 requires uniform head occupancy (empty layer_retrieval_head_masks)";
            return false;
        }
        // Keep all tokens with distance < n_relative_extent strictly inside the head-invariant
        // local ring + open block even at open_off == 0: requires (local_blocks - 1) * B + 1 >= extent.
        const int64_t extent64 = static_cast<int64_t>(cfg.n_relative_extent);
        const int64_t blk64    = static_cast<int64_t>(cfg.block_size);
        const int64_t min_local = 1LL + ((extent64 - 1LL + blk64 - 1LL) / blk64);
        if (static_cast<int64_t>(cfg.local_blocks) < min_local) {
            err = "n_relative_extent > 0 requires local_blocks >= 1 + ceil((n_relative_extent - 1) / block_size)";
            return false;
        }
        if (static_cast<int64_t>(cfg.resident_blocks()) <=
            static_cast<int64_t>(cfg.sink_blocks) + static_cast<int64_t>(cfg.local_blocks)) {
            err = "n_relative_extent > 0 requires resident_blocks() > sink_blocks + local_blocks";
            return false;
        }
    }
    if (cfg.device_id < 0) {
        err = "device_id must be >= 0";
        return false;
    }
    if (!cfg.layer_retrieval_head_masks.empty()) {
        if (static_cast<int32_t>(cfg.layer_retrieval_head_masks.size()) != cfg.n_full_layers) {
            err = "layer_retrieval_head_masks must be empty or have length n_full_layers";
            return false;
        }
        if (cfg.n_head_kv > 64) {
            for (uint64_t m : cfg.layer_retrieval_head_masks) {
                if (m != ~0ULL) {
                    err = "layer_retrieval_head_masks: mixed masks require n_head_kv <= 64";
                    return false;
                }
            }
        }
    }
    if (cfg.local_only_window < 0) {
        err = "local_only_window must be >= 0";
        return false;
    }
    if (!cfg.layer_kv_source.empty()) {
        if (static_cast<int32_t>(cfg.layer_kv_source.size()) != cfg.n_full_layers) {
            err = "layer_kv_source must be empty or have length n_full_layers";
            return false;
        }
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            const int32_t src = cfg.layer_kv_source[static_cast<size_t>(l)];
            if (src < 0 || src > l) {
                err = "layer_kv_source[l] must satisfy 0 <= src <= l";
                return false;
            }
            if (cfg.layer_kv_source[static_cast<size_t>(src)] != src) {
                err = "layer_kv_source cannot chain shared layers (source must own its KV)";
                return false;
            }
            if (!cfg.layer_retrieval_head_masks.empty() && src != l &&
                cfg.layer_retrieval_head_masks[static_cast<size_t>(l)] !=
                    cfg.layer_retrieval_head_masks[static_cast<size_t>(src)]) {
                err = "shared KV layer must share its source layer's retrieval_head_mask";
                return false;
            }
        }
    }
    const bool any_ext = !cfg.external_hot_k.empty() ||
                         !cfg.external_hot_v.empty() ||
                         !cfg.external_attn_mask_f16.empty() ||
                         !cfg.external_hot_rel_pos.empty();
    if (any_ext) {
        if (static_cast<int32_t>(cfg.external_hot_k.size()) != cfg.n_full_layers ||
            static_cast<int32_t>(cfg.external_hot_v.size()) != cfg.n_full_layers) {
            err = "external_hot_k and external_hot_v must have length n_full_layers when provided";
            return false;
        }
        if (cfg.enable_mask &&
            static_cast<int32_t>(cfg.external_attn_mask_f16.size()) != cfg.n_full_layers) {
            err = "external_attn_mask_f16 must have length n_full_layers when enable_mask is true";
            return false;
        }
        if (cfg.n_relative_extent > 0 &&
            static_cast<int32_t>(cfg.external_hot_rel_pos.size()) != cfg.n_full_layers) {
            err = "external_hot_rel_pos must have length n_full_layers when n_relative_extent > 0";
            return false;
        }
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            const size_t idx = static_cast<size_t>(l);
            if (cfg.external_hot_k[idx] == nullptr || cfg.external_hot_v[idx] == nullptr) {
                err = "external_hot_k and external_hot_v entries must be non-null";
                return false;
            }
            if (cfg.enable_mask && cfg.external_attn_mask_f16[idx] == nullptr) {
                err = "external_attn_mask_f16 entries must be non-null when enable_mask is true";
                return false;
            }
            if (cfg.n_relative_extent > 0 && cfg.external_hot_rel_pos[idx] == nullptr) {
                err = "external_hot_rel_pos entries must be non-null when n_relative_extent > 0";
                return false;
            }
        }
    }
    return true;
}

}  // namespace

// ============================================================================
// OasisGgmlPool Implementation
// ============================================================================

OasisGgmlPool::OasisGgmlPool() = default;

OasisGgmlPool::~OasisGgmlPool() {
    destroy();
}

OasisGgmlStatus OasisGgmlPool::set_cuda_error(int cuda_err, const char* context) {
    last_error_ = std::string(context) + ": " +
                  cudaGetErrorString(static_cast<cudaError_t>(cuda_err));
    return OasisGgmlStatus::CUDA_ERROR;
}

OasisGgmlStatus OasisGgmlPool::validate_layer(int32_t layer) const {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    return OasisGgmlStatus::OK;
}

void OasisGgmlPool::generate_wht_signs(int32_t head_dim, uint64_t seed, std::vector<float>& out) {
    out.resize(static_cast<size_t>(std::max<int32_t>(0, head_dim)));
    uint64_t z = seed;
    for (int32_t d = 0; d < head_dim; ++d) {
        // Deterministic SplitMix64 stream -> +/-1.0f Rademacher signs
        z += 0x9e3779b97f4a7c15ULL;
        uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        out[static_cast<size_t>(d)] = (x & 1ULL) ? 1.0f : -1.0f;
    }
}

OasisGgmlMemoryFootprint OasisGgmlPool::estimate_memory_footprint(const OasisGgmlConfig& cfg) noexcept {
    OasisGgmlMemoryFootprint fp{};
    const size_t L = static_cast<size_t>(std::max<int32_t>(0, cfg.n_full_layers));
    const size_t L_own = static_cast<size_t>(std::max<int32_t>(0, cfg.n_kv_owner_layers()));
    const size_t H_q = static_cast<size_t>(std::max<int32_t>(0, cfg.n_head_q));
    const size_t H_kv = static_cast<size_t>(std::max<int32_t>(0, cfg.n_head_kv));
    const size_t D = static_cast<size_t>(std::max<int32_t>(0, cfg.head_dim));
    const size_t B = static_cast<size_t>(std::max<int32_t>(0, cfg.block_size));
    const size_t W = static_cast<size_t>(std::max<int32_t>(0, cfg.resident_blocks()));
    const size_t M = static_cast<size_t>(std::max<int32_t>(0, cfg.max_blocks()));
    const size_t C = static_cast<size_t>(std::max<int32_t>(kMaxTransferCap, cfg.transfer_cap_c));
    const size_t S = static_cast<size_t>(std::max<int32_t>(1, cfg.sparse_blocks));
    const size_t mask_pad = static_cast<size_t>(std::max<int32_t>(1, cfg.mask_n_q_pad));
    const bool is_sphere = (cfg.index_mode == OasisIndexMode::SPHERE_INT4);
    const bool is_wht4 = (cfg.host_quant == OasisHostQuantMode::WHT_INT4);
    const bool need_wht_signs = is_sphere || is_wht4;
    const size_t host_kv_dim = static_cast<size_t>(std::max<int32_t>(0, cfg.host_kv_dim()));

    // GPU hot KV slab: K + V in F16/BF16 (2 bytes) — allocated per logical layer (including shared layers)
    fp.gpu_hot_kv_bytes = L * 2u * H_kv * W * B * D * 2u;

    // GPU index: allocated only for KV-owning layers (shared layers alias their owner's index)
    //   - Quest INT8   : k_min + k_max (int8) + 2x FP32 scales  = (2*D + 8) B/block
    //   - SphereIndex  : packed INT4 (D/2) + FP32 scale + 2x FP16 radii = (D/2 + 8) B/block
    if (is_sphere) {
        fp.gpu_index_bytes = L_own * H_kv * M * ((D / 2u) * sizeof(uint8_t) +
                                                 sizeof(float) +
                                                 2u * sizeof(uint16_t));
    } else {
        fp.gpu_index_bytes = L_own * (2u * H_kv * M * D * sizeof(int8_t) +
                                      2u * H_kv * M * sizeof(float));
    }

    // GPU metadata per layer + owner-only open-tail extrema + shared score scratch
    size_t per_layer_meta =
        sizeof(int32_t) + sizeof(int64_t) +             // d_seq_len, d_step
        H_kv * W * sizeof(int32_t) +                    // gpu_to_cpu
        H_kv * M * sizeof(int32_t) +                    // cpu_to_gpu
        H_kv * W * sizeof(int64_t) +                    // last_selected_step
        2u * H_kv * C * sizeof(int32_t) +               // src_cpu_blocks, dst_gpu_slots
        H_kv * C * sizeof(uint8_t) +                    // admit_valid
        H_kv * S * sizeof(int32_t) +                    // topk_blocks
        sizeof(uint64_t) +                              // admitted_counter
        H_q * D * sizeof(float);                        // q_staging (sized for F32/F16/BF16)
    if (cfg.enable_mask) {
        const size_t mask_heads = static_cast<size_t>(std::max<int32_t>(1, cfg.mask_head_count()));
        per_layer_meta += mask_heads * mask_pad * W * B * sizeof(uint16_t);
    }
    if (cfg.n_relative_extent > 0) {
        per_layer_meta += W * B * sizeof(int32_t);
    }
    const size_t tail_extrema_bytes = is_sphere ? 0u : (L_own * 2u * H_kv * D * sizeof(float));
    fp.gpu_metadata_bytes = L * per_layer_meta + tail_extrema_bytes + H_kv * M * sizeof(float) +
                            (need_wht_signs ? (D * sizeof(float)) : 0u);
    fp.gpu_total_bytes = fp.gpu_hot_kv_bytes + fp.gpu_index_bytes + fp.gpu_metadata_bytes;

    // Pinned host KV tier: allocated only for KV-owning layers (shared layers alias their owner's host tier)
    fp.host_pinned_kv_bytes = L_own * (2u * H_kv * M * B * host_kv_dim * sizeof(int8_t) +
                                       2u * H_kv * M * B * sizeof(float));
    return fp;
}

OasisGgmlMemoryFootprint OasisGgmlPool::memory_footprint() const noexcept {
    return estimate_memory_footprint(cfg_);
}

OasisGgmlStatus OasisGgmlPool::init(const OasisGgmlConfig& cfg) {
    destroy();
    last_error_.clear();

    if (!validate_config(cfg, last_error_)) {
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(init)");

    // Determine whether to attempt zero-copy UVA (cudaHostAllocMapped) or use non-UVA
    // pinned-staging fallback (cudaHostAllocDefault + cudaMemcpyAsync).
    cudaDeviceProp prop{};
    cudaError_t err = cudaGetDeviceProperties(&prop, cfg.device_id);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaGetDeviceProperties");

    const char* env_disable_uva = std::getenv("OASISKV_DISABLE_UVA");
    const bool force_no_uva = (env_disable_uva != nullptr &&
                               env_disable_uva[0] != '\0' &&
                               std::strcmp(env_disable_uva, "0") != 0);
    use_uva_ = (!force_no_uva && prop.canMapHostMemory != 0);

    cfg_ = cfg;
    if (cfg_.rope_dim < 0) {
        cfg_.rope_dim = cfg_.head_dim;
    }
    owns_hot_slabs_ = cfg_.external_hot_k.empty();

    // Create dedicated non-blocking background stream and capture-join event for async lookahead
    err = cudaStreamCreateWithFlags(&bg_stream_, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        destroy();
        return set_cuda_error(err, "cudaStreamCreateWithFlags");
    }
    err = cudaEventCreateWithFlags(&capture_join_event_, cudaEventDisableTiming);
    if (err != cudaSuccess) {
        destroy();
        return set_cuda_error(err, "cudaEventCreate(capture_join_event)");
    }
    err = cudaEventCreateWithFlags(&main_done_event_, cudaEventDisableTiming);
    if (err != cudaSuccess) {
        destroy();
        return set_cuda_error(err, "cudaEventCreate(main_done_event)");
    }
    err = cudaEventCreateWithFlags(&mut_done_event_, cudaEventDisableTiming);
    if (err != cudaSuccess) {
        destroy();
        return set_cuda_error(err, "cudaEventCreate(mut_done_event)");
    }
    has_main_done_event_ = false;
    mut_pending_ = false;
    mut_joined_stream_ = nullptr;
    max_device_seq_len_ = 0;
    max_device_seq_len_valid_ = true;

    const int64_t H_q = cfg_.n_head_q;
    const int64_t H_kv = cfg_.n_head_kv;
    const int64_t D = cfg_.head_dim;
    const int64_t B = cfg_.block_size;
    const int64_t W = cfg_.resident_blocks();
    const int64_t M = cfg_.max_blocks();
    const int64_t C = std::max<int64_t>(kMaxTransferCap, cfg_.transfer_cap_c);
    const int64_t S = std::max<int64_t>(1, cfg_.sparse_blocks);
    const int64_t mask_pad = cfg_.mask_n_q_pad;
    const bool is_sphere = (cfg_.index_mode == OasisIndexMode::SPHERE_INT4);
    const bool need_wht_signs = is_sphere || (cfg_.host_quant == OasisHostQuantMode::WHT_INT4);
    const int64_t HK_DIM = cfg_.host_kv_dim();

    // Shared FP32 score scratch on bg_stream (bg_stream executes layers serially in FIFO order)
    err = cudaMalloc(&shared_scores_scratch_, static_cast<size_t>(H_kv * M) * sizeof(float));
    if (err != cudaSuccess) {
        destroy();
        return set_cuda_error(err, "cudaMalloc(shared_scores_scratch)");
    }

    // Deterministic WHT +/-1 sign vector on GPU (shared across all layers for SphereIndex and/or WHT-INT4)
    if (need_wht_signs) {
        std::vector<float> h_signs;
        OasisGgmlPool::generate_wht_signs(cfg_.head_dim, cfg_.wht_seed, h_signs);
        err = cudaMalloc(&d_wht_signs_, static_cast<size_t>(D) * sizeof(float));
        if (err != cudaSuccess) {
            destroy();
            return set_cuda_error(err, "cudaMalloc(d_wht_signs)");
        }
        err = cudaMemcpy(d_wht_signs_, h_signs.data(), static_cast<size_t>(D) * sizeof(float), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            destroy();
            return set_cuda_error(err, "cudaMemcpy(d_wht_signs)");
        }
    }

    layers_.resize(static_cast<size_t>(cfg_.n_full_layers));

    const int64_t mask_heads = cfg_.mask_head_count();
    const size_t hot_bytes = static_cast<size_t>(cfg_.hot_slab_bytes());
    const size_t mask_bytes = static_cast<size_t>(mask_heads * mask_pad * W * B) * sizeof(uint16_t);
    const size_t rel_pos_bytes = static_cast<size_t>(W * B) * sizeof(int32_t);
    const size_t host_kv_bytes = static_cast<size_t>(H_kv * M * B * HK_DIM) * sizeof(int8_t);
    const size_t host_scale_bytes = static_cast<size_t>(H_kv * M * B) * sizeof(float);
    const size_t idx_kv_bytes = static_cast<size_t>(H_kv * M * D) * sizeof(int8_t);
    const size_t idx_scale_bytes = static_cast<size_t>(H_kv * M) * sizeof(float);
    const size_t sphere_packed_bytes = static_cast<size_t>(H_kv * M * (D / 2)) * sizeof(uint8_t);
    const size_t sphere_scale_bytes = static_cast<size_t>(H_kv * M) * sizeof(float);
    const size_t sphere_radii_bytes = static_cast<size_t>(H_kv * M * 2) * sizeof(uint16_t);
    const size_t tail_bytes = static_cast<size_t>(H_kv * D) * sizeof(float);
    const size_t q_staging_bytes = static_cast<size_t>(H_q * D) * sizeof(float);

    auto alloc_gpu = [&](void** ptr, size_t bytes, const char* name) -> bool {
        cudaError_t e = cudaMalloc(ptr, bytes);
        if (e != cudaSuccess) {
            set_cuda_error(e, name);
            return false;
        }
        return true;
    };

    auto alloc_pinned_default = [&](void** host_ptr, size_t bytes, const char* name) -> bool {
        cudaError_t e = cudaHostAlloc(host_ptr, bytes, cudaHostAllocDefault);
        if (e != cudaSuccess) {
            set_cuda_error(e, name);
            return false;
        }
        return true;
    };

    // Populate kv_source_layer before any allocations so cleanup/fallback always knows ownership.
    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        layers_[static_cast<size_t>(l)].kv_source_layer = cfg_.kv_source_layer(l);
    }

    auto free_all_layer_host_tiers = [&]() {
        for (int32_t l = 0; l < static_cast<int32_t>(layers_.size()); ++l) {
            auto& st = layers_[static_cast<size_t>(l)];
            if (st.kv_source_layer == l) {
                if (st.host_k_i8)    { (void) cudaFreeHost(st.host_k_i8); }
                if (st.host_v_i8)    { (void) cudaFreeHost(st.host_v_i8); }
                if (st.host_k_scale) { (void) cudaFreeHost(st.host_k_scale); }
                if (st.host_v_scale) { (void) cudaFreeHost(st.host_v_scale); }
            }
            st.host_k_i8 = nullptr;
            st.host_v_i8 = nullptr;
            st.host_k_scale = nullptr;
            st.host_v_scale = nullptr;
            st.dev_host_k_i8 = nullptr;
            st.dev_host_v_i8 = nullptr;
            st.dev_host_k_scale = nullptr;
            st.dev_host_v_scale = nullptr;
        }
    };

    // Step 1: Allocate pinned host INT8 KV tier for owning layers; shared layers alias their owner.
    // Try zero-copy UVA (cudaHostAllocMapped) first; if any layer fails (e.g. vGPU/haishare 256 MB
    // DEVICEMAP cap), release partial mapped allocations and transparently fall back to cudaHostAllocDefault.
    if (use_uva_) {
        bool uva_ok = true;
        cudaError_t uva_err = cudaSuccess;
        auto try_uva = [&](void** host_ptr, void** dev_ptr, size_t bytes) -> bool {
            cudaError_t e = cudaHostAlloc(host_ptr, bytes, cudaHostAllocMapped);
            if (e != cudaSuccess) {
                uva_err = e;
                return false;
            }
            e = cudaHostGetDevicePointer(dev_ptr, *host_ptr, 0);
            if (e != cudaSuccess) {
                uva_err = e;
                return false;
            }
            return true;
        };
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            auto& st = layers_[static_cast<size_t>(l)];
            if (st.kv_source_layer != l) {
                const auto& src = layers_[static_cast<size_t>(st.kv_source_layer)];
                st.host_k_i8        = src.host_k_i8;
                st.host_v_i8        = src.host_v_i8;
                st.host_k_scale     = src.host_k_scale;
                st.host_v_scale     = src.host_v_scale;
                st.dev_host_k_i8    = src.dev_host_k_i8;
                st.dev_host_v_i8    = src.dev_host_v_i8;
                st.dev_host_k_scale = src.dev_host_k_scale;
                st.dev_host_v_scale = src.dev_host_v_scale;
                continue;
            }
            if (!try_uva(reinterpret_cast<void**>(&st.host_k_i8),
                         reinterpret_cast<void**>(&st.dev_host_k_i8), host_kv_bytes) ||
                !try_uva(reinterpret_cast<void**>(&st.host_v_i8),
                         reinterpret_cast<void**>(&st.dev_host_v_i8), host_kv_bytes) ||
                !try_uva(reinterpret_cast<void**>(&st.host_k_scale),
                         reinterpret_cast<void**>(&st.dev_host_k_scale), host_scale_bytes) ||
                !try_uva(reinterpret_cast<void**>(&st.host_v_scale),
                         reinterpret_cast<void**>(&st.dev_host_v_scale), host_scale_bytes)) {
                uva_ok = false;
                break;
            }
        }
        if (!uva_ok) {
            std::fprintf(stderr,
                "[OasisKV] cudaHostAllocMapped failed (%s); falling back to non-UVA cudaHostAllocDefault + GPU staging\n",
                cudaGetErrorString(uva_err));
            free_all_layer_host_tiers();
            (void)cudaGetLastError();  // clear sticky error before fallback allocation
            use_uva_ = false;
        }
    }

    if (!use_uva_) {
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            auto& st = layers_[static_cast<size_t>(l)];
            if (st.kv_source_layer != l) {
                const auto& src = layers_[static_cast<size_t>(st.kv_source_layer)];
                st.host_k_i8    = src.host_k_i8;
                st.host_v_i8    = src.host_v_i8;
                st.host_k_scale = src.host_k_scale;
                st.host_v_scale = src.host_v_scale;
                continue;
            }
            if (!alloc_pinned_default(reinterpret_cast<void**>(&st.host_k_i8), host_kv_bytes, "cudaHostAlloc(host_k_i8)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&st.host_v_i8), host_kv_bytes, "cudaHostAlloc(host_v_i8)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&st.host_k_scale), host_scale_bytes, "cudaHostAlloc(host_k_scale)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&st.host_v_scale), host_scale_bytes, "cudaHostAlloc(host_v_scale)")) {
                destroy();
                return OasisGgmlStatus::CUDA_ERROR;
            }
        }

        // Allocate double-buffered [2] async pinned-host + GPU staging ring shared across layers
        // plus a dedicated non-blocking DMA copy stream so bg_stream_ compute overlaps with H2D/pack.
        err = cudaStreamCreateWithFlags(&bg_copy_stream_, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            destroy();
            return set_cuda_error(err, "cudaStreamCreateWithFlags(bg_copy_stream)");
        }
        non_uva_pack_tracker_ = new NonUvaPackTracker();
        non_uva_ring_idx_ = 0;

        prefill_tile_blocks_ = std::min<int32_t>(kPrefillTileBlocks, cfg_.max_blocks());
        const size_t max_tasks = static_cast<size_t>(H_kv * C);
        const size_t gather_kv_bytes = max_tasks * static_cast<size_t>(B * HK_DIM) * sizeof(int8_t);
        const size_t gather_sc_bytes = max_tasks * static_cast<size_t>(B) * sizeof(float);
        const size_t flush_kv_bytes = static_cast<size_t>(H_kv * B * HK_DIM) * sizeof(int8_t);
        const size_t flush_sc_bytes = static_cast<size_t>(H_kv * B) * sizeof(float);
        const size_t tile_kv_bytes = static_cast<size_t>(H_kv) * prefill_tile_blocks_ * static_cast<size_t>(B * HK_DIM) * sizeof(int8_t);
        const size_t tile_sc_bytes = static_cast<size_t>(H_kv) * prefill_tile_blocks_ * static_cast<size_t>(B) * sizeof(float);

        for (int32_t s = 0; s < kNonUvaRingSlots; ++s) {
            err = cudaEventCreateWithFlags(&stage_plan_ready_event_[s], cudaEventDisableTiming);
            if (err != cudaSuccess) {
                destroy();
                return set_cuda_error(err, "cudaEventCreate(stage_plan_ready_event)");
            }
            err = cudaEventCreateWithFlags(&stage_slot_done_event_[s], cudaEventDisableTiming);
            if (err != cudaSuccess) {
                destroy();
                return set_cuda_error(err, "cudaEventCreate(stage_slot_done_event)");
            }
            if (!alloc_gpu(reinterpret_cast<void**>(&stage_gather_k_i8_[s]), gather_kv_bytes, "cudaMalloc(stage_gather_k_i8)") ||
                !alloc_gpu(reinterpret_cast<void**>(&stage_gather_v_i8_[s]), gather_kv_bytes, "cudaMalloc(stage_gather_v_i8)") ||
                !alloc_gpu(reinterpret_cast<void**>(&stage_gather_k_scale_[s]), gather_sc_bytes, "cudaMalloc(stage_gather_k_scale)") ||
                !alloc_gpu(reinterpret_cast<void**>(&stage_gather_v_scale_[s]), gather_sc_bytes, "cudaMalloc(stage_gather_v_scale)") ||
                !alloc_gpu(reinterpret_cast<void**>(&stage_gather_h_[s]), max_tasks * sizeof(int32_t), "cudaMalloc(stage_gather_h)") ||
                !alloc_gpu(reinterpret_cast<void**>(&stage_gather_dst_slot_[s]), max_tasks * sizeof(int32_t), "cudaMalloc(stage_gather_dst_slot)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_host_k_i8_[s]), gather_kv_bytes, "cudaHostAlloc(stage_host_k_i8)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_host_v_i8_[s]), gather_kv_bytes, "cudaHostAlloc(stage_host_v_i8)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_host_k_scale_[s]), gather_sc_bytes, "cudaHostAlloc(stage_host_k_scale)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_host_v_scale_[s]), gather_sc_bytes, "cudaHostAlloc(stage_host_v_scale)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_host_h_[s]), max_tasks * sizeof(int32_t), "cudaHostAlloc(stage_host_h)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_host_dst_slot_[s]), max_tasks * sizeof(int32_t), "cudaHostAlloc(stage_host_dst_slot)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_plan_host_src_[s]), max_tasks * sizeof(int32_t), "cudaHostAlloc(stage_plan_host_src)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_plan_host_dst_[s]), max_tasks * sizeof(int32_t), "cudaHostAlloc(stage_plan_host_dst)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_plan_host_valid_[s]), max_tasks * sizeof(uint8_t), "cudaHostAlloc(stage_plan_host_valid)")) {
                destroy();
                return OasisGgmlStatus::CUDA_ERROR;
            }
            // Zero-initialize pinned host staging so trailing unused slots copied by fixed-size async H2D are deterministic
            std::memset(stage_host_k_i8_[s], 0, gather_kv_bytes);
            std::memset(stage_host_v_i8_[s], 0, gather_kv_bytes);
            std::memset(stage_host_k_scale_[s], 0, gather_sc_bytes);
            std::memset(stage_host_v_scale_[s], 0, gather_sc_bytes);
            std::fill_n(stage_host_h_[s], max_tasks, -1);
            std::fill_n(stage_host_dst_slot_[s], max_tasks, -1);
        }

        if (!alloc_gpu(reinterpret_cast<void**>(&stage_flush_k_i8_), flush_kv_bytes, "cudaMalloc(stage_flush_k_i8)") ||
            !alloc_gpu(reinterpret_cast<void**>(&stage_flush_v_i8_), flush_kv_bytes, "cudaMalloc(stage_flush_v_i8)") ||
            !alloc_gpu(reinterpret_cast<void**>(&stage_flush_k_scale_), flush_sc_bytes, "cudaMalloc(stage_flush_k_scale)") ||
            !alloc_gpu(reinterpret_cast<void**>(&stage_flush_v_scale_), flush_sc_bytes, "cudaMalloc(stage_flush_v_scale)") ||
            !alloc_gpu(reinterpret_cast<void**>(&stage_tile_k_i8_), tile_kv_bytes, "cudaMalloc(stage_tile_k_i8)") ||
            !alloc_gpu(reinterpret_cast<void**>(&stage_tile_v_i8_), tile_kv_bytes, "cudaMalloc(stage_tile_v_i8)") ||
            !alloc_gpu(reinterpret_cast<void**>(&stage_tile_k_scale_), tile_sc_bytes, "cudaMalloc(stage_tile_k_scale)") ||
            !alloc_gpu(reinterpret_cast<void**>(&stage_tile_v_scale_), tile_sc_bytes, "cudaMalloc(stage_tile_v_scale)")) {
            destroy();
            return OasisGgmlStatus::CUDA_ERROR;
        }
    }

    // Step 2: Allocate GPU hot slabs, page tables, and sync events per layer.
    // Quest / SphereIndex indices are allocated only for KV-owning layers; shared layers alias their owner.
    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        auto& st = layers_[static_cast<size_t>(l)];
        st.retrieval_head_mask = cfg_.layer_retrieval_head_masks.empty()
            ? ~0ULL
            : cfg_.layer_retrieval_head_masks[static_cast<size_t>(l)];
        bool idx_ok = false;
        if (st.kv_source_layer != l) {
            const auto& src = layers_[static_cast<size_t>(st.kv_source_layer)];
            st.sphere_packed   = src.sphere_packed;
            st.sphere_scale    = src.sphere_scale;
            st.sphere_radii    = src.sphere_radii;
            st.idx_k_min       = src.idx_k_min;
            st.idx_k_max       = src.idx_k_max;
            st.idx_k_min_scale = src.idx_k_min_scale;
            st.idx_k_max_scale = src.idx_k_max_scale;
            st.tail_k_min      = src.tail_k_min;
            st.tail_k_max      = src.tail_k_max;
            idx_ok = true;
        } else if (is_sphere) {
            idx_ok =
                alloc_gpu(reinterpret_cast<void**>(&st.sphere_packed), sphere_packed_bytes, "cudaMalloc(sphere_packed)") &&
                alloc_gpu(reinterpret_cast<void**>(&st.sphere_scale), sphere_scale_bytes, "cudaMalloc(sphere_scale)") &&
                alloc_gpu(&st.sphere_radii, sphere_radii_bytes, "cudaMalloc(sphere_radii)");
        } else {
            idx_ok =
                alloc_gpu(reinterpret_cast<void**>(&st.idx_k_min), idx_kv_bytes, "cudaMalloc(idx_k_min)") &&
                alloc_gpu(reinterpret_cast<void**>(&st.idx_k_max), idx_kv_bytes, "cudaMalloc(idx_k_max)") &&
                alloc_gpu(reinterpret_cast<void**>(&st.idx_k_min_scale), idx_scale_bytes, "cudaMalloc(idx_k_min_scale)") &&
                alloc_gpu(reinterpret_cast<void**>(&st.idx_k_max_scale), idx_scale_bytes, "cudaMalloc(idx_k_max_scale)") &&
                alloc_gpu(reinterpret_cast<void**>(&st.tail_k_min), tail_bytes, "cudaMalloc(tail_k_min)") &&
                alloc_gpu(reinterpret_cast<void**>(&st.tail_k_max), tail_bytes, "cudaMalloc(tail_k_max)");
        }
        bool hot_ok = false;
        if (!owns_hot_slabs_) {
            const size_t idx = static_cast<size_t>(l);
            st.hot_k = cfg_.external_hot_k[idx];
            st.hot_v = cfg_.external_hot_v[idx];
            st.attn_mask_f16 = cfg_.enable_mask ? cfg_.external_attn_mask_f16[idx] : nullptr;
            st.hot_rel_pos = (cfg_.n_relative_extent > 0) ? cfg_.external_hot_rel_pos[idx] : nullptr;
            hot_ok = true;
        } else {
            hot_ok =
                alloc_gpu(&st.hot_k, hot_bytes, "cudaMalloc(hot_k)") &&
                alloc_gpu(&st.hot_v, hot_bytes, "cudaMalloc(hot_v)") &&
                (!cfg_.enable_mask || alloc_gpu(&st.attn_mask_f16, mask_bytes, "cudaMalloc(attn_mask_f16)")) &&
                (cfg_.n_relative_extent <= 0 || alloc_gpu(reinterpret_cast<void**>(&st.hot_rel_pos), rel_pos_bytes, "cudaMalloc(hot_rel_pos)"));
        }
        if (!hot_ok ||
            !idx_ok ||
            !alloc_gpu(reinterpret_cast<void**>(&st.d_seq_len), sizeof(int32_t), "cudaMalloc(d_seq_len)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.d_step), sizeof(int64_t), "cudaMalloc(d_step)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.gpu_to_cpu), static_cast<size_t>(H_kv * W) * sizeof(int32_t), "cudaMalloc(gpu_to_cpu)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.cpu_to_gpu), static_cast<size_t>(H_kv * M) * sizeof(int32_t), "cudaMalloc(cpu_to_gpu)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.last_selected_step), static_cast<size_t>(H_kv * W) * sizeof(int64_t), "cudaMalloc(lrs)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.src_cpu_blocks), static_cast<size_t>(H_kv * C) * sizeof(int32_t), "cudaMalloc(src_cpu_blocks)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.dst_gpu_slots), static_cast<size_t>(H_kv * C) * sizeof(int32_t), "cudaMalloc(dst_gpu_slots)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.admit_valid), static_cast<size_t>(H_kv * C) * sizeof(uint8_t), "cudaMalloc(admit_valid)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.topk_blocks), static_cast<size_t>(H_kv * S) * sizeof(int32_t), "cudaMalloc(topk_blocks)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.admitted_counter), sizeof(uint64_t), "cudaMalloc(admitted_counter)") ||
            !alloc_gpu(&st.q_staging, q_staging_bytes, "cudaMalloc(q_staging)")) {
            destroy();
            return OasisGgmlStatus::CUDA_ERROR;
        }

        err = cudaEventCreateWithFlags(&st.q_ready_event, cudaEventDisableTiming);
        if (err != cudaSuccess) {
            destroy();
            return set_cuda_error(err, "cudaEventCreate(q_ready_event)");
        }
        err = cudaEventCreateWithFlags(&st.ready_event, cudaEventDisableTiming);
        if (err != cudaSuccess) {
            destroy();
            return set_cuda_error(err, "cudaEventCreate(ready_event)");
        }
    }

    initialized_ = true;
    OasisGgmlStatus st = reset_all(nullptr);
    if (st != OasisGgmlStatus::OK) {
        destroy();
        return st;
    }
    err = cudaStreamSynchronize(nullptr);
    if (err != cudaSuccess) {
        destroy();
        return set_cuda_error(err, "cudaStreamSynchronize(init)");
    }
    return OasisGgmlStatus::OK;
}

void OasisGgmlPool::destroy() {
    if (!initialized_ && bg_stream_ == nullptr && bg_copy_stream_ == nullptr &&
        capture_join_event_ == nullptr && main_done_event_ == nullptr && mut_done_event_ == nullptr &&
        d_wht_signs_ == nullptr &&
        shared_scores_scratch_ == nullptr && prefill_scratch_k_ == nullptr &&
        prefill_scratch_v_ == nullptr && prefill_mask_f16_ == nullptr && layers_.empty()) {
        return;
    }
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (bg_stream_ != nullptr) {
        (void) cudaStreamSynchronize(bg_stream_);
    }
    if (bg_copy_stream_ != nullptr) {
        (void) cudaStreamSynchronize(bg_copy_stream_);
    }
    if (prefill_scratch_k_) {
        (void) cudaFree(prefill_scratch_k_);
        prefill_scratch_k_ = nullptr;
    }
    if (prefill_scratch_v_) {
        (void) cudaFree(prefill_scratch_v_);
        prefill_scratch_v_ = nullptr;
    }
    if (prefill_mask_f16_) {
        (void) cudaFree(prefill_mask_f16_);
        prefill_mask_f16_ = nullptr;
    }
    prefill_scratch_cap_tokens_ = 0;
    prefill_mask_cap_bytes_ = 0;
    for (int32_t l = 0; l < static_cast<int32_t>(layers_.size()); ++l) {
        auto& st = layers_[static_cast<size_t>(l)];
        const bool owns_backing = (st.kv_source_layer < 0 || st.kv_source_layer == l);
        if (st.q_ready_event) (void) cudaEventDestroy(st.q_ready_event);
        if (st.ready_event) (void) cudaEventDestroy(st.ready_event);
        if (owns_hot_slabs_) {
            if (st.hot_k) (void) cudaFree(st.hot_k);
            if (st.hot_v) (void) cudaFree(st.hot_v);
            if (st.attn_mask_f16) (void) cudaFree(st.attn_mask_f16);
            if (st.hot_rel_pos) (void) cudaFree(st.hot_rel_pos);
        }
        if (owns_backing) {
            if (st.host_k_i8) (void) cudaFreeHost(st.host_k_i8);
            if (st.host_v_i8) (void) cudaFreeHost(st.host_v_i8);
            if (st.host_k_scale) (void) cudaFreeHost(st.host_k_scale);
            if (st.host_v_scale) (void) cudaFreeHost(st.host_v_scale);
            if (st.idx_k_min) (void) cudaFree(st.idx_k_min);
            if (st.idx_k_max) (void) cudaFree(st.idx_k_max);
            if (st.idx_k_min_scale) (void) cudaFree(st.idx_k_min_scale);
            if (st.idx_k_max_scale) (void) cudaFree(st.idx_k_max_scale);
            if (st.tail_k_min) (void) cudaFree(st.tail_k_min);
            if (st.tail_k_max) (void) cudaFree(st.tail_k_max);
            if (st.sphere_packed) (void) cudaFree(st.sphere_packed);
            if (st.sphere_scale) (void) cudaFree(st.sphere_scale);
            if (st.sphere_radii) (void) cudaFree(st.sphere_radii);
        }
        if (st.d_seq_len) (void) cudaFree(st.d_seq_len);
        if (st.d_step) (void) cudaFree(st.d_step);
        if (st.gpu_to_cpu) (void) cudaFree(st.gpu_to_cpu);
        if (st.cpu_to_gpu) (void) cudaFree(st.cpu_to_gpu);
        if (st.last_selected_step) (void) cudaFree(st.last_selected_step);
        if (st.src_cpu_blocks) (void) cudaFree(st.src_cpu_blocks);
        if (st.dst_gpu_slots) (void) cudaFree(st.dst_gpu_slots);
        if (st.admit_valid) (void) cudaFree(st.admit_valid);
        if (st.topk_blocks) (void) cudaFree(st.topk_blocks);
        if (st.admitted_counter) (void) cudaFree(st.admitted_counter);
        if (st.q_staging) (void) cudaFree(st.q_staging);
    }
    layers_.clear();

    if (d_wht_signs_) {
        (void) cudaFree(d_wht_signs_);
        d_wht_signs_ = nullptr;
    }
    if (shared_scores_scratch_) {
        (void) cudaFree(shared_scores_scratch_);
        shared_scores_scratch_ = nullptr;
    }

    auto free_gpu_ptr = [](auto*& p) {
        if (p) { (void) cudaFree(p); p = nullptr; }
    };
    auto free_host_ptr = [](auto*& p) {
        if (p) { (void) cudaFreeHost(p); p = nullptr; }
    };
    for (int32_t s = 0; s < kNonUvaRingSlots; ++s) {
        free_gpu_ptr(stage_gather_k_i8_[s]);
        free_gpu_ptr(stage_gather_v_i8_[s]);
        free_gpu_ptr(stage_gather_k_scale_[s]);
        free_gpu_ptr(stage_gather_v_scale_[s]);
        free_gpu_ptr(stage_gather_h_[s]);
        free_gpu_ptr(stage_gather_dst_slot_[s]);
        free_host_ptr(stage_host_k_i8_[s]);
        free_host_ptr(stage_host_v_i8_[s]);
        free_host_ptr(stage_host_k_scale_[s]);
        free_host_ptr(stage_host_v_scale_[s]);
        free_host_ptr(stage_host_h_[s]);
        free_host_ptr(stage_host_dst_slot_[s]);
        free_host_ptr(stage_plan_host_src_[s]);
        free_host_ptr(stage_plan_host_dst_[s]);
        free_host_ptr(stage_plan_host_valid_[s]);
        if (stage_plan_ready_event_[s]) {
            (void) cudaEventDestroy(stage_plan_ready_event_[s]);
            stage_plan_ready_event_[s] = nullptr;
        }
        if (stage_slot_done_event_[s]) {
            (void) cudaEventDestroy(stage_slot_done_event_[s]);
            stage_slot_done_event_[s] = nullptr;
        }
    }
    non_uva_ring_idx_ = 0;
    free_gpu_ptr(stage_flush_k_i8_);
    free_gpu_ptr(stage_flush_v_i8_);
    free_gpu_ptr(stage_flush_k_scale_);
    free_gpu_ptr(stage_flush_v_scale_);
    free_gpu_ptr(stage_tile_k_i8_);
    free_gpu_ptr(stage_tile_v_i8_);
    free_gpu_ptr(stage_tile_k_scale_);
    free_gpu_ptr(stage_tile_v_scale_);
    prefill_tile_blocks_ = 0;
    use_uva_ = true;
    owns_hot_slabs_ = true;
    bg_capture_stream_.store(kNoCaptureStream, std::memory_order_release);

    if (capture_join_event_) {
        (void) cudaEventDestroy(capture_join_event_);
        capture_join_event_ = nullptr;
    }
    if (main_done_event_) {
        (void) cudaEventDestroy(main_done_event_);
        main_done_event_ = nullptr;
    }
    if (mut_done_event_) {
        (void) cudaEventDestroy(mut_done_event_);
        mut_done_event_ = nullptr;
    }
    has_main_done_event_ = false;
    mut_pending_ = false;
    mut_joined_stream_ = nullptr;
    max_device_seq_len_ = 0;
    max_device_seq_len_valid_ = true;
    if (bg_copy_stream_) {
        (void) cudaStreamDestroy(bg_copy_stream_);
        bg_copy_stream_ = nullptr;
    }
    if (non_uva_pack_tracker_) {
        auto* tracker = static_cast<NonUvaPackTracker*>(non_uva_pack_tracker_);
        tracker->clear_after_sync();
        delete tracker;
        non_uva_pack_tracker_ = nullptr;
    }
    if (bg_stream_) {
        (void) cudaStreamDestroy(bg_stream_);
        bg_stream_ = nullptr;
    }
    initialized_ = false;
}

OasisGgmlStatus OasisGgmlPool::set_layer_retrieval_head_mask(int32_t layer, uint64_t mask) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (cfg_.n_head_kv > 64 && mask != ~0ULL) {
        last_error_ = "set_layer_retrieval_head_mask: mixed masks require n_head_kv <= 64";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (cfg_.n_relative_extent > 0) {
        const uint64_t all_bits = (cfg_.n_head_kv >= 64) ? ~0ULL : ((1ULL << cfg_.n_head_kv) - 1ULL);
        if ((mask & all_bits) != all_bits) {
            last_error_ = "set_layer_retrieval_head_mask: n_relative_extent > 0 requires all KV heads to remain retrieval heads";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }
    if (!cfg_.has_per_head_mask()) {
        const uint64_t all_bits = (cfg_.n_head_kv >= 64) ? ~0ULL : ((1ULL << cfg_.n_head_kv) - 1ULL);
        const uint64_t masked = mask & all_bits;
        if (masked != all_bits && masked != 0ULL) {
            last_error_ = "set_layer_retrieval_head_mask: mixed masks require non-empty layer_retrieval_head_masks at init";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }
    vs = sync_background();
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = sync_layer_host_state_if_dirty(layer, nullptr);
    if (vs != OasisGgmlStatus::OK) return vs;
    auto& st = layers_[static_cast<size_t>(layer)];
    if (st.seq_len > 0) {
        last_error_ = "set_layer_retrieval_head_mask: layer already populated (call reset_layer first)";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (st.kv_source_layer != layer) {
        last_error_ = "set_layer_retrieval_head_mask: shared KV layer inherits its source layer's retrieval_head_mask";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    for (int32_t dl = layer + 1; dl < cfg_.n_full_layers; ++dl) {
        vs = sync_layer_host_state_if_dirty(dl, nullptr);
        if (vs != OasisGgmlStatus::OK) return vs;
        const auto& dep = layers_[static_cast<size_t>(dl)];
        if (dep.kv_source_layer == layer && dep.seq_len > 0) {
            last_error_ = "set_layer_retrieval_head_mask: dependent shared layer already populated (call reset_all first)";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }
    st.retrieval_head_mask = mask;
    for (int32_t dl = layer + 1; dl < cfg_.n_full_layers; ++dl) {
        auto& dep = layers_[static_cast<size_t>(dl)];
        if (dep.kv_source_layer == layer) {
            dep.retrieval_head_mask = mask;
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::sync_layer_host_state_if_dirty(int32_t layer, cudaStream_t stream) {
    auto& st = layers_[static_cast<size_t>(layer)];
    if (!st.device_state_dirty) return OasisGgmlStatus::OK;

    cudaError_t err = cudaStreamSynchronize(bg_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(sync_host_bg)");
    if (bg_copy_stream_ != nullptr) {
        err = cudaStreamSynchronize(bg_copy_stream_);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(sync_host_bg_copy)");
    }
    if (stream != nullptr) {
        err = cudaStreamSynchronize(stream);
    } else {
        err = cudaDeviceSynchronize();
    }
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(sync_host_main)");

    err = cudaMemcpy(&st.seq_len, st.d_seq_len, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy(d_seq_len -> host)");
    err = cudaMemcpy(&st.step, st.d_step, sizeof(int64_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy(d_step -> host)");
    st.flushed_blks = (st.seq_len > 0) ? ((st.seq_len - 1) / cfg_.block_size) : 0;
    st.device_state_dirty = false;
    mut_pending_ = false;
    mut_joined_stream_ = nullptr;
    if (st.seq_len > max_device_seq_len_) {
        max_device_seq_len_ = st.seq_len;
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::sync_host_state(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(sync_host_state)");
    int32_t max_len = 0;
    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        OasisGgmlStatus vs = sync_layer_host_state_if_dirty(l, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;
        max_len = std::max(max_len, layers_[static_cast<size_t>(l)].seq_len);
    }
    max_device_seq_len_ = max_len;
    max_device_seq_len_valid_ = true;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::ensure_mutation_joined(cudaStream_t stream) {
    if (!mut_pending_) return OasisGgmlStatus::OK;
    cudaError_t q = cudaEventQuery(mut_done_event_);
    if (q == cudaSuccess) {
        mut_pending_ = false;
        mut_joined_stream_ = nullptr;
        return OasisGgmlStatus::OK;
    }
    if (q != cudaErrorNotReady) {
        return set_cuda_error(q, "cudaEventQuery(mut_done_event)");
    }
    const bool is_special_stream =
        (stream == nullptr) ||
        (stream == cudaStreamLegacy) ||
        (stream == cudaStreamPerThread);
    if (is_special_stream || stream != mut_joined_stream_) {
        cudaError_t err = cudaStreamWaitEvent(stream, mut_done_event_, 0);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(mut_done_event)");
        if (mut_joined_stream_ == nullptr && !is_special_stream) {
            mut_joined_stream_ = stream;
        }
    }
    return OasisGgmlStatus::OK;
}

bool OasisGgmlPool::has_pending_lookahead() const noexcept {
    for (const auto& st : layers_) {
        if (st.lookahead_pending) return true;
    }
    return false;
}

OasisGgmlStatus OasisGgmlPool::join_all_pending_to_stream(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (!has_pending_lookahead() && !mut_pending_) return OasisGgmlStatus::OK;

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(join_all_pending)");

    OasisGgmlStatus ms = ensure_mutation_joined(main_stream);
    if (ms != OasisGgmlStatus::OK) return ms;
    for (auto& st : layers_) {
        if (st.lookahead_pending) {
            cudaError_t err = cudaStreamWaitEvent(main_stream, st.ready_event, 0);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(join_all_pending)");
            st.lookahead_pending = false;
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::record_main_stream_done(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(record_main_stream_done)");
    cudaError_t err = cudaEventRecord(main_done_event_, main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(main_done_event)");
    has_main_done_event_ = true;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::join_bg_in_capture(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    uintptr_t expected = reinterpret_cast<uintptr_t>(main_stream);
    if (!bg_capture_stream_.compare_exchange_strong(
            expected, kNoCaptureStream, std::memory_order_acq_rel, std::memory_order_acquire)) {
        return OasisGgmlStatus::OK;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(join_bg_in_capture)");

    cudaError_t err = cudaEventRecord(capture_join_event_, bg_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(capture_join_event)");
    err = cudaStreamWaitEvent(main_stream, capture_join_event_, 0);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(capture_join_event)");
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::refresh_mask(int32_t layer, cudaStream_t stream) {
    auto& st = layers_[static_cast<size_t>(layer)];
    if (cfg_.enable_mask) {
        const int32_t mask_heads = cfg_.mask_head_count();
        build_hot_slab_mask_f16_kernel<<<static_cast<unsigned int>(mask_heads), 256, 0, stream>>>(
            st.gpu_to_cpu,
            reinterpret_cast<__half*>(st.attn_mask_f16),
            mask_heads,
            cfg_.n_head_q,
            cfg_.n_head_kv,
            cfg_.resident_blocks(),
            cfg_.block_size,
            cfg_.mask_n_q_pad,
            st.seq_len,
            nullptr
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "build_hot_slab_mask_f16_kernel");
    }
    if (cfg_.n_relative_extent > 0 && st.hot_rel_pos != nullptr) {
        build_hot_rel_pos_kernel<<<1, 256, 0, stream>>>(
            st.gpu_to_cpu,
            st.hot_rel_pos,
            cfg_.resident_blocks(),
            cfg_.block_size,
            cfg_.sink_blocks,
            cfg_.local_slot_start(),
            cfg_.n_relative_extent,
            st.seq_len,
            nullptr
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "build_hot_rel_pos_kernel");
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::refresh_mask_dynamic(int32_t layer, cudaStream_t stream) {
    auto& st = layers_[static_cast<size_t>(layer)];
    if (cfg_.enable_mask) {
        const int32_t mask_heads = cfg_.mask_head_count();
        build_hot_slab_mask_f16_kernel<<<static_cast<unsigned int>(mask_heads), 256, 0, stream>>>(
            st.gpu_to_cpu,
            reinterpret_cast<__half*>(st.attn_mask_f16),
            mask_heads,
            cfg_.n_head_q,
            cfg_.n_head_kv,
            cfg_.resident_blocks(),
            cfg_.block_size,
            cfg_.mask_n_q_pad,
            0,
            st.d_seq_len
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "build_hot_slab_mask_f16_kernel(dynamic)");
    }
    if (cfg_.n_relative_extent > 0 && st.hot_rel_pos != nullptr) {
        build_hot_rel_pos_kernel<<<1, 256, 0, stream>>>(
            st.gpu_to_cpu,
            st.hot_rel_pos,
            cfg_.resident_blocks(),
            cfg_.block_size,
            cfg_.sink_blocks,
            cfg_.local_slot_start(),
            cfg_.n_relative_extent,
            0,
            st.d_seq_len
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "build_hot_rel_pos_kernel(dynamic)");
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::reset_layer(int32_t layer, cudaStream_t main_stream) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(reset_layer)");

    // Ensure no background lookahead is in flight on this layer (or any dependent shared layer
    // reading this owner's aliased index/host backing) before zeroing.
    vs = wait_layer_ready(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    if (st.kv_source_layer == layer) {
        for (int32_t dl = layer + 1; dl < cfg_.n_full_layers; ++dl) {
            if (layers_[static_cast<size_t>(dl)].kv_source_layer == layer) {
                vs = wait_layer_ready(dl, main_stream);
                if (vs != OasisGgmlStatus::OK) return vs;
            }
        }
    }
    const int64_t H_kv = cfg_.n_head_kv;
    const int64_t W = cfg_.resident_blocks();
    const int64_t M = cfg_.max_blocks();
    const int64_t C = std::max<int64_t>(kMaxTransferCap, cfg_.transfer_cap_c);

    cudaError_t err = cudaMemsetAsync(st.hot_k, 0, static_cast<size_t>(cfg_.hot_slab_bytes()), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(hot_k)");
    err = cudaMemsetAsync(st.hot_v, 0, static_cast<size_t>(cfg_.hot_slab_bytes()), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(hot_v)");
    err = cudaMemsetAsync(st.last_selected_step, 0, static_cast<size_t>(H_kv * W) * sizeof(int64_t), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(lrs)");
    err = cudaMemsetAsync(st.admit_valid, 0, static_cast<size_t>(H_kv * C) * sizeof(uint8_t), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(admit_valid)");
    err = cudaMemsetAsync(st.admitted_counter, 0, sizeof(uint64_t), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(admitted_counter)");
    if (st.tail_k_min != nullptr && st.kv_source_layer == layer) {
        err = cudaMemsetAsync(st.tail_k_min, 0, static_cast<size_t>(H_kv * cfg_.head_dim) * sizeof(float), main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(tail_k_min)");
        err = cudaMemsetAsync(st.tail_k_max, 0, static_cast<size_t>(H_kv * cfg_.head_dim) * sizeof(float), main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(tail_k_max)");
    }
    err = cudaMemsetAsync(st.d_seq_len, 0, sizeof(int32_t), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(d_seq_len)");
    err = cudaMemsetAsync(st.d_step, 0, sizeof(int64_t), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(d_step)");

    launch_fill_i32(st.gpu_to_cpu, H_kv * W, -1, main_stream);
    launch_fill_i32(st.cpu_to_gpu, H_kv * M, -1, main_stream);
    launch_fill_i32(st.src_cpu_blocks, H_kv * C, -1, main_stream);
    launch_fill_i32(st.dst_gpu_slots, H_kv * C, -1, main_stream);

    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "reset_layer(fill_i32)");

    st.seq_len = 0;
    st.flushed_blks = 0;
    st.step = 0;
    st.lookahead_pending = false;
    st.device_state_dirty = false;

    return refresh_mask(layer, main_stream);
}

OasisGgmlStatus OasisGgmlPool::reset_all(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(reset_all)");

    if (main_stream == nullptr) {
        // Ensure any in-flight non-blocking caller streams finish reading slabs/scratch before reset
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) return set_cuda_error(err, "cudaDeviceSynchronize(reset_all_pre)");
        if (!release_prefill_scratch(nullptr)) return OasisGgmlStatus::CUDA_ERROR;
    }

    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        OasisGgmlStatus st = reset_layer(l, main_stream);
        if (st != OasisGgmlStatus::OK) return st;
    }

    if (main_stream == nullptr) {
        // Ensure cleared slabs/tables/masks are visible to non-blocking caller streams (e.g. ggml-cuda)
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) return set_cuda_error(err, "cudaDeviceSynchronize(reset_all_post)");
        mut_pending_ = false;
        mut_joined_stream_ = nullptr;
    }
    max_device_seq_len_ = 0;
    max_device_seq_len_valid_ = true;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::truncate_layer(
    int32_t layer,
    int32_t new_seq_len,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;

    if (new_seq_len <= 0) {
        return reset_layer(layer, main_stream);
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(truncate_layer)");

    // Ensure no background lookahead is in flight on this layer (or any dependent shared layer
    // reading this owner's aliased index/host backing) and sync device scalars if CUDA graphs ran.
    vs = wait_layer_ready(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = sync_layer_host_state_if_dirty(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    if (st.kv_source_layer == layer) {
        for (int32_t dl = layer + 1; dl < cfg_.n_full_layers; ++dl) {
            if (layers_[static_cast<size_t>(dl)].kv_source_layer == layer) {
                vs = wait_layer_ready(dl, main_stream);
                if (vs != OasisGgmlStatus::OK) return vs;
            }
        }
    }
    if (new_seq_len >= st.seq_len) {
        return OasisGgmlStatus::OK;
    }

    const int32_t H_kv = cfg_.n_head_kv;
    const int32_t W = cfg_.resident_blocks();
    const int32_t M = cfg_.max_blocks();
    const int32_t B = cfg_.block_size;
    const int32_t D = cfg_.head_dim;

    const int32_t old_open_blk = (st.seq_len - 1) / B;
    const int32_t final_n_blks = (new_seq_len + B - 1) / B;
    const int32_t new_last_blk = final_n_blks - 1;
    const int32_t new_n_full = new_seq_len / B;
    const int32_t open_valid = new_seq_len - new_last_blk * B;  // in [1, B]
    const int32_t open_slot = (new_last_blk < cfg_.sink_blocks) ? new_last_blk : cfg_.tail_slot();

    const bool owns_backing = (st.kv_source_layer == layer);
    OasisGgmlLayerState st_trunc = st;
    if (!owns_backing) {
        st_trunc.tail_k_min = nullptr;
        st_trunc.tail_k_max = nullptr;
    }

    // Zero stale GPU index entries for blocks >= new_n_full (up through old_open_blk) on owning layers only
    if (owns_backing && old_open_blk >= new_n_full) {
        const int32_t zero_blks = old_open_blk - new_n_full + 1;
        dim3 zgrid(static_cast<unsigned int>(zero_blks), static_cast<unsigned int>(H_kv));
        if (cfg_.index_mode == OasisIndexMode::SPHERE_INT4) {
            zero_sphere_index_range_kernel<<<zgrid, 256, 0, main_stream>>>(
                st.sphere_packed, st.sphere_scale, reinterpret_cast<__half*>(st.sphere_radii),
                H_kv, M, D, new_n_full, zero_blks
            );
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "zero_sphere_index_range_kernel");
        } else {
            zero_quest_index_range_kernel<<<zgrid, 256, 0, main_stream>>>(
                st.idx_k_min, st.idx_k_max, st.idx_k_min_scale, st.idx_k_max_scale,
                H_kv, M, D, new_n_full, zero_blks
            );
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "zero_quest_index_range_kernel");
        }
    }

    if (new_last_blk == old_open_blk) {
        // Case 1: Truncating within the SAME active open block (not yet flushed to host INT8).
        // Tokens [0 .. open_valid) are already in hot_k/hot_v at `open_slot` and all other resident
        // slots remain valid (< new_last_blk). Zero [open_valid .. B) and recompute tail extrema (Quest, owner only).
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            dispatch_truncate_open_slot<__half>(cfg_, st_trunc, open_slot, open_valid, main_stream);
        } else {
            dispatch_truncate_open_slot<oasis_bf16>(cfg_, st_trunc, open_slot, open_valid, main_stream);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "truncate_open_slot_and_recompute_tail_kernel");

        st.seq_len = new_seq_len;
        st.flushed_blks = std::min(st.flushed_blks, new_n_full);
        set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, new_seq_len);
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(truncate_case1)");
        st.lookahead_pending = false;
        return refresh_mask(layer, main_stream);
    }

    if (use_uva_ && old_open_blk == new_last_blk + 1) {
        // Case 1b (UVA 1-block boundary fast rollback): zero host syncs, zero full-slab wipes/re-downloads!
        // Moves `new_last_blk` back from its local ring slot into `tail_slot` (or cleans sink slot),
        // restores the single evicted ring block from pinned host UVA (or moves it if in sparse slot),
        // preserves all retrieved sparse slots untouched.
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            dispatch_rollback_one_block_uva<__half>(cfg_, st_trunc, d_wht_signs_, new_seq_len, main_stream);
        } else {
            dispatch_rollback_one_block_uva<oasis_bf16>(cfg_, st_trunc, d_wht_signs_, new_seq_len, main_stream);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "rollback_one_block_uva_kernel(case1b)");

        st.seq_len = new_seq_len;
        st.flushed_blks = new_n_full;
        set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, new_seq_len);
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(truncate_case1b)");
        st.lookahead_pending = false;
        return refresh_mask(layer, main_stream);
    }

    // Case 2: new_last_blk < old_open_blk -> EVERY block in [0 .. new_last_blk] is guaranteed
    // already flushed to pinned host INT8 (`host_k_i8`/`host_v_i8`) and sealed in `idx_k_min/max`.
    // Re-seed hot-slab slots matching `append_prefill_chunk`'s exact OasisKV slot invariants:
    //   - Sink blocks [0 .. min(final_n_blks, sink_blocks)) -> slot b
    //   - Sparse slots -> most recent up to `sparse_blocks` blocks in [sink_blocks, ring_start_blk)
    //     (covers 100% of blocks when dense, i.e. final_n_blks <= W!)
    //   - Local ring -> [ring_start_blk, new_last_blk) -> lstart + (b - sink_blocks) % (local_blocks - 1)
    //   - Active open block `new_last_blk` (>= sink_blocks) -> tail_slot (W - 1)
    std::vector<int32_t> slot_to_blk_ret, slot_to_blk_loc;
    build_head_slot_maps(cfg_, final_n_blks, new_last_blk, slot_to_blk_ret, slot_to_blk_loc);

    // Snapshot previous per-head resident sparse blocks BEFORE clearing gpu_to_cpu so
    // suffix rollbacks (e.g., llama-server exact prefix reuse + 1-token re-eval) keep
    // already-retrieved sparse blocks hot in the GPU slab immediately on token 0!
    std::vector<int32_t> old_g2c(static_cast<size_t>(H_kv) * W, -1);
    cudaError_t err = cudaMemcpyAsync(
        old_g2c.data(), st.gpu_to_cpu, old_g2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_old_g2c)");
    err = cudaStreamSynchronize(main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(truncate_old_g2c)");

    const int32_t ring_cap = cfg_.local_blocks - 1;
    const int32_t ring_start_blk = std::max<int32_t>(cfg_.sink_blocks, new_last_blk - ring_cap);

    std::vector<int32_t> h_g2c(static_cast<size_t>(H_kv) * W, -1);
    for (int32_t h = 0; h < H_kv; ++h) {
        int32_t* dst_row = h_g2c.data() + static_cast<size_t>(h) * W;
        if (!is_retrieval_head(st.retrieval_head_mask, h)) {
            std::memcpy(dst_row, slot_to_blk_loc.data(), static_cast<size_t>(W) * sizeof(int32_t));
            continue;
        }
        std::memcpy(dst_row, slot_to_blk_ret.data(), static_cast<size_t>(W) * sizeof(int32_t));
        const int32_t elig_count = ring_start_blk - cfg_.sink_blocks;
        if (cfg_.sparse_blocks > 0 && elig_count > cfg_.sparse_blocks) {
            // Sparse regime: preserve valid previously retrieved blocks in [sink_blocks, ring_start_blk),
            // then fill remaining sparse slots with the most recent eligible blocks (preserving uniform occupancy).
            const int32_t s_begin = cfg_.sink_blocks;
            const int32_t s_end   = cfg_.local_slot_start();
            std::vector<int32_t> kept;
            kept.reserve(static_cast<size_t>(cfg_.sparse_blocks));
            const int32_t* prev_row = old_g2c.data() + static_cast<size_t>(h) * W;
            for (int32_t s = s_begin; s < s_end; ++s) {
                const int32_t b = prev_row[s];
                if (b >= cfg_.sink_blocks && b < ring_start_blk &&
                    std::find(kept.begin(), kept.end(), b) == kept.end()) {
                    kept.push_back(b);
                }
            }
            for (int32_t b = ring_start_blk - 1;
                 b >= cfg_.sink_blocks && static_cast<int32_t>(kept.size()) < cfg_.sparse_blocks;
                 --b) {
                if (std::find(kept.begin(), kept.end(), b) == kept.end()) {
                    kept.push_back(b);
                }
            }
            for (int32_t s = s_begin; s < s_end; ++s) {
                const int32_t ki = s - s_begin;
                dst_row[s] = (ki < static_cast<int32_t>(kept.size())) ? kept[static_cast<size_t>(ki)] : -1;
            }
        }
    }

    // Clear hot slab and rebuild gpu_to_cpu / cpu_to_gpu / last_selected_step
    err = cudaMemsetAsync(st.hot_k, 0, static_cast<size_t>(cfg_.hot_slab_bytes()), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(truncate_hot_k)");
    err = cudaMemsetAsync(st.hot_v, 0, static_cast<size_t>(cfg_.hot_slab_bytes()), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(truncate_hot_v)");
    err = cudaMemsetAsync(st.last_selected_step, 0, static_cast<size_t>(H_kv * W) * sizeof(int64_t), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(truncate_lrs)");
    launch_fill_i32(st.cpu_to_gpu, static_cast<int64_t>(H_kv) * M, -1, main_stream);

    err = cudaMemcpyAsync(st.gpu_to_cpu, h_g2c.data(), h_g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_g2c)");
    // Ensure pageable h_g2c is consumed before leaving scope
    err = cudaStreamSynchronize(main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(truncate_g2c)");

    apply_reseeded_tables_kernel<<<static_cast<unsigned int>(H_kv), 256, 0, main_stream>>>(
        st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step, H_kv, W, M, st.step
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "apply_reseeded_tables_kernel");

    // Populate hot_k / hot_v for all occupied slots from pinned host KV (INT8 or WHT-INT4)
    if (use_uva_) {
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            dispatch_reseed_uva<__half>(cfg_, st, d_wht_signs_, M, main_stream);
        } else {
            dispatch_reseed_uva<oasis_bf16>(cfg_, st, d_wht_signs_, M, main_stream);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "reseed_hot_slab_uva_kernel");
    } else {
        // Non-UVA fallback: double-buffered [2] stream of resident (h, slot, blk) pairs
        const int32_t max_batch = H_kv * std::max<int32_t>(kMaxTransferCap, cfg_.transfer_cap_c);
        const size_t blk_elems = static_cast<size_t>(B) * cfg_.host_kv_dim();
        const size_t blk_sc_elems = static_cast<size_t>(B);

        struct ReseedTask { int32_t h; int32_t slot; int32_t blk; };
        std::vector<ReseedTask> tasks;
        tasks.reserve(static_cast<size_t>(H_kv) * W);
        for (int32_t h = 0; h < H_kv; ++h) {
            const int32_t* row_map = h_g2c.data() + static_cast<size_t>(h) * W;
            for (int32_t s = 0; s < W; ++s) {
                int32_t b = row_map[s];
                if (b >= 0 && b < M) {
                    tasks.push_back({h, s, b});
                }
            }
        }

        // Wait for background streams before touching shared double-buffered staging ring
        err = cudaStreamSynchronize(bg_stream_);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(truncate_bg)");
        if (bg_copy_stream_ != nullptr) {
            err = cudaStreamSynchronize(bg_copy_stream_);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(truncate_bg_copy)");
        }

        int32_t batch_idx = 0;
        for (size_t off = 0; off < tasks.size(); off += static_cast<size_t>(max_batch), ++batch_idx) {
            const int32_t ring = batch_idx & 1;
            if (batch_idx >= kNonUvaRingSlots) {
                err = cudaEventSynchronize(stage_slot_done_event_[ring]);
                if (err != cudaSuccess) return set_cuda_error(err, "cudaEventSynchronize(truncate_ring)");
            }
            const int32_t cur_n = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(max_batch), tasks.size() - off));
            for (int32_t i = 0; i < cur_n; ++i) {
                const auto& tk = tasks[off + static_cast<size_t>(i)];
                const size_t src_blk_idx = static_cast<size_t>(tk.h) * M + static_cast<size_t>(tk.blk);
                const size_t dst_idx = static_cast<size_t>(i);
                std::memcpy(stage_host_k_i8_[ring] + dst_idx * blk_elems,
                            st.host_k_i8 + src_blk_idx * blk_elems, blk_elems * sizeof(int8_t));
                std::memcpy(stage_host_v_i8_[ring] + dst_idx * blk_elems,
                            st.host_v_i8 + src_blk_idx * blk_elems, blk_elems * sizeof(int8_t));
                std::memcpy(stage_host_k_scale_[ring] + dst_idx * blk_sc_elems,
                            st.host_k_scale + src_blk_idx * blk_sc_elems, blk_sc_elems * sizeof(float));
                std::memcpy(stage_host_v_scale_[ring] + dst_idx * blk_sc_elems,
                            st.host_v_scale + src_blk_idx * blk_sc_elems, blk_sc_elems * sizeof(float));
                stage_host_h_[ring][dst_idx] = tk.h;
                stage_host_dst_slot_[ring][dst_idx] = tk.slot;
            }
            const size_t n_v = static_cast<size_t>(cur_n);
            err = cudaMemcpyAsync(stage_gather_k_i8_[ring], stage_host_k_i8_[ring],
                                  n_v * blk_elems * sizeof(int8_t), cudaMemcpyHostToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_k_i8)");
            err = cudaMemcpyAsync(stage_gather_v_i8_[ring], stage_host_v_i8_[ring],
                                  n_v * blk_elems * sizeof(int8_t), cudaMemcpyHostToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_v_i8)");
            err = cudaMemcpyAsync(stage_gather_k_scale_[ring], stage_host_k_scale_[ring],
                                  n_v * blk_sc_elems * sizeof(float), cudaMemcpyHostToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_k_scale)");
            err = cudaMemcpyAsync(stage_gather_v_scale_[ring], stage_host_v_scale_[ring],
                                  n_v * blk_sc_elems * sizeof(float), cudaMemcpyHostToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_v_scale)");
            err = cudaMemcpyAsync(stage_gather_h_[ring], stage_host_h_[ring],
                                  n_v * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_h)");
            err = cudaMemcpyAsync(stage_gather_dst_slot_[ring], stage_host_dst_slot_[ring],
                                  n_v * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_dst_slot)");

            if (cfg_.kv_dtype == OasisGgmlDType::F16) {
                dispatch_staged_gather<__half>(
                    cfg_, st, d_wht_signs_,
                    stage_gather_k_i8_[ring], stage_gather_v_i8_[ring],
                    stage_gather_k_scale_[ring], stage_gather_v_scale_[ring],
                    stage_gather_h_[ring], stage_gather_dst_slot_[ring],
                    cur_n, main_stream);
            } else {
                dispatch_staged_gather<oasis_bf16>(
                    cfg_, st, d_wht_signs_,
                    stage_gather_k_i8_[ring], stage_gather_v_i8_[ring],
                    stage_gather_k_scale_[ring], stage_gather_v_scale_[ring],
                    stage_gather_h_[ring], stage_gather_dst_slot_[ring],
                    cur_n, main_stream);
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "staged_gather_hot_slab_int8_kernel(truncate)");
            err = cudaEventRecord(stage_slot_done_event_[ring], main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(truncate_ring)");
        }
        if (batch_idx > 0) {
            err = cudaStreamSynchronize(main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(truncate_done)");
        }
    }

    // Zero tokens [open_valid .. B) in open_slot and recompute exact FP32 tail_k_min/tail_k_max (owner only)
    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        dispatch_truncate_open_slot<__half>(cfg_, st_trunc, open_slot, open_valid, main_stream);
    } else {
        dispatch_truncate_open_slot<oasis_bf16>(cfg_, st_trunc, open_slot, open_valid, main_stream);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "truncate_open_slot_and_recompute_tail_kernel");

    st.seq_len = new_seq_len;
    st.flushed_blks = new_n_full;
    set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, new_seq_len);
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(truncate_case2)");
    st.lookahead_pending = false;
    return refresh_mask(layer, main_stream);
}

OasisGgmlStatus OasisGgmlPool::truncate_all(int32_t new_seq_len, cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (new_seq_len <= 0) {
        return reset_all(main_stream);
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(truncate_all)");

    if (main_stream == nullptr) {
        // Wait for any in-flight non-blocking caller streams & bg_stream before mutating slabs/scratch
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) return set_cuda_error(err, "cudaDeviceSynchronize(truncate_all_pre)");
        if (!release_prefill_scratch(nullptr)) return OasisGgmlStatus::CUDA_ERROR;
    }

    int32_t max_len = 0;
    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        OasisGgmlStatus st = truncate_layer(l, new_seq_len, main_stream);
        if (st != OasisGgmlStatus::OK) return st;
        max_len = std::max(max_len, layers_[static_cast<size_t>(l)].seq_len);
    }

    if (main_stream == nullptr) {
        // Ensure truncated slabs/tables/masks are visible to non-blocking caller streams
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) return set_cuda_error(err, "cudaDeviceSynchronize(truncate_all_post)");
        mut_pending_ = false;
        mut_joined_stream_ = nullptr;
    }
    max_device_seq_len_ = max_len;
    max_device_seq_len_valid_ = true;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::truncate_fast_dynamic_layer(
    int32_t layer,
    int32_t new_seq_len,
    int32_t expected_old_seq_len,
    cudaStream_t stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    const int32_t H_kv = cfg_.n_head_kv;
    const int32_t M = cfg_.max_blocks();
    const int32_t B = cfg_.block_size;
    const int32_t D = cfg_.head_dim;

    const int32_t old_open_blk = (expected_old_seq_len - 1) / B;
    const int32_t new_last_blk = (new_seq_len - 1) / B;
    const int32_t new_n_full   = new_seq_len / B;
    const bool owns_backing    = (st.kv_source_layer == layer);

    OasisGgmlLayerState st_trunc = st;
    if (!owns_backing) {
        st_trunc.tail_k_min = nullptr;
        st_trunc.tail_k_max = nullptr;
    }

    // Zero stale GPU index entries for blocks in [new_n_full .. old_open_blk] on owning layers
    // (guarded on device by the exact same <= 1-block predicate as rollback_one_block_uva_kernel)
    if (owns_backing && old_open_blk >= new_n_full) {
        const int32_t zero_blks = old_open_blk - new_n_full + 1;
        dim3 zgrid(static_cast<unsigned int>(zero_blks), static_cast<unsigned int>(H_kv));
        if (cfg_.index_mode == OasisIndexMode::SPHERE_INT4) {
            zero_sphere_index_range_kernel<<<zgrid, 256, 0, stream>>>(
                st.sphere_packed, st.sphere_scale, reinterpret_cast<__half*>(st.sphere_radii),
                H_kv, M, D, new_n_full, zero_blks, st.d_seq_len, new_seq_len, B);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "zero_sphere_index_range_kernel(fast)");
        } else {
            zero_quest_index_range_kernel<<<zgrid, 256, 0, stream>>>(
                st.idx_k_min, st.idx_k_max, st.idx_k_min_scale, st.idx_k_max_scale,
                H_kv, M, D, new_n_full, zero_blks, st.d_seq_len, new_seq_len, B);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "zero_quest_index_range_kernel(fast)");
        }
    }

    // Pure-GPU rollback reading `*d_seq_len` on device (handles both Case 1 and Case 1b 1-block rollback)
    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        dispatch_rollback_one_block_uva<__half>(cfg_, st_trunc, d_wht_signs_, new_seq_len, stream);
    } else {
        dispatch_rollback_one_block_uva<oasis_bf16>(cfg_, st_trunc, d_wht_signs_, new_seq_len, stream);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "rollback_one_block_uva_kernel(fast_async)");

    // Belt-and-suspenders device guard: only publish `new_seq_len` if `*d_seq_len` was within <= 1 block.
    clamp_seq_len_if_rollback_ok_kernel<<<1, 1, 0, stream>>>(st.d_seq_len, new_seq_len, B);
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "clamp_seq_len_if_rollback_ok_kernel(fast_async)");

    // If host state was already authoritative (eager -np > 1 or warmup), keep it exact so the
    // next eager verify joins `mut_done_event_` on GPU with zero host synchronization!
    if (!st.device_state_dirty && st.seq_len > new_seq_len) {
        const int32_t cur_open_blk = (st.seq_len - 1) / B;
        st.seq_len = new_seq_len;
        st.flushed_blks = (cur_open_blk == new_last_blk + 1)
            ? new_n_full
            : std::min(st.flushed_blks, new_n_full);
    }
    st.lookahead_pending = false;
    return refresh_mask_dynamic(layer, stream);
}

OasisGgmlStatus OasisGgmlPool::truncate_fast_async(
    int32_t new_seq_len,
    int32_t expected_old_seq_len
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (new_seq_len <= 0) {
        return reset_all(nullptr);
    }
    const int32_t B = cfg_.block_size;
    // Never trust a caller hint to underestimate the device length: require our internal upper bound
    // `max_device_seq_len_` to be valid, and check 1-block eligibility against `max(bound, hint)`.
    const int32_t safe_old_seq_len = std::max(max_device_seq_len_, expected_old_seq_len);
    const bool eligible = use_uva_ && has_main_done_event_ && max_device_seq_len_valid_ &&
                          safe_old_seq_len > new_seq_len &&
                          (((safe_old_seq_len - 1) / B) - ((new_seq_len - 1) / B) <= 1);
    if (!eligible) {
        return truncate_all(new_seq_len, nullptr);
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(truncate_fast_async)");

    // Stream-order bg_stream_ strictly AFTER the last compute/graph launch on main_stream (0 CPU stall!)
    cudaError_t err = cudaStreamWaitEvent(bg_stream_, main_done_event_, 0);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(bg_wait_main_done)");

    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        OasisGgmlStatus st = truncate_fast_dynamic_layer(l, new_seq_len, safe_old_seq_len, bg_stream_);
        if (st != OasisGgmlStatus::OK) return st;
    }

    err = cudaEventRecord(mut_done_event_, bg_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(mut_done_event)");
    mut_pending_ = true;
    mut_joined_stream_ = nullptr;
    max_device_seq_len_ = std::min(max_device_seq_len_, new_seq_len);
    return OasisGgmlStatus::OK;
}

namespace {

struct Okvs1Header {
    char     magic[8];       // "OKVS1\0\0\0"
    uint32_t version;        // 2 (standard) or 3 (Shared-KV layer_kv_source table)
    int32_t  n_full_layers;
    int32_t  n_head_kv;
    int32_t  head_dim;
    int32_t  block_size;
    int32_t  index_mode;
    int32_t  host_quant;
    int32_t  kv_dtype;
    int32_t  seq_len;
    uint32_t payload_crc32;
    int64_t  step;
    uint64_t payload_bytes;
    uint64_t wht_seed;
    int32_t  rope_dim;
    int32_t  reserved;
};
static_assert(sizeof(Okvs1Header) == 80, "Okvs1Header must be exactly 80 bytes");

// Fast slice-by-8 IEEE 802.3 CRC32 (bit-identical to standard reflected CRC32, ~6-8x faster).
inline uint32_t okvs1_crc32(const uint8_t* data, size_t len) noexcept {
    static uint32_t tables[8][256];
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            tables[0][i] = c;
        }
        for (int t = 1; t < 8; ++t) {
            for (uint32_t i = 0; i < 256u; ++i) {
                const uint32_t prev = tables[t - 1][i];
                tables[t][i] = (prev >> 8) ^ tables[0][prev & 0xFFu];
            }
        }
    });
    uint32_t crc = 0xFFFFFFFFu;
    size_t i = 0;
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    while (i + 8 <= len) {
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, data + i, 4);
        std::memcpy(&hi, data + i + 4, 4);
        lo ^= crc;
        crc = tables[7][lo & 0xFFu] ^
              tables[6][(lo >> 8) & 0xFFu] ^
              tables[5][(lo >> 16) & 0xFFu] ^
              tables[4][(lo >> 24) & 0xFFu] ^
              tables[3][hi & 0xFFu] ^
              tables[2][(hi >> 8) & 0xFFu] ^
              tables[1][(hi >> 16) & 0xFFu] ^
              tables[0][(hi >> 24) & 0xFFu];
        i += 8;
    }
#endif
    while (i < len) {
        crc = tables[0][(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
        ++i;
    }
    return crc ^ 0xFFFFFFFFu;
}

inline bool okvs1_has_shared_layers(const OasisGgmlConfig& cfg) noexcept {
    return cfg.n_kv_owner_layers() < cfg.n_full_layers;
}

inline uint64_t okvs1_sharing_map_bytes(const OasisGgmlConfig& cfg) noexcept {
    return okvs1_has_shared_layers(cfg)
        ? (static_cast<uint64_t>(cfg.n_full_layers) * sizeof(int32_t))
        : 0u;
}

inline uint64_t okvs1_expected_payload_bytes(const OasisGgmlConfig& cfg, int32_t seq_len) noexcept {
    const uint64_t map_bytes = okvs1_sharing_map_bytes(cfg);
    if (seq_len <= 0) return map_bytes;
    const uint64_t L = static_cast<uint64_t>(cfg.n_kv_owner_layers());
    const uint64_t H_kv = static_cast<uint64_t>(cfg.n_head_kv);
    const uint64_t D = static_cast<uint64_t>(cfg.head_dim);
    const uint64_t B = static_cast<uint64_t>(cfg.block_size);
    const uint64_t HK_DIM = static_cast<uint64_t>(cfg.host_kv_dim());
    const uint64_t n_full = static_cast<uint64_t>(seq_len / cfg.block_size);
    const uint64_t rem = static_cast<uint64_t>(seq_len % cfg.block_size);
    const bool is_sphere = (cfg.index_mode == OasisIndexMode::SPHERE_INT4);

    uint64_t per_layer = 0u;
    if (n_full > 0u) {
        // Compressed host K, V + FP32 scales
        per_layer += 2u * H_kv * n_full * B * HK_DIM;
        per_layer += 2u * H_kv * n_full * B * sizeof(float);
        // Compressed GPU index for [0, n_full)
        if (is_sphere) {
            per_layer += H_kv * n_full * (D / 2u);
            per_layer += H_kv * n_full * sizeof(float);
            per_layer += H_kv * n_full * 2u * sizeof(uint16_t);
        } else {
            per_layer += 2u * H_kv * n_full * D;
            per_layer += 2u * H_kv * n_full * sizeof(float);
        }
    }
    if (!is_sphere) {
        // Exact FP32 tail_k_min, tail_k_max
        per_layer += 2u * H_kv * D * sizeof(float);
    }
    if (rem > 0u) {
        // Exact F16/BF16 open tail K, V ([H_kv, rem, D] * 2 bytes)
        per_layer += 2u * H_kv * rem * D * 2u;
    }
    return map_bytes + L * per_layer;
}

}  // namespace

OasisGgmlStatus OasisGgmlPool::export_state_size(
    size_t* out_size,
    cudaStream_t main_stream
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (out_size == nullptr) {
        last_error_ = "export_state_size: null out_size";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(export_state_size)");

    OasisGgmlStatus vs = sync_host_state(main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    const int32_t seq_len = layers_[0].seq_len;
    for (int32_t l = 1; l < cfg_.n_full_layers; ++l) {
        if (layers_[static_cast<size_t>(l)].seq_len != seq_len) {
            last_error_ = "export_state_size: layers have mismatched seq_len";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }
    const uint64_t payload_bytes = okvs1_expected_payload_bytes(cfg_, seq_len);
    *out_size = sizeof(Okvs1Header) + static_cast<size_t>(payload_bytes);
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::export_state(
    std::vector<uint8_t>& out_bytes,
    cudaStream_t main_stream
) {
    size_t total_size = 0;
    OasisGgmlStatus vs = export_state_size(&total_size, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    out_bytes.resize(total_size);
    size_t written = 0;
    return export_state_into(out_bytes.data(), out_bytes.size(), &written, main_stream);
}

OasisGgmlStatus OasisGgmlPool::export_state_into(
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written,
    cudaStream_t main_stream
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (out_buf == nullptr) {
        last_error_ = "export_state_into: null out_buf";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(export_state)");

    // Ensure all async lookahead and stream work is complete and device scalars are synced
    OasisGgmlStatus vs = sync_background();
    if (vs != OasisGgmlStatus::OK) return vs;
    cudaError_t err = (main_stream != nullptr) ? cudaStreamSynchronize(main_stream) : cudaDeviceSynchronize();
    if (err != cudaSuccess) return set_cuda_error(err, "cudaSync(export_state_pre)");
    vs = sync_host_state(main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    const int32_t seq_len = layers_[0].seq_len;
    const int64_t step = layers_[0].step;
    for (int32_t l = 1; l < cfg_.n_full_layers; ++l) {
        if (layers_[static_cast<size_t>(l)].seq_len != seq_len) {
            last_error_ = "export_state: layers have mismatched seq_len";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }

    const int32_t H_kv = cfg_.n_head_kv;
    const int32_t D = cfg_.head_dim;
    const int32_t B = cfg_.block_size;
    const int32_t M = cfg_.max_blocks();
    const int32_t HK_DIM = cfg_.host_kv_dim();
    const int32_t n_full = seq_len / B;
    const int32_t rem = seq_len % B;
    const bool is_sphere = (cfg_.index_mode == OasisIndexMode::SPHERE_INT4);

    // If seq_len > 0 and ends on an exact block boundary, ensure the completed active block
    // (which may not yet be flushed after single-token decode) is flushed & sealed idempotently
    // without mutating hot_k/hot_v, page tables, or tail extrema.
    if (seq_len > 0 && rem == 0) {
        const int32_t open_blk = n_full - 1;
        const int32_t open_slot = (open_blk < cfg_.sink_blocks) ? open_blk : cfg_.tail_slot();
        bool flushed_any = false;
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            auto& st = layers_[static_cast<size_t>(l)];
            if (st.kv_source_layer != l) {
                st.flushed_blks = n_full;
                continue;
            }
            if (st.flushed_blks >= n_full) continue;
            flushed_any = true;
            int8_t* flush_k = use_uva_ ? st.dev_host_k_i8 : stage_flush_k_i8_;
            int8_t* flush_v = use_uva_ ? st.dev_host_v_i8 : stage_flush_v_i8_;
            float*  flush_ks = use_uva_ ? st.dev_host_k_scale : stage_flush_k_scale_;
            float*  flush_vs = use_uva_ ? st.dev_host_v_scale : stage_flush_v_scale_;
            const int32_t cpu_M = use_uva_ ? M : 1;
            const int32_t cpu_dst_blk = use_uva_ ? open_blk : 0;

            if (cfg_.kv_dtype == OasisGgmlDType::F16) {
                dispatch_flush_rotate<__half>(
                    cfg_, st, d_wht_signs_, flush_k, flush_v, flush_ks, flush_vs,
                    open_slot, open_blk, cpu_M, cpu_dst_blk, -1, -1, -1,
                    nullptr, nullptr, ~0ULL, main_stream);
            } else {
                dispatch_flush_rotate<oasis_bf16>(
                    cfg_, st, d_wht_signs_, flush_k, flush_v, flush_ks, flush_vs,
                    open_slot, open_blk, cpu_M, cpu_dst_blk, -1, -1, -1,
                    nullptr, nullptr, ~0ULL, main_stream);
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "export_state(flush_boundary_block)");

            if (!use_uva_) {
                const size_t blk_kv_bytes = static_cast<size_t>(B) * HK_DIM;
                const size_t blk_sc_bytes = static_cast<size_t>(B) * sizeof(float);
                const size_t host_kv_pitch = static_cast<size_t>(M) * blk_kv_bytes;
                const size_t host_sc_pitch = static_cast<size_t>(M) * blk_sc_bytes;
                const size_t kv_off = static_cast<size_t>(open_blk) * blk_kv_bytes;
                const size_t sc_off = static_cast<size_t>(open_blk) * blk_sc_bytes;
                err = cudaMemcpy2DAsync(st.host_k_i8 + kv_off, host_kv_pitch, stage_flush_k_i8_, blk_kv_bytes,
                                        blk_kv_bytes, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "export_state(flush_k_i8)");
                err = cudaMemcpy2DAsync(st.host_v_i8 + kv_off, host_kv_pitch, stage_flush_v_i8_, blk_kv_bytes,
                                        blk_kv_bytes, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "export_state(flush_v_i8)");
                err = cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(st.host_k_scale) + sc_off, host_sc_pitch,
                                        stage_flush_k_scale_, blk_sc_bytes,
                                        blk_sc_bytes, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "export_state(flush_k_scale)");
                err = cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(st.host_v_scale) + sc_off, host_sc_pitch,
                                        stage_flush_v_scale_, blk_sc_bytes,
                                        blk_sc_bytes, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "export_state(flush_v_scale)");
            }
            st.flushed_blks = n_full;
        }
        if (flushed_any) {
            err = (main_stream != nullptr) ? cudaStreamSynchronize(main_stream) : cudaDeviceSynchronize();
            if (err != cudaSuccess) return set_cuda_error(err, "cudaSync(export_state_flush)");
        }
    }

    const uint64_t payload_bytes = okvs1_expected_payload_bytes(cfg_, seq_len);
    const size_t total_bytes = sizeof(Okvs1Header) + static_cast<size_t>(payload_bytes);
    if (out_cap < total_bytes) {
        last_error_ = "export_state_into: output buffer too small";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    uint8_t* ptr = out_buf + sizeof(Okvs1Header);
    const bool has_shared = okvs1_has_shared_layers(cfg_);
    if (has_shared) {
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            const uint32_t src = static_cast<uint32_t>(cfg_.kv_source_layer(l));
            ptr[0] = static_cast<uint8_t>(src & 0xFFu);
            ptr[1] = static_cast<uint8_t>((src >> 8) & 0xFFu);
            ptr[2] = static_cast<uint8_t>((src >> 16) & 0xFFu);
            ptr[3] = static_cast<uint8_t>((src >> 24) & 0xFFu);
            ptr += 4;
        }
    }

    auto write_host_2d = [&](const void* src_base, size_t src_pitch, size_t row_bytes, size_t rows) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(src_base);
        for (size_t r = 0; r < rows; ++r) {
            std::memcpy(ptr, src + r * src_pitch, row_bytes);
            ptr += row_bytes;
        }
    };

    auto write_dev_2d = [&](const void* dev_base, size_t dev_pitch, size_t row_bytes, size_t rows, const char* tag) -> OasisGgmlStatus {
        cudaError_t e = cudaMemcpy2D(ptr, row_bytes, dev_base, dev_pitch, row_bytes, rows, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return set_cuda_error(e, tag);
        ptr += row_bytes * rows;
        return OasisGgmlStatus::OK;
    };

    std::vector<uint8_t> nhd_tmp;
    if (rem > 0 && cfg_.layout == OasisGgmlLayout::GGML_NHD) {
        nhd_tmp.resize(static_cast<size_t>(rem) * H_kv * D * 2u);
    }

    if (seq_len > 0) {
        const size_t blk_kv_bytes = static_cast<size_t>(B) * HK_DIM;
        const size_t blk_sc_bytes = static_cast<size_t>(B) * sizeof(float);
        const size_t host_kv_pitch = static_cast<size_t>(M) * blk_kv_bytes;
        const size_t host_sc_pitch = static_cast<size_t>(M) * blk_sc_bytes;
        const size_t full_kv_row = static_cast<size_t>(n_full) * blk_kv_bytes;
        const size_t full_sc_row = static_cast<size_t>(n_full) * blk_sc_bytes;
        const int32_t open_slot = (n_full < cfg_.sink_blocks) ? n_full : cfg_.tail_slot();

        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            const auto& st = layers_[static_cast<size_t>(l)];
            if (st.kv_source_layer != l) continue;

            if (n_full > 0) {
                write_host_2d(st.host_k_i8, host_kv_pitch, full_kv_row, static_cast<size_t>(H_kv));
                write_host_2d(st.host_v_i8, host_kv_pitch, full_kv_row, static_cast<size_t>(H_kv));
                write_host_2d(st.host_k_scale, host_sc_pitch, full_sc_row, static_cast<size_t>(H_kv));
                write_host_2d(st.host_v_scale, host_sc_pitch, full_sc_row, static_cast<size_t>(H_kv));

                if (is_sphere) {
                    const size_t d_half = static_cast<size_t>(D / 2);
                    vs = write_dev_2d(st.sphere_packed, static_cast<size_t>(M) * d_half,
                                      static_cast<size_t>(n_full) * d_half, static_cast<size_t>(H_kv), "export(sphere_packed)");
                    if (vs != OasisGgmlStatus::OK) return vs;
                    vs = write_dev_2d(st.sphere_scale, static_cast<size_t>(M) * sizeof(float),
                                      static_cast<size_t>(n_full) * sizeof(float), static_cast<size_t>(H_kv), "export(sphere_scale)");
                    if (vs != OasisGgmlStatus::OK) return vs;
                    vs = write_dev_2d(st.sphere_radii, static_cast<size_t>(M) * 2u * sizeof(uint16_t),
                                      static_cast<size_t>(n_full) * 2u * sizeof(uint16_t), static_cast<size_t>(H_kv), "export(sphere_radii)");
                    if (vs != OasisGgmlStatus::OK) return vs;
                } else {
                    const size_t d_bytes = static_cast<size_t>(D);
                    vs = write_dev_2d(st.idx_k_min, static_cast<size_t>(M) * d_bytes,
                                      static_cast<size_t>(n_full) * d_bytes, static_cast<size_t>(H_kv), "export(idx_k_min)");
                    if (vs != OasisGgmlStatus::OK) return vs;
                    vs = write_dev_2d(st.idx_k_max, static_cast<size_t>(M) * d_bytes,
                                      static_cast<size_t>(n_full) * d_bytes, static_cast<size_t>(H_kv), "export(idx_k_max)");
                    if (vs != OasisGgmlStatus::OK) return vs;
                    vs = write_dev_2d(st.idx_k_min_scale, static_cast<size_t>(M) * sizeof(float),
                                      static_cast<size_t>(n_full) * sizeof(float), static_cast<size_t>(H_kv), "export(idx_k_min_scale)");
                    if (vs != OasisGgmlStatus::OK) return vs;
                    vs = write_dev_2d(st.idx_k_max_scale, static_cast<size_t>(M) * sizeof(float),
                                      static_cast<size_t>(n_full) * sizeof(float), static_cast<size_t>(H_kv), "export(idx_k_max_scale)");
                    if (vs != OasisGgmlStatus::OK) return vs;
                }
            }

            if (!is_sphere) {
                const size_t tail_bytes = static_cast<size_t>(H_kv) * D * sizeof(float);
                err = cudaMemcpy(ptr, st.tail_k_min, tail_bytes, cudaMemcpyDeviceToHost);
                if (err != cudaSuccess) return set_cuda_error(err, "export(tail_k_min)");
                ptr += tail_bytes;
                err = cudaMemcpy(ptr, st.tail_k_max, tail_bytes, cudaMemcpyDeviceToHost);
                if (err != cudaSuccess) return set_cuda_error(err, "export(tail_k_max)");
                ptr += tail_bytes;
            }

            if (rem > 0) {
                const size_t tok_vec_bytes = static_cast<size_t>(D) * 2u;
                const size_t head_rem_bytes = static_cast<size_t>(rem) * tok_vec_bytes;
                const auto copy_open_tensor = [&](const void* hot_base, const char* tag) -> OasisGgmlStatus {
                    if (cfg_.layout == OasisGgmlLayout::GGML_HND) {
                        const uint8_t* src = reinterpret_cast<const uint8_t*>(hot_base) +
                                             static_cast<size_t>(open_slot) * cfg_.hot_slot_stride() * 2u;
                        return write_dev_2d(src, static_cast<size_t>(cfg_.hot_head_stride()) * 2u,
                                            head_rem_bytes, static_cast<size_t>(H_kv), tag);
                    } else {
                        const uint8_t* src = reinterpret_cast<const uint8_t*>(hot_base) +
                                             static_cast<size_t>(open_slot) * cfg_.hot_slot_stride() * 2u;
                        cudaError_t e = cudaMemcpy(nhd_tmp.data(), src, nhd_tmp.size(), cudaMemcpyDeviceToHost);
                        if (e != cudaSuccess) return set_cuda_error(e, tag);
                        for (int32_t h = 0; h < H_kv; ++h) {
                            for (int32_t t = 0; t < rem; ++t) {
                                const size_t src_off = (static_cast<size_t>(t) * H_kv + h) * tok_vec_bytes;
                                std::memcpy(ptr, nhd_tmp.data() + src_off, tok_vec_bytes);
                                ptr += tok_vec_bytes;
                            }
                        }
                        return OasisGgmlStatus::OK;
                    }
                };
                vs = copy_open_tensor(st.hot_k, "export(open_tail_k)");
                if (vs != OasisGgmlStatus::OK) return vs;
                vs = copy_open_tensor(st.hot_v, "export(open_tail_v)");
                if (vs != OasisGgmlStatus::OK) return vs;
            }
        }
    }

    Okvs1Header hdr{};
    std::memcpy(hdr.magic, "OKVS1\0\0\0", 8);
    hdr.version = has_shared ? 3u : 2u;
    hdr.n_full_layers = cfg_.n_full_layers;
    hdr.n_head_kv = cfg_.n_head_kv;
    hdr.head_dim = cfg_.head_dim;
    hdr.block_size = cfg_.block_size;
    hdr.index_mode = static_cast<int32_t>(cfg_.index_mode);
    hdr.host_quant = static_cast<int32_t>(cfg_.host_quant);
    hdr.kv_dtype = static_cast<int32_t>(cfg_.kv_dtype);
    hdr.seq_len = seq_len;
    hdr.step = step;
    hdr.payload_bytes = payload_bytes;
    hdr.wht_seed = cfg_.wht_seed;
    hdr.rope_dim = cfg_.rope_dim;
    hdr.reserved = 0;
    hdr.payload_crc32 = okvs1_crc32(out_buf + sizeof(Okvs1Header), static_cast<size_t>(payload_bytes));
    std::memcpy(out_buf, &hdr, sizeof(Okvs1Header));
    if (out_written != nullptr) {
        *out_written = total_bytes;
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::import_state(
    const uint8_t* data,
    size_t size,
    cudaStream_t main_stream
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (data == nullptr || size < sizeof(Okvs1Header)) {
        last_error_ = "import_state: buffer too small for OKVS1 header";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    Okvs1Header hdr{};
    std::memcpy(&hdr, data, sizeof(Okvs1Header));
    if (std::memcmp(hdr.magic, "OKVS1\0\0\0", 8) != 0) {
        last_error_ = "import_state: invalid OKVS1 magic";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const bool has_shared = okvs1_has_shared_layers(cfg_);
    const uint32_t expected_version = has_shared ? 3u : 2u;
    if (hdr.version != expected_version) {
        last_error_ = "import_state: unsupported or mismatched OKVS1 version";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (hdr.n_full_layers != cfg_.n_full_layers ||
        hdr.n_head_kv != cfg_.n_head_kv ||
        hdr.head_dim != cfg_.head_dim ||
        hdr.block_size != cfg_.block_size ||
        hdr.index_mode != static_cast<int32_t>(cfg_.index_mode) ||
        hdr.host_quant != static_cast<int32_t>(cfg_.host_quant) ||
        hdr.kv_dtype != static_cast<int32_t>(cfg_.kv_dtype) ||
        hdr.wht_seed != cfg_.wht_seed ||
        hdr.rope_dim != cfg_.rope_dim ||
        hdr.reserved != 0) {
        last_error_ = "import_state: geometry, WHT seed, rope_dim, or quantization signature mismatch";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (hdr.seq_len < 0 || hdr.seq_len > cfg_.max_seq_len || hdr.step < 0) {
        last_error_ = "import_state: seq_len or step out of range";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }
    const uint64_t avail_payload = static_cast<uint64_t>(size - sizeof(Okvs1Header));
    const uint64_t expected_payload = okvs1_expected_payload_bytes(cfg_, hdr.seq_len);
    if (hdr.payload_bytes != avail_payload || hdr.payload_bytes != expected_payload) {
        last_error_ = "import_state: payload size mismatch";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const uint8_t* payload = data + sizeof(Okvs1Header);
    const uint32_t got_crc = okvs1_crc32(payload, static_cast<size_t>(hdr.payload_bytes));
    if (got_crc != hdr.payload_crc32) {
        last_error_ = "import_state: CRC32 mismatch (corrupted OKVS1 payload)";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const uint64_t map_bytes = okvs1_sharing_map_bytes(cfg_);
    if (has_shared) {
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            const size_t off = static_cast<size_t>(l) * 4u;
            const uint32_t got_src =
                static_cast<uint32_t>(payload[off + 0u]) |
                (static_cast<uint32_t>(payload[off + 1u]) << 8) |
                (static_cast<uint32_t>(payload[off + 2u]) << 16) |
                (static_cast<uint32_t>(payload[off + 3u]) << 24);
            if (got_src != static_cast<uint32_t>(cfg_.kv_source_layer(l))) {
                last_error_ = "import_state: shared-KV layer map mismatch";
                return OasisGgmlStatus::INVALID_ARGUMENT;
            }
        }
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(import_state)");

    OasisGgmlStatus vs = sync_background();
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = reset_all(main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    if (hdr.seq_len == 0) {
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            auto& st = layers_[static_cast<size_t>(l)];
            st.step = hdr.step;
            set_i64_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_step, hdr.step);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "set_i64_scalar_kernel(import_empty)");
        }
        cudaError_t err = (main_stream != nullptr)
            ? cudaStreamSynchronize(main_stream)
            : cudaDeviceSynchronize();
        if (err != cudaSuccess) return set_cuda_error(err, "cudaSync(import_empty)");
        return OasisGgmlStatus::OK;
    }

    const int32_t H_kv = cfg_.n_head_kv;
    const int32_t D = cfg_.head_dim;
    const int32_t B = cfg_.block_size;
    const int32_t W = cfg_.resident_blocks();
    const int32_t M = cfg_.max_blocks();
    const int32_t HK_DIM = cfg_.host_kv_dim();
    const int32_t seq_len = hdr.seq_len;
    const int32_t n_full = seq_len / B;
    const int32_t rem = seq_len % B;
    const bool is_sphere = (cfg_.index_mode == OasisIndexMode::SPHERE_INT4);

    // Compute OasisKV hot-slab slot assignments per head group matching truncate_layer / append_prefill_chunk invariants
    const int32_t final_n_blks = (seq_len + B - 1) / B;
    const int32_t new_last_blk = final_n_blks - 1;
    std::vector<int32_t> slot_to_blk_ret, slot_to_blk_loc;
    build_head_slot_maps(cfg_, final_n_blks, new_last_blk, slot_to_blk_ret, slot_to_blk_loc);

    struct ReseedTask { int32_t h; int32_t slot; int32_t blk; };
    std::vector<std::vector<int32_t>> h_g2c_per_layer(static_cast<size_t>(cfg_.n_full_layers));
    std::vector<std::vector<ReseedTask>> non_uva_tasks_per_layer(static_cast<size_t>(cfg_.n_full_layers));
    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        const uint64_t rmask = layers_[static_cast<size_t>(l)].retrieval_head_mask;
        auto& h_g2c_l = h_g2c_per_layer[static_cast<size_t>(l)];
        h_g2c_l.resize(static_cast<size_t>(H_kv) * W);
        for (int32_t h = 0; h < H_kv; ++h) {
            const auto& row_map = is_retrieval_head(rmask, h) ? slot_to_blk_ret : slot_to_blk_loc;
            std::memcpy(h_g2c_l.data() + static_cast<size_t>(h) * W,
                        row_map.data(), static_cast<size_t>(W) * sizeof(int32_t));
        }
        if (!use_uva_) {
            auto& tasks_l = non_uva_tasks_per_layer[static_cast<size_t>(l)];
            tasks_l.reserve(static_cast<size_t>(H_kv) * W);
            for (int32_t h = 0; h < H_kv; ++h) {
                const auto& row_map = is_retrieval_head(rmask, h) ? slot_to_blk_ret : slot_to_blk_loc;
                for (int32_t s = 0; s < W; ++s) {
                    int32_t b = row_map[static_cast<size_t>(s)];
                    if (b >= 0 && b < n_full) {
                        tasks_l.push_back({h, s, b});
                    }
                }
            }
        }
    }

    const uint8_t* ptr = payload + map_bytes;
    auto read_host_2d = [&](void* dst_base, size_t dst_pitch, size_t row_bytes, size_t rows) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(dst_base);
        for (size_t r = 0; r < rows; ++r) {
            std::memcpy(dst + r * dst_pitch, ptr, row_bytes);
            ptr += row_bytes;
        }
    };
    auto read_dev_2d = [&](void* dev_base, size_t dev_pitch, size_t row_bytes, size_t rows, const char* tag) -> OasisGgmlStatus {
        cudaError_t e = cudaMemcpy2DAsync(dev_base, dev_pitch, ptr, row_bytes, row_bytes, rows, cudaMemcpyHostToDevice, main_stream);
        if (e != cudaSuccess) return set_cuda_error(e, tag);
        ptr += row_bytes * rows;
        return OasisGgmlStatus::OK;
    };

    const size_t blk_kv_bytes = static_cast<size_t>(B) * HK_DIM;
    const size_t blk_sc_bytes = static_cast<size_t>(B) * sizeof(float);
    const size_t host_kv_pitch = static_cast<size_t>(M) * blk_kv_bytes;
    const size_t host_sc_pitch = static_cast<size_t>(M) * blk_sc_bytes;
    const size_t full_kv_row = static_cast<size_t>(n_full) * blk_kv_bytes;
    const size_t full_sc_row = static_cast<size_t>(n_full) * blk_sc_bytes;
    const int32_t open_slot = (n_full < cfg_.sink_blocks) ? n_full : cfg_.tail_slot();
    const int32_t max_batch = H_kv * std::max<int32_t>(kMaxTransferCap, cfg_.transfer_cap_c);

    std::vector<uint8_t> nhd_tmp;
    if (rem > 0 && cfg_.layout == OasisGgmlLayout::GGML_NHD) {
        nhd_tmp.resize(static_cast<size_t>(rem) * H_kv * D * 2u);
    }

    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        auto& st = layers_[static_cast<size_t>(l)];

        if (st.kv_source_layer != l) {
            // Shared-KV tail layer: owner `src` (< l) was already imported & synchronized above.
            // Mirror owner's hot slab & page tables directly (zero duplicate payload bytes).
            const auto& src = layers_[static_cast<size_t>(st.kv_source_layer)];
            cudaError_t err = cudaMemcpyAsync(st.hot_k, src.hot_k, static_cast<size_t>(cfg_.hot_slab_bytes()),
                                              cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "import_shared(hot_k)");
            err = cudaMemcpyAsync(st.hot_v, src.hot_v, static_cast<size_t>(cfg_.hot_slab_bytes()),
                                  cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "import_shared(hot_v)");
            err = cudaMemcpyAsync(st.gpu_to_cpu, src.gpu_to_cpu, static_cast<size_t>(H_kv * W) * sizeof(int32_t),
                                  cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "import_shared(gpu_to_cpu)");
            err = cudaMemcpyAsync(st.cpu_to_gpu, src.cpu_to_gpu, static_cast<size_t>(H_kv * M) * sizeof(int32_t),
                                  cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "import_shared(cpu_to_gpu)");
            err = cudaMemcpyAsync(st.last_selected_step, src.last_selected_step,
                                  static_cast<size_t>(H_kv * W) * sizeof(int64_t),
                                  cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "import_shared(lrs)");

            st.seq_len = hdr.seq_len;
            st.flushed_blks = n_full;
            st.step = hdr.step;
            st.lookahead_pending = false;
            st.device_state_dirty = false;
            set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, hdr.seq_len);
            set_i64_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_step, hdr.step);
            err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "set_scalar_kernels(import_shared)");

            vs = refresh_mask(l, main_stream);
            if (vs != OasisGgmlStatus::OK) return vs;

            err = cudaStreamSynchronize(main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(import_shared)");
            continue;
        }

        if (n_full > 0) {
            read_host_2d(st.host_k_i8, host_kv_pitch, full_kv_row, static_cast<size_t>(H_kv));
            read_host_2d(st.host_v_i8, host_kv_pitch, full_kv_row, static_cast<size_t>(H_kv));
            read_host_2d(st.host_k_scale, host_sc_pitch, full_sc_row, static_cast<size_t>(H_kv));
            read_host_2d(st.host_v_scale, host_sc_pitch, full_sc_row, static_cast<size_t>(H_kv));

            if (is_sphere) {
                const size_t d_half = static_cast<size_t>(D / 2);
                vs = read_dev_2d(st.sphere_packed, static_cast<size_t>(M) * d_half,
                                 static_cast<size_t>(n_full) * d_half, static_cast<size_t>(H_kv), "import(sphere_packed)");
                if (vs != OasisGgmlStatus::OK) return vs;
                vs = read_dev_2d(st.sphere_scale, static_cast<size_t>(M) * sizeof(float),
                                 static_cast<size_t>(n_full) * sizeof(float), static_cast<size_t>(H_kv), "import(sphere_scale)");
                if (vs != OasisGgmlStatus::OK) return vs;
                vs = read_dev_2d(st.sphere_radii, static_cast<size_t>(M) * 2u * sizeof(uint16_t),
                                 static_cast<size_t>(n_full) * 2u * sizeof(uint16_t), static_cast<size_t>(H_kv), "import(sphere_radii)");
                if (vs != OasisGgmlStatus::OK) return vs;
            } else {
                const size_t d_bytes = static_cast<size_t>(D);
                vs = read_dev_2d(st.idx_k_min, static_cast<size_t>(M) * d_bytes,
                                 static_cast<size_t>(n_full) * d_bytes, static_cast<size_t>(H_kv), "import(idx_k_min)");
                if (vs != OasisGgmlStatus::OK) return vs;
                vs = read_dev_2d(st.idx_k_max, static_cast<size_t>(M) * d_bytes,
                                 static_cast<size_t>(n_full) * d_bytes, static_cast<size_t>(H_kv), "import(idx_k_max)");
                if (vs != OasisGgmlStatus::OK) return vs;
                vs = read_dev_2d(st.idx_k_min_scale, static_cast<size_t>(M) * sizeof(float),
                                 static_cast<size_t>(n_full) * sizeof(float), static_cast<size_t>(H_kv), "import(idx_k_min_scale)");
                if (vs != OasisGgmlStatus::OK) return vs;
                vs = read_dev_2d(st.idx_k_max_scale, static_cast<size_t>(M) * sizeof(float),
                                 static_cast<size_t>(n_full) * sizeof(float), static_cast<size_t>(H_kv), "import(idx_k_max_scale)");
                if (vs != OasisGgmlStatus::OK) return vs;
            }
        }

        if (!is_sphere) {
            const size_t tail_bytes = static_cast<size_t>(H_kv) * D * sizeof(float);
            cudaError_t e = cudaMemcpyAsync(st.tail_k_min, ptr, tail_bytes, cudaMemcpyHostToDevice, main_stream);
            if (e != cudaSuccess) return set_cuda_error(e, "import(tail_k_min)");
            ptr += tail_bytes;
            e = cudaMemcpyAsync(st.tail_k_max, ptr, tail_bytes, cudaMemcpyHostToDevice, main_stream);
            if (e != cudaSuccess) return set_cuda_error(e, "import(tail_k_max)");
            ptr += tail_bytes;
        }

        // Upload per-layer gpu_to_cpu (respecting 2-group retrieval_head_mask) and rebuild cpu_to_gpu + lrs
        const auto& h_g2c = h_g2c_per_layer[static_cast<size_t>(l)];
        const auto& non_uva_tasks = non_uva_tasks_per_layer[static_cast<size_t>(l)];
        cudaError_t err = cudaMemcpyAsync(st.gpu_to_cpu, h_g2c.data(), h_g2c.size() * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "import(g2c)");
        apply_reseeded_tables_kernel<<<static_cast<unsigned int>(H_kv), 256, 0, main_stream>>>(
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step, H_kv, W, M, hdr.step
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "apply_reseeded_tables_kernel(import)");

        // Re-seed hot slab slots whose block < n_full from compressed host KV
        if (n_full > 0) {
            if (use_uva_) {
                if (cfg_.kv_dtype == OasisGgmlDType::F16) {
                    dispatch_reseed_uva<__half>(cfg_, st, d_wht_signs_, n_full, main_stream);
                } else {
                    dispatch_reseed_uva<oasis_bf16>(cfg_, st, d_wht_signs_, n_full, main_stream);
                }
                err = cudaGetLastError();
                if (err != cudaSuccess) return set_cuda_error(err, "reseed_hot_slab_uva_kernel(import)");
            } else {
                const size_t blk_elems = static_cast<size_t>(B) * HK_DIM;
                const size_t blk_sc_elems = static_cast<size_t>(B);
                int32_t batch_idx = 0;
                for (size_t off = 0; off < non_uva_tasks.size(); off += static_cast<size_t>(max_batch), ++batch_idx) {
                    const int32_t ring = batch_idx & 1;
                    if (batch_idx >= kNonUvaRingSlots) {
                        err = cudaEventSynchronize(stage_slot_done_event_[ring]);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaEventSynchronize(import_ring)");
                    }
                    const int32_t cur_n = static_cast<int32_t>(
                        std::min<size_t>(static_cast<size_t>(max_batch), non_uva_tasks.size() - off));
                    for (int32_t i = 0; i < cur_n; ++i) {
                        const auto& tk = non_uva_tasks[off + static_cast<size_t>(i)];
                        const size_t src_blk_idx = static_cast<size_t>(tk.h) * M + static_cast<size_t>(tk.blk);
                        const size_t dst_idx = static_cast<size_t>(i);
                        std::memcpy(stage_host_k_i8_[ring] + dst_idx * blk_elems,
                                    st.host_k_i8 + src_blk_idx * blk_elems, blk_elems);
                        std::memcpy(stage_host_v_i8_[ring] + dst_idx * blk_elems,
                                    st.host_v_i8 + src_blk_idx * blk_elems, blk_elems);
                        std::memcpy(stage_host_k_scale_[ring] + dst_idx * blk_sc_elems,
                                    st.host_k_scale + src_blk_idx * blk_sc_elems, blk_sc_elems * sizeof(float));
                        std::memcpy(stage_host_v_scale_[ring] + dst_idx * blk_sc_elems,
                                    st.host_v_scale + src_blk_idx * blk_sc_elems, blk_sc_elems * sizeof(float));
                        stage_host_h_[ring][dst_idx] = tk.h;
                        stage_host_dst_slot_[ring][dst_idx] = tk.slot;
                    }
                    const size_t n_v = static_cast<size_t>(cur_n);
                    err = cudaMemcpyAsync(stage_gather_k_i8_[ring], stage_host_k_i8_[ring], n_v * blk_elems, cudaMemcpyHostToDevice, main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "import(stage_k)");
                    err = cudaMemcpyAsync(stage_gather_v_i8_[ring], stage_host_v_i8_[ring], n_v * blk_elems, cudaMemcpyHostToDevice, main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "import(stage_v)");
                    err = cudaMemcpyAsync(stage_gather_k_scale_[ring], stage_host_k_scale_[ring], n_v * blk_sc_elems * sizeof(float), cudaMemcpyHostToDevice, main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "import(stage_ks)");
                    err = cudaMemcpyAsync(stage_gather_v_scale_[ring], stage_host_v_scale_[ring], n_v * blk_sc_elems * sizeof(float), cudaMemcpyHostToDevice, main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "import(stage_vs)");
                    err = cudaMemcpyAsync(stage_gather_h_[ring], stage_host_h_[ring], n_v * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "import(stage_h)");
                    err = cudaMemcpyAsync(stage_gather_dst_slot_[ring], stage_host_dst_slot_[ring], n_v * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "import(stage_slot)");
                    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
                        dispatch_staged_gather<__half>(
                            cfg_, st, d_wht_signs_,
                            stage_gather_k_i8_[ring], stage_gather_v_i8_[ring],
                            stage_gather_k_scale_[ring], stage_gather_v_scale_[ring],
                            stage_gather_h_[ring], stage_gather_dst_slot_[ring],
                            cur_n, main_stream);
                    } else {
                        dispatch_staged_gather<oasis_bf16>(
                            cfg_, st, d_wht_signs_,
                            stage_gather_k_i8_[ring], stage_gather_v_i8_[ring],
                            stage_gather_k_scale_[ring], stage_gather_v_scale_[ring],
                            stage_gather_h_[ring], stage_gather_dst_slot_[ring],
                            cur_n, main_stream);
                    }
                    err = cudaGetLastError();
                    if (err != cudaSuccess) return set_cuda_error(err, "staged_gather_kernel(import)");
                    err = cudaEventRecord(stage_slot_done_event_[ring], main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(import_ring)");
                }
                if (batch_idx > 0) {
                    err = cudaStreamSynchronize(main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(import_done)");
                }
            }
        }

        // Upload exact F16/BF16 open tail block [0, rem) into open_slot
        if (rem > 0) {
            const size_t tok_vec_bytes = static_cast<size_t>(D) * 2u;
            const size_t head_rem_bytes = static_cast<size_t>(rem) * tok_vec_bytes;
            const auto upload_open_tensor = [&](void* hot_base, const char* tag) -> OasisGgmlStatus {
                if (cfg_.layout == OasisGgmlLayout::GGML_HND) {
                    uint8_t* dst = reinterpret_cast<uint8_t*>(hot_base) +
                                   static_cast<size_t>(open_slot) * cfg_.hot_slot_stride() * 2u;
                    return read_dev_2d(dst, static_cast<size_t>(cfg_.hot_head_stride()) * 2u,
                                       head_rem_bytes, static_cast<size_t>(H_kv), tag);
                } else {
                    for (int32_t h = 0; h < H_kv; ++h) {
                        for (int32_t t = 0; t < rem; ++t) {
                            const size_t dst_off = (static_cast<size_t>(t) * H_kv + h) * tok_vec_bytes;
                            std::memcpy(nhd_tmp.data() + dst_off, ptr, tok_vec_bytes);
                            ptr += tok_vec_bytes;
                        }
                    }
                    uint8_t* dst = reinterpret_cast<uint8_t*>(hot_base) +
                                   static_cast<size_t>(open_slot) * cfg_.hot_slot_stride() * 2u;
                    cudaError_t e = cudaMemcpyAsync(dst, nhd_tmp.data(), nhd_tmp.size(), cudaMemcpyHostToDevice, main_stream);
                    if (e != cudaSuccess) return set_cuda_error(e, tag);
                    e = cudaStreamSynchronize(main_stream);
                    if (e != cudaSuccess) return set_cuda_error(e, "cudaStreamSynchronize(import_nhd_tail)");
                    return OasisGgmlStatus::OK;
                }
            };
            vs = upload_open_tensor(st.hot_k, "import(open_tail_k)");
            if (vs != OasisGgmlStatus::OK) return vs;
            vs = upload_open_tensor(st.hot_v, "import(open_tail_v)");
            if (vs != OasisGgmlStatus::OK) return vs;
        }

        st.seq_len = hdr.seq_len;
        st.flushed_blks = n_full;
        st.step = hdr.step;
        st.lookahead_pending = false;
        st.device_state_dirty = false;
        set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, hdr.seq_len);
        set_i64_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_step, hdr.step);
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "set_scalar_kernels(import)");

        vs = refresh_mask(l, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;

        // Sync before advancing to next layer / exiting scope (data & h_g2c are pageable host buffers)
        err = cudaStreamSynchronize(main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(import_layer)");
    }

    if (main_stream == nullptr) {
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) return set_cuda_error(err, "cudaDeviceSynchronize(import_post)");
        mut_pending_ = false;
        mut_joined_stream_ = nullptr;
    }
    max_device_seq_len_ = hdr.seq_len;
    max_device_seq_len_valid_ = true;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::begin_new_block(
    int32_t layer,
    int32_t new_blk,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (new_blk < 0 || new_blk >= cfg_.max_blocks()) {
        last_error_ = "begin_new_block: new_blk out of range";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(begin_new_block)");

    // Ensure no background lookahead is in flight on this layer before mutating hot_k/v & page tables
    vs = wait_layer_ready(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    const int32_t sink = cfg_.sink_blocks;
    const int32_t lstart = cfg_.local_slot_start();
    const int32_t tail_slot = cfg_.tail_slot();

    int32_t prev_blk = new_blk - 1;
    int32_t prev_slot = -1;
    int32_t ring_slot = -1;
    int32_t new_slot = (new_blk < sink) ? new_blk : tail_slot;

    if (prev_blk >= 0) {
        if (prev_blk < sink) {
            prev_slot = prev_blk;
            ring_slot = -1;  // Sink blocks stay permanently pinned in their sink slot
        } else {
            prev_slot = tail_slot;
            if (cfg_.local_blocks > 1) {
                int32_t ring_cap = cfg_.local_blocks - 1;
                ring_slot = lstart + ((prev_blk - sink) % ring_cap);
            } else {
                ring_slot = -1;
            }
        }
    }

    if (st.kv_source_layer != layer) {
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            rotate_zero_rebind_shared_kernel<__half><<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, main_stream>>>(
                reinterpret_cast<__half*>(st.hot_k),
                reinterpret_cast<__half*>(st.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.block_size, cfg_.head_dim,
                cfg_.max_seq_len, cfg_.sink_blocks, cfg_.local_blocks, cfg_.local_slot_start(),
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride(),
                prev_slot, prev_blk, ring_slot, new_slot, new_blk, st.step,
                nullptr, nullptr, st.retrieval_head_mask, cfg_.effective_local_only_blocks());
        } else {
            rotate_zero_rebind_shared_kernel<oasis_bf16><<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, main_stream>>>(
                reinterpret_cast<oasis_bf16*>(st.hot_k),
                reinterpret_cast<oasis_bf16*>(st.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.block_size, cfg_.head_dim,
                cfg_.max_seq_len, cfg_.sink_blocks, cfg_.local_blocks, cfg_.local_slot_start(),
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride(),
                prev_slot, prev_blk, ring_slot, new_slot, new_blk, st.step,
                nullptr, nullptr, st.retrieval_head_mask, cfg_.effective_local_only_blocks());
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "rotate_zero_rebind_shared_kernel");
        if (prev_blk >= 0) {
            st.flushed_blks = std::max(st.flushed_blks, prev_blk + 1);
        }
        return OasisGgmlStatus::OK;
    }

    int8_t* flush_k = use_uva_ ? st.dev_host_k_i8 : stage_flush_k_i8_;
    int8_t* flush_v = use_uva_ ? st.dev_host_v_i8 : stage_flush_v_i8_;
    float*  flush_ks = use_uva_ ? st.dev_host_k_scale : stage_flush_k_scale_;
    float*  flush_vs = use_uva_ ? st.dev_host_v_scale : stage_flush_v_scale_;
    const int32_t cpu_M = use_uva_ ? cfg_.max_blocks() : 1;
    const int32_t cpu_dst_blk = use_uva_ ? prev_blk : 0;

    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        dispatch_flush_rotate<__half>(
            cfg_, st, d_wht_signs_, flush_k, flush_v, flush_ks, flush_vs,
            prev_slot, prev_blk, cpu_M, cpu_dst_blk, ring_slot, new_slot, new_blk,
            nullptr, nullptr, st.retrieval_head_mask, main_stream);
    } else {
        dispatch_flush_rotate<oasis_bf16>(
            cfg_, st, d_wht_signs_, flush_k, flush_v, flush_ks, flush_vs,
            prev_slot, prev_blk, cpu_M, cpu_dst_blk, ring_slot, new_slot, new_blk,
            nullptr, nullptr, st.retrieval_head_mask, main_stream);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "flush_rotate_zero_seal_rebind_kernel");

    if (!use_uva_ && prev_slot >= 0 && prev_blk >= 0 && prev_blk < cfg_.max_blocks()) {
        const size_t blk_kv_bytes = static_cast<size_t>(cfg_.block_size) * cfg_.host_kv_dim() * sizeof(int8_t);
        const size_t blk_sc_bytes = static_cast<size_t>(cfg_.block_size) * sizeof(float);
        const size_t host_kv_pitch = static_cast<size_t>(cfg_.max_blocks()) * blk_kv_bytes;
        const size_t host_sc_pitch = static_cast<size_t>(cfg_.max_blocks()) * blk_sc_bytes;
        const size_t kv_off = static_cast<size_t>(prev_blk) * blk_kv_bytes;
        const size_t sc_off = static_cast<size_t>(prev_blk) * blk_sc_bytes;
        const size_t H_kv = static_cast<size_t>(cfg_.n_head_kv);

        // Flush ALL KV heads to pinned host backing so truncate, continuation prefill, and OKVS1 stay lossless.
        err = cudaMemcpy2DAsync(st.host_k_i8 + kv_off, host_kv_pitch, stage_flush_k_i8_, blk_kv_bytes,
                                blk_kv_bytes, H_kv, cudaMemcpyDeviceToHost, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(flush_k_i8)");
        err = cudaMemcpy2DAsync(st.host_v_i8 + kv_off, host_kv_pitch, stage_flush_v_i8_, blk_kv_bytes,
                                blk_kv_bytes, H_kv, cudaMemcpyDeviceToHost, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(flush_v_i8)");
        err = cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(st.host_k_scale) + sc_off, host_sc_pitch,
                                stage_flush_k_scale_, blk_sc_bytes,
                                blk_sc_bytes, H_kv, cudaMemcpyDeviceToHost, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(flush_k_scale)");
        err = cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(st.host_v_scale) + sc_off, host_sc_pitch,
                                stage_flush_v_scale_, blk_sc_bytes,
                                blk_sc_bytes, H_kv, cudaMemcpyDeviceToHost, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(flush_v_scale)");
    }
    if (prev_blk >= 0) {
        st.flushed_blks = std::max(st.flushed_blks, prev_blk + 1);
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::append_decode_token_impl(
    int32_t layer,
    const void* k_new_dev,
    const void* v_new_dev,
    OasisGgmlDType input_dtype,
    int32_t pos,
    cudaStream_t main_stream,
    bool do_refresh_mask
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    const bool is_shared = cfg_.is_shared_layer(layer);
    if (is_shared) {
        if (k_new_dev != nullptr || v_new_dev != nullptr) {
            last_error_ = "append_decode_token: shared layer expects null k_new_dev and v_new_dev";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    } else if (k_new_dev == nullptr || v_new_dev == nullptr) {
        last_error_ = "append_decode_token: null k_new_dev or v_new_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(append_decode_token)");

    // Ensure any background lookahead has landed & sync device scalars if CUDA graphs ran previously
    vs = wait_layer_ready(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = sync_layer_host_state_if_dirty(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    if (pos != st.seq_len || pos < 0 || pos >= cfg_.max_seq_len) {
        last_error_ = "append_decode_token: pos must equal current seq_len and be < max_seq_len";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }

    if (is_shared) {
        const int32_t src_l = st.kv_source_layer;
        vs = sync_layer_host_state_if_dirty(src_l, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;
        const auto& src = layers_[static_cast<size_t>(src_l)];
        if (src.seq_len != pos + 1) {
            last_error_ = "append_decode_token: shared layer source must append token before shared layer";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
    }

    const int32_t B = cfg_.block_size;
    const int32_t blk = pos / B;
    const int32_t off = pos - blk * B;

    if (pos > 0 && off == 0) {
        vs = begin_new_block(layer, blk, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;
    }

    const int32_t dst_slot = (blk < cfg_.sink_blocks) ? blk : cfg_.tail_slot();
    const int64_t total = static_cast<int64_t>(cfg_.n_head_kv) * cfg_.head_dim;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);

    if (is_shared) {
        const auto& src = layers_[static_cast<size_t>(st.kv_source_layer)];
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            append_decode_token_shared_kernel<__half><<<blocks, threads, 0, main_stream>>>(
                reinterpret_cast<__half*>(st.hot_k),
                reinterpret_cast<__half*>(st.hot_v),
                reinterpret_cast<const __half*>(src.hot_k),
                reinterpret_cast<const __half*>(src.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.head_dim,
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride(),
                blk, off, dst_slot, st.step);
        } else {
            append_decode_token_shared_kernel<oasis_bf16><<<blocks, threads, 0, main_stream>>>(
                reinterpret_cast<oasis_bf16*>(st.hot_k),
                reinterpret_cast<oasis_bf16*>(st.hot_v),
                reinterpret_cast<const oasis_bf16*>(src.hot_k),
                reinterpret_cast<const oasis_bf16*>(src.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.head_dim,
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride(),
                blk, off, dst_slot, st.step);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "append_decode_token_shared_kernel");

        st.seq_len = pos + 1;
        max_device_seq_len_ = std::max(max_device_seq_len_, st.seq_len);
        set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, st.seq_len);
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(append_decode_shared)");
        return refresh_mask(layer, main_stream);
    }

    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        if (input_dtype == OasisGgmlDType::F32) {
            dispatch_append_decode<__half, float>(cfg_, st, k_new_dev, v_new_dev, blk, off, dst_slot, blocks, threads, main_stream);
        } else if (input_dtype == OasisGgmlDType::F16) {
            dispatch_append_decode<__half, __half>(cfg_, st, k_new_dev, v_new_dev, blk, off, dst_slot, blocks, threads, main_stream);
        } else {
            dispatch_append_decode<__half, oasis_bf16>(cfg_, st, k_new_dev, v_new_dev, blk, off, dst_slot, blocks, threads, main_stream);
        }
    } else {
        if (input_dtype == OasisGgmlDType::F32) {
            dispatch_append_decode<oasis_bf16, float>(cfg_, st, k_new_dev, v_new_dev, blk, off, dst_slot, blocks, threads, main_stream);
        } else if (input_dtype == OasisGgmlDType::BF16) {
            dispatch_append_decode<oasis_bf16, oasis_bf16>(cfg_, st, k_new_dev, v_new_dev, blk, off, dst_slot, blocks, threads, main_stream);
        } else {
            dispatch_append_decode<oasis_bf16, __half>(cfg_, st, k_new_dev, v_new_dev, blk, off, dst_slot, blocks, threads, main_stream);
        }
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "append_decode_token_kernel");

    st.seq_len = pos + 1;
    max_device_seq_len_ = std::max(max_device_seq_len_, st.seq_len);
    set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, st.seq_len);
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(append_decode)");
    return do_refresh_mask ? refresh_mask(layer, main_stream) : OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::append_decode_token_graph_impl(
    int32_t layer,
    const void* k_new_dev,
    const void* v_new_dev,
    OasisGgmlDType input_dtype,
    cudaStream_t main_stream,
    bool do_refresh_mask
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (!use_uva_) {
        last_error_ = "append_decode_token_graph: CUDA graph decode requires UVA (use_uva_ == true)";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const bool is_shared = cfg_.is_shared_layer(layer);
    if (is_shared) {
        if (k_new_dev != nullptr || v_new_dev != nullptr) {
            last_error_ = "append_decode_token_graph: shared layer expects null k_new_dev and v_new_dev";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    } else if (k_new_dev == nullptr || v_new_dev == nullptr) {
        last_error_ = "append_decode_token_graph: null k_new_dev or v_new_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(append_decode_graph)");

    auto& st = layers_[static_cast<size_t>(layer)];

    if (is_shared) {
        const auto& src = layers_[static_cast<size_t>(st.kv_source_layer)];
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            rotate_zero_rebind_shared_kernel<__half><<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, main_stream>>>(
                reinterpret_cast<__half*>(st.hot_k),
                reinterpret_cast<__half*>(st.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.block_size, cfg_.head_dim,
                cfg_.max_seq_len, cfg_.sink_blocks, cfg_.local_blocks, cfg_.local_slot_start(),
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride(),
                -1, -1, -1, -1, -1, 0,
                st.d_seq_len, st.d_step, st.retrieval_head_mask, cfg_.effective_local_only_blocks());
        } else {
            rotate_zero_rebind_shared_kernel<oasis_bf16><<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, main_stream>>>(
                reinterpret_cast<oasis_bf16*>(st.hot_k),
                reinterpret_cast<oasis_bf16*>(st.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.block_size, cfg_.head_dim,
                cfg_.max_seq_len, cfg_.sink_blocks, cfg_.local_blocks, cfg_.local_slot_start(),
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride(),
                -1, -1, -1, -1, -1, 0,
                st.d_seq_len, st.d_step, st.retrieval_head_mask, cfg_.effective_local_only_blocks());
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "rotate_zero_rebind_shared_kernel(graph)");

        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            append_decode_token_shared_dynamic_kernel<__half><<<1, 256, 0, main_stream>>>(
                reinterpret_cast<__half*>(st.hot_k),
                reinterpret_cast<__half*>(st.hot_v),
                reinterpret_cast<const __half*>(src.hot_k),
                reinterpret_cast<const __half*>(src.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                st.d_seq_len, st.d_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.block_size, cfg_.head_dim,
                cfg_.max_seq_len, cfg_.sink_blocks,
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride());
        } else {
            append_decode_token_shared_dynamic_kernel<oasis_bf16><<<1, 256, 0, main_stream>>>(
                reinterpret_cast<oasis_bf16*>(st.hot_k),
                reinterpret_cast<oasis_bf16*>(st.hot_v),
                reinterpret_cast<const oasis_bf16*>(src.hot_k),
                reinterpret_cast<const oasis_bf16*>(src.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                st.d_seq_len, st.d_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.block_size, cfg_.head_dim,
                cfg_.max_seq_len, cfg_.sink_blocks,
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride());
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "append_decode_token_shared_dynamic_kernel");

        st.device_state_dirty = true;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(main_stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusActive) {
            max_device_seq_len_valid_ = false;
        }
        return do_refresh_mask ? refresh_mask_dynamic(layer, main_stream) : OasisGgmlStatus::OK;
    }

    // 1) Fixed-topology boundary flush + ring rotate + index seal + zero + rebind
    //    (early-exits on device in ~10 ns whenever *d_seq_len == 0 or *d_seq_len % B != 0)
    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        dispatch_flush_rotate<__half>(
            cfg_, st, d_wht_signs_,
            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
            -1, -1, cfg_.max_blocks(), -1, -1, -1, -1,
            st.d_seq_len, st.d_step, st.retrieval_head_mask, main_stream);
    } else {
        dispatch_flush_rotate<oasis_bf16>(
            cfg_, st, d_wht_signs_,
            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
            -1, -1, cfg_.max_blocks(), -1, -1, -1, -1,
            st.d_seq_len, st.d_step, st.retrieval_head_mask, main_stream);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "dispatch_flush_rotate(graph)");

    // 2) Single-CTA dynamic append + *d_seq_len = pos + 1
    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        if (input_dtype == OasisGgmlDType::F32) {
            dispatch_append_decode_dynamic<__half, float>(cfg_, st, k_new_dev, v_new_dev, main_stream);
        } else if (input_dtype == OasisGgmlDType::F16) {
            dispatch_append_decode_dynamic<__half, __half>(cfg_, st, k_new_dev, v_new_dev, main_stream);
        } else {
            dispatch_append_decode_dynamic<__half, oasis_bf16>(cfg_, st, k_new_dev, v_new_dev, main_stream);
        }
    } else {
        if (input_dtype == OasisGgmlDType::F32) {
            dispatch_append_decode_dynamic<oasis_bf16, float>(cfg_, st, k_new_dev, v_new_dev, main_stream);
        } else if (input_dtype == OasisGgmlDType::BF16) {
            dispatch_append_decode_dynamic<oasis_bf16, oasis_bf16>(cfg_, st, k_new_dev, v_new_dev, main_stream);
        } else {
            dispatch_append_decode_dynamic<oasis_bf16, __half>(cfg_, st, k_new_dev, v_new_dev, main_stream);
        }
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "append_decode_token_dynamic_kernel");

    st.device_state_dirty = true;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(main_stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusActive) {
        max_device_seq_len_valid_ = false;
    }
    return do_refresh_mask ? refresh_mask_dynamic(layer, main_stream) : OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::append_decode_token_graph(
    int32_t layer,
    const void* k_new_dev,
    const void* v_new_dev,
    cudaStream_t main_stream
) {
    return append_decode_token_graph_impl(layer, k_new_dev, v_new_dev, cfg_.kv_dtype, main_stream);
}

OasisGgmlStatus OasisGgmlPool::append_decode_token_graph_f32(
    int32_t layer,
    const float* k_new_dev,
    const float* v_new_dev,
    cudaStream_t main_stream
) {
    return append_decode_token_graph_impl(layer, k_new_dev, v_new_dev, OasisGgmlDType::F32, main_stream);
}

OasisGgmlStatus OasisGgmlPool::append_decode_token(
    int32_t layer,
    const void* k_new_dev,
    const void* v_new_dev,
    int32_t pos,
    cudaStream_t main_stream
) {
    return append_decode_token_impl(layer, k_new_dev, v_new_dev, cfg_.kv_dtype, pos, main_stream);
}

OasisGgmlStatus OasisGgmlPool::append_decode_token_f32(
    int32_t layer,
    const float* k_new_dev,
    const float* v_new_dev,
    int32_t pos,
    cudaStream_t main_stream
) {
    return append_decode_token_impl(layer, k_new_dev, v_new_dev, OasisGgmlDType::F32, pos, main_stream);
}

OasisGgmlStatus OasisGgmlPool::prefill_layer(
    int32_t layer,
    const void* k_dev,
    const void* v_dev,
    int32_t prompt_len,
    OasisGgmlLayout input_layout,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = reset_layer(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (prompt_len == 0) return OasisGgmlStatus::OK;
    return append_prefill_chunk_impl(layer, k_dev, v_dev, cfg_.kv_dtype, 0, prompt_len, input_layout, main_stream);
}

OasisGgmlStatus OasisGgmlPool::prefill_layer_f32(
    int32_t layer,
    const float* k_dev,
    const float* v_dev,
    int32_t prompt_len,
    OasisGgmlLayout input_layout,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = reset_layer(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (prompt_len == 0) return OasisGgmlStatus::OK;
    return append_prefill_chunk_impl(layer, k_dev, v_dev, OasisGgmlDType::F32, 0, prompt_len, input_layout, main_stream);
}

OasisGgmlStatus OasisGgmlPool::append_prefill_chunk(
    int32_t layer,
    const void* k_dev,
    const void* v_dev,
    int32_t start_pos,
    int32_t n_tokens,
    OasisGgmlLayout input_layout,
    cudaStream_t main_stream
) {
    return append_prefill_chunk_impl(layer, k_dev, v_dev, cfg_.kv_dtype, start_pos, n_tokens, input_layout, main_stream);
}

OasisGgmlStatus OasisGgmlPool::append_prefill_chunk_f32(
    int32_t layer,
    const float* k_dev,
    const float* v_dev,
    int32_t start_pos,
    int32_t n_tokens,
    OasisGgmlLayout input_layout,
    cudaStream_t main_stream
) {
    return append_prefill_chunk_impl(layer, k_dev, v_dev, OasisGgmlDType::F32, start_pos, n_tokens, input_layout, main_stream);
}

OasisGgmlStatus OasisGgmlPool::append_prefill_chunk_impl(
    int32_t layer,
    const void* k_dev,
    const void* v_dev,
    OasisGgmlDType input_dtype,
    int32_t start_pos,
    int32_t n_tokens,
    OasisGgmlLayout input_layout,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (n_tokens < 0) {
        last_error_ = "append_prefill_chunk: negative n_tokens";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (n_tokens == 0) return OasisGgmlStatus::OK;
    const bool is_shared = cfg_.is_shared_layer(layer);
    if (is_shared) {
        if (k_dev != nullptr || v_dev != nullptr) {
            last_error_ = "append_prefill_chunk: shared layer expects null k_dev and v_dev";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    } else if (k_dev == nullptr || v_dev == nullptr) {
        last_error_ = "append_prefill_chunk: null k_dev or v_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(append_prefill_chunk)");

    vs = wait_layer_ready(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = sync_layer_host_state_if_dirty(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    if (start_pos != st.seq_len || start_pos + n_tokens > cfg_.max_seq_len) {
        last_error_ = "append_prefill_chunk: start_pos != seq_len or exceeds max_seq_len";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }

    if (is_shared) {
        const int32_t src_l = st.kv_source_layer;
        vs = wait_layer_ready(src_l, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;
        vs = sync_layer_host_state_if_dirty(src_l, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;
        const auto& src = layers_[static_cast<size_t>(src_l)];
        if (src.seq_len != start_pos + n_tokens) {
            last_error_ = "append_prefill_chunk: shared layer source must commit prefill chunk before shared layer";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
        const int32_t H_kv = cfg_.n_head_kv;
        const int32_t W = cfg_.resident_blocks();
        const int32_t M = cfg_.max_blocks();
        cudaError_t err = cudaMemcpyAsync(st.hot_k, src.hot_k, static_cast<size_t>(cfg_.hot_slab_bytes()),
                                          cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "prefill_shared(hot_k)");
        err = cudaMemcpyAsync(st.hot_v, src.hot_v, static_cast<size_t>(cfg_.hot_slab_bytes()),
                              cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "prefill_shared(hot_v)");
        err = cudaMemcpyAsync(st.gpu_to_cpu, src.gpu_to_cpu, static_cast<size_t>(H_kv * W) * sizeof(int32_t),
                              cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "prefill_shared(gpu_to_cpu)");
        err = cudaMemcpyAsync(st.cpu_to_gpu, src.cpu_to_gpu, static_cast<size_t>(H_kv * M) * sizeof(int32_t),
                              cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "prefill_shared(cpu_to_gpu)");
        err = cudaMemcpyAsync(st.last_selected_step, src.last_selected_step,
                              static_cast<size_t>(H_kv * W) * sizeof(int64_t),
                              cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "prefill_shared(lrs)");

        st.seq_len = src.seq_len;
        st.flushed_blks = src.flushed_blks;
        max_device_seq_len_ = std::max(max_device_seq_len_, st.seq_len);
        set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, st.seq_len);
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(append_prefill_shared)");
        return refresh_mask(layer, main_stream);
    }

    const int32_t H_kv = cfg_.n_head_kv;
    const int32_t D = cfg_.head_dim;
    const int32_t B = cfg_.block_size;

    const int64_t in_head_stride = (input_layout == OasisGgmlLayout::GGML_HND)
        ? (static_cast<int64_t>(n_tokens) * D)
        : static_cast<int64_t>(D);
    const int64_t in_tok_stride = (input_layout == OasisGgmlLayout::GGML_HND)
        ? static_cast<int64_t>(D)
        : (static_cast<int64_t>(H_kv) * D);

    int32_t cur_pos = start_pos;
    int32_t in_off = 0;
    int32_t rem = n_tokens;

    const int64_t hd_total = static_cast<int64_t>(H_kv) * D;
    const unsigned int hd_threads = 256;
    const unsigned int hd_blocks = static_cast<unsigned int>((hd_total + hd_threads - 1) / hd_threads);

    auto launch_partial = [&](int32_t in_tok_start, int32_t blk, int32_t off_start,
                              int32_t count, int32_t dst_slot, bool zero_tail) -> OasisGgmlStatus {
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            if (input_dtype == OasisGgmlDType::F32) {
                dispatch_append_partial<__half, float>(
                    cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                    in_tok_start, blk, off_start, count, dst_slot, zero_tail,
                    hd_blocks, hd_threads, main_stream
                );
            } else if (input_dtype == OasisGgmlDType::F16) {
                dispatch_append_partial<__half, __half>(
                    cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                    in_tok_start, blk, off_start, count, dst_slot, zero_tail,
                    hd_blocks, hd_threads, main_stream
                );
            } else {
                dispatch_append_partial<__half, oasis_bf16>(
                    cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                    in_tok_start, blk, off_start, count, dst_slot, zero_tail,
                    hd_blocks, hd_threads, main_stream
                );
            }
        } else {
            if (input_dtype == OasisGgmlDType::F32) {
                dispatch_append_partial<oasis_bf16, float>(
                    cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                    in_tok_start, blk, off_start, count, dst_slot, zero_tail,
                    hd_blocks, hd_threads, main_stream
                );
            } else if (input_dtype == OasisGgmlDType::BF16) {
                dispatch_append_partial<oasis_bf16, oasis_bf16>(
                    cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                    in_tok_start, blk, off_start, count, dst_slot, zero_tail,
                    hd_blocks, hd_threads, main_stream
                );
            } else {
                dispatch_append_partial<oasis_bf16, __half>(
                    cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                    in_tok_start, blk, off_start, count, dst_slot, zero_tail,
                    hd_blocks, hd_threads, main_stream
                );
            }
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return set_cuda_error(e, "append_partial_block_kernel");
        return OasisGgmlStatus::OK;
    };

    // Step 1: If starting on a non-zero block boundary, close & rotate previous open block first
    if (cur_pos > 0 && (cur_pos % B) == 0) {
        vs = begin_new_block(layer, cur_pos / B, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;
    }

    // Step 2: Finish leading partial block if unaligned
    if ((cur_pos % B) != 0) {
        int32_t blk0 = cur_pos / B;
        int32_t off0 = cur_pos - blk0 * B;
        int32_t lead = std::min(rem, B - off0);
        int32_t slot0 = (blk0 < cfg_.sink_blocks) ? blk0 : cfg_.tail_slot();
        vs = launch_partial(in_off, blk0, off0, lead, slot0, false);
        if (vs != OasisGgmlStatus::OK) return vs;

        cur_pos += lead;
        in_off += lead;
        rem -= lead;

        if (rem > 0) {
            // Block blk0 is now full and more tokens follow -> flush, rotate, zero, seal, rebind
            vs = begin_new_block(layer, cur_pos / B, main_stream);
            if (vs != OasisGgmlStatus::OK) return vs;
        }
    }

    // Step 3: Process aligned full blocks + trailing partial block
    if (rem > 0) {
        const int32_t b_first = cur_pos / B;
        const int32_t n_full = rem / B;
        const int32_t trail = rem - n_full * B;
        const int32_t final_len = start_pos + n_tokens;
        const int32_t final_n_blks = (final_len + B - 1) / B;

        if (n_full > 0) {
            // 3a) Parallel quantize + index seal (Quest INT8 or SphereIndex INT4) for all full blocks
            auto launch_prefill_full = [&](int8_t* dst_k, int8_t* dst_v, float* dst_ks, float* dst_vs,
                                           int32_t cpu_M, int32_t tok_start, int32_t idx_b0,
                                           int32_t cpu_b0, int32_t count_blks) -> OasisGgmlStatus {
                if (input_dtype == OasisGgmlDType::F32) {
                    dispatch_prefill_full<float>(
                        cfg_, st, d_wht_signs_, dst_k, dst_v, dst_ks, dst_vs, cpu_M,
                        k_dev, v_dev, in_head_stride, in_tok_stride,
                        tok_start, idx_b0, cpu_b0, count_blks, main_stream
                    );
                } else if (input_dtype == OasisGgmlDType::F16) {
                    dispatch_prefill_full<__half>(
                        cfg_, st, d_wht_signs_, dst_k, dst_v, dst_ks, dst_vs, cpu_M,
                        k_dev, v_dev, in_head_stride, in_tok_stride,
                        tok_start, idx_b0, cpu_b0, count_blks, main_stream
                    );
                } else {
                    dispatch_prefill_full<oasis_bf16>(
                        cfg_, st, d_wht_signs_, dst_k, dst_v, dst_ks, dst_vs, cpu_M,
                        k_dev, v_dev, in_head_stride, in_tok_stride,
                        tok_start, idx_b0, cpu_b0, count_blks, main_stream
                    );
                }
                cudaError_t ce = cudaGetLastError();
                if (ce != cudaSuccess) return set_cuda_error(ce, "prefill_full_blocks_host_and_index_kernel");
                return OasisGgmlStatus::OK;
            };

            if (use_uva_) {
                vs = launch_prefill_full(
                    st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
                    cfg_.max_blocks(), in_off, b_first, b_first, n_full);
                if (vs != OasisGgmlStatus::OK) return vs;
            } else {
                const size_t blk_kv_bytes = static_cast<size_t>(B) * cfg_.host_kv_dim() * sizeof(int8_t);
                const size_t blk_sc_bytes = static_cast<size_t>(B) * sizeof(float);
                const size_t host_kv_pitch = static_cast<size_t>(cfg_.max_blocks()) * blk_kv_bytes;
                const size_t host_sc_pitch = static_cast<size_t>(cfg_.max_blocks()) * blk_sc_bytes;
                for (int32_t tile_off = 0; tile_off < n_full; tile_off += prefill_tile_blocks_) {
                    const int32_t cur_n = std::min(prefill_tile_blocks_, n_full - tile_off);
                    vs = launch_prefill_full(
                        stage_tile_k_i8_, stage_tile_v_i8_, stage_tile_k_scale_, stage_tile_v_scale_,
                        cur_n, in_off + tile_off * B, b_first + tile_off, 0, cur_n);
                    if (vs != OasisGgmlStatus::OK) return vs;

                    const size_t tile_kv_w = static_cast<size_t>(cur_n) * blk_kv_bytes;
                    const size_t tile_sc_w = static_cast<size_t>(cur_n) * blk_sc_bytes;
                    const size_t dst_kv_off = static_cast<size_t>(b_first + tile_off) * blk_kv_bytes;
                    const size_t dst_sc_off = static_cast<size_t>(b_first + tile_off) * blk_sc_bytes;

                    cudaError_t ce = cudaMemcpy2DAsync(
                        st.host_k_i8 + dst_kv_off, host_kv_pitch, stage_tile_k_i8_, tile_kv_w,
                        tile_kv_w, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                    if (ce != cudaSuccess) return set_cuda_error(ce, "cudaMemcpy2DAsync(prefill_k_i8)");
                    ce = cudaMemcpy2DAsync(
                        st.host_v_i8 + dst_kv_off, host_kv_pitch, stage_tile_v_i8_, tile_kv_w,
                        tile_kv_w, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                    if (ce != cudaSuccess) return set_cuda_error(ce, "cudaMemcpy2DAsync(prefill_v_i8)");
                    ce = cudaMemcpy2DAsync(
                        reinterpret_cast<uint8_t*>(st.host_k_scale) + dst_sc_off, host_sc_pitch,
                        stage_tile_k_scale_, tile_sc_w,
                        tile_sc_w, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                    if (ce != cudaSuccess) return set_cuda_error(ce, "cudaMemcpy2DAsync(prefill_k_scale)");
                    ce = cudaMemcpy2DAsync(
                        reinterpret_cast<uint8_t*>(st.host_v_scale) + dst_sc_off, host_sc_pitch,
                        stage_tile_v_scale_, tile_sc_w,
                        tile_sc_w, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                    if (ce != cudaSuccess) return set_cuda_error(ce, "cudaMemcpy2DAsync(prefill_v_scale)");
                }
            }

            cudaError_t e = cudaSuccess;

            // 3b) Populate hot-slab slots (sink, initial sparse, local ring, and tail if trail==0)
            if (cfg_.kv_dtype == OasisGgmlDType::F16) {
                if (input_dtype == OasisGgmlDType::F32) {
                    dispatch_prefill_populate<__half, float>(
                        cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                        in_off, b_first, n_full, final_n_blks, trail, main_stream
                    );
                } else if (input_dtype == OasisGgmlDType::F16) {
                    dispatch_prefill_populate<__half, __half>(
                        cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                        in_off, b_first, n_full, final_n_blks, trail, main_stream
                    );
                } else {
                    dispatch_prefill_populate<__half, oasis_bf16>(
                        cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                        in_off, b_first, n_full, final_n_blks, trail, main_stream
                    );
                }
            } else {
                if (input_dtype == OasisGgmlDType::F32) {
                    dispatch_prefill_populate<oasis_bf16, float>(
                        cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                        in_off, b_first, n_full, final_n_blks, trail, main_stream
                    );
                } else if (input_dtype == OasisGgmlDType::BF16) {
                    dispatch_prefill_populate<oasis_bf16, oasis_bf16>(
                        cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                        in_off, b_first, n_full, final_n_blks, trail, main_stream
                    );
                } else {
                    dispatch_prefill_populate<oasis_bf16, __half>(
                        cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                        in_off, b_first, n_full, final_n_blks, trail, main_stream
                    );
                }
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) return set_cuda_error(e, "prefill_populate_hot_slab_kernel");
            st.flushed_blks = std::max(st.flushed_blks, b_first + n_full);
        }

        // 3c) Trailing partial block (1..B-1 tokens)
        if (trail > 0) {
            int32_t tail_blk = b_first + n_full;
            int32_t tail_dst = (tail_blk < cfg_.sink_blocks) ? tail_blk : cfg_.tail_slot();
            vs = launch_partial(in_off + n_full * B, tail_blk, 0, trail, tail_dst, true);
            if (vs != OasisGgmlStatus::OK) return vs;
        }
    }

    st.seq_len = start_pos + n_tokens;
    max_device_seq_len_ = std::max(max_device_seq_len_, st.seq_len);
    set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, st.seq_len);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(append_prefill)");
    return refresh_mask(layer, main_stream);
}

OasisGgmlStatus OasisGgmlPool::ensure_prefill_scratch(
    int32_t min_tokens,
    void** out_k,
    void** out_v,
    int32_t* out_cap_tokens
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (min_tokens <= 0 || out_k == nullptr || out_v == nullptr) {
        last_error_ = "ensure_prefill_scratch: invalid arguments";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const int64_t req_tokens_64 = ((static_cast<int64_t>(min_tokens) + 255) / 256) * 256;
    if (req_tokens_64 <= 0 || req_tokens_64 > INT32_MAX) {
        last_error_ = "ensure_prefill_scratch: min_tokens overflow";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const int32_t req_tokens = static_cast<int32_t>(req_tokens_64);
    if (req_tokens > prefill_scratch_cap_tokens_ ||
        prefill_scratch_k_ == nullptr || prefill_scratch_v_ == nullptr) {
        ScopedCudaDevice dev_guard(cfg_.device_id);
        if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(ensure_prefill_scratch)");

        int64_t target_tokens_64 = std::max<int64_t>(req_tokens_64, 4096);
        if (prefill_scratch_cap_tokens_ > 0) {
            target_tokens_64 = std::max<int64_t>(
                target_tokens_64, static_cast<int64_t>(prefill_scratch_cap_tokens_) * 2);
        }
        const int64_t max_tokens_64 =
            ((static_cast<int64_t>(cfg_.max_seq_len) + 255) / 256) * 256;
        if (max_tokens_64 > 0 && target_tokens_64 > max_tokens_64) {
            target_tokens_64 = std::max<int64_t>(req_tokens_64, max_tokens_64);
        }
        if (target_tokens_64 > INT32_MAX) {
            target_tokens_64 = req_tokens_64;
        }

        if (prefill_scratch_k_ != nullptr || prefill_scratch_v_ != nullptr) {
            cudaError_t sync_err = cudaDeviceSynchronize();
            if (sync_err != cudaSuccess) return set_cuda_error(sync_err, "cudaDeviceSynchronize(grow_prefill_scratch)");
            cudaError_t free_err = cudaSuccess;
            if (prefill_scratch_k_) {
                cudaError_t e = cudaFree(prefill_scratch_k_);
                if (e == cudaSuccess) {
                    prefill_scratch_k_ = nullptr;
                } else if (free_err == cudaSuccess) {
                    free_err = e;
                }
            }
            if (prefill_scratch_v_) {
                cudaError_t e = cudaFree(prefill_scratch_v_);
                if (e == cudaSuccess) {
                    prefill_scratch_v_ = nullptr;
                } else if (free_err == cudaSuccess) {
                    free_err = e;
                }
            }
            prefill_scratch_cap_tokens_ = 0;
            if (free_err != cudaSuccess) {
                return set_cuda_error(free_err, "cudaFree(grow_prefill_scratch)");
            }
        }

        int32_t alloc_tokens = static_cast<int32_t>(target_tokens_64);
        size_t bytes = static_cast<size_t>(cfg_.n_head_kv) * alloc_tokens * cfg_.head_dim * 2u;
        void* new_k = nullptr;
        void* new_v = nullptr;
        cudaError_t err = cudaMalloc(&new_k, bytes);
        if (err == cudaSuccess) {
            err = cudaMalloc(&new_v, bytes);
            if (err != cudaSuccess) {
                (void) cudaFree(new_k);
                new_k = nullptr;
            }
        }
        if (err != cudaSuccess && alloc_tokens > req_tokens) {
            (void) cudaGetLastError();
            alloc_tokens = req_tokens;
            bytes = static_cast<size_t>(cfg_.n_head_kv) * alloc_tokens * cfg_.head_dim * 2u;
            err = cudaMalloc(&new_k, bytes);
            if (err == cudaSuccess) {
                err = cudaMalloc(&new_v, bytes);
                if (err != cudaSuccess) {
                    (void) cudaFree(new_k);
                    new_k = nullptr;
                }
            }
        }
        if (err != cudaSuccess) {
            return set_cuda_error(err, "cudaMalloc(prefill_scratch)");
        }
        prefill_scratch_k_ = new_k;
        prefill_scratch_v_ = new_v;
        prefill_scratch_cap_tokens_ = alloc_tokens;
    }

    *out_k = prefill_scratch_k_;
    *out_v = prefill_scratch_v_;
    if (out_cap_tokens != nullptr) {
        *out_cap_tokens = prefill_scratch_cap_tokens_;
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::ensure_prefill_mask(
    size_t min_bytes,
    void** out_mask,
    size_t* out_cap_bytes
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (min_bytes == 0 || out_mask == nullptr) {
        last_error_ = "ensure_prefill_mask: invalid arguments";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (min_bytes > SIZE_MAX - 4095u) {
        last_error_ = "ensure_prefill_mask: min_bytes overflow";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const size_t req_bytes = ((min_bytes + 4095u) / 4096u) * 4096u;
    if (req_bytes > prefill_mask_cap_bytes_ || prefill_mask_f16_ == nullptr) {
        ScopedCudaDevice dev_guard(cfg_.device_id);
        if (dev_guard.err != cudaSuccess) {
            return set_cuda_error(dev_guard.err, "ScopedCudaDevice(ensure_prefill_mask)");
        }

        constexpr size_t kMinMaskBytes = 4u * 1024u * 1024u;
        size_t target_bytes = std::max<size_t>(req_bytes, kMinMaskBytes);
        if (prefill_mask_cap_bytes_ > 0 && prefill_mask_cap_bytes_ <= SIZE_MAX / 2u) {
            target_bytes = std::max<size_t>(target_bytes, prefill_mask_cap_bytes_ * 2u);
        }

        if (prefill_mask_f16_ != nullptr) {
            cudaError_t sync_err = cudaDeviceSynchronize();
            if (sync_err != cudaSuccess) {
                return set_cuda_error(sync_err, "cudaDeviceSynchronize(grow_prefill_mask)");
            }
            cudaError_t free_err = cudaFree(prefill_mask_f16_);
            if (free_err != cudaSuccess) {
                prefill_mask_cap_bytes_ = 0;
                return set_cuda_error(free_err, "cudaFree(grow_prefill_mask)");
            }
            prefill_mask_f16_ = nullptr;
            prefill_mask_cap_bytes_ = 0;
        }

        size_t alloc_bytes = target_bytes;
        void* new_mask = nullptr;
        cudaError_t err = cudaMalloc(&new_mask, alloc_bytes);
        if (err != cudaSuccess && alloc_bytes > req_bytes) {
            (void) cudaGetLastError();
            alloc_bytes = req_bytes;
            err = cudaMalloc(&new_mask, alloc_bytes);
        }
        if (err != cudaSuccess) {
            return set_cuda_error(err, "cudaMalloc(prefill_mask_f16)");
        }
        prefill_mask_f16_ = new_mask;
        prefill_mask_cap_bytes_ = alloc_bytes;
    }

    *out_mask = prefill_mask_f16_;
    if (out_cap_bytes != nullptr) {
        *out_cap_bytes = prefill_mask_cap_bytes_;
    }
    return OasisGgmlStatus::OK;
}

bool OasisGgmlPool::release_prefill_scratch(cudaStream_t stream) {
    if (prefill_scratch_k_ == nullptr && prefill_scratch_v_ == nullptr &&
        prefill_mask_f16_ == nullptr) {
        prefill_scratch_cap_tokens_ = 0;
        prefill_mask_cap_bytes_ = 0;
        return true;
    }
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) {
        (void) set_cuda_error(dev_guard.err, "ScopedCudaDevice(release_prefill_scratch)");
        return false;
    }
    const cudaError_t sync_err =
        (stream != nullptr) ? cudaStreamSynchronize(stream) : cudaDeviceSynchronize();
    if (initialized_ && sync_err != cudaSuccess) {
        (void) set_cuda_error(sync_err, "release_prefill_scratch sync");
        return false;
    }
    bool ok = true;
    auto free_ptr = [&](void*& ptr, const char* what) {
        if (ptr != nullptr) {
            cudaError_t e = cudaFree(ptr);
            if (e == cudaSuccess || !initialized_) {
                ptr = nullptr;
            } else if (ok) {
                (void) set_cuda_error(e, what);
                ok = false;
            }
        }
    };
    free_ptr(prefill_scratch_k_, "cudaFree(prefill_scratch_k)");
    free_ptr(prefill_scratch_v_, "cudaFree(prefill_scratch_v)");
    free_ptr(prefill_mask_f16_, "cudaFree(prefill_mask_f16)");
    prefill_scratch_cap_tokens_ = 0;
    prefill_mask_cap_bytes_ = 0;
    return ok;
}

OasisGgmlStatus OasisGgmlPool::prefill_materialize_layer_f32(
    int32_t layer,
    const float* k_cur_dev,
    const float* v_cur_dev,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t total_kv_len,
    OasisGgmlLayout input_layout,
    void* dst_k_dev,
    void* dst_v_dev,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    const bool is_shared = cfg_.is_shared_layer(layer);
    if (dst_k_dev == nullptr || dst_v_dev == nullptr) {
        last_error_ = "prefill_materialize_layer_f32: null dst pointer";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (is_shared) {
        if (k_cur_dev != nullptr || v_cur_dev != nullptr) {
            last_error_ = "prefill_materialize_layer_f32: shared layer expects null k_cur_dev and v_cur_dev";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    } else if (k_cur_dev == nullptr || v_cur_dev == nullptr) {
        last_error_ = "prefill_materialize_layer_f32: null pointer";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (start_pos < 0 || n_tokens <= 0 || total_kv_len < start_pos + n_tokens) {
        last_error_ = "prefill_materialize_layer_f32: invalid start_pos/n_tokens/total_kv_len";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(prefill_materialize)");

    vs = wait_layer_ready(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = sync_layer_host_state_if_dirty(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    if (start_pos != st.seq_len || start_pos + n_tokens > cfg_.max_seq_len) {
        last_error_ = "prefill_materialize_layer_f32: start_pos != seq_len or exceeds max_seq_len";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }

    const OasisGgmlLayerState* read_st = &st;
    int32_t mat_start_pos = start_pos;
    int32_t mat_n_tokens  = n_tokens;
    if (is_shared) {
        // Owner layer already committed [0 .. start_pos + n_tokens) into host_* + owner open tail.
        const int32_t src_l = st.kv_source_layer;
        vs = sync_layer_host_state_if_dirty(src_l, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;
        const auto& src = layers_[static_cast<size_t>(src_l)];
        if (src.seq_len != start_pos + n_tokens) {
            last_error_ = "prefill_materialize_layer_f32: shared layer source must commit chunk before shared layer";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
        read_st = &src;
        mat_start_pos = start_pos + n_tokens;
        mat_n_tokens = 0;
    }

    const int32_t B = cfg_.block_size;
    // Bound shared-layer cold prefix reads strictly by the owner's `flushed_blks`: when an owner
    // completes an exact block boundary at the end of a prefill chunk (e.g. 13 + 3 = 16 tokens),
    // that completed block remains in the owner's hot open slot until the next token/chunk flushes it.
    const int32_t full_blks = is_shared
        ? std::min(mat_start_pos / B, read_st->flushed_blks)
        : (mat_start_pos / B);
    const int32_t full_prefix_tokens = full_blks * B;
    if (mat_start_pos - full_prefix_tokens > B) {
        last_error_ = "prefill_materialize_layer_f32: owner flushed_blks lagged more than one block behind seq_len";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }
    const int32_t open_slot = (full_blks < cfg_.sink_blocks) ? full_blks : cfg_.tail_slot();

    const int64_t in_head_stride = (input_layout == OasisGgmlLayout::GGML_HND)
        ? (static_cast<int64_t>(n_tokens) * cfg_.head_dim)
        : static_cast<int64_t>(cfg_.head_dim);
    const int64_t in_tok_stride = (input_layout == OasisGgmlLayout::GGML_HND)
        ? static_cast<int64_t>(cfg_.head_dim)
        : (static_cast<int64_t>(cfg_.n_head_kv) * cfg_.head_dim);

    if (use_uva_) {
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            dispatch_prefill_materialize<__half, float>(
                cfg_, *read_st, d_wht_signs_, k_cur_dev, v_cur_dev,
                mat_start_pos, mat_n_tokens, total_kv_len,
                full_prefix_tokens, open_slot,
                in_head_stride, in_tok_stride,
                dst_k_dev, dst_v_dev, main_stream);
        } else {
            dispatch_prefill_materialize<oasis_bf16, float>(
                cfg_, *read_st, d_wht_signs_, k_cur_dev, v_cur_dev,
                mat_start_pos, mat_n_tokens, total_kv_len,
                full_prefix_tokens, open_slot,
                in_head_stride, in_tok_stride,
                dst_k_dev, dst_v_dev, main_stream);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "materialize_full_prefix_and_append_cur_kernel");
        return OasisGgmlStatus::OK;
    }

    // Non-UVA fallback: stream full prefix blocks from pinned host KV via GPU tile staging,
    // then materialize open-tail + current chunk + zero pad.
    const size_t blk_kv_bytes = static_cast<size_t>(B) * cfg_.host_kv_dim() * sizeof(int8_t);
    const size_t blk_sc_bytes = static_cast<size_t>(B) * sizeof(float);
    const size_t host_kv_pitch = static_cast<size_t>(cfg_.max_blocks()) * blk_kv_bytes;
    const size_t host_sc_pitch = static_cast<size_t>(cfg_.max_blocks()) * blk_sc_bytes;
    const size_t H_kv = static_cast<size_t>(cfg_.n_head_kv);

    for (int32_t tb = 0; tb < full_blks; tb += prefill_tile_blocks_) {
        const int32_t cur_n = std::min(prefill_tile_blocks_, full_blks - tb);
        const size_t tile_kv_w = static_cast<size_t>(cur_n) * blk_kv_bytes;
        const size_t tile_sc_w = static_cast<size_t>(cur_n) * blk_sc_bytes;
        const size_t src_kv_off = static_cast<size_t>(tb) * blk_kv_bytes;
        const size_t src_sc_off = static_cast<size_t>(tb) * blk_sc_bytes;

        cudaError_t err = cudaMemcpy2DAsync(
            stage_tile_k_i8_, tile_kv_w, read_st->host_k_i8 + src_kv_off, host_kv_pitch,
            tile_kv_w, H_kv, cudaMemcpyHostToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(mat_k_i8)");
        err = cudaMemcpy2DAsync(
            stage_tile_v_i8_, tile_kv_w, read_st->host_v_i8 + src_kv_off, host_kv_pitch,
            tile_kv_w, H_kv, cudaMemcpyHostToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(mat_v_i8)");
        err = cudaMemcpy2DAsync(
            stage_tile_k_scale_, tile_sc_w,
            reinterpret_cast<const uint8_t*>(read_st->host_k_scale) + src_sc_off, host_sc_pitch,
            tile_sc_w, H_kv, cudaMemcpyHostToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(mat_k_scale)");
        err = cudaMemcpy2DAsync(
            stage_tile_v_scale_, tile_sc_w,
            reinterpret_cast<const uint8_t*>(read_st->host_v_scale) + src_sc_off, host_sc_pitch,
            tile_sc_w, H_kv, cudaMemcpyHostToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(mat_v_scale)");

        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            dispatch_dequant_prefix_tile<__half>(
                cfg_, d_wht_signs_, stage_tile_k_i8_, stage_tile_v_i8_, stage_tile_k_scale_, stage_tile_v_scale_,
                cur_n, tb * B, total_kv_len, dst_k_dev, dst_v_dev, main_stream);
        } else {
            dispatch_dequant_prefix_tile<oasis_bf16>(
                cfg_, d_wht_signs_, stage_tile_k_i8_, stage_tile_v_i8_, stage_tile_k_scale_, stage_tile_v_scale_,
                cur_n, tb * B, total_kv_len, dst_k_dev, dst_v_dev, main_stream);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "dequant_prefix_tile_to_scratch_kernel");
    }

    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        dispatch_materialize_tail_and_cur<__half, float>(
            cfg_, *read_st, k_cur_dev, v_cur_dev,
            full_prefix_tokens, mat_start_pos, mat_n_tokens, total_kv_len, open_slot,
            in_head_stride, in_tok_stride, dst_k_dev, dst_v_dev, main_stream);
    } else {
        dispatch_materialize_tail_and_cur<oasis_bf16, float>(
            cfg_, *read_st, k_cur_dev, v_cur_dev,
            full_prefix_tokens, mat_start_pos, mat_n_tokens, total_kv_len, open_slot,
            in_head_stride, in_tok_stride, dst_k_dev, dst_v_dev, main_stream);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "materialize_tail_and_cur_kernel");
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::score_layer_index_impl(
    int32_t layer,
    const void* q_dev,
    OasisGgmlDType q_dtype,
    float* scores_out_dev,
    const int32_t* d_seq_len_ptr,
    cudaStream_t stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (q_dev == nullptr || scores_out_dev == nullptr) {
        last_error_ = "score_layer_index: null pointer";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(score_layer_index)");

    if (d_seq_len_ptr == nullptr) {
        vs = sync_layer_host_state_if_dirty(layer, stream);
        if (vs != OasisGgmlStatus::OK) return vs;
    }

    auto& st = layers_[static_cast<size_t>(layer)];
    const int32_t M = cfg_.max_blocks();
    const int32_t B = cfg_.block_size;

    const int32_t elig_start = cfg_.sink_blocks;
    int32_t elig_end = 0;
    if (d_seq_len_ptr == nullptr) {
        const int32_t n_blks = (st.seq_len + B - 1) / B;
        elig_end = n_blks - cfg_.local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }

    const int32_t gqa_mode = (cfg_.gqa_reduce == OasisGgmlGqaReduce::MAX) ? 0 : 1;

    if (cfg_.index_mode == OasisIndexMode::SPHERE_INT4) {
        if (q_dtype == OasisGgmlDType::F32) {
            dispatch_sphere_score<float>(cfg_, st, d_wht_signs_, q_dev, scores_out_dev, elig_start, elig_end, d_seq_len_ptr, gqa_mode, stream);
        } else if (q_dtype == OasisGgmlDType::F16) {
            dispatch_sphere_score<__half>(cfg_, st, d_wht_signs_, q_dev, scores_out_dev, elig_start, elig_end, d_seq_len_ptr, gqa_mode, stream);
        } else {
            dispatch_sphere_score<oasis_bf16>(cfg_, st, d_wht_signs_, q_dev, scores_out_dev, elig_start, elig_end, d_seq_len_ptr, gqa_mode, stream);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "sphere_score_blocks_int4_kernel");
        return OasisGgmlStatus::OK;
    }

    if (q_dtype == OasisGgmlDType::F32) {
        dispatch_quest_score<float>(cfg_, st, q_dev, scores_out_dev, elig_start, elig_end, d_seq_len_ptr, gqa_mode, stream);
    } else if (q_dtype == OasisGgmlDType::F16) {
        dispatch_quest_score<__half>(cfg_, st, q_dev, scores_out_dev, elig_start, elig_end, d_seq_len_ptr, gqa_mode, stream);
    } else {
        dispatch_quest_score<oasis_bf16>(cfg_, st, q_dev, scores_out_dev, elig_start, elig_end, d_seq_len_ptr, gqa_mode, stream);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "quest_score_int8_kernel");
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::score_layer_index(
    int32_t layer,
    const void* q_dev,
    float* scores_out_dev,
    cudaStream_t stream
) {
    return score_layer_index_impl(layer, q_dev, cfg_.kv_dtype, scores_out_dev, nullptr, stream);
}

OasisGgmlStatus OasisGgmlPool::score_layer_index_f32(
    int32_t layer,
    const float* q_dev,
    float* scores_out_dev,
    cudaStream_t stream
) {
    return score_layer_index_impl(layer, q_dev, OasisGgmlDType::F32, scores_out_dev, nullptr, stream);
}

OasisGgmlStatus OasisGgmlPool::score_layer_quest_int8(
    int32_t layer,
    const void* q_dev,
    float* scores_out_dev,
    cudaStream_t stream
) {
    return score_layer_index_impl(layer, q_dev, cfg_.kv_dtype, scores_out_dev, nullptr, stream);
}

OasisGgmlStatus OasisGgmlPool::score_layer_quest_int8_f32(
    int32_t layer,
    const float* q_dev,
    float* scores_out_dev,
    cudaStream_t stream
) {
    return score_layer_index_impl(layer, q_dev, OasisGgmlDType::F32, scores_out_dev, nullptr, stream);
}

OasisGgmlStatus OasisGgmlPool::run_delta_select_from_scores(
    int32_t layer,
    const float* scores_dev,
    int32_t elig_start,
    int32_t elig_end,
    int64_t step,
    cudaStream_t stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (scores_dev == nullptr) {
        last_error_ = "run_delta_select_from_scores: null scores_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(run_delta_select)");

    vs = wait_layer_ready(layer, stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    topk_delta_select_evict_rebind_kernel<<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, stream>>>(
        scores_dev,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        st.src_cpu_blocks,
        st.dst_gpu_slots,
        st.admit_valid,
        st.topk_blocks,
        st.admitted_counter,
        cfg_.n_head_kv,
        cfg_.max_blocks(),
        cfg_.resident_blocks(),
        cfg_.block_size,
        cfg_.local_blocks,
        cfg_.sink_blocks,
        cfg_.local_slot_start(),
        elig_start,
        elig_end,
        nullptr,
        nullptr,
        cfg_.transfer_cap_c,
        step,
        st.retrieval_head_mask
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "topk_delta_select_evict_rebind_kernel");
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::submit_lookahead_impl(
    int32_t layer,
    const void* q_dev,
    OasisGgmlDType q_dtype,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (q_dev == nullptr) {
        last_error_ = "submit_lookahead: null q_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(submit_lookahead)");

    // Always join any prior in-flight lookahead on this layer BEFORE checking skip path
    // or overwriting q_staging, so repeated back-to-back calls are 100% race-free.
    vs = wait_layer_ready(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = sync_layer_host_state_if_dirty(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    st.step += 1;
    set_i64_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_step, st.step);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "set_i64_scalar_kernel(submit_lookahead)");

    const int32_t B = cfg_.block_size;
    const int32_t n_blks = (st.seq_len + B - 1) / B;
    const int32_t elig_start = cfg_.sink_blocks;
    int32_t elig_end = n_blks - cfg_.local_blocks;
    if (elig_end > cfg_.max_blocks()) elig_end = cfg_.max_blocks();

    const int32_t eff_cap = (cap_override >= 0)
        ? std::min<int32_t>(cap_override, kMaxTransferCap)
        : cfg_.transfer_cap_c;

    // Fast skip when no blocks have spilled out of the local window yet, sparse/C disabled,
    // or all KV heads in this layer are local-only (n_ret_heads == 0, safe for all H_kv).
    const int32_t n_ret_heads = count_retrieval_heads(st.retrieval_head_mask, cfg_.n_head_kv);
    if (elig_end <= elig_start || cfg_.sparse_blocks <= 0 || eff_cap <= 0 || n_ret_heads == 0) {
        st.lookahead_pending = false;
        return OasisGgmlStatus::OK;
    }

    // Reject CUDA stream capture before submitting any eager non-UVA host callback work.
    if (!use_uva_) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(main_stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            last_error_ = "submit_lookahead: eager non-UVA lookahead cannot run inside CUDA graph capture";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }

    // 1) Snapshot q_dev into per-layer staging buffer on main_stream so ggml graph
    //    scratch reuse across layers can NEVER clobber q before bg_stream reads it.
    const size_t q_elem_bytes = (q_dtype == OasisGgmlDType::F32) ? sizeof(float) : 2u;
    const size_t q_bytes = static_cast<size_t>(cfg_.n_head_q) * cfg_.head_dim * q_elem_bytes;
    err = cudaMemcpyAsync(st.q_staging, q_dev, q_bytes, cudaMemcpyDeviceToDevice, main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(q_staging)");

    // 2) Record event on main_stream (guarantees both q_staging ready AND ggml FA finished reading hot_k/v)
    err = cudaEventRecord(st.q_ready_event, main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(q_ready_event)");

    // 3) bg_stream waits for main_stream's q_ready_event
    err = cudaStreamWaitEvent(bg_stream_, st.q_ready_event, 0);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(bg_stream)");

    // 4) Run Quest INT8 or SphereIndex INT4 scoring into shared_scores_scratch_ on bg_stream
    vs = score_layer_index_impl(layer, st.q_staging, q_dtype, shared_scores_scratch_, nullptr, bg_stream_);
    if (vs != OasisGgmlStatus::OK) return vs;

    // 5) Fused Radix Top-K + Bitonic Sort + SMEM-staged Delta Select + Capped LRS Eviction + Rebind
    topk_delta_select_evict_rebind_kernel<<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, bg_stream_>>>(
        shared_scores_scratch_,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        st.src_cpu_blocks,
        st.dst_gpu_slots,
        st.admit_valid,
        st.topk_blocks,
        st.admitted_counter,
        cfg_.n_head_kv,
        cfg_.max_blocks(),
        cfg_.resident_blocks(),
        cfg_.block_size,
        cfg_.local_blocks,
        cfg_.sink_blocks,
        cfg_.local_slot_start(),
        elig_start,
        elig_end,
        nullptr,
        nullptr,
        eff_cap,
        st.step,
        st.retrieval_head_mask,
        cfg_.successor_cofetch
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "topk_delta_select_evict_rebind_kernel");

    // 6) Zero-copy UVA pinned host KV -> GPU hot-slab gather (untouched zero-overhead fast path),
    //    OR async double-buffered non-UVA pinned-staging ring [2] on bg_copy_stream_ with event
    //    handoff (zero main-stream or calling-thread cudaStreamSynchronize stalls!).
    if (use_uva_) {
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            dispatch_uva_gather<__half>(cfg_, st, d_wht_signs_, eff_cap, bg_stream_);
        } else {
            dispatch_uva_gather<oasis_bf16>(cfg_, st, d_wht_signs_, eff_cap, bg_stream_);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "uva_gather_hot_slab_kernel");

        // 7) Refresh GQA FP16 attention mask
        vs = refresh_mask(layer, bg_stream_);
        if (vs != OasisGgmlStatus::OK) return vs;

        // 8) Record completion event on bg_stream
        err = cudaEventRecord(st.ready_event, bg_stream_);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(ready_event)");
        st.lookahead_pending = true;
        return OasisGgmlStatus::OK;
    }

    // Async double-buffered non-UVA gather on bg_copy_stream_ overlapped with bg_stream_ & main_stream:
    //   bg_stream_:      [Score + TopK] -> record(stage_plan_ready_event_[ring]) -> next layer immediately!
    //   bg_copy_stream_: wait(stage_plan_ready_event_[ring]) -> D2H plan -> cudaLaunchHostFunc(pack)
    //                    -> H2D staged KV -> staged_gather -> refresh_mask -> record(st.ready_event)
    const int32_t ring = non_uva_ring_idx_ & 1;
    non_uva_ring_idx_ ^= 1;

    err = cudaEventRecord(stage_plan_ready_event_[ring], bg_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(stage_plan_ready)");
    err = cudaStreamWaitEvent(bg_copy_stream_, stage_plan_ready_event_[ring], 0);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(bg_copy_plan_ready)");

    const int32_t n_plan_tasks = cfg_.n_head_kv * eff_cap;
    // deliberate: fixed async H2D of n_ret_heads * eff_cap avoids a CPU sync stall on bg_copy_stream_
    // while skipping all unused local-only head lanes; exact 0-miss H2D skip requires UVA or host sync.
    const int32_t n_h2d_tasks = n_ret_heads * eff_cap;
    const size_t blk_elems = static_cast<size_t>(B) * cfg_.host_kv_dim();
    const size_t blk_sc_elems = static_cast<size_t>(B);
    const size_t n_plan = static_cast<size_t>(n_plan_tasks);
    const size_t n_h2d = static_cast<size_t>(n_h2d_tasks);

    err = cudaMemcpyAsync(stage_plan_host_src_[ring], st.src_cpu_blocks,
                          n_plan * sizeof(int32_t), cudaMemcpyDeviceToHost, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(plan_src)");
    err = cudaMemcpyAsync(stage_plan_host_dst_[ring], st.dst_gpu_slots,
                          n_plan * sizeof(int32_t), cudaMemcpyDeviceToHost, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(plan_dst)");
    err = cudaMemcpyAsync(stage_plan_host_valid_[ring], st.admit_valid,
                          n_plan * sizeof(uint8_t), cudaMemcpyDeviceToHost, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(plan_valid)");

    auto* tracker = static_cast<NonUvaPackTracker*>(non_uva_pack_tracker_);
    auto pack_ptr = std::make_unique<NonUvaPackArgs>();
    pack_ptr->plan_src = stage_plan_host_src_[ring];
    pack_ptr->plan_dst = stage_plan_host_dst_[ring];
    pack_ptr->plan_valid = stage_plan_host_valid_[ring];
    pack_ptr->host_k_i8 = st.host_k_i8;
    pack_ptr->host_v_i8 = st.host_v_i8;
    pack_ptr->host_k_scale = st.host_k_scale;
    pack_ptr->host_v_scale = st.host_v_scale;
    pack_ptr->dst_host_k_i8 = stage_host_k_i8_[ring];
    pack_ptr->dst_host_v_i8 = stage_host_v_i8_[ring];
    pack_ptr->dst_host_k_scale = stage_host_k_scale_[ring];
    pack_ptr->dst_host_v_scale = stage_host_v_scale_[ring];
    pack_ptr->dst_host_h = stage_host_h_[ring];
    pack_ptr->dst_host_slot = stage_host_dst_slot_[ring];
    pack_ptr->n_plan_tasks = n_plan_tasks;
    pack_ptr->n_h2d_tasks = n_h2d_tasks;
    pack_ptr->eff_cap = eff_cap;
    pack_ptr->H_kv = cfg_.n_head_kv;
    pack_ptr->M = cfg_.max_blocks();
    pack_ptr->W = cfg_.resident_blocks();
    pack_ptr->blk_elems = blk_elems;
    pack_ptr->blk_sc_elems = blk_sc_elems;
    NonUvaPackArgs* pack_args = tracker->add(std::move(pack_ptr));

    err = cudaLaunchHostFunc(bg_copy_stream_, non_uva_pack_host_fn, pack_args);
    if (err != cudaSuccess) {
        tracker->remove_unsubmitted(pack_args);
        return set_cuda_error(err, "cudaLaunchHostFunc(non_uva_pack)");
    }

    err = cudaMemcpyAsync(stage_gather_k_i8_[ring], stage_host_k_i8_[ring],
                          n_h2d * blk_elems * sizeof(int8_t), cudaMemcpyHostToDevice, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_k_i8)");
    err = cudaMemcpyAsync(stage_gather_v_i8_[ring], stage_host_v_i8_[ring],
                          n_h2d * blk_elems * sizeof(int8_t), cudaMemcpyHostToDevice, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_v_i8)");
    err = cudaMemcpyAsync(stage_gather_k_scale_[ring], stage_host_k_scale_[ring],
                          n_h2d * blk_sc_elems * sizeof(float), cudaMemcpyHostToDevice, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_k_scale)");
    err = cudaMemcpyAsync(stage_gather_v_scale_[ring], stage_host_v_scale_[ring],
                          n_h2d * blk_sc_elems * sizeof(float), cudaMemcpyHostToDevice, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_v_scale)");
    err = cudaMemcpyAsync(stage_gather_h_[ring], stage_host_h_[ring],
                          n_h2d * sizeof(int32_t), cudaMemcpyHostToDevice, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_h)");
    err = cudaMemcpyAsync(stage_gather_dst_slot_[ring], stage_host_dst_slot_[ring],
                          n_h2d * sizeof(int32_t), cudaMemcpyHostToDevice, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_dst_slot)");

    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        dispatch_staged_gather<__half>(
            cfg_, st, d_wht_signs_,
            stage_gather_k_i8_[ring], stage_gather_v_i8_[ring],
            stage_gather_k_scale_[ring], stage_gather_v_scale_[ring],
            stage_gather_h_[ring], stage_gather_dst_slot_[ring],
            n_h2d_tasks, bg_copy_stream_);
    } else {
        dispatch_staged_gather<oasis_bf16>(
            cfg_, st, d_wht_signs_,
            stage_gather_k_i8_[ring], stage_gather_v_i8_[ring],
            stage_gather_k_scale_[ring], stage_gather_v_scale_[ring],
            stage_gather_h_[ring], stage_gather_dst_slot_[ring],
            n_h2d_tasks, bg_copy_stream_);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "staged_gather_hot_slab_kernel");

    vs = refresh_mask(layer, bg_copy_stream_);
    if (vs != OasisGgmlStatus::OK) return vs;

    err = cudaEventRecord(stage_slot_done_event_[ring], bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(stage_slot_done)");
    err = cudaEventRecord(st.ready_event, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(ready_event_non_uva)");
    st.lookahead_pending = true;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::submit_lookahead(
    int32_t layer,
    const void* q_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    return submit_lookahead_impl(layer, q_dev, cfg_.kv_dtype, main_stream, cap_override);
}

OasisGgmlStatus OasisGgmlPool::submit_lookahead_f32(
    int32_t layer,
    const float* q_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    return submit_lookahead_impl(layer, q_dev, OasisGgmlDType::F32, main_stream, cap_override);
}

OasisGgmlStatus OasisGgmlPool::submit_lookahead_graph_impl(
    int32_t layer,
    const void* q_dev,
    OasisGgmlDType q_dtype,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (!use_uva_) {
        last_error_ = "submit_lookahead_graph: CUDA graph decode requires UVA (use_uva_ == true)";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (q_dev == nullptr) {
        last_error_ = "submit_lookahead_graph: null q_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(submit_lookahead_graph)");

    auto& st = layers_[static_cast<size_t>(layer)];
    const int32_t eff_cap = (cap_override >= 0)
        ? std::min<int32_t>(cap_override, kMaxTransferCap)
        : cfg_.transfer_cap_c;

    // 1) Snapshot q_dev into per-layer q_staging AND increment *d_step atomically on main_stream
    const int32_t q_elems = cfg_.n_head_q * cfg_.head_dim;
    if (q_dtype == OasisGgmlDType::F32) {
        stage_q_and_inc_step_kernel<float><<<1, 256, 0, main_stream>>>(
            reinterpret_cast<float*>(st.q_staging),
            reinterpret_cast<const float*>(q_dev),
            q_elems,
            st.d_step
        );
    } else if (q_dtype == OasisGgmlDType::F16) {
        stage_q_and_inc_step_kernel<__half><<<1, 256, 0, main_stream>>>(
            reinterpret_cast<__half*>(st.q_staging),
            reinterpret_cast<const __half*>(q_dev),
            q_elems,
            st.d_step
        );
    } else {
        stage_q_and_inc_step_kernel<oasis_bf16><<<1, 256, 0, main_stream>>>(
            reinterpret_cast<oasis_bf16*>(st.q_staging),
            reinterpret_cast<const oasis_bf16*>(q_dev),
            q_elems,
            st.d_step
        );
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "stage_q_and_inc_step_kernel");
    st.device_state_dirty = true;

    // Static config check: if sparse slots or transfer cap are disabled, nothing to schedule on bg_stream
    if (cfg_.sparse_blocks <= 0 || eff_cap <= 0) {
        return OasisGgmlStatus::OK;
    }

    // 2) Fork bg_stream_ from main_stream inside the captured CUDA graph
    err = cudaEventRecord(st.q_ready_event, main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(q_ready_event, graph)");
    err = cudaStreamWaitEvent(bg_stream_, st.q_ready_event, 0);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(bg_stream, graph)");
    bg_capture_stream_.store(reinterpret_cast<uintptr_t>(main_stream), std::memory_order_release);

    // 3) Dynamic Score (reads *d_seq_len on device)
    vs = score_layer_index_impl(layer, st.q_staging, q_dtype, shared_scores_scratch_, st.d_seq_len, bg_stream_);
    if (vs != OasisGgmlStatus::OK) return vs;

    // 4) Dynamic Radix Top-K + Delta Select + LRS Eviction + Rebind (reads *d_seq_len and *d_step)
    topk_delta_select_evict_rebind_kernel<<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, bg_stream_>>>(
        shared_scores_scratch_,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        st.src_cpu_blocks,
        st.dst_gpu_slots,
        st.admit_valid,
        st.topk_blocks,
        st.admitted_counter,
        cfg_.n_head_kv,
        cfg_.max_blocks(),
        cfg_.resident_blocks(),
        cfg_.block_size,
        cfg_.local_blocks,
        cfg_.sink_blocks,
        cfg_.local_slot_start(),
        cfg_.sink_blocks,
        0,
        st.d_seq_len,
        st.d_step,
        eff_cap,
        0,
        st.retrieval_head_mask,
        cfg_.successor_cofetch
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "topk_delta_select_evict_rebind_kernel(graph)");

    // 5) Zero-copy UVA pinned host KV -> GPU hot-slab gather (no-op per task when admit_valid == 0)
    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        dispatch_uva_gather<__half>(cfg_, st, d_wht_signs_, eff_cap, bg_stream_);
    } else {
        dispatch_uva_gather<oasis_bf16>(cfg_, st, d_wht_signs_, eff_cap, bg_stream_);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "uva_gather_hot_slab_kernel(graph)");

    // 6) Dynamic GQA FP16 attention mask refresh (reads *d_seq_len on device)
    return refresh_mask_dynamic(layer, bg_stream_);
}

OasisGgmlStatus OasisGgmlPool::submit_lookahead_graph(
    int32_t layer,
    const void* q_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    return submit_lookahead_graph_impl(layer, q_dev, cfg_.kv_dtype, main_stream, cap_override);
}

OasisGgmlStatus OasisGgmlPool::submit_lookahead_graph_f32(
    int32_t layer,
    const float* q_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    return submit_lookahead_graph_impl(layer, q_dev, OasisGgmlDType::F32, main_stream, cap_override);
}

OasisGgmlStatus OasisGgmlPool::wait_layer_ready(int32_t layer, cudaStream_t main_stream) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    if (!st.lookahead_pending && !mut_pending_) return OasisGgmlStatus::OK;

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(wait_layer_ready)");

    OasisGgmlStatus ms = ensure_mutation_joined(main_stream);
    if (ms != OasisGgmlStatus::OK) return ms;
    if (st.lookahead_pending) {
        cudaError_t err = cudaStreamWaitEvent(main_stream, st.ready_event, 0);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(main_stream)");
        st.lookahead_pending = false;
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::sync_background() {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(sync_background)");

    cudaError_t err = cudaStreamSynchronize(bg_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(bg_stream)");
    if (bg_copy_stream_ != nullptr) {
        err = cudaStreamSynchronize(bg_copy_stream_);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(bg_copy_stream)");
    }
    if (non_uva_pack_tracker_ != nullptr) {
        static_cast<NonUvaPackTracker*>(non_uva_pack_tracker_)->clear_after_sync();
    }
    for (auto& st : layers_) {
        st.lookahead_pending = false;
    }
    mut_pending_ = false;
    mut_joined_stream_ = nullptr;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::get_hot_kv_ptrs(
    int32_t layer,
    OasisGgmlHotKvView* out_view
) const {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (out_view == nullptr) return OasisGgmlStatus::INVALID_ARGUMENT;

    const auto& st = layers_[static_cast<size_t>(layer)];
    const int64_t D = cfg_.head_dim;
    const int64_t kv_len = cfg_.hot_kv_len();
    const int64_t H_kv = cfg_.n_head_kv;
    const int64_t mask_heads = cfg_.mask_head_count();
    const int64_t mask_pad = cfg_.mask_n_q_pad;
    constexpr size_t kElemBytes = 2u;  // F16 or BF16

    out_view->k_data = st.hot_k;
    out_view->v_data = st.hot_v;
    out_view->mask_f16_data = st.attn_mask_f16;
    out_view->rel_pos_data = st.hot_rel_pos;
    out_view->logical_seq_len = st.seq_len;
    out_view->hot_kv_len = static_cast<int32_t>(kv_len);
    out_view->dtype = cfg_.kv_dtype;
    out_view->layout = cfg_.layout;

    // GGML logical dims for `ggml_flash_attn_ext`: ne = [D, W*B, H_kv, 1]
    out_view->ne[0] = D;
    out_view->ne[1] = kv_len;
    out_view->ne[2] = H_kv;
    out_view->ne[3] = 1;

    if (cfg_.layout == OasisGgmlLayout::GGML_HND) {
        // Contiguous [H_kv, W*B, D] row-major <=> ggml ne = [D, W*B, H_kv, 1]
        out_view->nb[0] = kElemBytes;
        out_view->nb[1] = static_cast<size_t>(D) * kElemBytes;
        out_view->nb[2] = static_cast<size_t>(kv_len * D) * kElemBytes;
        out_view->nb[3] = static_cast<size_t>(H_kv * kv_len * D) * kElemBytes;
    } else {
        // Token-major [W*B, H_kv, D] row-major permuted (0, 2, 1, 3) -> ggml ne = [D, W*B, H_kv, 1]
        out_view->nb[0] = kElemBytes;
        out_view->nb[1] = static_cast<size_t>(H_kv * D) * kElemBytes;
        out_view->nb[2] = static_cast<size_t>(D) * kElemBytes;
        out_view->nb[3] = static_cast<size_t>(kv_len * H_kv * D) * kElemBytes;
    }

    // GGML GQA mask dims: ne = [W*B, mask_n_q_pad, mask_heads, 1] (GGML_TYPE_F16)
    if (cfg_.enable_mask) {
        out_view->mask_ne[0] = kv_len;
        out_view->mask_ne[1] = mask_pad;
        out_view->mask_ne[2] = mask_heads;
        out_view->mask_ne[3] = 1;
        out_view->mask_nb[0] = sizeof(uint16_t);
        out_view->mask_nb[1] = static_cast<size_t>(kv_len) * sizeof(uint16_t);
        out_view->mask_nb[2] = static_cast<size_t>(mask_pad * kv_len) * sizeof(uint16_t);
        out_view->mask_nb[3] = static_cast<size_t>(mask_heads * mask_pad * kv_len) * sizeof(uint16_t);
    } else {
        for (int i = 0; i < 4; ++i) {
            out_view->mask_ne[i] = 0;
            out_view->mask_nb[i] = 0;
        }
    }

    // Optional GGML indexed relative-position dims: ne = [W*B, 1, 1, 1] (GGML_TYPE_I32)
    if (cfg_.n_relative_extent > 0 && st.hot_rel_pos != nullptr) {
        out_view->rel_pos_ne[0] = kv_len;
        out_view->rel_pos_ne[1] = 1;
        out_view->rel_pos_ne[2] = 1;
        out_view->rel_pos_ne[3] = 1;
        out_view->rel_pos_nb[0] = sizeof(int32_t);
        out_view->rel_pos_nb[1] = static_cast<size_t>(kv_len) * sizeof(int32_t);
        out_view->rel_pos_nb[2] = static_cast<size_t>(kv_len) * sizeof(int32_t);
        out_view->rel_pos_nb[3] = static_cast<size_t>(kv_len) * sizeof(int32_t);
    } else {
        for (int i = 0; i < 4; ++i) {
            out_view->rel_pos_ne[i] = 0;
            out_view->rel_pos_nb[i] = 0;
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::copy_from(
    OasisGgmlPool& src,
    int32_t max_copy_len,
    cudaStream_t main_stream
) {
    if (!initialized_ || !src.initialized_) {
        last_error_ = "copy_from: pool not initialized";
        return OasisGgmlStatus::NOT_INITIALIZED;
    }
    if (&src == this) {
        if (max_copy_len >= 0) {
            return truncate_all(max_copy_len, main_stream);
        }
        return OasisGgmlStatus::OK;
    }
    const auto& scfg = src.cfg_;
    if (cfg_.n_full_layers != scfg.n_full_layers ||
        cfg_.n_head_q != scfg.n_head_q ||
        cfg_.n_head_kv != scfg.n_head_kv ||
        cfg_.head_dim != scfg.head_dim ||
        cfg_.block_size != scfg.block_size ||
        cfg_.sink_blocks != scfg.sink_blocks ||
        cfg_.sparse_blocks != scfg.sparse_blocks ||
        cfg_.local_blocks != scfg.local_blocks ||
        cfg_.max_seq_len != scfg.max_seq_len ||
        cfg_.index_mode != scfg.index_mode ||
        cfg_.host_quant != scfg.host_quant ||
        cfg_.kv_dtype != scfg.kv_dtype ||
        cfg_.layout != scfg.layout ||
        cfg_.enable_mask != scfg.enable_mask ||
        cfg_.mask_n_q_pad != scfg.mask_n_q_pad ||
        cfg_.n_relative_extent != scfg.n_relative_extent ||
        cfg_.rope_dim != scfg.rope_dim ||
        cfg_.wht_seed != scfg.wht_seed ||
        cfg_.has_per_head_mask() != scfg.has_per_head_mask() ||
        cfg_.layer_retrieval_head_masks != scfg.layer_retrieval_head_masks ||
        cfg_.local_only_window != scfg.local_only_window ||
        cfg_.device_id != scfg.device_id ||
        cfg_.layer_kv_source != scfg.layer_kv_source) {
        last_error_ = "copy_from: incompatible OasisGgmlConfig between source and destination pools";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(copy_from)");

    // Drain background lookahead and host scalar mirrors on both pools before cloning.
    OasisGgmlStatus st = src.sync_background();
    if (st != OasisGgmlStatus::OK) {
        last_error_ = "copy_from(src.sync_background): " + src.last_error();
        return st;
    }
    st = src.sync_host_state(main_stream);
    if (st != OasisGgmlStatus::OK) {
        last_error_ = "copy_from(src.sync_host_state): " + src.last_error();
        return st;
    }
    st = sync_background();
    if (st != OasisGgmlStatus::OK) return st;
    st = sync_host_state(main_stream);
    if (st != OasisGgmlStatus::OK) return st;

    // Ensure all prior GPU UVA writes to src's pinned host tier are visible on CPU.
    cudaError_t err = (main_stream == nullptr) ? cudaDeviceSynchronize() : cudaStreamSynchronize(main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(copy_from_pre)");

    if (max_copy_len == 0) {
        return reset_all(main_stream);
    }

    const int64_t H_kv = cfg_.n_head_kv;
    const int64_t D = cfg_.head_dim;
    const int64_t B = cfg_.block_size;
    const int64_t W = cfg_.resident_blocks();
    const int64_t M = cfg_.max_blocks();
    const int64_t HK_DIM = cfg_.host_kv_dim();
    const bool is_sphere = (cfg_.index_mode == OasisIndexMode::SPHERE_INT4);
    const size_t hot_bytes = static_cast<size_t>(cfg_.hot_slab_bytes());
    const size_t mask_bytes = static_cast<size_t>(cfg_.mask_head_count() * cfg_.mask_n_q_pad * W * B) * sizeof(uint16_t);
    const size_t rel_pos_bytes = static_cast<size_t>(W * B) * sizeof(int32_t);
    const size_t tail_bytes = static_cast<size_t>(H_kv * D) * sizeof(float);

    bool need_truncate = false;
    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        const auto& src_st = src.layers_[static_cast<size_t>(l)];
        auto& dst_st = layers_[static_cast<size_t>(l)];

        if (src_st.seq_len <= 0) {
            st = reset_layer(l, main_stream);
            if (st != OasisGgmlStatus::OK) return st;
            continue;
        }
        if (max_copy_len > 0 && max_copy_len < src_st.seq_len) {
            need_truncate = true;
        }

        // Copy owner layer host KV + GPU index only for populated flushed blocks [0 .. fb).
        if (dst_st.kv_source_layer == l) {
            const int32_t fb = std::max<int32_t>(0, std::min<int32_t>(src_st.flushed_blks, static_cast<int32_t>(M)));
            if (fb > 0) {
                const size_t head_kv_stride = static_cast<size_t>(M * B * HK_DIM);
                const size_t copy_kv_bytes = static_cast<size_t>(fb) * static_cast<size_t>(B * HK_DIM);
                const size_t head_sc_stride = static_cast<size_t>(M * B);
                const size_t copy_sc_bytes = static_cast<size_t>(fb) * static_cast<size_t>(B) * sizeof(float);
                for (int64_t h = 0; h < H_kv; ++h) {
                    const size_t kv_off = static_cast<size_t>(h) * head_kv_stride;
                    const size_t sc_off = static_cast<size_t>(h) * head_sc_stride;
                    std::memcpy(dst_st.host_k_i8 + kv_off, src_st.host_k_i8 + kv_off, copy_kv_bytes);
                    std::memcpy(dst_st.host_v_i8 + kv_off, src_st.host_v_i8 + kv_off, copy_kv_bytes);
                    std::memcpy(dst_st.host_k_scale + sc_off, src_st.host_k_scale + sc_off, copy_sc_bytes);
                    std::memcpy(dst_st.host_v_scale + sc_off, src_st.host_v_scale + sc_off, copy_sc_bytes);

                    if (is_sphere) {
                        const size_t sp_stride = static_cast<size_t>(M * (D / 2));
                        const size_t sp_copy = static_cast<size_t>(fb) * static_cast<size_t>(D / 2);
                        const size_t sc_idx_stride = static_cast<size_t>(M);
                        const size_t sc_idx_copy = static_cast<size_t>(fb) * sizeof(float);
                        const size_t rad_stride = static_cast<size_t>(M * 2) * sizeof(uint16_t);
                        const size_t rad_copy = static_cast<size_t>(fb * 2) * sizeof(uint16_t);
                        err = cudaMemcpyAsync(
                            dst_st.sphere_packed + static_cast<size_t>(h) * sp_stride,
                            src_st.sphere_packed + static_cast<size_t>(h) * sp_stride,
                            sp_copy, cudaMemcpyDeviceToDevice, main_stream);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_sphere_packed)");
                        err = cudaMemcpyAsync(
                            dst_st.sphere_scale + static_cast<size_t>(h) * sc_idx_stride,
                            src_st.sphere_scale + static_cast<size_t>(h) * sc_idx_stride,
                            sc_idx_copy, cudaMemcpyDeviceToDevice, main_stream);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_sphere_scale)");
                        err = cudaMemcpyAsync(
                            static_cast<uint8_t*>(dst_st.sphere_radii) + static_cast<size_t>(h) * rad_stride,
                            static_cast<const uint8_t*>(src_st.sphere_radii) + static_cast<size_t>(h) * rad_stride,
                            rad_copy, cudaMemcpyDeviceToDevice, main_stream);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_sphere_radii)");
                    } else {
                        const size_t idx_stride = static_cast<size_t>(M * D);
                        const size_t idx_copy = static_cast<size_t>(fb) * static_cast<size_t>(D);
                        const size_t sc_idx_stride = static_cast<size_t>(M);
                        const size_t sc_idx_copy = static_cast<size_t>(fb) * sizeof(float);
                        err = cudaMemcpyAsync(
                            dst_st.idx_k_min + static_cast<size_t>(h) * idx_stride,
                            src_st.idx_k_min + static_cast<size_t>(h) * idx_stride,
                            idx_copy, cudaMemcpyDeviceToDevice, main_stream);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_idx_k_min)");
                        err = cudaMemcpyAsync(
                            dst_st.idx_k_max + static_cast<size_t>(h) * idx_stride,
                            src_st.idx_k_max + static_cast<size_t>(h) * idx_stride,
                            idx_copy, cudaMemcpyDeviceToDevice, main_stream);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_idx_k_max)");
                        err = cudaMemcpyAsync(
                            dst_st.idx_k_min_scale + static_cast<size_t>(h) * sc_idx_stride,
                            src_st.idx_k_min_scale + static_cast<size_t>(h) * sc_idx_stride,
                            sc_idx_copy, cudaMemcpyDeviceToDevice, main_stream);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_idx_k_min_scale)");
                        err = cudaMemcpyAsync(
                            dst_st.idx_k_max_scale + static_cast<size_t>(h) * sc_idx_stride,
                            src_st.idx_k_max_scale + static_cast<size_t>(h) * sc_idx_stride,
                            sc_idx_copy, cudaMemcpyDeviceToDevice, main_stream);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_idx_k_max_scale)");
                    }
                }
            }
            if (!is_sphere) {
                err = cudaMemcpyAsync(dst_st.tail_k_min, src_st.tail_k_min, tail_bytes, cudaMemcpyDeviceToDevice, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_tail_k_min)");
                err = cudaMemcpyAsync(dst_st.tail_k_max, src_st.tail_k_max, tail_bytes, cudaMemcpyDeviceToDevice, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_tail_k_max)");
            }
        }

        // Copy hot slabs, masks, page tables, and device scalars for all layers (owner and shared).
        err = cudaMemcpyAsync(dst_st.hot_k, src_st.hot_k, hot_bytes, cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_hot_k)");
        err = cudaMemcpyAsync(dst_st.hot_v, src_st.hot_v, hot_bytes, cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_hot_v)");
        if (cfg_.enable_mask && dst_st.attn_mask_f16 != nullptr && src_st.attn_mask_f16 != nullptr) {
            err = cudaMemcpyAsync(dst_st.attn_mask_f16, src_st.attn_mask_f16, mask_bytes, cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_mask)");
        }
        if (cfg_.n_relative_extent > 0 && dst_st.hot_rel_pos != nullptr && src_st.hot_rel_pos != nullptr) {
            err = cudaMemcpyAsync(dst_st.hot_rel_pos, src_st.hot_rel_pos, rel_pos_bytes, cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_rel_pos)");
        }
        err = cudaMemcpyAsync(dst_st.gpu_to_cpu, src_st.gpu_to_cpu, static_cast<size_t>(H_kv * W) * sizeof(int32_t), cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_gpu_to_cpu)");
        err = cudaMemcpyAsync(dst_st.cpu_to_gpu, src_st.cpu_to_gpu, static_cast<size_t>(H_kv * M) * sizeof(int32_t), cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_cpu_to_gpu)");
        err = cudaMemcpyAsync(dst_st.last_selected_step, src_st.last_selected_step, static_cast<size_t>(H_kv * W) * sizeof(int64_t), cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_lrs)");
        err = cudaMemcpyAsync(dst_st.d_seq_len, src_st.d_seq_len, sizeof(int32_t), cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_d_seq_len)");
        err = cudaMemcpyAsync(dst_st.d_step, src_st.d_step, sizeof(int64_t), cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_d_step)");
        err = cudaMemcpyAsync(dst_st.admitted_counter, src_st.admitted_counter, sizeof(uint64_t), cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_admitted_counter)");

        dst_st.seq_len = src_st.seq_len;
        dst_st.flushed_blks = src_st.flushed_blks;
        dst_st.step = src_st.step;
        dst_st.retrieval_head_mask = src_st.retrieval_head_mask;
        dst_st.lookahead_pending = false;
        dst_st.device_state_dirty = false;
    }

    if (need_truncate) {
        st = truncate_all(max_copy_len, main_stream);
        if (st != OasisGgmlStatus::OK) return st;
    } else {
        int32_t max_len = 0;
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            max_len = std::max(max_len, layers_[static_cast<size_t>(l)].seq_len);
        }
        max_device_seq_len_ = max_len;
        max_device_seq_len_valid_ = true;
        if (main_stream == nullptr) {
            err = cudaDeviceSynchronize();
            if (err != cudaSuccess) return set_cuda_error(err, "cudaDeviceSynchronize(copy_from_post)");
            mut_pending_ = false;
            mut_joined_stream_ = nullptr;
        }
    }
    return OasisGgmlStatus::OK;
}

// ============================================================================
// OasisGgmlMultiSlotPool Implementation
// ============================================================================

OasisGgmlMultiSlotPool::OasisGgmlMultiSlotPool() = default;

OasisGgmlMultiSlotPool::~OasisGgmlMultiSlotPool() {
    destroy();
}

OasisGgmlStatus OasisGgmlMultiSlotPool::set_cuda_error(int cuda_err, const char* context) {
    last_error_ = std::string(context) + ": " +
                  cudaGetErrorString(static_cast<cudaError_t>(cuda_err));
    return OasisGgmlStatus::CUDA_ERROR;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::validate_slot(int32_t slot_id) const {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (slot_id < 0 || slot_id >= n_slots_) return OasisGgmlStatus::OUT_OF_RANGE;
    return OasisGgmlStatus::OK;
}

size_t OasisGgmlMultiSlotPool::hot_slab_slice_bytes() const noexcept {
    return static_cast<size_t>(cfg_.hot_slab_bytes());
}

size_t OasisGgmlMultiSlotPool::mask_slice_bytes() const noexcept {
    if (!cfg_.enable_mask) return 0u;
    const size_t mask_heads = static_cast<size_t>(std::max<int32_t>(1, cfg_.mask_head_count()));
    const size_t mask_pad = static_cast<size_t>(std::max<int32_t>(1, cfg_.mask_n_q_pad));
    return mask_heads * mask_pad * static_cast<size_t>(cfg_.hot_kv_len()) * sizeof(uint16_t);
}

size_t OasisGgmlMultiSlotPool::rel_pos_slice_bytes() const noexcept {
    if (cfg_.n_relative_extent <= 0) return 0u;
    return static_cast<size_t>(cfg_.hot_kv_len()) * sizeof(int32_t);
}

OasisGgmlMemoryFootprint OasisGgmlMultiSlotPool::estimate_memory_footprint(
    const OasisGgmlConfig& cfg,
    int32_t n_slots
) noexcept {
    const size_t ns = static_cast<size_t>(std::max<int32_t>(1, n_slots));
    OasisGgmlMemoryFootprint fp = OasisGgmlPool::estimate_memory_footprint(cfg);
    fp.gpu_hot_kv_bytes *= ns;
    fp.gpu_index_bytes *= ns;
    fp.gpu_metadata_bytes *= ns;
    if (ns > 1u) {
        // Account for the lazily allocated 1-layer decode gather scratch (used for non-contiguous slot batches)
        const size_t hot_slice = static_cast<size_t>(std::max<int64_t>(0, cfg.hot_slab_bytes()));
        const size_t mask_heads = static_cast<size_t>(std::max<int32_t>(1, cfg.mask_head_count()));
        const size_t mask_pad = static_cast<size_t>(std::max<int32_t>(1, cfg.mask_n_q_pad));
        const size_t hot_len = static_cast<size_t>(std::max<int32_t>(0, cfg.hot_kv_len()));
        const size_t mask_slice = cfg.enable_mask ? (mask_heads * mask_pad * hot_len * sizeof(uint16_t)) : 0u;
        const size_t rel_slice = (cfg.n_relative_extent > 0) ? (hot_len * sizeof(int32_t)) : 0u;
        fp.gpu_metadata_bytes += ns * (2u * hot_slice + mask_slice + rel_slice);
    }
    fp.gpu_total_bytes = fp.gpu_hot_kv_bytes + fp.gpu_index_bytes + fp.gpu_metadata_bytes;
    fp.host_pinned_kv_bytes *= ns;
    return fp;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::init(const OasisGgmlConfig& cfg, int32_t n_slots) {
    destroy();
    last_error_.clear();

    if (n_slots < 1 || n_slots > kMaxSlots) {
        last_error_ = "OasisGgmlMultiSlotPool::init: n_slots must be in [1, 256]";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (!validate_config(cfg, last_error_)) {
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (!cfg.external_hot_k.empty() || !cfg.external_hot_v.empty() ||
        !cfg.external_attn_mask_f16.empty() || !cfg.external_hot_rel_pos.empty()) {
        last_error_ = "OasisGgmlMultiSlotPool::init: external_hot_* must be empty";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    cfg_ = cfg;
    if (cfg_.rope_dim < 0) {
        cfg_.rope_dim = cfg_.head_dim;
    }
    n_slots_ = n_slots;
    slots_.resize(static_cast<size_t>(n_slots_));
    layer_has_aliases_.assign(static_cast<size_t>(cfg_.n_full_layers), false);
    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        const int32_t src = cfg_.kv_source_layer(l);
        if (src != l && src >= 0 && src < cfg_.n_full_layers) {
            layer_has_aliases_[static_cast<size_t>(src)] = true;
        }
    }

    if (n_slots_ == 1) {
        auto p0 = std::make_unique<OasisGgmlPool>();
        const OasisGgmlStatus st = p0->init(cfg_);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = p0->last_error();
            destroy();
            return st;
        }
        slots_[0] = std::move(p0);
        initialized_ = true;
        return OasisGgmlStatus::OK;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(MultiSlotPool::init)");

    const int32_t L = cfg_.n_full_layers;
    const size_t ns = static_cast<size_t>(n_slots_);
    const size_t kv_slice = hot_slab_slice_bytes();
    const size_t mask_slice = mask_slice_bytes();
    const size_t rel_slice = rel_pos_slice_bytes();

    stacked_hot_k_.assign(static_cast<size_t>(L), nullptr);
    stacked_hot_v_.assign(static_cast<size_t>(L), nullptr);
    if (cfg_.enable_mask) {
        stacked_mask_.assign(static_cast<size_t>(L), nullptr);
    }
    if (cfg_.n_relative_extent > 0) {
        stacked_rel_pos_.assign(static_cast<size_t>(L), nullptr);
    }

    auto alloc_zero = [&](void** ptr, size_t bytes, const char* name) -> bool {
        cudaError_t e = cudaMalloc(ptr, bytes);
        if (e != cudaSuccess) {
            set_cuda_error(e, name);
            return false;
        }
        e = cudaMemset(*ptr, 0, bytes);
        if (e != cudaSuccess) {
            set_cuda_error(e, name);
            return false;
        }
        return true;
    };

    for (int32_t l = 0; l < L; ++l) {
        const size_t idx = static_cast<size_t>(l);
        if (!alloc_zero(&stacked_hot_k_[idx], ns * kv_slice, "cudaMalloc(stacked_hot_k)") ||
            !alloc_zero(&stacked_hot_v_[idx], ns * kv_slice, "cudaMalloc(stacked_hot_v)") ||
            (cfg_.enable_mask && !alloc_zero(&stacked_mask_[idx], ns * mask_slice, "cudaMalloc(stacked_mask)")) ||
            (cfg_.n_relative_extent > 0 && !alloc_zero(reinterpret_cast<void**>(&stacked_rel_pos_[idx]), ns * rel_slice, "cudaMalloc(stacked_rel_pos)"))) {
            destroy();
            return OasisGgmlStatus::CUDA_ERROR;
        }
    }

    // Initialize slot 0 eagerly so UVA detection and config sanity happen up front.
    initialized_ = true;
    const OasisGgmlStatus st0 = ensure_slot(0);
    if (st0 != OasisGgmlStatus::OK) {
        destroy();
        return st0;
    }
    return OasisGgmlStatus::OK;
}

void OasisGgmlMultiSlotPool::destroy() {
    // Destroy child pools FIRST while stacked buffers are still valid (children do not free them).
    for (auto& sp : slots_) {
        if (sp) {
            sp->destroy();
            sp.reset();
        }
    }
    slots_.clear();

    if (!stacked_hot_k_.empty() || !stacked_hot_v_.empty() || !stacked_mask_.empty() ||
        !stacked_rel_pos_.empty() || decode_gather_k_ != nullptr || decode_gather_v_ != nullptr ||
        decode_gather_mask_ != nullptr || decode_gather_rel_pos_ != nullptr ||
        verify_k_ != nullptr || verify_v_ != nullptr || verify_mask_ != nullptr ||
        verify_rel_pos_ != nullptr || !verify_owner_k_.empty() || !verify_owner_v_.empty()) {
        ScopedCudaDevice dev_guard(cfg_.device_id);
        for (void* p : stacked_hot_k_) { if (p) (void) cudaFree(p); }
        for (void* p : stacked_hot_v_) { if (p) (void) cudaFree(p); }
        for (void* p : stacked_mask_) { if (p) (void) cudaFree(p); }
        for (int32_t* p : stacked_rel_pos_) { if (p) (void) cudaFree(p); }
        if (decode_gather_k_) (void) cudaFree(decode_gather_k_);
        if (decode_gather_v_) (void) cudaFree(decode_gather_v_);
        if (decode_gather_mask_) (void) cudaFree(decode_gather_mask_);
        if (decode_gather_rel_pos_) (void) cudaFree(decode_gather_rel_pos_);
        if (verify_k_) (void) cudaFree(verify_k_);
        if (verify_v_) (void) cudaFree(verify_v_);
        if (verify_mask_) (void) cudaFree(verify_mask_);
        if (verify_rel_pos_) (void) cudaFree(verify_rel_pos_);
        for (void* p : verify_owner_k_) { if (p) (void) cudaFree(p); }
        for (void* p : verify_owner_v_) { if (p) (void) cudaFree(p); }
    }
    stacked_hot_k_.clear();
    stacked_hot_v_.clear();
    stacked_mask_.clear();
    stacked_rel_pos_.clear();
    decode_gather_k_ = nullptr;
    decode_gather_v_ = nullptr;
    decode_gather_mask_ = nullptr;
    decode_gather_rel_pos_ = nullptr;
    verify_k_ = nullptr;
    verify_v_ = nullptr;
    verify_mask_ = nullptr;
    verify_rel_pos_ = nullptr;
    verify_kv_bytes_ = 0;
    verify_mask_bytes_ = 0;
    verify_rel_pos_bytes_ = 0;
    verify_cap_kv_len_ = 0;
    verify_cap_k_ = 0;
    verify_cap_slots_ = 0;
    verify_owner_k_.clear();
    verify_owner_v_.clear();
    layer_has_aliases_.clear();
    n_slots_ = 0;
    initialized_ = false;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::ensure_slot(int32_t slot_id) {
    const OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (slots_[static_cast<size_t>(slot_id)] != nullptr) {
        return OasisGgmlStatus::OK;
    }

    OasisGgmlConfig scfg = cfg_;
    const int32_t L = cfg_.n_full_layers;
    const size_t s_idx = static_cast<size_t>(slot_id);
    const size_t kv_slice = hot_slab_slice_bytes();
    const size_t mask_slice = mask_slice_bytes();
    const size_t rel_slice = rel_pos_slice_bytes();

    scfg.external_hot_k.resize(static_cast<size_t>(L));
    scfg.external_hot_v.resize(static_cast<size_t>(L));
    if (cfg_.enable_mask) {
        scfg.external_attn_mask_f16.resize(static_cast<size_t>(L));
    }
    if (cfg_.n_relative_extent > 0) {
        scfg.external_hot_rel_pos.resize(static_cast<size_t>(L));
    }
    for (int32_t l = 0; l < L; ++l) {
        const size_t li = static_cast<size_t>(l);
        scfg.external_hot_k[li] = static_cast<uint8_t*>(stacked_hot_k_[li]) + s_idx * kv_slice;
        scfg.external_hot_v[li] = static_cast<uint8_t*>(stacked_hot_v_[li]) + s_idx * kv_slice;
        if (cfg_.enable_mask) {
            scfg.external_attn_mask_f16[li] = static_cast<uint8_t*>(stacked_mask_[li]) + s_idx * mask_slice;
        }
        if (cfg_.n_relative_extent > 0) {
            scfg.external_hot_rel_pos[li] = reinterpret_cast<int32_t*>(
                reinterpret_cast<uint8_t*>(stacked_rel_pos_[li]) + s_idx * rel_slice);
        }
    }

    auto sp = std::make_unique<OasisGgmlPool>();
    const OasisGgmlStatus st = sp->init(scfg);
    if (st != OasisGgmlStatus::OK) {
        last_error_ = "ensure_slot(" + std::to_string(slot_id) + "): " + sp->last_error();
        return st;
    }
    slots_[s_idx] = std::move(sp);
    return OasisGgmlStatus::OK;
}

bool OasisGgmlMultiSlotPool::is_slot_allocated(int32_t slot_id) const noexcept {
    return initialized_ && slot_id >= 0 && slot_id < n_slots_ && slots_[static_cast<size_t>(slot_id)] != nullptr;
}

int32_t OasisGgmlMultiSlotPool::allocated_slot_count() const noexcept {
    int32_t cnt = 0;
    for (const auto& sp : slots_) {
        if (sp != nullptr) ++cnt;
    }
    return cnt;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::reset_all(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    for (int32_t s = 0; s < n_slots_; ++s) {
        if (slots_[static_cast<size_t>(s)] != nullptr) {
            const OasisGgmlStatus st = slots_[static_cast<size_t>(s)]->reset_all(main_stream);
            if (st != OasisGgmlStatus::OK) {
                last_error_ = slots_[static_cast<size_t>(s)]->last_error();
                return st;
            }
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::reset_slot(int32_t slot_id, cudaStream_t main_stream) {
    const OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    if (!sp) return OasisGgmlStatus::OK;
    const OasisGgmlStatus st = sp->reset_all(main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::truncate_slot(
    int32_t slot_id,
    int32_t new_seq_len,
    cudaStream_t main_stream
) {
    const OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    if (!sp) return OasisGgmlStatus::OK;
    const OasisGgmlStatus st = sp->truncate_all(new_seq_len, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::truncate_slot_fast_async(
    int32_t slot_id,
    int32_t new_seq_len,
    int32_t expected_old_seq_len
) {
    const OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    if (!sp) return OasisGgmlStatus::OK;
    const OasisGgmlStatus st = sp->truncate_fast_async(new_seq_len, expected_old_seq_len);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::copy_slot(
    int32_t src_slot,
    int32_t dst_slot,
    int32_t max_copy_len,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_slot(src_slot);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = validate_slot(dst_slot);
    if (vs != OasisGgmlStatus::OK) return vs;

    if (src_slot == dst_slot) {
        if (max_copy_len >= 0 && slots_[static_cast<size_t>(src_slot)] != nullptr) {
            return truncate_slot(src_slot, max_copy_len, main_stream);
        }
        return OasisGgmlStatus::OK;
    }

    auto* src = slots_[static_cast<size_t>(src_slot)].get();
    if (!src || max_copy_len == 0) {
        return reset_slot(dst_slot, main_stream);
    }

    const OasisGgmlStatus es = ensure_slot(dst_slot);
    if (es != OasisGgmlStatus::OK) return es;

    auto* dst = slots_[static_cast<size_t>(dst_slot)].get();
    const OasisGgmlStatus st = dst->copy_from(*src, max_copy_len, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = dst->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::export_slot_state_size(
    int32_t slot_id,
    size_t* out_size,
    cudaStream_t main_stream
) {
    const OasisGgmlStatus es = ensure_slot(slot_id);
    if (es != OasisGgmlStatus::OK) return es;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    const OasisGgmlStatus st = sp->export_state_size(out_size, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::export_slot_state_into(
    int32_t slot_id,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written,
    cudaStream_t main_stream
) {
    const OasisGgmlStatus es = ensure_slot(slot_id);
    if (es != OasisGgmlStatus::OK) return es;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    const OasisGgmlStatus st = sp->export_state_into(out_buf, out_cap, out_written, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::export_slot_state(
    int32_t slot_id,
    std::vector<uint8_t>& out_bytes,
    cudaStream_t main_stream
) {
    const OasisGgmlStatus es = ensure_slot(slot_id);
    if (es != OasisGgmlStatus::OK) return es;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    const OasisGgmlStatus st = sp->export_state(out_bytes, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::import_slot_state(
    int32_t slot_id,
    const uint8_t* data,
    size_t size,
    cudaStream_t main_stream
) {
    const OasisGgmlStatus es = ensure_slot(slot_id);
    if (es != OasisGgmlStatus::OK) return es;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    const OasisGgmlStatus st = sp->import_state(data, size, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::ensure_prefill_scratch(
    int32_t min_tokens,
    void** out_k,
    void** out_v,
    int32_t* out_cap_tokens
) {
    if (!initialized_ || !slots_[0]) return OasisGgmlStatus::NOT_INITIALIZED;
    const OasisGgmlStatus st = slots_[0]->ensure_prefill_scratch(min_tokens, out_k, out_v, out_cap_tokens);
    if (st != OasisGgmlStatus::OK) last_error_ = slots_[0]->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::ensure_prefill_mask(
    size_t min_bytes,
    void** out_mask,
    size_t* out_cap_bytes
) {
    if (!initialized_ || !slots_[0]) return OasisGgmlStatus::NOT_INITIALIZED;
    const OasisGgmlStatus st = slots_[0]->ensure_prefill_mask(min_bytes, out_mask, out_cap_bytes);
    if (st != OasisGgmlStatus::OK) last_error_ = slots_[0]->last_error();
    return st;
}

bool OasisGgmlMultiSlotPool::release_prefill_scratch(cudaStream_t stream) {
    if (!initialized_ || slots_.empty() || !slots_[0]) {
        return true;
    }
    const bool ok = slots_[0]->release_prefill_scratch(stream);
    if (!ok) {
        last_error_ = slots_[0]->last_error();
    }
    return ok;
}

bool OasisGgmlMultiSlotPool::has_prefill_scratch() const noexcept {
    return initialized_ && slots_[0] && slots_[0]->has_prefill_scratch();
}

OasisGgmlStatus OasisGgmlMultiSlotPool::ensure_decode_gather(
    void** out_k,
    void** out_v,
    void** out_mask,
    int32_t** out_rel_pos,
    size_t* out_kv_bytes,
    size_t* out_mask_bytes,
    size_t* out_rel_pos_bytes
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    const size_t ns = static_cast<size_t>(n_slots_);
    const size_t kv_bytes = ns * hot_slab_slice_bytes();
    const size_t mask_bytes = ns * mask_slice_bytes();
    const size_t rel_bytes = ns * rel_pos_slice_bytes();

    if (decode_gather_k_ == nullptr) {
        ScopedCudaDevice dev_guard(cfg_.device_id);
        if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(ensure_decode_gather)");

        auto alloc_g = [&](void** ptr, size_t bytes, const char* name) -> bool {
            cudaError_t e = cudaMalloc(ptr, bytes);
            if (e != cudaSuccess) {
                set_cuda_error(e, name);
                return false;
            }
            return true;
        };
        if (!alloc_g(&decode_gather_k_, kv_bytes, "cudaMalloc(decode_gather_k)") ||
            !alloc_g(&decode_gather_v_, kv_bytes, "cudaMalloc(decode_gather_v)") ||
            (cfg_.enable_mask && !alloc_g(&decode_gather_mask_, mask_bytes, "cudaMalloc(decode_gather_mask)")) ||
            (cfg_.n_relative_extent > 0 && !alloc_g(reinterpret_cast<void**>(&decode_gather_rel_pos_), rel_bytes, "cudaMalloc(decode_gather_rel_pos)"))) {
            if (decode_gather_k_) { (void) cudaFree(decode_gather_k_); decode_gather_k_ = nullptr; }
            if (decode_gather_v_) { (void) cudaFree(decode_gather_v_); decode_gather_v_ = nullptr; }
            if (decode_gather_mask_) { (void) cudaFree(decode_gather_mask_); decode_gather_mask_ = nullptr; }
            if (decode_gather_rel_pos_) { (void) cudaFree(decode_gather_rel_pos_); decode_gather_rel_pos_ = nullptr; }
            return OasisGgmlStatus::CUDA_ERROR;
        }
    }

    if (out_k) *out_k = decode_gather_k_;
    if (out_v) *out_v = decode_gather_v_;
    if (out_mask) *out_mask = decode_gather_mask_;
    if (out_rel_pos) *out_rel_pos = decode_gather_rel_pos_;
    if (out_kv_bytes) *out_kv_bytes = kv_bytes;
    if (out_mask_bytes) *out_mask_bytes = mask_bytes;
    if (out_rel_pos_bytes) *out_rel_pos_bytes = rel_bytes;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::prefill_materialize_slot_f32(
    int32_t slot_id,
    int32_t layer,
    const float* k_cur_dev,
    const float* v_cur_dev,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t total_kv_len,
    OasisGgmlLayout input_layout,
    void* dst_k_dev,
    void* dst_v_dev,
    cudaStream_t main_stream
) {
    const OasisGgmlStatus es = ensure_slot(slot_id);
    if (es != OasisGgmlStatus::OK) return es;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    const OasisGgmlStatus st = sp->prefill_materialize_layer_f32(
        layer, k_cur_dev, v_cur_dev, start_pos, n_tokens, total_kv_len,
        input_layout, dst_k_dev, dst_v_dev, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::append_prefill_chunk_slot_f32(
    int32_t slot_id,
    int32_t layer,
    const float* k_dev,
    const float* v_dev,
    int32_t start_pos,
    int32_t n_tokens,
    OasisGgmlLayout input_layout,
    cudaStream_t main_stream
) {
    const OasisGgmlStatus es = ensure_slot(slot_id);
    if (es != OasisGgmlStatus::OK) return es;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    const OasisGgmlStatus st = sp->append_prefill_chunk_f32(
        layer, k_dev, v_dev, start_pos, n_tokens, input_layout, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::submit_lookahead_slot_f32(
    int32_t slot_id,
    int32_t layer,
    const float* q_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    const OasisGgmlStatus es = ensure_slot(slot_id);
    if (es != OasisGgmlStatus::OK) return es;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    const OasisGgmlStatus st = sp->submit_lookahead_f32(layer, q_dev, main_stream, cap_override);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::decode_append_batch_f32(
    int32_t layer,
    const int32_t* slot_ids,
    const int32_t* positions,
    int32_t n_tokens,
    const float* k_cur_dev,
    const float* v_cur_dev,
    void* gather_k,
    void* gather_v,
    void* gather_mask,
    int32_t* gather_rel_pos,
    cudaStream_t main_stream
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (!slot_ids || !positions || n_tokens < 1 || n_tokens > n_slots_) {
        last_error_ = "decode_append_batch_f32: invalid slot_ids, positions, or n_tokens";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    bool seen[kMaxSlots] = {};
    for (int32_t b = 0; b < n_tokens; ++b) {
        const int32_t s = slot_ids[b];
        if (s < 0 || s >= n_slots_) {
            last_error_ = "decode_append_batch_f32: slot_id out of range";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
        if (seen[s]) {
            last_error_ = "decode_append_batch_f32: duplicate slot_id in decode batch";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
        seen[s] = true;
    }

    // deliberate: do NOT release prefill scratch here; under -np > 1 interleaved prefill/decode
    // (or CUDA graph capture), callers cache non-owning scratch wrappers until explicit pool
    // reset/truncate/copy/import/destroy or release_prefill_scratch().

    const int64_t kv_tok_stride = static_cast<int64_t>(cfg_.n_head_kv) * cfg_.head_dim;
    for (int32_t b = 0; b < n_tokens; ++b) {
        const int32_t s = slot_ids[b];
        const OasisGgmlStatus es = ensure_slot(s);
        if (es != OasisGgmlStatus::OK) return es;

        auto* sp = slots_[static_cast<size_t>(s)].get();
        OasisGgmlStatus st = sp->wait_layer_ready(layer, main_stream);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
        const float* k_b = (k_cur_dev != nullptr) ? (k_cur_dev + static_cast<int64_t>(b) * kv_tok_stride) : nullptr;
        const float* v_b = (v_cur_dev != nullptr) ? (v_cur_dev + static_cast<int64_t>(b) * kv_tok_stride) : nullptr;
        st = sp->append_decode_token_f32(layer, k_b, v_b, positions[b], main_stream);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
    }

    if (gather_k != nullptr) {
        if (gather_v == nullptr ||
            (cfg_.enable_mask && gather_mask == nullptr) ||
            (cfg_.n_relative_extent > 0 && gather_rel_pos == nullptr)) {
            last_error_ = "decode_append_batch_f32: incomplete gather output pointers";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
        ScopedCudaDevice dev_guard(cfg_.device_id);
        if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(decode_gather)");

        const size_t kv_slice = hot_slab_slice_bytes();
        const size_t mask_slice = mask_slice_bytes();
        const size_t rel_slice = rel_pos_slice_bytes();
        const size_t li = static_cast<size_t>(layer);
        const void* base_k = (n_slots_ == 1) ? slots_[0]->layer_state(layer).hot_k : stacked_hot_k_[li];
        const void* base_v = (n_slots_ == 1) ? slots_[0]->layer_state(layer).hot_v : stacked_hot_v_[li];
        const void* base_m = (n_slots_ == 1) ? slots_[0]->layer_state(layer).attn_mask_f16
                                             : (cfg_.enable_mask ? stacked_mask_[li] : nullptr);
        const void* base_r = (n_slots_ == 1) ? static_cast<const void*>(slots_[0]->layer_state(layer).hot_rel_pos)
                                             : (cfg_.n_relative_extent > 0 ? static_cast<const void*>(stacked_rel_pos_[li]) : nullptr);

        for (int32_t b = 0; b < n_tokens; ++b) {
            const size_t s_idx = static_cast<size_t>(slot_ids[b]);
            const size_t b_idx = static_cast<size_t>(b);
            cudaError_t err = cudaMemcpyAsync(
                static_cast<uint8_t*>(gather_k) + b_idx * kv_slice,
                static_cast<const uint8_t*>(base_k) + s_idx * kv_slice,
                kv_slice, cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_k)");
            err = cudaMemcpyAsync(
                static_cast<uint8_t*>(gather_v) + b_idx * kv_slice,
                static_cast<const uint8_t*>(base_v) + s_idx * kv_slice,
                kv_slice, cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_v)");
            if (cfg_.enable_mask) {
                err = cudaMemcpyAsync(
                    static_cast<uint8_t*>(gather_mask) + b_idx * mask_slice,
                    static_cast<const uint8_t*>(base_m) + s_idx * mask_slice,
                    mask_slice, cudaMemcpyDeviceToDevice, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_mask)");
            }
            if (cfg_.n_relative_extent > 0) {
                err = cudaMemcpyAsync(
                    reinterpret_cast<uint8_t*>(gather_rel_pos) + b_idx * rel_slice,
                    static_cast<const uint8_t*>(base_r) + s_idx * rel_slice,
                    rel_slice, cudaMemcpyDeviceToDevice, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_rel_pos)");
            }
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::decode_lookahead_batch_f32(
    int32_t layer,
    const int32_t* slot_ids,
    int32_t n_tokens,
    const float* q_cur_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (!slot_ids || !q_cur_dev || n_tokens < 1 || n_tokens > n_slots_) {
        last_error_ = "decode_lookahead_batch_f32: invalid arguments";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    const int64_t q_tok_stride = static_cast<int64_t>(cfg_.n_head_q) * cfg_.head_dim;
    for (int32_t b = 0; b < n_tokens; ++b) {
        const int32_t s = slot_ids[b];
        const OasisGgmlStatus vs = validate_slot(s);
        if (vs != OasisGgmlStatus::OK) return vs;
        auto* sp = slots_[static_cast<size_t>(s)].get();
        if (!sp) return OasisGgmlStatus::NOT_INITIALIZED;
        const float* q_b = q_cur_dev + static_cast<int64_t>(b) * q_tok_stride;
        const OasisGgmlStatus st = sp->submit_lookahead_f32(layer, q_b, main_stream, cap_override);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
    }
    return OasisGgmlStatus::OK;
}

namespace {

// Assemble one slot's sparse verify K/V slice [D, N_kv, H_kv] from:
//   - [0 .. W_toks)           : hot_k / hot_v (already HND [D, W_toks, H_kv], dtype F)
//   - [W_toks .. W_toks + K)  : cast from k_cur / v_cur (NHD [D, H_kv, K], F32) OR copy from owner_cur_k/v ([D, K, H_kv], F)
//   - [W_toks + K .. N_kv)    : 0
// When `stash_owner` is true, also saves the cast [W_toks .. W_toks + K) slice into owner_cur_k/v for shared-KV alias layers.
// Grid: (N_kv, H_kv), Block: (min(256, D))
template <typename F>
__global__ void oasis_verify_assemble_kv_kernel(
    const F* __restrict__ hot_k,
    const F* __restrict__ hot_v,
    const float* __restrict__ k_cur_f32,
    const float* __restrict__ v_cur_f32,
    F* __restrict__ owner_cur_k,
    F* __restrict__ owner_cur_v,
    F* __restrict__ dst_k,
    F* __restrict__ dst_v,
    int32_t D,
    int32_t H_kv,
    int32_t W_toks,
    int32_t K,
    int32_t N_kv,
    int32_t stash_owner
) {
    const int32_t j = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (j >= N_kv || h >= H_kv) return;

    const int64_t dst_off = (static_cast<int64_t>(h) * N_kv + j) * D;
    if (j < W_toks) {
        const int64_t hot_off = (static_cast<int64_t>(h) * W_toks + j) * D;
        for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D; d += static_cast<int32_t>(blockDim.x)) {
            dst_k[dst_off + d] = hot_k[hot_off + d];
            dst_v[dst_off + d] = hot_v[hot_off + d];
        }
    } else if (j < W_toks + K) {
        const int32_t t = j - W_toks;
        // GGML_NHD layout [D, H_kv, K]: token t, head h, dim d (matches k_cur and shared commit)
        const int64_t cur_off = (static_cast<int64_t>(t) * H_kv + h) * D;
        if (k_cur_f32 != nullptr) {
            for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D; d += static_cast<int32_t>(blockDim.x)) {
                const F kv_k = from_f32<F>(k_cur_f32[cur_off + d]);
                const F kv_v = from_f32<F>(v_cur_f32[cur_off + d]);
                dst_k[dst_off + d] = kv_k;
                dst_v[dst_off + d] = kv_v;
                if (stash_owner) {
                    owner_cur_k[cur_off + d] = kv_k;
                    owner_cur_v[cur_off + d] = kv_v;
                }
            }
        } else {
            // Shared-KV alias layer: copy owner's staged K/V slice
            for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D; d += static_cast<int32_t>(blockDim.x)) {
                dst_k[dst_off + d] = owner_cur_k[cur_off + d];
                dst_v[dst_off + d] = owner_cur_v[cur_off + d];
            }
        }
    } else {
        const F zero_val = from_f32<F>(0.0f);
        for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D; d += static_cast<int32_t>(blockDim.x)) {
            dst_k[dst_off + d] = zero_val;
            dst_v[dst_off + d] = zero_val;
        }
    }
}

// Build one slot's sparse verify mask [N_kv, K, mask_heads] (F16) and optional rel_pos [N_kv, K] (I32).
// Grid: (K, mask_heads), Block: (256)
__global__ void oasis_verify_mask_relpos_kernel(
    const __half* __restrict__ hot_mask,    // [W_toks, mask_n_q_pad, mask_heads]
    const int32_t* __restrict__ hot_rel,    // [W_toks] or nullptr
    __half* __restrict__ dst_mask,          // [N_kv, K, mask_heads]
    int32_t* __restrict__ dst_rel,          // [N_kv, K] or nullptr
    int32_t W_toks,
    int32_t mask_n_q_pad,
    int32_t mask_heads,
    int32_t K,
    int32_t N_kv,
    int32_t causal,
    int32_t n_rel_extent
) {
    const int32_t t  = static_cast<int32_t>(blockIdx.x);
    const int32_t hm = static_cast<int32_t>(blockIdx.y);
    if (t >= K || hm >= mask_heads) return;

    const __half* hot_row = (hot_mask != nullptr) ? (hot_mask + static_cast<int64_t>(hm) * mask_n_q_pad * W_toks) : nullptr;
    __half* dst_row = dst_mask + (static_cast<int64_t>(hm) * K + t) * N_kv;
    int32_t* rel_row = (dst_rel != nullptr && hm == 0) ? (dst_rel + static_cast<int64_t>(t) * N_kv) : nullptr;

    const __half h_zero = __float2half(0.0f);
    const __half h_ninf = __float2half(-INFINITY);

    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < N_kv; j += static_cast<int32_t>(blockDim.x)) {
        if (j < W_toks) {
            dst_row[j] = (hot_row != nullptr) ? hot_row[j] : h_zero;
            if (rel_row != nullptr) {
                const int32_t d_prev = hot_rel[j];
                const int32_t dist = (d_prev < n_rel_extent) ? (d_prev + t + 1) : n_rel_extent;
                rel_row[j] = (dist >= 0 && dist < n_rel_extent) ? dist : n_rel_extent;
            }
        } else if (j < W_toks + K) {
            const int32_t s = j - W_toks;
            const bool valid = (!causal || s <= t);
            dst_row[j] = valid ? h_zero : h_ninf;
            if (rel_row != nullptr) {
                const int32_t dist = t - s;
                rel_row[j] = (dist >= 0 && dist < n_rel_extent) ? dist : n_rel_extent;
            }
        } else {
            dst_row[j] = h_ninf;
            if (rel_row != nullptr) {
                rel_row[j] = n_rel_extent;
            }
        }
    }
}

}  // namespace

OasisGgmlStatus OasisGgmlMultiSlotPool::ensure_verify_scratch(
    int32_t n_batch_slots,
    int32_t verify_tokens_per_seq,
    void** out_k,
    void** out_v,
    void** out_mask,
    int32_t** out_rel_pos,
    size_t* out_kv_bytes,
    size_t* out_mask_bytes,
    size_t* out_rel_pos_bytes,
    int32_t* out_kv_len
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (verify_tokens_per_seq < 1 || verify_tokens_per_seq > kMaxVerifyTokens ||
        n_batch_slots < 1 || n_batch_slots > n_slots_) {
        last_error_ = "ensure_verify_scratch: invalid verify_tokens_per_seq or n_batch_slots";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    const int32_t W_toks = cfg_.hot_kv_len();
    const int32_t req_kv_len = ((W_toks + verify_tokens_per_seq + 255) / 256) * 256;
    const size_t mask_heads = static_cast<size_t>(std::max<int32_t>(1, cfg_.mask_head_count()));

    const bool need_alloc =
        (verify_k_ == nullptr) ||
        (req_kv_len > verify_cap_kv_len_) ||
        (verify_tokens_per_seq > verify_cap_k_) ||
        (n_batch_slots > verify_cap_slots_);

    if (need_alloc) {
        const int32_t new_kv_len = std::max(req_kv_len, verify_cap_kv_len_);
        const int32_t new_k      = std::max(verify_tokens_per_seq, verify_cap_k_);
        const int32_t new_slots  = std::max(n_batch_slots, verify_cap_slots_);

        const size_t kv_bytes = static_cast<size_t>(new_slots) *
                                static_cast<size_t>(cfg_.n_head_kv) *
                                static_cast<size_t>(new_kv_len) *
                                static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t);
        const size_t mask_bytes = static_cast<size_t>(new_slots) * mask_heads * static_cast<size_t>(new_k) *
                                  static_cast<size_t>(new_kv_len) * sizeof(uint16_t);
        const size_t rel_bytes = (cfg_.n_relative_extent > 0)
            ? (static_cast<size_t>(new_slots) * static_cast<size_t>(new_k) *
               static_cast<size_t>(new_kv_len) * sizeof(int32_t))
            : 0u;

        ScopedCudaDevice dev_guard(cfg_.device_id);
        if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(ensure_verify_scratch)");

        // Sync before freeing any prior verify scratch to avoid UAF on in-flight work.
        if (verify_k_ != nullptr) {
            cudaError_t sync_err = cudaDeviceSynchronize();
            if (sync_err != cudaSuccess) return set_cuda_error(sync_err, "cudaDeviceSynchronize(grow_verify_scratch)");
            release_verify_scratch(nullptr);
        }

        auto fail_cleanup = [&](cudaError_t err, const char* ctx) -> OasisGgmlStatus {
            release_verify_scratch(nullptr);
            return set_cuda_error(err, ctx);
        };

        cudaError_t err = cudaMalloc(&verify_k_, kv_bytes);
        if (err != cudaSuccess) return fail_cleanup(err, "cudaMalloc(verify_k)");
        err = cudaMalloc(&verify_v_, kv_bytes);
        if (err != cudaSuccess) return fail_cleanup(err, "cudaMalloc(verify_v)");
        if (mask_bytes > 0u) {
            err = cudaMalloc(&verify_mask_, mask_bytes);
            if (err != cudaSuccess) return fail_cleanup(err, "cudaMalloc(verify_mask)");
        }
        if (rel_bytes > 0u) {
            err = cudaMalloc(&verify_rel_pos_, rel_bytes);
            if (err != cudaSuccess) return fail_cleanup(err, "cudaMalloc(verify_rel_pos)");
        }

        // Allocate tiny K-token owner staging buffers only for owner layers that have shared-KV aliases.
        verify_owner_k_.assign(static_cast<size_t>(cfg_.n_full_layers), nullptr);
        verify_owner_v_.assign(static_cast<size_t>(cfg_.n_full_layers), nullptr);
        const size_t owner_bytes = static_cast<size_t>(new_slots) *
                                   static_cast<size_t>(cfg_.n_head_kv) *
                                   static_cast<size_t>(new_k) *
                                   static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t);
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            if (layer_has_aliases_[static_cast<size_t>(l)]) {
                err = cudaMalloc(&verify_owner_k_[static_cast<size_t>(l)], owner_bytes);
                if (err != cudaSuccess) return fail_cleanup(err, "cudaMalloc(verify_owner_k)");
                err = cudaMalloc(&verify_owner_v_[static_cast<size_t>(l)], owner_bytes);
                if (err != cudaSuccess) return fail_cleanup(err, "cudaMalloc(verify_owner_v)");
            }
        }

        verify_kv_bytes_      = kv_bytes;
        verify_mask_bytes_    = mask_bytes;
        verify_rel_pos_bytes_ = rel_bytes;
        verify_cap_kv_len_    = new_kv_len;
        verify_cap_k_         = new_k;
        verify_cap_slots_     = new_slots;
    }

    if (out_k) *out_k = verify_k_;
    if (out_v) *out_v = verify_v_;
    if (out_mask) *out_mask = verify_mask_;
    if (out_rel_pos) *out_rel_pos = verify_rel_pos_;
    if (out_kv_bytes) *out_kv_bytes = verify_kv_bytes_;
    if (out_mask_bytes) *out_mask_bytes = verify_mask_bytes_;
    if (out_rel_pos_bytes) *out_rel_pos_bytes = verify_rel_pos_bytes_;
    if (out_kv_len) *out_kv_len = verify_cap_kv_len_;
    return OasisGgmlStatus::OK;
}

void OasisGgmlMultiSlotPool::release_verify_scratch(cudaStream_t stream) {
    if (!verify_k_ && !verify_v_ && !verify_mask_ && !verify_rel_pos_ &&
        verify_owner_k_.empty() && verify_owner_v_.empty()) {
        return;
    }
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (stream != nullptr) {
        (void) cudaStreamSynchronize(stream);
    }
    if (verify_k_) (void) cudaFree(verify_k_);
    if (verify_v_) (void) cudaFree(verify_v_);
    if (verify_mask_) (void) cudaFree(verify_mask_);
    if (verify_rel_pos_) (void) cudaFree(verify_rel_pos_);
    for (void* p : verify_owner_k_) { if (p) (void) cudaFree(p); }
    for (void* p : verify_owner_v_) { if (p) (void) cudaFree(p); }
    verify_k_ = nullptr;
    verify_v_ = nullptr;
    verify_mask_ = nullptr;
    verify_rel_pos_ = nullptr;
    verify_kv_bytes_ = 0;
    verify_mask_bytes_ = 0;
    verify_rel_pos_bytes_ = 0;
    verify_cap_kv_len_ = 0;
    verify_cap_k_ = 0;
    verify_cap_slots_ = 0;
    verify_owner_k_.clear();
    verify_owner_v_.clear();
}

OasisGgmlStatus OasisGgmlMultiSlotPool::verify_prepare_batch_f32(
    int32_t layer,
    const int32_t* slot_ids,
    const int32_t* start_positions,
    int32_t n_batch_slots,
    int32_t verify_tokens_per_seq,
    int32_t total_kv_len,
    bool causal,
    const float* k_cur_dev,
    const float* v_cur_dev,
    void* dst_k_dev,
    void* dst_v_dev,
    void* dst_mask_dev,
    int32_t* dst_rel_pos_dev,
    cudaStream_t main_stream
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (!slot_ids || !start_positions || !dst_k_dev || !dst_v_dev || !dst_mask_dev ||
        n_batch_slots < 1 || n_batch_slots > n_slots_ ||
        verify_tokens_per_seq < 1 || verify_tokens_per_seq > kMaxVerifyTokens) {
        last_error_ = "verify_prepare_batch_f32: invalid arguments";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (cfg_.n_relative_extent > 0 && !dst_rel_pos_dev) {
        last_error_ = "verify_prepare_batch_f32: dst_rel_pos_dev is null";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const int32_t W_toks = cfg_.hot_kv_len();
    if (total_kv_len < W_toks + verify_tokens_per_seq) {
        last_error_ = "verify_prepare_batch_f32: total_kv_len too small";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const bool uses_internal_scratch =
        (verify_k_ != nullptr && dst_k_dev == verify_k_) ||
        (verify_v_ != nullptr && dst_v_dev == verify_v_) ||
        (verify_mask_ != nullptr && dst_mask_dev == verify_mask_) ||
        (verify_rel_pos_ != nullptr && dst_rel_pos_dev == verify_rel_pos_);
    if (uses_internal_scratch &&
        (n_batch_slots > verify_cap_slots_ ||
         verify_tokens_per_seq > verify_cap_k_ ||
         total_kv_len > verify_cap_kv_len_)) {
        last_error_ = "verify_prepare_batch_f32: internal verify scratch undersized for (n_batch_slots, K, total_kv_len)";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }
    const bool is_shared = cfg_.is_shared_layer(layer);
    const int32_t src_layer = cfg_.kv_source_layer(layer);
    if (!is_shared && (!k_cur_dev || !v_cur_dev)) {
        last_error_ = "verify_prepare_batch_f32: owning layer requires k_cur_dev and v_cur_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const bool stash_owner = (!is_shared && layer_has_aliases_[static_cast<size_t>(layer)]);
    if ((stash_owner || is_shared) &&
        (static_cast<size_t>(src_layer) >= verify_owner_k_.size() ||
         verify_owner_k_[static_cast<size_t>(src_layer)] == nullptr ||
         verify_owner_v_[static_cast<size_t>(src_layer)] == nullptr ||
         n_batch_slots > verify_cap_slots_ ||
         verify_tokens_per_seq > verify_cap_k_)) {
        last_error_ = "verify_prepare_batch_f32: missing or undersized verify_owner scratch for shared-KV layer";
        return OasisGgmlStatus::NOT_INITIALIZED;
    }

    bool seen[kMaxSlots] = {};
    for (int32_t b = 0; b < n_batch_slots; ++b) {
        const int32_t s = slot_ids[b];
        if (s < 0 || s >= n_slots_) {
            last_error_ = "verify_prepare_batch_f32: slot_id out of range";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
        if (seen[s]) {
            last_error_ = "verify_prepare_batch_f32: duplicate slot_id in verify batch";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
        seen[s] = true;
        if (start_positions[b] < 0 || start_positions[b] + verify_tokens_per_seq > cfg_.max_seq_len) {
            last_error_ = "verify_prepare_batch_f32: start_position + verify_tokens_per_seq out of range";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(verify_prepare)");

    const int32_t D = cfg_.head_dim;
    const int32_t H_kv = cfg_.n_head_kv;
    const int32_t mask_heads = std::max<int32_t>(1, cfg_.mask_head_count());
    const int32_t mask_pad = std::max<int32_t>(1, cfg_.mask_n_q_pad);
    const int64_t kv_tok_stride = static_cast<int64_t>(H_kv) * D;
    const size_t dst_kv_slot_elems = static_cast<size_t>(H_kv) * static_cast<size_t>(total_kv_len) * static_cast<size_t>(D);
    const size_t owner_slot_elems  = static_cast<size_t>(H_kv) * static_cast<size_t>(verify_tokens_per_seq) * static_cast<size_t>(D);
    const size_t dst_mask_slot_elems = static_cast<size_t>(mask_heads) * static_cast<size_t>(verify_tokens_per_seq) * static_cast<size_t>(total_kv_len);
    const size_t dst_rel_slot_elems  = static_cast<size_t>(verify_tokens_per_seq) * static_cast<size_t>(total_kv_len);

    const unsigned int kv_block = static_cast<unsigned int>(std::min<int32_t>(256, std::max<int32_t>(32, D)));
    const dim3 kv_grid(static_cast<unsigned int>(total_kv_len), static_cast<unsigned int>(H_kv));
    const dim3 mask_grid(static_cast<unsigned int>(verify_tokens_per_seq), static_cast<unsigned int>(mask_heads));

    for (int32_t b = 0; b < n_batch_slots; ++b) {
        const int32_t s = slot_ids[b];
        OasisGgmlStatus st = ensure_slot(s);
        if (st != OasisGgmlStatus::OK) return st;
        auto* sp = slots_[static_cast<size_t>(s)].get();

        // Wait for any pending background lookahead on this slot+layer AND refresh hot_mask/rel_pos
        // so newly prefetched sparse blocks are unmasked before copying into verify_mask.
        st = sp->wait_layer_ready(layer, main_stream);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
        st = sp->sync_layer_host_state_if_dirty(layer, main_stream);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
        const int32_t cur_seq_len = sp->layer_state(layer).seq_len;
        if (start_positions[b] != cur_seq_len) {
            last_error_ = "verify_prepare_batch_f32: start_pos (" + std::to_string(start_positions[b]) +
                          ") != slot seq_len (" + std::to_string(cur_seq_len) + ")";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
        // attn_mask_f16 and hot_rel_pos are already up to date from the prior append/lookahead/truncate
        // (and wait_layer_ready above joined any pending bg_stream refresh); no redundant refresh_mask needed.

        const auto& lst = sp->layer_state(layer);
        const float* k_b = is_shared ? nullptr : (k_cur_dev + static_cast<int64_t>(b) * verify_tokens_per_seq * kv_tok_stride);
        const float* v_b = is_shared ? nullptr : (v_cur_dev + static_cast<int64_t>(b) * verify_tokens_per_seq * kv_tok_stride);
        void* owner_k_b = (stash_owner || is_shared)
            ? static_cast<void*>(static_cast<uint16_t*>(verify_owner_k_[static_cast<size_t>(src_layer)]) + static_cast<size_t>(b) * owner_slot_elems)
            : nullptr;
        void* owner_v_b = (stash_owner || is_shared)
            ? static_cast<void*>(static_cast<uint16_t*>(verify_owner_v_[static_cast<size_t>(src_layer)]) + static_cast<size_t>(b) * owner_slot_elems)
            : nullptr;
        void* dst_k_b = static_cast<uint16_t*>(dst_k_dev) + static_cast<size_t>(b) * dst_kv_slot_elems;
        void* dst_v_b = static_cast<uint16_t*>(dst_v_dev) + static_cast<size_t>(b) * dst_kv_slot_elems;

        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            oasis_verify_assemble_kv_kernel<__half><<<kv_grid, kv_block, 0, main_stream>>>(
                static_cast<const __half*>(lst.hot_k),
                static_cast<const __half*>(lst.hot_v),
                k_b, v_b,
                static_cast<__half*>(owner_k_b),
                static_cast<__half*>(owner_v_b),
                static_cast<__half*>(dst_k_b),
                static_cast<__half*>(dst_v_b),
                D, H_kv, W_toks, verify_tokens_per_seq, total_kv_len,
                stash_owner ? 1 : 0);
        } else {
            oasis_verify_assemble_kv_kernel<oasis_bf16><<<kv_grid, kv_block, 0, main_stream>>>(
                static_cast<const oasis_bf16*>(lst.hot_k),
                static_cast<const oasis_bf16*>(lst.hot_v),
                k_b, v_b,
                static_cast<oasis_bf16*>(owner_k_b),
                static_cast<oasis_bf16*>(owner_v_b),
                static_cast<oasis_bf16*>(dst_k_b),
                static_cast<oasis_bf16*>(dst_v_b),
                D, H_kv, W_toks, verify_tokens_per_seq, total_kv_len,
                stash_owner ? 1 : 0);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "oasis_verify_assemble_kv_kernel");

        {
            __half* dst_m_b = static_cast<__half*>(dst_mask_dev) + static_cast<size_t>(b) * dst_mask_slot_elems;
            int32_t* dst_r_b = (cfg_.n_relative_extent > 0)
                ? (dst_rel_pos_dev + static_cast<size_t>(b) * dst_rel_slot_elems)
                : nullptr;
            oasis_verify_mask_relpos_kernel<<<mask_grid, 256, 0, main_stream>>>(
                cfg_.enable_mask ? static_cast<const __half*>(lst.attn_mask_f16) : nullptr,
                lst.hot_rel_pos,
                dst_m_b,
                dst_r_b,
                W_toks, mask_pad, mask_heads, verify_tokens_per_seq, total_kv_len,
                causal ? 1 : 0,
                cfg_.n_relative_extent);
            err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "oasis_verify_mask_relpos_kernel");
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::verify_commit_batch_f32(
    int32_t layer,
    const int32_t* slot_ids,
    const int32_t* start_positions,
    int32_t n_batch_slots,
    int32_t verify_tokens_per_seq,
    const float* q_cur_dev,
    const float* k_cur_dev,
    const float* v_cur_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (!slot_ids || !start_positions || !q_cur_dev ||
        n_batch_slots < 1 || n_batch_slots > n_slots_ ||
        verify_tokens_per_seq < 1 || verify_tokens_per_seq > kMaxVerifyTokens) {
        last_error_ = "verify_commit_batch_f32: invalid arguments";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const bool is_shared = cfg_.is_shared_layer(layer);
    const int32_t src_layer = cfg_.kv_source_layer(layer);
    if (!is_shared && (!k_cur_dev || !v_cur_dev)) {
        last_error_ = "verify_commit_batch_f32: owning layer requires k_cur_dev and v_cur_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (is_shared &&
        (static_cast<size_t>(src_layer) >= verify_owner_k_.size() ||
         verify_owner_k_[static_cast<size_t>(src_layer)] == nullptr ||
         verify_owner_v_[static_cast<size_t>(src_layer)] == nullptr ||
         n_batch_slots > verify_cap_slots_ ||
         verify_tokens_per_seq > verify_cap_k_)) {
        last_error_ = "verify_commit_batch_f32: shared-KV verify requires ensure_verify_scratch + owner verify_prepare first";
        return OasisGgmlStatus::NOT_INITIALIZED;
    }

    bool seen[kMaxSlots] = {};
    for (int32_t b = 0; b < n_batch_slots; ++b) {
        const int32_t s = slot_ids[b];
        if (s < 0 || s >= n_slots_) {
            last_error_ = "verify_commit_batch_f32: slot_id out of range";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
        if (seen[s]) {
            last_error_ = "verify_commit_batch_f32: duplicate slot_id in verify batch";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
        seen[s] = true;
        if (start_positions[b] < 0 || start_positions[b] + verify_tokens_per_seq > cfg_.max_seq_len) {
            last_error_ = "verify_commit_batch_f32: start_position + verify_tokens_per_seq out of range";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
    }

    // Validate all slots and sequence lengths upfront before mutating any slot.
    for (int32_t b = 0; b < n_batch_slots; ++b) {
        const int32_t s = slot_ids[b];
        OasisGgmlStatus st = ensure_slot(s);
        if (st != OasisGgmlStatus::OK) return st;
        auto* sp = slots_[static_cast<size_t>(s)].get();
        st = sp->sync_layer_host_state_if_dirty(layer, main_stream);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
        const int32_t cur_seq_len = sp->layer_state(layer).seq_len;
        if (start_positions[b] != cur_seq_len) {
            last_error_ = "verify_commit_batch_f32: start_pos (" + std::to_string(start_positions[b]) +
                          ") != slot seq_len (" + std::to_string(cur_seq_len) + ")";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
        if (is_shared) {
            st = sp->sync_layer_host_state_if_dirty(src_layer, main_stream);
            if (st != OasisGgmlStatus::OK) {
                last_error_ = sp->last_error();
                return st;
            }
            if (sp->layer_state(src_layer).seq_len != start_positions[b] + verify_tokens_per_seq) {
                last_error_ = "verify_commit_batch_f32: shared layer owner must commit verify batch first";
                return OasisGgmlStatus::OUT_OF_RANGE;
            }
        }
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(verify_commit)");

    const int64_t kv_tok_stride = static_cast<int64_t>(cfg_.n_head_kv) * cfg_.head_dim;
    const int64_t q_tok_stride  = static_cast<int64_t>(cfg_.n_head_q) * cfg_.head_dim;
    const int32_t B = cfg_.block_size;
    const unsigned int threads = 256;
    const unsigned int blocks  = static_cast<unsigned int>((kv_tok_stride + threads - 1) / threads);

    for (int32_t b = 0; b < n_batch_slots; ++b) {
        const int32_t s = slot_ids[b];
        auto* sp = slots_[static_cast<size_t>(s)].get();
        OasisGgmlStatus st = OasisGgmlStatus::OK;
        if (is_shared) {
            st = sp->wait_layer_ready(layer, main_stream);
            if (st != OasisGgmlStatus::OK) {
                last_error_ = sp->last_error();
                return st;
            }
            auto& lst = sp->layers_[static_cast<size_t>(layer)];
            OasisGgmlLayerState lst_shared = lst;
            lst_shared.tail_k_min = nullptr;
            lst_shared.tail_k_max = nullptr;
            const uint16_t* ok_base = static_cast<const uint16_t*>(verify_owner_k_[static_cast<size_t>(src_layer)]);
            const uint16_t* ov_base = static_cast<const uint16_t*>(verify_owner_v_[static_cast<size_t>(src_layer)]);
            for (int32_t t = 0; t < verify_tokens_per_seq; ++t) {
                const int32_t pos = start_positions[b] + t;
                const int32_t blk = pos / B;
                const int32_t off = pos - blk * B;
                if (pos > 0 && off == 0) {
                    st = sp->begin_new_block(layer, blk, main_stream);
                    if (st != OasisGgmlStatus::OK) {
                        last_error_ = sp->last_error();
                        return st;
                    }
                }
                const int32_t dst_slot = (blk < cfg_.sink_blocks) ? blk : cfg_.tail_slot();
                const int64_t tok_idx = static_cast<int64_t>(b) * verify_tokens_per_seq + t;
                const void* ok_bt = static_cast<const void*>(ok_base + tok_idx * kv_tok_stride);
                const void* ov_bt = static_cast<const void*>(ov_base + tok_idx * kv_tok_stride);
                if (cfg_.kv_dtype == OasisGgmlDType::F16) {
                    dispatch_append_decode<__half, __half>(cfg_, lst_shared, ok_bt, ov_bt, blk, off, dst_slot, blocks, threads, main_stream);
                } else {
                    dispatch_append_decode<oasis_bf16, oasis_bf16>(cfg_, lst_shared, ok_bt, ov_bt, blk, off, dst_slot, blocks, threads, main_stream);
                }
                cudaError_t err = cudaGetLastError();
                if (err != cudaSuccess) return set_cuda_error(err, "append_decode_token_kernel(verify_shared)");
                lst.seq_len = pos + 1;
            }
            sp->max_device_seq_len_ = std::max(sp->max_device_seq_len_, lst.seq_len);
            set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(lst.d_seq_len, lst.seq_len);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(verify_shared)");
            st = sp->refresh_mask(layer, main_stream);
            if (st != OasisGgmlStatus::OK) {
                last_error_ = sp->last_error();
                return st;
            }
        } else {
            for (int32_t t = 0; t < verify_tokens_per_seq; ++t) {
                const int64_t tok_idx = static_cast<int64_t>(b) * verify_tokens_per_seq + t;
                const float* k_bt = k_cur_dev + tok_idx * kv_tok_stride;
                const float* v_bt = v_cur_dev + tok_idx * kv_tok_stride;
                const bool is_last_tok = (t == verify_tokens_per_seq - 1);
                st = sp->append_decode_token_impl(
                    layer, k_bt, v_bt, OasisGgmlDType::F32, start_positions[b] + t, main_stream, is_last_tok);
                if (st != OasisGgmlStatus::OK) {
                    last_error_ = sp->last_error();
                    return st;
                }
            }
        }
        // Use q[0] (guaranteed-accepted target token) for lookahead instead of speculative q[K-1]
        // so rejected drafts never pollute the sparse cache.
        const int64_t first_tok_idx = static_cast<int64_t>(b) * verify_tokens_per_seq;
        const float* q_first = q_cur_dev + first_tok_idx * q_tok_stride;
        st = sp->submit_lookahead_f32(layer, q_first, main_stream, cap_override);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::verify_prepare_graph_f32(
    int32_t layer,
    int32_t verify_tokens_per_seq,
    int32_t total_kv_len,
    bool causal,
    const float* k_cur_dev,
    const float* v_cur_dev,
    void* dst_k_dev,
    void* dst_v_dev,
    void* dst_mask_dev,
    int32_t* dst_rel_pos_dev,
    cudaStream_t main_stream
) {
    if (!initialized_ || n_slots_ != 1 || !slots_[0] || !slots_[0]->is_using_uva()) {
        last_error_ = "verify_prepare_graph_f32: requires initialized single-slot UVA pool";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (!dst_k_dev || !dst_v_dev || !dst_mask_dev ||
        verify_tokens_per_seq < 1 || verify_tokens_per_seq > kMaxVerifyTokens) {
        last_error_ = "verify_prepare_graph_f32: invalid arguments";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (cfg_.n_relative_extent > 0 && !dst_rel_pos_dev) {
        last_error_ = "verify_prepare_graph_f32: dst_rel_pos_dev is null";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const int32_t W_toks = cfg_.hot_kv_len();
    if (total_kv_len < W_toks + verify_tokens_per_seq) {
        last_error_ = "verify_prepare_graph_f32: total_kv_len too small";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const bool uses_internal_scratch =
        (verify_k_ != nullptr && dst_k_dev == verify_k_) ||
        (verify_v_ != nullptr && dst_v_dev == verify_v_) ||
        (verify_mask_ != nullptr && dst_mask_dev == verify_mask_) ||
        (verify_rel_pos_ != nullptr && dst_rel_pos_dev == verify_rel_pos_);
    if (uses_internal_scratch &&
        (1 > verify_cap_slots_ || verify_tokens_per_seq > verify_cap_k_ || total_kv_len > verify_cap_kv_len_)) {
        last_error_ = "verify_prepare_graph_f32: internal verify scratch undersized";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }
    const bool is_shared = cfg_.is_shared_layer(layer);
    const int32_t src_layer = cfg_.kv_source_layer(layer);
    if (!is_shared && (!k_cur_dev || !v_cur_dev)) {
        last_error_ = "verify_prepare_graph_f32: owning layer requires k_cur_dev and v_cur_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const bool stash_owner = (!is_shared && layer_has_aliases_[static_cast<size_t>(layer)]);
    if ((stash_owner || is_shared) &&
        (static_cast<size_t>(src_layer) >= verify_owner_k_.size() ||
         verify_owner_k_[static_cast<size_t>(src_layer)] == nullptr ||
         verify_owner_v_[static_cast<size_t>(src_layer)] == nullptr ||
         verify_tokens_per_seq > verify_cap_k_)) {
        last_error_ = "verify_prepare_graph_f32: missing or undersized verify_owner scratch for shared-KV layer";
        return OasisGgmlStatus::NOT_INITIALIZED;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(verify_prepare_graph)");

    const auto& lst = slots_[0]->layer_state(layer);
    const int32_t D = cfg_.head_dim;
    const int32_t H_kv = cfg_.n_head_kv;
    const int32_t mask_heads = std::max<int32_t>(1, cfg_.mask_head_count());
    const int32_t mask_pad = std::max<int32_t>(1, cfg_.mask_n_q_pad);

    void* owner_k_b = (stash_owner || is_shared) ? verify_owner_k_[static_cast<size_t>(src_layer)] : nullptr;
    void* owner_v_b = (stash_owner || is_shared) ? verify_owner_v_[static_cast<size_t>(src_layer)] : nullptr;

    const unsigned int kv_block = static_cast<unsigned int>(std::min<int32_t>(256, std::max<int32_t>(32, D)));
    const dim3 kv_grid(static_cast<unsigned int>(total_kv_len), static_cast<unsigned int>(H_kv));
    const dim3 mask_grid(static_cast<unsigned int>(verify_tokens_per_seq), static_cast<unsigned int>(mask_heads));

    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        oasis_verify_assemble_kv_kernel<__half><<<kv_grid, kv_block, 0, main_stream>>>(
            static_cast<const __half*>(lst.hot_k),
            static_cast<const __half*>(lst.hot_v),
            is_shared ? nullptr : k_cur_dev,
            is_shared ? nullptr : v_cur_dev,
            static_cast<__half*>(owner_k_b),
            static_cast<__half*>(owner_v_b),
            static_cast<__half*>(dst_k_dev),
            static_cast<__half*>(dst_v_dev),
            D, H_kv, W_toks, verify_tokens_per_seq, total_kv_len,
            stash_owner ? 1 : 0);
    } else {
        oasis_verify_assemble_kv_kernel<oasis_bf16><<<kv_grid, kv_block, 0, main_stream>>>(
            static_cast<const oasis_bf16*>(lst.hot_k),
            static_cast<const oasis_bf16*>(lst.hot_v),
            is_shared ? nullptr : k_cur_dev,
            is_shared ? nullptr : v_cur_dev,
            static_cast<oasis_bf16*>(owner_k_b),
            static_cast<oasis_bf16*>(owner_v_b),
            static_cast<oasis_bf16*>(dst_k_dev),
            static_cast<oasis_bf16*>(dst_v_dev),
            D, H_kv, W_toks, verify_tokens_per_seq, total_kv_len,
            stash_owner ? 1 : 0);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "oasis_verify_assemble_kv_kernel(graph)");

    oasis_verify_mask_relpos_kernel<<<mask_grid, 256, 0, main_stream>>>(
        cfg_.enable_mask ? static_cast<const __half*>(lst.attn_mask_f16) : nullptr,
        lst.hot_rel_pos,
        static_cast<__half*>(dst_mask_dev),
        (cfg_.n_relative_extent > 0) ? dst_rel_pos_dev : nullptr,
        W_toks, mask_pad, mask_heads, verify_tokens_per_seq, total_kv_len,
        causal ? 1 : 0,
        cfg_.n_relative_extent);
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "oasis_verify_mask_relpos_kernel(graph)");
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::verify_commit_graph_f32(
    int32_t layer,
    int32_t verify_tokens_per_seq,
    const float* q_cur_dev,
    const float* k_cur_dev,
    const float* v_cur_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    if (!initialized_ || n_slots_ != 1 || !slots_[0] || !slots_[0]->is_using_uva()) {
        last_error_ = "verify_commit_graph_f32: requires initialized single-slot UVA pool";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (!q_cur_dev || verify_tokens_per_seq < 1 || verify_tokens_per_seq > kMaxVerifyTokens) {
        last_error_ = "verify_commit_graph_f32: invalid arguments";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const bool is_shared = cfg_.is_shared_layer(layer);
    const int32_t src_layer = cfg_.kv_source_layer(layer);
    if (!is_shared && (!k_cur_dev || !v_cur_dev)) {
        last_error_ = "verify_commit_graph_f32: owning layer requires k_cur_dev and v_cur_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (is_shared &&
        (static_cast<size_t>(src_layer) >= verify_owner_k_.size() ||
         verify_owner_k_[static_cast<size_t>(src_layer)] == nullptr ||
         verify_owner_v_[static_cast<size_t>(src_layer)] == nullptr ||
         verify_tokens_per_seq > verify_cap_k_)) {
        last_error_ = "verify_commit_graph_f32: missing or undersized verify_owner scratch for shared-KV layer";
        return OasisGgmlStatus::NOT_INITIALIZED;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(verify_commit_graph)");

    auto* sp = slots_[0].get();
    const int64_t kv_tok_stride = static_cast<int64_t>(cfg_.n_head_kv) * cfg_.head_dim;

    if (is_shared) {
        auto& lst = sp->layers_[static_cast<size_t>(layer)];
        OasisGgmlLayerState lst_shared = lst;
        lst_shared.tail_k_min = nullptr;
        lst_shared.tail_k_max = nullptr;
        const uint16_t* ok_base = static_cast<const uint16_t*>(verify_owner_k_[static_cast<size_t>(src_layer)]);
        const uint16_t* ov_base = static_cast<const uint16_t*>(verify_owner_v_[static_cast<size_t>(src_layer)]);
        for (int32_t t = 0; t < verify_tokens_per_seq; ++t) {
            if (cfg_.kv_dtype == OasisGgmlDType::F16) {
                rotate_zero_rebind_shared_kernel<__half><<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, main_stream>>>(
                    reinterpret_cast<__half*>(lst.hot_k),
                    reinterpret_cast<__half*>(lst.hot_v),
                    lst.gpu_to_cpu, lst.cpu_to_gpu, lst.last_selected_step,
                    cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.block_size, cfg_.head_dim,
                    cfg_.max_seq_len, cfg_.sink_blocks, cfg_.local_blocks, cfg_.local_slot_start(),
                    cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride(),
                    -1, -1, -1, -1, -1, 0,
                    lst.d_seq_len, lst.d_step, lst.retrieval_head_mask, cfg_.effective_local_only_blocks());
                dispatch_append_decode_dynamic<__half, __half>(
                    cfg_, lst_shared,
                    static_cast<const void*>(ok_base + static_cast<int64_t>(t) * kv_tok_stride),
                    static_cast<const void*>(ov_base + static_cast<int64_t>(t) * kv_tok_stride),
                    main_stream);
            } else {
                rotate_zero_rebind_shared_kernel<oasis_bf16><<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, main_stream>>>(
                    reinterpret_cast<oasis_bf16*>(lst.hot_k),
                    reinterpret_cast<oasis_bf16*>(lst.hot_v),
                    lst.gpu_to_cpu, lst.cpu_to_gpu, lst.last_selected_step,
                    cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.block_size, cfg_.head_dim,
                    cfg_.max_seq_len, cfg_.sink_blocks, cfg_.local_blocks, cfg_.local_slot_start(),
                    cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride(),
                    -1, -1, -1, -1, -1, 0,
                    lst.d_seq_len, lst.d_step, lst.retrieval_head_mask, cfg_.effective_local_only_blocks());
                dispatch_append_decode_dynamic<oasis_bf16, oasis_bf16>(
                    cfg_, lst_shared,
                    static_cast<const void*>(ok_base + static_cast<int64_t>(t) * kv_tok_stride),
                    static_cast<const void*>(ov_base + static_cast<int64_t>(t) * kv_tok_stride),
                    main_stream);
            }
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "verify_commit_graph_shared");
        }
        lst.device_state_dirty = true;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(main_stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusActive) {
            sp->max_device_seq_len_valid_ = false;
        }
        OasisGgmlStatus st = sp->refresh_mask_dynamic(layer, main_stream);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
    } else {
        for (int32_t t = 0; t < verify_tokens_per_seq; ++t) {
            const float* k_bt = k_cur_dev + static_cast<int64_t>(t) * kv_tok_stride;
            const float* v_bt = v_cur_dev + static_cast<int64_t>(t) * kv_tok_stride;
            const bool is_last_tok = (t == verify_tokens_per_seq - 1);
            OasisGgmlStatus st = sp->append_decode_token_graph_impl(
                layer, k_bt, v_bt, OasisGgmlDType::F32, main_stream, is_last_tok);
            if (st != OasisGgmlStatus::OK) {
                last_error_ = sp->last_error();
                return st;
            }
        }
    }

    // Fork lookahead onto bg_stream_ inside the captured graph using q[0] (guaranteed-accepted token);
    // pre_end_capture() joins bg_stream_ cleanly back into main_stream before graph end.
    OasisGgmlStatus st = sp->submit_lookahead_graph_f32(layer, q_cur_dev, main_stream, cap_override);
    if (st != OasisGgmlStatus::OK) {
        last_error_ = sp->last_error();
        return st;
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::join_all_pending_to_stream(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    for (auto& sp : slots_) {
        if (sp && (sp->has_pending_lookahead() || sp->has_pending_mutation())) {
            const OasisGgmlStatus st = sp->join_all_pending_to_stream(main_stream);
            if (st != OasisGgmlStatus::OK) {
                last_error_ = sp->last_error();
                return st;
            }
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::record_main_stream_done(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    for (auto& sp : slots_) {
        if (sp) {
            const OasisGgmlStatus st = sp->record_main_stream_done(main_stream);
            if (st != OasisGgmlStatus::OK) {
                last_error_ = sp->last_error();
                return st;
            }
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::join_bg_in_capture(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (n_slots_ == 1 && slots_[0] && slots_[0]->has_bg_forked_in_capture()) {
        const OasisGgmlStatus st = slots_[0]->join_bg_in_capture(main_stream);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = slots_[0]->last_error();
            return st;
        }
    }
    return OasisGgmlStatus::OK;
}

void OasisGgmlMultiSlotPool::mark_device_state_dirty(int32_t max_delta_tokens) noexcept {
    for (auto& sp : slots_) {
        if (sp) sp->mark_device_state_dirty(max_delta_tokens);
    }
}

OasisGgmlStatus OasisGgmlMultiSlotPool::sync_background() {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    for (auto& sp : slots_) {
        if (sp) {
            const OasisGgmlStatus st = sp->sync_background();
            if (st != OasisGgmlStatus::OK) {
                last_error_ = sp->last_error();
                return st;
            }
        }
    }
    return OasisGgmlStatus::OK;
}

bool OasisGgmlMultiSlotPool::has_pending_lookahead() const noexcept {
    for (const auto& sp : slots_) {
        if (sp && sp->has_pending_lookahead()) return true;
    }
    return false;
}

bool OasisGgmlMultiSlotPool::has_pending_mutation() const noexcept {
    for (const auto& sp : slots_) {
        if (sp && sp->has_pending_mutation()) return true;
    }
    return false;
}

bool OasisGgmlMultiSlotPool::has_bg_forked_in_capture() const noexcept {
    return n_slots_ == 1 && slots_[0] && slots_[0]->has_bg_forked_in_capture();
}

OasisGgmlStatus OasisGgmlMultiSlotPool::get_hot_kv_ptrs(
    int32_t layer,
    OasisGgmlHotKvView* out_view
) const {
    if (!initialized_ || !slots_[0]) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (!out_view) return OasisGgmlStatus::INVALID_ARGUMENT;

    const OasisGgmlStatus st = slots_[0]->get_hot_kv_ptrs(layer, out_view);
    if (st != OasisGgmlStatus::OK) return st;

    if (n_slots_ > 1) {
        const size_t li = static_cast<size_t>(layer);
        out_view->k_data = stacked_hot_k_[li];
        out_view->v_data = stacked_hot_v_[li];
        out_view->mask_f16_data = cfg_.enable_mask ? stacked_mask_[li] : nullptr;
        out_view->rel_pos_data = (cfg_.n_relative_extent > 0) ? stacked_rel_pos_[li] : nullptr;
        out_view->ne[3] = n_slots_;
        if (cfg_.enable_mask) {
            out_view->mask_ne[3] = n_slots_;
        }
        if (cfg_.n_relative_extent > 0 && out_view->rel_pos_data != nullptr) {
            out_view->rel_pos_ne[1] = n_slots_;
        }
    }
    return OasisGgmlStatus::OK;
}

// ============================================================================
// OasisQsaMultiSlotPool — Native QSA-Guided BasinKV (Path 2b, CUDA / ROCm-HIP)
// ============================================================================
namespace {

// ----------------------------------------------------------------------------
// QSA Vector Helpers: 16-element chunks = one 16 B INT8 UVA load + two 16 B FP16/BF16 stores
// ----------------------------------------------------------------------------
// Callers guarantee 16 B alignment: host INT8 rows are D bytes with D % 16 == 0 on a pinned
// (page-aligned) base, and FP16/BF16 rows are 2 * D bytes on cudaMalloc'd bases.
// The dequant math (float(q) * scale -> from_f32) is identical to the scalar path, so results
// stay bit-exact.
template <typename HOT_T>
__device__ __forceinline__ void qsa_dequant_i8x16(const int8_t* __restrict__ src, float s, HOT_T* __restrict__ dst) {
    const uint4 raw = *reinterpret_cast<const uint4*>(src);
    int8_t q[16];
    memcpy(q, &raw, sizeof(q));
    uint16_t o[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const HOT_T v = from_f32<HOT_T>(static_cast<float>(q[i]) * s);
        memcpy(&o[i], &v, sizeof(uint16_t));
    }
    uint4 w0, w1;
    memcpy(&w0, o, sizeof(w0));
    memcpy(&w1, o + 8, sizeof(w1));
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    d4[0] = w0;
    d4[1] = w1;
}

template <typename HOT_T>
__device__ __forceinline__ void qsa_copy_x16(const HOT_T* __restrict__ src, HOT_T* __restrict__ dst) {
    static_assert(sizeof(HOT_T) == 2, "QSA hot slab dtype must be 16-bit");
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const uint4 a = s4[0];
    const uint4 b = s4[1];
    d4[0] = a;
    d4[1] = b;
}

// 1 logical warp dequantizes one INT8 host token (K and V) into FP16/BF16.
template <typename HOT_T>
__device__ __forceinline__ void qsa_dequant_token_int8_warp(
    const int8_t* __restrict__ hk, const int8_t* __restrict__ hv, float sk, float sv,
    HOT_T* __restrict__ dk, HOT_T* __restrict__ dv, int32_t D, int lane
) {
    if ((D & 15) == 0) {
        const int32_t n16 = D >> 4;
        for (int32_t c = lane; c < n16; c += 32) {
            qsa_dequant_i8x16<HOT_T>(hk + c * 16, sk, dk + c * 16);
            qsa_dequant_i8x16<HOT_T>(hv + c * 16, sv, dv + c * 16);
        }
    } else {
        for (int32_t d = lane; d < D; d += 32) {
            dk[d] = from_f32<HOT_T>(static_cast<float>(hk[d]) * sk);
            dv[d] = from_f32<HOT_T>(static_cast<float>(hv[d]) * sv);
        }
    }
}

// 1 logical warp copies one FP16/BF16 token (K and V).
template <typename HOT_T>
__device__ __forceinline__ void qsa_copy_token_warp(
    const HOT_T* __restrict__ sk, const HOT_T* __restrict__ sv,
    HOT_T* __restrict__ dk, HOT_T* __restrict__ dv, int32_t D, int lane
) {
    if ((D & 7) == 0) {
        const int32_t d8_end = D >> 3;
        for (int32_t d8 = lane; d8 < d8_end; d8 += 32) {
            uint4 vk, vv;
            memcpy(&vk, sk + d8 * 8, sizeof(vk));
            memcpy(&vv, sv + d8 * 8, sizeof(vv));
            memcpy(dk + d8 * 8, &vk, sizeof(vk));
            memcpy(dv + d8 * 8, &vv, sizeof(vv));
        }
    } else {
        for (int32_t d = lane; d < D; d += 32) {
            dk[d] = sk[d];
            dv[d] = sv[d];
        }
    }
}

// Block-wide exclusive rank of `flag` in thread order (deterministic stream compaction).
// Every thread of the block must call it with blockDim.x a multiple of 32 and <= 1024.
// s_warp needs >= 33 entries. Returns this thread's rank among flagged threads and sets
// `total`; the trailing barrier makes s_warp reusable by the next call.
__device__ __forceinline__ uint32_t qsa_block_rank(bool flag, uint32_t* s_warp, uint32_t& total) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = static_cast<int>(blockDim.x >> 5);
    const uint32_t mask = oasis_ballot_32(flag);
    const uint32_t lt   = (lane == 0) ? 0u : (0xFFFFFFFFu >> (32 - lane));
    if (lane == 0) s_warp[warp] = static_cast<uint32_t>(__popc(mask));
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        for (int w = 0; w < n_warps; ++w) {
            const uint32_t c = s_warp[w];
            s_warp[w] = acc;
            acc += c;
        }
        s_warp[32] = acc;
    }
    __syncthreads();
    const uint32_t r = s_warp[warp] + static_cast<uint32_t>(__popc(mask & lt));
    total = s_warp[32];
    __syncthreads();
    return r;
}

// ----------------------------------------------------------------------------
// QSA Kernel 1: Raw Indexer Key Append + Pool Mean + Member-0 M-RoPE Position
// ----------------------------------------------------------------------------
// Grid: (b_seq, max(k_per_seq, m_per_slot)) -> split cleanly into two lightweight
// launches: (1a) compute pool means & member-0 M-RoPE pos (reading in-batch from
// k_raw/inp_pos and prior straddling tokens from GPU ring — zero ring wraparound
// even when k_per_seq = 2048 > R_raw = 64!), then (1b) persist k_raw & inp_pos
// into host FP16/I32 backup and last min(k_per_seq, R_raw) tokens into GPU ring.
__global__ void qsa_compute_pool_means_kernel(
    const float* __restrict__ k_raw,            // [b_seq * k_per_seq, D_idx]
    const int32_t* __restrict__ inp_pos,        // [n_pos_planes * b_seq * k_per_seq]
    const float* __restrict__ idx_raw_ring,     // [R_raw, D_idx]
    const int32_t* __restrict__ idx_pos_ring,   // [R_raw, 4]
    const int32_t* __restrict__ d_seq_len_ptr,  // non-null if graph mode
    int32_t eager_start_pos,
    int32_t slot_batch_idx,                     // b in [0, b_seq)
    int32_t b_seq,
    int32_t k_per_seq,
    int32_t m_per_slot,
    int32_t n_new_cap,
    int32_t kpool,
    int32_t D_idx,
    int32_t R_raw,
    int32_t n_pos_planes,
    float* __restrict__ out_pooled_raw,         // [n_new_cap, D_idx]
    int32_t* __restrict__ out_new_pool_pos,     // [n_pos_planes * n_new_cap]
    int32_t* __restrict__ out_new_pool_ids      // [n_new_cap]
) {
    const int32_t j = static_cast<int32_t>(blockIdx.x);
    if (j >= m_per_slot) return;
    const int32_t out_i = slot_batch_idx * m_per_slot + j;
    if (out_i >= n_new_cap) return;

    const int32_t seq_len = (d_seq_len_ptr != nullptr) ? *d_seq_len_ptr : eager_start_pos;
    const int32_t p_start = seq_len / kpool;
    const int32_t p_end   = (seq_len + k_per_seq) / kpool;
    const int32_t n_new   = p_end - p_start;
    const int32_t total_toks = b_seq * k_per_seq;
    const int32_t batch_tok_base = slot_batch_idx * k_per_seq;

    if (j >= n_new) {
        for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D_idx; d += static_cast<int32_t>(blockDim.x)) {
            out_pooled_raw[static_cast<int64_t>(out_i) * D_idx + d] = 0.0f;
        }
        if (threadIdx.x == 0) {
            out_new_pool_ids[out_i] = -1;
            for (int32_t plane = 0; plane < n_pos_planes; ++plane) {
                out_new_pool_pos[static_cast<int64_t>(plane) * n_new_cap + out_i] = 0;
            }
        }
        return;
    }

    const int32_t p = p_start + j;
    const int32_t first_pos = p * kpool;
    const float inv_kpool = 1.0f / static_cast<float>(kpool);

    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D_idx; d += static_cast<int32_t>(blockDim.x)) {
        float acc = 0.0f;
        for (int32_t c = 0; c < kpool; ++c) {
            const int32_t tok_pos = first_pos + c;
            if (tok_pos >= seq_len) {
                const int32_t local_t = batch_tok_base + (tok_pos - seq_len);
                acc += k_raw[static_cast<int64_t>(local_t) * D_idx + d];
            } else {
                const int32_t r_idx = tok_pos % R_raw;
                acc += idx_raw_ring[static_cast<int64_t>(r_idx) * D_idx + d];
            }
        }
        out_pooled_raw[static_cast<int64_t>(out_i) * D_idx + d] = acc * inv_kpool;
    }

    if (threadIdx.x == 0) {
        out_new_pool_ids[out_i] = p;
        if (first_pos >= seq_len) {
            const int32_t local_t = batch_tok_base + (first_pos - seq_len);
            for (int32_t plane = 0; plane < n_pos_planes; ++plane) {
                out_new_pool_pos[static_cast<int64_t>(plane) * n_new_cap + out_i] =
                    inp_pos[static_cast<int64_t>(plane) * total_toks + local_t];
            }
        } else {
            const int32_t r_idx = first_pos % R_raw;
            for (int32_t plane = 0; plane < n_pos_planes; ++plane) {
                const int32_t p_col = (plane < 4) ? plane : 0;
                out_new_pool_pos[static_cast<int64_t>(plane) * n_new_cap + out_i] =
                    idx_pos_ring[static_cast<int64_t>(r_idx) * 4 + p_col];
            }
        }
    }
}

__global__ void qsa_store_raw_idx_kernel(
    const float* __restrict__ k_raw,            // [b_seq * k_per_seq, D_idx]
    const int32_t* __restrict__ inp_pos,        // [n_pos_planes * b_seq * k_per_seq]
    float* __restrict__ idx_raw_ring,           // [R_raw, D_idx]
    int32_t* __restrict__ idx_pos_ring,         // [R_raw, 4]
    __half* __restrict__ dev_host_raw_f16,      // [max_seq_len, D_idx]
    int32_t* __restrict__ dev_host_pos_i32,     // [max_seq_len, 4] (optional, layer 0 writes)
    const int32_t* __restrict__ d_seq_len_ptr,
    int32_t eager_start_pos,
    int32_t slot_batch_idx,
    int32_t b_seq,
    int32_t k_per_seq,
    int32_t max_seq_len,
    int32_t D_idx,
    int32_t R_raw,
    int32_t n_pos_planes
) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= k_per_seq) return;
    const int32_t seq_len = (d_seq_len_ptr != nullptr) ? *d_seq_len_ptr : eager_start_pos;
    const int32_t pos = seq_len + t;
    if (pos < 0 || pos >= max_seq_len) return;

    const int32_t total_toks = b_seq * k_per_seq;
    const int32_t local_t = slot_batch_idx * k_per_seq + t;
    const float* src = k_raw + static_cast<int64_t>(local_t) * D_idx;
    __half* dst_h = dev_host_raw_f16 + static_cast<int64_t>(pos) * D_idx;

    const bool write_ring = (t >= k_per_seq - R_raw);
    float* dst_r = write_ring ? (idx_raw_ring + static_cast<int64_t>(pos % R_raw) * D_idx) : nullptr;

    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D_idx; d += static_cast<int32_t>(blockDim.x)) {
        const float v = src[d];
        dst_h[d] = __float2half_rn(v);
        if (write_ring) {
            dst_r[d] = v;
        }
    }

    if (threadIdx.x == 0) {
        int32_t p4[4];
        if (n_pos_planes >= 4) {
            p4[0] = inp_pos[static_cast<int64_t>(0) * total_toks + local_t];
            p4[1] = inp_pos[static_cast<int64_t>(1) * total_toks + local_t];
            p4[2] = inp_pos[static_cast<int64_t>(2) * total_toks + local_t];
            p4[3] = inp_pos[static_cast<int64_t>(3) * total_toks + local_t];
        } else {
            const int32_t p0 = inp_pos[local_t];
            p4[0] = p0; p4[1] = p0; p4[2] = p0; p4[3] = p0;
        }
        if (write_ring) {
            int32_t* pr = idx_pos_ring + static_cast<int64_t>(pos % R_raw) * 4;
            pr[0] = p4[0]; pr[1] = p4[1]; pr[2] = p4[2]; pr[3] = p4[3];
        }
        if (dev_host_pos_i32 != nullptr) {
            int32_t* ph = dev_host_pos_i32 + static_cast<int64_t>(pos) * 4;
            ph[0] = p4[0]; ph[1] = p4[1]; ph[2] = p4[2]; ph[3] = p4[3];
        }
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 2: Scatter Newly Pooled Keys (F32 -> F16) into d_idx_pooled
// ----------------------------------------------------------------------------
__global__ void qsa_scatter_pooled_keys_kernel(
    const float* __restrict__ pooled_new,        // [n_new_cap, D_idx]
    const int32_t* __restrict__ new_pool_ids,    // [n_new_cap]
    __half* __restrict__ d_idx_pooled,           // [max_pools, D_idx]
    int32_t out_offset,
    int32_t m_per_slot,
    int32_t max_pools,
    int32_t D_idx
) {
    const int32_t j = static_cast<int32_t>(blockIdx.x);
    if (j >= m_per_slot) return;
    const int32_t out_i = out_offset + j;
    const int32_t p = new_pool_ids[out_i];
    if (p < 0 || p >= max_pools) return;

    const float* src = pooled_new + static_cast<int64_t>(out_i) * D_idx;
    __half* dst = d_idx_pooled + static_cast<int64_t>(p) * D_idx;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D_idx; d += static_cast<int32_t>(blockDim.x)) {
        dst[d] = __float2half_rn(src[d]);
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 3: Append K/V Tokens to GPU Tail Ring (HOT_T) + Host Archive
// ----------------------------------------------------------------------------
// Input k_cur/v_cur: F32 GGML_NHD [b_seq * k_per_seq, H_kv, D]
// Grid: ceil(k_per_seq * H_kv / 2), Block: 64 = 2 logical warps, 1 warp per (token, kv_head) item
// (both halves of the 64-thread block do work on CUDA and on wave64 HIP).
template <typename HOT_T, bool USE_WHT4, int D_CONST>
__global__ void qsa_append_kv_tokens_kernel(
    const float* __restrict__ k_cur,
    const float* __restrict__ v_cur,
    HOT_T* __restrict__ kv_ring_k,              // [H_kv, R_raw, D]
    HOT_T* __restrict__ kv_ring_v,              // [H_kv, R_raw, D]
    int8_t* __restrict__ dev_host_k_i8,         // [H_kv, max_seq_len, host_kv_dim]
    int8_t* __restrict__ dev_host_v_i8,
    float* __restrict__ dev_host_k_scale,       // [H_kv, max_seq_len]
    float* __restrict__ dev_host_v_scale,
    const float* __restrict__ wht_signs,
    int32_t* __restrict__ d_seq_len_ptr,        // non-null if graph mode or advancing
    int32_t* __restrict__ d_ring_lo_ptr,        // non-null if advancing d_ring_lo
    int32_t eager_start_pos,
    bool read_d_seq_len,
    bool advance_d_seq_len,
    int32_t slot_batch_idx,
    int32_t k_per_seq,
    int32_t H_kv,
    int32_t D,
    int32_t max_seq_len,
    int32_t R_raw
) {
    const int64_t item = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (item >= static_cast<int64_t>(k_per_seq) * H_kv) return;
    const int32_t t = static_cast<int32_t>(item / H_kv);
    const int32_t h = static_cast<int32_t>(item - static_cast<int64_t>(t) * H_kv);
    const int lane  = static_cast<int>(threadIdx.x & 31u);

    const int32_t seq_len = (read_d_seq_len && d_seq_len_ptr != nullptr) ? *d_seq_len_ptr : eager_start_pos;
    const int32_t pos = seq_len + t;
    if (pos < 0 || pos >= max_seq_len) return;

    const int32_t local_t = slot_batch_idx * k_per_seq + t;
    const float* tk = k_cur + (static_cast<int64_t>(local_t) * H_kv + h) * D;
    const float* tv = v_cur + (static_cast<int64_t>(local_t) * H_kv + h) * D;

    // 1. Write last min(k_per_seq, R_raw) tokens into GPU FP16/BF16 recent-tail ring
    if (t >= k_per_seq - R_raw) {
        const int32_t r_idx = pos % R_raw;
        HOT_T* rk = kv_ring_k + (static_cast<int64_t>(h) * R_raw + r_idx) * D;
        HOT_T* rv = kv_ring_v + (static_cast<int64_t>(h) * R_raw + r_idx) * D;
        for (int32_t d = lane; d < D; d += 32) {
            rk[d] = from_f32<HOT_T>(tk[d]);
            rv[d] = from_f32<HOT_T>(tv[d]);
        }
    }

    // 2. Quantize token into pinned host UVA archive
    const int64_t host_tok_idx = static_cast<int64_t>(h) * max_seq_len + pos;
    if constexpr (USE_WHT4) {
        const int64_t byte_off = host_tok_idx * (D_CONST / 2);
        quantize_token_to_wht_int4_warp<float, D_CONST>(
            tk, tv, wht_signs,
            reinterpret_cast<uint8_t*>(dev_host_k_i8) + byte_off,
            reinterpret_cast<uint8_t*>(dev_host_v_i8) + byte_off,
            dev_host_k_scale + host_tok_idx,
            dev_host_v_scale + host_tok_idx,
            lane
        );
    } else {
        const int64_t byte_off = host_tok_idx * D;
        quantize_token_to_int8_warp<float>(
            tk, tv,
            dev_host_k_i8 + byte_off,
            dev_host_v_i8 + byte_off,
            dev_host_k_scale + host_tok_idx,
            dev_host_v_scale + host_tok_idx,
            D, lane
        );
    }

    // Note: advance_d_seq_len is done by a tiny 1-thread epilogue kernel when k_per_seq > 1 or H_kv > 1
    // to guarantee all blocks finish reading *d_seq_len before it updates!
    if (advance_d_seq_len && k_per_seq == 1 && H_kv == 1 && h == 0 && t == 0 && lane == 0 && d_seq_len_ptr != nullptr) {
        const int32_t new_len = seq_len + 1;
        *d_seq_len_ptr = new_len;
        if (d_ring_lo_ptr != nullptr) {
            const int32_t min_lo = new_len - R_raw;
            if (min_lo > *d_ring_lo_ptr) {
                *d_ring_lo_ptr = min_lo;
            }
        }
    }
}

__global__ void qsa_advance_seq_len_kernel(
    int32_t* __restrict__ d_seq_len_ptr,
    int32_t* __restrict__ d_ring_lo_ptr,
    int32_t delta,
    bool set_absolute,
    int32_t abs_val,
    int32_t R_raw,
    bool set_ring_lo_abs,
    int32_t ring_lo_abs_val
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int32_t new_len = set_absolute ? abs_val : ((*d_seq_len_ptr) + delta);
        *d_seq_len_ptr = new_len;
        if (d_ring_lo_ptr != nullptr) {
            if (set_ring_lo_abs) {
                *d_ring_lo_ptr = ring_lo_abs_val;
            } else {
                const int32_t min_lo = new_len - R_raw;
                if (min_lo > *d_ring_lo_ptr) {
                    *d_ring_lo_ptr = min_lo;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 4a: Grid-Stride Causal Lightning-Indexer Scorer (Decode / Verify)
// ----------------------------------------------------------------------------
// Exact Qwen4 QSA math:
//   score[qi, p] = sum_{h=0..H_idx-1} max(0.0f, dot(q[qi, h], k_pooled[p])) * scale
// for p < vis_pools(qi).
// Grid: (128, n_q), Block: 256 (8 warps = 8 pools per iteration)
__global__ void qsa_score_pools_vec_kernel(
    const float* __restrict__ q_idx,            // [n_q, H_idx, D_idx] (from slot_batch_idx*k_per_seq)
    const __half* __restrict__ d_idx_pooled,    // [max_pools, D_idx]
    float* __restrict__ scores_out,             // [n_q, max_pools]
    const int32_t* __restrict__ d_seq_len_after,// device seq_len AFTER appending this batch
    int32_t eager_seq_len_after,
    int32_t q_base_offset,                      // offset of query 0 in q_idx (tokens)
    int32_t n_q,                                // K tokens
    int32_t kpool,
    int32_t H_idx,
    int32_t D_idx,
    int32_t max_pools,
    bool causal
) {
    const int32_t qi = static_cast<int32_t>(blockIdx.y);
    if (qi >= n_q) return;

    const int32_t seq_len_after = (d_seq_len_after != nullptr) ? *d_seq_len_after : eager_seq_len_after;
    const int32_t start_pos = seq_len_after - n_q;
    const int32_t q_pos = causal ? (start_pos + qi) : (seq_len_after - 1);
    const int32_t vis_pools = (q_pos >= 0) ? ((q_pos + 1) / kpool) : 0;
    if (vis_pools <= 0) return;

    // Stage up to 4 query heads at a time in shared memory (4 * 256 * 4 B = 4 KiB max)
    __shared__ float s_q[4][256];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = static_cast<int>(blockDim.x) >> 5;
    const float scale = rsqrtf(static_cast<float>(D_idx));

    const float* q_row = q_idx + static_cast<int64_t>(q_base_offset + qi) * H_idx * D_idx;
    float* dst_row = scores_out + static_cast<int64_t>(qi) * max_pools;

    if (H_idx <= 4 && D_idx == 128) {
        // Fast vectorized register-cached path for Qwen4 (H_idx <= 4, D_idx == 128):
        // Each lane holds 4 floats per query head in registers (ZERO smem reads in pool loop)
        // and loads 4 x F16 (uint2 = 64-bit) from d_idx_pooled in a single coalesced LDG.E.64!
        const int32_t d0 = lane * 4;
        float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float q2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float q3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (H_idx > 0) q0[j] = q_row[static_cast<int64_t>(0) * 128 + d0 + j];
            if (H_idx > 1) q1[j] = q_row[static_cast<int64_t>(1) * 128 + d0 + j];
            if (H_idx > 2) q2[j] = q_row[static_cast<int64_t>(2) * 128 + d0 + j];
            if (H_idx > 3) q3[j] = q_row[static_cast<int64_t>(3) * 128 + d0 + j];
        }

        const int32_t step = static_cast<int32_t>(gridDim.x) * n_warps;
        for (int32_t p = static_cast<int32_t>(blockIdx.x) * n_warps + warp; p < vis_pools; p += step) {
            const __half* kp = d_idx_pooled + static_cast<int64_t>(p) * 128 + d0;
            uint2 raw_u2;
            memcpy(&raw_u2, kp, sizeof(raw_u2));
            __half h4[4];
            memcpy(h4, &raw_u2, sizeof(h4));
            const float k0 = __half2float(h4[0]);
            const float k1 = __half2float(h4[1]);
            const float k2 = __half2float(h4[2]);
            const float k3 = __half2float(h4[3]);

            float dot0 = fmaf(k0, q0[0], fmaf(k1, q0[1], fmaf(k2, q0[2], k3 * q0[3])));
            float dot1 = (H_idx > 1) ? fmaf(k0, q1[0], fmaf(k1, q1[1], fmaf(k2, q1[2], k3 * q1[3]))) : 0.0f;
            float dot2 = (H_idx > 2) ? fmaf(k0, q2[0], fmaf(k1, q2[1], fmaf(k2, q2[2], k3 * q2[3]))) : 0.0f;
            float dot3 = (H_idx > 3) ? fmaf(k0, q3[0], fmaf(k1, q3[1], fmaf(k2, q3[2], k3 * q3[3]))) : 0.0f;

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot0 += oasis_shfl_xor_32(dot0, off);
                if (H_idx > 1) dot1 += oasis_shfl_xor_32(dot1, off);
                if (H_idx > 2) dot2 += oasis_shfl_xor_32(dot2, off);
                if (H_idx > 3) dot3 += oasis_shfl_xor_32(dot3, off);
            }
            if (lane == 0) {
                float sc = fmaxf(dot0, 0.0f);
                if (H_idx > 1) sc += fmaxf(dot1, 0.0f);
                if (H_idx > 2) sc += fmaxf(dot2, 0.0f);
                if (H_idx > 3) sc += fmaxf(dot3, 0.0f);
                dst_row[p] = sc * scale;
            }
        }
    } else if (H_idx <= 4) {
        // Fast path (Qwen4 uses H_idx == 4): stage all heads ONCE outside the grid-stride loop!
        for (int32_t i = tid; i < H_idx * D_idx; i += static_cast<int>(blockDim.x)) {
            s_q[i / D_idx][i % D_idx] = q_row[i];
        }
        __syncthreads();

        const int32_t step = static_cast<int32_t>(gridDim.x) * n_warps;
        for (int32_t p = static_cast<int32_t>(blockIdx.x) * n_warps + warp; p < vis_pools; p += step) {
            const __half* kp = d_idx_pooled + static_cast<int64_t>(p) * D_idx;
            float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
            for (int32_t d = lane; d < D_idx; d += 32) {
                const float kv = __half2float(kp[d]);
                if (H_idx > 0) dot0 = fmaf(kv, s_q[0][d], dot0);
                if (H_idx > 1) dot1 = fmaf(kv, s_q[1][d], dot1);
                if (H_idx > 2) dot2 = fmaf(kv, s_q[2][d], dot2);
                if (H_idx > 3) dot3 = fmaf(kv, s_q[3][d], dot3);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot0 += oasis_shfl_xor_32(dot0, off);
                if (H_idx > 1) dot1 += oasis_shfl_xor_32(dot1, off);
                if (H_idx > 2) dot2 += oasis_shfl_xor_32(dot2, off);
                if (H_idx > 3) dot3 += oasis_shfl_xor_32(dot3, off);
            }
            if (lane == 0) {
                float sc = fmaxf(dot0, 0.0f);
                if (H_idx > 1) sc += fmaxf(dot1, 0.0f);
                if (H_idx > 2) sc += fmaxf(dot2, 0.0f);
                if (H_idx > 3) sc += fmaxf(dot3, 0.0f);
                dst_row[p] = sc * scale;
            }
        }
    } else {
        // General path (H_idx > 4): chunk by 4 heads
        const int32_t step = static_cast<int32_t>(gridDim.x) * n_warps;
        for (int32_t p = static_cast<int32_t>(blockIdx.x) * n_warps + warp; p < vis_pools; p += step) {
            if (lane == 0) dst_row[p] = 0.0f;
        }
        for (int32_t h0 = 0; h0 < H_idx; h0 += 4) {
            const int32_t hc = (H_idx - h0 < 4) ? (H_idx - h0) : 4;
            for (int32_t i = tid; i < hc * D_idx; i += static_cast<int>(blockDim.x)) {
                s_q[i / D_idx][i % D_idx] = q_row[static_cast<int64_t>(h0 + i / D_idx) * D_idx + (i % D_idx)];
            }
            __syncthreads();
            for (int32_t p = static_cast<int32_t>(blockIdx.x) * n_warps + warp; p < vis_pools; p += step) {
                const __half* kp = d_idx_pooled + static_cast<int64_t>(p) * D_idx;
                float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int32_t d = lane; d < D_idx; d += 32) {
                    const float kv = __half2float(kp[d]);
                    for (int32_t h = 0; h < hc; ++h) {
                        dot[h] = fmaf(kv, s_q[h][d], dot[h]);
                    }
                }
                for (int32_t h = 0; h < hc; ++h) {
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dot[h] += oasis_shfl_xor_32(dot[h], off);
                    }
                }
                if (lane == 0) {
                    float sc = 0.0f;
                    for (int32_t h = 0; h < hc; ++h) {
                        sc += fmaxf(dot[h], 0.0f);
                    }
                    dst_row[p] += sc * scale;
                }
            }
            __syncthreads();
        }
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 4b: Tiled Causal Lightning-Indexer Scorer (Prefill, shares K across 8 queries)
// ----------------------------------------------------------------------------
// Grid: (ceil(max_vis_pools / 32), ceil(n_q / 8)), Block: 256 (8 warps)
// Each CTA loads 32 pooled keys into shared memory ONCE and scores them against
// up to 8 queries across all H_idx heads (8x HBM bandwidth savings vs vec!).
__global__ void qsa_score_pools_tile_kernel(
    const float* __restrict__ q_idx,            // [n_q, H_idx, D_idx]
    const __half* __restrict__ d_idx_pooled,    // [max_pools, D_idx]
    float* __restrict__ scores_out,             // [n_q, max_pools]
    int32_t tile_start_pos,                     // position of query 0 in this tile
    int32_t n_q,
    int32_t kpool,
    int32_t H_idx,
    int32_t D_idx,
    int32_t max_pools
) {
    constexpr int kKTile = 32;
    constexpr int kQTile = 8;

    const int32_t p0 = static_cast<int32_t>(blockIdx.x) * kKTile;
    const int32_t q0 = static_cast<int32_t>(blockIdx.y) * kQTile;
    const int32_t q_cnt = (n_q - q0 < kQTile) ? (n_q - q0) : kQTile;
    if (q_cnt <= 0) return;

    const int32_t max_vis = (tile_start_pos + q0 + q_cnt) / kpool;
    if (p0 >= max_vis) return;

    const int tid = static_cast<int>(threadIdx.x);
    const float scale = rsqrtf(static_cast<float>(D_idx));

    // Shared memory: padded K tile (32 * (D_idx + 8) halves) to eliminate 32-way bank conflicts
    // + Q head slice (8 * D_idx floats).
    const int32_t ld_k = D_idx + 8;
    extern __shared__ char smem_raw[];
    __half* s_k = reinterpret_cast<__half*>(smem_raw);
    float*  s_q = reinterpret_cast<float*>(smem_raw + static_cast<size_t>(kKTile) * ld_k * sizeof(__half));

    // Stage 32 pooled keys
    for (int32_t i = tid; i < kKTile * D_idx; i += static_cast<int>(blockDim.x)) {
        const int32_t kp = i / D_idx;
        const int32_t d  = i % D_idx;
        const int32_t p  = p0 + kp;
        s_k[static_cast<int64_t>(kp) * ld_k + d] = (p < max_vis) ? d_idx_pooled[static_cast<int64_t>(p) * D_idx + d] : __float2half(0.0f);
    }

    // Each thread owns one (q_local, k_local) pair! 8 * 32 = 256 threads == blockDim.x!
    const int32_t q_local = tid / kKTile;  // 0..7
    const int32_t k_local = tid % kKTile;  // 0..31
    float acc_score = 0.0f;

    for (int32_t h = 0; h < H_idx; ++h) {
        __syncthreads();
        for (int32_t i = tid; i < q_cnt * D_idx; i += static_cast<int>(blockDim.x)) {
            const int32_t ql = i / D_idx;
            const int32_t d  = i % D_idx;
            s_q[i] = q_idx[(static_cast<int64_t>(q0 + ql) * H_idx + h) * D_idx + d];
        }
        __syncthreads();

        if (q_local < q_cnt && p0 + k_local < max_vis) {
            const float* qv  = s_q + static_cast<int64_t>(q_local) * D_idx;
            const __half* kv = s_k + static_cast<int64_t>(k_local) * ld_k;
            float dot = 0.0f;
            for (int32_t d = 0; d < D_idx; ++d) {
                dot = fmaf(__half2float(kv[d]), qv[d], dot);
            }
            acc_score += fmaxf(dot, 0.0f);
        }
    }

    if (q_local < q_cnt) {
        const int32_t p = p0 + k_local;
        const int32_t vis_q = (tile_start_pos + q0 + q_local + 1) / kpool;
        if (p < vis_q) {
            scores_out[static_cast<int64_t>(q0 + q_local) * max_pools + p] = acc_score * scale;
        }
    }
}

#if !OASIS_HIP
// ----------------------------------------------------------------------------
// QSA Kernel 4c: Tensor Core (WMMA FP16->FP32) Causal Lightning-Indexer Scorer
// ----------------------------------------------------------------------------
// Grid: (ceil(n_q / 32), ceil(max_vis / 64)), Block: 256 (8 warps = 2x4 grid of 16x16 WMMA tiles)
// Ordering blockIdx.x = q_block keeps all q_blocks for a 64-key tile resident together in L2!
// Requires D_idx <= 128 and D_idx % 16 == 0 (e.g. Qwen4 D_idx == 128).
// Total shared memory <= 42.5 KiB (fits inside default 48 KiB on SM >= 70 with zero opt-in).
__global__ void qsa_score_pools_tile_wmma_kernel(
    const float* __restrict__ q_idx,            // [n_q, H_idx, D_idx]
    const __half* __restrict__ d_idx_pooled,    // [max_pools, D_idx]
    float* __restrict__ scores_out,             // [n_q, max_pools]
    int32_t tile_start_pos,
    int32_t n_q,
    int32_t kpool,
    int32_t H_idx,
    int32_t D_idx,
    int32_t max_pools
) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int kKTile = 64;
    constexpr int kQTile = 32;

    const int32_t q0    = static_cast<int32_t>(blockIdx.x) * kQTile;
    const int32_t p0    = static_cast<int32_t>(blockIdx.y) * kKTile;
    const int32_t q_cnt = (n_q - q0 < kQTile) ? (n_q - q0) : kQTile;
    if (q_cnt <= 0) return;

    const int32_t max_vis = (tile_start_pos + q0 + q_cnt) / kpool;
    if (p0 >= max_vis) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_q = warp >> 2;  // 0..1 (2 x 16 = 32 queries)
    const int warp_k = warp & 3;   // 0..3 (4 x 16 = 64 keys)
    const int ld     = D_idx + 8;  // 16-byte aligned & bank-conflict-free (136 for D_idx=128)
    const float scale = rsqrtf(static_cast<float>(D_idx));

    extern __shared__ __align__(32) char smem_raw[];
    __half* s_k   = reinterpret_cast<__half*>(smem_raw);                                               // [64, ld]
    __half* s_q   = s_k + static_cast<size_t>(kKTile) * ld;                                            // [32, ld]
    // Ensure 32-byte alignment for WMMA float buffers
    size_t off_f  = (static_cast<size_t>(kKTile + kQTile) * ld * sizeof(__half) + 31u) & ~static_cast<size_t>(31u);
    float*  s_acc = reinterpret_cast<float*>(smem_raw + off_f);                                        // [32, 64]
    float*  s_tmp = s_acc + static_cast<size_t>(kQTile) * kKTile;                                      // [8, 256]

    // 1. Load 64 pooled keys ONCE via 128-bit vectorized loads (reused across all H_idx heads!)
    const int32_t d_v8 = D_idx >> 3;
    const int32_t k_v8 = kKTile * d_v8;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    for (int32_t i = tid; i < k_v8; i += 256) {
        const int32_t kp = i / d_v8;
        const int32_t c8 = i - kp * d_v8;
        const int32_t p  = p0 + kp;
        uint4* dst = reinterpret_cast<uint4*>(s_k + static_cast<int64_t>(kp) * ld + (c8 << 3));
        if (p < max_vis) {
            *dst = reinterpret_cast<const uint4*>(d_idx_pooled + static_cast<int64_t>(p) * D_idx + (c8 << 3))[0];
        } else {
            *dst = zero_u4;
        }
    }
    // Zero accumulator [32, 64]
    for (int32_t i = tid; i < kQTile * kKTile; i += 256) {
        s_acc[i] = 0.0f;
    }

    float* warp_tmp = s_tmp + static_cast<size_t>(warp) * 256u;

    // 2. For each indexer query head, run FP16 WMMA Q_h @ K^T -> FP32, ReLU, accumulate into s_acc
    const int32_t d_v4 = D_idx >> 2;
    const int32_t q_v4 = kQTile * d_v4;
    const uint2 zero_u2 = make_uint2(0u, 0u);
    const bool q_aligned4 = ((reinterpret_cast<uintptr_t>(q_idx) & 15u) == 0u);
    for (int32_t h = 0; h < H_idx; ++h) {
        __syncthreads();
        for (int32_t i = tid; i < q_v4; i += 256) {
            const int32_t ql = i / d_v4;
            const int32_t c4 = i - ql * d_v4;
            uint2* dst = reinterpret_cast<uint2*>(s_q + static_cast<int64_t>(ql) * ld + (c4 << 2));
            if (ql < q_cnt) {
                const float* src = q_idx + (static_cast<int64_t>(q0 + ql) * H_idx + h) * D_idx + (c4 << 2);
                float4 qv;
                if (q_aligned4) {
                    qv = *reinterpret_cast<const float4*>(src);
                } else {
                    qv = make_float4(src[0], src[1], src[2], src[3]);
                }
                __half2 h01 = __float22half2_rn(make_float2(qv.x, qv.y));
                __half2 h23 = __float22half2_rn(make_float2(qv.z, qv.w));
                uint2 packed;
                memcpy(&packed.x, &h01, sizeof(uint32_t));
                memcpy(&packed.y, &h23, sizeof(uint32_t));
                *dst = packed;
            } else {
                *dst = zero_u2;
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);
        for (int32_t k0 = 0; k0 < D_idx; k0 += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, s_q + static_cast<int64_t>(warp_q * 16) * ld + k0, ld);
            wmma::load_matrix_sync(b_frag, s_k + static_cast<int64_t>(warp_k * 16) * ld + k0, ld);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        wmma::store_matrix_sync(warp_tmp, c_frag, 16, wmma::mem_row_major);
        __syncwarp();

        // Each warp updates its own disjoint 16x16 sub-tile of s_acc[32, 64]
        const int32_t base_r = warp_q * 16;
        const int32_t base_c = warp_k * 16;
        for (int32_t idx = lane; idx < 256; idx += 32) {
            const int32_t r = idx >> 4;
            const int32_t c = idx & 15;
            s_acc[(base_r + r) * kKTile + (base_c + c)] += fmaxf(warp_tmp[idx], 0.0f);
        }
    }
    __syncthreads();

    // 3. Write causal scores out
    const int32_t total_out = q_cnt * kKTile;
    for (int32_t i = tid; i < total_out; i += 256) {
        const int32_t ql = i >> 6;
        const int32_t kl = i & 63;
        const int32_t p  = p0 + kl;
        const int32_t vis_q = (tile_start_pos + q0 + ql + 1) / kpool;
        if (p < vis_q) {
            scores_out[static_cast<int64_t>(q0 + ql) * max_pools + p] = s_acc[static_cast<int64_t>(ql) * kKTile + kl] * scale;
        }
    }
#else
    // Safe fallback if a pre-SM70 PTX-only image is JIT'd onto an SM >= 70 GPU: compute exact causal scores!
    constexpr int kKTile = 64;
    constexpr int kQTile = 32;
    const int32_t q0    = static_cast<int32_t>(blockIdx.x) * kQTile;
    const int32_t p0    = static_cast<int32_t>(blockIdx.y) * kKTile;
    const int32_t q_cnt = (n_q - q0 < kQTile) ? (n_q - q0) : kQTile;
    if (q_cnt <= 0) return;
    const int32_t max_vis = (tile_start_pos + q0 + q_cnt) / kpool;
    if (p0 >= max_vis) return;
    const float scale = rsqrtf(static_cast<float>(D_idx));
    const int32_t total = q_cnt * kKTile;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < total; i += static_cast<int>(blockDim.x)) {
        const int32_t ql = i >> 6;
        const int32_t kl = i & 63;
        const int32_t p  = p0 + kl;
        const int32_t vis_q = (tile_start_pos + q0 + ql + 1) / kpool;
        if (p < vis_q) {
            const __half* kv = d_idx_pooled + static_cast<int64_t>(p) * D_idx;
            float acc = 0.0f;
            for (int32_t h = 0; h < H_idx; ++h) {
                const float* qv = q_idx + (static_cast<int64_t>(q0 + ql) * H_idx + h) * D_idx;
                float dot = 0.0f;
                for (int32_t d = 0; d < D_idx; ++d) {
                    dot = fmaf(__half2float(kv[d]), qv[d], dot);
                }
                acc += fmaxf(dot, 0.0f);
            }
            scores_out[static_cast<int64_t>(q0 + ql) * max_pools + p] = acc * scale;
        }
    }
#endif
}
#endif  // !OASIS_HIP

#if OASIS_HIP
// ----------------------------------------------------------------------------
// QSA Kernel 4d: HIP Causal Lightning-Indexer Scorer (CDNA MFMA, portable half2 fallback)
// ----------------------------------------------------------------------------
// Same contract, grid and math as qsa_score_pools_tile_wmma_kernel: Q rounded FP32 -> FP16 (RN),
// FP16 pooled keys, FP32 accumulation, ReLU per indexer head, sum over heads, * 1/sqrt(D_idx),
// causal pool mask. Grid: (ceil(max_vis / 64), ceil(n_q / 32)), Block: 256.
// Requires D_idx <= 128 and D_idx % 16 == 0. Every thread keeps its own output scores in
// registers across all H_idx heads, so there is no shared accumulator and no extra barrier.
//
//   CDNA (OASIS_HIP_MFMA): 4 wave64s. Wave w owns keys [16w, 16w + 16) x all 32 queries as two
//     v_mfma_f32_16x16x16_f16 tiles that share one B (key) fragment. Row stride D_idx + 4 halves
//     keeps every 8-byte fragment read 8-byte aligned and puts the 16 rows of one LDS phase on
//     16 distinct bank pairs.
//   Every other HIP target (RDNA wave32, GCN): thread t owns key (t & 63) x queries
//     8 * (t >> 6) .. +7. Row stride D_idx + 2 halves is an odd number of dwords, so the per-lane
//     half2 key reads hit distinct banks; query reads are wave-uniform broadcasts. FP16 x FP16
//     products are exact in FP32, so this differs from MFMA / WMMA only in FP32 summation order.
constexpr int kQsaHipScoreKTile = 64;
constexpr int kQsaHipScoreQTile = 32;
constexpr int kQsaHipScoreLdPad = 8;  // host LDS sizing: >= the row pad of either device path

__global__ void __launch_bounds__(256) qsa_score_pools_tile_mfma_kernel(
    const float* __restrict__ q_idx,            // [n_q, H_idx, D_idx]
    const __half* __restrict__ d_idx_pooled,    // [max_pools, D_idx]
    float* __restrict__ scores_out,             // [n_q, max_pools]
    int32_t tile_start_pos,
    int32_t n_q,
    int32_t kpool,
    int32_t H_idx,
    int32_t D_idx,
    int32_t max_pools
) {
    constexpr int kKTile = kQsaHipScoreKTile;
    constexpr int kQTile = kQsaHipScoreQTile;

    const int32_t p0    = static_cast<int32_t>(blockIdx.x) * kKTile;
    const int32_t q0    = static_cast<int32_t>(blockIdx.y) * kQTile;
    const int32_t q_cnt = (n_q - q0 < kQTile) ? (n_q - q0) : kQTile;
    if (q_cnt <= 0) return;

    const int32_t max_vis = (tile_start_pos + q0 + q_cnt) / kpool;
    if (p0 >= max_vis) return;

    const int   tid   = static_cast<int>(threadIdx.x);
    const float scale = rsqrtf(static_cast<float>(D_idx));
#if OASIS_HIP_MFMA
    const int32_t ld = D_idx + 4;
#else
    const int32_t ld = D_idx + 2;
#endif
    static_assert(kQsaHipScoreLdPad >= 4, "host LDS sizing must cover the widest row pad");

    extern __shared__ char smem_raw[];
    __half* s_k = reinterpret_cast<__half*>(smem_raw);           // [64, ld]
    __half* s_q = s_k + static_cast<size_t>(kKTile) * ld;        // [32, ld]

    // 1. Stage 64 pooled keys ONCE (reused across all H_idx heads), 4 halves per 8-byte global load.
    //    Stored as two dwords because the fallback row stride is only 4-byte aligned.
    const int32_t d4 = D_idx >> 2;
    for (int32_t i = tid; i < kKTile * d4; i += 256) {
        const int32_t kp = i / d4;
        const int32_t c  = (i - kp * d4) << 2;
        const int32_t p  = p0 + kp;
        uint2 v = make_uint2(0u, 0u);
        if (p < max_vis) {
            v = *reinterpret_cast<const uint2*>(d_idx_pooled + static_cast<int64_t>(p) * D_idx + c);
        }
        uint32_t* dst = reinterpret_cast<uint32_t*>(s_k + static_cast<int64_t>(kp) * ld + c);
        dst[0] = v.x;
        dst[1] = v.y;
    }

    // Q head slice -> FP16 (round-to-nearest, identical to the WMMA kernel's __float2half_rn).
    const int32_t d2 = D_idx >> 1;
    auto stage_q_head = [&](int32_t h) {
        for (int32_t i = tid; i < kQTile * d2; i += 256) {
            const int32_t ql = i / d2;
            const int32_t d  = (i - ql * d2) << 1;
            float x = 0.0f, y = 0.0f;
            if (ql < q_cnt) {
                const float* src = q_idx + (static_cast<int64_t>(q0 + ql) * H_idx + h) * D_idx + d;
                x = src[0];
                y = src[1];
            }
            *reinterpret_cast<__half2*>(s_q + static_cast<int64_t>(ql) * ld + d) = __floats2half2_rn(x, y);
        }
    };
    auto store_score = [&](int32_t ql, int32_t p, float acc) {
        if (ql < q_cnt) {
            const int32_t vis_q = (tile_start_pos + q0 + ql + 1) / kpool;
            if (p < vis_q) {
                scores_out[static_cast<int64_t>(q0 + ql) * max_pools + p] = acc * scale;
            }
        }
    };

#if OASIS_HIP_MFMA
    typedef _Float16 oasis_f16x4 __attribute__((ext_vector_type(4)));
    typedef float    oasis_f32x4 __attribute__((ext_vector_type(4)));

    // v_mfma_f32_16x16x16_f16 operand layout (wave64), lane l:
    //   A[m][k]: m = l % 16, k = 4 * (l / 16) + i     B[k][n]: n = l % 16, k = 4 * (l / 16) + i
    //   D[m][n]: m = 4 * (l / 16) + i, n = l % 16     (i = 0..3 is the vector element)
    // With A = Q (query rows) and B = K^T (key columns) both operands read 4 contiguous halves of
    // one smem row, and each lane ends up owning one key x 4 queries per tile.
    const int wave = tid >> 6;               // key strip [16 * wave, 16 * wave + 16)
    const int lane = tid & 63;
    const int row  = lane & 15;
    const int kgrp = (lane >> 4) << 2;       // A/B k offset and D query-row base: 0, 4, 8, 12
    const __half* k_frag  = s_k + static_cast<int64_t>(wave * 16 + row) * ld + kgrp;
    const __half* q_frag0 = s_q + static_cast<int64_t>(row) * ld + kgrp;
    const __half* q_frag1 = s_q + static_cast<int64_t>(16 + row) * ld + kgrp;

    oasis_f32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    oasis_f32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int32_t h = 0; h < H_idx; ++h) {
        __syncthreads();
        stage_q_head(h);
        __syncthreads();

        oasis_f32x4 d0 = {0.0f, 0.0f, 0.0f, 0.0f};
        oasis_f32x4 d1 = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t k0 = 0; k0 < D_idx; k0 += 16) {
            const oasis_f16x4 b  = *reinterpret_cast<const oasis_f16x4*>(k_frag + k0);
            const oasis_f16x4 a0 = *reinterpret_cast<const oasis_f16x4*>(q_frag0 + k0);
            const oasis_f16x4 a1 = *reinterpret_cast<const oasis_f16x4*>(q_frag1 + k0);
            d0 = __builtin_amdgcn_mfma_f32_16x16x16f16(a0, b, d0, 0, 0, 0);
            d1 = __builtin_amdgcn_mfma_f32_16x16x16f16(a1, b, d1, 0, 0, 0);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc0[i] += fmaxf(d0[i], 0.0f);
            acc1[i] += fmaxf(d1[i], 0.0f);
        }
    }

    const int32_t p = p0 + wave * 16 + row;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        store_score(kgrp + i, p, acc0[i]);
        store_score(16 + kgrp + i, p, acc1[i]);
    }
#else
    constexpr int kQPerThread = kQTile / (256 / kKTile);  // 8
    const int kl = tid & (kKTile - 1);
    const int qb = (tid / kKTile) * kQPerThread;
    const __half2* k_row = reinterpret_cast<const __half2*>(s_k + static_cast<int64_t>(kl) * ld);

    float acc[kQPerThread];
    #pragma unroll
    for (int j = 0; j < kQPerThread; ++j) acc[j] = 0.0f;

    for (int32_t h = 0; h < H_idx; ++h) {
        __syncthreads();
        stage_q_head(h);
        __syncthreads();

        float dot[kQPerThread];
        #pragma unroll
        for (int j = 0; j < kQPerThread; ++j) dot[j] = 0.0f;
        for (int32_t d = 0; d < d2; ++d) {
            const float2 kv = __half22float2(k_row[d]);
            #pragma unroll
            for (int j = 0; j < kQPerThread; ++j) {
                const float2 qv = __half22float2(
                    reinterpret_cast<const __half2*>(s_q + static_cast<int64_t>(qb + j) * ld)[d]);
                dot[j] = fmaf(kv.x, qv.x, dot[j]);
                dot[j] = fmaf(kv.y, qv.y, dot[j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < kQPerThread; ++j) acc[j] += fmaxf(dot[j], 0.0f);
    }

    const int32_t p = p0 + kl;
    #pragma unroll
    for (int j = 0; j < kQPerThread; ++j) {
        store_score(qb + j, p, acc[j]);
    }
#endif
}
#endif  // OASIS_HIP

// ----------------------------------------------------------------------------
// QSA Kernel 5: Exact 3-Pass Radix Top-K (1 CTA of 512 threads per query)
// ----------------------------------------------------------------------------
// Guarantees EXACT top-K distinct pool indices in [0, vis_pools) for ANY K and
// ANY vis_pools (1..1,000,000), zero dynamic allocation, 100% CUDA-graphable!
__device__ __forceinline__ uint32_t qsa_score_to_u32(float s) {
    if (!(s > 0.0f)) return 0u;
    uint32_t u = 0u;
    memcpy(&u, &s, sizeof(u));
    return u;
}

__global__ void qsa_radix_topk_kernel(
    const float* __restrict__ scores,           // [n_q, max_pools]
    int32_t* __restrict__ topk_out,             // [n_q, n_top_pool]
    const int32_t* __restrict__ d_seq_len_after,// non-null for graph decode/verify
    int32_t eager_base_pos,                     // start_pos of query 0 (when d_seq_len_after == nullptr)
    int32_t n_q,
    int32_t kpool,
    int32_t max_pools,
    int32_t n_top_pool,
    bool causal
) {
    const int32_t qi = static_cast<int32_t>(blockIdx.x);
    if (qi >= n_q) return;

    int32_t vis_pools = 0;
    if (d_seq_len_after != nullptr) {
        const int32_t seq_after = *d_seq_len_after;
        const int32_t start_pos = seq_after - n_q;
        const int32_t q_pos = causal ? (start_pos + qi) : (seq_after - 1);
        vis_pools = (q_pos >= 0) ? ((q_pos + 1) / kpool) : 0;
    } else {
        const int32_t q_pos = causal ? (eager_base_pos + qi) : (eager_base_pos + n_q - 1);
        vis_pools = (q_pos >= 0) ? ((q_pos + 1) / kpool) : 0;
    }

    const int tid = static_cast<int>(threadIdx.x);
    int32_t* out_row = topk_out + static_cast<int64_t>(qi) * n_top_pool;

    // Fast path: all visible pools fit in n_top_pool!
    if (vis_pools <= n_top_pool) {
        for (int32_t i = tid; i < n_top_pool; i += static_cast<int>(blockDim.x)) {
            out_row[i] = (i < vis_pools) ? i : -1;
        }
        return;
    }

    const float* score_row = scores + static_cast<int64_t>(qi) * max_pools;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_chunk_sum[16];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_strict_cnt;
    __shared__ uint32_t s_tie_quota;

    if (tid == 0) {
        s_prefix = 0u;
        s_rem    = static_cast<uint32_t>(n_top_pool);
    }
    __syncthreads();

    // Helper lambda-style 3-pass radix descent: (shift=21, bins=2048), (shift=10, bins=2048), (shift=0, bins=1024)
    const uint32_t shifts[3] = {21u, 10u, 0u};
    const uint32_t nbins[3]  = {2048u, 2048u, 1024u};
    const uint32_t bmasks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    const uint32_t pmasks[3] = {0x00000000u, 0xFFE00000u, 0xFFFFFC00u};

    for (int pass = 0; pass < 3; ++pass) {
        const uint32_t nb    = nbins[pass];
        const uint32_t sh    = shifts[pass];
        const uint32_t bm    = bmasks[pass];
        const uint32_t pm    = pmasks[pass];
        const uint32_t pref  = s_prefix;

        for (uint32_t b = static_cast<uint32_t>(tid); b < nb; b += static_cast<uint32_t>(blockDim.x)) {
            s_hist[b] = 0u;
        }
        __syncthreads();

        // Warp-aggregated histogram: every non-positive / NaN / -Inf score maps to u == 0 and lands in
        // bin 0 (and stays in bin 0 on later passes while the prefix is 0), so ReLU-sparse rows used to
        // serialize up to 512 shared atomics on one address per iteration. One ballot + popc per
        // logical warp replaces them; other bins are spread and keep plain atomics. The loop bound is
        // block-uniform so every lane of each 32-lane warp reaches the ballot.
        // 4 independent loads per thread per iteration hide global-load latency (1 CTA per query).
        constexpr int kHU = 4;
        const int32_t bstride = static_cast<int32_t>(blockDim.x);
        for (int32_t base = 0; base < vis_pools; base += kHU * bstride) {
            uint32_t uu[kHU];
            bool     vv[kHU];
#pragma unroll
            for (int k = 0; k < kHU; ++k) {
                const int32_t p = base + k * bstride + tid;
                vv[k] = (p < vis_pools);
                uu[k] = vv[k] ? qsa_score_to_u32(score_row[p]) : 0u;
            }
#pragma unroll
            for (int k = 0; k < kHU; ++k) {
                const bool match = vv[k] && ((uu[k] & pm) == pref);
                const uint32_t bin = (uu[k] >> sh) & bm;
                const uint32_t zmask = oasis_ballot_32(match && bin == 0u);
                if (zmask != 0u && (tid & 31) == (__ffs(static_cast<int>(zmask)) - 1)) {
                    atomicAdd(&s_hist[0], static_cast<uint32_t>(__popc(zmask)));
                }
                if (match && bin != 0u) {
                    atomicAdd(&s_hist[bin], 1u);
                }
            }
        }
        __syncthreads();

        // 2-level descending reduction over 16 chunks of (nb / 16) bins
        const uint32_t chunk_sz = nb >> 4;  // 128 or 64
        if (tid < 16) {
            uint32_t sum = 0u;
            const uint32_t b_lo = static_cast<uint32_t>(tid) * chunk_sz;
            for (uint32_t k = 0; k < chunk_sz; ++k) {
                sum += s_hist[b_lo + k];
            }
            s_chunk_sum[tid] = sum;
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rem = s_rem;
            int chosen_chunk = 0;
            for (int c = 15; c >= 0; --c) {
                if (s_chunk_sum[c] >= rem) {
                    chosen_chunk = c;
                    break;
                }
                rem -= s_chunk_sum[c];
            }
            const uint32_t b_lo = static_cast<uint32_t>(chosen_chunk) * chunk_sz;
            uint32_t chosen_b = b_lo;
            for (int k = static_cast<int>(chunk_sz) - 1; k >= 0; --k) {
                const uint32_t cnt = s_hist[b_lo + static_cast<uint32_t>(k)];
                if (cnt >= rem) {
                    chosen_b = b_lo + static_cast<uint32_t>(k);
                    break;
                }
                rem -= cnt;
            }
            s_prefix     = pref | (chosen_b << sh);
            s_rem        = rem;
        }
        __syncthreads();
    }

    if (tid == 0) {
        const uint32_t tie_q = s_rem;
        s_tie_quota  = tie_q;
        s_strict_cnt = static_cast<uint32_t>(n_top_pool) - tie_q;
    }
    __syncthreads();

    const uint32_t thresh     = s_prefix;
    const uint32_t strict_cnt = s_strict_cnt;
    const uint32_t tie_quota  = s_tie_quota;

    // Deterministic emission in ascending pool-index order (identical output across runs):
    //   strictly-greater entries fill out_row[0 .. strict_cnt), cutoff ties fill
    //   out_row[strict_cnt ..) lowest pool index first (matches stock top-k.cu tie-breaking).
    // Each logical warp owns one contiguous 32-aligned span; a count pass + a 16-entry block scan
    // + a write pass replace the old per-element atomics and per-512 tie barriers.
    {
        __shared__ uint32_t s_wgt[33];
        __shared__ uint32_t s_weq[33];
        const int warp    = tid >> 5;
        const int lane    = tid & 31;
        const int n_warps = static_cast<int>(blockDim.x >> 5);
        const uint32_t lt = (lane == 0) ? 0u : (0xFFFFFFFFu >> (32 - lane));
        const int32_t per_warp = (((vis_pools + n_warps - 1) / n_warps) + 31) & ~31;
        const int32_t w_lo = warp * per_warp;
        const int32_t w_hi = (w_lo + per_warp < vis_pools) ? (w_lo + per_warp) : vis_pools;

        // Both passes batch kEU independent 32-wide loads per iteration (latency hiding); the inner
        // loop still visits the span in ascending order, so the emission order is unchanged.
        constexpr int kEU = 4;
        uint32_t n_gt = 0u, n_eq = 0u;
        for (int32_t b = w_lo; b < w_hi; b += 32 * kEU) {
            uint32_t uu[kEU];
            bool     vv[kEU];
#pragma unroll
            for (int k = 0; k < kEU; ++k) {
                const int32_t p = b + 32 * k + lane;
                vv[k] = (p < w_hi);
                uu[k] = vv[k] ? qsa_score_to_u32(score_row[p]) : 0u;
            }
#pragma unroll
            for (int k = 0; k < kEU; ++k) {
                n_gt += static_cast<uint32_t>(__popc(oasis_ballot_32(vv[k] && uu[k] > thresh)));
                n_eq += static_cast<uint32_t>(__popc(oasis_ballot_32(vv[k] && uu[k] == thresh)));
            }
        }
        if (lane == 0) {
            s_wgt[warp] = n_gt;
            s_weq[warp] = n_eq;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t ag = 0u, ae = 0u;
            for (int w = 0; w < n_warps; ++w) {
                const uint32_t cg = s_wgt[w];
                const uint32_t ce = s_weq[w];
                s_wgt[w] = ag;
                s_weq[w] = ae;
                ag += cg;
                ae += ce;
            }
        }
        __syncthreads();

        uint32_t gt_off = s_wgt[warp];
        uint32_t eq_off = s_weq[warp];
        for (int32_t b = w_lo; b < w_hi; b += 32 * kEU) {
            if (gt_off >= strict_cnt && eq_off >= tie_quota) break;  // warp-uniform
            uint32_t uu[kEU];
            bool     vv[kEU];
#pragma unroll
            for (int k = 0; k < kEU; ++k) {
                const int32_t p = b + 32 * k + lane;
                vv[k] = (p < w_hi);
                uu[k] = vv[k] ? qsa_score_to_u32(score_row[p]) : 0u;
            }
#pragma unroll
            for (int k = 0; k < kEU; ++k) {
                const int32_t p = b + 32 * k + lane;
                const bool is_gt = vv[k] && (uu[k] > thresh);
                const bool is_eq = vv[k] && (uu[k] == thresh);
                const uint32_t gm = oasis_ballot_32(is_gt);
                const uint32_t em = oasis_ballot_32(is_eq);
                if (is_gt) {
                    const uint32_t pos = gt_off + static_cast<uint32_t>(__popc(gm & lt));
                    if (pos < strict_cnt) out_row[pos] = p;
                } else if (is_eq) {
                    const uint32_t r = eq_off + static_cast<uint32_t>(__popc(em & lt));
                    if (r < tie_quota) out_row[strict_cnt + r] = p;
                }
                gt_off += static_cast<uint32_t>(__popc(gm));
                eq_off += static_cast<uint32_t>(__popc(em));
            }
        }
    }
}

// ----------------------------------------------------------------------------
// QSA CLOCK helpers (block-uniform: every thread of the CTA must call them)
// ----------------------------------------------------------------------------
// Pass 1 of a CLOCK step: hit-check and pin topk[0..n_top_pool), then compact the misses into
// miss_pools in topk-index order (deterministic; the radix Top-K emits ascending pool order).
// Returns the miss count; *n_hit_out gets the hit count. Pinned hits carry slot_epoch == ep.
__device__ uint32_t qsa_clock_pin_hits_compact_misses_block(
    const int32_t* __restrict__ topk,
    int32_t n_top_pool,
    int32_t valid_pool_end,                     // pools p >= valid_pool_end are ignored
    const int32_t* __restrict__ slot_to_pool,
    const int32_t* __restrict__ pool_to_slot,
    uint8_t* __restrict__ slot_ref,
    uint32_t* __restrict__ slot_epoch,
    uint32_t ep,
    int32_t W_pages,
    int32_t* __restrict__ miss_pools,
    uint32_t* s_warp,                           // >= 33 shared entries
    uint32_t* n_hit_out
) {
    const int tid = static_cast<int>(threadIdx.x);
    uint32_t n_miss = 0u, n_hit = 0u;
    for (int32_t base = 0; base < n_top_pool; base += static_cast<int32_t>(blockDim.x)) {
        const int32_t i = base + tid;
        const int32_t p = (i < n_top_pool) ? topk[i] : -1;
        const bool valid = (p >= 0 && p < valid_pool_end);
        bool hit = false;
        if (valid) {
            const int32_t w = pool_to_slot[p];
            if (w >= 0 && w < W_pages && slot_to_pool[w] == p) {
                hit = true;
                slot_ref[w]   = 1u;
                slot_epoch[w] = ep;
            }
        }
        const bool miss = valid && !hit;
        uint32_t tot_miss = 0u, tot_hit = 0u;
        const uint32_t r = qsa_block_rank(miss, s_warp, tot_miss);
        if (miss) miss_pools[n_miss + r] = p;
        (void) qsa_block_rank(hit, s_warp, tot_hit);
        n_miss += tot_miss;
        n_hit  += tot_hit;
    }
    *n_hit_out = n_hit;
    return n_miss;
}

// Pass 2 of a CLOCK step: deterministic parallel victim allocation, equivalent to the serial
// hand scan (skip pinned/claimed, take empty or ref==0, clear ref==1 on the way, second sweep
// takes any unpinned slot), done 1 chunk of blockDim slots at a time with block ranks.
// Then evicts old owners and binds miss_pools[m] -> miss_slots[m] in parallel.
// Victims are guaranteed (no -1) whenever pinned hits + n_miss <= W_pages (n_top_pool <= W_pages).
__device__ void qsa_clock_alloc_victims_block(
    const int32_t* __restrict__ miss_pools,
    int32_t* __restrict__ miss_slots,
    uint32_t n_miss,
    int32_t* __restrict__ slot_to_pool,
    int32_t* __restrict__ pool_to_slot,
    uint8_t* __restrict__ slot_ref,
    uint32_t* __restrict__ slot_epoch,
    int32_t* __restrict__ d_clock_hand,
    uint32_t ep,
    int32_t W_pages,
    int32_t max_pools,
    uint32_t* s_warp,                           // >= 33 shared entries
    int32_t* s_misc                             // >= 2 shared entries
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int32_t nthr = static_cast<int32_t>(blockDim.x);
    if (tid == 0) {
        int32_t h0 = *d_clock_hand;
        if (h0 < 0 || h0 >= W_pages) h0 = 0;
        s_misc[0] = h0;
        s_misc[1] = -1;
    }
    __syncthreads();
    const int32_t hand = s_misc[0];

    uint32_t alloc = 0u;          // block-uniform
    int32_t  last_pos = -1;       // block-uniform: sweep position of the final victim
    for (int sweep = 0; sweep < 2 && alloc < n_miss; ++sweep) {
        for (int32_t base = 0; base < W_pages && alloc < n_miss; base += nthr) {
            const int32_t i = base + tid;
            const bool in_range = (i < W_pages);
            const int32_t w = in_range ? ((hand + i < W_pages) ? (hand + i) : (hand + i - W_pages)) : 0;
            bool cand = false, ref_set = false;
            if (in_range && slot_epoch[w] != ep) {
                if (sweep == 0) {
                    ref_set = (slot_to_pool[w] >= 0) && (slot_ref[w] != 0u);
                    cand    = !ref_set;
                } else {
                    cand = true;  // refs were all cleared by sweep 0; claimed slots carry epoch == ep
                }
            }
            uint32_t tot = 0u;
            const uint32_t r = qsa_block_rank(cand, s_warp, tot);
            const uint32_t need = n_miss - alloc;
            if (cand && r < need) {
                miss_slots[alloc + r] = w;
                slot_epoch[w] = ep;  // claim so sweep 1 cannot reuse w
            }
            if (tot >= need) {
                if (cand && r == need - 1u) s_misc[1] = i;
                __syncthreads();
                last_pos = s_misc[1];
                // The serial hand stops at the final victim: clear refs only before it
                if (ref_set && i < last_pos) slot_ref[w] = 0u;
                alloc = n_miss;
            } else {
                if (ref_set) slot_ref[w] = 0u;
                alloc += tot;
            }
        }
    }
    for (uint32_t m = alloc + static_cast<uint32_t>(tid); m < n_miss; m += static_cast<uint32_t>(nthr)) {
        miss_slots[m] = -1;  // unreachable when n_top_pool <= W_pages (kept defensive)
    }
    __syncthreads();

    // Evict old owners of all assigned victims (disjoint from the miss set: residents in topk are pinned hits)
    for (uint32_t m = static_cast<uint32_t>(tid); m < alloc; m += static_cast<uint32_t>(nthr)) {
        const int32_t w = miss_slots[m];
        const int32_t old_p = slot_to_pool[w];
        if (old_p >= 0 && old_p < max_pools && pool_to_slot[old_p] == w) {
            pool_to_slot[old_p] = -1;
        }
    }
    __syncthreads();

    // Bind new pools
    for (uint32_t m = static_cast<uint32_t>(tid); m < alloc; m += static_cast<uint32_t>(nthr)) {
        const int32_t p = miss_pools[m];
        const int32_t w = miss_slots[m];
        slot_to_pool[w] = p;
        pool_to_slot[p] = w;
        slot_ref[w]     = 1u;
        slot_epoch[w]   = ep;
    }
    if (tid == 0 && last_pos >= 0) {
        const int32_t nh = hand + last_pos + 1;
        *d_clock_hand = nh % W_pages;
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 6: Decode CLOCK Hit/Miss Planner (1 CTA of 512 threads, deterministic, deadlock-free)
// ----------------------------------------------------------------------------
__global__ void qsa_clock_plan_decode_kernel(
    const int32_t* __restrict__ topk,           // [n_top_pool]
    int32_t* __restrict__ slot_to_pool,         // [W_pages]
    int32_t* __restrict__ pool_to_slot,         // [max_pools]
    uint8_t* __restrict__ slot_ref,             // [W_pages]
    uint32_t* __restrict__ slot_epoch,          // [W_pages]
    int32_t* __restrict__ d_clock_hand,         // [1]
    uint32_t* __restrict__ d_cur_epoch,         // [1]
    uint64_t* __restrict__ d_hit_counter,       // [1]
    uint64_t* __restrict__ d_miss_counter,      // [1]
    int32_t* __restrict__ miss_pools,           // [W_pages]
    int32_t* __restrict__ miss_slots,           // [W_pages]
    int32_t* __restrict__ d_miss_count,         // [1]
    int32_t n_top_pool,
    int32_t W_pages,
    int32_t max_pools
) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_warp[33];
    __shared__ int32_t  s_misc[2];

    if (tid == 0) {
        uint32_t ep = (*d_cur_epoch) + 1u;
        if (ep == 0u) ep = 1u;
        *d_cur_epoch = ep;
        s_epoch      = ep;
    }
    __syncthreads();

    const uint32_t ep = s_epoch;
    if (ep == 1u) {
        for (int32_t w = tid; w < W_pages; w += static_cast<int>(blockDim.x)) {
            slot_epoch[w] = 0u;
        }
        __syncthreads();
    }

    // Pass 1: parallel hit check & pin + deterministic miss compaction
    uint32_t n_hit = 0u;
    const uint32_t n_miss = qsa_clock_pin_hits_compact_misses_block(
        topk, n_top_pool, max_pools, slot_to_pool, pool_to_slot, slot_ref, slot_epoch, ep, W_pages,
        miss_pools, s_warp, &n_hit);

    // Pass 2: deterministic 2-sweep parallel CLOCK victim allocation + parallel evict/bind
    qsa_clock_alloc_victims_block(
        miss_pools, miss_slots, n_miss, slot_to_pool, pool_to_slot, slot_ref, slot_epoch,
        d_clock_hand, ep, W_pages, max_pools, s_warp, s_misc);

    if (tid == 0) {
        *d_miss_count = static_cast<int32_t>(n_miss);
        if (d_hit_counter)  *d_hit_counter  += static_cast<uint64_t>(n_hit);
        if (d_miss_counter) *d_miss_counter += static_cast<uint64_t>(n_miss);
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 7: Fill Miss Pages into GPU Slab (from GPU Tail Ring or Host UVA)
// ----------------------------------------------------------------------------
// Grid: (grid_x, H_kv), grid_x = min(blocks needed, 4 * SM count) (grid-stride, graph-safe: the
// device miss count is read in-kernel so surplus blocks exit immediately).
//   INT8 host mode : Block 256, flat items over (miss page, token, 16-element chunk). Each item is
//                    one 16 B coalesced UVA load per K/V (a kpool=4, D=256 page is one contiguous
//                    1 KiB host span), the per-token scales of consecutive tokens are contiguous,
//                    and a ring hit is a 32 B FP16/BF16 vector copy.
//   WHT-INT4 mode  : Block 32 * kpool (1 logical warp per page token): the inverse WHT is a warp
//                    butterfly.
template <typename HOT_T, bool USE_WHT4, int D_CONST>
__global__ void qsa_fill_miss_pages_kernel(
    const int32_t* __restrict__ miss_pools,
    const int32_t* __restrict__ miss_slots,
    const int32_t* __restrict__ d_miss_count,
    const int32_t* __restrict__ d_seq_len_ptr,  // non-null if checking GPU ring dynamically
    const int32_t* __restrict__ d_ring_lo_ptr,  // non-null: valid GPU ring lower bound [ring_lo, ring_end)
    int32_t eager_ring_valid_end,               // ring holds [ring_lo, ring_end)
    const HOT_T* __restrict__ kv_ring_k,        // [H_kv, R_raw, D]
    const HOT_T* __restrict__ kv_ring_v,
    const int8_t* __restrict__ dev_host_k_i8,   // [H_kv, max_seq_len, host_kv_dim]
    const int8_t* __restrict__ dev_host_v_i8,
    const float* __restrict__ dev_host_k_scale, // [H_kv, max_seq_len]
    const float* __restrict__ dev_host_v_scale,
    const float* __restrict__ wht_signs,
    HOT_T* __restrict__ dst_k,                  // [H_kv, dst_kv_len, D]
    HOT_T* __restrict__ dst_v,
    int32_t H_kv,
    int32_t dst_kv_len,
    int32_t D,
    int32_t kpool,
    int32_t max_seq_len,
    int32_t R_raw
) {
    const int32_t n_miss = *d_miss_count;
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (h >= H_kv || n_miss <= 0) return;

    const int32_t ring_end = (d_seq_len_ptr != nullptr) ? *d_seq_len_ptr : eager_ring_valid_end;
    const int32_t raw_lo   = ring_end - R_raw;
    const int32_t dev_lo   = (d_ring_lo_ptr != nullptr) ? *d_ring_lo_ptr : raw_lo;
    const int32_t ring_lo  = (dev_lo > raw_lo) ? dev_lo : raw_lo;
    const bool    has_ring = (kv_ring_k != nullptr);

    if constexpr (USE_WHT4) {
        const int warp = static_cast<int>(threadIdx.x >> 5);
        const int lane = static_cast<int>(threadIdx.x & 31u);
        if (warp >= kpool) return;

        for (int32_t m = static_cast<int32_t>(blockIdx.x); m < n_miss; m += static_cast<int32_t>(gridDim.x)) {
            const int32_t p = miss_pools[m];
            const int32_t w = miss_slots[m];
            if (p < 0 || w < 0) continue;

            const int32_t tok_pos = p * kpool + warp;
            if (tok_pos < 0 || tok_pos >= max_seq_len) continue;
            const int32_t dst_col = w * kpool + warp;
            if (dst_col >= dst_kv_len) continue;

            HOT_T* dk = dst_k + (static_cast<int64_t>(h) * dst_kv_len + dst_col) * D;
            HOT_T* dv = dst_v + (static_cast<int64_t>(h) * dst_kv_len + dst_col) * D;

            if (has_ring && tok_pos >= ring_lo && tok_pos < ring_end) {
                // Exact FP16/BF16 hit in GPU recent-tail ring (zero PCIe traffic, zero quant loss!)
                const int32_t r_idx = tok_pos % R_raw;
                qsa_copy_token_warp<HOT_T>(
                    kv_ring_k + (static_cast<int64_t>(h) * R_raw + r_idx) * D,
                    kv_ring_v + (static_cast<int64_t>(h) * R_raw + r_idx) * D,
                    dk, dv, D, lane);
            } else {
                const int64_t host_tok_idx = static_cast<int64_t>(h) * max_seq_len + tok_pos;
                const float sk = dev_host_k_scale[host_tok_idx];
                const float sv = dev_host_v_scale[host_tok_idx];
                const int64_t byte_off = host_tok_idx * (D_CONST / 2);
                dequantize_token_from_wht_int4_warp<HOT_T, D_CONST>(
                    reinterpret_cast<const uint8_t*>(dev_host_k_i8) + byte_off,
                    reinterpret_cast<const uint8_t*>(dev_host_v_i8) + byte_off,
                    sk, sv, wht_signs, dk, dv, lane
                );
            }
        }
    } else {
        (void) wht_signs;
        const int32_t cw       = ((D & 15) == 0) ? 16 : 1;  // 16-element vector chunks (scalar fallback)
        const int32_t n_chunks = D / cw;
        const int64_t per_page = static_cast<int64_t>(kpool) * n_chunks;
        const int64_t total    = static_cast<int64_t>(n_miss) * per_page;
        const int64_t stride   = static_cast<int64_t>(gridDim.x) * blockDim.x;

        for (int64_t it = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; it < total; it += stride) {
            const int32_t m   = static_cast<int32_t>(it / per_page);
            const int32_t rem = static_cast<int32_t>(it - static_cast<int64_t>(m) * per_page);
            const int32_t c   = rem / n_chunks;
            const int32_t d0  = (rem - c * n_chunks) * cw;

            const int32_t p = miss_pools[m];
            const int32_t w = miss_slots[m];
            if (p < 0 || w < 0) continue;
            const int32_t tok_pos = p * kpool + c;
            if (tok_pos < 0 || tok_pos >= max_seq_len) continue;
            const int32_t dst_col = w * kpool + c;
            if (dst_col >= dst_kv_len) continue;

            const int64_t dst_off = (static_cast<int64_t>(h) * dst_kv_len + dst_col) * D + d0;
            if (has_ring && tok_pos >= ring_lo && tok_pos < ring_end) {
                const int64_t src_off = (static_cast<int64_t>(h) * R_raw + (tok_pos % R_raw)) * D + d0;
                if (cw == 16) {
                    qsa_copy_x16<HOT_T>(kv_ring_k + src_off, dst_k + dst_off);
                    qsa_copy_x16<HOT_T>(kv_ring_v + src_off, dst_v + dst_off);
                } else {
                    dst_k[dst_off] = kv_ring_k[src_off];
                    dst_v[dst_off] = kv_ring_v[src_off];
                }
            } else {
                const int64_t host_tok_idx = static_cast<int64_t>(h) * max_seq_len + tok_pos;
                const float sk = dev_host_k_scale[host_tok_idx];
                const float sv = dev_host_v_scale[host_tok_idx];
                const int64_t byte_off = host_tok_idx * D + d0;
                if (cw == 16) {
                    qsa_dequant_i8x16<HOT_T>(dev_host_k_i8 + byte_off, sk, dst_k + dst_off);
                    qsa_dequant_i8x16<HOT_T>(dev_host_v_i8 + byte_off, sv, dst_v + dst_off);
                } else {
                    dst_k[dst_off] = from_f32<HOT_T>(static_cast<float>(dev_host_k_i8[byte_off]) * sk);
                    dst_v[dst_off] = from_f32<HOT_T>(static_cast<float>(dev_host_v_i8[byte_off]) * sv);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 8: Copy Open Tail + Write Compact FP16 Decode Mask
// ----------------------------------------------------------------------------
template <typename HOT_T>
__global__ void qsa_decode_tail_and_mask_kernel(
    const HOT_T* __restrict__ kv_ring_k,
    const HOT_T* __restrict__ kv_ring_v,
    HOT_T* __restrict__ hot_k,                  // [H_kv, hot_kv_len, D]
    HOT_T* __restrict__ hot_v,
    __half* __restrict__ hot_mask,              // [hot_kv_len]
    const int32_t* __restrict__ topk,           // [n_top_pool]
    const int32_t* __restrict__ pool_to_slot,   // [max_pools]
    const int32_t* __restrict__ d_seq_len_after,
    int32_t H_kv,
    int32_t hot_kv_len,
    int32_t W_pages,
    int32_t D,
    int32_t kpool,
    int32_t n_top_pool,
    int32_t max_pools,
    int32_t R_raw
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t seq_len = *d_seq_len_after;
    const int32_t n_tail  = seq_len % kpool;
    const int32_t tail_base_pos = seq_len - n_tail;

    // 1. Copy 0..(kpool-1) open-tail tokens from GPU FP16/BF16 ring to slot W_pages
    const int32_t tail_col_base = W_pages * kpool;
    const int32_t total_tail_elems = H_kv * n_tail * D;
    for (int32_t idx = tid; idx < total_tail_elems; idx += static_cast<int>(blockDim.x)) {
        const int32_t d = idx % D;
        const int32_t tmp = idx / D;
        const int32_t c = tmp % n_tail;
        const int32_t h = tmp / n_tail;
        const int32_t r_idx = (tail_base_pos + c) % R_raw;
        const int64_t src_off = (static_cast<int64_t>(h) * R_raw + r_idx) * D + d;
        const int64_t dst_off = (static_cast<int64_t>(h) * hot_kv_len + tail_col_base + c) * D + d;
        hot_k[dst_off] = kv_ring_k[src_off];
        hot_v[dst_off] = kv_ring_v[src_off];
    }

    // 2. Fill hot_mask with -INF, then mark selected pools & open tail with 0.0f
    const __half h_ninf = __float2half(-INFINITY);
    const __half h_zero = __float2half(0.0f);
    for (int32_t col = tid; col < hot_kv_len; col += static_cast<int>(blockDim.x)) {
        hot_mask[col] = h_ninf;
    }
    __syncthreads();

    for (int32_t i = tid; i < n_top_pool; i += static_cast<int>(blockDim.x)) {
        const int32_t p = topk[i];
        if (p >= 0 && p < max_pools) {
            const int32_t w = pool_to_slot[p];
            if (w >= 0 && w < W_pages) {
                const int32_t c0 = w * kpool;
                for (int32_t c = 0; c < kpool; ++c) {
                    hot_mask[c0 + c] = h_zero;
                }
            }
        }
    }
    if (tid < n_tail) {
        hot_mask[tail_col_base + tid] = h_zero;
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 9: MTP Verify Union Deduplication + CLOCK Warmup Plan (1 CTA)
// ----------------------------------------------------------------------------
__global__ void qsa_verify_union_plan_kernel(
    const int32_t* __restrict__ topk,           // [K, n_top_pool]
    const int32_t* __restrict__ d_seq_len_after,
    int32_t K,
    int32_t n_top_pool,
    int32_t kpool,
    int32_t max_pools,
    int32_t V_pages,
    uint32_t* __restrict__ verify_pool_epoch,   // [max_pools]
    int32_t* __restrict__ verify_pool_u,        // [max_pools]
    uint32_t* __restrict__ d_verify_cur_epoch,  // [1]
    int32_t* __restrict__ verify_union_pools,   // [V_pages]
    int32_t* __restrict__ d_verify_union_count, // [1]
    // Layer CLOCK tables (updated with last verify token's prior pools for warm next step!)
    int32_t* __restrict__ slot_to_pool,
    int32_t* __restrict__ pool_to_slot,
    uint8_t* __restrict__ slot_ref,
    uint32_t* __restrict__ slot_epoch,
    int32_t* __restrict__ d_clock_hand,
    uint32_t* __restrict__ d_cur_epoch,
    uint64_t* __restrict__ d_hit_counter,
    uint64_t* __restrict__ d_miss_counter,
    int32_t* __restrict__ miss_pools,
    int32_t* __restrict__ miss_slots,
    int32_t* __restrict__ d_miss_count,
    int32_t W_pages
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t seq_after = *d_seq_len_after;
    const int32_t start_pos = seq_after - K;
    const int32_t prior_pools = (start_pos > 0) ? (start_pos / kpool) : 0;

    __shared__ uint32_t s_vep;
    __shared__ uint32_t s_u_cnt;
    __shared__ uint32_t s_cep;

    if (tid == 0) {
        uint32_t vep = (*d_verify_cur_epoch) + 1u;
        if (vep == 0u) vep = 1u;
        *d_verify_cur_epoch = vep;
        s_vep   = vep;
        s_u_cnt = 0u;

        uint32_t cep = (*d_cur_epoch) + 1u;
        if (cep == 0u) cep = 1u;
        *d_cur_epoch = cep;
        s_cep    = cep;
    }
    __syncthreads();

    const uint32_t vep = s_vep;
    if (vep == 1u) {
        for (int32_t p = tid; p < max_pools; p += static_cast<int>(blockDim.x)) {
            verify_pool_epoch[p] = 0u;
        }
        __syncthreads();
    }
    const uint32_t cep = s_cep;
    if (cep == 1u) {
        for (int32_t w = tid; w < W_pages; w += static_cast<int>(blockDim.x)) {
            slot_epoch[w] = 0u;
        }
        __syncthreads();
    }

    // 1. Deduplicate all prior pools (p < prior_pools) across K queries into verify_union_pools[0..U-1]
    const int32_t total_entries = K * n_top_pool;
    for (int32_t idx = tid; idx < total_entries; idx += static_cast<int>(blockDim.x)) {
        const int32_t p = topk[idx];
        if (p < 0 || p >= prior_pools) continue;
        if (atomicExch(&verify_pool_epoch[p], vep) != vep) {
            const uint32_t u = atomicAdd(&s_u_cnt, 1u);
            if (static_cast<int32_t>(u) < V_pages) {
                verify_union_pools[u] = p;
                verify_pool_u[p]      = static_cast<int32_t>(u);
            }
        }
    }
    __syncthreads();

    // 2. Plan CLOCK warmup for last verify query's prior pools (K - 1) so next step starts ~95% warm
    //    (same deterministic pin/compact + parallel victim allocator as the decode planner)
    __shared__ uint32_t s_warp[33];
    __shared__ int32_t  s_misc[2];
    const int32_t* last_topk = topk + static_cast<int64_t>(K - 1) * n_top_pool;
    uint32_t n_hit = 0u;
    const uint32_t n_miss = qsa_clock_pin_hits_compact_misses_block(
        last_topk, n_top_pool, prior_pools, slot_to_pool, pool_to_slot, slot_ref, slot_epoch, cep, W_pages,
        miss_pools, s_warp, &n_hit);
    qsa_clock_alloc_victims_block(
        miss_pools, miss_slots, n_miss, slot_to_pool, pool_to_slot, slot_ref, slot_epoch,
        d_clock_hand, cep, W_pages, max_pools, s_warp, s_misc);

    if (tid == 0) {
        *d_verify_union_count = (static_cast<int32_t>(s_u_cnt) < V_pages) ? static_cast<int32_t>(s_u_cnt) : V_pages;
        *d_miss_count = static_cast<int32_t>(n_miss);
        if (d_hit_counter)  *d_hit_counter  += static_cast<uint64_t>(n_hit);
        if (d_miss_counter) *d_miss_counter += static_cast<uint64_t>(n_miss);
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 10: Assemble Verify Scratch Union (Hits from CLOCK, Misses from Ring/Host)
// ----------------------------------------------------------------------------
// Grid: (128, H_kv), Block: 32 * kpool
template <typename HOT_T, bool USE_WHT4, int D_CONST>
__global__ void qsa_verify_fill_union_kernel(
    const int32_t* __restrict__ verify_union_pools,
    const int32_t* __restrict__ d_verify_union_count,
    const int32_t* __restrict__ pool_to_slot,
    const int32_t* __restrict__ slot_to_pool,
    const HOT_T* __restrict__ hot_k,            // [H_kv, hot_kv_len, D]
    const HOT_T* __restrict__ hot_v,
    const HOT_T* __restrict__ kv_ring_k,        // [H_kv, R_raw, D]
    const HOT_T* __restrict__ kv_ring_v,
    const int8_t* __restrict__ dev_host_k_i8,
    const int8_t* __restrict__ dev_host_v_i8,
    const float* __restrict__ dev_host_k_scale,
    const float* __restrict__ dev_host_v_scale,
    const float* __restrict__ wht_signs,
    const int32_t* __restrict__ d_seq_len_after,
    const int32_t* __restrict__ d_ring_lo_ptr,
    HOT_T* __restrict__ verify_k,               // [H_kv, verify_kv_len, D]
    HOT_T* __restrict__ verify_v,
    int32_t H_kv,
    int32_t hot_kv_len,
    int32_t verify_kv_len,
    int32_t W_pages,
    int32_t D,
    int32_t kpool,
    int32_t max_seq_len,
    int32_t R_raw
) {
    const int32_t U = *d_verify_union_count;
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (h >= H_kv || U <= 0) return;

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (warp >= kpool) return;

    const int32_t seq_after = *d_seq_len_after;
    const int32_t raw_lo    = seq_after - R_raw;
    const int32_t dev_lo    = (d_ring_lo_ptr != nullptr) ? *d_ring_lo_ptr : raw_lo;
    const int32_t ring_lo   = (dev_lo > raw_lo) ? dev_lo : raw_lo;

    for (int32_t u = static_cast<int32_t>(blockIdx.x); u < U; u += static_cast<int32_t>(gridDim.x)) {
        const int32_t p = verify_union_pools[u];
        const int32_t dst_col = u * kpool + warp;
        HOT_T* dk = verify_k + (static_cast<int64_t>(h) * verify_kv_len + dst_col) * D;
        HOT_T* dv = verify_v + (static_cast<int64_t>(h) * verify_kv_len + dst_col) * D;

        const int32_t w = pool_to_slot[p];
        if (w >= 0 && w < W_pages && slot_to_pool[w] == p) {
            const int32_t src_col = w * kpool + warp;
            qsa_copy_token_warp<HOT_T>(
                hot_k + (static_cast<int64_t>(h) * hot_kv_len + src_col) * D,
                hot_v + (static_cast<int64_t>(h) * hot_kv_len + src_col) * D,
                dk, dv, D, lane);
        } else {
            const int32_t tok_pos = p * kpool + warp;
            if (tok_pos >= ring_lo && tok_pos < seq_after) {
                const int32_t r_idx = tok_pos % R_raw;
                qsa_copy_token_warp<HOT_T>(
                    kv_ring_k + (static_cast<int64_t>(h) * R_raw + r_idx) * D,
                    kv_ring_v + (static_cast<int64_t>(h) * R_raw + r_idx) * D,
                    dk, dv, D, lane);
            } else {
                const int64_t host_tok_idx = static_cast<int64_t>(h) * max_seq_len + tok_pos;
                const float sk = dev_host_k_scale[host_tok_idx];
                const float sv = dev_host_v_scale[host_tok_idx];
                if constexpr (USE_WHT4) {
                    const int64_t byte_off = host_tok_idx * (D_CONST / 2);
                    dequantize_token_from_wht_int4_warp<HOT_T, D_CONST>(
                        reinterpret_cast<const uint8_t*>(dev_host_k_i8) + byte_off,
                        reinterpret_cast<const uint8_t*>(dev_host_v_i8) + byte_off,
                        sk, sv, wht_signs, dk, dv, lane
                    );
                } else {
                    const int64_t byte_off = host_tok_idx * D;
                    qsa_dequant_token_int8_warp<HOT_T>(
                        dev_host_k_i8 + byte_off, dev_host_v_i8 + byte_off, sk, sv, dk, dv, D, lane);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 11: Copy Verify Open/New Tail + Build Exact Causal Verify Mask
// ----------------------------------------------------------------------------
// Grid: (K), Block: 256
template <typename HOT_T>
__global__ void qsa_verify_tail_and_mask_kernel(
    const HOT_T* __restrict__ kv_ring_k,
    const HOT_T* __restrict__ kv_ring_v,
    HOT_T* __restrict__ verify_k,               // [H_kv, verify_kv_len, D]
    HOT_T* __restrict__ verify_v,
    __half* __restrict__ verify_mask,           // [K, verify_kv_len]
    const int32_t* __restrict__ topk,           // [K, n_top_pool]
    const int32_t* __restrict__ verify_pool_u,  // [max_pools]
    const int32_t* __restrict__ d_seq_len_after,
    int32_t K,
    int32_t H_kv,
    int32_t verify_kv_len,
    int32_t V_pages,
    int32_t D,
    int32_t kpool,
    int32_t n_top_pool,
    int32_t R_raw,
    bool causal
) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= K) return;
    const int tid = static_cast<int>(threadIdx.x);

    const int32_t seq_after   = *d_seq_len_after;
    const int32_t start_pos   = seq_after - K;
    const int32_t bnd_tail    = (start_pos > 0) ? (start_pos % kpool) : 0;
    const int32_t prior_pools = (start_pos > 0) ? (start_pos / kpool) : 0;
    const int32_t base_tail   = V_pages * kpool + kpool;

    // Block 0 copies the bnd_tail prior tokens + K new tokens from GPU ring into [base_tail - bnd_tail .. base_tail + K - 1]
    if (t == 0) {
        const int32_t total_copy_toks = bnd_tail + K;
        const int32_t total_elems = H_kv * total_copy_toks * D;
        for (int32_t idx = tid; idx < total_elems; idx += static_cast<int>(blockDim.x)) {
            const int32_t d   = idx % D;
            const int32_t tmp = idx / D;
            const int32_t ct  = tmp % total_copy_toks;
            const int32_t h   = tmp / total_copy_toks;
            const int32_t tok_pos = (start_pos - bnd_tail) + ct;
            const int32_t r_idx   = tok_pos % R_raw;
            const int32_t dst_col = (base_tail - bnd_tail) + ct;
            const int64_t src_off = (static_cast<int64_t>(h) * R_raw + r_idx) * D + d;
            const int64_t dst_off = (static_cast<int64_t>(h) * verify_kv_len + dst_col) * D + d;
            verify_k[dst_off] = kv_ring_k[src_off];
            verify_v[dst_off] = kv_ring_v[src_off];
        }
    }

    __half* mask_row = verify_mask + static_cast<int64_t>(t) * verify_kv_len;
    const __half h_ninf = __float2half(-INFINITY);
    const __half h_zero = __float2half(0.0f);
    for (int32_t col = tid; col < verify_kv_len; col += static_cast<int>(blockDim.x)) {
        mask_row[col] = h_ninf;
    }
    __syncthreads();

    const int32_t* topk_row = topk + static_cast<int64_t>(t) * n_top_pool;
    for (int32_t i = tid; i < n_top_pool; i += static_cast<int>(blockDim.x)) {
        const int32_t p = topk_row[i];
        if (p < 0) continue;
        int32_t col0 = -1;
        if (p < prior_pools) {
            col0 = verify_pool_u[p] * kpool;
        } else {
            col0 = base_tail + (p * kpool - start_pos);
        }
        if (col0 >= 0 && col0 + kpool <= verify_kv_len) {
            for (int32_t c = 0; c < kpool; ++c) {
                mask_row[col0 + c] = h_zero;
            }
        }
    }

    // Open tail of query t
    const int32_t q_pos = causal ? (start_pos + t) : (seq_after - 1);
    const int32_t n_tail = (q_pos >= 0) ? ((q_pos + 1) % kpool) : 0;
    const int32_t tail_start = (q_pos + 1) - n_tail;
    if (tid < n_tail) {
        const int32_t col = base_tail + (tail_start + tid - start_pos);
        if (col >= 0 && col < verify_kv_len) {
            mask_row[col] = h_zero;
        }
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 12: Prefill Setup (Reset 1-Layer Cache + Copy Boundary & Chunk KV)
// ----------------------------------------------------------------------------
__global__ void qsa_prefill_cache_reset_kernel(
    int32_t* __restrict__ pf_slot_to_pool,
    uint8_t* __restrict__ pf_slot_ref,
    uint32_t* __restrict__ pf_slot_epoch,
    int32_t* __restrict__ pf_slot_last_tile,
    uint32_t* __restrict__ pf_slot_use_cnt,
    int32_t* __restrict__ pf_clock_hand,
    uint32_t* __restrict__ pf_cur_epoch,
    uint32_t* __restrict__ pf_gen,
    uint32_t* __restrict__ pf_pool_gen,
    int32_t P_cap,
    int32_t max_pools,
    bool direct_map
) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ uint32_t s_gen;
    if (tid == 0) {
        // Step by 2 so even gen_res = g (>= 2) and odd gen_pend = g + 1 never collide!
        uint32_t g = (*pf_gen) + 2u;
        if (g < 2u || g >= 0xFFFFFFFEu) g = 2u;
        *pf_gen        = g;
        *pf_clock_hand = 0;
        *pf_cur_epoch  = 0u;
        s_gen          = g;
    }
    __syncthreads();
    if (s_gen == 2u) {
        for (int32_t p = tid; p < max_pools; p += static_cast<int>(blockDim.x)) {
            pf_pool_gen[p] = 0u;
        }
    }
    if (!direct_map) {
        for (int32_t w = tid; w < P_cap; w += static_cast<int>(blockDim.x)) {
            pf_slot_to_pool[w]   = -1;
            pf_slot_ref[w]       = 0u;
            pf_slot_epoch[w]     = 0u;
            pf_slot_last_tile[w] = -1;
            pf_slot_use_cnt[w]   = 0u;
        }
    }
}

template <typename HOT_T, bool USE_WHT4, int D_CONST>
__global__ void qsa_prefill_copy_chunk_and_bnd_kernel(
    const float* __restrict__ k_cur,            // [n_tokens, H_kv, D]
    const float* __restrict__ v_cur,
    const HOT_T* __restrict__ kv_ring_k,        // [H_kv, R_raw, D]
    const HOT_T* __restrict__ kv_ring_v,
    const int8_t* __restrict__ dev_host_k_i8,
    const int8_t* __restrict__ dev_host_v_i8,
    const float* __restrict__ dev_host_k_scale,
    const float* __restrict__ dev_host_v_scale,
    const float* __restrict__ wht_signs,
    HOT_T* __restrict__ prefill_k,              // [H_kv, prefill_kv_len, D]
    HOT_T* __restrict__ prefill_v,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t base_chunk,                         // P_cap * kpool + kpool
    int32_t H_kv,
    int32_t prefill_kv_len,
    int32_t D,
    int32_t kpool,
    int32_t max_seq_len,
    int32_t R_raw,
    const int32_t* __restrict__ d_prev_seq_len,
    const int32_t* __restrict__ d_ring_lo_ptr
) {
    // Grid: (ceil((bnd_tail + n_tokens) / 2), H_kv), Block: 64 = 2 logical warps, 1 warp per token
    const int32_t idx = static_cast<int32_t>(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    const int32_t h   = static_cast<int32_t>(blockIdx.y);
    const int lane    = static_cast<int>(threadIdx.x & 31u);
    if (h >= H_kv) return;

    const int32_t bnd_tail = (start_pos > 0) ? (start_pos % kpool) : 0;
    if (idx < bnd_tail) {
        // Boundary token [start_pos - bnd_tail + idx] -> [base_chunk - bnd_tail + idx]
        const int32_t tok_pos = (start_pos - bnd_tail) + idx;
        const int32_t dst_col = (base_chunk - bnd_tail) + idx;
        HOT_T* dk = prefill_k + (static_cast<int64_t>(h) * prefill_kv_len + dst_col) * D;
        HOT_T* dv = prefill_v + (static_cast<int64_t>(h) * prefill_kv_len + dst_col) * D;

        const int32_t ring_end = (d_prev_seq_len != nullptr) ? *d_prev_seq_len : 0;
        const int32_t raw_lo   = ring_end - R_raw;
        const int32_t dev_lo   = (d_ring_lo_ptr != nullptr) ? *d_ring_lo_ptr : raw_lo;
        const int32_t ring_lo  = (dev_lo > raw_lo) ? dev_lo : raw_lo;

        if (tok_pos >= ring_lo && tok_pos < ring_end) {
            const int32_t r_idx = tok_pos % R_raw;
            qsa_copy_token_warp<HOT_T>(
                kv_ring_k + (static_cast<int64_t>(h) * R_raw + r_idx) * D,
                kv_ring_v + (static_cast<int64_t>(h) * R_raw + r_idx) * D,
                dk, dv, D, lane);
        } else {
            const int64_t host_tok_idx = static_cast<int64_t>(h) * max_seq_len + tok_pos;
            const float sk = dev_host_k_scale[host_tok_idx];
            const float sv = dev_host_v_scale[host_tok_idx];
            if constexpr (USE_WHT4) {
                const int64_t byte_off = host_tok_idx * (D_CONST / 2);
                dequantize_token_from_wht_int4_warp<HOT_T, D_CONST>(
                    reinterpret_cast<const uint8_t*>(dev_host_k_i8) + byte_off,
                    reinterpret_cast<const uint8_t*>(dev_host_v_i8) + byte_off,
                    sk, sv, wht_signs, dk, dv, lane
                );
            } else {
                const int64_t byte_off = host_tok_idx * D;
                qsa_dequant_token_int8_warp<HOT_T>(
                    dev_host_k_i8 + byte_off, dev_host_v_i8 + byte_off, sk, sv, dk, dv, D, lane);
            }
        }
    } else if (idx < bnd_tail + n_tokens) {
        const int32_t t = idx - bnd_tail;
        const int32_t dst_col = base_chunk + t;
        const float* tk = k_cur + (static_cast<int64_t>(t) * H_kv + h) * D;
        const float* tv = v_cur + (static_cast<int64_t>(t) * H_kv + h) * D;
        HOT_T* dk = prefill_k + (static_cast<int64_t>(h) * prefill_kv_len + dst_col) * D;
        HOT_T* dv = prefill_v + (static_cast<int64_t>(h) * prefill_kv_len + dst_col) * D;
        for (int32_t d = lane; d < D; d += 32) {
            dk[d] = from_f32<HOT_T>(tk[d]);
            dv[d] = from_f32<HOT_T>(tv[d]);
        }
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 12b: Compute Chunk-Wide Future-Use Stats for Belady-Optimal Cache Eviction
// ----------------------------------------------------------------------------
// Scans all n_tokens * n_top_pool entries of chunk_topk in ~15 us to compute:
//   - pool_last_tile[p]: highest tile index that references pool p (dead once tile > last_tile!)
//   - pool_use_cnt[p]:   total query mentions of pool p across the chunk (protects hot anchor pools!)
__global__ void qsa_prefill_future_stats_kernel(
    const int32_t* __restrict__ chunk_topk,     // [n_tokens, n_top_pool]
    int32_t n_tokens,
    int32_t n_top_pool,
    int32_t q_tile,
    int32_t prior_pools,
    int32_t* __restrict__ pool_last_tile,       // [max_pools], pre-cleared to -1
    uint32_t* __restrict__ pool_use_cnt         // [max_pools], pre-cleared to 0
) {
    const int64_t total = static_cast<int64_t>(n_tokens) * static_cast<int64_t>(n_top_pool);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
         idx < total;
         idx += stride) {
        const int32_t p = chunk_topk[idx];
        if (p >= 0 && p < prior_pools) {
            const int32_t q  = static_cast<int32_t>(idx / n_top_pool);
            const int32_t ti = (q_tile > 0) ? (q / q_tile) : 0;
            atomicMax(&pool_last_tile[p], ti);
            atomicAdd(&pool_use_cnt[p], 1u);
        }
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 13a: Multi-CTA Prefill Tile Hit-Pin + Unique-Miss Claim (Pass 1)
// ----------------------------------------------------------------------------
// Grid: up to 32 CTAs x 256 threads (8,192 threads hiding random-lookup latency in parallel!)
// Requires *d_miss_count pre-zeroed via cudaMemsetAsync before launch.
// In direct_map mode, finishes planning completely (no Pass 2 launch needed).
__global__ void qsa_prefill_plan_pass1_kernel(
    const int32_t* __restrict__ topk,           // [tile_tokens, n_top_pool]
    int32_t tile_tokens,
    int32_t n_top_pool,
    int32_t prior_pools,
    int32_t P_cap,
    const int32_t* __restrict__ pf_slot_to_pool,// [P_cap]
    int32_t* __restrict__ pf_pool_to_slot,      // [max_pools]
    uint32_t* __restrict__ pf_pool_gen,         // [max_pools]
    uint8_t* __restrict__ pf_slot_ref,          // [P_cap]
    uint32_t* __restrict__ pf_slot_epoch,       // [P_cap]
    uint32_t ep,                                // host-incremented tile epoch (>= 1)
    const uint32_t* __restrict__ pf_gen,        // [1]
    int32_t* __restrict__ miss_pools,           // [P_cap]
    int32_t* __restrict__ miss_slots,           // [P_cap] (written in direct_map mode)
    int32_t* __restrict__ d_miss_count,         // [1], pre-zeroed
    int32_t* __restrict__ pf_last_topk,         // optional [n_top_pool] (non-null on final tile)
    bool direct_map
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    // Optional: save final token's top_k for CLOCK hot-slab warmup on commit
    if (blockIdx.x == 0u && pf_last_topk != nullptr) {
        const int32_t* last_row = topk + static_cast<int64_t>(tile_tokens - 1) * n_top_pool;
        for (int32_t i = tid; i < n_top_pool; i += static_cast<int>(blockDim.x)) {
            pf_last_topk[i] = last_row[i];
        }
    }
    if (prior_pools <= 0) return;

    const uint32_t gen       = *pf_gen;
    const int32_t  total     = tile_tokens * n_top_pool;
    const int32_t  total_pad = (total + 31) & ~31;
    const int32_t  stride    = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x);
    const int32_t  g_start   = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + tid;

    if (direct_map) {
        // Direct 1-to-1 mapping (prior_pools <= P_cap): slot(p) == p, zero evictions!
        // Use purely atomic generation claims (no volatile/atomic mix on repeated pool IDs).
        for (int32_t idx = g_start; idx < total_pad; idx += stride) {
            bool claimed = false;
            int32_t p = -1;
            if (idx < total) {
                p = topk[idx];
                if (p >= 0 && p < prior_pools) {
                    if (atomicExch(&pf_pool_gen[p], gen) != gen) {
                        pf_pool_to_slot[p] = p;
                        claimed = true;
                    }
                }
            }
            const uint32_t wmask = oasis_ballot_32(claimed);
            if (wmask != 0u) {
                const int leader = __ffs(static_cast<int>(wmask)) - 1;
                uint32_t base = 0u;
                if (lane == leader) {
                    base = static_cast<uint32_t>(atomicAdd(d_miss_count, __popc(wmask)));
                }
                base = oasis_shfl_32(base, leader);
                if (claimed) {
                    const uint32_t m_idx = base + static_cast<uint32_t>(__popc(wmask & ((1u << lane) - 1u)));
                    if (static_cast<int32_t>(m_idx) < P_cap) {
                        miss_pools[m_idx] = p;
                        miss_slots[m_idx] = p;
                    }
                }
            }
        }
        return;
    }

    // CLOCK / Future-Aware Pass 1: atomic generation reads/claims + single-winner hit pinning
    // (only the thread that wins atomicExch on pf_slot_epoch[w] writes pf_slot_ref[w], zero data races!)
    const uint32_t gen_pend = gen + 1u;
    for (int32_t idx = g_start; idx < total_pad; idx += stride) {
        bool claimed = false;
        int32_t p = -1;
        if (idx < total) {
            p = topk[idx];
            if (p >= 0 && p < prior_pools) {
                const uint32_t cur_g = atomicCAS(&pf_pool_gen[p], gen, gen);
                if (cur_g == gen) {
                    const int32_t w = pf_pool_to_slot[p];
                    if (w >= 0 && w < P_cap && pf_slot_to_pool[w] == p) {
                        if (atomicExch(&pf_slot_epoch[w], ep) != ep) {
                            pf_slot_ref[w] = 1u;
                        }
                    }
                } else if (cur_g != gen_pend) {
                    if (atomicExch(&pf_pool_gen[p], gen_pend) != gen_pend) {
                        claimed = true;
                    }
                }
            }
        }
        const uint32_t wmask = oasis_ballot_32(claimed);
        if (wmask != 0u) {
            const int leader = __ffs(static_cast<int>(wmask)) - 1;
            uint32_t base = 0u;
            if (lane == leader) {
                base = static_cast<uint32_t>(atomicAdd(d_miss_count, __popc(wmask)));
            }
            base = oasis_shfl_32(base, leader);
            if (claimed) {
                const uint32_t m_idx = base + static_cast<uint32_t>(__popc(wmask & ((1u << lane) - 1u)));
                if (static_cast<int32_t>(m_idx) < P_cap) {
                    miss_pools[m_idx] = p;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 13b: Coalesced 512-Thread Victim Allocator & Rebind (Pass 2)
// ----------------------------------------------------------------------------
// Grid: (1), Block: 512. Reads ONLY contiguous per-slot arrays (pf_slot_epoch,
// pf_slot_last_tile, pf_slot_use_cnt, pf_slot_ref) during all sweeps — zero random
// indirect pool_last_tile[old_p] gathers! Copies pool stats into slot arrays on bind.
__global__ void qsa_prefill_plan_pass2_kernel(
    int32_t P_cap,
    int32_t max_pools,
    int32_t* __restrict__ pf_slot_to_pool,      // [P_cap]
    int32_t* __restrict__ pf_pool_to_slot,      // [max_pools]
    uint32_t* __restrict__ pf_pool_gen,         // [max_pools]
    uint8_t* __restrict__ pf_slot_ref,          // [P_cap]
    uint32_t* __restrict__ pf_slot_epoch,       // [P_cap]
    int32_t* __restrict__ pf_slot_last_tile,    // [P_cap]
    uint32_t* __restrict__ pf_slot_use_cnt,     // [P_cap]
    int32_t* __restrict__ pf_clock_hand,        // [1]
    uint32_t ep,
    const uint32_t* __restrict__ pf_gen,        // [1]
    const int32_t* __restrict__ miss_pools,     // [P_cap]
    int32_t* __restrict__ miss_slots,           // [P_cap]
    int32_t* __restrict__ d_miss_count,         // [1]
    const int32_t* __restrict__ pool_last_tile, // optional [max_pools]
    const uint32_t* __restrict__ pool_use_cnt,  // optional [max_pools]
    int32_t cur_tile
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    __shared__ uint32_t s_n_miss;
    __shared__ uint32_t s_gen;
    __shared__ int32_t  s_hand;
    __shared__ uint32_t s_alloc;

    if (tid == 0) {
        int32_t raw_m = *d_miss_count;
        if (raw_m < 0) raw_m = 0;
        if (raw_m > P_cap) raw_m = P_cap;
        s_n_miss = static_cast<uint32_t>(raw_m);
        s_gen    = *pf_gen;
        int32_t h = *pf_clock_hand;
        if (h < 0 || h >= P_cap) h = 0;
        s_hand  = h;
        s_alloc = 0u;
    }
    __syncthreads();

    const uint32_t n_miss = s_n_miss;
    if (n_miss == 0u) return;

    const uint32_t gen        = s_gen;
    const int32_t  hand       = s_hand;
    const int32_t  P_cap_pad  = (P_cap + 31) & ~31;
    const volatile uint32_t* v_alloc = &s_alloc;
    const bool use_future = (pool_last_tile != nullptr && pool_use_cnt != nullptr && cur_tile >= 0);

    auto claim_warp_victims = [&](bool want, int32_t w) {
        const uint32_t wmask = oasis_ballot_32(want);
        if (wmask != 0u) {
            const int leader = __ffs(static_cast<int>(wmask)) - 1;
            uint32_t base = 0u;
            if (lane == leader) {
                base = atomicAdd(&s_alloc, static_cast<uint32_t>(__popc(wmask)));
            }
            base = oasis_shfl_32(base, leader);
            if (want) {
                const uint32_t m = base + static_cast<uint32_t>(__popc(wmask & ((1u << lane) - 1u)));
                if (m < n_miss) {
                    miss_slots[m]    = w;
                    pf_slot_epoch[w] = ep;
                }
            }
        }
    };

    // Sweep 0 (Future-Aware): immediately reclaim EMPTY slots or DEAD slots (last_tile < cur_tile)
    if (use_future) {
        for (int32_t i = tid; i < P_cap_pad; i += static_cast<int>(blockDim.x)) {
            if (oasis_shfl_32(*v_alloc, 0) >= n_miss) break;
            bool want = false;
            int32_t w = 0;
            if (i < P_cap) {
                w = (hand + i < P_cap) ? (hand + i) : (hand + i - P_cap);
                if (pf_slot_epoch[w] != ep && pf_slot_last_tile[w] < cur_tile) {
                    want = true;
                }
            }
            claim_warp_victims(want, w);
        }
        __syncthreads();
    }

    // Sweep 1: Future-aware low-use (use_cnt <= 8) OR CLOCK empty/ref==0 (clearing ref on skipped slots)
    for (int32_t i = tid; i < P_cap_pad; i += static_cast<int>(blockDim.x)) {
        if (oasis_shfl_32(*v_alloc, 0) >= n_miss) break;
        bool want = false;
        int32_t w = 0;
        if (i < P_cap) {
            w = (hand + i < P_cap) ? (hand + i) : (hand + i - P_cap);
            if (pf_slot_epoch[w] != ep) {
                if (use_future) {
                    want = (pf_slot_use_cnt[w] <= 8u);
                } else {
                    if (pf_slot_to_pool[w] < 0 || pf_slot_ref[w] == 0u) {
                        want = true;
                    } else {
                        pf_slot_ref[w] = 0u;
                    }
                }
            }
        }
        claim_warp_victims(want, w);
    }
    __syncthreads();

    // Sweep 2 (Future-Aware medium-use: use_cnt <= 64, protecting hot chunk-wide anchor pools)
    if (use_future) {
        for (int32_t i = tid; i < P_cap_pad; i += static_cast<int>(blockDim.x)) {
            if (oasis_shfl_32(*v_alloc, 0) >= n_miss) break;
            bool want = false;
            int32_t w = 0;
            if (i < P_cap) {
                w = (hand + i < P_cap) ? (hand + i) : (hand + i - P_cap);
                if (pf_slot_epoch[w] != ep && pf_slot_use_cnt[w] <= 64u) {
                    want = true;
                }
            }
            claim_warp_victims(want, w);
        }
        __syncthreads();
    }

    // Sweep 3: Uniform catch-all (any remaining non-pinned slot)
    for (int32_t i = tid; i < P_cap_pad; i += static_cast<int>(blockDim.x)) {
        if (oasis_shfl_32(*v_alloc, 0) >= n_miss) break;
        bool want = false;
        int32_t w = 0;
        if (i < P_cap) {
            w = (hand + i < P_cap) ? (hand + i) : (hand + i - P_cap);
            if (pf_slot_epoch[w] != ep) {
                want = true;
            }
        }
        claim_warp_victims(want, w);
    }
    __syncthreads();

    const uint32_t n_assigned = (s_alloc < n_miss) ? s_alloc : n_miss;
    // Phase 2a: evict old pools from all assigned victims in parallel
    for (uint32_t m = static_cast<uint32_t>(tid); m < n_assigned; m += static_cast<uint32_t>(blockDim.x)) {
        const int32_t w = miss_slots[m];
        const int32_t old_p = pf_slot_to_pool[w];
        if (old_p >= 0 && old_p < max_pools && pf_pool_gen[old_p] == gen && pf_pool_to_slot[old_p] == w) {
            pf_pool_gen[old_p] = 0u;
        }
    }
    __syncthreads();

    // Phase 2b: bind all new miss pools to their assigned victims and cache contiguous slot stats
    for (uint32_t m = static_cast<uint32_t>(tid); m < n_assigned; m += static_cast<uint32_t>(blockDim.x)) {
        const int32_t p = miss_pools[m];
        const int32_t w = miss_slots[m];
        pf_slot_to_pool[w]   = p;
        pf_pool_to_slot[p]   = w;
        pf_pool_gen[p]       = gen;
        pf_slot_ref[w]       = 1u;
        pf_slot_epoch[w]     = ep;
        pf_slot_last_tile[w] = use_future ? pool_last_tile[p] : -1;
        pf_slot_use_cnt[w]   = use_future ? pool_use_cnt[p]   : 0u;
    }
    if (tid == 0) {
        *pf_clock_hand = (hand + static_cast<int32_t>(n_assigned)) % P_cap;
        *d_miss_count  = static_cast<int32_t>(n_assigned);
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 14: Build Compact Prefill Tile FP16 Mask [tile_tokens, prefill_kv_len]
// ----------------------------------------------------------------------------
// Grid: (tile_tokens), Block: 256
__global__ void qsa_prefill_tile_mask_kernel(
    __half* __restrict__ prefill_mask,          // [tile_tokens, prefill_kv_len]
    const int32_t* __restrict__ topk,           // [tile_tokens, n_top_pool]
    const int32_t* __restrict__ pf_pool_to_slot,// [max_pools]
    const uint32_t* __restrict__ pf_pool_gen,   // [max_pools]
    const uint32_t* __restrict__ pf_gen,        // [1]
    int32_t start_pos,
    int32_t tile_offset,
    int32_t tile_tokens,
    int32_t prefill_kv_len,
    int32_t base_chunk,
    int32_t kpool,
    int32_t n_top_pool,
    int32_t P_cap
) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= tile_tokens) return;
    const int tid = static_cast<int>(threadIdx.x);

    __half* row = prefill_mask + static_cast<int64_t>(r) * prefill_kv_len;
    const __half h_ninf = __float2half(-INFINITY);
    const __half h_zero = __float2half(0.0f);
    for (int32_t col = tid; col < prefill_kv_len; col += static_cast<int>(blockDim.x)) {
        row[col] = h_ninf;
    }
    __syncthreads();

    const int32_t prior_pools = (start_pos > 0) ? (start_pos / kpool) : 0;
    const uint32_t gen = *pf_gen;
    const int32_t* topk_row = topk + static_cast<int64_t>(r) * n_top_pool;

    for (int32_t i = tid; i < n_top_pool; i += static_cast<int>(blockDim.x)) {
        const int32_t p = topk_row[i];
        if (p < 0) continue;
        int32_t col0 = -1;
        if (p < prior_pools) {
            if (pf_pool_gen[p] == gen) {
                const int32_t w = pf_pool_to_slot[p];
                if (w >= 0 && w < P_cap) {
                    col0 = w * kpool;
                }
            }
        } else {
            col0 = base_chunk + (p * kpool - start_pos);
        }
        if (col0 >= 0 && col0 + kpool <= prefill_kv_len) {
            for (int32_t c = 0; c < kpool; ++c) {
                row[col0 + c] = h_zero;
            }
        }
    }

    // Open tail for query position = start_pos + tile_offset + r
    const int32_t q_pos = start_pos + tile_offset + r;
    const int32_t n_tail = (q_pos + 1) % kpool;
    const int32_t tail_start = (q_pos + 1) - n_tail;
    if (tid < n_tail) {
        const int32_t col = base_chunk + (tail_start + tid - start_pos);
        if (col >= 0 && col < prefill_kv_len) {
            row[col] = h_zero;
        }
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 14b-1: Per-8-Query kv_rows Deduplication (Warp-Aggregated)
// ----------------------------------------------------------------------------
// Eliminates writing/scanning [tile_tokens, 67840] FP16 masks!
// Grid: (n_slices = tile_tokens / 8), Block: 512
// Writes unique pool + open-tail columns into kv_rows[s, 0..u_toks) and records
// slice_meta[s*2 + 0] = n_pool_toks, slice_meta[s*2 + 1] = u_toks.
__global__ void qsa_prefill_tile_kv_rows_dedup_kernel(
    int32_t* __restrict__ kv_rows,              // [n_slices, n_kv_cols]
    int32_t* __restrict__ slice_meta,           // [n_slices * 2]
    const int32_t* __restrict__ topk,           // [tile_tokens, n_top_pool]
    uint32_t* __restrict__ slice_gen,           // [n_slices, max_pools]
    int32_t* __restrict__ slice_u,              // [n_slices, max_pools]
    uint32_t sgen,
    const int32_t* __restrict__ pf_pool_to_slot,// [max_pools]
    const uint32_t* __restrict__ pf_pool_gen,   // [max_pools]
    const uint32_t* __restrict__ pf_gen,        // [1]
    int32_t start_pos,
    int32_t tile_offset,
    int32_t prefill_kv_len,
    int32_t base_chunk,
    int32_t kpool,
    int32_t n_top_pool,
    int32_t P_cap,
    int32_t max_pools,
    int32_t n_kv_cols
) {
    const int32_t s      = static_cast<int32_t>(blockIdx.x);
    const int     tid    = static_cast<int>(threadIdx.x);
    const int     lane   = tid & 31;
    const int32_t r_base = s * 8;

    int32_t*  kv_rows_row   = kv_rows   + static_cast<int64_t>(s) * n_kv_cols;
    uint32_t* slice_gen_row = slice_gen + static_cast<int64_t>(s) * max_pools;
    int32_t*  slice_u_row   = slice_u   + static_cast<int64_t>(s) * max_pools;

    __shared__ uint32_t s_u_pools;
    __shared__ uint32_t s_gen_pf;
    if (tid == 0) {
        s_u_pools = 0u;
        s_gen_pf  = *pf_gen;
    }
    __syncthreads();

    const uint32_t gen_pf      = s_gen_pf;
    const int32_t  prior_pools = (start_pos > 0) ? (start_pos / kpool) : 0;
    const int32_t  total_p     = 8 * n_top_pool;
    const int32_t  total_p_pad = (total_p + 31) & ~31;

    // 1. Deduplicate selected pools across the 8 queries of this slice (pure atomic claims + warp-aggregated atomicAdd)
    for (int32_t idx = tid; idx < total_p_pad; idx += static_cast<int>(blockDim.x)) {
        bool claimed = false;
        int32_t p = -1;
        int32_t col0 = -1;
        if (idx < total_p) {
            const int32_t ql = idx / n_top_pool;
            const int32_t i  = idx - ql * n_top_pool;
            p = topk[static_cast<int64_t>(r_base + ql) * n_top_pool + i];
            if (p >= 0 && p < max_pools) {
                if (p < prior_pools) {
                    if (pf_pool_gen[p] == gen_pf) {
                        const int32_t w = pf_pool_to_slot[p];
                        if (w >= 0 && w < P_cap) col0 = w * kpool;
                    }
                } else {
                    col0 = base_chunk + (p * kpool - start_pos);
                }
                if (col0 >= 0 && col0 + kpool <= prefill_kv_len) {
                    if (atomicExch(&slice_gen_row[p], sgen) != sgen) {
                        claimed = true;
                    }
                }
            }
        }
        const uint32_t wmask = oasis_ballot_32(claimed);
        if (wmask != 0u) {
            const int leader = __ffs(static_cast<int>(wmask)) - 1;
            uint32_t base = 0u;
            if (lane == leader) {
                base = atomicAdd(&s_u_pools, static_cast<uint32_t>(__popc(wmask)));
            }
            base = oasis_shfl_32(base, leader);
            if (claimed) {
                const uint32_t u = base + static_cast<uint32_t>(__popc(wmask & ((1u << lane) - 1u)));
                slice_u_row[p] = static_cast<int32_t>(u);
                const int32_t dst_c0 = static_cast<int32_t>(u) * kpool;
                if (dst_c0 + kpool <= n_kv_cols) {
                    if (kpool == 4 && ((reinterpret_cast<uintptr_t>(kv_rows_row + dst_c0) & 15u) == 0u)) {
                        reinterpret_cast<int4*>(kv_rows_row + dst_c0)[0] = make_int4(col0, col0 + 1, col0 + 2, col0 + 3);
                    } else {
                        for (int32_t c = 0; c < kpool; ++c) {
                            kv_rows_row[dst_c0 + c] = col0 + c;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    // 2. Append unique open-tail columns of the 8 queries (<= 8 + kpool distinct tokens) and publish slice_meta
    if (tid == 0) {
        int32_t n_pool_toks = static_cast<int32_t>(s_u_pools) * kpool;
        if (n_pool_toks > n_kv_cols) n_pool_toks = n_kv_cols;
        int32_t tail_cols[32];
        int32_t nt = 0;
        for (int32_t ql = 0; ql < 8; ++ql) {
            const int32_t q_pos      = start_pos + tile_offset + r_base + ql;
            const int32_t n_tail     = (q_pos + 1) % kpool;
            const int32_t tail_start = (q_pos + 1) - n_tail;
            for (int32_t t = 0; t < n_tail; ++t) {
                const int32_t col = base_chunk + (tail_start + t - start_pos);
                if (col < 0 || col >= prefill_kv_len) continue;
                bool dup = false;
                for (int32_t k = 0; k < nt; ++k) {
                    if (tail_cols[k] == col) { dup = true; break; }
                }
                if (!dup && nt < 32 && n_pool_toks + nt < n_kv_cols) {
                    tail_cols[nt] = col;
                    kv_rows_row[n_pool_toks + nt] = col;
                    ++nt;
                }
            }
        }
        slice_meta[s * 2 + 0] = n_pool_toks;
        slice_meta[s * 2 + 1] = n_pool_toks + nt;
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 14b-2: 32-CTA Parallel kv_rows Padding + Compact FP16 Mask Fill/Scatter
// ----------------------------------------------------------------------------
// Grid: (tile_tokens), Block: 256 (saturates HBM bandwidth with 8x more CTAs than per-slice!)
__global__ void qsa_prefill_tile_kv_rows_mask_kernel(
    int32_t* __restrict__ kv_rows,              // [n_slices, n_kv_cols]
    __half* __restrict__ mask,                  // [tile_tokens, n_kv_cols] == [n_slices, 8, n_kv_cols]
    const int32_t* __restrict__ slice_meta,     // [n_slices * 2]
    const int32_t* __restrict__ topk,           // [tile_tokens, n_top_pool]
    const uint32_t* __restrict__ slice_gen,     // [n_slices, max_pools]
    const int32_t* __restrict__ slice_u,        // [n_slices, max_pools]
    uint32_t sgen,
    int32_t start_pos,
    int32_t tile_offset,
    int32_t base_chunk,
    int32_t kpool,
    int32_t n_top_pool,
    int32_t max_pools,
    int32_t n_kv_cols
) {
    const int32_t r   = static_cast<int32_t>(blockIdx.x);
    const int32_t s   = r >> 3;
    const int32_t ql  = r & 7;
    const int     tid = static_cast<int>(threadIdx.x);

    int32_t*        kv_rows_row   = kv_rows   + static_cast<int64_t>(s) * n_kv_cols;
    __half*         mask_row      = mask      + static_cast<int64_t>(r) * n_kv_cols;
    const uint32_t* slice_gen_row = slice_gen + static_cast<int64_t>(s) * max_pools;
    const int32_t*  slice_u_row   = slice_u   + static_cast<int64_t>(s) * max_pools;
    const int32_t*  topk_row      = topk      + static_cast<int64_t>(r) * n_top_pool;

    const int32_t n_pool_toks = slice_meta[s * 2 + 0];
    const int32_t u_toks      = slice_meta[s * 2 + 1];

    // 1. All 8 CTAs of slice s cooperate to pad kv_rows[s, u_toks..n_kv_cols) with -1
    const int32_t pad_stride = 8 * static_cast<int32_t>(blockDim.x);
    for (int32_t col = u_toks + ql * static_cast<int32_t>(blockDim.x) + tid; col < n_kv_cols; col += pad_stride) {
        kv_rows_row[col] = -1;
    }

    // 2. Fill this query's compact mask row [n_kv_cols] with -inf (128-bit vectorized)
    const __half h_ninf = __float2half(-INFINITY);
    const __half h_zero = __float2half(0.0f);
    if ((n_kv_cols & 7) == 0 && ((reinterpret_cast<uintptr_t>(mask_row) & 15u) == 0u)) {
        __half tmp8[8] = {h_ninf, h_ninf, h_ninf, h_ninf, h_ninf, h_ninf, h_ninf, h_ninf};
        uint4 v_ninf;
        memcpy(&v_ninf, tmp8, sizeof(v_ninf));
        uint4* m8 = reinterpret_cast<uint4*>(mask_row);
        const int32_t n_v8 = n_kv_cols >> 3;
        for (int32_t i = tid; i < n_v8; i += static_cast<int>(blockDim.x)) {
            m8[i] = v_ninf;
        }
    } else {
        for (int32_t i = tid; i < n_kv_cols; i += static_cast<int>(blockDim.x)) {
            mask_row[i] = h_ninf;
        }
    }
    __syncthreads();

    // 3. Scatter 0.0f for query r's selected pools (64-bit vectorized when kpool == 4)
    for (int32_t i = tid; i < n_top_pool; i += static_cast<int>(blockDim.x)) {
        const int32_t p = topk_row[i];
        if (p < 0 || p >= max_pools || slice_gen_row[p] != sgen) continue;
        const int32_t u = slice_u_row[p];
        const int32_t dst_c0 = u * kpool;
        if (dst_c0 + kpool <= n_kv_cols) {
            if (kpool == 4 && ((reinterpret_cast<uintptr_t>(mask_row + dst_c0) & 7u) == 0u)) {
                reinterpret_cast<uint2*>(mask_row + dst_c0)[0] = make_uint2(0u, 0u);
            } else {
                for (int32_t c = 0; c < kpool; ++c) {
                    mask_row[dst_c0 + c] = h_zero;
                }
            }
        }
    }

    // 4. Scatter 0.0f for query r's open-tail tokens
    const int32_t q_pos      = start_pos + tile_offset + r;
    const int32_t n_tail     = (q_pos + 1) % kpool;
    const int32_t tail_start = (q_pos + 1) - n_tail;
    if (tid < n_tail) {
        const int32_t col = base_chunk + (tail_start + tid - start_pos);
        for (int32_t k = n_pool_toks; k < u_toks; ++k) {
            if (kv_rows_row[k] == col) {
                mask_row[k] = h_zero;
                break;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 15: Warm CLOCK Hot Slab from 1-Layer Prefill Cache on Final Chunk
// ----------------------------------------------------------------------------
// Pure HBM->HBM copy so the very first decode/verify step starts at ~95% hit rate!
template <typename HOT_T>
__global__ void qsa_warm_clock_from_prefill_kernel(
    const int32_t* __restrict__ pf_last_topk,   // [n_top_pool]
    const int32_t* __restrict__ pf_pool_to_slot,
    const uint32_t* __restrict__ pf_pool_gen,
    const uint32_t* __restrict__ pf_gen,
    const HOT_T* __restrict__ prefill_k,        // [H_kv, prefill_kv_len, D]
    const HOT_T* __restrict__ prefill_v,
    HOT_T* __restrict__ hot_k,                  // [H_kv, hot_kv_len, D]
    HOT_T* __restrict__ hot_v,
    int32_t* __restrict__ slot_to_pool,         // [W_pages]
    int32_t* __restrict__ pool_to_slot,         // [max_pools]
    uint8_t* __restrict__ slot_ref,             // [W_pages]
    uint32_t* __restrict__ slot_epoch,          // [W_pages]
    int32_t* __restrict__ d_clock_hand,         // [1]
    uint32_t* __restrict__ d_cur_epoch,         // [1]
    int32_t start_pos,
    int32_t base_chunk,
    int32_t H_kv,
    int32_t prefill_kv_len,
    int32_t hot_kv_len,
    int32_t W_pages,
    int32_t P_cap,
    int32_t D,
    int32_t kpool,
    int32_t n_top_pool,
    int32_t max_pools
) {
    // Grid: (n_top_pool, H_kv) AFTER a tiny 1-CTA metadata reset?
    // Even cleaner: run a 1-CTA metadata bind kernel first, then this parallel copy kernel!
    const int32_t i = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (i >= n_top_pool || i >= W_pages || h >= H_kv) return;

    const int32_t p = pf_last_topk[i];
    if (p < 0 || p >= max_pools) return;
    if (slot_to_pool[i] != p) return;  // not bound to slot i

    const int32_t prior_pools = (start_pos > 0) ? (start_pos / kpool) : 0;
    const uint32_t gen = *pf_gen;
    int32_t src_col0 = -1;
    if (p < prior_pools) {
        if (pf_pool_gen[p] == gen) {
            const int32_t pw = pf_pool_to_slot[p];
            if (pw >= 0 && pw < P_cap) src_col0 = pw * kpool;
        }
    } else {
        src_col0 = base_chunk + (p * kpool - start_pos);
    }
    if (src_col0 < 0 || src_col0 + kpool > prefill_kv_len) return;

    const int32_t dst_col0 = i * kpool;
    const int32_t total = kpool * D;
    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total; idx += static_cast<int32_t>(blockDim.x)) {
        const int32_t c = idx / D;
        const int32_t d = idx % D;
        const int64_t s_off = (static_cast<int64_t>(h) * prefill_kv_len + src_col0 + c) * D + d;
        const int64_t d_off = (static_cast<int64_t>(h) * hot_kv_len + dst_col0 + c) * D + d;
        hot_k[d_off] = prefill_k[s_off];
        hot_v[d_off] = prefill_v[s_off];
    }
    (void) pool_to_slot; (void) slot_ref; (void) slot_epoch; (void) d_clock_hand; (void) d_cur_epoch;
}

__global__ void qsa_warm_clock_bind_kernel(
    const int32_t* __restrict__ pf_last_topk,
    const int32_t* __restrict__ pf_pool_to_slot,
    const uint32_t* __restrict__ pf_pool_gen,
    const uint32_t* __restrict__ pf_gen,
    int32_t* __restrict__ slot_to_pool,
    int32_t* __restrict__ pool_to_slot,
    uint8_t* __restrict__ slot_ref,
    uint32_t* __restrict__ slot_epoch,
    int32_t* __restrict__ d_clock_hand,
    uint32_t* __restrict__ d_cur_epoch,
    int32_t start_pos,
    int32_t base_chunk,
    int32_t prefill_kv_len,
    int32_t W_pages,
    int32_t P_cap,
    int32_t kpool,
    int32_t n_top_pool,
    int32_t max_pools
) {
    const int tid = static_cast<int>(threadIdx.x);
    // Clear existing CLOCK bindings cleanly (only W_pages slots!)
    for (int32_t w = tid; w < W_pages; w += static_cast<int>(blockDim.x)) {
        const int32_t old_p = slot_to_pool[w];
        if (old_p >= 0 && old_p < max_pools) {
            pool_to_slot[old_p] = -1;
        }
        slot_to_pool[w] = -1;
        slot_ref[w]     = 0u;
        slot_epoch[w]   = 0u;
    }
    __syncthreads();

    const int32_t prior_pools = (start_pos > 0) ? (start_pos / kpool) : 0;
    const uint32_t gen = *pf_gen;
    const int32_t limit = (n_top_pool < W_pages) ? n_top_pool : W_pages;
    for (int32_t i = tid; i < limit; i += static_cast<int>(blockDim.x)) {
        const int32_t p = pf_last_topk[i];
        if (p < 0 || p >= max_pools) continue;
        // Validate source availability BEFORE binding so a missing source page can never leave stale KV bound!
        int32_t src_col0 = -1;
        if (p < prior_pools) {
            if (pf_pool_gen[p] == gen) {
                const int32_t pw = pf_pool_to_slot[p];
                if (pw >= 0 && pw < P_cap) src_col0 = pw * kpool;
            }
        } else {
            src_col0 = base_chunk + (p * kpool - start_pos);
        }
        if (src_col0 >= 0 && src_col0 + kpool <= prefill_kv_len) {
            slot_to_pool[i] = p;
            pool_to_slot[p] = i;
            slot_ref[i]     = 1u;
        }
    }
    if (tid == 0) {
        *d_clock_hand = (limit < W_pages) ? limit : 0;
        *d_cur_epoch  = 1u;
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 16: Fast Async Rollback (Invalidates pools >= new_len/kpool & clamps d_seq_len)
// ----------------------------------------------------------------------------
__global__ void qsa_fast_rollback_kernel(
    int32_t* __restrict__ d_seq_len_ptr,
    int32_t* __restrict__ d_ring_lo_ptr,
    int32_t* __restrict__ slot_to_pool,
    int32_t* __restrict__ pool_to_slot,
    uint8_t* __restrict__ slot_ref,
    int32_t new_seq_len,
    int32_t kpool,
    int32_t W_pages,
    int32_t max_pools,
    int32_t R_raw,
    bool check_ring_guard
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t cur_len = *d_seq_len_ptr;
    if (cur_len <= new_seq_len) return;

    const int32_t old_rlo = (d_ring_lo_ptr != nullptr) ? *d_ring_lo_ptr : 0;
    const int32_t eff_rlo = (cur_len - R_raw > old_rlo) ? (cur_len - R_raw) : old_rlo;
    // Device-side guard: ensure the retained open-tail pool start [need_lo .. new_seq_len - 1]
    // is still live in the GPU ring (never overwritten by rejected suffix tokens!)
    const int32_t need_lo = (new_seq_len / kpool) * kpool;
    if (check_ring_guard && eff_rlo > need_lo) return;

    const int32_t new_pools = new_seq_len / kpool;
    for (int32_t w = tid; w < W_pages; w += static_cast<int>(blockDim.x)) {
        const int32_t p = slot_to_pool[w];
        if (p >= new_pools) {
            if (p < max_pools) pool_to_slot[p] = -1;
            slot_to_pool[w] = -1;
            slot_ref[w]     = 0u;
        }
    }
    __syncthreads();
    if (tid == 0) {
        *d_seq_len_ptr = new_seq_len;
        // Preserve monotonic ring_lo (NEVER lower it during fast rollback so overwritten slots stay excluded!)
        if (d_ring_lo_ptr != nullptr) {
            *d_ring_lo_ptr = eff_rlo;
        }
    }
}

// ----------------------------------------------------------------------------
// QSA Kernel 17: Sync Truncate Ring Restore (for arbitrary-distance suffix seq_rm)
// ----------------------------------------------------------------------------
template <typename HOT_T, bool USE_WHT4, int D_CONST>
__global__ void qsa_restore_open_tail_rings_kernel(
    const __half* __restrict__ dev_host_raw_f16,
    const int32_t* __restrict__ dev_host_pos_i32,
    const int8_t* __restrict__ dev_host_k_i8,
    const int8_t* __restrict__ dev_host_v_i8,
    const float* __restrict__ dev_host_k_scale,
    const float* __restrict__ dev_host_v_scale,
    const float* __restrict__ wht_signs,
    float* __restrict__ idx_raw_ring,
    int32_t* __restrict__ idx_pos_ring,
    HOT_T* __restrict__ kv_ring_k,
    HOT_T* __restrict__ kv_ring_v,
    int32_t new_seq_len,
    int32_t restore_count,                      // min(new_seq_len, R_raw)
    int32_t H_kv,
    int32_t D,
    int32_t D_idx,
    int32_t max_seq_len,
    int32_t R_raw
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x);
    if (idx >= restore_count) return;
    const int32_t tok_pos = new_seq_len - restore_count + idx;
    if (tok_pos < 0 || tok_pos >= max_seq_len) return;
    const int32_t r_idx = tok_pos % R_raw;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5);

    // Warp 0 restores raw indexer key + M-RoPE pos
    if (warp == 0) {
        const __half* src_raw = dev_host_raw_f16 + static_cast<int64_t>(tok_pos) * D_idx;
        float* dst_raw = idx_raw_ring + static_cast<int64_t>(r_idx) * D_idx;
        for (int32_t d = lane; d < D_idx; d += 32) {
            dst_raw[d] = __half2float(src_raw[d]);
        }
        if (lane < 4 && dev_host_pos_i32 != nullptr) {
            idx_pos_ring[static_cast<int64_t>(r_idx) * 4 + lane] =
                dev_host_pos_i32[static_cast<int64_t>(tok_pos) * 4 + lane];
        }
    }

    // All warps cooperate over H_kv heads to restore FP16/BF16 KV tail ring from host archive
    const int n_warps = static_cast<int>(blockDim.x >> 5);
    for (int32_t h = warp; h < H_kv; h += n_warps) {
        HOT_T* dk = kv_ring_k + (static_cast<int64_t>(h) * R_raw + r_idx) * D;
        HOT_T* dv = kv_ring_v + (static_cast<int64_t>(h) * R_raw + r_idx) * D;
        const int64_t host_tok_idx = static_cast<int64_t>(h) * max_seq_len + tok_pos;
        const float sk = dev_host_k_scale[host_tok_idx];
        const float sv = dev_host_v_scale[host_tok_idx];
        if constexpr (USE_WHT4) {
            const int64_t byte_off = host_tok_idx * (D_CONST / 2);
            dequantize_token_from_wht_int4_warp<HOT_T, D_CONST>(
                reinterpret_cast<const uint8_t*>(dev_host_k_i8) + byte_off,
                reinterpret_cast<const uint8_t*>(dev_host_v_i8) + byte_off,
                sk, sv, wht_signs, dk, dv, lane
            );
        } else {
            const int64_t byte_off = host_tok_idx * D;
            qsa_dequant_token_int8_warp<HOT_T>(
                dev_host_k_i8 + byte_off, dev_host_v_i8 + byte_off, sk, sv, dk, dv, D, lane);
        }
    }
}

// ----------------------------------------------------------------------------
// QSA Dispatch Helpers (HOT_T x HostQuantMode x D_CONST)
// ----------------------------------------------------------------------------
#define OASIS_QSA_DISPATCH_D_WHT4(D_VAL, FN, ...)             \
    do {                                                      \
        switch (D_VAL) {                                      \
            case 64:  FN<HOT_T, true,  64>(__VA_ARGS__); break;  \
            case 128: FN<HOT_T, true, 128>(__VA_ARGS__); break;  \
            case 192: FN<HOT_T, true, 192>(__VA_ARGS__); break;  \
            case 256: FN<HOT_T, true, 256>(__VA_ARGS__); break;  \
            case 320: FN<HOT_T, true, 320>(__VA_ARGS__); break;  \
            case 512: FN<HOT_T, true, 512>(__VA_ARGS__); break;  \
            default: break;                                   \
        }                                                     \
    } while (0)

template <typename HOT_T, bool USE_WHT4, int D_CONST>
static void launch_qsa_append_kv_impl(
    const float* k_cur, const float* v_cur,
    void* kv_ring_k, void* kv_ring_v,
    int8_t* host_k, int8_t* host_v, float* scale_k, float* scale_v,
    const float* wht_signs,
    int32_t* d_seq_len_ptr, int32_t* d_ring_lo_ptr, int32_t eager_start_pos,
    bool read_d_seq_len, bool advance_d_seq_len,
    int32_t slot_batch_idx, int32_t k_per_seq,
    int32_t H_kv, int32_t D, int32_t max_seq_len, int32_t R_raw,
    cudaStream_t stream
) {
    const int64_t items = static_cast<int64_t>(k_per_seq) * H_kv;
    const unsigned int grid = static_cast<unsigned int>((items + 1) / 2);
    qsa_append_kv_tokens_kernel<HOT_T, USE_WHT4, D_CONST><<<grid, 64, 0, stream>>>(
        k_cur, v_cur,
        reinterpret_cast<HOT_T*>(kv_ring_k),
        reinterpret_cast<HOT_T*>(kv_ring_v),
        host_k, host_v, scale_k, scale_v, wht_signs,
        d_seq_len_ptr, d_ring_lo_ptr, eager_start_pos, read_d_seq_len, advance_d_seq_len,
        slot_batch_idx, k_per_seq, H_kv, D, max_seq_len, R_raw
    );
}

static void dispatch_qsa_append_kv(
    const OasisQsaConfig& cfg,
    const float* k_cur, const float* v_cur,
    void* kv_ring_k, void* kv_ring_v,
    int8_t* host_k, int8_t* host_v, float* scale_k, float* scale_v,
    const float* wht_signs,
    int32_t* d_seq_len_ptr, int32_t* d_ring_lo_ptr, int32_t eager_start_pos,
    bool read_d_seq_len, bool advance_d_seq_len,
    int32_t slot_batch_idx, int32_t k_per_seq,
    cudaStream_t stream
) {
    const int32_t R_raw = OasisQsaConfig::kRecentTailRing;
    const bool wht4 = (cfg.host_quant == OasisHostQuantMode::WHT_INT4);
    if (cfg.kv_dtype == OasisGgmlDType::BF16) {
        using HOT_T = oasis_bf16;
        if (wht4) {
            OASIS_QSA_DISPATCH_D_WHT4(cfg.head_dim, launch_qsa_append_kv_impl,
                k_cur, v_cur, kv_ring_k, kv_ring_v, host_k, host_v, scale_k, scale_v, wht_signs,
                d_seq_len_ptr, d_ring_lo_ptr, eager_start_pos, read_d_seq_len, advance_d_seq_len,
                slot_batch_idx, k_per_seq, cfg.n_head_kv, cfg.head_dim, cfg.max_seq_len, R_raw, stream);
        } else {
            launch_qsa_append_kv_impl<HOT_T, false, 0>(
                k_cur, v_cur, kv_ring_k, kv_ring_v, host_k, host_v, scale_k, scale_v, wht_signs,
                d_seq_len_ptr, d_ring_lo_ptr, eager_start_pos, read_d_seq_len, advance_d_seq_len,
                slot_batch_idx, k_per_seq, cfg.n_head_kv, cfg.head_dim, cfg.max_seq_len, R_raw, stream);
        }
    } else {
        using HOT_T = __half;
        if (wht4) {
            OASIS_QSA_DISPATCH_D_WHT4(cfg.head_dim, launch_qsa_append_kv_impl,
                k_cur, v_cur, kv_ring_k, kv_ring_v, host_k, host_v, scale_k, scale_v, wht_signs,
                d_seq_len_ptr, d_ring_lo_ptr, eager_start_pos, read_d_seq_len, advance_d_seq_len,
                slot_batch_idx, k_per_seq, cfg.n_head_kv, cfg.head_dim, cfg.max_seq_len, R_raw, stream);
        } else {
            launch_qsa_append_kv_impl<HOT_T, false, 0>(
                k_cur, v_cur, kv_ring_k, kv_ring_v, host_k, host_v, scale_k, scale_v, wht_signs,
                d_seq_len_ptr, d_ring_lo_ptr, eager_start_pos, read_d_seq_len, advance_d_seq_len,
                slot_batch_idx, k_per_seq, cfg.n_head_kv, cfg.head_dim, cfg.max_seq_len, R_raw, stream);
        }
    }
    if (advance_d_seq_len && !(k_per_seq == 1 && cfg.n_head_kv == 1) && d_seq_len_ptr != nullptr) {
        qsa_advance_seq_len_kernel<<<1, 1, 0, stream>>>(
            d_seq_len_ptr, d_ring_lo_ptr, k_per_seq, !read_d_seq_len, eager_start_pos + k_per_seq,
            R_raw, false, 0);
    }
}

template <typename HOT_T, bool USE_WHT4, int D_CONST>
static void launch_qsa_fill_miss_impl(
    const int32_t* miss_pools, const int32_t* miss_slots, const int32_t* d_miss_count,
    const int32_t* d_seq_len_ptr, const int32_t* d_ring_lo_ptr, int32_t eager_ring_end,
    const void* kv_ring_k, const void* kv_ring_v,
    const int8_t* host_k, const int8_t* host_v, const float* scale_k, const float* scale_v,
    const float* wht_signs,
    void* dst_k, void* dst_v,
    int32_t max_pages, int32_t sm_count, int32_t H_kv, int32_t dst_kv_len, int32_t D, int32_t kpool, int32_t max_seq_len, int32_t R_raw,
    cudaStream_t stream
) {
    // Uncapped grid-stride launch: enough blocks for the worst-case miss count, clamped to 4 waves of
    // CTAs per SM (the in-kernel device miss count makes the surplus blocks exit at once).
    const int64_t grid_cap = 4LL * std::max<int32_t>(1, sm_count);
    int64_t need = 0;
    unsigned int block_x = 0;
    if constexpr (USE_WHT4) {
        block_x = static_cast<unsigned int>(((32 * kpool + 63) / 64) * 64);
        need    = std::max<int32_t>(1, max_pages);
    } else {
        block_x = 256u;
        const int64_t chunks = ((D & 15) == 0) ? (D / 16) : D;
        need = (static_cast<int64_t>(std::max<int32_t>(1, max_pages)) * kpool * chunks + block_x - 1) / block_x;
    }
    const unsigned int grid_x = static_cast<unsigned int>(std::max<int64_t>(1, std::min<int64_t>(need, grid_cap)));
    dim3 grid(grid_x, static_cast<unsigned int>(H_kv));
    dim3 block(block_x);
    qsa_fill_miss_pages_kernel<HOT_T, USE_WHT4, D_CONST><<<grid, block, 0, stream>>>(
        miss_pools, miss_slots, d_miss_count, d_seq_len_ptr, d_ring_lo_ptr, eager_ring_end,
        reinterpret_cast<const HOT_T*>(kv_ring_k),
        reinterpret_cast<const HOT_T*>(kv_ring_v),
        host_k, host_v, scale_k, scale_v, wht_signs,
        reinterpret_cast<HOT_T*>(dst_k),
        reinterpret_cast<HOT_T*>(dst_v),
        H_kv, dst_kv_len, D, kpool, max_seq_len, R_raw
    );
}

static void dispatch_qsa_fill_miss(
    const OasisQsaConfig& cfg,
    const int32_t* miss_pools, const int32_t* miss_slots, const int32_t* d_miss_count,
    const int32_t* d_seq_len_ptr, const int32_t* d_ring_lo_ptr, int32_t eager_ring_end,
    const void* kv_ring_k, const void* kv_ring_v,
    const int8_t* host_k, const int8_t* host_v, const float* scale_k, const float* scale_v,
    const float* wht_signs,
    void* dst_k, void* dst_v,
    int32_t max_pages, int32_t sm_count, int32_t dst_kv_len,
    cudaStream_t stream
) {
    const int32_t R_raw = OasisQsaConfig::kRecentTailRing;
    const bool wht4 = (cfg.host_quant == OasisHostQuantMode::WHT_INT4);
    if (cfg.kv_dtype == OasisGgmlDType::BF16) {
        using HOT_T = oasis_bf16;
        if (wht4) {
            OASIS_QSA_DISPATCH_D_WHT4(cfg.head_dim, launch_qsa_fill_miss_impl,
                miss_pools, miss_slots, d_miss_count, d_seq_len_ptr, d_ring_lo_ptr, eager_ring_end,
                kv_ring_k, kv_ring_v, host_k, host_v, scale_k, scale_v, wht_signs,
                dst_k, dst_v, max_pages, sm_count, cfg.n_head_kv, dst_kv_len, cfg.head_dim, cfg.kpool, cfg.max_seq_len, R_raw, stream);
        } else {
            launch_qsa_fill_miss_impl<HOT_T, false, 0>(
                miss_pools, miss_slots, d_miss_count, d_seq_len_ptr, d_ring_lo_ptr, eager_ring_end,
                kv_ring_k, kv_ring_v, host_k, host_v, scale_k, scale_v, wht_signs,
                dst_k, dst_v, max_pages, sm_count, cfg.n_head_kv, dst_kv_len, cfg.head_dim, cfg.kpool, cfg.max_seq_len, R_raw, stream);
        }
    } else {
        using HOT_T = __half;
        if (wht4) {
            OASIS_QSA_DISPATCH_D_WHT4(cfg.head_dim, launch_qsa_fill_miss_impl,
                miss_pools, miss_slots, d_miss_count, d_seq_len_ptr, d_ring_lo_ptr, eager_ring_end,
                kv_ring_k, kv_ring_v, host_k, host_v, scale_k, scale_v, wht_signs,
                dst_k, dst_v, max_pages, sm_count, cfg.n_head_kv, dst_kv_len, cfg.head_dim, cfg.kpool, cfg.max_seq_len, R_raw, stream);
        } else {
            launch_qsa_fill_miss_impl<HOT_T, false, 0>(
                miss_pools, miss_slots, d_miss_count, d_seq_len_ptr, d_ring_lo_ptr, eager_ring_end,
                kv_ring_k, kv_ring_v, host_k, host_v, scale_k, scale_v, wht_signs,
                dst_k, dst_v, max_pages, sm_count, cfg.n_head_kv, dst_kv_len, cfg.head_dim, cfg.kpool, cfg.max_seq_len, R_raw, stream);
        }
    }
}

template <typename HOT_T, bool USE_WHT4, int D_CONST>
static void launch_qsa_verify_fill_union_impl(
    const int32_t* union_pools, const int32_t* d_union_count,
    const int32_t* pool_to_slot, const int32_t* slot_to_pool,
    const void* hot_k, const void* hot_v,
    const void* kv_ring_k, const void* kv_ring_v,
    const int8_t* host_k, const int8_t* host_v, const float* scale_k, const float* scale_v,
    const float* wht_signs, const int32_t* d_seq_len_after, const int32_t* d_ring_lo_ptr,
    void* verify_k, void* verify_v,
    int32_t H_kv, int32_t hot_kv_len, int32_t verify_kv_len, int32_t W_pages,
    int32_t D, int32_t kpool, int32_t max_seq_len, int32_t R_raw,
    int32_t max_pages, int32_t sm_count,
    cudaStream_t stream
) {
    const int64_t grid_x = std::max<int64_t>(1, std::min<int64_t>(std::max<int32_t>(1, max_pages),
                                                                   4LL * std::max<int32_t>(1, sm_count)));
    dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(H_kv));
    dim3 block(static_cast<unsigned int>(((32 * kpool + 63) / 64) * 64));
    qsa_verify_fill_union_kernel<HOT_T, USE_WHT4, D_CONST><<<grid, block, 0, stream>>>(
        union_pools, d_union_count, pool_to_slot, slot_to_pool,
        reinterpret_cast<const HOT_T*>(hot_k), reinterpret_cast<const HOT_T*>(hot_v),
        reinterpret_cast<const HOT_T*>(kv_ring_k), reinterpret_cast<const HOT_T*>(kv_ring_v),
        host_k, host_v, scale_k, scale_v, wht_signs, d_seq_len_after, d_ring_lo_ptr,
        reinterpret_cast<HOT_T*>(verify_k), reinterpret_cast<HOT_T*>(verify_v),
        H_kv, hot_kv_len, verify_kv_len, W_pages, D, kpool, max_seq_len, R_raw
    );
}

static void dispatch_qsa_verify_fill_union(
    const OasisQsaConfig& cfg,
    const int32_t* union_pools, const int32_t* d_union_count,
    const int32_t* pool_to_slot, const int32_t* slot_to_pool,
    const void* hot_k, const void* hot_v,
    const void* kv_ring_k, const void* kv_ring_v,
    const int8_t* host_k, const int8_t* host_v, const float* scale_k, const float* scale_v,
    const float* wht_signs, const int32_t* d_seq_len_after, const int32_t* d_ring_lo_ptr,
    void* verify_k, void* verify_v,
    int32_t verify_kv_len, int32_t max_pages, int32_t sm_count,
    cudaStream_t stream
) {
    const int32_t R_raw = OasisQsaConfig::kRecentTailRing;
    const bool wht4 = (cfg.host_quant == OasisHostQuantMode::WHT_INT4);
    if (cfg.kv_dtype == OasisGgmlDType::BF16) {
        using HOT_T = oasis_bf16;
        if (wht4) {
            OASIS_QSA_DISPATCH_D_WHT4(cfg.head_dim, launch_qsa_verify_fill_union_impl,
                union_pools, d_union_count, pool_to_slot, slot_to_pool, hot_k, hot_v, kv_ring_k, kv_ring_v,
                host_k, host_v, scale_k, scale_v, wht_signs, d_seq_len_after, d_ring_lo_ptr, verify_k, verify_v,
                cfg.n_head_kv, cfg.hot_kv_len(), verify_kv_len, cfg.hot_pages(), cfg.head_dim, cfg.kpool, cfg.max_seq_len, R_raw, max_pages, sm_count, stream);
        } else {
            launch_qsa_verify_fill_union_impl<HOT_T, false, 0>(
                union_pools, d_union_count, pool_to_slot, slot_to_pool, hot_k, hot_v, kv_ring_k, kv_ring_v,
                host_k, host_v, scale_k, scale_v, wht_signs, d_seq_len_after, d_ring_lo_ptr, verify_k, verify_v,
                cfg.n_head_kv, cfg.hot_kv_len(), verify_kv_len, cfg.hot_pages(), cfg.head_dim, cfg.kpool, cfg.max_seq_len, R_raw, max_pages, sm_count, stream);
        }
    } else {
        using HOT_T = __half;
        if (wht4) {
            OASIS_QSA_DISPATCH_D_WHT4(cfg.head_dim, launch_qsa_verify_fill_union_impl,
                union_pools, d_union_count, pool_to_slot, slot_to_pool, hot_k, hot_v, kv_ring_k, kv_ring_v,
                host_k, host_v, scale_k, scale_v, wht_signs, d_seq_len_after, d_ring_lo_ptr, verify_k, verify_v,
                cfg.n_head_kv, cfg.hot_kv_len(), verify_kv_len, cfg.hot_pages(), cfg.head_dim, cfg.kpool, cfg.max_seq_len, R_raw, max_pages, sm_count, stream);
        } else {
            launch_qsa_verify_fill_union_impl<HOT_T, false, 0>(
                union_pools, d_union_count, pool_to_slot, slot_to_pool, hot_k, hot_v, kv_ring_k, kv_ring_v,
                host_k, host_v, scale_k, scale_v, wht_signs, d_seq_len_after, d_ring_lo_ptr, verify_k, verify_v,
                cfg.n_head_kv, cfg.hot_kv_len(), verify_kv_len, cfg.hot_pages(), cfg.head_dim, cfg.kpool, cfg.max_seq_len, R_raw, max_pages, sm_count, stream);
        }
    }
}

template <typename HOT_T, bool USE_WHT4, int D_CONST>
static void launch_qsa_prefill_copy_chunk_impl(
    const float* k_cur, const float* v_cur,
    const void* kv_ring_k, const void* kv_ring_v,
    const int8_t* host_k, const int8_t* host_v, const float* scale_k, const float* scale_v,
    const float* wht_signs,
    void* prefill_k, void* prefill_v,
    int32_t start_pos, int32_t n_tokens, int32_t base_chunk,
    int32_t H_kv, int32_t prefill_kv_len, int32_t D, int32_t kpool, int32_t max_seq_len, int32_t R_raw,
    const int32_t* d_prev_seq_len, const int32_t* d_ring_lo_ptr, cudaStream_t stream
) {
    const int32_t bnd_tail = (start_pos > 0) ? (start_pos % kpool) : 0;
    dim3 grid(static_cast<unsigned int>((bnd_tail + n_tokens + 1) / 2), static_cast<unsigned int>(H_kv));
    qsa_prefill_copy_chunk_and_bnd_kernel<HOT_T, USE_WHT4, D_CONST><<<grid, 64, 0, stream>>>(
        k_cur, v_cur,
        reinterpret_cast<const HOT_T*>(kv_ring_k), reinterpret_cast<const HOT_T*>(kv_ring_v),
        host_k, host_v, scale_k, scale_v, wht_signs,
        reinterpret_cast<HOT_T*>(prefill_k), reinterpret_cast<HOT_T*>(prefill_v),
        start_pos, n_tokens, base_chunk, H_kv, prefill_kv_len, D, kpool, max_seq_len, R_raw,
        d_prev_seq_len, d_ring_lo_ptr
    );
}

static void dispatch_qsa_prefill_copy_chunk(
    const OasisQsaConfig& cfg,
    const float* k_cur, const float* v_cur,
    const void* kv_ring_k, const void* kv_ring_v,
    const int8_t* host_k, const int8_t* host_v, const float* scale_k, const float* scale_v,
    const float* wht_signs,
    void* prefill_k, void* prefill_v,
    int32_t start_pos, int32_t n_tokens, int32_t base_chunk, int32_t prefill_kv_len,
    const int32_t* d_prev_seq_len, const int32_t* d_ring_lo_ptr, cudaStream_t stream
) {
    const int32_t R_raw = OasisQsaConfig::kRecentTailRing;
    const bool wht4 = (cfg.host_quant == OasisHostQuantMode::WHT_INT4);
    if (cfg.kv_dtype == OasisGgmlDType::BF16) {
        using HOT_T = oasis_bf16;
        if (wht4) {
            OASIS_QSA_DISPATCH_D_WHT4(cfg.head_dim, launch_qsa_prefill_copy_chunk_impl,
                k_cur, v_cur, kv_ring_k, kv_ring_v, host_k, host_v, scale_k, scale_v, wht_signs,
                prefill_k, prefill_v, start_pos, n_tokens, base_chunk, cfg.n_head_kv, prefill_kv_len,
                cfg.head_dim, cfg.kpool, cfg.max_seq_len, R_raw, d_prev_seq_len, d_ring_lo_ptr, stream);
        } else {
            launch_qsa_prefill_copy_chunk_impl<HOT_T, false, 0>(
                k_cur, v_cur, kv_ring_k, kv_ring_v, host_k, host_v, scale_k, scale_v, wht_signs,
                prefill_k, prefill_v, start_pos, n_tokens, base_chunk, cfg.n_head_kv, prefill_kv_len,
                cfg.head_dim, cfg.kpool, cfg.max_seq_len, R_raw, d_prev_seq_len, d_ring_lo_ptr, stream);
        }
    } else {
        using HOT_T = __half;
        if (wht4) {
            OASIS_QSA_DISPATCH_D_WHT4(cfg.head_dim, launch_qsa_prefill_copy_chunk_impl,
                k_cur, v_cur, kv_ring_k, kv_ring_v, host_k, host_v, scale_k, scale_v, wht_signs,
                prefill_k, prefill_v, start_pos, n_tokens, base_chunk, cfg.n_head_kv, prefill_kv_len,
                cfg.head_dim, cfg.kpool, cfg.max_seq_len, R_raw, d_prev_seq_len, d_ring_lo_ptr, stream);
        } else {
            launch_qsa_prefill_copy_chunk_impl<HOT_T, false, 0>(
                k_cur, v_cur, kv_ring_k, kv_ring_v, host_k, host_v, scale_k, scale_v, wht_signs,
                prefill_k, prefill_v, start_pos, n_tokens, base_chunk, cfg.n_head_kv, prefill_kv_len,
                cfg.head_dim, cfg.kpool, cfg.max_seq_len, R_raw, d_prev_seq_len, d_ring_lo_ptr, stream);
        }
    }
}

template <typename HOT_T, bool USE_WHT4, int D_CONST>
static void launch_qsa_restore_rings_impl(
    const void* host_raw_f16, const int32_t* host_pos_i32,
    const int8_t* host_k, const int8_t* host_v, const float* scale_k, const float* scale_v,
    const float* wht_signs,
    float* idx_raw_ring, int32_t* idx_pos_ring, void* kv_ring_k, void* kv_ring_v,
    int32_t new_seq_len, int32_t restore_count,
    int32_t H_kv, int32_t D, int32_t D_idx, int32_t max_seq_len, int32_t R_raw,
    cudaStream_t stream
) {
    if (restore_count <= 0) return;
    int32_t n_warps = std::min<int32_t>(8, std::max<int32_t>(2, H_kv));
    n_warps = (n_warps + 1) & ~1;
    qsa_restore_open_tail_rings_kernel<HOT_T, USE_WHT4, D_CONST><<<static_cast<unsigned int>(restore_count), static_cast<unsigned int>(32 * n_warps), 0, stream>>>(
        reinterpret_cast<const __half*>(host_raw_f16), host_pos_i32,
        host_k, host_v, scale_k, scale_v, wht_signs,
        idx_raw_ring, idx_pos_ring,
        reinterpret_cast<HOT_T*>(kv_ring_k), reinterpret_cast<HOT_T*>(kv_ring_v),
        new_seq_len, restore_count, H_kv, D, D_idx, max_seq_len, R_raw
    );
}

static void dispatch_qsa_restore_rings(
    const OasisQsaConfig& cfg,
    const void* host_raw_f16, const int32_t* host_pos_i32,
    const int8_t* host_k, const int8_t* host_v, const float* scale_k, const float* scale_v,
    const float* wht_signs,
    float* idx_raw_ring, int32_t* idx_pos_ring, void* kv_ring_k, void* kv_ring_v,
    int32_t new_seq_len, int32_t restore_count,
    cudaStream_t stream
) {
    const int32_t R_raw = OasisQsaConfig::kRecentTailRing;
    const bool wht4 = (cfg.host_quant == OasisHostQuantMode::WHT_INT4);
    if (cfg.kv_dtype == OasisGgmlDType::BF16) {
        using HOT_T = oasis_bf16;
        if (wht4) {
            OASIS_QSA_DISPATCH_D_WHT4(cfg.head_dim, launch_qsa_restore_rings_impl,
                host_raw_f16, host_pos_i32, host_k, host_v, scale_k, scale_v, wht_signs,
                idx_raw_ring, idx_pos_ring, kv_ring_k, kv_ring_v, new_seq_len, restore_count,
                cfg.n_head_kv, cfg.head_dim, cfg.head_dim_idx, cfg.max_seq_len, R_raw, stream);
        } else {
            launch_qsa_restore_rings_impl<HOT_T, false, 0>(
                host_raw_f16, host_pos_i32, host_k, host_v, scale_k, scale_v, wht_signs,
                idx_raw_ring, idx_pos_ring, kv_ring_k, kv_ring_v, new_seq_len, restore_count,
                cfg.n_head_kv, cfg.head_dim, cfg.head_dim_idx, cfg.max_seq_len, R_raw, stream);
        }
    } else {
        using HOT_T = __half;
        if (wht4) {
            OASIS_QSA_DISPATCH_D_WHT4(cfg.head_dim, launch_qsa_restore_rings_impl,
                host_raw_f16, host_pos_i32, host_k, host_v, scale_k, scale_v, wht_signs,
                idx_raw_ring, idx_pos_ring, kv_ring_k, kv_ring_v, new_seq_len, restore_count,
                cfg.n_head_kv, cfg.head_dim, cfg.head_dim_idx, cfg.max_seq_len, R_raw, stream);
        } else {
            launch_qsa_restore_rings_impl<HOT_T, false, 0>(
                host_raw_f16, host_pos_i32, host_k, host_v, scale_k, scale_v, wht_signs,
                idx_raw_ring, idx_pos_ring, kv_ring_k, kv_ring_v, new_seq_len, restore_count,
                cfg.n_head_kv, cfg.head_dim, cfg.head_dim_idx, cfg.max_seq_len, R_raw, stream);
        }
    }
}

#undef OASIS_QSA_DISPATCH_D_WHT4

#if OASIS_HIP
static constexpr int kQsaActiveMainEvents = 32;
#else
static constexpr int kQsaActiveMainEvents = 1;
#endif

struct Okq1Header {
    char     magic[8];        // "OKQ1\0\0\0\0"
    uint32_t version;         // 1
    int32_t  n_full_layers;
    int32_t  n_head_kv;
    int32_t  head_dim;
    int32_t  kpool;
    int32_t  head_dim_idx;
    int32_t  n_pos_per_embd;
    int32_t  host_quant;      // OasisHostQuantMode
    int32_t  kv_dtype;        // OasisGgmlDType (F16 or BF16)
    int32_t  seq_len;         // logical token count [0..max_seq_len]
    int32_t  n_pools;         // seq_len / kpool
    uint32_t payload_crc32;   // IEEE 802.3 CRC32 (okvs1_crc32)
    uint64_t payload_bytes;   // exact byte length of payload after header
    uint64_t wht_seed;        // WHT seed
    uint64_t reserved;        // 0
};
static_assert(sizeof(Okq1Header) == 80, "Okq1Header must be exactly 80 bytes");

inline bool okq1_expected_payload_bytes(
    const OasisQsaConfig& cfg,
    int32_t seq_len,
    uint64_t* out_bytes
) noexcept {
    if (!out_bytes || seq_len < 0 || cfg.n_full_layers <= 0 || cfg.n_head_kv <= 0 ||
        cfg.kpool < 2 || cfg.head_dim_idx <= 0 || cfg.host_kv_dim() <= 0) {
        return false;
    }
    if (seq_len == 0) {
        *out_bytes = 0u;
        return true;
    }
    const uint64_t sl   = static_cast<uint64_t>(seq_len);
    const uint64_t np   = static_cast<uint64_t>(seq_len / cfg.kpool);
    const uint64_t L    = static_cast<uint64_t>(cfg.n_full_layers);
    const uint64_t H    = static_cast<uint64_t>(cfg.n_head_kv);
    const uint64_t Di   = static_cast<uint64_t>(cfg.head_dim_idx);
    const uint64_t hkd  = static_cast<uint64_t>(cfg.host_kv_dim());

    auto mul_ok = [](uint64_t a, uint64_t b, uint64_t* res) -> bool {
        if (a != 0 && b > UINT64_MAX / a) return false;
        *res = a * b;
        return true;
    };
    auto add_ok = [](uint64_t a, uint64_t b, uint64_t* res) -> bool {
        if (b > UINT64_MAX - a) return false;
        *res = a + b;
        return true;
    };

    uint64_t pos_bytes = 0, pooled_bytes = 0, raw_idx_bytes = 0, kv_head_bytes = 0, sc_head_bytes = 0;
    if (!mul_ok(sl, 4u * sizeof(int32_t), &pos_bytes)) return false;
    if (!mul_ok(np, Di * sizeof(uint16_t), &pooled_bytes)) return false;
    if (!mul_ok(sl, Di * sizeof(uint16_t), &raw_idx_bytes)) return false;
    if (!mul_ok(sl, hkd, &kv_head_bytes)) return false;
    if (!mul_ok(sl, sizeof(float), &sc_head_bytes)) return false;

    uint64_t per_head_kv = 0, per_head_sc = 0, per_head = 0, all_heads = 0;
    if (!mul_ok(kv_head_bytes, 2u, &per_head_kv)) return false;
    if (!mul_ok(sc_head_bytes, 2u, &per_head_sc)) return false;
    if (!add_ok(per_head_kv, per_head_sc, &per_head)) return false;
    if (!mul_ok(H, per_head, &all_heads)) return false;

    uint64_t per_layer = 0, all_layers = 0, total = 0;
    if (!add_ok(pooled_bytes, raw_idx_bytes, &per_layer)) return false;
    if (!add_ok(per_layer, all_heads, &per_layer)) return false;
    if (!mul_ok(L, per_layer, &all_layers)) return false;
    if (!add_ok(pos_bytes, all_layers, &total)) return false;
    *out_bytes = total;
    return true;
}

}  // anonymous namespace

// ============================================================================
// OasisQsaMultiSlotPool Optional CUDA-Event Stage Profiler (OASISKV_QSA_PROFILE=1)
// ============================================================================
struct OasisQsaMultiSlotPool::QsaProfiler {
    struct ChunkStats {
        int32_t start_pos      = 0;
        int32_t n_tokens       = 0;
        int32_t prefill_kv_len = 0;
        int32_t q_tile         = 0;
        int32_t direct_map     = 0;

        int64_t setup_calls    = 0;
        double  setup_scatter_us    = 0.0;
        double  setup_reset_us      = 0.0;
        double  setup_copy_chunk_us = 0.0;
        double  setup_archive_us    = 0.0;
        double  setup_total_us      = 0.0;

        int64_t tile_calls     = 0;
        double  tile_score_us     = 0.0;
        double  tile_topk_us      = 0.0;
        double  tile_plan_us      = 0.0;
        double  tile_fill_miss_us = 0.0;
        double  tile_mask_us      = 0.0;
        double  tile_total_us     = 0.0;

        int64_t commit_calls   = 0;
        double  commit_advance_us = 0.0;
        double  commit_warm_us    = 0.0;
        double  commit_total_us   = 0.0;

        int64_t fa_calls       = 0;
        double  fa_total_us    = 0.0;
        int64_t fa_q_ne1       = 0;
        int64_t fa_kv_cols     = 0;
        int64_t fa_ne3         = 0;
        int32_t fa_has_kv_rows = 0;
        int32_t fa_n_kv_max    = 0;

        int64_t miss_sum       = 0;
        int32_t miss_max       = 0;

        int64_t tile_prior_union_sum = 0;
        int32_t tile_prior_union_max = 0;
        int64_t tile_total_union_sum = 0;
        int32_t tile_total_union_max = 0;

        int64_t sub8_total_union_sum = 0;
        int32_t sub8_total_union_max = 0;
        int64_t sub8_prior_union_sum = 0;
        int32_t sub8_prior_union_max = 0;
        int64_t sub8_count           = 0;

        int64_t sub16_total_union_sum = 0;
        int32_t sub16_total_union_max = 0;
        int64_t sub16_count           = 0;

        int64_t super128_prior_union_sum = 0;
        int32_t super128_prior_union_max = 0;
        int64_t super128_count           = 0;

        int64_t super256_prior_union_sum = 0;
        int32_t super256_prior_union_max = 0;
        int64_t super256_count           = 0;

        int64_t chunk_prior_union_sum = 0;
        int32_t chunk_prior_union_max = 0;
        int64_t chunk_total_union_sum = 0;
        int32_t chunk_total_union_max = 0;
        int64_t chunk_union_layers    = 0;
    };

    static constexpr int kNumEvents = 10;
    cudaEvent_t ev[kNumEvents] = {};
    bool events_ok = false;

    int32_t max_pools = 0;
    int32_t n_top_pool = 0;
    int32_t kpool = 0;
    int32_t pf_p_cap = 0;

    bool    in_prefill = false;
    int32_t cur_start_pos = -1;
    int32_t cur_layer = -1;

    std::map<int32_t, ChunkStats> chunks;

    // Decode stats
    int64_t dec_calls        = 0;
    int64_t dec_timed_calls  = 0;
    double  dec_scatter_us   = 0.0;
    double  dec_append_kv_us = 0.0;
    double  dec_score_us     = 0.0;
    double  dec_topk_us      = 0.0;
    double  dec_plan_us      = 0.0;
    double  dec_fill_miss_us = 0.0;
    double  dec_tail_mask_us = 0.0;
    double  dec_gather_us    = 0.0;
    double  dec_total_us     = 0.0;
    int64_t dec_miss_sum     = 0;
    int32_t dec_miss_max     = 0;
    int64_t dec_fa_calls     = 0;
    double  dec_fa_total_us  = 0.0;
    int64_t dec_fa_kv_cols   = 0;

    // O(1) stamp arrays for exact union-size tracking across granularities
    std::vector<int32_t>  h_topk;
    std::vector<uint32_t> stamp_tile_prior;
    std::vector<uint32_t> stamp_tile_total;
    std::vector<uint32_t> stamp_sub8_total;
    std::vector<uint32_t> stamp_sub8_prior;
    std::vector<uint32_t> stamp_sub16_total;
    std::vector<uint32_t> stamp_super128;
    std::vector<uint32_t> stamp_super256;
    std::vector<uint32_t> stamp_chunk_prior;
    std::vector<uint32_t> stamp_chunk_total;
    uint32_t gen_tile_prior = 1u;
    uint32_t gen_tile_total = 1u;
    uint32_t gen_sub8_total = 1u;
    uint32_t gen_sub8_prior = 1u;
    uint32_t gen_sub16_total = 1u;
    uint32_t gen_super128   = 1u;
    uint32_t gen_super256   = 1u;
    uint32_t gen_chunk_prior = 1u;
    uint32_t gen_chunk_total = 1u;
    int32_t  acc_super128_q   = 0;
    int32_t  acc_super128_cnt = 0;
    int32_t  acc_super256_q   = 0;
    int32_t  acc_super256_cnt = 0;
    int32_t  acc_chunk_prior_cnt = 0;
    int32_t  acc_chunk_total_cnt = 0;

    static std::mutex g_mu;
    static QsaProfiler* g_active;

    void init(int32_t mp, int32_t ntp, int32_t kp) {
        max_pools  = mp;
        n_top_pool = ntp;
        kpool      = kp;
        events_ok  = true;
        for (int i = 0; i < kNumEvents; ++i) {
            if (cudaEventCreate(&ev[i]) != cudaSuccess) {
                events_ok = false;
                break;
            }
        }
        stamp_tile_prior.assign(static_cast<size_t>(mp), 0u);
        stamp_tile_total.assign(static_cast<size_t>(mp), 0u);
        stamp_sub8_total.assign(static_cast<size_t>(mp), 0u);
        stamp_sub8_prior.assign(static_cast<size_t>(mp), 0u);
        stamp_sub16_total.assign(static_cast<size_t>(mp), 0u);
        stamp_super128.assign(static_cast<size_t>(mp), 0u);
        stamp_super256.assign(static_cast<size_t>(mp), 0u);
        stamp_chunk_prior.assign(static_cast<size_t>(mp), 0u);
        stamp_chunk_total.assign(static_cast<size_t>(mp), 0u);
        std::lock_guard<std::mutex> lk(g_mu);
        g_active = this;
    }

    void teardown() {
        {
            std::lock_guard<std::mutex> lk(g_mu);
            if (g_active == this) g_active = nullptr;
        }
        for (int i = 0; i < kNumEvents; ++i) {
            if (ev[i]) {
                (void) cudaEventDestroy(ev[i]);
                ev[i] = nullptr;
            }
        }
        events_ok = false;
    }

    static double elapsed_us(cudaEvent_t a, cudaEvent_t b) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) return 0.0;
        return static_cast<double>(ms) * 1000.0;
    }

    void begin_chunk_layer(int32_t start_pos, int32_t layer) {
        in_prefill    = true;
        cur_start_pos = start_pos;
        cur_layer     = layer;
        ++gen_super128;
        ++gen_super256;
        ++gen_chunk_prior;
        ++gen_chunk_total;
        acc_super128_q      = 0;
        acc_super128_cnt    = 0;
        acc_super256_q      = 0;
        acc_super256_cnt    = 0;
        acc_chunk_prior_cnt = 0;
        acc_chunk_total_cnt = 0;
    }

    void record_tile_unions(
        ChunkStats& cs,
        const int32_t* d_topk,
        int32_t tile_tokens,
        int32_t prior_pools,
        bool is_last_tile,
        cudaStream_t stream
    ) {
        const size_t n_elems = static_cast<size_t>(tile_tokens) * static_cast<size_t>(n_top_pool);
        if (h_topk.size() < n_elems) h_topk.resize(n_elems);
        if (cudaMemcpyAsync(h_topk.data(), d_topk, n_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return;

        ++gen_tile_prior;
        ++gen_tile_total;
        int32_t tp_cnt = 0;
        int32_t tt_cnt = 0;

        for (int32_t q = 0; q < tile_tokens; ++q) {
            const int32_t* row = h_topk.data() + static_cast<size_t>(q) * static_cast<size_t>(n_top_pool);
            for (int32_t i = 0; i < n_top_pool; ++i) {
                const int32_t p = row[i];
                if (p < 0 || p >= max_pools) continue;
                if (stamp_tile_total[p] != gen_tile_total) {
                    stamp_tile_total[p] = gen_tile_total;
                    ++tt_cnt;
                }
                if (stamp_chunk_total[p] != gen_chunk_total) {
                    stamp_chunk_total[p] = gen_chunk_total;
                    ++acc_chunk_total_cnt;
                }
                if (p < prior_pools) {
                    if (stamp_tile_prior[p] != gen_tile_prior) {
                        stamp_tile_prior[p] = gen_tile_prior;
                        ++tp_cnt;
                    }
                    if (stamp_super128[p] != gen_super128) {
                        stamp_super128[p] = gen_super128;
                        ++acc_super128_cnt;
                    }
                    if (stamp_super256[p] != gen_super256) {
                        stamp_super256[p] = gen_super256;
                        ++acc_super256_cnt;
                    }
                    if (stamp_chunk_prior[p] != gen_chunk_prior) {
                        stamp_chunk_prior[p] = gen_chunk_prior;
                        ++acc_chunk_prior_cnt;
                    }
                }
            }
            ++acc_super128_q;
            if (acc_super128_q == 128) {
                cs.super128_prior_union_sum += acc_super128_cnt;
                if (acc_super128_cnt > cs.super128_prior_union_max) cs.super128_prior_union_max = acc_super128_cnt;
                ++cs.super128_count;
                ++gen_super128;
                acc_super128_q = 0;
                acc_super128_cnt = 0;
            }
            ++acc_super256_q;
            if (acc_super256_q == 256) {
                cs.super256_prior_union_sum += acc_super256_cnt;
                if (acc_super256_cnt > cs.super256_prior_union_max) cs.super256_prior_union_max = acc_super256_cnt;
                ++cs.super256_count;
                ++gen_super256;
                acc_super256_q = 0;
                acc_super256_cnt = 0;
            }
        }

        cs.tile_prior_union_sum += tp_cnt;
        if (tp_cnt > cs.tile_prior_union_max) cs.tile_prior_union_max = tp_cnt;
        cs.tile_total_union_sum += tt_cnt;
        if (tt_cnt > cs.tile_total_union_max) cs.tile_total_union_max = tt_cnt;

        // Per-8-query sub-tiles
        for (int32_t q0 = 0; q0 < tile_tokens; q0 += 8) {
            const int32_t q1 = std::min<int32_t>(tile_tokens, q0 + 8);
            ++gen_sub8_total;
            ++gen_sub8_prior;
            int32_t s8_tot = 0, s8_pri = 0;
            for (int32_t q = q0; q < q1; ++q) {
                const int32_t* row = h_topk.data() + static_cast<size_t>(q) * static_cast<size_t>(n_top_pool);
                for (int32_t i = 0; i < n_top_pool; ++i) {
                    const int32_t p = row[i];
                    if (p < 0 || p >= max_pools) continue;
                    if (stamp_sub8_total[p] != gen_sub8_total) {
                        stamp_sub8_total[p] = gen_sub8_total;
                        ++s8_tot;
                    }
                    if (p < prior_pools && stamp_sub8_prior[p] != gen_sub8_prior) {
                        stamp_sub8_prior[p] = gen_sub8_prior;
                        ++s8_pri;
                    }
                }
            }
            cs.sub8_total_union_sum += s8_tot;
            if (s8_tot > cs.sub8_total_union_max) cs.sub8_total_union_max = s8_tot;
            cs.sub8_prior_union_sum += s8_pri;
            if (s8_pri > cs.sub8_prior_union_max) cs.sub8_prior_union_max = s8_pri;
            ++cs.sub8_count;
        }

        // Per-16-query sub-tiles
        for (int32_t q0 = 0; q0 < tile_tokens; q0 += 16) {
            const int32_t q1 = std::min<int32_t>(tile_tokens, q0 + 16);
            ++gen_sub16_total;
            int32_t s16_tot = 0;
            for (int32_t q = q0; q < q1; ++q) {
                const int32_t* row = h_topk.data() + static_cast<size_t>(q) * static_cast<size_t>(n_top_pool);
                for (int32_t i = 0; i < n_top_pool; ++i) {
                    const int32_t p = row[i];
                    if (p < 0 || p >= max_pools) continue;
                    if (stamp_sub16_total[p] != gen_sub16_total) {
                        stamp_sub16_total[p] = gen_sub16_total;
                        ++s16_tot;
                    }
                }
            }
            cs.sub16_total_union_sum += s16_tot;
            if (s16_tot > cs.sub16_total_union_max) cs.sub16_total_union_max = s16_tot;
            ++cs.sub16_count;
        }

        if (is_last_tile) {
            if (acc_super128_q > 0) {
                cs.super128_prior_union_sum += acc_super128_cnt;
                if (acc_super128_cnt > cs.super128_prior_union_max) cs.super128_prior_union_max = acc_super128_cnt;
                ++cs.super128_count;
                acc_super128_q = 0;
                acc_super128_cnt = 0;
            }
            if (acc_super256_q > 0) {
                cs.super256_prior_union_sum += acc_super256_cnt;
                if (acc_super256_cnt > cs.super256_prior_union_max) cs.super256_prior_union_max = acc_super256_cnt;
                ++cs.super256_count;
                acc_super256_q = 0;
                acc_super256_cnt = 0;
            }
            cs.chunk_prior_union_sum += acc_chunk_prior_cnt;
            if (acc_chunk_prior_cnt > cs.chunk_prior_union_max) cs.chunk_prior_union_max = acc_chunk_prior_cnt;
            cs.chunk_total_union_sum += acc_chunk_total_cnt;
            if (acc_chunk_total_cnt > cs.chunk_total_union_max) cs.chunk_total_union_max = acc_chunk_total_cnt;
            ++cs.chunk_union_layers;
        }
    }

    void dump_json(uint64_t total_dec_hits, uint64_t total_dec_misses) const {
        if (chunks.empty() && dec_calls == 0 && total_dec_hits == 0 && total_dec_misses == 0) {
            return;
        }
        std::string out;
        out.reserve(65536);
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "{\"max_pools\":%d,\"n_top_pool\":%d,\"kpool\":%d,\"pf_p_cap\":%d,",
            max_pools, n_top_pool, kpool, pf_p_cap);
        out += buf;

        // Decode summary
        const double dt = (dec_timed_calls > 0) ? static_cast<double>(dec_timed_calls) : 1.0;
        const double dfa = (dec_fa_calls > 0) ? static_cast<double>(dec_fa_calls) : 1.0;
        const double hr = (total_dec_hits + total_dec_misses > 0)
            ? (static_cast<double>(total_dec_hits) / static_cast<double>(total_dec_hits + total_dec_misses))
            : 0.0;
        std::snprintf(buf, sizeof(buf),
            "\"decode\":{\"calls\":%lld,\"timed_calls\":%lld,"
            "\"scatter_us\":%.2f,\"append_kv_us\":%.2f,\"score_us\":%.2f,\"topk_us\":%.2f,"
            "\"plan_us\":%.2f,\"fill_miss_us\":%.2f,\"tail_mask_us\":%.2f,\"gather_us\":%.2f,\"total_us\":%.2f,"
            "\"miss_mean\":%.2f,\"miss_max\":%d,"
            "\"fa_calls\":%lld,\"fa_per_call_us\":%.2f,\"fa_total_us\":%.2f,\"fa_kv_cols\":%lld,"
            "\"cum_hits\":%llu,\"cum_misses\":%llu,\"hit_rate\":%.5f},",
            (long long) dec_calls, (long long) dec_timed_calls,
            dec_scatter_us / dt, dec_append_kv_us / dt, dec_score_us / dt, dec_topk_us / dt,
            dec_plan_us / dt, dec_fill_miss_us / dt, dec_tail_mask_us / dt, dec_gather_us / dt, dec_total_us / dt,
            static_cast<double>(dec_miss_sum) / dt, dec_miss_max,
            (long long) dec_fa_calls, dec_fa_total_us / dfa, dec_fa_total_us, (long long) dec_fa_kv_cols,
            (unsigned long long) total_dec_hits, (unsigned long long) total_dec_misses, hr);
        out += buf;

        // Aggregate prefill totals (all / direct / clock)
        double tot_setup = 0, tot_score = 0, tot_topk = 0, tot_plan = 0, tot_fill = 0, tot_mask = 0, tot_tile = 0, tot_fa = 0, tot_commit = 0;
        int64_t tot_tiles = 0, tot_fa_calls = 0, tot_misses = 0;
        double clk_setup = 0, clk_score = 0, clk_topk = 0, clk_plan = 0, clk_fill = 0, clk_mask = 0, clk_tile = 0, clk_fa = 0, clk_commit = 0;
        int64_t clk_tiles = 0, clk_fa_calls = 0, clk_misses = 0;
        int32_t clk_miss_max = 0;
        for (const auto& kv : chunks) {
            const auto& c = kv.second;
            tot_setup += c.setup_total_us; tot_score += c.tile_score_us; tot_topk += c.tile_topk_us;
            tot_plan += c.tile_plan_us; tot_fill += c.tile_fill_miss_us; tot_mask += c.tile_mask_us;
            tot_tile += c.tile_total_us; tot_fa += c.fa_total_us; tot_commit += c.commit_total_us;
            tot_tiles += c.tile_calls; tot_fa_calls += c.fa_calls; tot_misses += c.miss_sum;
            if (!c.direct_map) {
                clk_setup += c.setup_total_us; clk_score += c.tile_score_us; clk_topk += c.tile_topk_us;
                clk_plan += c.tile_plan_us; clk_fill += c.tile_fill_miss_us; clk_mask += c.tile_mask_us;
                clk_tile += c.tile_total_us; clk_fa += c.fa_total_us; clk_commit += c.commit_total_us;
                clk_tiles += c.tile_calls; clk_fa_calls += c.fa_calls; clk_misses += c.miss_sum;
                if (c.miss_max > clk_miss_max) clk_miss_max = c.miss_max;
            }
        }
        std::snprintf(buf, sizeof(buf),
            "\"prefill_total_ms\":{\"chunks\":%zu,\"tiles\":%lld,\"fa_calls\":%lld,\"misses\":%lld,"
            "\"setup_ms\":%.3f,\"score_ms\":%.3f,\"topk_ms\":%.3f,\"plan_ms\":%.3f,\"fill_miss_ms\":%.3f,\"mask_ms\":%.3f,\"tile_ms\":%.3f,\"fa_ms\":%.3f,\"commit_ms\":%.3f},",
            chunks.size(), (long long) tot_tiles, (long long) tot_fa_calls, (long long) tot_misses,
            tot_setup / 1000.0, tot_score / 1000.0, tot_topk / 1000.0, tot_plan / 1000.0,
            tot_fill / 1000.0, tot_mask / 1000.0, tot_tile / 1000.0, tot_fa / 1000.0, tot_commit / 1000.0);
        out += buf;

        const double ct = (clk_tiles > 0) ? static_cast<double>(clk_tiles) : 1.0;
        const double cfa = (clk_fa_calls > 0) ? static_cast<double>(clk_fa_calls) : 1.0;
        std::snprintf(buf, sizeof(buf),
            "\"prefill_clock_summary\":{\"tiles\":%lld,\"fa_calls\":%lld,\"miss_mean\":%.2f,\"miss_max\":%d,"
            "\"setup_ms\":%.3f,\"score_ms\":%.3f,\"topk_ms\":%.3f,\"plan_ms\":%.3f,\"fill_miss_ms\":%.3f,\"mask_ms\":%.3f,\"tile_ms\":%.3f,\"fa_ms\":%.3f,\"commit_ms\":%.3f,"
            "\"per_tile_us\":{\"score\":%.2f,\"topk\":%.2f,\"plan\":%.2f,\"fill_miss\":%.2f,\"mask\":%.2f,\"tile_total\":%.2f,\"fa\":%.2f}},",
            (long long) clk_tiles, (long long) clk_fa_calls, static_cast<double>(clk_misses) / ct, clk_miss_max,
            clk_setup / 1000.0, clk_score / 1000.0, clk_topk / 1000.0, clk_plan / 1000.0,
            clk_fill / 1000.0, clk_mask / 1000.0, clk_tile / 1000.0, clk_fa / 1000.0, clk_commit / 1000.0,
            clk_score / ct, clk_topk / ct, clk_plan / ct, clk_fill / ct, clk_mask / ct, clk_tile / ct, clk_fa / cfa);
        out += buf;

        // Per-chunk detail array
        out += "\"chunks\":[";
        bool first = true;
        for (const auto& kv : chunks) {
            const auto& c = kv.second;
            if (!first) out += ",";
            first = false;
            const double tc = (c.tile_calls > 0) ? static_cast<double>(c.tile_calls) : 1.0;
            const double sc = (c.setup_calls > 0) ? static_cast<double>(c.setup_calls) : 1.0;
            const double fc = (c.fa_calls > 0) ? static_cast<double>(c.fa_calls) : 1.0;
            const double s8c = (c.sub8_count > 0) ? static_cast<double>(c.sub8_count) : 1.0;
            const double s16c = (c.sub16_count > 0) ? static_cast<double>(c.sub16_count) : 1.0;
            const double p128c = (c.super128_count > 0) ? static_cast<double>(c.super128_count) : 1.0;
            const double p256c = (c.super256_count > 0) ? static_cast<double>(c.super256_count) : 1.0;
            const double clc = (c.chunk_union_layers > 0) ? static_cast<double>(c.chunk_union_layers) : 1.0;
            std::snprintf(buf, sizeof(buf),
                "{\"start_pos\":%d,\"n_tokens\":%d,\"kv_len\":%d,\"q_tile\":%d,\"direct_map\":%d,"
                "\"layers\":%lld,\"tiles\":%lld,\"fa_calls\":%lld,"
                "\"setup_ms\":%.3f,\"setup_scatter_us\":%.1f,\"setup_reset_us\":%.1f,\"setup_copy_us\":%.1f,\"setup_archive_us\":%.1f,"
                "\"tile_ms\":%.3f,\"score_us\":%.1f,\"topk_us\":%.1f,\"plan_us\":%.1f,\"fill_miss_us\":%.1f,\"mask_us\":%.1f,\"tile_us\":%.1f,"
                "\"fa_ms\":%.3f,\"fa_us\":%.1f,\"fa_q_ne1\":%lld,\"fa_kv_cols\":%lld,\"fa_ne3\":%lld,\"fa_kv_rows\":%d,\"fa_n_kv_max\":%d,"
                "\"commit_ms\":%.3f,"
                "\"miss_mean\":%.1f,\"miss_max\":%d,\"miss_total\":%lld,"
                "\"tile_prior_u_mean\":%.1f,\"tile_prior_u_max\":%d,\"tile_tot_u_mean\":%.1f,\"tile_tot_u_max\":%d,"
                "\"sub8_tot_u_mean\":%.1f,\"sub8_tot_u_max\":%d,\"sub8_pri_u_mean\":%.1f,\"sub8_pri_u_max\":%d,"
                "\"sub16_tot_u_mean\":%.1f,\"sub16_tot_u_max\":%d,"
                "\"s128_pri_u_mean\":%.1f,\"s128_pri_u_max\":%d,"
                "\"s256_pri_u_mean\":%.1f,\"s256_pri_u_max\":%d,"
                "\"chunk_pri_u_mean\":%.1f,\"chunk_pri_u_max\":%d,\"chunk_tot_u_mean\":%.1f,\"chunk_tot_u_max\":%d}",
                c.start_pos, c.n_tokens, c.prefill_kv_len, c.q_tile, c.direct_map,
                (long long) c.setup_calls, (long long) c.tile_calls, (long long) c.fa_calls,
                c.setup_total_us / 1000.0, c.setup_scatter_us / sc, c.setup_reset_us / sc, c.setup_copy_chunk_us / sc, c.setup_archive_us / sc,
                c.tile_total_us / 1000.0, c.tile_score_us / tc, c.tile_topk_us / tc, c.tile_plan_us / tc, c.tile_fill_miss_us / tc, c.tile_mask_us / tc, c.tile_total_us / tc,
                c.fa_total_us / 1000.0, c.fa_total_us / fc, (long long) c.fa_q_ne1, (long long) c.fa_kv_cols, (long long) c.fa_ne3, c.fa_has_kv_rows, c.fa_n_kv_max,
                c.commit_total_us / 1000.0,
                static_cast<double>(c.miss_sum) / tc, c.miss_max, (long long) c.miss_sum,
                static_cast<double>(c.tile_prior_union_sum) / tc, c.tile_prior_union_max,
                static_cast<double>(c.tile_total_union_sum) / tc, c.tile_total_union_max,
                static_cast<double>(c.sub8_total_union_sum) / s8c, c.sub8_total_union_max,
                static_cast<double>(c.sub8_prior_union_sum) / s8c, c.sub8_prior_union_max,
                static_cast<double>(c.sub16_total_union_sum) / s16c, c.sub16_total_union_max,
                static_cast<double>(c.super128_prior_union_sum) / p128c, c.super128_prior_union_max,
                static_cast<double>(c.super256_prior_union_sum) / p256c, c.super256_prior_union_max,
                static_cast<double>(c.chunk_prior_union_sum) / clc, c.chunk_prior_union_max,
                static_cast<double>(c.chunk_total_union_sum) / clc, c.chunk_total_union_max);
            out += buf;
        }
        out += "]}";

        const char* out_path = std::getenv("OASISKV_QSA_PROFILE_OUT");
        if (out_path && out_path[0] != '\0') {
            FILE* f = std::fopen(out_path, "w");
            if (f) {
                std::fwrite(out.data(), 1, out.size(), f);
                std::fputc('\n', f);
                std::fclose(f);
            }
        }
        std::fprintf(stderr, "OASISKV_QSA_PROFILE_JSON: %s\n", out.c_str());
        std::fflush(stderr);
    }
};

std::mutex OasisQsaMultiSlotPool::QsaProfiler::g_mu;
OasisQsaMultiSlotPool::QsaProfiler* OasisQsaMultiSlotPool::QsaProfiler::g_active = nullptr;

bool OasisQsaMultiSlotPool::profile_env_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("OASISKV_QSA_PROFILE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

void OasisQsaMultiSlotPool::profile_record_fa(
    double elapsed_us,
    int64_t q_ne1,
    int64_t kv_cols,
    int64_t ne3,
    bool has_kv_rows,
    int32_t n_kv_max
) noexcept {
    if (!profile_env_enabled()) return;
    std::lock_guard<std::mutex> lk(QsaProfiler::g_mu);
    QsaProfiler* p = QsaProfiler::g_active;
    if (!p) return;
    if (p->in_prefill && p->cur_start_pos >= 0) {
        auto& c = p->chunks[p->cur_start_pos];
        c.fa_calls      += 1;
        c.fa_total_us   += elapsed_us;
        c.fa_q_ne1       = q_ne1;
        c.fa_kv_cols     = kv_cols;
        c.fa_ne3         = ne3;
        c.fa_has_kv_rows = has_kv_rows ? 1 : 0;
        c.fa_n_kv_max    = n_kv_max;
    } else {
        p->dec_fa_calls    += 1;
        p->dec_fa_total_us += elapsed_us;
        p->dec_fa_kv_cols   = kv_cols;
    }
}

// ============================================================================
// OasisQsaMultiSlotPool Host Implementation
// ============================================================================

OasisQsaMultiSlotPool::OasisQsaMultiSlotPool() = default;

OasisQsaMultiSlotPool::~OasisQsaMultiSlotPool() {
    destroy();
}

OasisGgmlStatus OasisQsaMultiSlotPool::set_cuda_error(int cuda_err, const char* context) {
    const cudaError_t e = static_cast<cudaError_t>(cuda_err);
    last_error_ = std::string(context ? context : "CUDA") + ": " + cudaGetErrorString(e);
    return OasisGgmlStatus::CUDA_ERROR;
}

OasisGgmlStatus OasisQsaMultiSlotPool::validate_slot(int32_t slot_id) const {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (slot_id < 0 || slot_id >= n_slots_) return OasisGgmlStatus::OUT_OF_RANGE;
    return OasisGgmlStatus::OK;
}

OasisGgmlMemoryFootprint OasisQsaMultiSlotPool::estimate_memory_footprint(
    const OasisQsaConfig& cfg,
    int32_t n_slots
) noexcept {
    OasisGgmlMemoryFootprint fp{};
    if (cfg.n_full_layers <= 0 || cfg.n_head_kv <= 0 || cfg.head_dim <= 0 ||
        cfg.kpool <= 1 || cfg.max_seq_len <= 0 || n_slots <= 0) {
        return fp;
    }
    const size_t L  = static_cast<size_t>(cfg.n_full_layers);
    const size_t NS = static_cast<size_t>(n_slots);
    const size_t H  = static_cast<size_t>(cfg.n_head_kv);
    const size_t D  = static_cast<size_t>(cfg.head_dim);
    const size_t S  = static_cast<size_t>(cfg.max_seq_len);
    const size_t MP = static_cast<size_t>(cfg.max_pools());
    const size_t WP = static_cast<size_t>(cfg.hot_pages());
    const size_t Di = static_cast<size_t>(cfg.head_dim_idx);
    const size_t R  = static_cast<size_t>(OasisQsaConfig::kRecentTailRing);

    fp.gpu_hot_kv_bytes = L * NS * 2u * static_cast<size_t>(cfg.hot_slab_bytes());
    fp.gpu_index_bytes  = L * NS * MP * Di * sizeof(__half);
    const size_t meta_per_ls =
        static_cast<size_t>(cfg.hot_kv_len()) * sizeof(__half) +  // hot_mask
        R * Di * sizeof(float) +                                   // d_idx_raw_ring
        R * 4u * sizeof(int32_t) +                                 // d_idx_raw_pos_ring
        2u * H * R * D * 2u +                                      // d_kv_tail_ring_k/v
        WP * (sizeof(int32_t) + sizeof(uint8_t) + sizeof(uint32_t)) +
        MP * sizeof(int32_t);                                      // d_pool_to_slot
    fp.gpu_metadata_bytes = L * NS * meta_per_ls;
    fp.gpu_total_bytes    = fp.gpu_hot_kv_bytes + fp.gpu_index_bytes + fp.gpu_metadata_bytes;

    const size_t host_kv_bytes = L * NS * (2u * H * S * static_cast<size_t>(cfg.host_kv_dim()) + 2u * H * S * sizeof(float));
    const size_t host_idx_bytes = L * NS * S * Di * sizeof(__half) + NS * S * 4u * sizeof(int32_t);
    fp.host_pinned_kv_bytes = host_kv_bytes + host_idx_bytes;
    return fp;
}

OasisGgmlStatus OasisQsaMultiSlotPool::init(const OasisQsaConfig& cfg, int32_t n_slots) {
    if (initialized_) destroy();
    last_error_.clear();

    if (n_slots < 1 || n_slots > kMaxSlots) {
        last_error_ = "OasisQsaMultiSlotPool: n_slots must be in [1, 256]";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (cfg.n_full_layers <= 0 || cfg.n_head_q <= 0 || cfg.n_head_kv <= 0 ||
        (cfg.n_head_q % cfg.n_head_kv) != 0 || cfg.head_dim <= 0 || (cfg.head_dim % 32) != 0) {
        last_error_ = "OasisQsaMultiSlotPool: invalid attention geometry";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (cfg.kpool < 2 || cfg.kpool > 16 || cfg.top_k_tokens <= 0 || (cfg.top_k_tokens % cfg.kpool) != 0) {
        last_error_ = "OasisQsaMultiSlotPool: kpool must be in [2, 16] and divide top_k_tokens";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (cfg.n_head_idx < 1 || cfg.n_head_idx > 64 || cfg.head_dim_idx < 32 ||
        cfg.head_dim_idx > 256 || (cfg.head_dim_idx % 32) != 0) {
        last_error_ = "OasisQsaMultiSlotPool: invalid indexer geometry (H_idx in [1,64], D_idx multiple of 32 in [32,256])";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (cfg.max_seq_len < cfg.kpool) {
        last_error_ = "OasisQsaMultiSlotPool: max_seq_len must be >= kpool";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (cfg.kv_dtype != OasisGgmlDType::F16 && cfg.kv_dtype != OasisGgmlDType::BF16) {
        last_error_ = "OasisQsaMultiSlotPool: kv_dtype must be F16 or BF16";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (cfg.host_quant == OasisHostQuantMode::WHT_INT4) {
        const int32_t d = cfg.head_dim;
        if (d != 64 && d != 128 && d != 192 && d != 256 && d != 320 && d != 512) {
            last_error_ = "OasisQsaMultiSlotPool: WHT-INT4 requires head_dim in {64, 128, 192, 256, 320, 512}";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }

    cfg_     = cfg;
    n_slots_ = n_slots;

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) {
        return set_cuda_error(dev_guard.err, "cudaSetDevice(QSA init)");
    }

    int can_map_host = 0;
    cudaError_t err = cudaDeviceGetAttribute(&can_map_host, cudaDevAttrCanMapHostMemory, cfg_.device_id);
    if (err != cudaSuccess) {
        return set_cuda_error(err, "cudaDeviceGetAttribute(CanMapHostMemory)");
    }
    if (can_map_host == 0) {
        last_error_ = "OasisQsaMultiSlotPool requires UVA host-mapped pinned memory (canMapHostMemory == 1)";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    use_uva_ = true;
    sm_count_ = 0;
    {
        int sm = 0;
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, cfg_.device_id) == cudaSuccess && sm > 0) {
            sm_count_ = sm;
        } else {
            sm_count_ = 32;  // conservative fallback: only sizes the grid-stride miss-fill launches
        }
    }
    cc_major_       = 0;
    cc_minor_       = 0;
    wmma_binary_cc_ = 0;
#if !OASIS_HIP
    int32_t dev_cc = 0;
    int32_t dev_cc_min = 0;
    if (cudaDeviceGetAttribute(&dev_cc, cudaDevAttrComputeCapabilityMajor, cfg_.device_id) == cudaSuccess) {
        (void) cudaDeviceGetAttribute(&dev_cc_min, cudaDevAttrComputeCapabilityMinor, cfg_.device_id);
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, qsa_score_pools_tile_wmma_kernel) == cudaSuccess &&
            (attr.binaryVersion >= 70 || attr.ptxVersion >= 70)) {
            cc_major_       = dev_cc;
            cc_minor_       = dev_cc_min;
            wmma_binary_cc_ = std::max(attr.binaryVersion, attr.ptxVersion);
        }
    }
#endif

    if (cfg_.host_quant == OasisHostQuantMode::WHT_INT4) {
        std::vector<float> h_signs;
        OasisGgmlPool::generate_wht_signs(cfg_.head_dim, cfg_.wht_seed, h_signs);
        err = cudaMalloc(&d_wht_signs_, static_cast<size_t>(cfg_.head_dim) * sizeof(float));
        if (err != cudaSuccess) { destroy(); return set_cuda_error(err, "cudaMalloc(qsa d_wht_signs)"); }
        err = cudaMemcpy(d_wht_signs_, h_signs.data(), static_cast<size_t>(cfg_.head_dim) * sizeof(float), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) { destroy(); return set_cuda_error(err, "cudaMemcpy(qsa d_wht_signs)"); }
    }

    const size_t L = static_cast<size_t>(cfg_.n_full_layers);
    const size_t kv_slice_bytes   = static_cast<size_t>(cfg_.hot_slab_bytes());
    const size_t mask_slice_bytes = static_cast<size_t>(cfg_.hot_kv_len()) * sizeof(__half);

    stacked_hot_k_.assign(L, nullptr);
    stacked_hot_v_.assign(L, nullptr);
    stacked_hot_mask_.assign(L, nullptr);
    d_layer_new_pool_ids_.assign(L, nullptr);

    for (size_t l = 0; l < L; ++l) {
        err = cudaMalloc(&stacked_hot_k_[l], static_cast<size_t>(n_slots_) * kv_slice_bytes);
        if (err != cudaSuccess) { destroy(); return set_cuda_error(err, "cudaMalloc(qsa stacked_hot_k)"); }
        err = cudaMalloc(&stacked_hot_v_[l], static_cast<size_t>(n_slots_) * kv_slice_bytes);
        if (err != cudaSuccess) { destroy(); return set_cuda_error(err, "cudaMalloc(qsa stacked_hot_v)"); }
        err = cudaMalloc(&stacked_hot_mask_[l], static_cast<size_t>(n_slots_) * mask_slice_bytes);
        if (err != cudaSuccess) { destroy(); return set_cuda_error(err, "cudaMalloc(qsa stacked_hot_mask)"); }
        err = cudaMemset(stacked_hot_k_[l], 0, static_cast<size_t>(n_slots_) * kv_slice_bytes);
        if (err != cudaSuccess) { destroy(); return set_cuda_error(err, "cudaMemset(qsa stacked_hot_k)"); }
        err = cudaMemset(stacked_hot_v_[l], 0, static_cast<size_t>(n_slots_) * kv_slice_bytes);
        if (err != cudaSuccess) { destroy(); return set_cuda_error(err, "cudaMemset(qsa stacked_hot_v)"); }
    }

    err = cudaMalloc(&d_miss_count_, sizeof(int32_t));
    if (err != cudaSuccess) { destroy(); return set_cuda_error(err, "cudaMalloc(qsa d_miss_count)"); }

    // Pre-size fixed-lifetime decode/verify work scratch so captured CUDA graphs NEVER see freed/reallocated
    // internal pointers even if a 1-token prompt captures a decode graph before any multi-token prefill or verify!
    // - d_layer_new_pool_ids_[L]: fixed at cfg_.max_pools() (~2.5 MiB total at 256K / 10L)
    // - d_scores_scratch_ / d_topk_scratch_: fixed at max(kMaxVerifyTokens, n_slots_) (~8 MiB at 256K for n_slots=1)
    // - d_miss_pools_ / d_miss_slots_: fixed at max(hot_pages, prefill_cache_pages)
    // Prefill uses its own dedicated d_pf_scores_scratch_ / d_pf_topk_scratch_.
    const int32_t init_q_cap   = std::max<int32_t>(kMaxVerifyTokens, n_slots_);
    const int32_t init_new_cap = std::max<int32_t>(
        cfg_.max_pools() + 1,
        n_slots_ * ((kMaxVerifyTokens + cfg_.kpool - 1) / cfg_.kpool));
    OasisGgmlStatus ws = ensure_work_scratch(init_q_cap, init_new_cap);
    if (ws != OasisGgmlStatus::OK) { destroy(); return ws; }

    // Initial external pool_io_scratch (exposed as ggml tensor pointers; may grow eagerly in ensure_pool_io_scratch)
    const int32_t init_io_cap = std::max<int32_t>(kMaxVerifyTokens, n_slots_);
    const int32_t n_planes    = std::max<int32_t>(1, cfg_.n_pos_per_embd);
    err = cudaMalloc(&d_pooled_raw_buf_, static_cast<size_t>(init_io_cap) * cfg_.head_dim_idx * sizeof(float));
    if (err != cudaSuccess) { destroy(); return set_cuda_error(err, "cudaMalloc(qsa d_pooled_raw_buf)"); }
    err = cudaMalloc(&d_new_pool_pos_buf_, static_cast<size_t>(init_io_cap) * n_planes * sizeof(int32_t));
    if (err != cudaSuccess) { destroy(); return set_cuda_error(err, "cudaMalloc(qsa d_new_pool_pos_buf)"); }
    pool_io_cap_ = init_io_cap;

    slots_.resize(static_cast<size_t>(n_slots_));
    initialized_ = true;

    // Eagerly allocate slot 0 (slots 1..n_slots-1 are lazily allocated on first touch, matching OasisGgmlMultiSlotPool)
    ws = ensure_slot_allocated(0, nullptr);
    if (ws != OasisGgmlStatus::OK) { destroy(); return ws; }

    err = cudaStreamSynchronize(nullptr);
    if (err != cudaSuccess) { destroy(); return set_cuda_error(err, "cudaStreamSynchronize(qsa init)"); }

    if (profile_env_enabled()) {
        profiler_ = new QsaProfiler();
        profiler_->init(cfg_.max_pools(), cfg_.n_top_pool(), cfg_.kpool);
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::ensure_work_scratch(int32_t min_q_batch, int32_t min_new_cap) {
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa work_scratch)");

    const int32_t max_pools  = cfg_.max_pools();
    const int32_t n_top_pool = cfg_.n_top_pool();
    const int32_t req_miss   = std::max<int32_t>(cfg_.hot_pages(), cfg_.prefill_cache_pages());

    if (min_q_batch > work_q_cap_) {
        if (d_scores_scratch_ || d_topk_scratch_) {
            // Only reachable for eager multi-slot verify (n_slots > 1); sync before replacing buffers.
            (void) cudaDeviceSynchronize();
        }
        if (d_scores_scratch_) { (void) cudaFree(d_scores_scratch_); d_scores_scratch_ = nullptr; }
        if (d_topk_scratch_)   { (void) cudaFree(d_topk_scratch_);   d_topk_scratch_   = nullptr; }
        work_q_cap_ = 0;

        cudaError_t err = cudaMalloc(&d_scores_scratch_, static_cast<size_t>(min_q_batch) * max_pools * sizeof(float));
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMalloc(qsa d_scores_scratch)");
        err = cudaMalloc(&d_topk_scratch_, static_cast<size_t>(min_q_batch) * n_top_pool * sizeof(int32_t));
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMalloc(qsa d_topk_scratch)");
        work_q_cap_ = min_q_batch;
    }

    if (req_miss > work_miss_cap_) {
        if (d_miss_pools_) { (void) cudaFree(d_miss_pools_); d_miss_pools_ = nullptr; }
        if (d_miss_slots_) { (void) cudaFree(d_miss_slots_); d_miss_slots_ = nullptr; }
        work_miss_cap_ = 0;

        cudaError_t err = cudaMalloc(&d_miss_pools_, static_cast<size_t>(req_miss) * sizeof(int32_t));
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMalloc(qsa d_miss_pools)");
        err = cudaMalloc(&d_miss_slots_, static_cast<size_t>(req_miss) * sizeof(int32_t));
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMalloc(qsa d_miss_slots)");
        work_miss_cap_ = req_miss;
    }

    if (work_new_cap_ == 0) {
        const int32_t fixed_new_cap = std::max<int32_t>(max_pools, min_new_cap);
        for (size_t l = 0; l < d_layer_new_pool_ids_.size(); ++l) {
            cudaError_t err = cudaMalloc(&d_layer_new_pool_ids_[l], static_cast<size_t>(fixed_new_cap) * sizeof(int32_t));
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMalloc(qsa d_layer_new_pool_ids)");
        }
        work_new_cap_ = fixed_new_cap;
    } else if (min_new_cap > work_new_cap_) {
        last_error_ = "OasisQsaMultiSlotPool::ensure_work_scratch: min_new_cap exceeds fixed max_pools capacity";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }

    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::ensure_slot_allocated(int32_t slot_id, cudaStream_t stream) {
    OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    if (slot.allocated) return OasisGgmlStatus::OK;

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa alloc_slot)");

    const size_t L  = static_cast<size_t>(cfg_.n_full_layers);
    const size_t H  = static_cast<size_t>(cfg_.n_head_kv);
    const size_t D  = static_cast<size_t>(cfg_.head_dim);
    const size_t S  = static_cast<size_t>(cfg_.max_seq_len);
    const size_t MP = static_cast<size_t>(cfg_.max_pools());
    const size_t WP = static_cast<size_t>(cfg_.hot_pages());
    const size_t Di = static_cast<size_t>(cfg_.head_dim_idx);
    const size_t R  = static_cast<size_t>(OasisQsaConfig::kRecentTailRing);
    const size_t kv_slice_bytes   = static_cast<size_t>(cfg_.hot_slab_bytes());
    const size_t mask_slice_bytes = static_cast<size_t>(cfg_.hot_kv_len()) * sizeof(__half);

    cudaError_t err = cudaStreamCreateWithFlags(&slot.mut_stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) { free_slot(slot_id); return set_cuda_error(err, "cudaStreamCreateWithFlags(qsa mut_stream)"); }
    err = cudaEventCreateWithFlags(&slot.mut_done_event, cudaEventDisableTiming);
    if (err != cudaSuccess) { free_slot(slot_id); return set_cuda_error(err, "cudaEventCreate(qsa mut_done)"); }
    for (int i = 0; i < kQsaActiveMainEvents; ++i) {
        err = cudaEventCreateWithFlags(&slot.main_done_events[i], cudaEventDisableTiming);
        if (err != cudaSuccess) { free_slot(slot_id); return set_cuda_error(err, "cudaEventCreate(qsa main_done)"); }
        slot.main_done_recorded[i] = false;
    }
    slot.main_done_head = 0;
    slot.main_done_any  = false;

    auto alloc_uva = [&](void** h_ptr, void** d_ptr, size_t bytes, const char* tag) -> bool {
        cudaError_t e = cudaHostAlloc(h_ptr, bytes, cudaHostAllocMapped);
        if (e != cudaSuccess) { set_cuda_error(e, tag); return false; }
        e = cudaHostGetDevicePointer(d_ptr, *h_ptr, 0);
        if (e != cudaSuccess) { set_cuda_error(e, tag); return false; }
        return true;
    };

    if (!alloc_uva(reinterpret_cast<void**>(&slot.host_idx_raw_pos),
                   reinterpret_cast<void**>(&slot.dev_host_idx_raw_pos),
                   S * 4u * sizeof(int32_t), "cudaHostAlloc(qsa host_idx_raw_pos)")) {
        free_slot(slot_id);
        return OasisGgmlStatus::CUDA_ERROR;
    }

    slot.layers.resize(L);
    for (size_t l = 0; l < L; ++l) {
        auto& st = slot.layers[l];
        st.hot_k    = static_cast<uint8_t*>(stacked_hot_k_[l])    + static_cast<size_t>(slot_id) * kv_slice_bytes;
        st.hot_v    = static_cast<uint8_t*>(stacked_hot_v_[l])    + static_cast<size_t>(slot_id) * kv_slice_bytes;
        st.hot_mask = static_cast<uint8_t*>(stacked_hot_mask_[l]) + static_cast<size_t>(slot_id) * mask_slice_bytes;

        if (cudaMalloc(&st.d_idx_pooled,       MP * Di * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&st.d_idx_raw_ring,     R * Di * sizeof(float))   != cudaSuccess ||
            cudaMalloc(&st.d_idx_raw_pos_ring, R * 4u * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&st.d_kv_tail_ring_k,   H * R * D * 2u)           != cudaSuccess ||
            cudaMalloc(&st.d_kv_tail_ring_v,   H * R * D * 2u)           != cudaSuccess ||
            cudaMalloc(&st.d_seq_len,          sizeof(int32_t))          != cudaSuccess ||
            cudaMalloc(&st.d_ring_lo,          sizeof(int32_t))          != cudaSuccess ||
            cudaMalloc(&st.d_slot_to_pool,     WP * sizeof(int32_t))     != cudaSuccess ||
            cudaMalloc(&st.d_pool_to_slot,     MP * sizeof(int32_t))     != cudaSuccess ||
            cudaMalloc(&st.d_slot_ref,         WP * sizeof(uint8_t))     != cudaSuccess ||
            cudaMalloc(&st.d_slot_epoch,       WP * sizeof(uint32_t))    != cudaSuccess ||
            cudaMalloc(&st.d_clock_hand,       sizeof(int32_t))          != cudaSuccess ||
            cudaMalloc(&st.d_cur_epoch,        sizeof(uint32_t))         != cudaSuccess ||
            cudaMalloc(&st.d_hit_counter,      sizeof(uint64_t))         != cudaSuccess ||
            cudaMalloc(&st.d_miss_counter,     sizeof(uint64_t))         != cudaSuccess) {
            err = cudaGetLastError();
            free_slot(slot_id);
            return set_cuda_error(err != cudaSuccess ? err : cudaErrorMemoryAllocation, "cudaMalloc(qsa layer state)");
        }

        const size_t host_kv_bytes = H * S * static_cast<size_t>(cfg_.host_kv_dim());
        const size_t host_sc_bytes = H * S * sizeof(float);
        const size_t host_raw_bytes = S * Di * sizeof(__half);

        if (!alloc_uva(reinterpret_cast<void**>(&st.host_k_i8), reinterpret_cast<void**>(&st.dev_host_k_i8), host_kv_bytes, "cudaHostAlloc(qsa host_k)") ||
            !alloc_uva(reinterpret_cast<void**>(&st.host_v_i8), reinterpret_cast<void**>(&st.dev_host_v_i8), host_kv_bytes, "cudaHostAlloc(qsa host_v)") ||
            !alloc_uva(reinterpret_cast<void**>(&st.host_k_scale), reinterpret_cast<void**>(&st.dev_host_k_scale), host_sc_bytes, "cudaHostAlloc(qsa host_ks)") ||
            !alloc_uva(reinterpret_cast<void**>(&st.host_v_scale), reinterpret_cast<void**>(&st.dev_host_v_scale), host_sc_bytes, "cudaHostAlloc(qsa host_vs)") ||
            !alloc_uva(&st.host_idx_raw_f16, &st.dev_host_idx_raw_f16, host_raw_bytes, "cudaHostAlloc(qsa host_raw)")) {
            free_slot(slot_id);
            return OasisGgmlStatus::CUDA_ERROR;
        }
    }

    slot.allocated = true;
    return reset_slot(slot_id, stream);
}

void OasisQsaMultiSlotPool::free_slot(int32_t slot_id) {
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) return;
    SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    if (slot.mut_stream) {
        (void) cudaStreamSynchronize(slot.mut_stream);
        (void) cudaStreamDestroy(slot.mut_stream);
        slot.mut_stream = nullptr;
    }
    if (slot.mut_done_event)  { (void) cudaEventDestroy(slot.mut_done_event);  slot.mut_done_event  = nullptr; }
    for (int i = 0; i < SlotState::kMainEventRing; ++i) {
        if (slot.main_done_events[i]) {
            (void) cudaEventDestroy(slot.main_done_events[i]);
            slot.main_done_events[i] = nullptr;
        }
        slot.main_done_recorded[i] = false;
    }
    slot.main_done_head = 0;
    slot.main_done_any  = false;
    if (slot.host_idx_raw_pos) { (void) cudaFreeHost(slot.host_idx_raw_pos); slot.host_idx_raw_pos = nullptr; }
    slot.dev_host_idx_raw_pos = nullptr;

    for (auto& st : slot.layers) {
        if (st.d_idx_pooled)       (void) cudaFree(st.d_idx_pooled);
        if (st.d_idx_raw_ring)     (void) cudaFree(st.d_idx_raw_ring);
        if (st.d_idx_raw_pos_ring) (void) cudaFree(st.d_idx_raw_pos_ring);
        if (st.d_kv_tail_ring_k)   (void) cudaFree(st.d_kv_tail_ring_k);
        if (st.d_kv_tail_ring_v)   (void) cudaFree(st.d_kv_tail_ring_v);
        if (st.d_seq_len)          (void) cudaFree(st.d_seq_len);
        if (st.d_ring_lo)          (void) cudaFree(st.d_ring_lo);
        if (st.d_slot_to_pool)     (void) cudaFree(st.d_slot_to_pool);
        if (st.d_pool_to_slot)     (void) cudaFree(st.d_pool_to_slot);
        if (st.d_slot_ref)         (void) cudaFree(st.d_slot_ref);
        if (st.d_slot_epoch)       (void) cudaFree(st.d_slot_epoch);
        if (st.d_clock_hand)       (void) cudaFree(st.d_clock_hand);
        if (st.d_cur_epoch)        (void) cudaFree(st.d_cur_epoch);
        if (st.d_hit_counter)      (void) cudaFree(st.d_hit_counter);
        if (st.d_miss_counter)     (void) cudaFree(st.d_miss_counter);
        if (st.host_k_i8)          (void) cudaFreeHost(st.host_k_i8);
        if (st.host_v_i8)          (void) cudaFreeHost(st.host_v_i8);
        if (st.host_k_scale)       (void) cudaFreeHost(st.host_k_scale);
        if (st.host_v_scale)       (void) cudaFreeHost(st.host_v_scale);
        if (st.host_idx_raw_f16)   (void) cudaFreeHost(st.host_idx_raw_f16);
    }
    slot.layers.clear();
    slot.allocated          = false;
    slot.mut_pending        = false;
    slot.main_done_head     = 0;
    slot.main_done_any      = false;
    slot.mut_joined_stream  = nullptr;
    slot.mut_joined_valid   = false;
    slot.len_bound_valid    = true;
    slot.max_device_seq_len = 0;
    slot.ring_lo_bound      = 0;
}

void OasisQsaMultiSlotPool::destroy() {
    if (!initialized_ && stacked_hot_k_.empty() && slots_.empty() && d_wht_signs_ == nullptr && profiler_ == nullptr) {
        return;
    }
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (profiler_) {
        (void) cudaDeviceSynchronize();
        uint64_t tot_hits = 0, tot_misses = 0;
        for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
            if (!slots_[static_cast<size_t>(s)].allocated) continue;
            for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
                tot_hits   += cumulative_hits(s, l);
                tot_misses += cumulative_misses(s, l);
            }
        }
        profiler_->pf_p_cap = pf_p_cap_;
        profiler_->dump_json(tot_hits, tot_misses);
        profiler_->teardown();
        delete profiler_;
        profiler_ = nullptr;
    }
    initialized_ = false;
    for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
        free_slot(s);
    }
    slots_.clear();

    release_prefill_scratch(nullptr);
    release_verify_scratch(nullptr);

    if (decode_gather_k_)    { (void) cudaFree(decode_gather_k_);    decode_gather_k_    = nullptr; }
    if (decode_gather_v_)    { (void) cudaFree(decode_gather_v_);    decode_gather_v_    = nullptr; }
    if (decode_gather_mask_) { (void) cudaFree(decode_gather_mask_); decode_gather_mask_ = nullptr; }

    if (d_scores_scratch_) { (void) cudaFree(d_scores_scratch_); d_scores_scratch_ = nullptr; }
    if (d_topk_scratch_)   { (void) cudaFree(d_topk_scratch_);   d_topk_scratch_   = nullptr; }
    if (d_miss_pools_)     { (void) cudaFree(d_miss_pools_);     d_miss_pools_     = nullptr; }
    if (d_miss_slots_)     { (void) cudaFree(d_miss_slots_);     d_miss_slots_     = nullptr; }
    if (d_miss_count_)       { (void) cudaFree(d_miss_count_);       d_miss_count_       = nullptr; }
    if (d_pooled_raw_buf_)   { (void) cudaFree(d_pooled_raw_buf_);   d_pooled_raw_buf_   = nullptr; }
    if (d_new_pool_pos_buf_) { (void) cudaFree(d_new_pool_pos_buf_); d_new_pool_pos_buf_ = nullptr; }
    for (auto& ptr : d_layer_new_pool_ids_) {
        if (ptr) { (void) cudaFree(ptr); ptr = nullptr; }
    }
    d_layer_new_pool_ids_.clear();
    work_q_cap_ = work_new_cap_ = pool_io_cap_ = work_miss_cap_ = pf_work_q_cap_ = 0;

    for (auto& p : stacked_hot_k_)    { if (p) (void) cudaFree(p); }
    for (auto& p : stacked_hot_v_)    { if (p) (void) cudaFree(p); }
    for (auto& p : stacked_hot_mask_) { if (p) (void) cudaFree(p); }
    stacked_hot_k_.clear();
    stacked_hot_v_.clear();
    stacked_hot_mask_.clear();

    if (d_wht_signs_) { (void) cudaFree(d_wht_signs_); d_wht_signs_ = nullptr; }
    n_slots_     = 0;
    initialized_ = false;
    use_uva_     = false;
}

OasisGgmlStatus OasisQsaMultiSlotPool::wait_slot_mutation_ready(int32_t slot_id, cudaStream_t stream) {
    SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    if (!slot.allocated || !slot.mut_pending) return OasisGgmlStatus::OK;

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err == cudaSuccess && cap_status == cudaStreamCaptureStatusActive) {
        return OasisGgmlStatus::OK;  // pre_graph_launch already joined before capture/replay
    }

    cudaError_t q = cudaEventQuery(slot.mut_done_event);
    if (q == cudaSuccess) {
        slot.mut_pending       = false;
        slot.mut_joined_stream = nullptr;
        slot.mut_joined_valid  = false;
        return OasisGgmlStatus::OK;
    }
    if (q != cudaErrorNotReady) {
        return set_cuda_error(q, "cudaEventQuery(qsa mut_done_event)");
    }

    const bool is_special_stream =
        (stream == nullptr) ||
        (stream == cudaStreamLegacy) ||
        (stream == cudaStreamPerThread);
    if (is_special_stream || !slot.mut_joined_valid || stream != slot.mut_joined_stream) {
        cudaError_t err = cudaStreamWaitEvent(stream, slot.mut_done_event, 0);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(qsa mut_done_event)");
        if (!slot.mut_joined_valid && !is_special_stream) {
            slot.mut_joined_stream = stream;
            slot.mut_joined_valid  = true;
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::sync_slot_host(int32_t slot_id) {
    SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    if (!slot.allocated) return OasisGgmlStatus::OK;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa sync_slot_host)");

    for (int i = 0; i < kQsaActiveMainEvents; ++i) {
        if (slot.main_done_recorded[i]) {
            cudaError_t err = cudaEventSynchronize(slot.main_done_events[i]);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaEventSynchronize(qsa main_done)");
            slot.main_done_recorded[i] = false;
        }
    }
    slot.main_done_any = false;
    if (slot.mut_pending) {
        cudaError_t err = cudaEventSynchronize(slot.mut_done_event);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaEventSynchronize(qsa mut_done)");
        slot.mut_pending       = false;
        slot.mut_joined_stream = nullptr;
        slot.mut_joined_valid  = false;
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::record_slot_main_done(int32_t slot_id, cudaStream_t stream) {
    SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    if (!slot.allocated) return OasisGgmlStatus::OK;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status == cudaStreamCaptureStatusActive) {
        return OasisGgmlStatus::OK;
    }
#if OASIS_HIP
    const int next = slot.main_done_any ? ((slot.main_done_head + 1) % kQsaActiveMainEvents) : 0;
    if (slot.main_done_recorded[next]) {
        cudaError_t q = cudaEventQuery(slot.main_done_events[next]);
        if (q == cudaErrorNotReady) {
            cudaError_t se = cudaEventSynchronize(slot.main_done_events[next]);
            if (se != cudaSuccess) return set_cuda_error(se, "cudaEventSynchronize(qsa slot main_done ring)");
        } else if (q != cudaSuccess) {
            return set_cuda_error(q, "cudaEventQuery(qsa slot main_done ring)");
        }
        slot.main_done_recorded[next] = false;
    }
    cudaError_t err = cudaEventRecord(slot.main_done_events[next], stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(qsa slot main_done)");
    slot.main_done_recorded[next] = true;
    slot.main_done_head           = next;
    slot.main_done_any            = true;
#else
    cudaError_t err = cudaEventRecord(slot.main_done_events[0], stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(qsa slot main_done)");
    slot.main_done_recorded[0] = true;
    slot.main_done_head        = 0;
    slot.main_done_any         = true;
#endif
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::sync_slot_seq_len_from_device(int32_t slot_id) {
    SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    if (!slot.allocated) return OasisGgmlStatus::OK;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa sync_seq_len)");

    // Fence both main_done_event (ggml's nonblocking compute stream) and any pending mut_done_event!
    OasisGgmlStatus hs = sync_slot_host(slot_id);
    if (hs != OasisGgmlStatus::OK) return hs;

    int32_t max_len = 0;
    int32_t max_rlo = 0;
    for (auto& st : slot.layers) {
        if (st.device_state_dirty) {
            int32_t h_len = 0;
            cudaError_t err = cudaMemcpy(&h_len, st.d_seq_len, sizeof(int32_t), cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy(qsa d_seq_len)");
            st.seq_len            = h_len;
            st.device_state_dirty = false;
        }
        int32_t h_rlo = 0;
        cudaError_t err = cudaMemcpy(&h_rlo, st.d_ring_lo, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy(qsa d_ring_lo)");
        max_len = std::max(max_len, st.seq_len);
        max_rlo = std::max(max_rlo, h_rlo);
    }
    slot.max_device_seq_len = max_len;
    slot.ring_lo_bound      = std::max<int32_t>(0, std::max(max_rlo, max_len - OasisQsaConfig::kRecentTailRing));
    slot.len_bound_valid    = true;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::reset_slot(int32_t slot_id, cudaStream_t main_stream) {
    OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    if (!slot.allocated) return OasisGgmlStatus::OK;

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa reset_slot)");

    // Always fence outstanding compute (which may be on ggml's nonblocking stream!) before resetting.
    cudaStream_t s = main_stream ? main_stream : slot.mut_stream;
    for (int i = 0; i < kQsaActiveMainEvents; ++i) {
        if (!slot.main_done_recorded[i]) continue;
        cudaError_t q = cudaEventQuery(slot.main_done_events[i]);
        if (q == cudaSuccess) {
            slot.main_done_recorded[i] = false;
        } else if (q == cudaErrorNotReady) {
            cudaError_t err = cudaStreamWaitEvent(s, slot.main_done_events[i], 0);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(qsa reset main_done)");
        } else {
            return set_cuda_error(q, "cudaEventQuery(qsa reset main_done)");
        }
    }
    if (slot.mut_pending) {
#if OASIS_HIP
        // HIP documents UB if hipEventRecord is called while an earlier recording of the same event is pending.
        cudaError_t err = cudaEventSynchronize(slot.mut_done_event);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaEventSynchronize(qsa reset hip mut_done)");
        slot.mut_pending       = false;
        slot.mut_joined_stream = nullptr;
        slot.mut_joined_valid  = false;
#else
        cudaError_t err = cudaStreamWaitEvent(s, slot.mut_done_event, 0);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(qsa reset mut_done)");
#endif
    }

    const size_t WP = static_cast<size_t>(cfg_.hot_pages());
    const size_t MP = static_cast<size_t>(cfg_.max_pools());
    for (auto& st : slot.layers) {
        if (cudaMemsetAsync(st.d_seq_len,      0, sizeof(int32_t),        s) != cudaSuccess ||
            cudaMemsetAsync(st.d_ring_lo,      0, sizeof(int32_t),        s) != cudaSuccess ||
            cudaMemsetAsync(st.d_slot_to_pool, 0xFF, WP * sizeof(int32_t), s) != cudaSuccess ||
            cudaMemsetAsync(st.d_pool_to_slot, 0xFF, MP * sizeof(int32_t), s) != cudaSuccess ||
            cudaMemsetAsync(st.d_slot_ref,     0, WP * sizeof(uint8_t),   s) != cudaSuccess ||
            cudaMemsetAsync(st.d_slot_epoch,   0, WP * sizeof(uint32_t),  s) != cudaSuccess ||
            cudaMemsetAsync(st.d_clock_hand,   0, sizeof(int32_t),        s) != cudaSuccess ||
            cudaMemsetAsync(st.d_cur_epoch,    0, sizeof(uint32_t),       s) != cudaSuccess ||
            cudaMemsetAsync(st.d_hit_counter,  0, sizeof(uint64_t),       s) != cudaSuccess ||
            cudaMemsetAsync(st.d_miss_counter, 0, sizeof(uint64_t),       s) != cudaSuccess) {
            return set_cuda_error(cudaGetLastError(), "cudaMemsetAsync(qsa reset_slot)");
        }
        st.seq_len            = 0;
        st.device_state_dirty = false;
    }

    if (main_stream == nullptr) {
        // Synchronous caller (e.g. llama.cpp adapter): ensure reset completes before returning so
        // any subsequent nonblocking compute stream immediately observes clean state with zero race!
        cudaError_t err = cudaStreamSynchronize(s);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(qsa reset_slot)");
        slot.mut_pending        = false;
        for (int i = 0; i < kQsaActiveMainEvents; ++i) {
            slot.main_done_recorded[i] = false;
        }
        slot.main_done_any      = false;
        slot.mut_joined_stream  = nullptr;
        slot.mut_joined_valid   = false;
    } else {
        cudaError_t err = cudaEventRecord(slot.mut_done_event, s);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(qsa reset mut_done)");
        slot.mut_pending        = true;
        slot.mut_joined_stream  = nullptr;
        slot.mut_joined_valid   = false;
    }
    slot.max_device_seq_len = 0;
    slot.ring_lo_bound      = 0;
    slot.len_bound_valid    = true;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::reset_all(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    for (int32_t s = 0; s < n_slots_; ++s) {
        OasisGgmlStatus st = reset_slot(s, main_stream);
        if (st != OasisGgmlStatus::OK) return st;
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::truncate_slot_fast_async(
    int32_t slot_id,
    int32_t new_seq_len,
    int32_t expected_old_seq_len
) {
    OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (new_seq_len < 0) return OasisGgmlStatus::INVALID_ARGUMENT;
    if (new_seq_len == 0) return reset_slot(slot_id, nullptr);

    SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    if (!slot.allocated) return OasisGgmlStatus::OK;

    const int32_t R_raw   = OasisQsaConfig::kRecentTailRing;
    const int32_t need_lo = (new_seq_len / cfg_.kpool) * cfg_.kpool;
    // Fast async rollback is safe iff the retained open-tail pool [need_lo .. new_seq_len - 1]
    // is guaranteed still live in the GPU ring (neither overwritten by the current batch nor by
    // any prior rolled-back suffix, tracked monotonically in slot.ring_lo_bound!).
    const int32_t upper_bound = slot.len_bound_valid
        ? ((expected_old_seq_len >= 0) ? std::max(expected_old_seq_len, slot.max_device_seq_len) : slot.max_device_seq_len)
        : -1;
    const int32_t eff_rlo_bound = (upper_bound >= 0)
        ? std::max<int32_t>(0, std::max(slot.ring_lo_bound, upper_bound - R_raw))
        : INT32_MAX;
    if (!slot.len_bound_valid || upper_bound < 0 || eff_rlo_bound > need_lo) {
        return truncate_slot(slot_id, new_seq_len, nullptr);
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa fast_truncate)");

    if (!slot.main_done_any) {
        // No recorded compute fence: fall back to safe sync truncate
        return truncate_slot(slot_id, new_seq_len, nullptr);
    }
    for (int i = 0; i < kQsaActiveMainEvents; ++i) {
        if (!slot.main_done_recorded[i]) continue;
        cudaError_t q = cudaEventQuery(slot.main_done_events[i]);
        if (q == cudaSuccess) {
            slot.main_done_recorded[i] = false;
        } else if (q == cudaErrorNotReady) {
            cudaError_t err = cudaStreamWaitEvent(slot.mut_stream, slot.main_done_events[i], 0);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(qsa main_done)");
        } else {
            return set_cuda_error(q, "cudaEventQuery(qsa main_done)");
        }
    }
    if (slot.mut_pending) {
#if OASIS_HIP
        // HIP documents UB if hipEventRecord is called while an earlier recording of the same event is pending.
        cudaError_t err = cudaEventSynchronize(slot.mut_done_event);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaEventSynchronize(qsa fast_trunc hip mut_done)");
        slot.mut_pending       = false;
        slot.mut_joined_stream = nullptr;
        slot.mut_joined_valid  = false;
#else
        // Fence any prior pending mutation (e.g. reset_slot recorded on a caller stream) before replacing mut_done_event!
        cudaError_t err = cudaStreamWaitEvent(slot.mut_stream, slot.mut_done_event, 0);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(qsa prior mut_done)");
#endif
    }

    const int32_t WP = cfg_.hot_pages();
    const int32_t MP = cfg_.max_pools();
    for (auto& st : slot.layers) {
        qsa_fast_rollback_kernel<<<1, 256, 0, slot.mut_stream>>>(
            st.d_seq_len, st.d_ring_lo, st.d_slot_to_pool, st.d_pool_to_slot, st.d_slot_ref,
            new_seq_len, cfg_.kpool, WP, MP, R_raw, true /* check_ring_guard */
        );
        st.seq_len            = std::min(st.seq_len, new_seq_len);
        st.device_state_dirty = true;
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "qsa_fast_rollback_kernel");

    err = cudaEventRecord(slot.mut_done_event, slot.mut_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(qsa mut_done)");

    slot.mut_pending        = true;
    slot.mut_joined_stream  = nullptr;
    slot.mut_joined_valid   = false;
    slot.ring_lo_bound      = eff_rlo_bound;  // monotonic: never lower during fast rollback!
    slot.max_device_seq_len = std::min(slot.max_device_seq_len, new_seq_len);
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::truncate_slot(
    int32_t slot_id,
    int32_t new_seq_len,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (new_seq_len < 0) return OasisGgmlStatus::INVALID_ARGUMENT;
    if (new_seq_len == 0) return reset_slot(slot_id, main_stream);

    SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    if (!slot.allocated) return OasisGgmlStatus::OK;

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa truncate_slot)");

    // Fences main_done_event + mut_done_event and refreshes st.seq_len + slot.ring_lo_bound
    OasisGgmlStatus ss = sync_slot_seq_len_from_device(slot_id);
    if (ss != OasisGgmlStatus::OK) return ss;

    cudaStream_t s = main_stream ? main_stream : slot.mut_stream;
    const int32_t WP = cfg_.hot_pages();
    const int32_t MP = cfg_.max_pools();
    const int32_t R_raw = OasisQsaConfig::kRecentTailRing;
    const int32_t need_lo = (new_seq_len / cfg_.kpool) * cfg_.kpool;

    int32_t max_after = 0;
    int32_t max_rlo_after = 0;
    for (auto& st : slot.layers) {
        int32_t cur_rlo = 0;
        cudaError_t rerr = cudaMemcpy(&cur_rlo, st.d_ring_lo, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (rerr != cudaSuccess) return set_cuda_error(rerr, "cudaMemcpy(qsa trunc d_ring_lo)");
        if (st.seq_len <= new_seq_len) {
            max_after     = std::max(max_after, st.seq_len);
            max_rlo_after = std::max(max_rlo_after, cur_rlo);
            continue;
        }
        const int32_t eff_rlo = std::max<int32_t>(cur_rlo, st.seq_len - R_raw);
        // Invalidate CLOCK entries >= new_seq_len / kpool and clamp d_seq_len (unconditionally)
        qsa_fast_rollback_kernel<<<1, 256, 0, s>>>(
            st.d_seq_len, st.d_ring_lo, st.d_slot_to_pool, st.d_pool_to_slot, st.d_slot_ref,
            new_seq_len, cfg_.kpool, WP, MP, R_raw, false /* unconditional */
        );
        if (eff_rlo > need_lo) {
            // Retained open-tail pool fell outside live ring interval: restore full [max(0, new_seq_len - R_raw), new_seq_len)
            const int32_t restore_cnt = std::min<int32_t>(new_seq_len, R_raw);
            const int32_t new_rlo     = new_seq_len - restore_cnt;
            dispatch_qsa_restore_rings(
                cfg_,
                st.dev_host_idx_raw_f16, slot.dev_host_idx_raw_pos,
                st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
                d_wht_signs_,
                st.d_idx_raw_ring, st.d_idx_raw_pos_ring, st.d_kv_tail_ring_k, st.d_kv_tail_ring_v,
                new_seq_len, restore_cnt, s
            );
            qsa_advance_seq_len_kernel<<<1, 1, 0, s>>>(
                st.d_seq_len, st.d_ring_lo, 0, true, new_seq_len, R_raw, true, new_rlo);
            max_rlo_after = std::max(max_rlo_after, new_rlo);
        } else {
            max_rlo_after = std::max(max_rlo_after, eff_rlo);
        }
        st.seq_len            = new_seq_len;
        st.device_state_dirty = false;
        max_after = std::max(max_after, new_seq_len);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "qsa truncate_slot kernels");

    err = cudaStreamSynchronize(s);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(qsa truncate)");

    slot.max_device_seq_len = max_after;
    slot.ring_lo_bound      = std::max<int32_t>(0, max_rlo_after);
    slot.len_bound_valid    = true;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::copy_slot(
    int32_t src_slot,
    int32_t dst_slot,
    int32_t max_copy_len,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_slot(src_slot);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = validate_slot(dst_slot);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (src_slot == dst_slot) {
        if (max_copy_len >= 0) return truncate_slot(dst_slot, max_copy_len, main_stream);
        return OasisGgmlStatus::OK;
    }

    if (!slots_[static_cast<size_t>(src_slot)].allocated) {
        return reset_slot(dst_slot, main_stream);
    }
    vs = ensure_slot_allocated(dst_slot, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    // Fence BOTH src and dst outstanding compute + mutations before reading pinned archives or writing dst!
    vs = sync_slot_seq_len_from_device(src_slot);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = sync_slot_host(dst_slot);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = reset_slot(dst_slot, nullptr);
    if (vs != OasisGgmlStatus::OK) return vs;

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa copy_slot)");

    SlotState& src = slots_[static_cast<size_t>(src_slot)];
    SlotState& dst = slots_[static_cast<size_t>(dst_slot)];
    cudaStream_t s = main_stream ? main_stream : dst.mut_stream;
    if (main_stream != nullptr) {
        cudaError_t serr = cudaStreamSynchronize(main_stream);
        if (serr != cudaSuccess) return set_cuda_error(serr, "cudaStreamSynchronize(qsa copy_slot pre)");
    }

    const int32_t copy_len_raw = (max_copy_len >= 0) ? std::min(src.max_device_seq_len, max_copy_len) : src.max_device_seq_len;
    if (copy_len_raw <= 0) return OasisGgmlStatus::OK;

    std::memcpy(dst.host_idx_raw_pos, src.host_idx_raw_pos, static_cast<size_t>(copy_len_raw) * 4u * sizeof(int32_t));

    const size_t H  = static_cast<size_t>(cfg_.n_head_kv);
    const size_t D  = static_cast<size_t>(cfg_.head_dim);
    const size_t S  = static_cast<size_t>(cfg_.max_seq_len);
    const size_t Di = static_cast<size_t>(cfg_.head_dim_idx);
    const size_t hkd = static_cast<size_t>(cfg_.host_kv_dim());
    const int32_t R_raw = OasisQsaConfig::kRecentTailRing;
    const size_t R = static_cast<size_t>(R_raw);

    int32_t max_dst_len = 0;
    int32_t max_dst_rlo = 0;
    for (size_t l = 0; l < src.layers.size(); ++l) {
        const auto& sl = src.layers[l];
        auto& dl       = dst.layers[l];
        const int32_t len = (max_copy_len >= 0) ? std::min(sl.seq_len, max_copy_len) : sl.seq_len;
        if (len <= 0) continue;

        int32_t src_rlo = 0;
        cudaError_t err = cudaMemcpy(&src_rlo, sl.d_ring_lo, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy(qsa copy src d_ring_lo)");
        src_rlo = std::max<int32_t>(src_rlo, sl.seq_len - R_raw);

        const int32_t n_pools = len / cfg_.kpool;
        if (n_pools > 0) {
            err = cudaMemcpyAsync(dl.d_idx_pooled, sl.d_idx_pooled,
                                  static_cast<size_t>(n_pools) * Di * sizeof(__half),
                                  cudaMemcpyDeviceToDevice, s);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(qsa copy d_idx_pooled)");
        }

        // Host pinned archives (per-head contiguous slices)
        for (size_t h = 0; h < H; ++h) {
            const size_t off_kv = h * S * hkd;
            const size_t off_sc = h * S;
            std::memcpy(dl.host_k_i8 + off_kv, sl.host_k_i8 + off_kv, static_cast<size_t>(len) * hkd);
            std::memcpy(dl.host_v_i8 + off_kv, sl.host_v_i8 + off_kv, static_cast<size_t>(len) * hkd);
            std::memcpy(dl.host_k_scale + off_sc, sl.host_k_scale + off_sc, static_cast<size_t>(len) * sizeof(float));
            std::memcpy(dl.host_v_scale + off_sc, sl.host_v_scale + off_sc, static_cast<size_t>(len) * sizeof(float));
        }
        std::memcpy(dl.host_idx_raw_f16, sl.host_idx_raw_f16, static_cast<size_t>(len) * Di * sizeof(__half));

        const int32_t need_lo = (len / cfg_.kpool) * cfg_.kpool;
        int32_t dst_rlo = 0;
        if (src_rlo <= need_lo) {
            // Preserve exact FP32 raw keys, M-RoPE positions, and FP16/BF16 KV tail ring via D2D copy!
            if (cudaMemcpyAsync(dl.d_idx_raw_ring, sl.d_idx_raw_ring, R * Di * sizeof(float), cudaMemcpyDeviceToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(dl.d_idx_raw_pos_ring, sl.d_idx_raw_pos_ring, R * 4u * sizeof(int32_t), cudaMemcpyDeviceToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(dl.d_kv_tail_ring_k, sl.d_kv_tail_ring_k, H * R * D * 2u, cudaMemcpyDeviceToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(dl.d_kv_tail_ring_v, sl.d_kv_tail_ring_v, H * R * D * 2u, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                return set_cuda_error(cudaGetLastError(), "cudaMemcpyAsync(qsa copy live rings)");
            }
            dst_rlo = std::max<int32_t>(0, src_rlo);
        } else {
            // Prefix copy before src's live ring window: reconstruct tail ring from pinned archive
            const int32_t restore_cnt = std::min<int32_t>(len, R_raw);
            dst_rlo = len - restore_cnt;
            dispatch_qsa_restore_rings(
                cfg_,
                dl.dev_host_idx_raw_f16, dst.dev_host_idx_raw_pos,
                dl.dev_host_k_i8, dl.dev_host_v_i8, dl.dev_host_k_scale, dl.dev_host_v_scale,
                d_wht_signs_,
                dl.d_idx_raw_ring, dl.d_idx_raw_pos_ring, dl.d_kv_tail_ring_k, dl.d_kv_tail_ring_v,
                len, restore_cnt, s
            );
        }

        qsa_advance_seq_len_kernel<<<1, 1, 0, s>>>(dl.d_seq_len, dl.d_ring_lo, 0, true, len, R_raw, true, dst_rlo);
        dl.seq_len            = len;
        dl.device_state_dirty = false;
        max_dst_len = std::max(max_dst_len, len);
        max_dst_rlo = std::max(max_dst_rlo, dst_rlo);
    }

    cudaError_t err = cudaStreamSynchronize(s);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(qsa copy_slot post)");
    dst.max_device_seq_len = max_dst_len;
    dst.ring_lo_bound      = std::max<int32_t>(0, max_dst_rlo);
    dst.len_bound_valid    = true;
    return OasisGgmlStatus::OK;
}

// ----------------------------------------------------------------------------
// Per-slot OKQ1 v1 Prompt-Cache Snapshots (fail-closed CRC32, portable with Metal)
// ----------------------------------------------------------------------------
OasisGgmlStatus OasisQsaMultiSlotPool::export_slot_state_size(
    int32_t slot_id,
    size_t* out_size,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (!out_size) {
        last_error_ = "OasisQsaMultiSlotPool::export_slot_state_size: out_size is null";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    const SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    if (!slot.allocated) {
        *out_size = sizeof(Okq1Header);
        return OasisGgmlStatus::OK;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa export_size)");
    if (main_stream != nullptr) {
        cudaError_t serr = cudaStreamSynchronize(main_stream);
        if (serr != cudaSuccess) return set_cuda_error(serr, "cudaStreamSynchronize(qsa export_size)");
    }
    OasisGgmlStatus ss = sync_slot_seq_len_from_device(slot_id);
    if (ss != OasisGgmlStatus::OK) return ss;

    const int32_t seq_len = slot.layers.empty() ? 0 : slot.layers[0].seq_len;
    for (const auto& st : slot.layers) {
        if (st.seq_len != seq_len) {
            last_error_ = "OasisQsaMultiSlotPool::export_slot_state_size: inconsistent layer seq_len";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }
    if (seq_len < 0 || seq_len > cfg_.max_seq_len) {
        last_error_ = "OasisQsaMultiSlotPool::export_slot_state_size: seq_len out of range";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }

    uint64_t payload_bytes = 0;
    if (!okq1_expected_payload_bytes(cfg_, seq_len, &payload_bytes) ||
        payload_bytes > static_cast<uint64_t>(SIZE_MAX) - sizeof(Okq1Header)) {
        last_error_ = "OasisQsaMultiSlotPool::export_slot_state_size: size overflow";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }
    *out_size = sizeof(Okq1Header) + static_cast<size_t>(payload_bytes);
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::export_slot_state_into(
    int32_t slot_id,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (!out_buf || !out_written) {
        last_error_ = "OasisQsaMultiSlotPool::export_slot_state_into: null output buffer or pointer";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    *out_written = 0;

    const SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    int32_t seq_len = 0;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa export_into)");

    if (slot.allocated) {
        if (main_stream != nullptr) {
            cudaError_t serr = cudaStreamSynchronize(main_stream);
            if (serr != cudaSuccess) return set_cuda_error(serr, "cudaStreamSynchronize(qsa export_into)");
        }
        OasisGgmlStatus ss = sync_slot_seq_len_from_device(slot_id);
        if (ss != OasisGgmlStatus::OK) return ss;

        seq_len = slot.layers.empty() ? 0 : slot.layers[0].seq_len;
        for (const auto& st : slot.layers) {
            if (st.seq_len != seq_len) {
                last_error_ = "OasisQsaMultiSlotPool::export_slot_state_into: inconsistent layer seq_len";
                return OasisGgmlStatus::INVALID_ARGUMENT;
            }
        }
        if (seq_len < 0 || seq_len > cfg_.max_seq_len) {
            last_error_ = "OasisQsaMultiSlotPool::export_slot_state_into: seq_len out of range";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
    }

    uint64_t payload_bytes = 0;
    if (!okq1_expected_payload_bytes(cfg_, seq_len, &payload_bytes) ||
        payload_bytes > static_cast<uint64_t>(SIZE_MAX) - sizeof(Okq1Header)) {
        last_error_ = "OasisQsaMultiSlotPool::export_slot_state_into: size overflow";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }
    const size_t total_bytes = sizeof(Okq1Header) + static_cast<size_t>(payload_bytes);
    if (out_cap < total_bytes) {
        last_error_ = "OasisQsaMultiSlotPool::export_slot_state_into: output buffer too small";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }

    const int32_t n_pools = seq_len / cfg_.kpool;
    uint8_t* ptr = out_buf + sizeof(Okq1Header);

    if (seq_len > 0) {
        const size_t H   = static_cast<size_t>(cfg_.n_head_kv);
        const size_t S   = static_cast<size_t>(cfg_.max_seq_len);
        const size_t Di  = static_cast<size_t>(cfg_.head_dim_idx);
        const size_t hkd = static_cast<size_t>(cfg_.host_kv_dim());
        const size_t sl  = static_cast<size_t>(seq_len);
        const size_t np  = static_cast<size_t>(n_pools);

        // 1. Shared M-RoPE 4-plane position table [seq_len, 4]
        const size_t pos_bytes = sl * 4u * sizeof(int32_t);
        std::memcpy(ptr, slot.host_idx_raw_pos, pos_bytes);
        ptr += pos_bytes;

        const size_t pooled_bytes  = np * Di * sizeof(uint16_t);
        const size_t raw_idx_bytes = sl * Di * sizeof(uint16_t);
        const size_t kv_head_bytes = sl * hkd;
        const size_t sc_head_bytes = sl * sizeof(float);

        // 2. Per-layer pooled indexer keys (D2H) + raw indexer keys + per-head quantized K/V & scales
        for (size_t l = 0; l < slot.layers.size(); ++l) {
            const auto& st = slot.layers[l];
            if (pooled_bytes > 0) {
                cudaError_t err = cudaMemcpy(ptr, st.d_idx_pooled, pooled_bytes, cudaMemcpyDeviceToHost);
                if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy(qsa export d_idx_pooled)");
                ptr += pooled_bytes;
            }
            std::memcpy(ptr, st.host_idx_raw_f16, raw_idx_bytes);
            ptr += raw_idx_bytes;

            for (size_t h = 0; h < H; ++h) {
                const size_t off_kv = h * S * hkd;
                const size_t off_sc = h * S;
                std::memcpy(ptr, st.host_k_i8 + off_kv, kv_head_bytes);
                ptr += kv_head_bytes;
                std::memcpy(ptr, st.host_v_i8 + off_kv, kv_head_bytes);
                ptr += kv_head_bytes;
                std::memcpy(ptr, st.host_k_scale + off_sc, sc_head_bytes);
                ptr += sc_head_bytes;
                std::memcpy(ptr, st.host_v_scale + off_sc, sc_head_bytes);
                ptr += sc_head_bytes;
            }
        }
    }

    Okq1Header hdr{};
    std::memcpy(hdr.magic, "OKQ1\0\0\0\0", 8);
    hdr.version        = 1u;
    hdr.n_full_layers  = cfg_.n_full_layers;
    hdr.n_head_kv      = cfg_.n_head_kv;
    hdr.head_dim       = cfg_.head_dim;
    hdr.kpool          = cfg_.kpool;
    hdr.head_dim_idx   = cfg_.head_dim_idx;
    hdr.n_pos_per_embd = cfg_.n_pos_per_embd;
    hdr.host_quant     = static_cast<int32_t>(cfg_.host_quant);
    hdr.kv_dtype       = static_cast<int32_t>(cfg_.kv_dtype);
    hdr.seq_len        = seq_len;
    hdr.n_pools        = n_pools;
    hdr.payload_crc32  = okvs1_crc32(out_buf + sizeof(Okq1Header), static_cast<size_t>(payload_bytes));
    hdr.payload_bytes  = payload_bytes;
    hdr.wht_seed       = cfg_.wht_seed;
    hdr.reserved       = 0u;
    std::memcpy(out_buf, &hdr, sizeof(Okq1Header));

    *out_written = total_bytes;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::export_slot_state(
    int32_t slot_id,
    std::vector<uint8_t>& out_bytes,
    cudaStream_t main_stream
) {
    size_t need = 0;
    OasisGgmlStatus st = export_slot_state_size(slot_id, &need, main_stream);
    if (st != OasisGgmlStatus::OK) return st;
    out_bytes.resize(need);
    size_t written = 0;
    st = export_slot_state_into(slot_id, out_bytes.data(), out_bytes.size(), &written, main_stream);
    if (st != OasisGgmlStatus::OK) {
        out_bytes.clear();
        return st;
    }
    out_bytes.resize(written);
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::import_slot_state(
    int32_t slot_id,
    const uint8_t* data,
    size_t size,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (!data || size < sizeof(Okq1Header)) {
        last_error_ = "OasisQsaMultiSlotPool::import_slot_state: buffer too small for OKQ1 header";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    // Fail-closed validation BEFORE modifying any slot state
    Okq1Header hdr{};
    std::memcpy(&hdr, data, sizeof(Okq1Header));
    if (std::memcmp(hdr.magic, "OKQ1\0\0\0\0", 8) != 0) {
        last_error_ = "OasisQsaMultiSlotPool::import_slot_state: invalid OKQ1 magic";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (hdr.version != 1u) {
        last_error_ = "OasisQsaMultiSlotPool::import_slot_state: unsupported OKQ1 version";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (hdr.n_full_layers  != cfg_.n_full_layers ||
        hdr.n_head_kv      != cfg_.n_head_kv ||
        hdr.head_dim       != cfg_.head_dim ||
        hdr.kpool          != cfg_.kpool ||
        hdr.head_dim_idx   != cfg_.head_dim_idx ||
        hdr.n_pos_per_embd != cfg_.n_pos_per_embd ||
        hdr.host_quant     != static_cast<int32_t>(cfg_.host_quant) ||
        hdr.kv_dtype       != static_cast<int32_t>(cfg_.kv_dtype) ||
        hdr.wht_seed       != cfg_.wht_seed ||
        hdr.reserved       != 0u) {
        last_error_ = "OasisQsaMultiSlotPool::import_slot_state: geometry, WHT seed, or quantization mismatch";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (hdr.seq_len < 0 || hdr.seq_len > cfg_.max_seq_len) {
        last_error_ = "OasisQsaMultiSlotPool::import_slot_state: seq_len out of range";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }
    if (hdr.n_pools != hdr.seq_len / cfg_.kpool) {
        last_error_ = "OasisQsaMultiSlotPool::import_slot_state: n_pools does not match seq_len / kpool";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    uint64_t expected_payload = 0;
    if (!okq1_expected_payload_bytes(cfg_, hdr.seq_len, &expected_payload)) {
        last_error_ = "OasisQsaMultiSlotPool::import_slot_state: payload size overflow";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }
    const uint64_t avail_payload = static_cast<uint64_t>(size - sizeof(Okq1Header));
    if (hdr.payload_bytes != avail_payload || hdr.payload_bytes != expected_payload) {
        last_error_ = "OasisQsaMultiSlotPool::import_slot_state: payload size mismatch";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const uint8_t* payload = data + sizeof(Okq1Header);
    const uint32_t got_crc = okvs1_crc32(payload, static_cast<size_t>(hdr.payload_bytes));
    if (got_crc != hdr.payload_crc32) {
        last_error_ = "OasisQsaMultiSlotPool::import_slot_state: CRC32 mismatch (corrupted OKQ1 payload)";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa import)");
    if (main_stream != nullptr) {
        cudaError_t serr = cudaStreamSynchronize(main_stream);
        if (serr != cudaSuccess) return set_cuda_error(serr, "cudaStreamSynchronize(qsa import pre)");
    }

    if (hdr.seq_len == 0) {
        if (slots_[static_cast<size_t>(slot_id)].allocated) {
            return reset_slot(slot_id, nullptr);
        }
        return OasisGgmlStatus::OK;
    }

    vs = ensure_slot_allocated(slot_id, nullptr);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = sync_slot_host(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = reset_slot(slot_id, nullptr);
    if (vs != OasisGgmlStatus::OK) return vs;

    SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    cudaStream_t s = main_stream ? main_stream : slot.mut_stream;

    const size_t H   = static_cast<size_t>(cfg_.n_head_kv);
    const size_t S   = static_cast<size_t>(cfg_.max_seq_len);
    const size_t Di  = static_cast<size_t>(cfg_.head_dim_idx);
    const size_t hkd = static_cast<size_t>(cfg_.host_kv_dim());
    const size_t sl  = static_cast<size_t>(hdr.seq_len);
    const size_t np  = static_cast<size_t>(hdr.n_pools);
    const int32_t R_raw       = OasisQsaConfig::kRecentTailRing;
    const int32_t restore_cnt = std::min<int32_t>(hdr.seq_len, R_raw);
    const int32_t new_rlo     = hdr.seq_len - restore_cnt;

    const uint8_t* ptr = payload;

    // 1. Shared M-RoPE 4-plane position table [seq_len, 4]
    const size_t pos_bytes = sl * 4u * sizeof(int32_t);
    std::memcpy(slot.host_idx_raw_pos, ptr, pos_bytes);
    ptr += pos_bytes;

    const size_t pooled_bytes  = np * Di * sizeof(uint16_t);
    const size_t raw_idx_bytes = sl * Di * sizeof(uint16_t);
    const size_t kv_head_bytes = sl * hkd;
    const size_t sc_head_bytes = sl * sizeof(float);

    // 2. Per-layer pooled indexer keys (H2D) + raw indexer keys + host KV archives + GPU tail ring restore
    for (size_t l = 0; l < slot.layers.size(); ++l) {
        auto& st = slot.layers[l];
        if (pooled_bytes > 0) {
            cudaError_t err = cudaMemcpyAsync(st.d_idx_pooled, ptr, pooled_bytes, cudaMemcpyHostToDevice, s);
            if (err != cudaSuccess) {
                (void) cudaStreamSynchronize(s);
                (void) reset_slot(slot_id, nullptr);
                return set_cuda_error(err, "cudaMemcpyAsync(qsa import d_idx_pooled)");
            }
            ptr += pooled_bytes;
        }
        std::memcpy(st.host_idx_raw_f16, ptr, raw_idx_bytes);
        ptr += raw_idx_bytes;

        for (size_t h = 0; h < H; ++h) {
            const size_t off_kv = h * S * hkd;
            const size_t off_sc = h * S;
            std::memcpy(st.host_k_i8 + off_kv, ptr, kv_head_bytes);
            ptr += kv_head_bytes;
            std::memcpy(st.host_v_i8 + off_kv, ptr, kv_head_bytes);
            ptr += kv_head_bytes;
            std::memcpy(st.host_k_scale + off_sc, ptr, sc_head_bytes);
            ptr += sc_head_bytes;
            std::memcpy(st.host_v_scale + off_sc, ptr, sc_head_bytes);
            ptr += sc_head_bytes;
        }

        dispatch_qsa_restore_rings(
            cfg_,
            st.dev_host_idx_raw_f16, slot.dev_host_idx_raw_pos,
            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
            d_wht_signs_,
            st.d_idx_raw_ring, st.d_idx_raw_pos_ring, st.d_kv_tail_ring_k, st.d_kv_tail_ring_v,
            hdr.seq_len, restore_cnt, s
        );
        qsa_advance_seq_len_kernel<<<1, 1, 0, s>>>(
            st.d_seq_len, st.d_ring_lo, 0, true, hdr.seq_len, R_raw, true, new_rlo);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        (void) cudaStreamSynchronize(s);
        (void) reset_slot(slot_id, nullptr);
        return set_cuda_error(err, "qsa import_slot_state kernels");
    }
    err = cudaStreamSynchronize(s);
    if (err != cudaSuccess) {
        (void) reset_slot(slot_id, nullptr);
        return set_cuda_error(err, "cudaStreamSynchronize(qsa import_slot_state)");
    }

    for (auto& st : slot.layers) {
        st.seq_len            = hdr.seq_len;
        st.device_state_dirty = false;
    }
    slot.max_device_seq_len = hdr.seq_len;
    slot.ring_lo_bound      = std::max<int32_t>(0, new_rlo);
    slot.len_bound_valid    = true;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::get_hot_kv_ptrs(int32_t layer, OasisGgmlHotKvView* out_view) const {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (!out_view) return OasisGgmlStatus::INVALID_ARGUMENT;

    const size_t li = static_cast<size_t>(layer);
    const size_t elem_sz = 2u;
    const int64_t D = cfg_.head_dim;
    const int64_t N = cfg_.hot_kv_len();
    const int64_t H = cfg_.n_head_kv;

    *out_view = OasisGgmlHotKvView{};
    out_view->k_data        = stacked_hot_k_[li];
    out_view->v_data        = stacked_hot_v_[li];
    out_view->mask_f16_data = stacked_hot_mask_[li];
    out_view->rel_pos_data  = nullptr;

    out_view->ne[0] = D;
    out_view->ne[1] = N;
    out_view->ne[2] = H;
    out_view->ne[3] = n_slots_;
    out_view->nb[0] = elem_sz;
    out_view->nb[1] = static_cast<size_t>(D) * elem_sz;
    out_view->nb[2] = static_cast<size_t>(D) * N * elem_sz;
    out_view->nb[3] = static_cast<size_t>(D) * N * H * elem_sz;

    out_view->mask_ne[0] = N;
    out_view->mask_ne[1] = 1;
    out_view->mask_ne[2] = 1;
    out_view->mask_ne[3] = n_slots_;
    out_view->mask_nb[0] = sizeof(__half);
    out_view->mask_nb[1] = static_cast<size_t>(N) * sizeof(__half);
    out_view->mask_nb[2] = static_cast<size_t>(N) * sizeof(__half);
    out_view->mask_nb[3] = static_cast<size_t>(N) * sizeof(__half);

    out_view->logical_seq_len = slots_[0].allocated ? slots_[0].layers[li].seq_len : 0;
    out_view->hot_kv_len      = static_cast<int32_t>(N);
    out_view->dtype           = cfg_.kv_dtype;
    out_view->layout          = OasisGgmlLayout::GGML_HND;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::ensure_decode_gather(
    void** out_k, void** out_v, void** out_mask,
    size_t* out_kv_bytes, size_t* out_mask_bytes
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    const size_t kv_bytes   = static_cast<size_t>(n_slots_) * static_cast<size_t>(cfg_.hot_slab_bytes());
    const size_t mask_bytes = static_cast<size_t>(n_slots_) * static_cast<size_t>(cfg_.hot_kv_len()) * sizeof(__half);
    if (!decode_gather_k_) {
        ScopedCudaDevice dev_guard(cfg_.device_id);
        if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa decode_gather)");
        if (cudaMalloc(&decode_gather_k_, kv_bytes) != cudaSuccess ||
            cudaMalloc(&decode_gather_v_, kv_bytes) != cudaSuccess ||
            cudaMalloc(&decode_gather_mask_, mask_bytes) != cudaSuccess ||
            cudaMemset(decode_gather_k_, 0, kv_bytes) != cudaSuccess ||
            cudaMemset(decode_gather_v_, 0, kv_bytes) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            cudaError_t err = cudaGetLastError();
            if (decode_gather_k_)    { (void) cudaFree(decode_gather_k_);    decode_gather_k_    = nullptr; }
            if (decode_gather_v_)    { (void) cudaFree(decode_gather_v_);    decode_gather_v_    = nullptr; }
            if (decode_gather_mask_) { (void) cudaFree(decode_gather_mask_); decode_gather_mask_ = nullptr; }
            return set_cuda_error(err, "cudaMalloc/cudaMemset(qsa decode_gather)");
        }
    }
    if (out_k)          *out_k          = decode_gather_k_;
    if (out_v)          *out_v          = decode_gather_v_;
    if (out_mask)       *out_mask       = decode_gather_mask_;
    if (out_kv_bytes)   *out_kv_bytes   = kv_bytes;
    if (out_mask_bytes) *out_mask_bytes = mask_bytes;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::ensure_verify_scratch(
    int32_t n_batch_slots,
    int32_t verify_tokens_per_seq,
    void** out_k, void** out_v, void** out_mask,
    size_t* out_kv_bytes, size_t* out_mask_bytes,
    int32_t* out_kv_len
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (n_batch_slots < 1 || n_batch_slots > n_slots_ ||
        verify_tokens_per_seq < 2 || verify_tokens_per_seq > kMaxVerifyTokens) {
        last_error_ = "OasisQsaMultiSlotPool::ensure_verify_scratch: invalid batch_slots or verify_tokens_per_seq";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    const int32_t v_pages = std::min<int32_t>(cfg_.max_pools(), verify_tokens_per_seq * cfg_.n_top_pool());
    const int32_t raw_kv  = v_pages * cfg_.kpool + cfg_.kpool + verify_tokens_per_seq;
    const int32_t kv_len  = ((raw_kv + 255) / 256) * 256;

    const int32_t req_q = n_batch_slots * verify_tokens_per_seq;
    const int32_t req_new = n_batch_slots * ((verify_tokens_per_seq + cfg_.kpool - 1) / cfg_.kpool);
    OasisGgmlStatus ws = ensure_work_scratch(req_q, req_new);
    if (ws != OasisGgmlStatus::OK) return ws;

    if (!verify_k_ || n_batch_slots > verify_cap_slots_ || verify_tokens_per_seq > verify_cap_k_ || kv_len > verify_cap_kv_len_) {
        release_verify_scratch(nullptr);
        ScopedCudaDevice dev_guard(cfg_.device_id);
        if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa verify_scratch)");

        const size_t kv_bytes   = static_cast<size_t>(n_batch_slots) * cfg_.n_head_kv * kv_len * cfg_.head_dim * 2u;
        const size_t mask_bytes = static_cast<size_t>(n_batch_slots) * verify_tokens_per_seq * kv_len * sizeof(__half);
        const size_t mp         = static_cast<size_t>(cfg_.max_pools());

        if (cudaMalloc(&verify_k_, kv_bytes) != cudaSuccess ||
            cudaMalloc(&verify_v_, kv_bytes) != cudaSuccess ||
            cudaMalloc(&verify_mask_, mask_bytes) != cudaSuccess ||
            cudaMalloc(&d_verify_union_pools_, static_cast<size_t>(n_batch_slots) * v_pages * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_verify_union_count_, static_cast<size_t>(n_batch_slots) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_verify_pool_epoch_,  static_cast<size_t>(n_batch_slots) * mp * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_verify_pool_u_,      static_cast<size_t>(n_batch_slots) * mp * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_verify_cur_epoch_,   static_cast<size_t>(n_batch_slots) * sizeof(uint32_t)) != cudaSuccess) {
            cudaError_t err = cudaGetLastError();
            release_verify_scratch(nullptr);
            return set_cuda_error(err, "cudaMalloc(qsa verify_scratch)");
        }
        // Zero-init K/V so dense FlashAttention (below sparse threshold) never reads NaN from masked columns
        if (cudaMemset(verify_k_, 0, kv_bytes) != cudaSuccess ||
            cudaMemset(verify_v_, 0, kv_bytes) != cudaSuccess ||
            cudaMemset(d_verify_pool_epoch_, 0, static_cast<size_t>(n_batch_slots) * mp * sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(d_verify_cur_epoch_,  0, static_cast<size_t>(n_batch_slots) * sizeof(uint32_t)) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            cudaError_t err = cudaGetLastError();
            release_verify_scratch(nullptr);
            return set_cuda_error(err, "cudaMemset(qsa verify_scratch)");
        }

        verify_kv_bytes_    = kv_bytes;
        verify_mask_bytes_  = mask_bytes;
        verify_cap_kv_len_  = kv_len;
        verify_cap_v_pages_ = v_pages;
        verify_cap_k_       = verify_tokens_per_seq;
        verify_cap_slots_   = n_batch_slots;
    }

    if (out_k)          *out_k          = verify_k_;
    if (out_v)          *out_v          = verify_v_;
    if (out_mask)       *out_mask       = verify_mask_;
    if (out_kv_bytes)   *out_kv_bytes   = verify_kv_bytes_;
    if (out_mask_bytes) *out_mask_bytes = verify_mask_bytes_;
    if (out_kv_len)     *out_kv_len     = verify_cap_kv_len_;
    return OasisGgmlStatus::OK;
}

void OasisQsaMultiSlotPool::release_verify_scratch(cudaStream_t stream) {
    if (!verify_k_ && !d_verify_union_pools_) return;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (stream) (void) cudaStreamSynchronize(stream);
    if (verify_k_)             { (void) cudaFree(verify_k_);             verify_k_             = nullptr; }
    if (verify_v_)             { (void) cudaFree(verify_v_);             verify_v_             = nullptr; }
    if (verify_mask_)          { (void) cudaFree(verify_mask_);          verify_mask_          = nullptr; }
    if (d_verify_union_pools_) { (void) cudaFree(d_verify_union_pools_); d_verify_union_pools_ = nullptr; }
    if (d_verify_union_count_) { (void) cudaFree(d_verify_union_count_); d_verify_union_count_ = nullptr; }
    if (d_verify_pool_epoch_)  { (void) cudaFree(d_verify_pool_epoch_);  d_verify_pool_epoch_  = nullptr; }
    if (d_verify_pool_u_)      { (void) cudaFree(d_verify_pool_u_);      d_verify_pool_u_      = nullptr; }
    if (d_verify_cur_epoch_)   { (void) cudaFree(d_verify_cur_epoch_);   d_verify_cur_epoch_   = nullptr; }
    verify_kv_bytes_ = verify_mask_bytes_ = 0;
    verify_cap_kv_len_ = verify_cap_v_pages_ = verify_cap_k_ = verify_cap_slots_ = 0;
}

OasisGgmlStatus OasisQsaMultiSlotPool::ensure_pool_io_scratch(
    int32_t min_new_cap,
    void** out_pooled_raw,
    void** out_new_pool_pos,
    size_t* out_raw_bytes,
    size_t* out_pos_bytes,
    int32_t* out_cap_new
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (min_new_cap < 1) min_new_cap = 1;
    if (min_new_cap > work_new_cap_) {
        last_error_ = "OasisQsaMultiSlotPool::ensure_pool_io_scratch: min_new_cap exceeds max_pools";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }
    const int32_t n_planes = std::max<int32_t>(1, cfg_.n_pos_per_embd);
    if (min_new_cap > pool_io_cap_) {
        ScopedCudaDevice dev_guard(cfg_.device_id);
        if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa pool_io_scratch)");
        if (d_pooled_raw_buf_ || d_new_pool_pos_buf_) {
            (void) cudaDeviceSynchronize();
        }
        if (d_pooled_raw_buf_)   { (void) cudaFree(d_pooled_raw_buf_);   d_pooled_raw_buf_   = nullptr; }
        if (d_new_pool_pos_buf_) { (void) cudaFree(d_new_pool_pos_buf_); d_new_pool_pos_buf_ = nullptr; }
        pool_io_cap_ = 0;
        cudaError_t err = cudaMalloc(&d_pooled_raw_buf_, static_cast<size_t>(min_new_cap) * cfg_.head_dim_idx * sizeof(float));
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMalloc(qsa d_pooled_raw_buf)");
        err = cudaMalloc(&d_new_pool_pos_buf_, static_cast<size_t>(min_new_cap) * n_planes * sizeof(int32_t));
        if (err != cudaSuccess) {
            (void) cudaFree(d_pooled_raw_buf_);
            d_pooled_raw_buf_ = nullptr;
            return set_cuda_error(err, "cudaMalloc(qsa d_new_pool_pos_buf)");
        }
        pool_io_cap_ = min_new_cap;
    }
    if (out_pooled_raw)   *out_pooled_raw   = d_pooled_raw_buf_;
    if (out_new_pool_pos) *out_new_pool_pos = d_new_pool_pos_buf_;
    if (out_raw_bytes)    *out_raw_bytes    = static_cast<size_t>(pool_io_cap_) * cfg_.head_dim_idx * sizeof(float);
    if (out_pos_bytes)    *out_pos_bytes    = static_cast<size_t>(pool_io_cap_) * n_planes * sizeof(int32_t);
    if (out_cap_new)      *out_cap_new      = pool_io_cap_;
    return OasisGgmlStatus::OK;
}

bool OasisQsaMultiSlotPool::supports_qsa_kv_rows() const noexcept {
#if !OASIS_HIP
    static const bool env_allow = []() {
        const char* v = std::getenv("OASISKV_QSA_KV_ROWS");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return env_allow && wmma_binary_cc_ >= 75 && (cc_major_ > 7 || (cc_major_ == 7 && cc_minor_ >= 5));
#else
    return false;
#endif
}

OasisGgmlStatus OasisQsaMultiSlotPool::ensure_prefill_scratch(
    int32_t n_tokens,
    int32_t q_tile,
    void** out_k, void** out_v, void** out_mask,
    size_t* out_kv_bytes, size_t* out_mask_bytes,
    int32_t* out_kv_len, int32_t* out_p_cap
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (n_tokens < 1 || q_tile < 1) {
        last_error_ = "OasisQsaMultiSlotPool::ensure_prefill_scratch: invalid n_tokens or q_tile";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    const int32_t p_cap  = cfg_.prefill_cache_pages();
    // Right-sized mask rows == caller's q_tile (saves ~12.5 MiB when q_tile = 32), while
    // chunk-wide batched scoring/top-k scratch stays >= 128 rows for full SM/CU saturation.
    const int32_t mask_q = q_tile;
    const int32_t work_q = std::max<int32_t>(q_tile, 128);
    const int32_t raw_kv = p_cap * cfg_.kpool + cfg_.kpool + n_tokens;
    // Guarantee >= 32,832 when p_cap >= 8192, kpool == 4 so fattn-mma-f16 use_sparse triggers automatically!
    const int32_t kv_len = ((raw_kv + 255) / 256) * 256;

    const int32_t req_new = (n_tokens + cfg_.kpool - 1) / cfg_.kpool;
    if (req_new > work_new_cap_) {
        last_error_ = "OasisQsaMultiSlotPool::ensure_prefill_scratch: n_tokens exceeds max_seq_len pools";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }

    if (!prefill_k_ || !d_pf_scores_scratch_ || n_tokens > prefill_cap_tokens_ || mask_q > prefill_cap_q_tile_ ||
        work_q > pf_work_q_cap_ || kv_len > prefill_cap_kv_len_ || p_cap > pf_p_cap_) {
        if (!release_prefill_scratch(nullptr)) {
            return OasisGgmlStatus::CUDA_ERROR;
        }
        ScopedCudaDevice dev_guard(cfg_.device_id);
        if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa prefill_scratch)");

        const size_t kv_bytes   = static_cast<size_t>(cfg_.n_head_kv) * kv_len * cfg_.head_dim * 2u;
        const size_t mask_bytes = static_cast<size_t>(mask_q) * kv_len * sizeof(__half);
        const size_t mp         = static_cast<size_t>(cfg_.max_pools());
        const size_t ntp        = static_cast<size_t>(cfg_.n_top_pool());

        if (cudaMalloc(&prefill_k_, kv_bytes) != cudaSuccess ||
            cudaMalloc(&prefill_v_, kv_bytes) != cudaSuccess ||
            cudaMalloc(&prefill_mask_, mask_bytes) != cudaSuccess ||
            cudaMalloc(&d_pf_scores_scratch_, static_cast<size_t>(work_q) * mp * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_pf_topk_scratch_,   static_cast<size_t>(work_q) * ntp * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_chunk_topk_,     static_cast<size_t>(n_tokens) * ntp * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_pool_last_tile_, mp * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_pool_use_cnt_,   mp * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_slot_last_tile_, static_cast<size_t>(p_cap) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_slot_use_cnt_,   static_cast<size_t>(p_cap) * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_slot_to_pool_, static_cast<size_t>(p_cap) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_pool_to_slot_, mp * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_pool_gen_,     mp * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_slot_ref_,     static_cast<size_t>(p_cap) * sizeof(uint8_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_slot_epoch_,   static_cast<size_t>(p_cap) * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_clock_hand_,   sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_cur_epoch_,    sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_gen_,          sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_last_topk_,    ntp * sizeof(int32_t)) != cudaSuccess) {
            cudaError_t err = cudaGetLastError();
            release_prefill_scratch(nullptr);
            return set_cuda_error(err, "cudaMalloc(qsa prefill_scratch)");
        }
        // Zero-init K/V so dense FlashAttention (below sparse threshold) never reads NaN from masked columns
        if (cudaMemset(prefill_k_, 0, kv_bytes) != cudaSuccess ||
            cudaMemset(prefill_v_, 0, kv_bytes) != cudaSuccess ||
            cudaMemset(d_pf_pool_gen_, 0, mp * sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(d_pf_gen_,      0, sizeof(uint32_t)) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            cudaError_t err = cudaGetLastError();
            release_prefill_scratch(nullptr);
            return set_cuda_error(err, "cudaMemset(qsa prefill_scratch)");
        }

        prefill_kv_bytes_   = kv_bytes;
        prefill_mask_bytes_ = mask_bytes;
        prefill_cap_kv_len_ = kv_len;
        prefill_cap_tokens_ = n_tokens;
        prefill_cap_q_tile_ = mask_q;
        pf_work_q_cap_      = work_q;
        pf_p_cap_           = p_cap;
    }

    if (out_k)          *out_k          = prefill_k_;
    if (out_v)          *out_v          = prefill_v_;
    if (out_mask)       *out_mask       = prefill_mask_;
    if (out_kv_bytes)   *out_kv_bytes   = prefill_kv_bytes_;
    if (out_mask_bytes) *out_mask_bytes = prefill_mask_bytes_;
    if (out_kv_len)     *out_kv_len     = prefill_cap_kv_len_;
    if (out_p_cap)      *out_p_cap      = pf_p_cap_;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::ensure_prefill_kv_rows(
    int32_t q_tile,
    void** out_kv_rows,
    size_t* out_kv_rows_bytes,
    int32_t* out_kv_rows_cols
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (q_tile < 1) {
        last_error_ = "OasisQsaMultiSlotPool::ensure_prefill_kv_rows: invalid q_tile";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const int32_t req_qt     = std::max<int32_t>(q_tile, 1);
    const int32_t req_slices = std::max<int32_t>(1, (req_qt + 7) / 8);
    const int32_t raw_cols   = 8 * cfg_.n_top_pool() * cfg_.kpool + 8 + cfg_.kpool;
    const int32_t req_cols   = ((raw_cols + 255) / 256) * 256;

    if (!d_pf_kv_rows_ || req_slices > pf_kv_rows_slices_ || req_cols > pf_kv_rows_cols_) {
        ScopedCudaDevice dev_guard(cfg_.device_id);
        if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa prefill_kv_rows)");
        if (d_pf_kv_rows_)    { (void) cudaFree(d_pf_kv_rows_);    d_pf_kv_rows_    = nullptr; }
        if (d_pf_slice_gen_)  { (void) cudaFree(d_pf_slice_gen_);  d_pf_slice_gen_  = nullptr; }
        if (d_pf_slice_u_)    { (void) cudaFree(d_pf_slice_u_);    d_pf_slice_u_    = nullptr; }
        if (d_pf_slice_meta_) { (void) cudaFree(d_pf_slice_meta_); d_pf_slice_meta_ = nullptr; }
        pf_kv_rows_bytes_ = 0;
        pf_kv_rows_cols_ = pf_kv_rows_slices_ = 0;
        pf_slice_gen_cur_ = 0u;

        const size_t kv_rows_bytes = static_cast<size_t>(req_slices) * static_cast<size_t>(req_cols) * sizeof(int32_t);
        const size_t mp            = static_cast<size_t>(cfg_.max_pools());
        const size_t slice_map_sz  = static_cast<size_t>(req_slices) * mp;

        if (cudaMalloc(&d_pf_kv_rows_, kv_rows_bytes) != cudaSuccess ||
            cudaMalloc(&d_pf_slice_gen_, slice_map_sz * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_slice_u_,   slice_map_sz * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_pf_slice_meta_, static_cast<size_t>(req_slices) * 2u * sizeof(int32_t)) != cudaSuccess ||
            cudaMemset(d_pf_slice_gen_, 0, slice_map_sz * sizeof(uint32_t)) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            cudaError_t err = cudaGetLastError();
            if (d_pf_kv_rows_)    { (void) cudaFree(d_pf_kv_rows_);    d_pf_kv_rows_    = nullptr; }
            if (d_pf_slice_gen_)  { (void) cudaFree(d_pf_slice_gen_);  d_pf_slice_gen_  = nullptr; }
            if (d_pf_slice_u_)    { (void) cudaFree(d_pf_slice_u_);    d_pf_slice_u_    = nullptr; }
            if (d_pf_slice_meta_) { (void) cudaFree(d_pf_slice_meta_); d_pf_slice_meta_ = nullptr; }
            return set_cuda_error(err, "cudaMalloc(qsa prefill_kv_rows)");
        }
        pf_kv_rows_bytes_  = kv_rows_bytes;
        pf_kv_rows_cols_   = req_cols;
        pf_kv_rows_slices_ = req_slices;
        pf_slice_gen_cur_  = 0u;
    }

    if (out_kv_rows)       *out_kv_rows       = d_pf_kv_rows_;
    if (out_kv_rows_bytes) *out_kv_rows_bytes = pf_kv_rows_bytes_;
    if (out_kv_rows_cols)  *out_kv_rows_cols  = pf_kv_rows_cols_;
    return OasisGgmlStatus::OK;
}

bool OasisQsaMultiSlotPool::release_prefill_scratch(cudaStream_t stream) {
    const bool any_allocated =
        prefill_k_ || prefill_v_ || prefill_mask_ ||
        d_pf_scores_scratch_ || d_pf_topk_scratch_ || d_pf_chunk_topk_ ||
        d_pf_pool_last_tile_ || d_pf_pool_use_cnt_ ||
        d_pf_slot_last_tile_ || d_pf_slot_use_cnt_ ||
        d_pf_kv_rows_ || d_pf_slice_gen_ || d_pf_slice_u_ || d_pf_slice_meta_ ||
        d_pf_slot_to_pool_ || d_pf_pool_to_slot_ || d_pf_pool_gen_ ||
        d_pf_slot_ref_ || d_pf_slot_epoch_ || d_pf_clock_hand_ ||
        d_pf_cur_epoch_ || d_pf_gen_ || d_pf_last_topk_;
    if (!any_allocated) {
        return true;
    }
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) {
        (void) set_cuda_error(dev_guard.err, "cudaSetDevice(qsa release_prefill_scratch)");
        return false;
    }
    // In-flight prefill tiles / the final-chunk CLOCK warm copy may still read this scratch: fence
    // explicitly instead of relying on cudaFree's implicit synchronization (never called during capture:
    // decode/verify graphs do not reference prefill scratch).
    const cudaError_t sync_err = stream ? cudaStreamSynchronize(stream) : cudaDeviceSynchronize();
    if (initialized_ && sync_err != cudaSuccess) {
        (void) set_cuda_error(sync_err, "qsa release_prefill_scratch sync");
        return false;
    }
    bool ok = true;
    auto free_dev = [&](auto*& ptr) {
        if (ptr) {
            cudaError_t e = cudaFree(ptr);
            if (e == cudaSuccess || !initialized_) {
                ptr = nullptr;
            } else if (ok) {
                (void) set_cuda_error(e, "cudaFree(qsa prefill_scratch)");
                ok = false;
            }
        }
    };
    free_dev(prefill_k_);
    free_dev(prefill_v_);
    free_dev(prefill_mask_);
    free_dev(d_pf_scores_scratch_);
    free_dev(d_pf_topk_scratch_);
    free_dev(d_pf_chunk_topk_);
    free_dev(d_pf_pool_last_tile_);
    free_dev(d_pf_pool_use_cnt_);
    free_dev(d_pf_slot_last_tile_);
    free_dev(d_pf_slot_use_cnt_);
    free_dev(d_pf_kv_rows_);
    free_dev(d_pf_slice_gen_);
    free_dev(d_pf_slice_u_);
    free_dev(d_pf_slice_meta_);
    free_dev(d_pf_slot_to_pool_);
    free_dev(d_pf_pool_to_slot_);
    free_dev(d_pf_pool_gen_);
    free_dev(d_pf_slot_ref_);
    free_dev(d_pf_slot_epoch_);
    free_dev(d_pf_clock_hand_);
    free_dev(d_pf_cur_epoch_);
    free_dev(d_pf_gen_);
    free_dev(d_pf_last_topk_);
    prefill_kv_bytes_ = prefill_mask_bytes_ = pf_kv_rows_bytes_ = 0;
    prefill_cap_kv_len_ = prefill_cap_tokens_ = prefill_cap_q_tile_ = pf_work_q_cap_ = pf_p_cap_ = 0;
    pf_kv_rows_cols_ = pf_kv_rows_slices_ = 0;
    pf_slice_gen_cur_ = 0u;
    pf_cur_epoch_host_ = 0u;
    pf_chunk_topk_valid_ = false;
    pf_chunk_q_tile_ = 0;
    return ok;
}

// ----------------------------------------------------------------------------
// Execution Stage 1: pool_raw_mean_f32
// ----------------------------------------------------------------------------
OasisGgmlStatus OasisQsaMultiSlotPool::pool_raw_mean_f32(
    int32_t layer,
    const int32_t* slot_ids,
    const int32_t* start_positions,
    int32_t b_seq,
    int32_t k_per_seq,
    int32_t n_new_cap,
    bool is_graph,
    const float* k_raw_dev,
    const int32_t* inp_pos_dev,
    float* out_pooled_raw_dev,
    int32_t* out_new_pool_pos_dev,
    cudaStream_t main_stream
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (b_seq < 1 || k_per_seq < 1 || n_new_cap < 1 || !k_raw_dev || !inp_pos_dev ||
        !out_pooled_raw_dev || !out_new_pool_pos_dev) {
        last_error_ = "OasisQsaMultiSlotPool::pool_raw_mean_f32: invalid arguments";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    if (is_graph && b_seq != 1) {
        last_error_ = "OasisQsaMultiSlotPool::pool_raw_mean_f32: graph mode requires single slot (b_seq == 1)";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    const int32_t m_per_slot = (k_per_seq + cfg_.kpool - 1) / cfg_.kpool;
    if (b_seq * m_per_slot > n_new_cap || n_new_cap > work_new_cap_) {
        last_error_ = "OasisQsaMultiSlotPool::pool_raw_mean_f32: invalid n_new_cap";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa pool_raw_mean)");

    int32_t* d_new_ids = d_layer_new_pool_ids_[static_cast<size_t>(layer)];
    const int32_t R_raw = OasisQsaConfig::kRecentTailRing;
    const int32_t threads_d = std::max<int32_t>(64, std::min<int32_t>(256, cfg_.head_dim_idx));

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    (void) cudaStreamIsCapturing(main_stream, &cap_status);
    const bool active_capture = (cap_status == cudaStreamCaptureStatusActive);

    for (int32_t b = 0; b < b_seq; ++b) {
        const int32_t sid = is_graph ? 0 : (slot_ids ? slot_ids[b] : 0);
        if (!is_graph) {
            OasisGgmlStatus as = ensure_slot_allocated(sid, main_stream);
            if (as != OasisGgmlStatus::OK) return as;
        }
        if (!active_capture) {
            OasisGgmlStatus as = wait_slot_mutation_ready(sid, main_stream);
            if (as != OasisGgmlStatus::OK) return as;
        }
        SlotState& slot = slots_[static_cast<size_t>(sid)];
        LayerSlotState& st = slot.layers[static_cast<size_t>(layer)];
        const int32_t eager_pos = is_graph ? 0 : (start_positions ? start_positions[b] : st.seq_len);

        // 1a. Compute pool means & member-0 M-RoPE positions BEFORE overwriting the ring
        qsa_compute_pool_means_kernel<<<static_cast<unsigned int>(m_per_slot), static_cast<unsigned int>(threads_d), 0, main_stream>>>(
            k_raw_dev, inp_pos_dev,
            st.d_idx_raw_ring, st.d_idx_raw_pos_ring,
            is_graph ? st.d_seq_len : nullptr,
            eager_pos, b, b_seq, k_per_seq, m_per_slot, n_new_cap,
            cfg_.kpool, cfg_.head_dim_idx, R_raw, cfg_.n_pos_per_embd,
            out_pooled_raw_dev, out_new_pool_pos_dev, d_new_ids
        );

        // 1b. Store raw indexer keys & M-RoPE positions into GPU ring + host backup
        qsa_store_raw_idx_kernel<<<static_cast<unsigned int>(k_per_seq), static_cast<unsigned int>(threads_d), 0, main_stream>>>(
            k_raw_dev, inp_pos_dev,
            st.d_idx_raw_ring, st.d_idx_raw_pos_ring,
            reinterpret_cast<__half*>(st.dev_host_idx_raw_f16),
            (layer == 0) ? slot.dev_host_idx_raw_pos : nullptr,
            is_graph ? st.d_seq_len : nullptr,
            eager_pos, b, b_seq, k_per_seq, cfg_.max_seq_len,
            cfg_.head_dim_idx, R_raw, cfg_.n_pos_per_embd
        );
        if (!active_capture) {
            OasisGgmlStatus rs = record_slot_main_done(sid, main_stream);
            if (rs != OasisGgmlStatus::OK) return rs;
        }
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "qsa pool_raw_mean kernels");
    return OasisGgmlStatus::OK;
}

// ----------------------------------------------------------------------------
// Execution Stage 2a: decode_prepare_f32 (K=1 per active slot, 100% CUDA-graphable)
// ----------------------------------------------------------------------------
OasisGgmlStatus OasisQsaMultiSlotPool::decode_prepare_f32(
    int32_t layer,
    const int32_t* slot_ids,
    const int32_t* positions,
    int32_t b_dec,
    int32_t n_new_cap,
    bool is_graph,
    const float* pooled_new_dev,
    const float* q_idx_dev,
    const float* k_cur_dev,
    const float* v_cur_dev,
    void* gather_k,
    void* gather_v,
    void* gather_mask,
    cudaStream_t main_stream
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (b_dec < 1 || b_dec > n_slots_ || (is_graph && b_dec != 1) ||
        b_dec > work_q_cap_ || b_dec > work_new_cap_ ||
        !pooled_new_dev || !q_idx_dev || !k_cur_dev || !v_cur_dev) {
        last_error_ = "OasisQsaMultiSlotPool::decode_prepare_f32: invalid arguments";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa decode_prepare)");

    int32_t* d_new_ids = d_layer_new_pool_ids_[static_cast<size_t>(layer)];
    const int32_t WP    = cfg_.hot_pages();
    const int32_t MP    = cfg_.max_pools();
    const int32_t N_hot = cfg_.hot_kv_len();
    const int32_t R_raw = OasisQsaConfig::kRecentTailRing;
    const int32_t threads_d = std::max<int32_t>(64, std::min<int32_t>(256, cfg_.head_dim_idx));
    const size_t kv_slice_bytes   = static_cast<size_t>(cfg_.hot_slab_bytes());
    const size_t mask_slice_bytes = static_cast<size_t>(N_hot) * sizeof(__half);

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    (void) cudaStreamIsCapturing(main_stream, &cap_status);
    const bool active_capture = (cap_status == cudaStreamCaptureStatusActive);

    const bool do_prof = (profiler_ != nullptr && profiler_->events_ok && !active_capture);
    if (profiler_) {
        profiler_->in_prefill = false;
        profiler_->dec_calls += b_dec;
    }

    for (int32_t b = 0; b < b_dec; ++b) {
        const int32_t sid = is_graph ? 0 : (slot_ids ? slot_ids[b] : 0);
        if (!is_graph) {
            OasisGgmlStatus as = ensure_slot_allocated(sid, main_stream);
            if (as != OasisGgmlStatus::OK) return as;
        }
        if (!active_capture) {
            OasisGgmlStatus as = wait_slot_mutation_ready(sid, main_stream);
            if (as != OasisGgmlStatus::OK) return as;
        }
        SlotState& slot = slots_[static_cast<size_t>(sid)];
        LayerSlotState& st = slot.layers[static_cast<size_t>(layer)];
        const int32_t eager_pos = is_graph ? 0 : (positions ? positions[b] : st.seq_len);
        if (!is_graph && (eager_pos < 0 || eager_pos >= cfg_.max_seq_len)) {
            last_error_ = "OasisQsaMultiSlotPool::decode_prepare_f32: position out of range";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }

        if (do_prof) (void) cudaEventRecord(profiler_->ev[0], main_stream);

        // 1. Scatter newly completed pooled key (if any) into d_idx_pooled
        qsa_scatter_pooled_keys_kernel<<<1, static_cast<unsigned int>(threads_d), 0, main_stream>>>(
            pooled_new_dev, d_new_ids, reinterpret_cast<__half*>(st.d_idx_pooled),
            b, 1, MP, cfg_.head_dim_idx
        );
        if (do_prof) (void) cudaEventRecord(profiler_->ev[1], main_stream);

        // 2. Append K/V token into GPU recent-tail ring & pinned host UVA archive, advance d_seq_len += 1 & d_ring_lo
        dispatch_qsa_append_kv(
            cfg_, k_cur_dev, v_cur_dev,
            st.d_kv_tail_ring_k, st.d_kv_tail_ring_v,
            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
            d_wht_signs_, st.d_seq_len, st.d_ring_lo, eager_pos, is_graph, true, b, 1, main_stream
        );
        if (do_prof) (void) cudaEventRecord(profiler_->ev[2], main_stream);

        // 3. Causal lightning-indexer score (grid-stride, fixed 256 CTAs for A100/H100 SM saturation!)
        qsa_score_pools_vec_kernel<<<dim3(256u, 1u), 256, 0, main_stream>>>(
            q_idx_dev, reinterpret_cast<const __half*>(st.d_idx_pooled),
            d_scores_scratch_, st.d_seq_len, eager_pos + 1,
            b, 1, cfg_.kpool, cfg_.n_head_idx, cfg_.head_dim_idx, MP, true
        );
        if (do_prof) (void) cudaEventRecord(profiler_->ev[3], main_stream);

        // 4. Exact 3-pass radix Top-K
        qsa_radix_topk_kernel<<<1, 512, 0, main_stream>>>(
            d_scores_scratch_, d_topk_scratch_,
            st.d_seq_len, eager_pos, 1, cfg_.kpool, MP, cfg_.n_top_pool(), true
        );
        if (do_prof) (void) cudaEventRecord(profiler_->ev[4], main_stream);

        // 5. CLOCK hit/miss planner
        qsa_clock_plan_decode_kernel<<<1, 512, 0, main_stream>>>(
            d_topk_scratch_,
            st.d_slot_to_pool, st.d_pool_to_slot, st.d_slot_ref, st.d_slot_epoch,
            st.d_clock_hand, st.d_cur_epoch, st.d_hit_counter, st.d_miss_counter,
            d_miss_pools_, d_miss_slots_, d_miss_count_,
            cfg_.n_top_pool(), WP, MP
        );
        if (do_prof) (void) cudaEventRecord(profiler_->ev[5], main_stream);

        // 6. Miss-only fill into CLOCK hot slab (from GPU ring iff in [d_ring_lo, d_seq_len), else host UVA)
        dispatch_qsa_fill_miss(
            cfg_, d_miss_pools_, d_miss_slots_, d_miss_count_,
            st.d_seq_len, st.d_ring_lo, eager_pos + 1,
            st.d_kv_tail_ring_k, st.d_kv_tail_ring_v,
            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
            d_wht_signs_, st.hot_k, st.hot_v, cfg_.n_top_pool(), sm_count_, N_hot, main_stream
        );
        if (do_prof) (void) cudaEventRecord(profiler_->ev[6], main_stream);

        // 7. Open-tail copy + compact FP16 mask write
        if (cfg_.kv_dtype == OasisGgmlDType::BF16) {
            qsa_decode_tail_and_mask_kernel<oasis_bf16><<<1, 256, 0, main_stream>>>(
                reinterpret_cast<const oasis_bf16*>(st.d_kv_tail_ring_k),
                reinterpret_cast<const oasis_bf16*>(st.d_kv_tail_ring_v),
                reinterpret_cast<oasis_bf16*>(st.hot_k),
                reinterpret_cast<oasis_bf16*>(st.hot_v),
                reinterpret_cast<__half*>(st.hot_mask),
                d_topk_scratch_, st.d_pool_to_slot, st.d_seq_len,
                cfg_.n_head_kv, N_hot, WP, cfg_.head_dim, cfg_.kpool, cfg_.n_top_pool(), MP, R_raw
            );
        } else {
            qsa_decode_tail_and_mask_kernel<__half><<<1, 256, 0, main_stream>>>(
                reinterpret_cast<const __half*>(st.d_kv_tail_ring_k),
                reinterpret_cast<const __half*>(st.d_kv_tail_ring_v),
                reinterpret_cast<__half*>(st.hot_k),
                reinterpret_cast<__half*>(st.hot_v),
                reinterpret_cast<__half*>(st.hot_mask),
                d_topk_scratch_, st.d_pool_to_slot, st.d_seq_len,
                cfg_.n_head_kv, N_hot, WP, cfg_.head_dim, cfg_.kpool, cfg_.n_top_pool(), MP, R_raw
            );
        }
        if (do_prof) (void) cudaEventRecord(profiler_->ev[7], main_stream);

        // Optional gather for non-contiguous multi-slot decode
        if (gather_k && gather_v && gather_mask) {
            (void) cudaMemcpyAsync(static_cast<uint8_t*>(gather_k) + static_cast<size_t>(b) * kv_slice_bytes,
                                   st.hot_k, kv_slice_bytes, cudaMemcpyDeviceToDevice, main_stream);
            (void) cudaMemcpyAsync(static_cast<uint8_t*>(gather_v) + static_cast<size_t>(b) * kv_slice_bytes,
                                   st.hot_v, kv_slice_bytes, cudaMemcpyDeviceToDevice, main_stream);
            (void) cudaMemcpyAsync(static_cast<uint8_t*>(gather_mask) + static_cast<size_t>(b) * mask_slice_bytes,
                                   st.hot_mask, mask_slice_bytes, cudaMemcpyDeviceToDevice, main_stream);
        }
        if (do_prof) {
            (void) cudaEventRecord(profiler_->ev[8], main_stream);
            int32_t mc = 0;
            (void) cudaMemcpyAsync(&mc, d_miss_count_, sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream);
            (void) cudaStreamSynchronize(main_stream);
            profiler_->dec_timed_calls  += 1;
            profiler_->dec_scatter_us   += QsaProfiler::elapsed_us(profiler_->ev[0], profiler_->ev[1]);
            profiler_->dec_append_kv_us += QsaProfiler::elapsed_us(profiler_->ev[1], profiler_->ev[2]);
            profiler_->dec_score_us     += QsaProfiler::elapsed_us(profiler_->ev[2], profiler_->ev[3]);
            profiler_->dec_topk_us      += QsaProfiler::elapsed_us(profiler_->ev[3], profiler_->ev[4]);
            profiler_->dec_plan_us      += QsaProfiler::elapsed_us(profiler_->ev[4], profiler_->ev[5]);
            profiler_->dec_fill_miss_us += QsaProfiler::elapsed_us(profiler_->ev[5], profiler_->ev[6]);
            profiler_->dec_tail_mask_us += QsaProfiler::elapsed_us(profiler_->ev[6], profiler_->ev[7]);
            profiler_->dec_gather_us    += QsaProfiler::elapsed_us(profiler_->ev[7], profiler_->ev[8]);
            profiler_->dec_total_us     += QsaProfiler::elapsed_us(profiler_->ev[0], profiler_->ev[8]);
            profiler_->dec_miss_sum     += mc;
            if (mc > profiler_->dec_miss_max) profiler_->dec_miss_max = mc;
        }

        if (is_graph) {
            st.device_state_dirty = true;
            if (!active_capture) {
                // Direct non-capturing graph-mode call: invalidate host upper bound (Codex Sol API v10 P1 #1 discipline!)
                slot.len_bound_valid = false;
            }
        } else {
            st.seq_len            = eager_pos + 1;
            st.device_state_dirty = false;
            slot.max_device_seq_len = std::max(slot.max_device_seq_len, st.seq_len);
            slot.ring_lo_bound      = std::max<int32_t>(slot.ring_lo_bound, st.seq_len - R_raw);
        }
        if (!active_capture) {
            OasisGgmlStatus rs = record_slot_main_done(sid, main_stream);
            if (rs != OasisGgmlStatus::OK) return rs;
        }
    }

    (void) n_new_cap;
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "qsa decode_prepare kernels");
    return OasisGgmlStatus::OK;
}

// ----------------------------------------------------------------------------
// Execution Stage 2b: verify_prepare_f32 (K=2..32 MTP verify, 100% CUDA-graphable)
// ----------------------------------------------------------------------------
OasisGgmlStatus OasisQsaMultiSlotPool::verify_prepare_f32(
    int32_t layer,
    const int32_t* slot_ids,
    const int32_t* start_positions,
    int32_t b_seq,
    int32_t k_per_seq,
    int32_t n_new_cap,
    int32_t verify_kv_len,
    bool causal,
    bool is_graph,
    const float* pooled_new_dev,
    const float* q_idx_dev,
    const float* k_cur_dev,
    const float* v_cur_dev,
    void* dst_k_dev,
    void* dst_v_dev,
    void* dst_mask_dev,
    cudaStream_t main_stream
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    const int32_t m_per_slot = (k_per_seq + cfg_.kpool - 1) / cfg_.kpool;
    const int32_t WP    = cfg_.hot_pages();
    const int32_t MP    = cfg_.max_pools();
    const int32_t R_raw = OasisQsaConfig::kRecentTailRing;
    const int32_t V_pages = std::min<int32_t>(MP, k_per_seq * cfg_.n_top_pool());
    const int32_t min_verify_kv = V_pages * cfg_.kpool + cfg_.kpool + k_per_seq;
    if (b_seq < 1 || b_seq > verify_cap_slots_ || (is_graph && b_seq != 1) ||
        k_per_seq < 2 || k_per_seq > verify_cap_k_ ||
        verify_kv_len < min_verify_kv || verify_kv_len > verify_cap_kv_len_ ||
        b_seq * k_per_seq > work_q_cap_ || b_seq * m_per_slot > work_new_cap_ ||
        !pooled_new_dev || !q_idx_dev ||
        !k_cur_dev || !v_cur_dev || !dst_k_dev || !dst_v_dev || !dst_mask_dev) {
        last_error_ = "OasisQsaMultiSlotPool::verify_prepare_f32: invalid arguments or verify scratch not sized";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa verify_prepare)");

    int32_t* d_new_ids = d_layer_new_pool_ids_[static_cast<size_t>(layer)];
    const int32_t threads_d = std::max<int32_t>(64, std::min<int32_t>(256, cfg_.head_dim_idx));
    const size_t v_kv_slice   = static_cast<size_t>(cfg_.n_head_kv) * verify_kv_len * cfg_.head_dim * 2u;
    const size_t v_mask_slice = static_cast<size_t>(k_per_seq) * verify_kv_len * sizeof(__half);

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    (void) cudaStreamIsCapturing(main_stream, &cap_status);
    const bool active_capture = (cap_status == cudaStreamCaptureStatusActive);

    for (int32_t b = 0; b < b_seq; ++b) {
        const int32_t sid = is_graph ? 0 : (slot_ids ? slot_ids[b] : 0);
        if (!is_graph) {
            OasisGgmlStatus as = ensure_slot_allocated(sid, main_stream);
            if (as != OasisGgmlStatus::OK) return as;
        }
        if (!active_capture) {
            OasisGgmlStatus as = wait_slot_mutation_ready(sid, main_stream);
            if (as != OasisGgmlStatus::OK) return as;
        }
        SlotState& slot = slots_[static_cast<size_t>(sid)];
        LayerSlotState& st = slot.layers[static_cast<size_t>(layer)];
        const int32_t eager_pos = is_graph ? 0 : (start_positions ? start_positions[b] : st.seq_len);
        if (!is_graph && (eager_pos < 0 || eager_pos + k_per_seq > cfg_.max_seq_len)) {
            last_error_ = "OasisQsaMultiSlotPool::verify_prepare_f32: range out of bounds";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }

        void* vk_b = static_cast<uint8_t*>(dst_k_dev) + static_cast<size_t>(b) * v_kv_slice;
        void* vv_b = static_cast<uint8_t*>(dst_v_dev) + static_cast<size_t>(b) * v_kv_slice;
        void* vm_b = static_cast<uint8_t*>(dst_mask_dev) + static_cast<size_t>(b) * v_mask_slice;

        int32_t*  u_pools_b = d_verify_union_pools_ + static_cast<size_t>(b) * verify_cap_v_pages_;
        int32_t*  u_cnt_b   = d_verify_union_count_ + b;
        uint32_t* p_ep_b    = d_verify_pool_epoch_  + static_cast<size_t>(b) * MP;
        int32_t*  p_u_b     = d_verify_pool_u_      + static_cast<size_t>(b) * MP;
        uint32_t* cur_ep_b  = d_verify_cur_epoch_   + b;

        // 1. Scatter newly completed pooled keys
        qsa_scatter_pooled_keys_kernel<<<static_cast<unsigned int>(m_per_slot), static_cast<unsigned int>(threads_d), 0, main_stream>>>(
            pooled_new_dev, d_new_ids, reinterpret_cast<__half*>(st.d_idx_pooled),
            b * m_per_slot, m_per_slot, MP, cfg_.head_dim_idx
        );

        // 2. Append K tokens to GPU ring & pinned host UVA archive, advance d_seq_len += K & d_ring_lo
        dispatch_qsa_append_kv(
            cfg_, k_cur_dev, v_cur_dev,
            st.d_kv_tail_ring_k, st.d_kv_tail_ring_v,
            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
            d_wht_signs_, st.d_seq_len, st.d_ring_lo, eager_pos, is_graph, true, b, k_per_seq, main_stream
        );

        // 3. Score K queries against d_idx_pooled
        qsa_score_pools_vec_kernel<<<dim3(256u, static_cast<unsigned int>(k_per_seq)), 256, 0, main_stream>>>(
            q_idx_dev, reinterpret_cast<const __half*>(st.d_idx_pooled),
            d_scores_scratch_, st.d_seq_len, eager_pos + k_per_seq,
            b * k_per_seq, k_per_seq, cfg_.kpool, cfg_.n_head_idx, cfg_.head_dim_idx, MP, causal
        );

        // 4. Exact 3-pass radix Top-K for all K queries in parallel
        qsa_radix_topk_kernel<<<static_cast<unsigned int>(k_per_seq), 512, 0, main_stream>>>(
            d_scores_scratch_, d_topk_scratch_,
            st.d_seq_len, eager_pos, k_per_seq, cfg_.kpool, MP, cfg_.n_top_pool(), causal
        );

        // 5. Deduplicate prior-pool union + plan CLOCK warmup for last verify token (K-1)
        qsa_verify_union_plan_kernel<<<1, 512, 0, main_stream>>>(
            d_topk_scratch_, st.d_seq_len, k_per_seq, cfg_.n_top_pool(), cfg_.kpool, MP, V_pages,
            p_ep_b, p_u_b, cur_ep_b, u_pools_b, u_cnt_b,
            st.d_slot_to_pool, st.d_pool_to_slot, st.d_slot_ref, st.d_slot_epoch,
            st.d_clock_hand, st.d_cur_epoch, st.d_hit_counter, st.d_miss_counter,
            d_miss_pools_, d_miss_slots_, d_miss_count_, WP
        );

        // 6. Fill CLOCK misses first so union copy reads them warm on HBM!
        dispatch_qsa_fill_miss(
            cfg_, d_miss_pools_, d_miss_slots_, d_miss_count_,
            st.d_seq_len, st.d_ring_lo, eager_pos + k_per_seq,
            st.d_kv_tail_ring_k, st.d_kv_tail_ring_v,
            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
            d_wht_signs_, st.hot_k, st.hot_v, cfg_.n_top_pool(), sm_count_, cfg_.hot_kv_len(), main_stream
        );

        // 7. Assemble exact deduplicated union into verify_k/v (hits from CLOCK, overflow misses from ring/host)
        dispatch_qsa_verify_fill_union(
            cfg_, u_pools_b, u_cnt_b, st.d_pool_to_slot, st.d_slot_to_pool,
            st.hot_k, st.hot_v, st.d_kv_tail_ring_k, st.d_kv_tail_ring_v,
            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
            d_wht_signs_, st.d_seq_len, st.d_ring_lo, vk_b, vv_b, verify_kv_len, V_pages, sm_count_, main_stream
        );

        // 8. Copy boundary + K new tokens and build exact causal FP16 verify mask
        if (cfg_.kv_dtype == OasisGgmlDType::BF16) {
            qsa_verify_tail_and_mask_kernel<oasis_bf16><<<static_cast<unsigned int>(k_per_seq), 256, 0, main_stream>>>(
                reinterpret_cast<const oasis_bf16*>(st.d_kv_tail_ring_k),
                reinterpret_cast<const oasis_bf16*>(st.d_kv_tail_ring_v),
                reinterpret_cast<oasis_bf16*>(vk_b),
                reinterpret_cast<oasis_bf16*>(vv_b),
                reinterpret_cast<__half*>(vm_b),
                d_topk_scratch_, p_u_b, st.d_seq_len,
                k_per_seq, cfg_.n_head_kv, verify_kv_len, V_pages,
                cfg_.head_dim, cfg_.kpool, cfg_.n_top_pool(), R_raw, causal
            );
        } else {
            qsa_verify_tail_and_mask_kernel<__half><<<static_cast<unsigned int>(k_per_seq), 256, 0, main_stream>>>(
                reinterpret_cast<const __half*>(st.d_kv_tail_ring_k),
                reinterpret_cast<const __half*>(st.d_kv_tail_ring_v),
                reinterpret_cast<__half*>(vk_b),
                reinterpret_cast<__half*>(vv_b),
                reinterpret_cast<__half*>(vm_b),
                d_topk_scratch_, p_u_b, st.d_seq_len,
                k_per_seq, cfg_.n_head_kv, verify_kv_len, V_pages,
                cfg_.head_dim, cfg_.kpool, cfg_.n_top_pool(), R_raw, causal
            );
        }

        if (is_graph) {
            st.device_state_dirty = true;
            if (!active_capture) {
                slot.len_bound_valid = false;
            }
        } else {
            st.seq_len            = eager_pos + k_per_seq;
            st.device_state_dirty = false;
            slot.max_device_seq_len = std::max(slot.max_device_seq_len, st.seq_len);
            slot.ring_lo_bound      = std::max<int32_t>(slot.ring_lo_bound, st.seq_len - R_raw);
        }
        if (!active_capture) {
            OasisGgmlStatus rs = record_slot_main_done(sid, main_stream);
            if (rs != OasisGgmlStatus::OK) return rs;
        }
    }

    (void) n_new_cap;
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "qsa verify_prepare kernels");
    return OasisGgmlStatus::OK;
}

// ----------------------------------------------------------------------------
// Execution Stage 2c: Tier-2 Block-Union Sparse Prefill (Setup / Tile / Commit)
// ----------------------------------------------------------------------------
OasisGgmlStatus OasisQsaMultiSlotPool::prefill_setup_f32(
    int32_t slot_id,
    int32_t layer,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t n_new_cap,
    int32_t prefill_kv_len,
    const float* pooled_new_dev,
    const float* k_cur_dev,
    const float* v_cur_dev,
    void* dst_k_dev,
    void* dst_v_dev,
    cudaStream_t main_stream,
    const float* q_idx_chunk_dev,
    int32_t q_tile_hint
) {
    OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (start_pos < 0 || n_tokens < 1 || start_pos + n_tokens > cfg_.max_seq_len ||
        n_new_cap < 1 || n_new_cap > work_new_cap_ ||
        !prefill_k_ || n_tokens > prefill_cap_tokens_ || prefill_kv_len > prefill_cap_kv_len_ ||
        !pooled_new_dev || !k_cur_dev || !v_cur_dev || !dst_k_dev || !dst_v_dev) {
        last_error_ = "OasisQsaMultiSlotPool::prefill_setup_f32: invalid arguments or prefill scratch not sized";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    const int32_t MP = cfg_.max_pools();
    const int32_t prior_pools = (start_pos > 0) ? (start_pos / cfg_.kpool) : 0;
    const bool    direct_map  = (prior_pools <= pf_p_cap_);
    const int32_t eff_p_cap   = direct_map ? prior_pools : pf_p_cap_;
    const int32_t base_chunk  = (start_pos > 0) ? (eff_p_cap * cfg_.kpool + cfg_.kpool) : 0;
    if (prefill_kv_len < base_chunk + n_tokens) {
        last_error_ = "OasisQsaMultiSlotPool::prefill_setup_f32: prefill_kv_len too small for chunk";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    vs = ensure_slot_allocated(slot_id, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = wait_slot_mutation_ready(slot_id, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa prefill_setup)");

    SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    LayerSlotState& st = slot.layers[static_cast<size_t>(layer)];
    int32_t* d_new_ids = d_layer_new_pool_ids_[static_cast<size_t>(layer)];
    const int32_t threads_d = std::max<int32_t>(64, std::min<int32_t>(256, cfg_.head_dim_idx));

    const bool do_prof = (profiler_ != nullptr && profiler_->events_ok);
    if (do_prof) {
        profiler_->begin_chunk_layer(start_pos, layer);
        (void) cudaEventRecord(profiler_->ev[0], main_stream);
    }

    // 1. Scatter newly completed pooled keys into d_idx_pooled
    qsa_scatter_pooled_keys_kernel<<<static_cast<unsigned int>(n_new_cap), static_cast<unsigned int>(threads_d), 0, main_stream>>>(
        pooled_new_dev, d_new_ids, reinterpret_cast<__half*>(st.d_idx_pooled),
        0, n_new_cap, MP, cfg_.head_dim_idx
    );
    if (do_prof) (void) cudaEventRecord(profiler_->ev[1], main_stream);

    // 2. Reset 1-layer stateful prefill page cache
    pf_cur_epoch_host_ = 0u;
    qsa_prefill_cache_reset_kernel<<<1, 256, 0, main_stream>>>(
        d_pf_slot_to_pool_, d_pf_slot_ref_, d_pf_slot_epoch_,
        d_pf_slot_last_tile_, d_pf_slot_use_cnt_,
        d_pf_clock_hand_, d_pf_cur_epoch_, d_pf_gen_, d_pf_pool_gen_,
        pf_p_cap_, MP, direct_map
    );
    if (do_prof) (void) cudaEventRecord(profiler_->ev[2], main_stream);

    // 3. Copy 0..(kpool-1) prior boundary tokens + current chunk K/V into [base_chunk - bnd_tail .. base_chunk + n_tokens - 1]
    //    Pass live device d_seq_len & d_ring_lo so boundary reads after captured decode hit exact FP16/BF16 ring!
    dispatch_qsa_prefill_copy_chunk(
        cfg_, k_cur_dev, v_cur_dev,
        st.d_kv_tail_ring_k, st.d_kv_tail_ring_v,
        st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
        d_wht_signs_, dst_k_dev, dst_v_dev,
        start_pos, n_tokens, base_chunk, prefill_kv_len,
        st.d_seq_len, st.d_ring_lo, main_stream
    );
    if (do_prof) (void) cudaEventRecord(profiler_->ev[3], main_stream);

    // 4. Archive current chunk into pinned host INT8/WHT-INT4 & last min(n_tokens, R_raw) into GPU ring
    //    (does NOT advance d_seq_len yet — prefill_commit advances d_seq_len & d_ring_lo after attention!)
    dispatch_qsa_append_kv(
        cfg_, k_cur_dev, v_cur_dev,
        st.d_kv_tail_ring_k, st.d_kv_tail_ring_v,
        st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
        d_wht_signs_, nullptr, nullptr, start_pos, false, false, 0, n_tokens, main_stream
    );
    if (do_prof) {
        (void) cudaEventRecord(profiler_->ev[4], main_stream);
        (void) cudaEventSynchronize(profiler_->ev[4]);
        auto& cs = profiler_->chunks[start_pos];
        cs.start_pos      = start_pos;
        cs.n_tokens       = n_tokens;
        cs.prefill_kv_len = prefill_kv_len;
        cs.direct_map     = direct_map ? 1 : 0;
        cs.setup_calls   += 1;
        cs.setup_scatter_us    += QsaProfiler::elapsed_us(profiler_->ev[0], profiler_->ev[1]);
        cs.setup_reset_us      += QsaProfiler::elapsed_us(profiler_->ev[1], profiler_->ev[2]);
        cs.setup_copy_chunk_us += QsaProfiler::elapsed_us(profiler_->ev[2], profiler_->ev[3]);
        cs.setup_archive_us    += QsaProfiler::elapsed_us(profiler_->ev[3], profiler_->ev[4]);
        cs.setup_total_us      += QsaProfiler::elapsed_us(profiler_->ev[0], profiler_->ev[4]);
    }

    // 5. Phase-1 Chunk-Wide Batched Score + Radix Top-K + Future-Aware Belady Stats!
    //    Scores & Top-Ks up to pf_work_q_cap_ (128+) queries per launch for L2 reuse & 100% SM saturation,
    //    then computes exact future last_tile & use_cnt across the chunk to cut CLOCK PCIe thrashing ~2.5x!
    pf_chunk_topk_valid_ = false;
    pf_chunk_q_tile_     = 0;
    if (q_idx_chunk_dev != nullptr && d_pf_chunk_topk_ != nullptr && d_pf_scores_scratch_ != nullptr && pf_work_q_cap_ > 0) {
        const int32_t ntp = cfg_.n_top_pool();
        const int32_t eff_qt = (q_tile_hint > 0) ? q_tile_hint : cfg_.prefill_q_tile();
        double batch_score_us = 0.0, batch_topk_us = 0.0, future_us = 0.0;

        for (int32_t b0 = 0; b0 < n_tokens; b0 += pf_work_q_cap_) {
            const int32_t bq = std::min<int32_t>(pf_work_q_cap_, n_tokens - b0);
            const int32_t batch_start_pos = start_pos + b0;
            const int32_t batch_max_vis   = (batch_start_pos + bq) / cfg_.kpool;
            const float*  q_batch_dev     = q_idx_chunk_dev + static_cast<int64_t>(b0) * cfg_.n_head_idx * cfg_.head_dim_idx;
            int32_t*      topk_batch_out  = d_pf_chunk_topk_ + static_cast<int64_t>(b0) * ntp;

            if (do_prof) (void) cudaEventRecord(profiler_->ev[5], main_stream);
            if (batch_max_vis > ntp) {
#if !OASIS_HIP
                if (cc_major_ >= 7 && bq >= 16 && cfg_.head_dim_idx <= 128 && (cfg_.head_dim_idx % 16) == 0) {
                    const int32_t ld = cfg_.head_dim_idx + 8;
                    const size_t off_f = (static_cast<size_t>(64 + 32) * ld * sizeof(__half) + 31u) & ~static_cast<size_t>(31u);
                    const size_t smem  = off_f + static_cast<size_t>(32 * 64 + 8 * 256) * sizeof(float);
                    const dim3 grid(static_cast<unsigned int>((bq + 31) / 32),
                                    static_cast<unsigned int>((batch_max_vis + 63) / 64));
                    qsa_score_pools_tile_wmma_kernel<<<grid, 256, smem, main_stream>>>(
                        q_batch_dev, reinterpret_cast<const __half*>(st.d_idx_pooled),
                        d_pf_scores_scratch_, batch_start_pos, bq,
                        cfg_.kpool, cfg_.n_head_idx, cfg_.head_dim_idx, MP
                    );
                } else
#else
                // HIP: one launch shape for every AMD target; the device pass picks MFMA (CDNA) or the
                // conflict-free half2 body (RDNA / GCN) per --offload-arch.
                if (bq >= 16 && cfg_.head_dim_idx <= 128 && (cfg_.head_dim_idx % 16) == 0) {
                    const size_t smem = static_cast<size_t>(kQsaHipScoreKTile + kQsaHipScoreQTile) *
                                        (cfg_.head_dim_idx + kQsaHipScoreLdPad) * sizeof(__half);
                    const dim3 grid(static_cast<unsigned int>((batch_max_vis + kQsaHipScoreKTile - 1) / kQsaHipScoreKTile),
                                    static_cast<unsigned int>((bq + kQsaHipScoreQTile - 1) / kQsaHipScoreQTile));
                    qsa_score_pools_tile_mfma_kernel<<<grid, 256, smem, main_stream>>>(
                        q_batch_dev, reinterpret_cast<const __half*>(st.d_idx_pooled),
                        d_pf_scores_scratch_, batch_start_pos, bq,
                        cfg_.kpool, cfg_.n_head_idx, cfg_.head_dim_idx, MP
                    );
                } else
#endif
                if (bq >= 8) {
                    const dim3 grid(static_cast<unsigned int>((batch_max_vis + 31) / 32),
                                    static_cast<unsigned int>((bq + 7) / 8));
                    const size_t smem = static_cast<size_t>(32) * (cfg_.head_dim_idx + 8) * sizeof(__half) +
                                        static_cast<size_t>(8)  * cfg_.head_dim_idx * sizeof(float);
                    qsa_score_pools_tile_kernel<<<grid, 256, smem, main_stream>>>(
                        q_batch_dev, reinterpret_cast<const __half*>(st.d_idx_pooled),
                        d_pf_scores_scratch_, batch_start_pos, bq,
                        cfg_.kpool, cfg_.n_head_idx, cfg_.head_dim_idx, MP
                    );
                } else {
                    qsa_score_pools_vec_kernel<<<dim3(256u, static_cast<unsigned int>(bq)), 256, 0, main_stream>>>(
                        q_batch_dev, reinterpret_cast<const __half*>(st.d_idx_pooled),
                        d_pf_scores_scratch_, nullptr, batch_start_pos + bq,
                        0, bq, cfg_.kpool, cfg_.n_head_idx, cfg_.head_dim_idx, MP, true
                    );
                }
            }
            if (do_prof) (void) cudaEventRecord(profiler_->ev[6], main_stream);

            qsa_radix_topk_kernel<<<static_cast<unsigned int>(bq), 512, 0, main_stream>>>(
                d_pf_scores_scratch_, topk_batch_out,
                nullptr, batch_start_pos, bq, cfg_.kpool, MP, ntp, true
            );
            if (do_prof) {
                (void) cudaEventRecord(profiler_->ev[7], main_stream);
                (void) cudaEventSynchronize(profiler_->ev[7]);
                batch_score_us += QsaProfiler::elapsed_us(profiler_->ev[5], profiler_->ev[6]);
                batch_topk_us  += QsaProfiler::elapsed_us(profiler_->ev[6], profiler_->ev[7]);
            }
        }

        if (!direct_map && prior_pools > 0 && d_pf_pool_last_tile_ != nullptr && d_pf_pool_use_cnt_ != nullptr) {
            if (do_prof) (void) cudaEventRecord(profiler_->ev[5], main_stream);
            (void) cudaMemsetAsync(d_pf_pool_last_tile_, 0xFF, static_cast<size_t>(prior_pools) * sizeof(int32_t), main_stream);
            (void) cudaMemsetAsync(d_pf_pool_use_cnt_,   0,    static_cast<size_t>(prior_pools) * sizeof(uint32_t), main_stream);
            const int64_t total_entries = static_cast<int64_t>(n_tokens) * ntp;
            const unsigned int f_grid = static_cast<unsigned int>(std::min<int64_t>(256, (total_entries + 255) / 256));
            qsa_prefill_future_stats_kernel<<<f_grid, 256, 0, main_stream>>>(
                d_pf_chunk_topk_, n_tokens, ntp, eff_qt, prior_pools,
                d_pf_pool_last_tile_, d_pf_pool_use_cnt_
            );
            if (do_prof) {
                (void) cudaEventRecord(profiler_->ev[6], main_stream);
                (void) cudaEventSynchronize(profiler_->ev[6]);
                future_us = QsaProfiler::elapsed_us(profiler_->ev[5], profiler_->ev[6]);
            }
        }

        if (do_prof) {
            auto& cs = profiler_->chunks[start_pos];
            cs.tile_score_us += batch_score_us;
            cs.tile_topk_us  += batch_topk_us;
            cs.tile_plan_us  += future_us;
            cs.tile_total_us += (batch_score_us + batch_topk_us + future_us);
        }

        pf_chunk_topk_valid_ = true;
        pf_chunk_q_tile_     = eff_qt;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "qsa prefill_setup kernels");
    return record_slot_main_done(slot_id, main_stream);
}

OasisGgmlStatus OasisQsaMultiSlotPool::prefill_tile_prepare_f32(
    int32_t slot_id,
    int32_t layer,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t tile_offset,
    int32_t tile_tokens,
    int32_t prefill_kv_len,
    bool is_last_tile,
    bool is_final_prefill_chunk,
    const float* q_idx_tile_dev,
    void* prefill_k_dev,
    void* prefill_v_dev,
    void* dst_mask_dev,
    cudaStream_t main_stream,
    int32_t* dst_kv_rows_dev,
    int32_t kv_rows_cols,
    int32_t tile_idx,
    bool coalesce_fence
) {
    OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (!prefill_k_ || !d_pf_scores_scratch_ || !d_pf_topk_scratch_ ||
        start_pos < 0 || n_tokens < 1 || tile_offset < 0 || tile_tokens < 1 ||
        tile_offset + tile_tokens > n_tokens ||
        tile_tokens > prefill_cap_q_tile_ || tile_tokens > pf_work_q_cap_ ||
        prefill_kv_len > prefill_cap_kv_len_ ||
        !q_idx_tile_dev || !prefill_k_dev || !prefill_v_dev || !dst_mask_dev) {
        last_error_ = "OasisQsaMultiSlotPool::prefill_tile_prepare_f32: invalid arguments or prefill scratch not sized";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (dst_kv_rows_dev != nullptr) {
        const int32_t raw_kvr_cols = 8 * cfg_.n_top_pool() * cfg_.kpool + 8 + cfg_.kpool;
        const int32_t min_kvr_cols = ((raw_kvr_cols + 255) / 256) * 256;
        const size_t need_mask_bytes = static_cast<size_t>(tile_tokens) * static_cast<size_t>(std::max<int32_t>(0, kv_rows_cols)) * sizeof(__half);
        if (kv_rows_cols < min_kvr_cols || kv_rows_cols > pf_kv_rows_cols_ || kv_rows_cols > prefill_kv_len ||
            (tile_tokens % 8) != 0 || (tile_tokens / 8) > pf_kv_rows_slices_ ||
            !d_pf_slice_gen_ || !d_pf_slice_u_ || !d_pf_slice_meta_ ||
            need_mask_bytes > prefill_mask_bytes_) {
            last_error_ = "OasisQsaMultiSlotPool::prefill_tile_prepare_f32: compact kv_rows request out of valid capacity bounds";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }

    const int32_t MP = cfg_.max_pools();
    const int32_t tile_start_pos = start_pos + tile_offset;
    const int32_t max_vis = (tile_start_pos + tile_tokens) / cfg_.kpool;
    const int32_t prior_pools = (start_pos > 0) ? (start_pos / cfg_.kpool) : 0;
    const bool    direct_map  = (prior_pools <= pf_p_cap_);
    const int32_t eff_p_cap   = direct_map ? prior_pools : pf_p_cap_;
    const int32_t base_chunk  = (start_pos > 0) ? (eff_p_cap * cfg_.kpool + cfg_.kpool) : 0;
    if (prefill_kv_len < base_chunk + n_tokens) {
        last_error_ = "OasisQsaMultiSlotPool::prefill_tile_prepare_f32: prefill_kv_len too small for chunk";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (!direct_map && static_cast<int64_t>(tile_tokens) * cfg_.n_top_pool() > pf_p_cap_) {
        last_error_ = "OasisQsaMultiSlotPool::prefill_tile_prepare_f32: CLOCK mode requires tile_tokens * n_top_pool <= pf_p_cap_";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa prefill_tile)");

    SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    LayerSlotState& st = slot.layers[static_cast<size_t>(layer)];

    const bool do_prof = (profiler_ != nullptr && profiler_->events_ok);
    if (do_prof) {
        profiler_->in_prefill    = true;
        profiler_->cur_start_pos = start_pos;
        (void) cudaEventRecord(profiler_->ev[0], main_stream);
    }

    const bool use_chunk_topk = (pf_chunk_topk_valid_ && d_pf_chunk_topk_ != nullptr);
    const int32_t* tile_topk = use_chunk_topk
        ? (d_pf_chunk_topk_ + static_cast<int64_t>(tile_offset) * cfg_.n_top_pool())
        : d_pf_topk_scratch_;

    // 1-2. Legacy per-tile scoring + Top-K (skipped when precomputed chunk-wide in prefill_setup_f32!)
    if (!use_chunk_topk) {
        if (max_vis > cfg_.n_top_pool()) {
#if !OASIS_HIP
            if (cc_major_ >= 7 && tile_tokens >= 16 && cfg_.head_dim_idx <= 128 && (cfg_.head_dim_idx % 16) == 0) {
                const int32_t ld = cfg_.head_dim_idx + 8;
                const size_t off_f = (static_cast<size_t>(64 + 32) * ld * sizeof(__half) + 31u) & ~static_cast<size_t>(31u);
                const size_t smem  = off_f + static_cast<size_t>(32 * 64 + 8 * 256) * sizeof(float);
                const dim3 grid(static_cast<unsigned int>((tile_tokens + 31) / 32),
                                static_cast<unsigned int>((max_vis + 63) / 64));
                qsa_score_pools_tile_wmma_kernel<<<grid, 256, smem, main_stream>>>(
                    q_idx_tile_dev, reinterpret_cast<const __half*>(st.d_idx_pooled),
                    d_pf_scores_scratch_, tile_start_pos, tile_tokens,
                    cfg_.kpool, cfg_.n_head_idx, cfg_.head_dim_idx, MP
                );
            } else
#else
            // HIP: one launch shape for every AMD target; the device pass picks MFMA (CDNA) or the
            // conflict-free half2 body (RDNA / GCN) per --offload-arch.
            if (tile_tokens >= 16 && cfg_.head_dim_idx <= 128 && (cfg_.head_dim_idx % 16) == 0) {
                const size_t smem = static_cast<size_t>(kQsaHipScoreKTile + kQsaHipScoreQTile) *
                                    (cfg_.head_dim_idx + kQsaHipScoreLdPad) * sizeof(__half);
                const dim3 grid(static_cast<unsigned int>((max_vis + kQsaHipScoreKTile - 1) / kQsaHipScoreKTile),
                                static_cast<unsigned int>((tile_tokens + kQsaHipScoreQTile - 1) / kQsaHipScoreQTile));
                qsa_score_pools_tile_mfma_kernel<<<grid, 256, smem, main_stream>>>(
                    q_idx_tile_dev, reinterpret_cast<const __half*>(st.d_idx_pooled),
                    d_pf_scores_scratch_, tile_start_pos, tile_tokens,
                    cfg_.kpool, cfg_.n_head_idx, cfg_.head_dim_idx, MP
                );
            } else
#endif
            if (tile_tokens >= 8) {
                const dim3 grid(static_cast<unsigned int>((max_vis + 31) / 32),
                                static_cast<unsigned int>((tile_tokens + 7) / 8));
                const size_t smem = static_cast<size_t>(32) * (cfg_.head_dim_idx + 8) * sizeof(__half) +
                                    static_cast<size_t>(8)  * cfg_.head_dim_idx * sizeof(float);
                qsa_score_pools_tile_kernel<<<grid, 256, smem, main_stream>>>(
                    q_idx_tile_dev, reinterpret_cast<const __half*>(st.d_idx_pooled),
                    d_pf_scores_scratch_, tile_start_pos, tile_tokens,
                    cfg_.kpool, cfg_.n_head_idx, cfg_.head_dim_idx, MP
                );
            } else {
                qsa_score_pools_vec_kernel<<<dim3(256u, static_cast<unsigned int>(tile_tokens)), 256, 0, main_stream>>>(
                    q_idx_tile_dev, reinterpret_cast<const __half*>(st.d_idx_pooled),
                    d_pf_scores_scratch_, nullptr, tile_start_pos + tile_tokens,
                    0, tile_tokens, cfg_.kpool, cfg_.n_head_idx, cfg_.head_dim_idx, MP, true
                );
            }
        }
        if (do_prof) (void) cudaEventRecord(profiler_->ev[1], main_stream);

        qsa_radix_topk_kernel<<<static_cast<unsigned int>(tile_tokens), 512, 0, main_stream>>>(
            d_pf_scores_scratch_, d_pf_topk_scratch_,
            nullptr, tile_start_pos, tile_tokens, cfg_.kpool, MP, cfg_.n_top_pool(), true
        );
        if (do_prof) (void) cudaEventRecord(profiler_->ev[2], main_stream);
    } else {
        if (do_prof) {
            (void) cudaEventRecord(profiler_->ev[1], main_stream);
            (void) cudaEventRecord(profiler_->ev[2], main_stream);
        }
    }

    // 3. Plan hits/misses in the 1-layer prefill page cache:
    //    Pass 1 (multi-CTA): hit-pin + unique-miss deduplication (finishes completely in direct_map mode)
    //    Pass 2 (1 CTA, coalesced): Future-Aware Belady / CLOCK victim eviction + rebind (CLOCK mode only)
    const int32_t eff_tile_idx = (tile_idx >= 0) ? tile_idx : ((pf_chunk_q_tile_ > 0) ? (tile_offset / pf_chunk_q_tile_) : -1);
    const bool use_future = (use_chunk_topk && !direct_map && eff_tile_idx >= 0 &&
                             d_pf_pool_last_tile_ != nullptr && d_pf_pool_use_cnt_ != nullptr);
    ++pf_cur_epoch_host_;
    if (pf_cur_epoch_host_ == 0u) pf_cur_epoch_host_ = 1u;
    (void) cudaMemsetAsync(d_miss_count_, 0, sizeof(int32_t), main_stream);
    const int32_t total_topk = tile_tokens * cfg_.n_top_pool();
    const unsigned int p1_grid = (prior_pools > 0)
        ? static_cast<unsigned int>(std::min<int32_t>(32, std::max<int32_t>(1, (total_topk + 255) / 256)))
        : 1u;
    qsa_prefill_plan_pass1_kernel<<<p1_grid, 256, 0, main_stream>>>(
        tile_topk, tile_tokens, cfg_.n_top_pool(), prior_pools, eff_p_cap,
        d_pf_slot_to_pool_, d_pf_pool_to_slot_, d_pf_pool_gen_,
        d_pf_slot_ref_, d_pf_slot_epoch_, pf_cur_epoch_host_, d_pf_gen_,
        d_miss_pools_, d_miss_slots_, d_miss_count_,
        (is_last_tile && is_final_prefill_chunk) ? d_pf_last_topk_ : nullptr,
        direct_map
    );
    if (!direct_map && prior_pools > 0) {
        qsa_prefill_plan_pass2_kernel<<<1, 512, 0, main_stream>>>(
            eff_p_cap, MP,
            d_pf_slot_to_pool_, d_pf_pool_to_slot_, d_pf_pool_gen_,
            d_pf_slot_ref_, d_pf_slot_epoch_,
            d_pf_slot_last_tile_, d_pf_slot_use_cnt_,
            d_pf_clock_hand_, pf_cur_epoch_host_, d_pf_gen_,
            d_miss_pools_, d_miss_slots_, d_miss_count_,
            use_future ? d_pf_pool_last_tile_ : nullptr,
            use_future ? d_pf_pool_use_cnt_   : nullptr,
            use_future ? eff_tile_idx         : -1
        );
    }
    if (do_prof) (void) cudaEventRecord(profiler_->ev[3], main_stream);

    // 4. Fill ONLY misses from host UVA into prefill_k/v (16B vectorized loads, 4*SM grid-stride for PCIe saturation!)
    if (prior_pools > 0) {
        dispatch_qsa_fill_miss(
            cfg_, d_miss_pools_, d_miss_slots_, d_miss_count_,
            nullptr, nullptr, 0, nullptr, nullptr,
            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
            d_wht_signs_, prefill_k_dev, prefill_v_dev,
            static_cast<int32_t>(std::min<int64_t>(eff_p_cap, static_cast<int64_t>(tile_tokens) * cfg_.n_top_pool())),
            sm_count_, prefill_kv_len, main_stream
        );
    }
    if (do_prof) (void) cudaEventRecord(profiler_->ev[4], main_stream);

    // 5. Build either compact per-8-query kv_rows + mask (for ggml_flash_attn_ext_rows) or full FP16 mask
    const bool use_kv_rows = (dst_kv_rows_dev != nullptr && kv_rows_cols > 0 && (tile_tokens % 8) == 0 &&
                              d_pf_slice_gen_ != nullptr && d_pf_slice_u_ != nullptr && d_pf_slice_meta_ != nullptr &&
                              (tile_tokens / 8) <= pf_kv_rows_slices_);
    if (use_kv_rows) {
        ++pf_slice_gen_cur_;
        if (pf_slice_gen_cur_ == 0u || pf_slice_gen_cur_ >= 0xFFFFFFF0u) {
            (void) cudaMemsetAsync(
                d_pf_slice_gen_, 0,
                static_cast<size_t>(pf_kv_rows_slices_) * static_cast<size_t>(MP) * sizeof(uint32_t),
                main_stream
            );
            pf_slice_gen_cur_ = 1u;
        }
        const int32_t n_slices = tile_tokens / 8;
        qsa_prefill_tile_kv_rows_dedup_kernel<<<static_cast<unsigned int>(n_slices), 512, 0, main_stream>>>(
            dst_kv_rows_dev,
            d_pf_slice_meta_,
            tile_topk,
            d_pf_slice_gen_,
            d_pf_slice_u_,
            pf_slice_gen_cur_,
            d_pf_pool_to_slot_, d_pf_pool_gen_, d_pf_gen_,
            start_pos, tile_offset, prefill_kv_len, base_chunk,
            cfg_.kpool, cfg_.n_top_pool(), eff_p_cap, MP, kv_rows_cols
        );
        qsa_prefill_tile_kv_rows_mask_kernel<<<static_cast<unsigned int>(tile_tokens), 256, 0, main_stream>>>(
            dst_kv_rows_dev,
            reinterpret_cast<__half*>(dst_mask_dev),
            d_pf_slice_meta_,
            tile_topk,
            d_pf_slice_gen_,
            d_pf_slice_u_,
            pf_slice_gen_cur_,
            start_pos, tile_offset, base_chunk,
            cfg_.kpool, cfg_.n_top_pool(), MP, kv_rows_cols
        );
    } else {
        qsa_prefill_tile_mask_kernel<<<static_cast<unsigned int>(tile_tokens), 256, 0, main_stream>>>(
            reinterpret_cast<__half*>(dst_mask_dev),
            tile_topk, d_pf_pool_to_slot_, d_pf_pool_gen_, d_pf_gen_,
            start_pos, tile_offset, tile_tokens, prefill_kv_len, base_chunk,
            cfg_.kpool, cfg_.n_top_pool(), eff_p_cap
        );
    }
    if (do_prof) {
        (void) cudaEventRecord(profiler_->ev[5], main_stream);
        int32_t mc = 0;
        (void) cudaMemcpyAsync(&mc, d_miss_count_, sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream);
        (void) cudaEventSynchronize(profiler_->ev[5]);
        auto& cs = profiler_->chunks[start_pos];
        if (tile_offset == 0) cs.q_tile = tile_tokens;
        cs.tile_calls        += 1;
        cs.tile_score_us     += QsaProfiler::elapsed_us(profiler_->ev[0], profiler_->ev[1]);
        cs.tile_topk_us      += QsaProfiler::elapsed_us(profiler_->ev[1], profiler_->ev[2]);
        cs.tile_plan_us      += QsaProfiler::elapsed_us(profiler_->ev[2], profiler_->ev[3]);
        cs.tile_fill_miss_us += QsaProfiler::elapsed_us(profiler_->ev[3], profiler_->ev[4]);
        cs.tile_mask_us      += QsaProfiler::elapsed_us(profiler_->ev[4], profiler_->ev[5]);
        cs.tile_total_us     += QsaProfiler::elapsed_us(profiler_->ev[0], profiler_->ev[5]);
        cs.miss_sum          += mc;
        if (mc > cs.miss_max) cs.miss_max = mc;
        profiler_->record_tile_unions(cs, tile_topk, tile_tokens, prior_pools, is_last_tile, main_stream);
    }

    (void) n_tokens;
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "qsa prefill_tile_prepare kernels");
#if OASIS_HIP
    // Coalesced HIP fence (opted in by the ggml-cuda/hip graph executor, which runs setup -> tiles
    // -> commit in one graph segment on ctx.stream() and records a post-graph completion fence).
    // Standalone callers keep coalesce_fence=false so interrupted prefills stay fenced per tile.
    if (coalesce_fence && !is_last_tile) return OasisGgmlStatus::OK;
#else
    (void) coalesce_fence;
#endif
    return record_slot_main_done(slot_id, main_stream);
}

OasisGgmlStatus OasisQsaMultiSlotPool::prefill_commit_f32(
    int32_t slot_id,
    int32_t layer,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t prefill_kv_len,
    bool is_final_prefill_chunk,
    const void* prefill_k_dev,
    const void* prefill_v_dev,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa prefill_commit)");

    SlotState& slot = slots_[static_cast<size_t>(slot_id)];
    LayerSlotState& st = slot.layers[static_cast<size_t>(layer)];
    const int32_t new_len = start_pos + n_tokens;

    const bool do_prof = (profiler_ != nullptr && profiler_->events_ok);
    if (do_prof) (void) cudaEventRecord(profiler_->ev[0], main_stream);

    // 1. Commit d_seq_len and monotonic d_ring_lo
    const int32_t R_raw = OasisQsaConfig::kRecentTailRing;
    qsa_advance_seq_len_kernel<<<1, 1, 0, main_stream>>>(
        st.d_seq_len, st.d_ring_lo, 0, true, new_len, R_raw, false, 0);
    st.seq_len            = new_len;
    st.device_state_dirty = false;
    slot.max_device_seq_len = std::max(slot.max_device_seq_len, new_len);
    slot.ring_lo_bound      = std::max<int32_t>(slot.ring_lo_bound, new_len - R_raw);
    if (do_prof) (void) cudaEventRecord(profiler_->ev[1], main_stream);

    // 2. If final prefill chunk, warm CLOCK hot slab from d_pf_last_topk via pure HBM->HBM copy!
    if (is_final_prefill_chunk && prefill_k_dev && prefill_v_dev && new_len >= cfg_.kpool) {
        const int32_t WP = cfg_.hot_pages();
        const int32_t MP = cfg_.max_pools();
        const int32_t ntp = cfg_.n_top_pool();
        const int32_t prior_pools = (start_pos > 0) ? (start_pos / cfg_.kpool) : 0;
        const int32_t eff_p_cap   = (prior_pools <= pf_p_cap_) ? prior_pools : pf_p_cap_;
        const int32_t base_chunk  = (start_pos > 0) ? (eff_p_cap * cfg_.kpool + cfg_.kpool) : 0;

        qsa_warm_clock_bind_kernel<<<1, 256, 0, main_stream>>>(
            d_pf_last_topk_, d_pf_pool_to_slot_, d_pf_pool_gen_, d_pf_gen_,
            st.d_slot_to_pool, st.d_pool_to_slot, st.d_slot_ref, st.d_slot_epoch,
            st.d_clock_hand, st.d_cur_epoch,
            start_pos, base_chunk, prefill_kv_len, WP, eff_p_cap, cfg_.kpool, ntp, MP
        );
        dim3 grid(static_cast<unsigned int>(std::min(ntp, WP)), static_cast<unsigned int>(cfg_.n_head_kv));
        if (cfg_.kv_dtype == OasisGgmlDType::BF16) {
            qsa_warm_clock_from_prefill_kernel<oasis_bf16><<<grid, 256, 0, main_stream>>>(
                d_pf_last_topk_, d_pf_pool_to_slot_, d_pf_pool_gen_, d_pf_gen_,
                reinterpret_cast<const oasis_bf16*>(prefill_k_dev),
                reinterpret_cast<const oasis_bf16*>(prefill_v_dev),
                reinterpret_cast<oasis_bf16*>(st.hot_k),
                reinterpret_cast<oasis_bf16*>(st.hot_v),
                st.d_slot_to_pool, st.d_pool_to_slot, st.d_slot_ref, st.d_slot_epoch,
                st.d_clock_hand, st.d_cur_epoch,
                start_pos, base_chunk, cfg_.n_head_kv, prefill_kv_len, cfg_.hot_kv_len(),
                WP, eff_p_cap, cfg_.head_dim, cfg_.kpool, ntp, MP
            );
        } else {
            qsa_warm_clock_from_prefill_kernel<__half><<<grid, 256, 0, main_stream>>>(
                d_pf_last_topk_, d_pf_pool_to_slot_, d_pf_pool_gen_, d_pf_gen_,
                reinterpret_cast<const __half*>(prefill_k_dev),
                reinterpret_cast<const __half*>(prefill_v_dev),
                reinterpret_cast<__half*>(st.hot_k),
                reinterpret_cast<__half*>(st.hot_v),
                st.d_slot_to_pool, st.d_pool_to_slot, st.d_slot_ref, st.d_slot_epoch,
                st.d_clock_hand, st.d_cur_epoch,
                start_pos, base_chunk, cfg_.n_head_kv, prefill_kv_len, cfg_.hot_kv_len(),
                WP, eff_p_cap, cfg_.head_dim, cfg_.kpool, ntp, MP
            );
        }
    }
    if (do_prof) {
        (void) cudaEventRecord(profiler_->ev[2], main_stream);
        (void) cudaEventSynchronize(profiler_->ev[2]);
        auto& cs = profiler_->chunks[start_pos];
        cs.commit_calls      += 1;
        cs.commit_advance_us += QsaProfiler::elapsed_us(profiler_->ev[0], profiler_->ev[1]);
        cs.commit_warm_us    += QsaProfiler::elapsed_us(profiler_->ev[1], profiler_->ev[2]);
        cs.commit_total_us   += QsaProfiler::elapsed_us(profiler_->ev[0], profiler_->ev[2]);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "qsa prefill_commit kernels");
    pf_chunk_topk_valid_ = false;
    return record_slot_main_done(slot_id, main_stream);
}

// ----------------------------------------------------------------------------
// Synchronization, CUDA-Graph Hooks & Telemetry
// ----------------------------------------------------------------------------
OasisGgmlStatus OasisQsaMultiSlotPool::join_all_pending_to_stream(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa join_all)");
    for (int32_t s = 0; s < n_slots_; ++s) {
        OasisGgmlStatus st = wait_slot_mutation_ready(s, main_stream);
        if (st != OasisGgmlStatus::OK) return st;
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisQsaMultiSlotPool::record_main_stream_done(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa record_main_done)");
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(main_stream, &cap_status) == cudaSuccess &&
        cap_status == cudaStreamCaptureStatusActive) {
        return OasisGgmlStatus::OK;
    }
    for (int32_t s = 0; s < n_slots_; ++s) {
        if (!slots_[static_cast<size_t>(s)].allocated) continue;
        OasisGgmlStatus rs = record_slot_main_done(s, main_stream);
        if (rs != OasisGgmlStatus::OK) return rs;
    }
    return OasisGgmlStatus::OK;
}

void OasisQsaMultiSlotPool::mark_device_state_dirty(int32_t max_delta_tokens) noexcept {
    for (auto& slot : slots_) {
        if (!slot.allocated) continue;
        for (auto& st : slot.layers) {
            st.device_state_dirty = true;
        }
        if (max_delta_tokens > 0 && slot.len_bound_valid) {
            if (slot.max_device_seq_len <= INT32_MAX - max_delta_tokens) {
                slot.max_device_seq_len += max_delta_tokens;
                slot.ring_lo_bound = std::max<int32_t>(
                    slot.ring_lo_bound, slot.max_device_seq_len - OasisQsaConfig::kRecentTailRing);
            } else {
                slot.len_bound_valid = false;
            }
        } else if (max_delta_tokens != 0) {
            slot.len_bound_valid = false;
        }
    }
}

OasisGgmlStatus OasisQsaMultiSlotPool::sync_background() {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (!dev_guard.ok()) return set_cuda_error(dev_guard.err, "cudaSetDevice(qsa sync_bg)");
    for (auto& slot : slots_) {
        if (slot.allocated && slot.mut_pending) {
            // Synchronize mut_done_event (not just slot.mut_stream) because reset_slot may record on a caller stream!
            cudaError_t err = cudaEventSynchronize(slot.mut_done_event);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaEventSynchronize(qsa mut_done_event)");
            slot.mut_pending       = false;
            slot.mut_joined_stream = nullptr;
            slot.mut_joined_valid  = false;
        }
    }
    return OasisGgmlStatus::OK;
}

bool OasisQsaMultiSlotPool::has_pending_mutation() const noexcept {
    for (const auto& slot : slots_) {
        if (slot.allocated && slot.mut_pending) return true;
    }
    return false;
}

bool OasisQsaMultiSlotPool::has_pending_mutation_slot(int32_t slot_id) const noexcept {
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) return false;
    return slots_[static_cast<size_t>(slot_id)].allocated && slots_[static_cast<size_t>(slot_id)].mut_pending;
}

int32_t OasisQsaMultiSlotPool::logical_seq_len(int32_t slot_id, int32_t layer) {
    if (validate_slot(slot_id) != OasisGgmlStatus::OK) return -1;
    if (layer < 0 || layer >= cfg_.n_full_layers) return -1;
    if (!slots_[static_cast<size_t>(slot_id)].allocated) return 0;
    if (sync_slot_seq_len_from_device(slot_id) != OasisGgmlStatus::OK) return -1;
    return slots_[static_cast<size_t>(slot_id)].layers[static_cast<size_t>(layer)].seq_len;
}

uint64_t OasisQsaMultiSlotPool::cumulative_hits(int32_t slot_id, int32_t layer) const {
    if (validate_slot(slot_id) != OasisGgmlStatus::OK || layer < 0 || layer >= cfg_.n_full_layers) return 0;
    const auto& slot = slots_[static_cast<size_t>(slot_id)];
    if (!slot.allocated) return 0;
    uint64_t v = 0;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    (void) cudaMemcpy(&v, slot.layers[static_cast<size_t>(layer)].d_hit_counter, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return v;
}

uint64_t OasisQsaMultiSlotPool::cumulative_misses(int32_t slot_id, int32_t layer) const {
    if (validate_slot(slot_id) != OasisGgmlStatus::OK || layer < 0 || layer >= cfg_.n_full_layers) return 0;
    const auto& slot = slots_[static_cast<size_t>(slot_id)];
    if (!slot.allocated) return 0;
    uint64_t v = 0;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    (void) cudaMemcpy(&v, slot.layers[static_cast<size_t>(layer)].d_miss_counter, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return v;
}

}  // namespace oasiskv
