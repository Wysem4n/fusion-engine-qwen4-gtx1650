#include "oasiskv.cuh"
#include "oasiskv_ggml.h"
#include "ggml-impl.h"
#include "oasiskv_gpu_compat.cuh"  // CUDA / ROCm-HIP runtime + fp16/bf16 headers and missing API maps

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace {

// Tagged handle wrapping either a standard Quest/Sphere pool or a native QSA (Path 2b) pool.
struct OasisCudaPoolHandle {
    bool is_qsa = false;
    int32_t device_id = 0;
    std::unique_ptr<oasiskv::OasisGgmlMultiSlotPool> std_pool;
    std::unique_ptr<oasiskv::OasisQsaMultiSlotPool>  qsa_pool;

    const std::string & last_error() const noexcept {
        return is_qsa ? qsa_pool->last_error() : std_pool->last_error();
    }
    int32_t n_slots() const noexcept {
        return is_qsa ? qsa_pool->n_slots() : std_pool->n_slots();
    }
    bool is_using_uva() const noexcept {
        return is_qsa ? qsa_pool->is_using_uva() : std_pool->is_using_uva();
    }
};

// Active OasisKV pool registry for O(1) CUDA-graph pre-launch / pre-end-capture hooks.
// When OasisKV is unused (g_active_pool_count == 0), hooks return in 1 atomic load with zero mutex overhead.
static std::atomic<int32_t> g_active_pool_count{0};
static std::mutex g_active_pools_mutex;
static std::vector<OasisCudaPoolHandle *> g_active_pools;

static void register_active_pool(OasisCudaPoolHandle * handle) {
    std::lock_guard<std::mutex> lock(g_active_pools_mutex);
    g_active_pools.push_back(handle);
    g_active_pool_count.fetch_add(1, std::memory_order_release);
}

static void unregister_active_pool(OasisCudaPoolHandle * handle) {
    std::lock_guard<std::mutex> lock(g_active_pools_mutex);
    auto it = std::find(g_active_pools.begin(), g_active_pools.end(), handle);
    if (it != g_active_pools.end()) {
        g_active_pools.erase(it);
        g_active_pool_count.fetch_sub(1, std::memory_order_release);
    }
}

// Shared causal FP16 prefill mask builder (ne = [total_kv_len, n_tokens, 1, 1]):
__global__ void oasiskv_prefill_causal_mask_f16_kernel(
        __half * __restrict__ mask_out,
        int32_t n_tokens,
        int32_t total_kv_len,
        int32_t start_pos,
        int32_t causal) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= n_tokens) {
        return;
    }

    __half * row_out = mask_out + static_cast<int64_t>(r) * total_kv_len;
    const __half h_zero = __float2half(0.0f);
    const __half h_ninf = __float2half(-INFINITY);
    const int32_t end_pos = start_pos + n_tokens;

    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < total_kv_len; j += static_cast<int32_t>(blockDim.x)) {
        const bool valid = (j < start_pos) ||
                           (j < end_pos && (!causal || (j - start_pos) <= r));
        row_out[j] = valid ? h_zero : h_ninf;
    }
}

// Prefill indexed relative-position matrix builder (ne = [total_kv_len, n_tokens], GGML_TYPE_I32):
__global__ void oasiskv_prefill_rel_pos_i32_kernel(
        int32_t * __restrict__ rel_pos_out,
        int32_t n_tokens,
        int32_t total_kv_len,
        int32_t start_pos,
        int32_t extent) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= n_tokens) {
        return;
    }

    int32_t * row_out = rel_pos_out + static_cast<int64_t>(r) * total_kv_len;
    const int32_t q_pos = start_pos + r;
    const int32_t end_pos = start_pos + n_tokens;

    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < total_kv_len; j += static_cast<int32_t>(blockDim.x)) {
        const int32_t dist = (j < end_pos) ? (q_pos - j) : -1;
        row_out[j] = (dist >= 0 && dist < extent) ? dist : extent;
    }
}

static oasiskv::OasisGgmlConfig to_cpp_config(const ggml_oasiskv_config & c) {
    oasiskv::OasisGgmlConfig cfg{};
    cfg.n_full_layers  = c.n_full_layers;
    cfg.n_head_q       = c.n_head_q;
    cfg.n_head_kv      = c.n_head_kv;
    cfg.head_dim       = c.head_dim;
    cfg.block_size     = c.block_size;
    cfg.sink_blocks    = c.sink_blocks;
    cfg.sparse_blocks  = c.sparse_blocks;
    cfg.local_blocks   = c.local_blocks;
    cfg.max_seq_len    = c.max_seq_len;
    cfg.transfer_cap_c = c.transfer_cap_c;
    cfg.quest_alpha    = c.quest_alpha;
    cfg.index_mode     = (c.index_mode == GGML_OASISKV_INDEX_SPHERE_INT4)
                             ? oasiskv::OasisIndexMode::SPHERE_INT4
                             : oasiskv::OasisIndexMode::QUEST_INT8;
    cfg.host_quant     = (c.host_quant == GGML_OASISKV_HOST_QUANT_WHT_INT4)
                             ? oasiskv::OasisHostQuantMode::WHT_INT4
                             : oasiskv::OasisHostQuantMode::INT8;
    cfg.sphere_beta    = c.sphere_beta;
    cfg.rope_dim       = c.rope_dim;
    cfg.n_relative_extent = c.n_relative_extent;
    cfg.kv_dtype       = (c.kv_type == GGML_TYPE_BF16) ? oasiskv::OasisGgmlDType::BF16 : oasiskv::OasisGgmlDType::F16;
    cfg.layout         = oasiskv::OasisGgmlLayout::GGML_HND;
    cfg.gqa_reduce     = oasiskv::OasisGgmlGqaReduce::MAX;
    cfg.device_id      = ggml_cuda_oasiskv_get_physical_device(c.device_id);
    cfg.enable_mask    = true;
    cfg.mask_n_q_pad   = 1;
    if (c.layer_kv_source != nullptr && c.n_layer_kv_source > 0) {
        cfg.layer_kv_source.assign(c.layer_kv_source, c.layer_kv_source + c.n_layer_kv_source);
    }
    return cfg;
}

static oasiskv::OasisQsaConfig to_qsa_config(const ggml_oasiskv_config & c) {
    oasiskv::OasisQsaConfig cfg{};
    cfg.n_full_layers   = c.n_full_layers;
    cfg.n_head_q        = c.n_head_q;
    cfg.n_head_kv       = c.n_head_kv;
    cfg.head_dim        = c.head_dim;
    cfg.max_seq_len     = c.max_seq_len;
    cfg.kpool           = c.qsa_kpool;
    cfg.n_head_idx      = c.qsa_n_head_idx;
    cfg.head_dim_idx    = c.qsa_head_dim_idx;
    cfg.top_k_tokens    = c.qsa_top_k_tokens;
    cfg.n_pos_per_embd  = c.qsa_n_pos_per_embd > 0 ? c.qsa_n_pos_per_embd : 4;
    cfg.resident_tokens = c.qsa_resident_tokens;
    cfg.host_quant      = (c.host_quant == GGML_OASISKV_HOST_QUANT_WHT_INT4)
                              ? oasiskv::OasisHostQuantMode::WHT_INT4
                              : oasiskv::OasisHostQuantMode::INT8;
    cfg.kv_dtype        = (c.kv_type == GGML_TYPE_BF16) ? oasiskv::OasisGgmlDType::BF16 : oasiskv::OasisGgmlDType::F16;
    cfg.device_id       = ggml_cuda_oasiskv_get_physical_device(c.device_id);
    return cfg;
}

static void copy_err(char * buf, size_t buf_size, const std::string & msg) {
    if (buf && buf_size > 0) {
        std::snprintf(buf, buf_size, "%s", msg.c_str());
    }
}

static const ggml_oasiskv_op_desc * get_op_desc(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM) {
        return nullptr;
    }
    ggml_custom_op_params p{};
    std::memcpy(&p, op->op_params, sizeof(p));
    if (p.n_tasks != GGML_OASISKV_CUSTOM_MAGIC || p.userdata == nullptr) {
        return nullptr;
    }
    const auto * desc = static_cast<const ggml_oasiskv_op_desc *>(p.userdata);
    if (desc->magic != GGML_OASISKV_CUSTOM_MAGIC) {
        return nullptr;
    }
    return desc;
}

static void oasiskv_cpu_abort_guard(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED_VARS(dst, ith, nth, userdata);
    GGML_ABORT("OasisKV custom op must execute on CUDA backend, not CPU");
}

static void api_estimate_footprint(const ggml_oasiskv_config * cfg, ggml_oasiskv_footprint * out_fp) {
    if (!cfg || !out_fp) {
        return;
    }
    const int32_t n_slots = std::max<int32_t>(1, cfg->n_slots);
    const auto fp = (cfg->qsa_kpool > 0)
        ? oasiskv::OasisQsaMultiSlotPool::estimate_memory_footprint(to_qsa_config(*cfg), n_slots)
        : oasiskv::OasisGgmlMultiSlotPool::estimate_memory_footprint(to_cpp_config(*cfg), n_slots);
    out_fp->gpu_hot_kv_bytes     = fp.gpu_hot_kv_bytes;
    out_fp->gpu_index_bytes      = fp.gpu_index_bytes;
    out_fp->gpu_metadata_bytes   = fp.gpu_metadata_bytes;
    out_fp->gpu_total_bytes      = fp.gpu_total_bytes;
    out_fp->host_pinned_kv_bytes = fp.host_pinned_kv_bytes;
}

static void * api_pool_create(const ggml_oasiskv_config * cfg, char * err_buf, size_t err_buf_size) {
    if (!cfg) {
        copy_err(err_buf, err_buf_size, "null ggml_oasiskv_config");
        return nullptr;
    }
    const int32_t n_slots = std::max<int32_t>(1, cfg->n_slots);
    auto handle = std::make_unique<OasisCudaPoolHandle>();
    handle->device_id = ggml_cuda_oasiskv_get_physical_device(cfg->device_id);
    if (cfg->qsa_kpool > 0) {
        handle->is_qsa = true;
        handle->qsa_pool = std::make_unique<oasiskv::OasisQsaMultiSlotPool>();
        const auto st = handle->qsa_pool->init(to_qsa_config(*cfg), n_slots);
        if (st != oasiskv::OasisGgmlStatus::OK) {
            copy_err(err_buf, err_buf_size, handle->qsa_pool->last_error());
            return nullptr;
        }
    } else {
        handle->is_qsa = false;
        handle->std_pool = std::make_unique<oasiskv::OasisGgmlMultiSlotPool>();
        const auto st = handle->std_pool->init(to_cpp_config(*cfg), n_slots);
        if (st != oasiskv::OasisGgmlStatus::OK) {
            copy_err(err_buf, err_buf_size, handle->std_pool->last_error());
            return nullptr;
        }
    }
    register_active_pool(handle.get());
    return handle.release();
}

static void api_pool_destroy(void * pool_ptr) {
    if (!pool_ptr) {
        return;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    unregister_active_pool(handle);
    if (handle->is_qsa && handle->qsa_pool) {
        handle->qsa_pool->destroy();
    } else if (handle->std_pool) {
        handle->std_pool->destroy();
    }
    delete handle;
}

static bool api_pool_reset_all(void * pool_ptr, char * err_buf, size_t err_buf_size) {
    if (!pool_ptr) {
        return true;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    const auto st = handle->is_qsa ? handle->qsa_pool->reset_all(nullptr) : handle->std_pool->reset_all(nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    return true;
}

static bool api_pool_reset_slot(void * pool_ptr, int32_t slot_id, char * err_buf, size_t err_buf_size) {
    if (!pool_ptr) {
        return true;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    const auto st = handle->is_qsa
        ? handle->qsa_pool->reset_slot(slot_id, nullptr)
        : handle->std_pool->reset_slot(slot_id, nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    return true;
}

static bool api_pool_truncate_slot(void * pool_ptr, int32_t slot_id, int32_t new_seq_len, char * err_buf, size_t err_buf_size) {
    if (!pool_ptr) {
        return true;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    const auto st = handle->is_qsa
        ? handle->qsa_pool->truncate_slot(slot_id, new_seq_len, nullptr)
        : handle->std_pool->truncate_slot(slot_id, new_seq_len, nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    return true;
}

static bool api_pool_truncate_slot_fast(
        void * pool_ptr, int32_t slot_id, int32_t new_seq_len, int32_t old_seq_len,
        char * err_buf, size_t err_buf_size) {
    if (!pool_ptr) {
        return true;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    const auto st = handle->is_qsa
        ? handle->qsa_pool->truncate_slot_fast_async(slot_id, new_seq_len, old_seq_len)
        : handle->std_pool->truncate_slot_fast_async(slot_id, new_seq_len, old_seq_len);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    return true;
}

static bool api_pool_copy_slot(
        void * pool_ptr, int32_t src_slot, int32_t dst_slot, int32_t max_copy_len,
        char * err_buf, size_t err_buf_size) {
    if (!pool_ptr) {
        return true;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    const auto st = handle->is_qsa
        ? handle->qsa_pool->copy_slot(src_slot, dst_slot, max_copy_len, nullptr)
        : handle->std_pool->copy_slot(src_slot, dst_slot, max_copy_len, nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    return true;
}

static bool api_pool_sync_bg(void * pool_ptr) {
    if (!pool_ptr) {
        return true;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    const auto st = handle->is_qsa ? handle->qsa_pool->sync_background() : handle->std_pool->sync_background();
    return st == oasiskv::OasisGgmlStatus::OK;
}

static bool api_pool_get_view(void * pool_ptr, int32_t oasis_layer, ggml_oasiskv_hot_view * out_view) {
    if (!pool_ptr || !out_view) {
        return false;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    oasiskv::OasisGgmlHotKvView v{};
    if (handle->is_qsa) {
        if (handle->qsa_pool->get_hot_kv_ptrs(oasis_layer, &v) != oasiskv::OasisGgmlStatus::OK) {
            return false;
        }
        const size_t ns = static_cast<size_t>(std::max<int32_t>(1, handle->qsa_pool->n_slots()));
        out_view->k_data        = v.k_data;
        out_view->v_data        = v.v_data;
        out_view->mask_f16_data = v.mask_f16_data;
        out_view->rel_pos_data  = nullptr;
        for (int i = 0; i < 4; ++i) {
            out_view->ne[i]      = v.ne[i];
            out_view->nb[i]      = v.nb[i];
            out_view->mask_ne[i] = v.mask_ne[i];
            out_view->mask_nb[i] = v.mask_nb[i];
        }
        out_view->k_bytes       = ns * static_cast<size_t>(handle->qsa_pool->config().hot_slab_bytes());
        out_view->v_bytes       = ns * static_cast<size_t>(handle->qsa_pool->config().hot_slab_bytes());
        out_view->mask_bytes    = ns * static_cast<size_t>(v.mask_nb[3]);
        out_view->rel_pos_bytes = 0;
        out_view->hot_kv_len    = v.hot_kv_len;
        out_view->n_slots       = handle->qsa_pool->n_slots();
        return true;
    }

    if (handle->std_pool->get_hot_kv_ptrs(oasis_layer, &v) != oasiskv::OasisGgmlStatus::OK) {
        return false;
    }
    const size_t ns = static_cast<size_t>(std::max<int32_t>(1, handle->std_pool->n_slots()));
    out_view->k_data        = v.k_data;
    out_view->v_data        = v.v_data;
    out_view->mask_f16_data = v.mask_f16_data;
    out_view->rel_pos_data  = v.rel_pos_data;
    for (int i = 0; i < 4; ++i) {
        out_view->ne[i]      = v.ne[i];
        out_view->nb[i]      = v.nb[i];
        out_view->mask_ne[i] = v.mask_ne[i];
        out_view->mask_nb[i] = v.mask_nb[i];
    }
    out_view->k_bytes       = ns * static_cast<size_t>(handle->std_pool->config().hot_slab_bytes());
    out_view->v_bytes       = ns * static_cast<size_t>(handle->std_pool->config().hot_slab_bytes());
    out_view->mask_bytes    = ns * static_cast<size_t>(v.mask_nb[3]);
    out_view->rel_pos_bytes = ns * static_cast<size_t>(v.rel_pos_nb[3]);
    out_view->hot_kv_len    = v.hot_kv_len;
    out_view->n_slots       = handle->std_pool->n_slots();
    return true;
}

static bool api_pool_ensure_prefill_scratch(
        void * pool_ptr, int32_t min_tokens,
        void ** out_k, void ** out_v, size_t * out_bytes, int32_t * out_cap_tokens,
        char * err_buf, size_t err_buf_size) {
    if (!pool_ptr || !out_k || !out_v) {
        copy_err(err_buf, err_buf_size, "null pool or output pointer");
        return false;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    if (handle->is_qsa) {
        copy_err(err_buf, err_buf_size, "QSA pool uses pool_ensure_qsa_prefill_scratch");
        return false;
    }
    int32_t cap_tokens = 0;
    const auto st = handle->std_pool->ensure_prefill_scratch(min_tokens, out_k, out_v, &cap_tokens);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    if (out_cap_tokens) {
        *out_cap_tokens = cap_tokens;
    }
    if (out_bytes) {
        const auto & cfg = handle->std_pool->config();
        *out_bytes = static_cast<size_t>(cfg.n_head_kv) * cap_tokens * cfg.head_dim * 2u;
    }
    return true;
}

static bool api_pool_ensure_prefill_mask(
        void * pool_ptr, size_t min_bytes,
        void ** out_mask, size_t * out_cap_bytes,
        char * err_buf, size_t err_buf_size) {
    if (!pool_ptr || !out_mask) {
        copy_err(err_buf, err_buf_size, "null pool or output pointer");
        return false;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    if (handle->is_qsa) {
        copy_err(err_buf, err_buf_size, "QSA pool uses pool_ensure_qsa_prefill_scratch");
        return false;
    }
    size_t cap_bytes = 0;
    const auto st = handle->std_pool->ensure_prefill_mask(min_bytes, out_mask, &cap_bytes);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    if (out_cap_bytes) {
        *out_cap_bytes = cap_bytes;
    }
    return true;
}

static bool api_pool_release_prefill_scratch(void * pool_ptr, char * err_buf, size_t err_buf_size) {
    if (!pool_ptr) {
        return true;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    const bool ok = handle->is_qsa
        ? handle->qsa_pool->release_prefill_scratch(nullptr)
        : handle->std_pool->release_prefill_scratch(nullptr);
    if (!ok) {
        copy_err(err_buf, err_buf_size, handle->last_error());
    }
    return ok;
}

static bool api_pool_ensure_decode_gather(
        void * pool_ptr,
        void ** out_k, void ** out_v, void ** out_mask, void ** out_rel_pos,
        size_t * out_kv_bytes, size_t * out_mask_bytes, size_t * out_rel_pos_bytes,
        char * err_buf, size_t err_buf_size) {
    if (!pool_ptr || !out_k || !out_v || !out_mask) {
        copy_err(err_buf, err_buf_size, "null pool or output pointer");
        return false;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    if (handle->is_qsa) {
        const auto st = handle->qsa_pool->ensure_decode_gather(out_k, out_v, out_mask, out_kv_bytes, out_mask_bytes);
        if (st != oasiskv::OasisGgmlStatus::OK) {
            copy_err(err_buf, err_buf_size, handle->last_error());
            return false;
        }
        if (out_rel_pos)       *out_rel_pos       = nullptr;
        if (out_rel_pos_bytes) *out_rel_pos_bytes = 0;
        return true;
    }
    int32_t * rel_ptr = nullptr;
    const auto st = handle->std_pool->ensure_decode_gather(
        out_k, out_v, out_mask, &rel_ptr, out_kv_bytes, out_mask_bytes, out_rel_pos_bytes);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    if (out_rel_pos) {
        *out_rel_pos = rel_ptr;
    }
    return true;
}

static bool api_pool_ensure_verify_scratch(
        void * pool_ptr,
        int32_t n_batch_slots,
        int32_t verify_tokens_per_seq,
        void ** out_k, void ** out_v, void ** out_mask, void ** out_rel_pos,
        size_t * out_kv_bytes, size_t * out_mask_bytes, size_t * out_rel_pos_bytes,
        int32_t * out_kv_len,
        char * err_buf, size_t err_buf_size) {
    if (!pool_ptr || !out_k || !out_v || !out_mask) {
        copy_err(err_buf, err_buf_size, "null pool or output pointer");
        return false;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    if (handle->is_qsa) {
        const auto st = handle->qsa_pool->ensure_verify_scratch(
            n_batch_slots, verify_tokens_per_seq,
            out_k, out_v, out_mask,
            out_kv_bytes, out_mask_bytes, out_kv_len);
        if (st != oasiskv::OasisGgmlStatus::OK) {
            copy_err(err_buf, err_buf_size, handle->last_error());
            return false;
        }
        if (out_rel_pos)       *out_rel_pos       = nullptr;
        if (out_rel_pos_bytes) *out_rel_pos_bytes = 0;
        return true;
    }
    int32_t * rel_ptr = nullptr;
    const auto st = handle->std_pool->ensure_verify_scratch(
        n_batch_slots, verify_tokens_per_seq,
        out_k, out_v, out_mask, &rel_ptr,
        out_kv_bytes, out_mask_bytes, out_rel_pos_bytes, out_kv_len);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    if (out_rel_pos) {
        *out_rel_pos = rel_ptr;
    }
    return true;
}

static void api_pool_release_verify_scratch(void * pool_ptr) {
    if (!pool_ptr) {
        return;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    if (handle->is_qsa) {
        handle->qsa_pool->release_verify_scratch(nullptr);
    } else {
        handle->std_pool->release_verify_scratch(nullptr);
    }
}

static bool api_pool_ensure_qsa_pool_io(
        void * pool_ptr,
        int32_t min_new_cap,
        void ** out_pooled_raw,
        void ** out_new_pool_pos,
        size_t * out_raw_bytes,
        size_t * out_pos_bytes,
        int32_t * out_cap_new,
        char * err_buf,
        size_t err_buf_size) {
    if (!pool_ptr || !out_pooled_raw || !out_new_pool_pos) {
        copy_err(err_buf, err_buf_size, "null pool or output pointer");
        return false;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    if (!handle->is_qsa) {
        copy_err(err_buf, err_buf_size, "pool_ensure_qsa_pool_io called on non-QSA pool");
        return false;
    }
    const auto st = handle->qsa_pool->ensure_pool_io_scratch(
        min_new_cap, out_pooled_raw, out_new_pool_pos, out_raw_bytes, out_pos_bytes, out_cap_new);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    return true;
}

static bool api_pool_ensure_qsa_prefill_scratch(
        void * pool_ptr,
        int32_t n_tokens,
        int32_t q_tile,
        void ** out_k,
        void ** out_v,
        void ** out_mask,
        size_t * out_kv_bytes,
        size_t * out_mask_bytes,
        int32_t * out_kv_len,
        int32_t * out_p_cap,
        char * err_buf,
        size_t err_buf_size) {
    if (!pool_ptr || !out_k || !out_v || !out_mask) {
        copy_err(err_buf, err_buf_size, "null pool or output pointer");
        return false;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    if (!handle->is_qsa) {
        copy_err(err_buf, err_buf_size, "pool_ensure_qsa_prefill_scratch called on non-QSA pool");
        return false;
    }
    const auto st = handle->qsa_pool->ensure_prefill_scratch(
        n_tokens, q_tile, out_k, out_v, out_mask, out_kv_bytes, out_mask_bytes, out_kv_len, out_p_cap);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    return true;
}

static bool api_pool_ensure_qsa_prefill_kv_rows(
        void * pool_ptr,
        int32_t q_tile,
        void ** out_kv_rows,
        size_t * out_kv_rows_bytes,
        int32_t * out_kv_rows_cols,
        char * err_buf,
        size_t err_buf_size) {
    if (!pool_ptr || !out_kv_rows || !out_kv_rows_bytes || !out_kv_rows_cols) {
        copy_err(err_buf, err_buf_size, "null pool or output pointer");
        return false;
    }
    *out_kv_rows       = nullptr;
    *out_kv_rows_bytes = 0;
    *out_kv_rows_cols  = 0;
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    if (!handle->is_qsa) {
        copy_err(err_buf, err_buf_size, "pool_ensure_qsa_prefill_kv_rows called on non-QSA pool");
        return false;
    }
    if (!handle->qsa_pool->supports_qsa_kv_rows()) {
        return true;  // gracefully disabled on pre-Turing, HIP, or OASISKV_QSA_KV_ROWS=0
    }
    const auto st = handle->qsa_pool->ensure_prefill_kv_rows(
        q_tile, out_kv_rows, out_kv_rows_bytes, out_kv_rows_cols);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    return true;
}

static bool api_state_export_slot_size(
        void * pool_ptr, int32_t slot_id, size_t * out_size, char * err_buf, size_t err_buf_size) {
    if (!pool_ptr || !out_size) {
        copy_err(err_buf, err_buf_size, "null pool or out_size pointer");
        return false;
    }
    *out_size = 0;
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    const auto st = handle->is_qsa
        ? handle->qsa_pool->export_slot_state_size(slot_id, out_size, nullptr)
        : handle->std_pool->export_slot_state_size(slot_id, out_size, nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    return true;
}

static bool api_state_export_slot(
        void * pool_ptr, int32_t slot_id, uint8_t ** out_data, size_t * out_size,
        char * err_buf, size_t err_buf_size) {
    if (!pool_ptr || !out_data || !out_size) {
        copy_err(err_buf, err_buf_size, "null pool or output pointer");
        return false;
    }
    *out_data = nullptr;
    *out_size = 0;
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    size_t sz = 0;
    auto st = handle->is_qsa
        ? handle->qsa_pool->export_slot_state_size(slot_id, &sz, nullptr)
        : handle->std_pool->export_slot_state_size(slot_id, &sz, nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    uint8_t * raw = static_cast<uint8_t *>(std::malloc(sz > 0 ? sz : 1));
    if (!raw) {
        copy_err(err_buf, err_buf_size, "malloc failed in OasisKV state_export_slot");
        return false;
    }
    size_t written = 0;
    st = handle->is_qsa
        ? handle->qsa_pool->export_slot_state_into(slot_id, raw, sz, &written, nullptr)
        : handle->std_pool->export_slot_state_into(slot_id, raw, sz, &written, nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        std::free(raw);
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    *out_data = raw;
    *out_size = written;
    return true;
}

static void api_state_free(uint8_t * data) {
    std::free(data);
}

static bool api_state_import_slot(
        void * pool_ptr, int32_t slot_id, const uint8_t * data, size_t size,
        char * err_buf, size_t err_buf_size) {
    if (!pool_ptr || !data) {
        copy_err(err_buf, err_buf_size, "null pool or input buffer");
        return false;
    }
    auto * handle = static_cast<OasisCudaPoolHandle *>(pool_ptr);
    const auto st = handle->is_qsa
        ? handle->qsa_pool->import_slot_state(slot_id, data, size, nullptr)
        : handle->std_pool->import_slot_state(slot_id, data, size, nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, handle->last_error());
        return false;
    }
    return true;
}

static ggml_backend_buffer_t api_wrap_dev_ptr(int32_t device_id, void * dev_ptr, size_t size) {
    return ggml_backend_cuda_buffer_from_ptr(device_id, dev_ptr, size);
}

static int32_t api_dev_get_index(ggml_backend_dev_t dev) {
    return ggml_backend_cuda_dev_get_index(dev);
}

}  // namespace

bool ggml_cuda_oasiskv_is_op(const ggml_tensor * op) {
    const auto * desc = get_op_desc(op);
    return desc != nullptr && desc->owner_api == ggml_cuda_oasiskv_get_api();
}

bool ggml_cuda_oasiskv_supports_op(int device, const ggml_tensor * op) {
    const auto * desc = get_op_desc(op);
    return desc != nullptr && desc->owner_api == ggml_cuda_oasiskv_get_api() && desc->device_id == device;
}

bool ggml_cuda_oasiskv_graph_compatible(const ggml_tensor * op) {
    const auto * desc = get_op_desc(op);
    if (!desc || desc->owner_api != ggml_cuda_oasiskv_get_api() || !desc->pool) {
        return false;
    }
    const auto * handle = static_cast<const OasisCudaPoolHandle *>(desc->pool);
    if (handle->is_qsa) {
        if (desc->op_kind != GGML_OASISKV_OP_QSA_POOL_RAW_MEAN &&
            desc->op_kind != GGML_OASISKV_OP_QSA_DECODE_PREPARE &&
            desc->op_kind != GGML_OASISKV_OP_QSA_VERIFY_PREPARE) {
            return false;
        }
        // Only capture decode/verify (not prefill, where QSA_POOL_RAW_MEAN is followed by PREFILL_SETUP)
        if (desc->op_kind == GGML_OASISKV_OP_QSA_POOL_RAW_MEAN && desc->step && desc->step->n_decode_slots <= 0) {
            return false;
        }
        return handle->n_slots() == 1 && handle->is_using_uva();
    }
    if (desc->op_kind != GGML_OASISKV_OP_DECODE_APPEND &&
        desc->op_kind != GGML_OASISKV_OP_DECODE_LOOKAHEAD &&
        desc->op_kind != GGML_OASISKV_OP_VERIFY_PREPARE &&
        desc->op_kind != GGML_OASISKV_OP_VERIFY_COMMIT) {
        return false;
    }
    return handle->n_slots() == 1 && handle->is_using_uva();
}

void ggml_cuda_oasiskv_pre_graph_launch(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (g_active_pool_count.load(std::memory_order_acquire) == 0 || cgraph == nullptr) {
        return;
    }
    struct PoolLaunchInfo {
        OasisCudaPoolHandle * handle;
        int32_t max_delta_tokens;
    };
    std::vector<PoolLaunchInfo> graph_pools;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!ggml_cuda_oasiskv_is_op(node)) {
            continue;
        }
        const auto * desc = get_op_desc(node);
        if (!desc || !desc->pool) {
            continue;
        }
        int32_t node_delta = 0;
        if (desc->op_kind == GGML_OASISKV_OP_DECODE_APPEND ||
            desc->op_kind == GGML_OASISKV_OP_QSA_DECODE_PREPARE) {
            node_delta = 1;
        } else if ((desc->op_kind == GGML_OASISKV_OP_VERIFY_COMMIT ||
                    desc->op_kind == GGML_OASISKV_OP_QSA_VERIFY_PREPARE) && desc->step) {
            node_delta = desc->step->verify_tokens_per_seq;
        }
        auto * handle = static_cast<OasisCudaPoolHandle *>(desc->pool);
        auto it = std::find_if(graph_pools.begin(), graph_pools.end(),
            [handle](const PoolLaunchInfo & info) { return info.handle == handle; });
        if (it == graph_pools.end()) {
            graph_pools.push_back({handle, node_delta});
        } else if (node_delta > 0) {
            if (it->max_delta_tokens == 0) {
                it->max_delta_tokens = node_delta;
            } else if (it->max_delta_tokens != node_delta) {
                it->max_delta_tokens = -1;
            }
        }
    }
    if (graph_pools.empty()) {
        return;
    }
    const int phys_dev = ggml_cuda_oasiskv_get_physical_device(ctx.device);
    cudaStream_t stream = ctx.stream();
    std::lock_guard<std::mutex> lock(g_active_pools_mutex);
    for (const auto & info : graph_pools) {
        auto * handle = info.handle;
        if (!handle || handle->device_id != phys_dev) {
            continue;
        }
        if (std::find(g_active_pools.begin(), g_active_pools.end(), handle) == g_active_pools.end()) {
            continue;
        }
        if (handle->is_qsa) {
            if (handle->qsa_pool->has_pending_mutation()) {
                const auto st = handle->qsa_pool->join_all_pending_to_stream(stream);
                if (st != oasiskv::OasisGgmlStatus::OK) {
                    GGML_ABORT("OasisKV QSA join_all_pending_to_stream failed: %s", handle->last_error().c_str());
                }
            }
            handle->qsa_pool->mark_device_state_dirty(info.max_delta_tokens);
        } else {
            if (handle->std_pool->has_pending_lookahead() || handle->std_pool->has_pending_mutation()) {
                const auto st = handle->std_pool->join_all_pending_to_stream(stream);
                if (st != oasiskv::OasisGgmlStatus::OK) {
                    GGML_ABORT("OasisKV join_all_pending_to_stream failed: %s", handle->last_error().c_str());
                }
            }
            handle->std_pool->mark_device_state_dirty(info.max_delta_tokens);
        }
    }
}

void ggml_cuda_oasiskv_post_graph_launch(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (g_active_pool_count.load(std::memory_order_acquire) == 0 || cgraph == nullptr) {
        return;
    }
    std::vector<OasisCudaPoolHandle *> graph_pools;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!ggml_cuda_oasiskv_is_op(node)) {
            continue;
        }
        const auto * desc = get_op_desc(node);
        if (!desc || !desc->pool) {
            continue;
        }
        auto * handle = static_cast<OasisCudaPoolHandle *>(desc->pool);
        if (std::find(graph_pools.begin(), graph_pools.end(), handle) == graph_pools.end()) {
            graph_pools.push_back(handle);
        }
    }
    if (graph_pools.empty()) {
        return;
    }
    const int phys_dev = ggml_cuda_oasiskv_get_physical_device(ctx.device);
    cudaStream_t stream = ctx.stream();
    std::lock_guard<std::mutex> lock(g_active_pools_mutex);
    for (auto * handle : graph_pools) {
        if (!handle || handle->device_id != phys_dev) {
            continue;
        }
        if (std::find(g_active_pools.begin(), g_active_pools.end(), handle) == g_active_pools.end()) {
            continue;
        }
        const auto st = handle->is_qsa
            ? handle->qsa_pool->record_main_stream_done(stream)
            : handle->std_pool->record_main_stream_done(stream);
        if (st != oasiskv::OasisGgmlStatus::OK) {
            GGML_ABORT("OasisKV record_main_stream_done failed: %s", handle->last_error().c_str());
        }
    }
}

void ggml_cuda_oasiskv_pre_end_capture(ggml_backend_cuda_context & ctx) {
    if (g_active_pool_count.load(std::memory_order_acquire) == 0) {
        return;
    }
    const int phys_dev = ggml_cuda_oasiskv_get_physical_device(ctx.device);
    cudaStream_t stream = ctx.stream();
    std::lock_guard<std::mutex> lock(g_active_pools_mutex);
    for (auto * handle : g_active_pools) {
        if (!handle || handle->is_qsa || handle->device_id != phys_dev) {
            continue;
        }
        auto * pool = handle->std_pool.get();
        if (pool && pool->n_slots() == 1 && pool->slot_pool(0) && pool->slot_pool(0)->has_bg_forked_in_capture(stream)) {
            const auto st = pool->join_bg_in_capture(stream);
            if (st != oasiskv::OasisGgmlStatus::OK) {
                GGML_ABORT("OasisKV join_bg_in_capture failed: %s", pool->last_error().c_str());
            }
        }
    }
}

void ggml_cuda_oasiskv_compute(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    const auto * desc = get_op_desc(dst);
    GGML_ASSERT(desc != nullptr);
    GGML_ASSERT(desc->owner_api == ggml_cuda_oasiskv_get_api());
    GGML_ASSERT(desc->owner_dev != nullptr);
    GGML_ASSERT(desc->device_id == ctx.device);
    GGML_ASSERT(desc->pool != nullptr);
    GGML_ASSERT(desc->step != nullptr);

    auto * handle = static_cast<OasisCudaPoolHandle *>(desc->pool);
    const int32_t layer          = desc->oasis_layer;
    const int32_t start_pos      = desc->step->start_pos;
    const int32_t n_tokens       = desc->step->n_tokens;
    const int32_t slot_id        = desc->step->slot_id;
    const bool    causal         = desc->step->causal;
    const int32_t n_decode_slots = desc->step->n_decode_slots;
    cudaStream_t stream = ctx.stream();

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_status));
    const bool is_capturing = (cap_status == cudaStreamCaptureStatusActive);

    auto check_status = [&](oasiskv::OasisGgmlStatus st, const char * op_name) {
        if (st != oasiskv::OasisGgmlStatus::OK) {
            GGML_ABORT("OasisKV %s failed (layer=%d, slot=%d, start_pos=%d, n_tokens=%d, n_decode_slots=%d, status=%d): %s",
                       op_name, layer, slot_id, start_pos, n_tokens, n_decode_slots,
                       static_cast<int>(st), handle->last_error().c_str());
        }
    };

    // ---- Native QSA (Path 2b) Ops ----
    if (handle->is_qsa) {
        auto * qpool = handle->qsa_pool.get();
        switch (desc->op_kind) {
            case GGML_OASISKV_OP_QSA_POOL_RAW_MEAN: {
                // dst = pooled_raw_view [D_idx, n_new_cap] (F32)
                // src[1] = k_raw [D_idx, T] (F32)
                // src[2] = inp_pos [n_pos_planes * T] (I32)
                // src[3] = new_pool_pos_view [n_pos_planes * n_new_cap] (I32)
                const ggml_tensor * k_raw        = dst->src[1];
                const ggml_tensor * inp_pos      = dst->src[2];
                const ggml_tensor * new_pool_pos = dst->src[3];
                GGML_ASSERT(k_raw && inp_pos && new_pool_pos);
                GGML_ASSERT(k_raw->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
                GGML_ASSERT(inp_pos->type == GGML_TYPE_I32 && new_pool_pos->type == GGML_TYPE_I32);
                GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(k_raw) &&
                            ggml_is_contiguous(inp_pos) && ggml_is_contiguous(new_pool_pos));

                const int32_t n_new_cap = static_cast<int32_t>(dst->ne[1]);
                const bool is_verify = (desc->step->verify_tokens_per_seq >= 2);
                const bool is_decode = (!is_verify && n_decode_slots > 0);
                int32_t b_seq = 1;
                int32_t k_per_seq = n_tokens;
                const int32_t * sids = &slot_id;
                const int32_t * spos = &start_pos;
                if (is_decode) {
                    b_seq     = n_decode_slots;
                    k_per_seq = 1;
                    sids      = desc->step->decode_slot_ids;
                    spos      = desc->step->decode_positions;
                } else if (is_verify) {
                    b_seq     = n_decode_slots;
                    k_per_seq = desc->step->verify_tokens_per_seq;
                    sids      = desc->step->decode_slot_ids;
                    spos      = desc->step->decode_positions;
                }
                check_status(qpool->pool_raw_mean_f32(
                    layer, sids, spos, b_seq, k_per_seq, n_new_cap, is_capturing,
                    static_cast<const float *>(k_raw->data),
                    static_cast<const int32_t *>(inp_pos->data),
                    static_cast<float *>(dst->data),
                    static_cast<int32_t *>(new_pool_pos->data),
                    stream), "qsa_pool_raw_mean_f32");
            } break;

            case GGML_OASISKV_OP_QSA_DECODE_PREPARE:
            case GGML_OASISKV_OP_QSA_DECODE_PREPARE_GATHER: {
                // dst = hot_mask (or gather_mask)
                // src[1] = pooled_new, src[2] = q_idx, src[3] = k_cur, src[4] = v_cur
                // src[5] = hot_k (or gather_k), src[6] = hot_v (or gather_v)
                const ggml_tensor * pooled_new = dst->src[1];
                const ggml_tensor * q_idx      = dst->src[2];
                const ggml_tensor * k_cur      = dst->src[3];
                const ggml_tensor * v_cur      = dst->src[4];
                GGML_ASSERT(pooled_new && q_idx && k_cur && v_cur);
                GGML_ASSERT(pooled_new->type == GGML_TYPE_F32 && q_idx->type == GGML_TYPE_F32);
                GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && v_cur->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_is_contiguous(pooled_new) && ggml_is_contiguous(q_idx) &&
                            ggml_is_contiguous(k_cur) && ggml_is_contiguous(v_cur));

                const bool do_gather = (desc->op_kind == GGML_OASISKV_OP_QSA_DECODE_PREPARE_GATHER);
                const int32_t b_dec = (n_decode_slots > 0) ? n_decode_slots : 1;
                GGML_ASSERT(b_dec == n_tokens && b_dec <= qpool->n_slots());
                void * gk = do_gather ? dst->src[5]->data : nullptr;
                void * gv = do_gather ? dst->src[6]->data : nullptr;
                void * gm = do_gather ? dst->data : nullptr;
                check_status(qpool->decode_prepare_f32(
                    layer,
                    desc->step->decode_slot_ids,
                    desc->step->decode_positions,
                    b_dec,
                    static_cast<int32_t>(pooled_new->ne[1]),
                    is_capturing,
                    static_cast<const float *>(pooled_new->data),
                    static_cast<const float *>(q_idx->data),
                    static_cast<const float *>(k_cur->data),
                    static_cast<const float *>(v_cur->data),
                    gk, gv, gm, stream), "qsa_decode_prepare_f32");
            } break;

            case GGML_OASISKV_OP_QSA_VERIFY_PREPARE: {
                // dst = verify_mask [verify_kv_len, K, 1, B_seq]
                // src[1] = pooled_new, src[2] = q_idx, src[3] = k_cur, src[4] = v_cur
                // src[5] = verify_k, src[6] = verify_v
                const ggml_tensor * pooled_new = dst->src[1];
                const ggml_tensor * q_idx      = dst->src[2];
                const ggml_tensor * k_cur      = dst->src[3];
                const ggml_tensor * v_cur      = dst->src[4];
                const ggml_tensor * vk         = dst->src[5];
                const ggml_tensor * vv         = dst->src[6];
                GGML_ASSERT(pooled_new && q_idx && k_cur && v_cur && vk && vv);
                GGML_ASSERT(pooled_new->type == GGML_TYPE_F32 && q_idx->type == GGML_TYPE_F32);
                GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && v_cur->type == GGML_TYPE_F32);
                GGML_ASSERT(dst->type == GGML_TYPE_F16 && vk->type == vv->type);
                GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(vk) && ggml_is_contiguous(vv));

                const int32_t b_seq = (n_decode_slots > 0) ? n_decode_slots : 1;
                const int32_t k_per_seq = desc->step->verify_tokens_per_seq;
                GGML_ASSERT(k_per_seq >= 2 && k_per_seq <= GGML_OASISKV_MAX_VERIFY_TOKENS);
                GGML_ASSERT(b_seq * k_per_seq == n_tokens);
                const int32_t verify_kv_len = static_cast<int32_t>(vk->ne[1]);
                check_status(qpool->verify_prepare_f32(
                    layer,
                    desc->step->decode_slot_ids,
                    desc->step->decode_positions,
                    b_seq, k_per_seq,
                    static_cast<int32_t>(pooled_new->ne[1]),
                    verify_kv_len, causal, is_capturing,
                    static_cast<const float *>(pooled_new->data),
                    static_cast<const float *>(q_idx->data),
                    static_cast<const float *>(k_cur->data),
                    static_cast<const float *>(v_cur->data),
                    vk->data, vv->data, dst->data, stream), "qsa_verify_prepare_f32");
            } break;

            case GGML_OASISKV_OP_QSA_PREFILL_SETUP: {
                // dst = prefill_k, src[1] = prefill_v, src[2] = pooled_new, src[3] = k_cur, src[4] = v_cur
                // optional src[5] = q_idx [D_idx, H_idx, n_tokens] for chunk-wide batched score + top-k + Belady stats
                const ggml_tensor * pv         = dst->src[1];
                const ggml_tensor * pooled_new = dst->src[2];
                const ggml_tensor * k_cur      = dst->src[3];
                const ggml_tensor * v_cur      = dst->src[4];
                const ggml_tensor * q_idx_chk  = dst->src[5];
                GGML_ASSERT(pv && pooled_new && k_cur && v_cur);
                GGML_ASSERT(pooled_new->type == GGML_TYPE_F32 && k_cur->type == GGML_TYPE_F32 && v_cur->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_is_contiguous(pooled_new) && ggml_is_contiguous(k_cur) && ggml_is_contiguous(v_cur));
                const float * q_idx_ptr = nullptr;
                if (q_idx_chk != nullptr) {
                    GGML_ASSERT(q_idx_chk->type == GGML_TYPE_F32 && ggml_is_contiguous(q_idx_chk));
                    q_idx_ptr = static_cast<const float *>(q_idx_chk->data);
                }

                const int32_t prefill_kv_len = static_cast<int32_t>(dst->ne[1]);
                check_status(qpool->prefill_setup_f32(
                    slot_id, layer, start_pos, n_tokens,
                    static_cast<int32_t>(pooled_new->ne[1]),
                    prefill_kv_len,
                    static_cast<const float *>(pooled_new->data),
                    static_cast<const float *>(k_cur->data),
                    static_cast<const float *>(v_cur->data),
                    dst->data, pv->data, stream,
                    q_idx_ptr, desc->tile_idx), "qsa_prefill_setup_f32");
            } break;

            case GGML_OASISKV_OP_QSA_PREFILL_TILE_PREPARE: {
                // dst = prefill_mask ([prefill_kv_len, tile_tokens, 1, 1] or [kv_rows_cols, 8, 1, n_slices])
                // src[1] = q_idx_tile, src[2] = prefill_k, src[3] = prefill_v
                // optional src[4] = kv_rows (when tile_flags & 2u) or prev_tile_out
                const ggml_tensor * q_idx_tile = dst->src[1];
                const ggml_tensor * pk         = dst->src[2];
                const ggml_tensor * pv         = dst->src[3];
                GGML_ASSERT(q_idx_tile && pk && pv);
                GGML_ASSERT(q_idx_tile->type == GGML_TYPE_F32 && ggml_is_contiguous(q_idx_tile));
                GGML_ASSERT(dst->type == GGML_TYPE_F16 && ggml_is_contiguous(dst));

                const bool use_kv_rows = (desc->tile_flags & 2u) != 0u;
                int32_t * kv_rows_ptr = nullptr;
                int32_t   kv_rows_cols = 0;
                if (use_kv_rows) {
                    const ggml_tensor * kv_rows_t = dst->src[4];
                    GGML_ASSERT(kv_rows_t && kv_rows_t->type == GGML_TYPE_I32 && ggml_is_contiguous(kv_rows_t));
                    kv_rows_ptr  = static_cast<int32_t *>(kv_rows_t->data);
                    kv_rows_cols = desc->kv_rows_cols;
                }

                const int32_t prefill_kv_len = static_cast<int32_t>(pk->ne[1]);
                const bool is_last_tile = (desc->tile_flags & 1u) != 0u;
                check_status(qpool->prefill_tile_prepare_f32(
                    slot_id, layer, start_pos, n_tokens,
                    desc->tile_offset, desc->tile_tokens,
                    prefill_kv_len, is_last_tile, desc->step->is_final_prefill_chunk,
                    static_cast<const float *>(q_idx_tile->data),
                    pk->data, pv->data, dst->data, stream,
                    kv_rows_ptr, kv_rows_cols, desc->tile_idx,
                    /*coalesce_fence=*/true), "qsa_prefill_tile_prepare_f32");
            } break;

            case GGML_OASISKV_OP_QSA_PREFILL_COMMIT: {
                // dst = attn_out pass-through; src[1] = prefill_k, src[2] = prefill_v
                const ggml_tensor * pk = dst->src[1];
                const ggml_tensor * pv = dst->src[2];
                GGML_ASSERT(pk && pv);
                const int32_t prefill_kv_len = static_cast<int32_t>(pk->ne[1]);
                check_status(qpool->prefill_commit_f32(
                    slot_id, layer, start_pos, n_tokens, prefill_kv_len,
                    desc->step->is_final_prefill_chunk,
                    pk->data, pv->data, stream), "qsa_prefill_commit_f32");
            } break;

            default:
                GGML_ABORT("Unknown OasisKV QSA op_kind: %d", desc->op_kind);
        }
        return;
    }

    // ---- Standard BasinKV (Quest / Sphere) Ops ----
    auto * pool = handle->std_pool.get();
    const auto & cfg = pool->config();
    const bool is_shared = cfg.is_shared_layer(layer);

    switch (desc->op_kind) {
        case GGML_OASISKV_OP_DECODE_APPEND:
        case GGML_OASISKV_OP_DECODE_APPEND_GATHER: {
            const float * k_ptr = nullptr;
            const float * v_ptr = nullptr;
            if (!is_shared) {
                const ggml_tensor * k_cur = dst->src[1];
                const ggml_tensor * v_cur = dst->src[2];
                GGML_ASSERT(k_cur && v_cur);
                GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && v_cur->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_is_contiguous(k_cur) && ggml_is_contiguous(v_cur));
                k_ptr = static_cast<const float *>(k_cur->data);
                v_ptr = static_cast<const float *>(v_cur->data);
            }

            const bool do_gather = (desc->op_kind == GGML_OASISKV_OP_DECODE_APPEND_GATHER);
            if (is_capturing) {
                GGML_ASSERT(!do_gather && pool->n_slots() == 1 && n_tokens == 1 && slot_id == 0);
                auto * sp0 = pool->slot_pool(0);
                GGML_ASSERT(sp0 != nullptr);
                check_status(sp0->append_decode_token_graph_f32(
                    layer, k_ptr, v_ptr, stream), "append_decode_token_graph_f32");
            } else {
                const int32_t b_dec = (n_decode_slots > 0) ? n_decode_slots : 1;
                GGML_ASSERT(b_dec == n_tokens && b_dec <= pool->n_slots());
                void *    gather_k = do_gather ? dst->src[3]->data : nullptr;
                void *    gather_v = do_gather ? dst->src[4]->data : nullptr;
                void *    gather_m = do_gather ? dst->data : nullptr;
                int32_t * gather_r = (do_gather && cfg.n_relative_extent > 0 && dst->src[5] != nullptr)
                    ? static_cast<int32_t *>(dst->src[5]->data)
                    : nullptr;
                check_status(pool->decode_append_batch_f32(
                    layer,
                    desc->step->decode_slot_ids,
                    desc->step->decode_positions,
                    b_dec,
                    k_ptr,
                    v_ptr,
                    gather_k,
                    gather_v,
                    gather_m,
                    gather_r,
                    stream), "decode_append_batch_f32");
            }
        } break;

        case GGML_OASISKV_OP_DECODE_LOOKAHEAD: {
            const ggml_tensor * q_cur = dst->src[1];
            GGML_ASSERT(q_cur && q_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(q_cur));

            if (is_capturing) {
                GGML_ASSERT(pool->n_slots() == 1 && n_tokens == 1 && slot_id == 0);
                auto * sp0 = pool->slot_pool(0);
                GGML_ASSERT(sp0 != nullptr);
                check_status(sp0->submit_lookahead_graph_f32(
                    layer, static_cast<const float *>(q_cur->data), stream), "submit_lookahead_graph_f32");
            } else {
                const int32_t b_dec = (n_decode_slots > 0) ? n_decode_slots : 1;
                GGML_ASSERT(b_dec == n_tokens && b_dec <= pool->n_slots());
                check_status(pool->decode_lookahead_batch_f32(
                    layer,
                    desc->step->decode_slot_ids,
                    b_dec,
                    static_cast<const float *>(q_cur->data),
                    stream), "decode_lookahead_batch_f32");
            }
        } break;

        case GGML_OASISKV_OP_PREFILL_MATERIALIZE: {
            const ggml_tensor * scratch_v = dst->src[1];
            GGML_ASSERT(scratch_v != nullptr);
            GGML_ASSERT(scratch_v->type == dst->type && scratch_v->ne[1] == dst->ne[1]);
            const float * k_ptr = nullptr;
            const float * v_ptr = nullptr;
            if (!is_shared) {
                const ggml_tensor * k_cur = dst->src[2];
                const ggml_tensor * v_cur = dst->src[3];
                GGML_ASSERT(k_cur && v_cur);
                GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && v_cur->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_is_contiguous(k_cur) && ggml_is_contiguous(v_cur));
                k_ptr = static_cast<const float *>(k_cur->data);
                v_ptr = static_cast<const float *>(v_cur->data);
            }

            const int32_t total_kv_len = static_cast<int32_t>(dst->ne[1]);
            check_status(pool->prefill_materialize_slot_f32(
                slot_id,
                layer,
                k_ptr,
                v_ptr,
                start_pos,
                n_tokens,
                total_kv_len,
                oasiskv::OasisGgmlLayout::GGML_NHD,
                dst->data,
                scratch_v->data,
                stream), "prefill_materialize_slot_f32");
        } break;

        case GGML_OASISKV_OP_PREFILL_MASK: {
            GGML_ASSERT(dst->type == GGML_TYPE_F16 && ggml_is_contiguous(dst));
            const int32_t total_kv_len = static_cast<int32_t>(dst->ne[0]);
            GGML_ASSERT(dst->ne[1] == n_tokens && dst->ne[2] == 1);

            const dim3 grid(static_cast<unsigned int>(n_tokens));
            const dim3 block(256);
            oasiskv_prefill_causal_mask_f16_kernel<<<grid, block, 0, stream>>>(
                static_cast<__half *>(dst->data),
                n_tokens,
                total_kv_len,
                start_pos,
                causal ? 1 : 0);
            CUDA_CHECK(cudaGetLastError());
        } break;

        case GGML_OASISKV_OP_PREFILL_REL_POS: {
            GGML_ASSERT(dst->type == GGML_TYPE_I32 && ggml_is_contiguous(dst));
            const int32_t total_kv_len = static_cast<int32_t>(dst->ne[0]);
            GGML_ASSERT(dst->ne[1] == n_tokens && dst->ne[2] == 1 && dst->ne[3] == 1);
            GGML_ASSERT(cfg.n_relative_extent > 0);

            const dim3 grid(static_cast<unsigned int>(n_tokens));
            const dim3 block(256);
            oasiskv_prefill_rel_pos_i32_kernel<<<grid, block, 0, stream>>>(
                static_cast<int32_t *>(dst->data),
                n_tokens,
                total_kv_len,
                start_pos,
                cfg.n_relative_extent);
            CUDA_CHECK(cudaGetLastError());
        } break;

        case GGML_OASISKV_OP_PREFILL_COMMIT: {
            const ggml_tensor * q_cur = dst->src[1];
            GGML_ASSERT(q_cur != nullptr);
            GGML_ASSERT(q_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(q_cur));
            const float * k_ptr = nullptr;
            const float * v_ptr = nullptr;
            if (!is_shared) {
                const ggml_tensor * k_cur = dst->src[2];
                const ggml_tensor * v_cur = dst->src[3];
                GGML_ASSERT(k_cur && v_cur);
                GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(k_cur));
                GGML_ASSERT(v_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(v_cur));
                k_ptr = static_cast<const float *>(k_cur->data);
                v_ptr = static_cast<const float *>(v_cur->data);
            }
            GGML_ASSERT(n_tokens > 0);

            check_status(pool->append_prefill_chunk_slot_f32(
                slot_id,
                layer,
                k_ptr,
                v_ptr,
                start_pos,
                n_tokens,
                oasiskv::OasisGgmlLayout::GGML_NHD,
                stream), "append_prefill_chunk_slot_f32");

            if (desc->step->is_final_prefill_chunk) {
                const int32_t prime_cap = (cfg.transfer_cap_c > 0)
                    ? std::min<int32_t>(64, cfg.sparse_blocks)
                    : 0;
                const float * q_last = static_cast<const float *>(q_cur->data) +
                    static_cast<int64_t>(n_tokens - 1) * cfg.n_head_q * cfg.head_dim;
                check_status(pool->submit_lookahead_slot_f32(
                    slot_id, layer, q_last, stream, prime_cap), "submit_lookahead_slot_f32(prefill)");
            }
        } break;

        case GGML_OASISKV_OP_VERIFY_PREPARE: {
            const ggml_tensor * vv = dst->src[1];
            const ggml_tensor * vm = dst->src[2];
            GGML_ASSERT(vv != nullptr && vm != nullptr);
            GGML_ASSERT(vv->type == dst->type && vm->type == GGML_TYPE_F16);
            GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(vv) && ggml_is_contiguous(vm));
            const int32_t b_seq = (n_decode_slots > 0) ? n_decode_slots : 1;
            const int32_t k_per_seq = desc->step->verify_tokens_per_seq;
            GGML_ASSERT(k_per_seq >= 2 && k_per_seq <= GGML_OASISKV_MAX_VERIFY_TOKENS);
            GGML_ASSERT(b_seq * k_per_seq == n_tokens);
            GGML_ASSERT(vv->ne[1] == dst->ne[1] && vm->ne[0] == dst->ne[1] && vm->ne[1] == k_per_seq);

            const float * k_ptr = nullptr;
            const float * v_ptr = nullptr;
            if (!is_shared) {
                const ggml_tensor * k_cur = dst->src[3];
                const ggml_tensor * v_cur = dst->src[4];
                GGML_ASSERT(k_cur && v_cur);
                GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && v_cur->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_is_contiguous(k_cur) && ggml_is_contiguous(v_cur));
                k_ptr = static_cast<const float *>(k_cur->data);
                v_ptr = static_cast<const float *>(v_cur->data);
            }
            const int32_t total_kv_len = static_cast<int32_t>(dst->ne[1]);
            int32_t * rel_ptr = nullptr;
            if (cfg.n_relative_extent > 0) {
                const ggml_tensor * vr = dst->src[5];
                GGML_ASSERT(vr != nullptr && vr->type == GGML_TYPE_I32 && ggml_is_contiguous(vr));
                GGML_ASSERT(vr->ne[0] == dst->ne[1] && vr->ne[1] == n_tokens);
                rel_ptr = static_cast<int32_t *>(vr->data);
            }
            if (is_capturing) {
                GGML_ASSERT(pool->n_slots() == 1 && b_seq == 1 && slot_id == 0);
                check_status(pool->verify_prepare_graph_f32(
                    layer, k_per_seq, total_kv_len, causal,
                    k_ptr, v_ptr, dst->data, vv->data, vm->data, rel_ptr, stream),
                    "verify_prepare_graph_f32");
            } else {
                check_status(pool->verify_prepare_batch_f32(
                    layer, desc->step->decode_slot_ids, desc->step->decode_positions,
                    b_seq, k_per_seq, total_kv_len, causal,
                    k_ptr, v_ptr, dst->data, vv->data, vm->data, rel_ptr, stream),
                    "verify_prepare_batch_f32");
            }
        } break;

        case GGML_OASISKV_OP_VERIFY_COMMIT: {
            const ggml_tensor * q_cur = dst->src[1];
            GGML_ASSERT(q_cur && q_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(q_cur));
            const float * k_ptr = nullptr;
            const float * v_ptr = nullptr;
            if (!is_shared) {
                const ggml_tensor * k_cur = dst->src[2];
                const ggml_tensor * v_cur = dst->src[3];
                GGML_ASSERT(k_cur && v_cur);
                GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && v_cur->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_is_contiguous(k_cur) && ggml_is_contiguous(v_cur));
                k_ptr = static_cast<const float *>(k_cur->data);
                v_ptr = static_cast<const float *>(v_cur->data);
            }
            const int32_t b_seq = (n_decode_slots > 0) ? n_decode_slots : 1;
            const int32_t k_per_seq = desc->step->verify_tokens_per_seq;
            GGML_ASSERT(k_per_seq >= 2 && k_per_seq <= GGML_OASISKV_MAX_VERIFY_TOKENS);
            GGML_ASSERT(b_seq * k_per_seq == n_tokens);
            if (is_capturing) {
                GGML_ASSERT(pool->n_slots() == 1 && b_seq == 1 && slot_id == 0);
                check_status(pool->verify_commit_graph_f32(
                    layer, k_per_seq, static_cast<const float *>(q_cur->data),
                    k_ptr, v_ptr, stream), "verify_commit_graph_f32");
            } else {
                check_status(pool->verify_commit_batch_f32(
                    layer, desc->step->decode_slot_ids, desc->step->decode_positions,
                    b_seq, k_per_seq, static_cast<const float *>(q_cur->data),
                    k_ptr, v_ptr, stream), "verify_commit_batch_f32");
            }
        } break;

        default:
            GGML_ABORT("Unknown OasisKV op_kind: %d", desc->op_kind);
    }
}

bool ggml_cuda_oasiskv_fa_profile_enabled(void) {
    return oasiskv::OasisQsaMultiSlotPool::profile_env_enabled();
}

void ggml_cuda_oasiskv_fa_profile_run(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        void (*fn)(ggml_backend_cuda_context &, ggml_tensor *)) {
    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    (void) cudaStreamIsCapturing(stream, &cap_status);
    if (cap_status == cudaStreamCaptureStatusActive) {
        fn(ctx, dst);
        return;
    }
    static thread_local cudaEvent_t ev_s = nullptr;
    static thread_local cudaEvent_t ev_e = nullptr;
    if (!ev_s) (void) cudaEventCreate(&ev_s);
    if (!ev_e) (void) cudaEventCreate(&ev_e);
    (void) cudaEventRecord(ev_s, stream);
    fn(ctx, dst);
    (void) cudaEventRecord(ev_e, stream);
    (void) cudaEventSynchronize(ev_e);
    float ms = 0.0f;
    (void) cudaEventElapsedTime(&ms, ev_s, ev_e);
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * kv_rows = dst->src[5];
    const int64_t kv_cols       = kv_rows ? kv_rows->ne[0] : (K ? K->ne[1] : 0);
    const int32_t n_kv_max      = ggml_get_op_params_i32(dst, 4);
    oasiskv::OasisQsaMultiSlotPool::profile_record_fa(
            static_cast<double>(ms) * 1000.0,
            Q ? Q->ne[1] : 0,
            kv_cols,
            Q ? Q->ne[3] : 1,
            kv_rows != nullptr,
            n_kv_max);
}

const struct ggml_oasiskv_api * ggml_cuda_oasiskv_get_api(void) {
    static const ggml_oasiskv_api api = {
        /*.version                         =*/ GGML_OASISKV_API_VERSION,
        /*.capabilities                    =*/ GGML_OASISKV_CAP_QSA | GGML_OASISKV_CAP_QSA_KV_ROWS,
        /*.dev_get_index                   =*/ api_dev_get_index,
        /*.estimate_footprint              =*/ api_estimate_footprint,
        /*.pool_create                     =*/ api_pool_create,
        /*.pool_destroy                    =*/ api_pool_destroy,
        /*.pool_reset_all                  =*/ api_pool_reset_all,
        /*.pool_reset_slot                 =*/ api_pool_reset_slot,
        /*.pool_truncate_slot              =*/ api_pool_truncate_slot,
        /*.pool_truncate_slot_fast         =*/ api_pool_truncate_slot_fast,
        /*.pool_copy_slot                  =*/ api_pool_copy_slot,
        /*.pool_sync_bg                    =*/ api_pool_sync_bg,
        /*.pool_get_view                   =*/ api_pool_get_view,
        /*.pool_ensure_prefill_scratch     =*/ api_pool_ensure_prefill_scratch,
        /*.pool_ensure_prefill_mask        =*/ api_pool_ensure_prefill_mask,
        /*.pool_release_prefill_scratch    =*/ api_pool_release_prefill_scratch,
        /*.pool_ensure_decode_gather       =*/ api_pool_ensure_decode_gather,
        /*.pool_ensure_verify_scratch      =*/ api_pool_ensure_verify_scratch,
        /*.pool_release_verify_scratch     =*/ api_pool_release_verify_scratch,
        /*.pool_ensure_qsa_pool_io         =*/ api_pool_ensure_qsa_pool_io,
        /*.pool_ensure_qsa_prefill_scratch =*/ api_pool_ensure_qsa_prefill_scratch,
        /*.pool_ensure_qsa_prefill_kv_rows =*/ api_pool_ensure_qsa_prefill_kv_rows,
        /*.state_export_slot_size          =*/ api_state_export_slot_size,
        /*.state_export_slot               =*/ api_state_export_slot,
        /*.state_free                      =*/ api_state_free,
        /*.state_import_slot               =*/ api_state_import_slot,
        /*.wrap_dev_ptr                    =*/ api_wrap_dev_ptr,
        /*.cpu_abort_guard                 =*/ oasiskv_cpu_abort_guard,
    };
    return &api;
}
