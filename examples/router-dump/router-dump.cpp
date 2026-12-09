// Dump the MoE router input x_L (f32 [n_embd] per token) and the router weight W_L of every MoE layer,
// for offline studies of expert prediction (pre-gating / router look-ahead).
// usage: llama-router-dump -m model.gguf -f text.txt -c 2048 -b 2048 -ub 2048 --chunks N -o outdir
// out: outdir/x_<il>.f32 (tokens appended, row = n_embd f32), outdir/w_<il>.f32 ([n_expert][n_embd] f32), outdir/meta.txt
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <clocale>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static std::string g_out;
static std::map<int, FILE *> g_x;
static std::map<int, bool> g_w;
static std::vector<uint8_t> g_buf;
static int64_t g_n_embd = 0, g_n_expert = 0;

static void get_f32(const ggml_tensor * t, std::vector<float> & out) {
    GGML_ASSERT(ggml_is_contiguous(t));
    const size_t nb = ggml_nbytes(t);
    g_buf.resize(nb);
    ggml_backend_tensor_get(t, g_buf.data(), 0, nb);
    const int64_t n = ggml_nelements(t);
    out.resize(n);
    if (t->type == GGML_TYPE_F32) {
        memcpy(out.data(), g_buf.data(), nb);
    } else {
        const auto * tr = ggml_get_type_traits(t->type);
        GGML_ASSERT(tr->to_float != nullptr);
        tr->to_float(g_buf.data(), out.data(), n);
    }
}

static bool cb(ggml_tensor * t, bool ask, void *) {
    const char * pre = "ffn_moe_logits-";
    if (strncmp(t->name, pre, strlen(pre)) != 0) {
        return ask ? false : true;
    }
    if (ask) {
        return true;
    }
    const int il = atoi(t->name + strlen(pre));
    const ggml_tensor * w = t->src[0]; // [n_embd, n_expert]
    const ggml_tensor * x = t->src[1]; // [n_embd, n_tokens]
    std::vector<float> v;
    if (!g_w[il]) {
        get_f32(w, v);
        g_n_embd = w->ne[0];
        g_n_expert = w->ne[1];
        FILE * f = fopen((g_out + "/w_" + std::to_string(il) + ".f32").c_str(), "wb");
        fwrite(v.data(), sizeof(float), v.size(), f);
        fclose(f);
        g_w[il] = true;
    }
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) {
        LOG_ERR("layer %d: router input is %s, contiguous %d\n", il, ggml_type_name(x->type), ggml_is_contiguous(x));
        return false;
    }
    get_f32(x, v);
    if (!g_x[il]) {
        g_x[il] = fopen((g_out + "/x_" + std::to_string(il) + ".f32").c_str(), "wb");
    }
    fwrite(v.data(), sizeof(float), v.size(), g_x[il]);
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    // -o is the output dir, --chunks the number of n_ctx chunks
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_IMATRIX)) {
        return 1;
    }
    g_out = params.out_file.empty() ? "router_dump" : params.out_file;
    llama_backend_init();
    params.cb_eval = cb;
    params.cb_eval_user_data = nullptr;
    params.warmup = false;
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true, true);
    const int n_ctx = llama_n_ctx(ctx);
    const int n_batch = std::min<int>(params.n_batch, n_ctx);
    int n_chunk = (int) tokens.size() / n_ctx;
    if (params.n_chunks > 0) {
        n_chunk = std::min(n_chunk, params.n_chunks);
    }
    LOG_INF("tokens %zu, chunks %d of %d\n", tokens.size(), n_chunk, n_ctx);
    common_batch batch(ctx);
    for (int c = 0; c < n_chunk; ++c) {
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int j = 0; j < n_ctx; j += n_batch) {
            batch.clear();
            for (int k = 0; k < n_batch && j + k < n_ctx; ++k) {
                llama_token tok = tokens[c*n_ctx + j + k];
                if (j + k == 0 && llama_vocab_get_add_bos(vocab)) {
                    tok = llama_vocab_bos(vocab);
                }
                batch.add(tok, j + k, 0, false);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                LOG_ERR("decode failed\n");
                return 1;
            }
        }
        LOG_INF("chunk %d done\n", c);
    }
    for (auto & [il, f] : g_x) {
        fclose(f);
    }
    FILE * m = fopen((g_out + "/meta.txt").c_str(), "w");
    fprintf(m, "n_embd %lld\nn_expert %lld\nn_tokens %d\nlayers", (long long) g_n_embd, (long long) g_n_expert, n_chunk*n_ctx);
    for (auto & [il, f] : g_x) {
        fprintf(m, " %d", il);
    }
    fprintf(m, "\n");
    fclose(m);
    llama_backend_free();
    return 0;
}
