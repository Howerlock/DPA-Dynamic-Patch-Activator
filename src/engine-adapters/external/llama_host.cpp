/* SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors */
/* SPDX-License-Identifier: MPL-2.0 */
// Opt-in Linux launcher extension for reviewed, dynamically linked llama.cpp
// builds. The selected executable owns all inference settings and the
// generation loop.
#include "dpa_plugin.h"
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>
namespace {
[[noreturn]] void stop(const char *message) {
    std::fprintf(stderr, "DPA external llama.cpp: %s. Discarding this worker.\n", message);
    std::fflush(stderr);
    std::_Exit(78);
}
void need(bool ok, const char *why) {
    if (!ok)
        stop(why);
}
const char *setting(const char *key) {
    auto s = std::getenv(key);
    need(s && *s, "missing verified configuration");
    return s;
}
std::string stamp(const char *path) {
    struct stat s{};
    need(path && !stat(path, &s) && S_ISREG(s.st_mode), "cannot stat local model");
    std::ostringstream out;
    out << s.st_dev << ',' << s.st_ino << ',' << s.st_size << ','
        << s.st_mtim.tv_sec * 1000000000LL + s.st_mtim.tv_nsec << ','
        << s.st_ctim.tv_sec * 1000000000LL + s.st_ctim.tv_nsec;
    return out.str();
}
} // namespace
#include "llama_request.h"
namespace {
struct Projection {
    std::vector<float> weight;
    int width = 0;
    void read(ggml_tensor *w, int cols) {
        if (width) {
            need(width == cols, "projection width changed");
            return;
        }
        need(ggml_type_size(w->type) == 34 && ggml_blck_size(w->type) == 32 && w->nb[1] == 2176 &&
                 ggml_nbytes(w) == size_t(cols) * 2176,
             "unexpected Q8_0 storage");
        std::vector<uint8_t> packed(ggml_nbytes(w));
        // CPU kernels can repack their private tensors. Read the two original
        // projection matrices from the verified GGUF, leaving repacking alone.
        auto path = setting("DPA_MODEL_FILE");
        need(stamp(path) == setting("DPA_MODEL_STAT"), "model changed");
        std::ifstream input(path, std::ios::binary);
        input.seekg(std::stoull(setting(cols == 8192 ? "DPA_KEY_OFFSET" : "DPA_VALUE_OFFSET")));
        need(bool(input.read(reinterpret_cast<char *>(packed.data()), packed.size())) &&
                 stamp(path) == setting("DPA_MODEL_STAT"),
             "invalid PLE projection storage");
        auto decode = ggml_get_type_traits(w->type)->to_float;
        need(decode, "missing Q8_0 conversion");
        weight.resize(size_t(cols) * 2048);
        decode(packed.data(), weight.data(), int64_t(cols) * 2048);
        width = cols;
    }
};
struct Host {
    llama_model *model = nullptr;
    llama_context *context = nullptr;
    size_t hits = 0, total = 0;
    unsigned seen = 0;
    uint32_t eos = 0;
    int batch = 0;
    bool server = false;
    bool requested = false;
    ggml_backend_sched_eval_callback prior = nullptr;
    void *prior_data = nullptr;
    std::vector<Snapshot> selected;
    std::vector<uint32_t> indices;
    Projection key, value;
    void stage(const llama_ubatch &ub, const std::vector<llama_token> &prev) {
        need(!seen && batch == int(ub.n_tokens) && prev.size() == 2 * ub.n_tokens && ub.token &&
                 ub.seq_id && ub.n_seq_id,
             "unexpected PLE input batch");
        indices.assign(16 * ub.n_tokens, 0);
        auto &r = routing();
        for (int i = 0; i < batch; i++) {
            need(ub.n_seq_id[i] == 1 && ub.seq_id[i] && ub.token[i] >= 0 && !(ub.type && ub.type[i]),
                 "expected one text sequence per PLE row");
            const int slot = ub.seq_id[i][0];
            auto it = r.active.find(slot);
            if (server && it == r.active.end()) {
                need(r.active.empty(), "missing bank mapping for active sequence");
                selected.emplace_back(); // native warmup
                continue;
            }
            selected.push_back(server ? it->second : r.defaults);
            uint32_t token = ub.token[i];
            uint32_t recent = prev[2 * i + 1] < 0 ? eos : uint32_t(prev[2 * i + 1]);
            uint32_t older = recent == eos || prev[2 * i] < 0 ? eos : uint32_t(prev[2 * i]);
            size_t n = 0;
            if (dpa_v1_stage(selected.back()->handle.get(), recent, older, &token, 1,
                             indices.data() + 16 * i, 16, &n))
                stop(dpa_v1_error());
            hits += n;
        }
    }
    void project(ggml_tensor *out, unsigned bit) {
        auto w = out->src[0], x = out->src[1];
        const int cols = bit == 1 ? 8192 : 2048;
        need(batch > 0 && !(seen & bit) && ggml_is_matrix(out) && ggml_is_contiguous(out) &&
                 out->type == GGML_TYPE_F32 && out->ne[0] == cols && out->ne[1] == batch &&
                 w->type == GGML_TYPE_Q8_0 && ggml_is_matrix(w) && ggml_is_contiguous(w) &&
                 w->ne[0] == 2048 && w->ne[1] == cols && w->data && out->data && x && x->ne[0] == 2048 &&
                 x->ne[1] == batch && ggml_is_matrix(x) && x->type == GGML_TYPE_F32 &&
                 std::strstr(x->name, "ple_embd"),
             "unexpected Qwen4 PLE geometry, packing or batch split");
        seen |= bit;
        if (!hits)
            return;
        auto &p = bit == 1 ? key : value;
        p.read(w, cols);
        std::vector<float> delta(2048), y(cols);
        for (int i = 0; i < batch; i++) {
            const auto *ix = indices.data() + 16 * i;
            if (std::none_of(ix, ix + 16, [](uint32_t n) { return n != 0; }))
                continue;
            const auto &snapshot = *selected.at(i);
            const auto *rows = snapshot.rows;
            auto row_count = snapshot.row_count;
            for (int h = 0; h < 16; h++) {
                need(ix[h] < row_count, "invalid correction row");
                std::copy_n(rows + 128 * size_t(ix[h]), 128, delta.data() + 128 * h);
            }
            const size_t offset = out->nb[1] * i;
            ggml_backend_tensor_get(out, y.data(), offset, cols * sizeof(float));
            for (int j = 0; j < cols; j++) {
                const float *row = p.weight.data() + 2048 * j;
                float add = 0;
                for (int k = 0; k < 2048; k++)
                    add += row[k] * delta[k];
                if (add != 0)
                    y[j] += add;
                need(std::isfinite(y[j]), "non-finite PLE projection");
            }
            ggml_backend_tensor_set(out, y.data(), offset, cols * sizeof(float));
        }
    }
    static bool evaluate(ggml_tensor *t, bool ask, void *ptr) noexcept {
        auto &h = *static_cast<Host *>(ptr);
        if (ask)
            h.requested = h.prior && h.prior(t, true, h.prior_data);
        const char *name = t->op == GGML_OP_MUL_MAT && t->src[0] ? t->src[0]->name : "";
        unsigned bit = !std::strcmp(name, "blk.1.ple_key.weight")     ? 1
                       : !std::strcmp(name, "blk.1.ple_value.weight") ? 2
                                                                      : 0;
        if (ask)
            return bit || h.requested;
        if (bit && h.batch)
            h.project(t, bit);
        return !h.requested || h.prior(t, false, h.prior_data);
    }
};
Host &host() {
    static Host *instance = new Host;
    return *instance;
}
} // namespace
#define ORIGINAL(fn)                                                                                       \
    static auto original = reinterpret_cast<decltype(&fn)>(dlsym(RTLD_NEXT, #fn));                         \
    need(original != nullptr, "missing public llama.cpp function " #fn)
extern "C" {
// With an explicit glibc loader /proc/self/exe names the loader. Keep
// backend discovery anchored at the selected llama.cpp installation.
void ggml_backend_load_all() { ggml_backend_load_all_from_path(setting("DPA_HOST_DIR")); }
llama_model *llama_model_load_from_file(const char *path, llama_model_params p) {
    ORIGINAL(llama_model_load_from_file);
    auto &h = host();
    if (p.no_alloc || p.vocab_only)
        return original(path, p);
    need(!h.model && stamp(path) == setting("DPA_MODEL_STAT"), "wrong model or changed file");
    need(!p.kv_overrides && !p.load_mtp, "metadata overrides and MTP are unsupported");
    h.server = std::string(setting("DPA_SERVER")) == "1";
    h.eos = std::stoul(setting("DPA_EOS"));
    if (!routing().defaults)
        routing().init();
    h.model = original(path, p);
    need(h.model && stamp(path) == setting("DPA_MODEL_STAT"), "model open failed or changed");
    return h.model;
}
llama_context *llama_init_from_model(llama_model *model, llama_context_params p) {
    ORIGINAL(llama_init_from_model);
    auto &h = host();
    if (model != h.model)
        return original(model, p);
    need(model && !h.context && !p.ctx_other && !p.embeddings, "expected a Qwen4 text context");
    h.prior = p.cb_eval;
    h.prior_data = p.cb_eval_user_data;
    p.cb_eval = Host::evaluate;
    p.cb_eval_user_data = &h;
    h.context = original(model, p);
    need(h.context, "context creation failed");
    std::fprintf(stderr, "DPA attached: llama.cpp %s, domain %.16s\n", llama_version(),
                 routing().defaults->domain.c_str());
    return h.context;
}
void llama_free(llama_context *ctx) {
    ORIGINAL(llama_free);
    original(ctx);
    if (ctx && ctx == host().context) {
        host().context = nullptr;
        auto &r = routing();
        r.active.clear();
        r.domains.clear();
        r.cached.clear();
    }
}
void llama_model_free(llama_model *model) {
    ORIGINAL(llama_model_free);
    original(model);
    if (model == host().model)
        host().model = nullptr;
}
}
// The same physical ubatch and predecessor vector Qwen4 uses after native
// splitting, cache restore and context shifts. No shadow token history.
namespace {
thread_local Host *current = nullptr;
}
#define DPA_PREV "_ZNK14llama_kv_cache15get_prev_tokensERK12llama_ubatchjRSt6vectorIiSaIiEE"
extern "C" void dpa_prev(const void *, const llama_ubatch &, uint32_t,
                         std::vector<llama_token> &) asm(DPA_PREV);
void dpa_prev(const void *cache, const llama_ubatch &ub, uint32_t n, std::vector<llama_token> &prev) {
    static auto original = next_symbol<decltype(&dpa_prev)>(DPA_PREV);
    original(cache, ub, n, prev);
    if (current && n == 2)
        current->stage(ub, prev);
}
#define DPA_UBATCH                                                                                         \
    "_ZN13llama_context14process_ubatchERK12llama_ubatch14llm_graph_"                                      \
    "typeP22llama_memory_context_iR11ggml_status"
extern "C" void *dpa_ubatch(llama_context *, const llama_ubatch &, int, void *,
                            ggml_status &) asm(DPA_UBATCH);
void *dpa_ubatch(llama_context *ctx, const llama_ubatch &ub, int graph, void *memory, ggml_status &status) {
    static auto original = next_symbol<decltype(&dpa_ubatch)>(DPA_UBATCH);
    auto &h = host();
    if (ctx != h.context)
        return original(ctx, ub, graph, memory, status);
    need(!current && !h.batch, "nested ubatch");
    current = &h;
    h.batch = int(ub.n_tokens);
    h.hits = h.seen = 0;
    auto result = original(ctx, ub, graph, memory, status);
    current = nullptr;
    if (result && status == GGML_STATUS_SUCCESS) {
        need(h.seen == 3 && h.selected.size() == ub.n_tokens, "incomplete PLE evaluation");
        bool warmup = h.server && !h.selected.empty() && !h.selected.front();
        if ((!h.total && !warmup) || std::getenv("DPA_TRACE")) {
            std::set<int> slots;
            std::set<std::string> domains;
            for (int i = 0; i < h.batch; i++)
                if (h.selected[i]) {
                    slots.insert(ub.seq_id[i][0]);
                    domains.insert(h.selected[i]->domain);
                }
            std::fprintf(stderr,
                         "DPA evaluated: pos=%d tokens=%d hits=%zu projections=2 "
                         "slots=%zu domains=%zu\n",
                         ub.pos ? ub.pos[0] : -1, h.batch, h.hits, slots.size(), domains.size());
        }
        if (!h.total && !warmup) {
            auto f = std::fopen(setting("DPA_CONFIRM"), "wx");
            need(f && std::fclose(f) == 0, "cannot confirm activation");
        }
        if (!warmup)
            h.total += ub.n_tokens;
    }
    h.selected.clear();
    h.batch = 0;
    return result;
}
