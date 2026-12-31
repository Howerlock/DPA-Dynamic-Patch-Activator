/* SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors */
/* SPDX-License-Identifier: MPL-2.0 */
#include "dpa_plugin.h"
#include "dpa/models/qwen4_resident.h"
namespace q = dpa::models::qwen4;
using dpa::core::require;
struct dpa_v1_handle {
    q::ResidentProjection projection;
    dpa_v1_handle(dpa::core::SnapshotPtr s, size_t budget):projection(std::move(s),budget){}
};
namespace {
thread_local char error_text[384];
template<class T, class F> T guarded(T failure, F run) noexcept {
    error_text[0]=0;
    try { return run(); }
    catch(const std::exception& e){ std::snprintf(error_text,sizeof error_text,"%s",e.what()); }
    catch(...){ std::snprintf(error_text,sizeof error_text,"unknown plugin error"); }
    return failure;
}
}
extern "C" {
uint32_t dpa_v1_abi(){ return 1; }
const char *dpa_v1_error(){ return error_text; }
dpa_v1_handle *dpa_v1_open(const char *root,const dpa_v1_qwen4 *id,
                          const dpa_v1_bank *banks,size_t n,size_t budget){
    return guarded<dpa_v1_handle*>(nullptr,[&]{
        require(root && *root && id && id->model_sha256 && id->tokenizer_sha256 &&
                id->ple_sha256 && (!n || banks) && n<=budget/dpa::core::header,"invalid configuration");
        using dpa::core::unhex;
        q::Identity model{unhex(id->model_sha256),unhex(id->tokenizer_sha256),
                          unhex(id->ple_sha256),id->fingerprint,id->vocab,id->eos};
        dpa::core::Registry registry;
        std::vector<std::string> names;
        for(size_t i=0;i<n;++i){
            require(banks[i].name && banks[i].sha256,"null registry field");
            names.emplace_back(banks[i].name);
            registry.emplace(names.back(),banks[i].sha256);
        }
        return new dpa_v1_handle(q::prepare(root,model,registry,names,budget),budget);
    });
}
void dpa_v1_close(dpa_v1_handle *h){ delete h; }
const char *dpa_v1_domain(const dpa_v1_handle *h){
    return h ? h->projection.snapshot().digest.c_str() : nullptr;
}
const float *dpa_v1_rows(const dpa_v1_handle *h,size_t *count){
    if(!h || !count) return nullptr;
    *count=h->projection.rows()+1;
    return h->projection.values().data();
}
int dpa_v1_copy_index(const dpa_v1_handle *h,uint32_t *out,size_t capacity,size_t *words){
    return guarded<int>(-1,[&]{
        require(h && words && h->projection.contexts()<=SIZE_MAX/(3+q::heads),"invalid index query");
        *words=h->projection.contexts()*(3+q::heads);
        require((!out && !capacity) || (out && capacity>=*words),"resident index capacity");
        if(out) h->projection.copy_index({out,*words});
        return 0;
    });
}
int dpa_v1_stage(const dpa_v1_handle *h,uint32_t prev,uint32_t older,const uint32_t *tokens,
                 size_t n,uint32_t *out,size_t capacity,size_t *hits){
    return guarded(-1,[&]{
        require(h && hits && (!n || (tokens && out)) && n<=SIZE_MAX/q::heads &&
                capacity==n*q::heads,"invalid stage buffers");
        *hits=h->projection.stage({prev,older,h->projection.snapshot().identity.eos},
                                  {tokens,n},{out,capacity});
        return 0;
    });
}
}
