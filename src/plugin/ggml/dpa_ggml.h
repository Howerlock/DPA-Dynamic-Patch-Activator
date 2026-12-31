/* SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors */
/* SPDX-License-Identifier: MPL-2.0 */
#pragma once
#include "dpa_plugin.h"
#include <ggml.h>
#include <cstring>
#include <stdexcept>
#include <vector>

// CPU graph builder for one sequence, with allocated host tensors.
// Invoke before the PLE norms. Graphs built here bind a single token batch.
namespace dpa_ggml {
struct Result { ggml_tensor *key, *value; size_t hits; };

inline Result attach(ggml_context *ctx, const dpa_v1_handle *lease,
                     uint32_t prev, uint32_t older, const uint32_t *tokens, size_t n,
                     ggml_tensor *key, ggml_tensor *value,
                     ggml_tensor *wk_f32, ggml_tensor *wv_f32) {
    if (!ctx || !lease || !tokens || !n || n>SIZE_MAX/(2048*sizeof(float)))
        throw std::invalid_argument("invalid DPA batch");
    auto check=[&](ggml_tensor *y,ggml_tensor *w){
        return y && w && ggml_is_matrix(y) && ggml_is_matrix(w) &&
               y->type==GGML_TYPE_F32 && w->type==GGML_TYPE_F32 &&
               w->ne[0]==2048 && w->ne[1]==y->ne[0] && y->ne[1]==int64_t(n) &&
               ggml_is_contiguous(w) && ggml_is_contiguous(y);
    };
    if (!check(key,wk_f32) || !check(value,wv_f32))
        throw std::invalid_argument("expected F32 projections and decoded F32 weights");
    std::vector<uint32_t> indices(16*n);
    size_t hits=0, count=0;
    if (dpa_v1_stage(lease,prev,older,tokens,n,indices.data(),indices.size(),&hits))
        throw std::runtime_error(dpa_v1_error());
    if (!hits) return {key,value,0};
    const auto *rows=dpa_v1_rows(lease,&count);
    auto *delta=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2048,n);
    if (!delta->data) throw std::invalid_argument("GGML host allocation required");
    auto *out=static_cast<float*>(delta->data);
    for (size_t i=0;i<indices.size();++i) {
        const size_t idx=indices[i];
        if (idx>=count) throw std::runtime_error("invalid DPA row");
        std::memcpy(out+i*128,rows+idx*128,128*sizeof(float));
    }
    return {ggml_add(ctx,key,ggml_mul_mat(ctx,wk_f32,delta)),
            ggml_add(ctx,value,ggml_mul_mat(ctx,wv_f32,delta)), hits};
}
}
