/* SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors */
/* SPDX-License-Identifier: MPL-2.0 */
#ifndef SEKAI_DPA_QWEN4_H
#define SEKAI_DPA_QWEN4_H

/* C99/C++ host adapter for dequantized PLE, [tokens][16][128], ABI 1.
 * Each sequence borrows its immutable handle until release. Initialize with
 * DPA_Q4_INIT. Keep the sequence at a stable address and serialize its use.
 * On success the host may project view.data. Consume accepted prefixes only.
 * Engine KV, PLE convolution, draft state and rollback remain host-owned. */
#include "dpa_plugin.h"
#include <fenv.h>
#include <float.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#if defined(__FAST_MATH__) || CHAR_BIT != 8 || FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128
#error DPA requires IEEE binary32 and strict floating-point arithmetic
#endif
typedef char dpa_q4_float_must_be_32_bits[sizeof(float) == 4 ? 1 : -1];

typedef enum {
    DPA_Q4_F32 = 1, DPA_Q4_BF16 = 2, DPA_Q4_F16 = 3
} dpa_q4_format;
typedef enum {
    DPA_Q4_OK = 0, DPA_Q4_STATE, DPA_Q4_SNAPSHOT, DPA_Q4_SHAPE,
    DPA_Q4_ALLOC, DPA_Q4_STAGE, DPA_Q4_NUMERIC
} dpa_q4_result;

typedef struct {
    void *data;
    size_t bytes, tokens, heads, width;
    dpa_q4_format format;
} dpa_q4_view;

typedef struct dpa_q4_sequence {
    const struct dpa_q4_sequence *owner;
    const dpa_v1_handle *snapshot;
    char domain[65];
    uint32_t previous, older;
    dpa_q4_format format;
    uint32_t *pending;
    size_t count, head_hits;
} dpa_q4_sequence;
#define DPA_Q4_INIT {NULL, NULL, {0}, 0, 0, DPA_Q4_F32, NULL, 0, 0}

static inline int dpa_q4_bound_(const dpa_q4_sequence *s, const dpa_v1_handle *h) {
    const char *domain;
    if (!s || s->owner != s || !h || h != s->snapshot) return 0;
    domain = dpa_v1_domain(h);
    return domain && strcmp(s->domain, domain) == 0;
}

static inline dpa_q4_result dpa_q4_init(dpa_q4_sequence *s, const dpa_v1_handle *h,
                                        uint32_t eos, dpa_q4_format format) {
    const char *domain;
    if (!s || s->owner || !h || dpa_v1_abi() != 1) return DPA_Q4_STATE;
    if (format != DPA_Q4_F32 && format != DPA_Q4_BF16 && format != DPA_Q4_F16) return DPA_Q4_SHAPE;
    domain = dpa_v1_domain(h);
    if (!domain || strlen(domain) != 64) return DPA_Q4_SNAPSHOT;
    s->owner = s;
    s->snapshot = h;
    memcpy(s->domain, domain, sizeof(s->domain));
    s->previous = s->older = eos;
    s->format = format;
    s->pending = NULL;
    s->count = s->head_hits = 0;
    return DPA_Q4_OK;
}

static inline void dpa_q4_release(dpa_q4_sequence *s) {
    if (s && s->owner == s) {
        dpa_q4_sequence empty = DPA_Q4_INIT;
        free(s->pending);
        *s = empty;
    }
}

/* Representations use host byte order. Conversion is via memcpy so that
 * packed half buffers need no particular alignment or aliasing exceptions. */
static inline uint32_t dpa_q4_bits_(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    return u;
}
static inline float dpa_q4_float_(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof x);
    return x;
}
static inline float dpa_q4_read_(const unsigned char *p, dpa_q4_format f) {
    uint16_t u;
    uint32_t sign, mant, exp;
    if (f == DPA_Q4_F32) { float x; memcpy(&x, p, sizeof x); return x; }
    memcpy(&u, p, sizeof u);
    if (f == DPA_Q4_BF16) return dpa_q4_float_((uint32_t)u << 16);
    sign = ((uint32_t)u & 0x8000u) << 16;
    exp = (u >> 10) & 31u;
    mant = u & 1023u;
    if (!exp) {
        if (!mant) return dpa_q4_float_(sign);
        exp = 113;
        while (!(mant & 1024u)) { mant <<= 1; --exp; }
        mant &= 1023u;
    } else if (exp == 31) exp = 255;
    else exp += 112;
    return dpa_q4_float_(sign | (exp << 23) | (mant << 13));
}

/* Round to nearest, ties to even. Return false on non-finite output. */
static inline int dpa_q4_write_(unsigned char *p, dpa_q4_format f, float x) {
    uint32_t bits = dpa_q4_bits_(x), sign = (bits >> 16) & 0x8000u;
    uint32_t absbits = bits & 0x7fffffffu, exp = absbits >> 23;
    uint32_t mag;
    uint16_t out;
    if (exp == 255) return 0;
    if (f == DPA_Q4_F32) { memcpy(p, &x, sizeof x); return 1; }
    if (f == DPA_Q4_BF16) {
        mag = (absbits + 0x7fffu + ((absbits >> 16) & 1u)) >> 16;
        if (mag >= 0x7f80u) return 0;
    } else {
        if (exp > 142) return 0;
        if (exp < 102) mag = 0;
        else if (exp < 113) {
            uint32_t m = 0x800000u | (bits & 0x7fffffu);
            uint32_t shift = 126 - exp;
            mag = (m + ((1u << (shift - 1)) - 1u) + ((m >> shift) & 1u)) >> shift;
        } else {
            mag = (absbits - (112u << 23) + 0xfffu + ((absbits >> 13) & 1u)) >> 13;
        }
        if (mag >= 0x7c00u) return 0;
    }
    out = (uint16_t)(sign | mag);
    memcpy(p, &out, sizeof out);
    return 1;
}

/* One committed sequence, one candidate chunk. Successful application edits
 * the caller's transient gather, never a shared embedding/cache. On error the
 * gather and history remain unchanged. No writes touch unmatched heads. */
static inline dpa_q4_result dpa_q4_prepare(dpa_q4_sequence *s, const dpa_v1_handle *h,
                                           const uint32_t *tokens, size_t n, dpa_q4_view view) {
    size_t size, stride, count = 0, hits = 0, i, j, active = 0;
    uint32_t *ids, *indices;
    const float *rows;
    unsigned char *patch = NULL, *base = (unsigned char *)view.data;
    dpa_q4_result rc = DPA_Q4_OK;
    if (!s || s->owner != s || s->pending) return DPA_Q4_STATE;
    if (!dpa_q4_bound_(s, h)) return DPA_Q4_SNAPSHOT;
    size = s->format == DPA_Q4_F32 ? 4u : 2u;
    stride = 128u * size;
    if (!tokens || !base || !n || n > SIZE_MAX / (16u * stride) ||
        view.format != s->format || view.tokens != n || view.heads != 16 ||
        view.width != 128 || view.bytes != n * 16u * stride) return DPA_Q4_SHAPE;
    if (fegetround() != FE_TONEAREST) return DPA_Q4_NUMERIC;
    ids = (uint32_t *)malloc(n * sizeof *ids);
    indices = (uint32_t *)malloc(n * 16u * sizeof *indices);
    if (!ids || !indices) { rc = DPA_Q4_ALLOC; goto fail; }
    memcpy(ids, tokens, n * sizeof *ids);
    if (dpa_v1_stage(h,s->previous,s->older,ids,n,indices,n*16u,&hits) != 0 ||
        hits > n*16u) { rc = DPA_Q4_STAGE; goto fail; }
    if (hits) {
        rows = dpa_v1_rows(h, &count);
        if (!rows || !count || count > SIZE_MAX/(128u*sizeof(float))) {
            rc = DPA_Q4_STAGE; goto fail;
        }
        patch = (unsigned char *)malloc(hits * stride);
        if (!patch) { rc = DPA_Q4_ALLOC; goto fail; }
        for (i = 0; i < n*16u; ++i) {
            size_t row = indices[i];
            if (!row) continue;
            if (active >= hits || row >= count) { rc = DPA_Q4_STAGE; goto fail; }
            for (j = 0; j < 128; ++j) {
                const unsigned char *src = base + i*stride + j*size;
                unsigned char *dst = patch + active*stride + j*size;
                float d = rows[row*128u+j];
                if (d == 0.f) { memcpy(dst,src,size); continue; }
                if (!dpa_q4_write_(dst,s->format,dpa_q4_read_(src,s->format) + d)) {
                    rc = DPA_Q4_NUMERIC; goto fail;
                }
            }
            ++active;
        }
        if (active != hits) { rc = DPA_Q4_STAGE; goto fail; }
        active = 0;
        for (i = 0; i < n*16u; ++i)
            if (indices[i]) { memcpy(base + i*stride,patch + active*stride,stride); ++active; }
    }
    s->pending = ids;
    s->count = n;
    s->head_hits = hits;
    ids = NULL;
fail:
    free(ids);
    free(indices);
    free(patch);
    return rc;
}

/* A zero prefix discards the whole trial. The caller must also discard the
 * rejected outputs and roll back all corresponding engine state. */
static inline dpa_q4_result dpa_q4_commit(dpa_q4_sequence *s, const dpa_v1_handle *h, size_t keep) {
    if (!s || s->owner != s || !s->pending || keep > s->count) return DPA_Q4_STATE;
    if (!dpa_q4_bound_(s,h)) return DPA_Q4_SNAPSHOT;
    if (keep) {
        s->older = keep == 1 ? s->previous : s->pending[keep-2];
        s->previous = s->pending[keep-1];
    }
    free(s->pending);
    s->pending = NULL;
    s->count = s->head_hits = 0;
    return DPA_Q4_OK;
}
#endif
