/* SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors */
/* SPDX-License-Identifier: MPL-2.0 */
#ifndef SEKAI_DPA_PLUGIN_H
#define SEKAI_DPA_PLUGIN_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define DPA_API __attribute__((visibility("default")))
typedef struct dpa_v1_handle dpa_v1_handle;
typedef struct {
    const char *model_sha256, *tokenizer_sha256, *ple_sha256;
    uint64_t fingerprint;
    uint32_t vocab, eos;
} dpa_v1_qwen4;
typedef struct { const char *name, *sha256; } dpa_v1_bank;
/* Trusted host supplies expected identities, bank root and digests. No engine globals.
   Budget is per phase (snapshot and projection), not process RSS. */
DPA_API uint32_t dpa_v1_abi(void);
DPA_API dpa_v1_handle *dpa_v1_open(const char *root, const dpa_v1_qwen4 *id,
    const dpa_v1_bank *banks, size_t count, size_t phase_budget);
DPA_API void dpa_v1_close(dpa_v1_handle *h);
/* Borrowed read-only pointers live until close. Row zero is the no-hit sentinel.
   Values are row-major FP32 [row_count,128]. Domain is a hex snapshot digest. */
DPA_API const float *dpa_v1_rows(const dpa_v1_handle *h, size_t *row_count);
DPA_API const char *dpa_v1_domain(const dpa_v1_handle *h);
/* Optional ABI 1 extension for resident GPU projection. A NULL output and
   zero capacity query the required number of uint32_t words. Each sorted
   record is [current,previous,older,16 row IDs]. Zero denotes a miss. */
DPA_API int dpa_v1_copy_index(const dpa_v1_handle *h,uint32_t *out,size_t capacity,size_t *words);
/* One causal sequence. Output has exactly count*16 indices. Start at eos,eos.
   Returns 0 on success. Ignore outputs after errors. History is caller-owned. */
DPA_API int dpa_v1_stage(const dpa_v1_handle *h, uint32_t previous, uint32_t older,
    const uint32_t *tokens, size_t count, uint32_t *indices, size_t capacity, size_t *hits);
DPA_API const char *dpa_v1_error(void);
#undef DPA_API
#ifdef __cplusplus
}
#endif
#endif
