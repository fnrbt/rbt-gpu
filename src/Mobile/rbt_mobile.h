// SPDX-License-Identifier: MIT
#pragma once
#include "nir.h"

struct rbt_binary {
   uint8_t *code;
   size_t size;
   uint32_t registers, shared_bytes, tls_bytes, push_words;
   uint64_t preload_mask;
   char error[256];
};

const nir_shader_compiler_options *rbt_mali_options(uint32_t gpu_id);
const nir_shader_compiler_options *rbt_adreno_options(uint32_t gpu_id);
int rbt_mali(nir_shader *nir, uint32_t gpu_id, struct rbt_binary *out);
int rbt_adreno(nir_shader *nir, uint32_t gpu_id, struct rbt_binary *out);
int rbt_mobile_compile(uint32_t family, uint32_t gpu_id, const uint32_t *words,
                       size_t count, struct rbt_binary *out);
void rbt_mobile_free(void *code);
