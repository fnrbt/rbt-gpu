/* SPDX-License-Identifier: MIT */

#include "rbt_mobile.h"
#include "ir3/ir3_nir.h"
#include "util/simple_mtx.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Mesa retains dev_id, and the frontend borrows the compiler's options.
 * Keep both stable across calls. Some models have only a chip ID in Mesa.
 */
static struct {
   uint32_t model;
   struct fd_dev_id id;
   struct ir3_compiler *compiler;
} targets[] = {
#define GPU(n) { .model = n, .id.gpu_id = n }
#define CHIP(n, chip) { .model = n, .id.chip_id = chip }
   GPU(605), GPU(608), GPU(610), GPU(612), GPU(615), GPU(616), GPU(618),
   GPU(619), GPU(620), CHIP(621, 0x06020100), CHIP(623, 0x06020300),
   GPU(630), GPU(640), CHIP(643, 0x00ac06030500), CHIP(644, 0x06060201),
   GPU(650), GPU(660), CHIP(663, 0x06060300), GPU(680), GPU(690), GPU(702),
   CHIP(725, 0x07030002), CHIP(730, 0x07030001), CHIP(735, 0x43030b00),
   CHIP(740, 0x43050a01), CHIP(750, 0x43051401),
#undef CHIP
#undef GPU
};

/* Compiler creation updates process-wide IR3 debug state. */
static simple_mtx_t ir3_lock = SIMPLE_MTX_INITIALIZER;

static struct ir3_compiler *
get_compiler(uint32_t gpu_id)
{
   for (unsigned i = 0; i < ARRAY_SIZE(targets); ++i) {
      if (targets[i].model != gpu_id)
         continue;
      if (!targets[i].compiler) {
         const struct fd_dev_id *id = &targets[i].id;
         const struct fd_dev_info *info = fd_dev_info_raw(id);
         if (!info)
            return NULL;
         const struct ir3_compiler_options opts = {
            .disable_cache = true,
            .push_ubo_with_preamble = info->chip >= 7,
         };
         targets[i].compiler = ir3_compiler_create(NULL, id, info, &opts);
      }
      return targets[i].compiler;
   }
   return NULL;
}

const nir_shader_compiler_options *
rbt_adreno_options(uint32_t gpu_id)
{
   simple_mtx_lock(&ir3_lock);
   struct ir3_compiler *compiler = get_compiler(gpu_id);
   simple_mtx_unlock(&ir3_lock);
   return compiler ? ir3_get_compiler_options(compiler) : NULL;
}

/* Compute descriptors use bindless set 0, with no image or UBO prefix. */
static bool
lower_ssbo(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   nir_src *slot;
   switch (intr->intrinsic) {
   case nir_intrinsic_store_ssbo:
      slot = &intr->src[1];
      break;
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
      slot = &intr->src[0];
      break;
   default:
      return false;
   }
   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(slot, nir_bindless_resource_ir3(b, 32, slot->ssa, 0));
   return true;
}

int
rbt_adreno(nir_shader *nir, uint32_t gpu_id, struct rbt_binary *out)
{
   simple_mtx_lock(&ir3_lock);
   struct ir3_compiler *compiler = get_compiler(gpu_id);
   if (!compiler) {
      snprintf(out->error, sizeof(out->error), "Unsupported Adreno A%u", gpu_id);
      simple_mtx_unlock(&ir3_lock);
      return -1;
   }

   const struct fd_dev_info *info = fd_dev_info_raw(compiler->dev_id);
   const enum ir3_wavesize_option wave = info->props.supports_double_threadsize
      ? IR3_SINGLE_OR_DOUBLE : IR3_SINGLE_ONLY;
   const struct ir3_shader_options opts = {
      .api_wavesize = wave,
      .real_wavesize = wave,
   };
   const nir_lower_compute_system_values_options sysvals = {0};
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_lower_compute_system_values, &sysvals);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            glsl_get_natural_size_align_bytes);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);
   if (nir->info.shared_size > compiler->local_mem_size) {
      snprintf(out->error, sizeof(out->error), "Adreno A%u shared memory limit exceeded", gpu_id);
      simple_mtx_unlock(&ir3_lock);
      return -1;
   }
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   ir3_finalize_nir(compiler, &opts.nir_options, nir);
   nir_shader_intrinsics_pass(nir, lower_ssbo, nir_metadata_control_flow, NULL);

   struct ir3_shader *shader = ir3_shader_from_nir(compiler, nir, &opts, NULL);
   shader->cs.req_local_mem = nir->info.shared_size;
   const struct ir3_shader_key key = {0};
   bool created = false;
   struct ir3_shader_variant *v = ir3_shader_get_variant(shader, &key, false, false, &created);
   int result = -1;
   if (!v) {
      snprintf(out->error, sizeof(out->error), "IR3 compilation failed for Adreno A%u", gpu_id);
   } else if (!(out->code = malloc(v->info.size))) {
      snprintf(out->error, sizeof(out->error), "Out of memory copying IR3 binary");
   } else {
      memcpy(out->code, v->bin, v->info.size);
      out->size = v->info.size;
      out->registers = DIV_ROUND_UP(ir3_shader_halfregs(v), 2);
      out->shared_bytes = v->shared_size;
      out->tls_bytes = v->pvtmem_size;
      result = 0;
   }
   shader->nir = NULL; /* The common frontend owns the input. */
   ir3_shader_destroy(shader);
   simple_mtx_unlock(&ir3_lock);
   return result;
}
