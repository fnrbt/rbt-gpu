// SPDX-License-Identifier: MIT
#include "rbt_mobile.h"
#include "compiler/glsl_types.h"
#include "compiler/spirv/nir_spirv.h"
#include "nir_builder.h"
#include <stdio.h>
#include <stdlib.h>

// Only non-array set-zero buffers are emitted by the mobile frontend.
// NIR's (resource index, byte offset) becomes (binding, byte offset).
static bool
lower_descriptor(nir_builder *b, nir_intrinsic_instr *intr, void *invalid)
{
   nir_def *value;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index:
      if (nir_intrinsic_desc_set(intr) || !nir_src_is_const(intr->src[0]) ||
          nir_src_as_uint(intr->src[0])) {
         *(bool *)invalid = true;
         return false;
      }
      value = nir_imm_ivec2(b, nir_intrinsic_binding(intr), 0);
      break;
   case nir_intrinsic_load_vulkan_descriptor:
      value = intr->src[0].ssa;
      break;
   case nir_intrinsic_vulkan_resource_reindex:
      *(bool *)invalid = true;
      return false;
   default:
      return false;
   }
   nir_def_replace(&intr->def, value);
   return true;
}

__attribute__((visibility("default"))) int
rbt_mobile_compile(uint32_t family, uint32_t gpu_id, const uint32_t *words,
                   size_t count, struct rbt_binary *out)
{
   *out = (struct rbt_binary){0};
   const nir_shader_compiler_options *options =
      family == 1 ? rbt_mali_options(gpu_id) :
      family == 2 ? rbt_adreno_options(gpu_id) : NULL;
   if (!options) {
      snprintf(out->error, sizeof(out->error), "unsupported mobile GPU ID 0x%x", gpu_id);
      return -1;
   }
   const struct spirv_to_nir_options spv = {
      .environment = NIR_SPIRV_VULKAN,
      .ssbo_addr_format = nir_address_format_32bit_index_offset,
      .ubo_addr_format = nir_address_format_32bit_index_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
   };
   glsl_type_singleton_init_or_ref();
   int status = -1;
   nir_shader *nir = spirv_to_nir(words, count, NULL, 0, MESA_SHADER_COMPUTE,
                                 "main", &spv, options);
   if (!nir) {
      snprintf(out->error, sizeof(out->error), "SPIR-V to NIR failed");
      goto done;
   }
   nir_lower_variable_initializers(nir, nir_var_function_temp);
   nir_lower_returns(nir);
   nir_inline_functions(nir);
   nir_remove_non_entrypoints(nir);
   nir_opt_deref(nir);
   nir_split_var_copies(nir);
   nir_lower_var_copies(nir);
   nir_lower_vars_to_ssa(nir);
   nir_lower_explicit_io(nir, nir_var_mem_ssbo, nir_address_format_32bit_index_offset);
   bool invalid = false;
   nir_shader_intrinsics_pass(nir, lower_descriptor, nir_metadata_control_flow, &invalid);
   if (invalid) {
      snprintf(out->error, sizeof(out->error), "unsupported descriptor array or set");
      goto done;
   }
   nir_opt_copy_prop(nir);
   nir_opt_constant_folding(nir);
   nir_opt_dce(nir);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   status = family == 1 ? rbt_mali(nir, gpu_id, out) : rbt_adreno(nir, gpu_id, out);
done:
   ralloc_free(nir);
   glsl_type_singleton_decref();
   return status;
}

__attribute__((visibility("default"))) void
rbt_mobile_free(void *code)
{
   free(code);
}
