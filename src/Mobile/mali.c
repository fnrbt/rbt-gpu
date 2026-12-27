/* SPDX-License-Identifier: MIT */

#include "rbt_mobile.h"
#include "compiler/nir/nir_builder.h"
#include "panfrost/compiler/pan_compiler.h"
#include "panfrost/model/pan_model.h"

/* Mesa takes GPU_ID including the revision, not just the product number. */
static uint32_t
mali_gpu_id(uint32_t id)
{
   return id <= UINT16_MAX ? id << 16 : id;
}

const nir_shader_compiler_options *
rbt_mali_options(uint32_t gpu_id)
{
   uint32_t id = mali_gpu_id(gpu_id);
   unsigned arch = pan_arch(id);
   if ((arch != 6 && arch != 7 && arch != 9 && arch != 10) ||
       !pan_get_model(id, 0))
      return NULL;

   return pan_get_nir_shader_compiler_options(arch);
}

/* FAU layout: 31 { u64 GPU address, u32 byte size, u32 padding } records
 * indexed by binding, followed by the dispatch's three u32 group counts.
 * Accesses use GPU virtual addresses, not Valhall resource table indices.
 */
enum { binding_stride = 16, num_bindings = 31 };

static bool
lower_mali_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct rbt_binary *out = data;
   nir_def *value;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo_address:
   case nir_intrinsic_get_ssbo_size: {
      if (!nir_src_is_const(intr->src[0]) ||
          nir_src_as_uint(intr->src[0]) >= num_bindings) {
         snprintf(out->error, sizeof(out->error),
                  "Mali requires constant SSBO bindings in [0, %d)", num_bindings);
         return false;
      }

      unsigned offset = binding_stride * nir_src_as_uint(intr->src[0]);
      if (intr->intrinsic == nir_intrinsic_get_ssbo_size)
         offset += 8;
      value = nir_load_push_constant(b, 1, intr->def.bit_size,
                                     nir_imm_int(b, offset), .align_mul = 8);
      break;
   }
   case nir_intrinsic_load_num_workgroups:
      value = nir_load_push_constant(b, 3, 32,
                                     nir_imm_int(b, num_bindings * binding_stride),
                                     .align_mul = 16);
      break;
   case nir_intrinsic_load_base_workgroup_id:
      value = nir_imm_zero(b, 3, 32);
      break;
   case nir_intrinsic_load_workgroup_size:
      value = nir_imm_ivec3(b, b->shader->info.workgroup_size[0],
                            b->shader->info.workgroup_size[1],
                            b->shader->info.workgroup_size[2]);
      break;
   case nir_intrinsic_load_push_constant:
      snprintf(out->error, sizeof(out->error),
               "Mali reserves push constants for SSBOs and dispatch dimensions");
      return false;
   default:
      return false;
   }

   nir_def_replace(&intr->def, value);
   return true;
}

int
rbt_mali(nir_shader *nir, uint32_t gpu_id, struct rbt_binary *out)
{
   if (!rbt_mali_options(gpu_id)) {
      snprintf(out->error, sizeof(out->error), "Unsupported Mali GPU ID 0x%x", gpu_id);
      return -1;
   }
   if (nir->info.stage != MESA_SHADER_COMPUTE || nir->info.workgroup_size_variable) {
      snprintf(out->error, sizeof(out->error),
               "Mali requires a compute shader with fixed local size");
      return -1;
   }

   struct pan_compile_inputs inputs = { .gpu_id = mali_gpu_id(gpu_id) };
   nir_lower_system_values(nir);
   nir_lower_vars_to_explicit_types(nir, nir_var_mem_shared,
                                    glsl_get_natural_size_align_bytes);
   nir_lower_explicit_io(nir, nir_var_mem_shared, nir_address_format_32bit_offset);
   if (nir->info.zero_initialize_shared_memory && nir->info.shared_size) {
      nir->info.shared_size = align(nir->info.shared_size, 16);
      nir_zero_initialize_shared_memory(nir, nir->info.shared_size, 16);
   }
   const nir_lower_compute_system_values_options cs = { .global_id_is_32bit = true };
   nir_lower_compute_system_values(nir, &cs);
   pan_preprocess_nir(nir, inputs.gpu_id);

   /* Force both architectures through global memory before pan_postprocess_nir
    * can select native descriptor loads on Valhall. With native_offset off,
    * NIR adds the unsigned byte offset separately from load_ssbo_address.
    */
   nir_lower_ssbo(nir, NULL);
   out->error[0] = '\0';
   nir_shader_intrinsics_pass(nir, lower_mali_intrinsic,
                              nir_metadata_control_flow, out);
   if (out->error[0])
      return -1;

   pan_postprocess_nir(nir, inputs.gpu_id);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   struct util_dynarray binary = UTIL_DYNARRAY_INIT;
   struct pan_shader_info info;
   pan_shader_compile(nir, &inputs, &binary, &info);
   if (!binary.size) {
      util_dynarray_fini(&binary);
      snprintf(out->error, sizeof(out->error), "Mali compiler emitted no code");
      return -1;
   }

   out->code = binary.data;
   out->size = binary.size;
   out->registers = info.work_reg_count;
   out->shared_bytes = info.wls_size;
   out->tls_bytes = info.tls_size;
   out->push_words = info.push.count;
   out->preload_mask = info.preload;
   return 0;
}
