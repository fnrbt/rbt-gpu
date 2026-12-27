# Built as a subdirectory of a private Mesa source tree (see build.sh).
shared_library(
  'rbt_mobile', ['mobile.c', 'adreno.c', 'mali.c'],
  include_directories: [inc_include, inc_src, inc_freedreno, inc_panfrost],
  dependencies: [idep_vtn, idep_nir, idep_mesautil, idep_libir3decode, dep_libdrm, dep_thread, dep_m],
  link_with: [libpanfrost_compiler, libpanfrost_model_lib, libfreedreno_ir3],
  gnu_symbol_visibility: 'hidden',
  install: false,
)
