#!/usr/bin/env bash
# Mesa's compiler APIs are private. Pin the exact source and build only the
# shader libraries; no kernel drivers, Vulkan ICD or graphics device needed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${1:-"$here/obj"}
mkdir -p "$work"
work=$(cd "$work" && pwd)
version=26.0.3
source_dir="$work/mesa-$version"
archive="$work/mesa.tar.xz"
if [[ ! -f $archive ]]; then
    curl -fSL "https://archive.mesa3d.org/mesa-$version.tar.xz" -o "$archive.tmp"
    mv "$archive.tmp" "$archive"
fi
echo "ddb7443d328e89aa45b4b6b80f077bf937f099daeca8ba48cabe32aab769e134  $archive" | sha256sum -c -
if [[ ! -f $source_dir/src/rbt_mobile/meson.build ]]; then
    tar -xJf "$archive" -C "$work"
    mkdir -p "$source_dir/src/rbt_mobile"
    printf "\nsubdir('rbt_mobile')\n" >> "$source_dir/src/meson.build"
fi
cp "$here"/*.[ch] "$here/meson.build" "$source_dir/src/rbt_mobile/"
meson setup --reconfigure "$work/mb" "$source_dir" --buildtype=release -Doptimization=1 \
    -Dplatforms=[] -Dgallium-drivers=[] -Dvulkan-drivers=[] -Dglx=disabled -Degl=disabled \
    -Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dllvm=disabled \
    -Dtools=panfrost,freedreno -Dbuild-tests=false -Dvideo-codecs=[] -Dglvnd=disabled \
    -Dlibunwind=disabled -Dvalgrind=disabled -Dlmsensors=disabled -Dshader-cache=disabled
ninja -C "$work/mb" -j "${JOBS:-4}" src/rbt_mobile/librbt_mobile.so
printf 'LD_LIBRARY_PATH=%s/mb/src/rbt_mobile\n' "$work"
