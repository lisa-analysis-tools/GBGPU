#!/bin/bash
# The work of .github/workflows/trial-lto.yml. Not for merging.
set -euo pipefail
PART=$1
mkdir -p /out /b
/opt/python/cp312-cp312/bin/python -m venv /venv
. /venv/bin/activate
pip -q install --upgrade pip
pip -q install numpy nanobind==2.12.0 scikit-build-core setuptools_scm cython h5py cmake ninja \
  eryn lisaconstants==2.0.2 pyyaml requests scipy jsonschema matplotlib nvidia-ml-py platformdirs pydantic rich tqdm wrapt
pip -q uninstall -y gpubackendtools lisaanalysistools 2> /dev/null || true
cmake --version | head -1
git config --global --add safe.directory '*'
declare -A DIR=([GBT]=GPUBackendTools [LISATOOLS]=lisa-analysis-tools [GBGPU]=GBGPU [BBHX]=BBHx)
if [ "$PART" = gbgpu ]; then PACKAGES=GBGPU; else PACKAGES="GBT LISATOOLS BBHX"; fi

# gpubackendtools and lisatools are installed once, on the CPU: the other packages read their headers
# and the CMake functions there
LAPACK="-DGBT_LAPACKE_DETECT_WITH=PKGCONFIG -DGBT_LAPACKE_FETCH=OFF"
for p in GBT LISATOOLS; do
  pip -q install --no-build-isolation --no-deps -C cmake.define.${p}_WITH_GPU=OFF -C cmake.define.${p}_MARCH=x86-64-v2 \
    -C cmake.define.GBT_LAPACKE_DETECT_WITH=PKGCONFIG -C cmake.define.GBT_LAPACKE_FETCH=OFF \
    /src/${DIR[$p]} > /out/pip.log 2>&1 || { tail -40 /out/pip.log; exit 1; }
done
FUNCTIONS=$(python -c 'import gpubackendtools as g, os; print(os.path.dirname(g.__file__))')/cutils/cmake_functions.cmake

# the sources before the option ("before") or with it ("after")
state() {
  for p in GBT LISATOOLS GBGPU BBHX; do
    d=/src/${DIR[$p]}
    if [ "$1" = after ]; then git -C $d checkout -q -; continue; fi
    c=$(git -C $d log --format=%H --grep="Build option ${p}_CUDA_LTO" -1)
    git -C $d checkout -q "$c~1"
  done
  cp /src/GPUBackendTools/src/gpubackendtools/cutils/cmake_functions.cmake "$FUNCTIONS"
  for p in GBT LISATOOLS GBGPU BBHX; do echo "  $p $(git -C /src/${DIR[$p]} log -1 --format='%h %s')"; done
}

configure() {  # package, folder, further options
  local p=$1 b=$2; shift 2
  rm -rf "$b"
  cmake -G Ninja -S /src/${DIR[$p]} -B "$b" -DCMAKE_BUILD_TYPE=Release -DSKBUILD_PROJECT_VERSION=1.0 \
    -DSKBUILD_STATE=wheel -DPYTHON_EXECUTABLE=/venv/bin/python -DPython_EXECUTABLE=/venv/bin/python \
    -DPython_FIND_VIRTUALENV=ONLY -D${p}_WITH_GPU=ONLY -D${p}_MARCH=x86-64-v2 $LAPACK "$@"
}

echo "==== 1. the commands without the option"
state before
for p in $PACKAGES; do
  configure $p /b/same -D${p}_CUDA_ARCH="$GPUS" > /out/configure_$p.log 2>&1 || { tail -40 /out/configure_$p.log; exit 1; }
  ninja -C /b/same -t commands > /out/commands_${p}_before.txt
done
state after
for p in $PACKAGES; do
  configure $p /b/same -D${p}_CUDA_ARCH="$GPUS" > /out/configure_$p.log 2>&1 || { tail -40 /out/configure_$p.log; exit 1; }
  ninja -C /b/same -t commands > /out/commands_${p}_after.txt
  if [ -s /out/commands_${p}_after.txt ] && cmp /out/commands_${p}_before.txt /out/commands_${p}_after.txt; then
    echo "RESULT $p: $(wc -l < /out/commands_${p}_after.txt) commands, identical with the option off"
  else
    echo "RESULT $p: the commands DIFFER"; diff /out/commands_${p}_before.txt /out/commands_${p}_after.txt | cut -c1-600 | head -20 || true
  fi
done

echo "==== 2. the special names of architectures"
p=${PACKAGES%% *}
for a in all all-major; do
  configure $p /b/special -D${p}_CUDA_ARCH=$a -D${p}_CUDA_LTO=ON > /out/special_$a.log 2>&1 || { tail -20 /out/special_$a.log; exit 1; }
  echo "RESULT $p, $a: $(ninja -C /b/special -t commands | grep -- '-x cu' | head -1 | grep -o 'lto_[0-9a]*' | sort -u | tr '\n' ' ')"
done
if configure $p /b/special -D${p}_CUDA_ARCH=native -D${p}_CUDA_LTO=ON > /out/special_native.log 2>&1; then
  echo "RESULT $p, native without a GPU: $(ninja -C /b/special -t commands | grep -- '-x cu' | head -1 | grep -o 'generate-code=[^"]*' | sort -u | tr '\n' ' ')"
  cmake -L /b/special 2> /dev/null | grep -i cuda; grep -h ARCHITECTURES_NATIVE /b/special/CMakeFiles/*/CMakeCUDACompiler.cmake || true
  grep -A4 "native architecture" /b/special/CMakeFiles/CMakeConfigureLog.yaml | head -12 || true
else
  echo "RESULT $p, native without a GPU: $(grep -A3 'CMake Error' /out/special_native.log | tr '\n' ' ' | cut -c1-300)"
fi

echo "==== 3. builds"
build() {  # package, variant, options
  local p=$1 v=$2; shift 2
  configure $p /b/$p-$v "$@" > /out/configure_$p-$v.log 2>&1 || { tail -40 /out/configure_$p-$v.log; exit 1; }
  ninja -C /b/$p-$v -t commands > /out/commands_$p-$v.txt
  local t0=$SECONDS
  ninja -C /b/$p-$v -v > /out/build_$p-$v.log 2>&1 || { grep -nE "error|fatal|Error" /out/build_$p-$v.log | cut -c1-400 | head -30; echo "RESULT $p $v: BUILD FAILED"; return 1; }
  local so; so=$(find /b/$p-$v/src -name '*.so' | head -1)
  echo "RESULT $p $v: $((SECONDS - t0)) s, $(du -k "$so" | cut -f1) KiB, $(basename "$so")"
  grep -iE "warning.*(lto|nvlink)|nvlink" /out/build_$p-$v.log | grep -v "FAILED\|^\[" | sort | uniq -c | cut -c1-300 | head -5 || true
  echo "    start and end of every step: /out/ninja_$p-$v.txt"; cp /b/$p-$v/.ninja_log /out/ninja_$p-$v.txt
  for a in 80 90; do
    cuobjdump -sass -arch sm_$a "$so" > /b/sass.txt 2> /dev/null || true
    python /src/GBGPU/tools/sass_table.py /b/sass.txt > /out/sass_$p-$v-sm_$a.tsv
    echo "    sm_$a: $(sed -n '/methods that are/,$p' /out/sass_$p-$v-sm_$a.tsv)"
    # the machine code of the TDI on the fly, to look at
    awk '/Function : /{on = /run_wave_tdi|get_tdi|get_pos|get_light|get_window|get_hp_hc|get_phase|get_amp/} on' /b/sass.txt | gzip > /out/sass_$p-$v-sm_$a.txt.gz
  done
  cuobjdump -lelf "$so" > /out/elf_$p-$v.txt 2>&1 || true
  ( cd "$(dirname "$so")"; m=$(basename "$so"); LD_LIBRARY_PATH=$CUDA/lib64 python -c "import ${m%%.*} as m; print('    it can be imported,', len(dir(m)), 'names')" 2>&1 | tail -1 )
}
export PATH=$CUDA/bin:$PATH
for p in $PACKAGES; do
  A="-D${p}_CUDA_ARCH=$GPUS"
  build $p off "$A" || true
  build $p lto "$A" -D${p}_CUDA_LTO=ON || true
  [ $p = GBGPU ] && { build $p whole "$A" -DGBGPU_CUDA_WHOLE=ON || true; }
  rm -rf /b/$p-*
done
# what "native" stands for on a machine with an H100
if [ "$PART" = others ]; then build GBT native90 -DGBT_CUDA_ARCH=90-real -DGBT_CUDA_LTO=ON || true; fi
ls -la /out | head -60
