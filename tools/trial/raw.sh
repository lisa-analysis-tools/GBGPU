#!/bin/bash
# The raw module of the timing script, compiled by NVRTC of the same CUDA. Not for merging.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); PY=/opt/python/cp312-cp312/bin/python; mkdir -p /out /b
GB=/src/GBGPU/src/gbgpu/cutils; LAT=/src/lisa-analysis-tools/src/lisatools/cutils; GBT=/src/GPUBackendTools/src/gpubackendtools/cutils
$PY -m pip -q install --target /nvrtc "nvidia-cuda-nvrtc-cu12==${V/-/.}.*"; $PY -m pip -q install --no-deps --target /cupy cupy-cuda12x==13.6.0
CUB=/cupy/cupy/_core/include/cupy/_cccl; LIB=$(find /nvrtc -name 'libnvrtc.so.*' | head -1); export LD_LIBRARY_PATH=$(dirname "$LIB")
for d in raw raw-direct; do
    $PY $HERE/raw_module.py /b/$d $GBT $LAT $GB $([ $d = raw-direct ] && echo direct)
    for a in 80 90; do
        id=$d.whole.sm_$a
        $PY $HERE/rtc_trial.py $LIB /b/$d /b/$id.cubin $a $CUB/cub $CUB/thrust $CUB/libcudacxx > /out/$id.log 2>&1 || { tail -5 /out/$id.log; continue; }
        cuobjdump -sass /b/$id.cubin > /b/sass.txt
        echo "RESULT $id"; $PY $HERE/table.py read /out/$id.log /b/sass.txt /out/$id.json; gzip -c /b/sass.txt > /out/$id.sass.txt.gz
    done
done
exit 0
