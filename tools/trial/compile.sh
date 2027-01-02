#!/bin/bash
# compile.sh NAME WORD...: one variant of the GPU module of GBGPU, in three ways:
#   separate  file by file and linked, as the packages are built;  lto  the same with -dlto;  whole  as one file
# /src holds the packages, /out gets the reports. Not for merging.
set -uo pipefail
NAME=$1; shift
HERE=$(cd "$(dirname "$0")" && pwd); PY=/opt/python/cp312-cp312/bin/python
GB=/src/GBGPU/src/gbgpu/cutils; LAT=/src/lisa-analysis-tools/src/lisatools/cutils; GBT=/src/GPUBackendTools/src/gpubackendtools/cutils
mkdir -p /out /b
$PY "$HERE/variants.py" $GB $LAT "$@" || exit 1
git -C /src/GBGPU diff --stat; git -C /src/lisa-analysis-tools diff --stat
cp "$HERE/gbgpu_whole.cu" $GB/
FILES="$GB/gb_tdi_on_the_fly.cu $GB/gbgpu_utils.cu $LAT/lat_tdi_on_the_fly.cu $LAT/Detector.cu $GBT/Interpolate.cu"
COMMON=(-ccbin g++ -std=c++17 -O3 -DNDEBUG -Xcompiler -fPIC -D__CUDA_COMPILATION__ -I$LAT -I$GBT -I$GB -I/usr/include/lapacke)
for how in separate lto whole; do for a in 80 90; do
    t=$SECONDS; d=/b/$how$a; mkdir -p $d; id=$NAME.$how.sm_$a; log=/out/$id.log
    flags=("${COMMON[@]}" -arch=sm_$a)
    if [ $how = whole ]; then
        nvcc "${flags[@]}" --resource-usage -c $GB/gbgpu_whole.cu -o $d/module.o > $log 2>&1 || { echo "RESULT $id: DOES NOT COMPILE"; grep -m5 error $log; continue; }
    else
        flags+=(-rdc=true); [ $how = lto ] && flags+=(-dlto) || flags+=(-Xptxas=-v -Xptxas=-warn-spills)
        pids=(); ok=1
        for f in $FILES; do o=$d/$(basename $f .cu).o; nvcc "${flags[@]}" -c $f -o $o > $o.log 2>&1 & pids+=($!); done
        for p in "${pids[@]}"; do wait $p || ok=0; done
        cat $d/*.log | grep -v "20040-D\|20036-D\|Remark\|^ *\^\|^$" | gzip > /out/$id.compile.log.gz
        [ $ok = 1 ] || { echo "RESULT $id: DOES NOT COMPILE"; grep -h -m8 -E "error|fatal" $d/*.log; continue; }
        nvcc -ccbin g++ -O3 $([ $how = lto ] && echo -dlto) -arch=sm_$a --resource-usage -Xnvlink=-dump-callgraph \
            -dlink $d/*.o -o $d/module.o > $log 2>&1 || { echo "RESULT $id: DOES NOT LINK"; grep -m8 -iE "error|fatal" $log | cut -c1-300; continue; }
    fi
    cuobjdump -sass $d/module.o > /b/sass.txt 2> /out/$id.err
    echo "RESULT $id: compiled in $((SECONDS - t)) s"
    $PY "$HERE/table.py" read $log /b/sass.txt /out/$id.json
    gzip -c /b/sass.txt > /out/$id.sass.txt.gz
done; done
exit 0
