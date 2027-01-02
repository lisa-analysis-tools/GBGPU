#!/bin/bash
# compile.sh NAME WORD...: one variant of the GPU module of GBGPU, compiled file by file and linked, and the same
# with -dlto. /src holds the four packages, /out gets the reports. Not for merging.
set -uo pipefail
NAME=$1; shift
HERE=$(cd "$(dirname "$0")" && pwd); PY=/opt/python/cp312-cp312/bin/python
GB=/src/GBGPU/src/gbgpu/cutils; LAT=/src/lisa-analysis-tools/src/lisatools/cutils; GBT=/src/GPUBackendTools/src/gpubackendtools/cutils
mkdir -p /out /b
$PY "$HERE/variants.py" $GB $LAT "$@" || exit 1
git -C /src/GBGPU diff --stat; git -C /src/lisa-analysis-tools diff --stat
FILES="$GB/gb_tdi_on_the_fly.cu $GB/gbgpu_utils.cu $LAT/lat_tdi_on_the_fly.cu $LAT/Detector.cu $GBT/Interpolate.cu"
ARCHS="80 90"
COMMON=(-ccbin g++ -std=c++17 -O3 -DNDEBUG -Xcompiler -fPIC -D__CUDA_COMPILATION__ -I$LAT -I$GBT -I$GB -I/usr/include/lapacke)
report() {  # linked object, name
    for a in $ARCHS; do
        cuobjdump -elf -arch sm_$a "$1" > /b/elf.txt 2> /dev/null; cuobjdump -sass -arch sm_$a "$1" > /b/sass.txt 2> /dev/null
        $PY "$HERE/table.py" read /b/elf.txt /b/sass.txt /out/$2.sm_$a.json
        [ $a = 90 ] && { grep -m1 -A60 "EIATTR" /b/elf.txt | head -60 > /out/$2.sample.txt; }
    done
}
for how in separate lto; do
    t=$SECONDS; mkdir -p /b/$how; G=()
    for a in $ARCHS; do
        [ $how = lto ] && G+=("--generate-code=arch=compute_$a,code=lto_$a") || G+=("--generate-code=arch=compute_$a,code=[compute_$a,sm_$a]")
    done
    pids=()
    for f in $FILES; do
        o=/b/$how/$(basename $f .cu).o
        nvcc "${COMMON[@]}" --resource-usage -rdc=true $([ $how = lto ] && echo -dlto) "${G[@]}" -c $f -o $o > $o.log 2>&1 & pids+=($!)
    done
    ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
    cat /b/$how/*.log | gzip > /out/$NAME.$how.compile.log.gz
    if [ $ok = 0 ]; then echo "RESULT $NAME $how: DOES NOT COMPILE"; grep -h -m8 -E "error|fatal" /b/$how/*.log; continue; fi
    for a in $ARCHS; do
        nvcc -ccbin g++ -O3 --resource-usage $([ $how = lto ] && echo -dlto) -arch=sm_$a -Xnvlink -dump-callgraph-no-demangle \
            -dlink /b/$how/*.o -o /b/$how/linked_$a.o > /out/$NAME.$how.link_$a.log 2>&1 ||
            { echo "RESULT $NAME $how sm_$a: DOES NOT LINK"; grep -m5 -iE "error|fatal" /out/$NAME.$how.link_$a.log | cut -c1-300; }
        [ -f /b/$how/linked_$a.o ] || continue
        cuobjdump -elf /b/$how/linked_$a.o > /b/elf.txt 2> /out/$NAME.$how.$a.err; cuobjdump -sass /b/$how/linked_$a.o > /b/sass.txt 2>> /out/$NAME.$how.$a.err
        cuobjdump -lelf /b/$how/linked_$a.o | head -3
        $PY "$HERE/table.py" read /b/elf.txt /b/sass.txt /out/$NAME.$how.sm_$a.json
        grep -E "EIATTR|Value|Format|\.nv\.info\.|^\.text" /b/elf.txt | gzip > /out/$NAME.$how.sm_$a.elf.txt.gz
        gzip -c /b/sass.txt > /out/$NAME.$how.sm_$a.sass.txt.gz
    done
    echo "RESULT $NAME $how: done in $((SECONDS - t)) s"
done
ls -la /out
exit 0
