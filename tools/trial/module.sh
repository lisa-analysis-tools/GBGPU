#!/bin/bash
# module.sh NAME MODULE [FLAG...]: one GPU module of the sources in /src, compiled file by file and linked ("separate",
# as the packages are built) and with -dlto. FLAGs go to nvcc. /out gets the reports. Not for merging.
set -uo pipefail
NAME=$1 MODULE=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd); PY=/opt/python/cp312-cp312/bin/python; mkdir -p /out /b
GB=/src/GBGPU/src/gbgpu/cutils; LAT=/src/lisa-analysis-tools/src/lisatools/cutils; GBT=/src/GPUBackendTools/src/gpubackendtools/cutils; BBHX=/src/BBHx/src/bbhx/cutils
case $MODULE in
    gbgpu) FILES="$GB/gb_tdi_on_the_fly.cu $GB/gbgpu_utils.cu $LAT/lat_tdi_on_the_fly.cu $LAT/Detector.cu $GBT/Interpolate.cu"; I="-I$GB"
           grep -q LISATOOLS_TDI_SOURCE $GB/CMakeLists.txt && I="$I -DLISATOOLS_TDI_SOURCE=GBTDIonTheFly -DLISATOOLS_TDI_SOURCE_HEADER=\"gb_tdi_on_the_fly.hh\"";;
    lisatools) FILES="$GBT/Interpolate.cu"; I=
           for f in Detector PSD LISAResponse lat_tdi_on_the_fly lat_spline_tdi_waveform galactic_response domains gf_routing_kernels sobbh_lookup_kernel; do FILES="$LAT/$f.cu $FILES"; done;;
    bbhx) FILES="$GBT/Interpolate.cu $LAT/Detector.cu $LAT/lat_tdi_on_the_fly.cu"; I="-I$BBHX"
           for f in PhenomHMWaveform Likelihood Response WaveformBuild SpecialLikelihood sobbh_tdi_on_the_fly; do FILES="$BBHX/$f.cu $FILES"; done;;
esac
for how in separate lto; do for a in 80 90; do
    t=$SECONDS; d=/b/$how$a; mkdir -p $d; id=$NAME.$how.sm_$a; log=/out/$id.log
    flags=(-ccbin g++ -std=c++17 -O3 -DNDEBUG -Xcompiler -fPIC -D__CUDA_COMPILATION__ $I -I$LAT -I$GBT -I/usr/include/lapacke "$@" -arch=sm_$a -rdc=true)
    [ $how = lto ] && flags+=(-dlto) || flags+=(-Xptxas=-v)
    ok=1
    for f in $FILES; do
        o=$d/$(basename $f .cu).o; ( nvcc "${flags[@]}" -c $f -o $o > $o.log 2>&1 || touch $d/failed ) &
        while [ $(jobs -r | wc -l) -ge 4 ]; do sleep 0.5; done
    done; wait
    [ -e $d/failed ] && { echo "RESULT $id: DOES NOT COMPILE"; grep -h -m8 -E "error|fatal" $d/*.log; continue; }
    link=(); [ $how = lto ] && link=(-dlto -Xnvlink=-Xptxas=-v) || cat $d/*.o.log > $log
    nvcc -ccbin g++ -O3 "${link[@]}" -arch=sm_$a --resource-usage -Xnvlink=-dump-callgraph-no-demangle -dlink $d/*.o -o $d/module.o >> $log 2>&1 ||
        { echo "RESULT $id: DOES NOT LINK"; grep -m8 -iE "error|fatal" $log | cut -c1-300; continue; }
    grep -v "20040-D\|20036-D\|Remark\|^ *^\|^$" $log > /b/log; mv /b/log $log
    cuobjdump -elf $d/module.o > /b/elf.txt 2> /dev/null; cuobjdump -sass $d/module.o > /b/sass.txt 2> /dev/null
    echo "RESULT $id: compiled in $((SECONDS - t)) s"
    $PY "$HERE/table.py" read $log /b/elf.txt /b/sass.txt /out/$id.json
    gzip -c /b/sass.txt > /out/$id.sass.txt.gz
done; done
exit 0
