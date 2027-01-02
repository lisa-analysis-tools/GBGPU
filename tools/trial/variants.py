"""Change the sources of one variant in place, before they are compiled. Not for merging.

    python variants.py GBGPU/src/gbgpu/cutils LISATOOLS/src/lisatools/cutils WORD [WORD ...]

pointers   the four fast kernels get the objects through pointers to global memory, as before 24 December
constant   they read the objects where they are, in constant memory, without a copy for each thread
direct     amplitude and phase of the galactic binary are called by name, and can be inlined
bounds=N   the step, the F-statistic and the TDI on the fly have to leave room for N blocks of 128 threads on a multiprocessor
"""
import re
import sys
from pathlib import Path

gb, lat = map(Path, sys.argv[1:3])
words = sys.argv[3:]
main, header, tdi = gb / "gb_tdi_on_the_fly.cu", gb / "gb_tdi_on_the_fly.hh", lat / "lat_tdi_on_the_fly.cu"


def change(path, pairs):
    text = path.read_text()
    for old, new, n in pairs:
        text, k = re.subn(old, new, text)
        assert k == n, (path.name, old, k, n)
    path.write_text(text)


PARAMETERS = r"Orbits orbits_val, GBTDIConfigPOD tdi_pod"
LOCAL = r"    Orbits orbits_local = orbits_val;\n    TDIConfig tdi_local\((?:[^;]*\n)*?[^;]*;\n"
for w in words:
    if w == "pointers":
        change(main, [(PARAMETERS, "Orbits *orbits_ptr, TDIConfig *tdi_ptr", 4), (LOCAL, "", 4),
                      (r"&orbits_local, &tdi_local", "orbits_ptr, tdi_ptr", 4),
                      (r"\*tdi_on_fly->orbits, gb_make_tdi_pod\(tdi_on_fly->tdi_config\)",
                       "tdi_on_fly->orbits, tdi_on_fly->tdi_config", 4)])
    elif w == "constant":
        change(main, [(PARAMETERS, "const __grid_constant__ Orbits orbits_val, const __grid_constant__ GBTDIConfigPOD tdi_pod", 4),
                      (LOCAL, "", 4),
                      (r"&orbits_local, &tdi_local", "(Orbits *) &orbits_val, (TDIConfig *) &tdi_pod", 4)])
    elif w == "direct":
        # the bodies go into the header, and the three calls name the class
        text, bodies = main.read_text(), []
        for name in ("ucb_phase", "ucb_amplitude", "ucb_f", "ucb_fdot", "get_phase", "get_amp", "get_f", "get_fdot"):
            m = re.search(r"CUDA_DEVICE\ndouble GBTDIonTheFly::%s\(.*?\n}\n" % name, text, flags=re.S)
            bodies.append(m.group().replace("CUDA_DEVICE\n", "CUDA_DEVICE inline\n"))
            text = text.replace(m.group(), "")
        main.write_text(text)
        h = header.read_text()
        end = re.search(r"class GBTDIonTheFly : public LISATDIonTheFly \{.*?\n\};\n", h, flags=re.S).end()
        header.write_text(h[:end] + "\n" + "\n".join(bodies) + h[end:])
        change(tdi, [(r"= (get_(?:amp|phase)\()", r"= static_cast<GBTDIonTheFly *>(this)->GBTDIonTheFly::\1", 3),
                     (r'(#include "lat_tdi_on_the_fly.hh"\n)', r'\1#include "gb_tdi_on_the_fly.hh"\n', 1)])
    elif w.startswith("bounds="):
        n = w.split("=")[1]
        change(main, [(r"CUDA_KERNEL\n(void gb_(?:signal_het_v5_get_ll|signal_het_fstat_get_ll|run_wave_tdi)_kernel\()",
                       r"__global__ __launch_bounds__(NUM_THREADS_HERE, %s)\n\1" % n, 3)])
    elif w != "now":
        sys.exit(f"what is {w}?")
