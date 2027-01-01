"""Compile the folder that raw_module.py wrote with NVRTC, without a GPU. Not for merging.

    python rtc_trial.py libnvrtc.so FOLDER OUT.cubin ARCH [include folders]
"""
import ctypes as C
import sys
import time

lib, folder, out, arch, *inc = sys.argv[1:]
rtc = C.CDLL(lib)
prog = C.c_void_p()
src = open(f"{folder}/kernel.cu").read().encode()
assert rtc.nvrtcCreateProgram(C.byref(prog), src, b"kernel.cu", 0, None, None) == 0
name = b"gb_run_wave_tdi_kernel"
assert rtc.nvrtcAddNameExpression(prog, name) == 0
opts = [f"-arch=sm_{arch}", "-std=c++17", "-default-device", f"-I{folder}", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK", *[f"-I{i}" for i in inc]]
arr = (C.c_char_p * len(opts))(*[o.encode() for o in opts])
t = time.time()
code = rtc.nvrtcCompileProgram(prog, len(opts), arr)
print(f"RESULT NVRTC sm_{arch}: code {code}, {time.time() - t:.1f} s")
n = C.c_size_t()
rtc.nvrtcGetProgramLogSize(prog, C.byref(n))
log = C.create_string_buffer(n.value)
rtc.nvrtcGetProgramLog(prog, log)
text = log.value.decode()
lines = [x for x in text.splitlines() if "error" in x]
print("\n".join(text.splitlines()[:80]))
print(len(lines), "lines with error")
if code:
    sys.exit(1)
low = C.c_char_p()
rtc.nvrtcGetLoweredName(prog, name, C.byref(low))
rtc.nvrtcGetCUBINSize(prog, C.byref(n))
buf = C.create_string_buffer(n.value)
rtc.nvrtcGetCUBIN(prog, buf)
open(out, "wb").write(buf.raw)
print("lowered name:", low.value.decode(), "cubin", n.value, "bytes")
