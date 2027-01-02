"""Registers, stack, spills, static shared memory and instructions of every function of a GPU module.

    python table.py read LOG SASS.txt OUT.json      LOG: what nvcc --resource-usage printed; SASS: cuobjdump -sass
"""
import json
import re
import subprocess
import sys

KINDS = dict(calls=r"CALL", pointer=r"CALL\S* R\d+", stack_load=r"LDL", stack_store=r"STL", constant=r"U?LDC",
             double=r"D(FMA|MUL|ADD|SETP|MNMX)", memory=r"(LDG|STG|LD|ST)(\.|\s)", shared_memory=r"(LDS|STS)")


def read(log, sass):
    rows = {}
    row = lambda n: rows.setdefault(n, {})
    name = None
    for line in open(log, errors="replace"):
        if m := re.search(r"Function properties for '?([^\s':]+)", line):
            name = m[1]
        elif m := re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line):
            row(name).update(frame=int(m[1]), spill_store=int(m[2]), spill_load=int(m[3]))
        elif (m := re.search(r"[Uu]sed (\d+) registers(.*)", line)) and name:
            row(name)["registers"] = int(m[1])
            for n, k in re.findall(r"(\d+)(?: bytes)? ((?:cumulative )?stack|smem|lmem|cmem\[0\])", m[2]):
                row(name)[k.split()[-1]] = int(n)
    name = None
    for line in open(sass, errors="replace"):
        if m := re.match(r"\s*Function : (\S+)", line):
            name = m[1]
            row(name).update(all=0, **dict.fromkeys(KINDS, 0))
        elif (m := re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(.*?);", line)) and name:
            text = re.sub(r"^@!?U?P\S+\s+", "", m[1])
            rows[name]["all"] += 1
            for k, pattern in KINDS.items():
                rows[name][k] += bool(re.match(pattern, text))
    names = subprocess.run(["c++filt"], input="\n".join(rows), capture_output=True, text=True).stdout.splitlines()
    for n, full in zip(list(rows), names):
        rows[n]["name"] = full.split("(")[0].replace("void ", "") + ("<" + full.split("(int)")[1][0] + ">" if "<(int)" in full else "")
    return rows


if __name__ == "__main__":
    rows = read(*sys.argv[2:4])
    json.dump(rows, open(sys.argv[4], "w"), indent=1)
    for n, r in rows.items():
        if re.search("run_wave_tdi_kernel|v5_get|lookup_get|fstat_get_ll_kernel", r.get("name", "")):
            print(f"   {r['name'][-40:]:40s}", {k: v for k, v in r.items() if k != "name"})
