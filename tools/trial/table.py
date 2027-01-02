"""Registers, stack, static shared memory and instructions of every function of a linked GPU module.

    python table.py read ELF.txt SASS.txt OUT.json      from `cuobjdump -elf` and `cuobjdump -sass`
"""
import json
import re
import subprocess
import sys


def read(elf, sass):
    rows = {}
    row = lambda n: rows.setdefault(n, {})
    text = open(elf, errors="replace").read()
    for m in re.finditer(r"EIATTR_(REGCOUNT|MIN_STACK_SIZE|MAX_STACK_SIZE|FRAME_SIZE)\s*\n(.*?)(?=\n\s*<0x|\n\s*Attribute|\n\.|\Z)", text, flags=re.S):
        for f in re.finditer(r"function: ([^\s(]+)(?:\(0x[0-9a-f]+\))?\s+(?:register count|stack size|min stack size|frame size|max stack size): *(0x[0-9a-f]+|\d+)", m[2]):
            row(f[1])[m[1].lower()] = int(f[2], 0)
    for m in re.finditer(r"^\s*[0-9a-f]+\s+[0-9a-f]+\s+([0-9a-f]+)\s.*?NOBITS.*?\.nv\.shared\.(\S+)\s*$", text, flags=re.M):
        row(m[2])["shared"] = int(m[1], 16)
    name = None
    kinds = dict(calls=r"CALL", pointer=r"CALL\S* R\d+", stack_load=r"LDL", stack_store=r"STL", constant=r"U?LDC",
                 double=r"D(FMA|MUL|ADD|SETP|MNMX)", memory=r"(LDG|STG|LD|ST)(\.|\s)", shared_memory=r"(LDS|STS)")
    for line in open(sass, errors="replace"):
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            name = m[1]
            row(name).update(all=0, **dict.fromkeys(kinds, 0))
            continue
        m = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(.*?);", line)
        if m and name:
            t = re.sub(r"^@!?U?P\S+\s+", "", m[1])
            rows[name]["all"] += 1
            for k, pattern in kinds.items():
                rows[name][k] += bool(re.match(pattern, t))
    names = subprocess.run(["c++filt"], input="\n".join(rows), capture_output=True, text=True).stdout.splitlines()
    for n, full in zip(list(rows), names):
        rows[n]["name"] = full.split("(")[0].replace("void ", "")
    return rows


if __name__ == "__main__":
    rows = read(*sys.argv[2:4])
    json.dump(rows, open(sys.argv[4], "w"), indent=1)
    for n, r in rows.items():
        if "kernel" in r.get("name", "") and re.search("run_wave_tdi|v5|lookup_get|fstat_get|make_ref", r["name"]):
            print(f"   {r['name'][-50:]:50s}", {k: v for k, v in r.items() if k != "name"})
