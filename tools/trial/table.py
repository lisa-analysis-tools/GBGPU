"""Registers, stack, spills, static shared memory and instructions of every function of a GPU module.

    python table.py read LOG ELF.txt SASS.txt OUT.json

LOG: what nvcc printed (the call graph of nvlink, the properties from ptxas and nvlink); ELF, SASS: from cuobjdump.
For a kernel, `reach_*` are the sums over all functions of ours that it can call.
"""
import json
import re
import subprocess
import sys

KINDS = dict(calls=r"CALL", pointer=r"CALL\S* R\d+", stack_load=r"LDL", stack_store=r"STL", constant=r"U?LDC",
             double=r"D(FMA|MUL|ADD|SETP|MNMX)", memory=r"(LDG|STG|LD|ST)(\.|\s)", shared_memory=r"(LDS|STS)")


def read(log, elf, sass):
    rows, name, graph, number = {}, None, {}, {}
    row = lambda n: rows.setdefault(n, {})
    for line in open(log, errors="replace"):
        if m := re.search(r"Function properties for '?([^\s':]+)", line):
            name = m[1]
        elif m := re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line):
            row(name).update(frame=int(m[1]), spill_store=int(m[2]), spill_load=int(m[3]))
        elif (m := re.search(r"[Uu]sed (\d+) registers(.*)", line)) and name:
            row(name)["registers"] = int(m[1])
            for n, k in re.findall(r"(\d+)(?: bytes)? ((?:cumulative )?stack|smem|lmem|cmem\[0\])", m[2]):
                row(name)[k.split()[-1]] = int(n)
        elif m := re.match(r"(\d+): ([\^&]*)(\S+) \[(\d+)\] ->(.*)", line):
            number[m[1]] = m[3]
            graph[m[3]] = m[5].split()
            row(m[3])["own_registers"] = int(m[4])
            row(m[3])["kernel"] = "^" in m[2]
    text = open(elf, errors="replace").read()
    for m in re.finditer(r"EIATTR_REGCOUNT\s*\n(.*?)(?=\n\s*<0x|\n\s*Attribute|\n\.|\Z)", text, flags=re.S):
        for f in re.finditer(r"function: ([^\s(]+)(?:\(0x[0-9a-f]+\))?\s+register count: *(\d+)", m[1]):
            row(f[1]).setdefault("registers", int(f[2]))
    for m in re.finditer(r"EIATTR_MIN_STACK_SIZE\s*\n(.*?)(?=\n\s*<0x|\n\s*Attribute|\n\.|\Z)", text, flags=re.S):
        for f in re.finditer(r"function: ([^\s(]+)(?:\(0x[0-9a-f]+\))?\s+(?:min )?stack size: *(0x[0-9a-f]+|\d+)", m[1]):
            row(f[1]).setdefault("stack", int(f[2], 0))
    name = None
    for line in open(sass, errors="replace"):
        if m := re.match(r"\s*Function : (\S+)", line):
            name = m[1]
            row(name).update(all=0, **dict.fromkeys(KINDS, 0))
        elif (m := re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(.*?);", line)) and name:
            t = re.sub(r"^@!?U?P\S+\s+", "", m[1])
            rows[name]["all"] += 1
            for k, pattern in KINDS.items():
                rows[name][k] += bool(re.match(pattern, t))
    for n in graph:
        if not rows[n].get("kernel"):
            continue
        seen, todo = {n}, [n]
        while todo:
            for k in graph.get(todo.pop(), ()):
                if (f := number.get(k)) and f not in seen:
                    seen.add(f)
                    todo.append(f)
        for k in ("spill_store", "spill_load", "all", "stack_load", "stack_store", "pointer"):
            rows[n]["reach_" + k] = sum(rows[f].get(k, 0) for f in seen if f in rows)
    names = subprocess.run(["c++filt"], input="\n".join(rows), capture_output=True, text=True).stdout.splitlines()
    for n, full in zip(list(rows), names):
        mode = re.search(r"<\(int\)(\d)>", full)
        rows[n]["name"] = re.split(r"[(<]", full.replace("void ", ""))[0] + (f"<{mode[1]}>" if mode else "")
    return rows


if __name__ == "__main__":
    rows = read(*sys.argv[2:5])
    json.dump(rows, open(sys.argv[5], "w"), indent=1)
    for n, r in rows.items():
        if r["name"].endswith("_kernel") or "kernel<" in r["name"]:
            print(f"   {r['name'][-40:]:40s}", {k: r.get(k) for k in ("registers", "stack", "reach_spill_store", "spill_store", "all")})
