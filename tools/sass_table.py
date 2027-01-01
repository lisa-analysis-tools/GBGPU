"""From `cuobjdump -sass`: for every GPU function the number of instructions, calls, calls through
a pointer, and loads and stores of the stack. Not for merging."""
import re
import sys

rows, name = {}, None
for line in open(sys.argv[1], errors="replace"):
    m = re.match(r"\s*Function : (\S+)", line)
    if m:
        name = m.group(1)
        rows[name] = [0, 0, 0, 0, 0]
        continue
    m = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(.*?);", line)
    if m and name:
        r, text = rows[name], re.sub(r"^@!?U?P\S+\s+", "", m.group(1))
        r[0] += 1
        if text.startswith("CALL"):
            r[1] += 1
            r[2] += "`(" not in text
        r[3] += text.startswith("LDL")
        r[4] += text.startswith("STL")
print("instructions\tcalls\tthrough a pointer\tstack loads\tstack stores\tfunction")
for name, r in sorted(rows.items()):
    print(*r, name, sep="\t")
kernels = [r for n, r in rows.items() if "kernel" in n]
print(f"{len(rows)} functions, {len(kernels)} kernels; in the kernels: "
      + ", ".join(f"{sum(r[i] for r in kernels)} {w}" for i, w in
                  enumerate(["instructions", "calls", "calls through a pointer", "stack loads", "stack stores"])))
