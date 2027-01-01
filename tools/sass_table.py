"""From `cuobjdump -sass`: for every GPU function the number of instructions, calls, calls through
a pointer (virtual methods), and loads and stores of the stack. Not for merging.

The calls include those to the slow paths of division, square root and sine, which stay in any case.
What the optimization across files removes are functions of our own: methods and helpers that are
still functions of their own, because a call crosses a file or goes through a virtual method."""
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
        r[1] += text.startswith("CALL")
        r[2] += bool(re.match(r"CALL\S* R\d+", text))
        r[3] += text.startswith("LDL")
        r[4] += text.startswith("STL")
print("instructions\tcalls\tthrough a pointer\tstack loads\tstack stores\tfunction")
for name, r in sorted(rows.items()):
    print(*r, name, sep="\t")
own = [n for n in rows if n.startswith("_ZN") and not n.startswith("_ZN3cub")]
math = [n for n in rows if n.startswith("__")]
print(f"{len(own)} methods that are still functions of their own, {len(rows) - len(own) - len(math)} other functions, "
      f"nearly all kernels; {sum(r[2] for r in rows.values())} calls through a pointer")
for n, r in rows.items():
    if "gb_run_wave_tdi_kernel" in n or "get_tdi_Xf_singleE" in n:
        print(f"      {n[:45]}: {r[0]} instructions, {r[1]} calls, {r[2]} of them through a pointer")
