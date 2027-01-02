import sys
import numpy as np
d = sys.argv[1]
for a, b in (("fewer", "classes"), ("fewer", "fewer-lto"), ("classes", "classes-lto"), ("classes", "blocks")):
    x, y = np.load(f"{d}/{a}.npz"), np.load(f"{d}/{b}.npz")
    both = [k for k in x.files if k in y.files]
    off = [k for k in both if x[k].tobytes() != y[k].tobytes()]
    print(f"BITS {a} and {b}: {len(both)} results, {len(both) - len(off)} the same bit for bit", [(k, float(np.abs(x[k] - y[k]).max() / np.abs(x[k]).max())) for k in off])
