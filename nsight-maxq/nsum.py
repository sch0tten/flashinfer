"""nsum.py <nprof stdout> <ncu raw csv>: one line per profiled GEMM."""
import csv, sys
cases = [l.split(None, 1)[1].strip() for l in open(sys.argv[1]) if l.startswith("CASE ")]
r = list(csv.reader(open(sys.argv[2]))); h, u = r[0], r[1]; rows = [dict(zip(h, x)) for x in r[2:]]
un = dict(zip(h, u))
def f(d, k):
    try: return float(d.get(k, "").replace(",", ""))
    except ValueError: return float("nan")
name = next((c for c in h if c.lower() in ("function name", "kernel name", "name")), None)
if len(rows) != len(cases): print(f"WARNING: {len(rows)} profiled kernels for {len(cases)} cases")
print("case | duration | tensor pipe active % | warp instructions | DRAM read % of peak | grid x block")
for i, d in enumerate(rows):
    c = cases[i] if i < len(cases) else "?"
    print(f"{c} | {f(d,'gpu__time_duration.sum'):.1f} {un.get('gpu__time_duration.sum','')} | "
          f"{f(d,'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active'):.1f} | {f(d,'smsp__inst_executed.sum'):.0f} | "
          f"{f(d,'dram__bytes_op_read.sum.pct_of_peak_sustained_elapsed'):.1f} | {d.get('launch__grid_size')} x {d.get('launch__block_size')}"
          + (f" | {d[name][:40]}" if name else ""))
