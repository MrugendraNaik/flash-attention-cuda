#!/usr/bin/env python3
"""Turn `ncu --csv --page raw --print-units base` output into a markdown table.

Reports, per kernel: duration, DRAM throughput (% of peak), bytes moved to/from
HBM, L2 traffic, achieved vs theoretical occupancy, what limits occupancy,
registers, shared memory and shared-memory bank conflicts. Also totals the three
naive kernels so naive and flash can be compared end to end.
"""
import csv
import io
import sys


def num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return float("nan")


def load(path):
    with open(path, newline="") as f:
        text = f.read()
    # ncu may print "==PROF==" lines before the CSV header
    start = text.find('"ID"')
    if start < 0:
        sys.exit(f"no ncu CSV data found in {path}")
    rows = list(csv.reader(io.StringIO(text[start:])))
    header, rows = rows[0], rows[1:]
    if rows and rows[0] and rows[0][0] == "":  # units row
        rows = rows[1:]
    return [dict(zip(header, r)) for r in rows if len(r) == len(header)]


def short(name):
    for key in ("flash_attn_fwd", "naive_scores", "naive_softmax", "naive_pv"):
        if key in name:
            return key
    return name[:30]


def main(path):
    recs = load(path)
    out = []
    for r in recs:
        g = lambda m: num(r.get(m, "nan"))
        out.append({
            "kernel": short(r.get("Kernel Name", "?")),
            "time_us": g("gpu__time_duration.sum") / 1e3,  # base unit: ns
            "dram_pct": g("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
            "dram_mb": (g("dram__bytes_read.sum") + g("dram__bytes_write.sum")) / 1e6,
            "l2_mb": g("lts__t_bytes.sum") / 1e6,
            "sm_pct": g("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
            "occ_ach": g("sm__warps_active.avg.pct_of_peak_sustained_active"),
            "occ_th": g("sm__maximum_warps_per_active_cycle_pct"),
            "regs": g("launch__registers_per_thread"),
            "smem_kb": g("launch__shared_mem_per_block_static") / 1024,
            "lim_reg": g("launch__occupancy_limit_registers"),
            "lim_smem": g("launch__occupancy_limit_shared_mem"),
            "lim_warps": g("launch__occupancy_limit_warps"),
            "bank_conf": g("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"),
        })

    def limiter(k):
        lims = {"registers": k["lim_reg"], "shared mem": k["lim_smem"], "warps/block": k["lim_warps"]}
        lims = {a: b for a, b in lims.items() if b == b}  # drop NaN
        return min(lims, key=lims.get) if lims else "?"

    print("| Kernel | Time (µs) | DRAM BW (% peak) | HBM traffic (MB) | L2 traffic (MB) "
          "| SM throughput (%) | Occupancy achieved / theoretical (%) | Occupancy limiter "
          "| Regs | Smem (KB) | Smem bank conflicts |")
    print("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for k in out:
        print(f"| `{k['kernel']}` | {k['time_us']:.1f} | {k['dram_pct']:.1f} | {k['dram_mb']:.1f} "
              f"| {k['l2_mb']:.1f} | {k['sm_pct']:.1f} | {k['occ_ach']:.1f} / {k['occ_th']:.1f} "
              f"| {limiter(k)} | {k['regs']:.0f} | {k['smem_kb']:.1f} | {k['bank_conf']:.0f} |")

    naive = [k for k in out if k["kernel"].startswith("naive")]
    flash = [k for k in out if k["kernel"].startswith("flash")]
    if naive and flash:
        nt = sum(k["time_us"] for k in naive)
        nb = sum(k["dram_mb"] for k in naive)
        ft, fb = flash[0]["time_us"], flash[0]["dram_mb"]
        print(f"\n**Naive total:** {nt:.1f} µs, {nb:.1f} MB of HBM traffic  ")
        print(f"**Flash:** {ft:.1f} µs, {fb:.1f} MB of HBM traffic  ")
        print(f"**Speedup:** {nt / ft:.2f}x, **HBM traffic reduced:** {nb / fb:.1f}x")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: ncu_report.py metrics.csv")
    main(sys.argv[1])
