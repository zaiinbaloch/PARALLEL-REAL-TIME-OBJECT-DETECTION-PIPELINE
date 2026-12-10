#!/usr/bin/env python3
"""Turn benchmark CSVs into report tables and plots.

    python analyze.py                          # reads results.csv and results_qcap.csv
    python analyze.py --hw "i5-8265U, 4C/8T"   # adds a hardware note under each plot

Inputs (whichever exist):
  results.csv       from ./bench.sh        (serial + pthreads 1/2/4/8 workers)
  results_qcap.csv  from ./bench_qcap.sh   (pthreads, fixed workers, qcap sweep)
  results_omp.csv   from ./bench_omp.sh    (V2: OpenMP data parallel + hybrid)
  results_video.csv from ./bench_video.sh  (real video + YOLOv8n: serial/pthreads/openmp/hybrid)
  results_cuda.csv  from cuda/v3_bench     (V3, Colab: GPU vs CPU preprocess and NMS)
  results_infer.csv from cuda/infer_bench.py (V3, Colab: YOLOv8n CPU vs GPU, batch sizes)
  results_mpi.csv   from ./bench_mpi.sh    (V4, Colab/Kaggle/WSL2: MPI processes, granularity)
Outputs:
  plots/*.png, summary_scaling.csv, summary_qcap.csv, results_table.md

Rule applied everywhere: run 1 of each config is a warm-up and is dropped;
values are medians of the remaining runs, error bars span their min..max.
Only needs the standard library + matplotlib.
"""
import argparse
import csv
import os
import statistics
import sys

import matplotlib
matplotlib.use("Agg")                     # write files, never open a window
import matplotlib.pyplot as plt

# ---- look -------------------------------------------------------------------
BLUE, GRAY, INK, INK2 = "#257de0", "#9c9c9c", "#191919", "#666666"
STAGE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # fixed order, never cycled
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "axes.grid.axis": "y",
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "lines.linewidth": 2,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})

NUM = ["workers", "qcap", "frames", "work", "total_s", "fps", "latency_ms",
       "cap_ms", "pre_ms", "inf_ms", "sink_ms"]
FRAME_BYTES = 320 * 240 * 3        # synthetic RGB frame sent by MPI_Scatterv
METRICS = ["fps", "latency_ms", "cap_ms", "pre_ms", "inf_ms", "post_ms", "sink_ms", "total_s"]


# ---- loading and aggregation ------------------------------------------------
def load(path):
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                r["run"] = int(r["run"])
                r["omp"] = float(r.get("omp") or 1)     # older CSVs have no omp column
                r["post_ms"] = float(r.get("post_ms") or 0)   # ... nor post_ms / input
                r["input"] = r.get("input") or "synthetic"
                for k in NUM:
                    r[k] = float(r[k])
                if not r.get("checksum"):
                    raise ValueError("missing checksum")
            except (ValueError, TypeError):
                sys.exit(f"\nERROR: {path} line {fh_line(rows)}: columns do not match the header.\n"
                         f"This usually means the CSV was written by an OLD pdc.exe.\n"
                         f"Rebuild with:  mingw32-make -B   then re-run the benchmark script.")
            rows.append(r)
    return rows


def fh_line(rows):
    return len(rows) + 2          # +1 header, +1 because the bad row was not appended


def aggregate(rows):
    """Group by config; drop warm-up run 1 (if other runs exist); median/min/max."""
    groups = {}
    for r in rows:
        key = (r["mode"], int(r["workers"]), int(r["qcap"]), int(r["omp"]),
               int(r["frames"]), int(r["work"]))
        groups.setdefault(key, []).append(r)
    out = {}
    for key, rs in groups.items():
        kept = [r for r in rs if r["run"] != 1] or rs
        agg = {"n_runs": len(kept), "runs": sorted(r["run"] for r in kept)}
        for m in METRICS:
            vals = [r[m] for r in kept]
            agg[m] = statistics.median(vals)
            agg[m + "_min"], agg[m + "_max"] = min(vals), max(vals)
        agg["checksums"] = {r["checksum"] for r in rs}
        out[key] = agg
    return out


def check_checksums(rows, label):
    """Every run with the same frames/work must give the same output checksum."""
    by_job, ok = {}, True
    for r in rows:
        by_job.setdefault((r["input"], int(r["frames"]), int(r["work"])), set()).add(r["checksum"])
    for (inp, fr, wk), sums in sorted(by_job.items()):
        job = f"frames={fr} work={wk}" if inp == "synthetic" else f"{inp} frames={fr}"
        if len(sums) == 1:
            print(f"  [{label}] {job}: checksum {next(iter(sums))}  PASS")
        else:
            ok = False
            print(f"  [{label}] {job}: {len(sums)} DIFFERENT checksums  FAIL")
    return ok


def yerr(points, metric, scale=1.0):
    lo = [(p[metric] - p[metric + "_min"]) * scale for p in points]
    hi = [(p[metric + "_max"] - p[metric]) * scale for p in points]
    return [lo, hi]


def note(fig, text):
    import textwrap
    wrapped = "\n".join(textwrap.wrap(text, 95))
    fig.text(0.01, -0.07, wrapped, fontsize=7.5, color=INK2, ha="left", va="top")


def workload(rows_or_input, frames, work):
    inp = rows_or_input
    return f"{frames} frames, work={work}" if inp == "synthetic" else f"{frames} frames of {inp} (YOLOv8n)"


def first_input(rows):
    return rows[0]["input"] if rows else "synthetic"


def log2_axis(ax, ticks, label):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel(label)


# ---- experiment 1: scaling with inference workers --------------------------
def scaling(agg, outdir, hw, prefix="", inp="synthetic"):
    serial = [(k, v) for k, v in agg.items() if k[0] == "serial"]
    pth = sorted(((k, v) for k, v in agg.items() if k[0] == "pthreads" and k[3] == 1),
                 key=lambda kv: kv[0][1])
    if not serial or not pth:
        print("  results.csv needs both serial and pthreads rows; skipping scaling plots")
        return None
    skey, s = serial[0]
    frames, work, qcap = skey[4], skey[5], pth[0][0][2]
    base = s["fps"]

    table = [{"config": "Serial", "p": 1, "fps": base, "speedup": 1.0, "eff": None,
              "kf": None, "lat": s["latency_ms"], "inf": s["inf_ms"],
              "bound": 1000.0 / (s["cap_ms"] + s["pre_ms"] + s["inf_ms"] + s["post_ms"] + s["sink_ms"]),
              "bottleneck": "whole frame", "n": s["n_runs"], "agg": s}]
    for (mode, p, q, _omp, fr, wk), v in pth:
        S = v["fps"] / base
        kf = (1 / S - 1 / p) / (1 - 1 / p) if p > 1 else None
        # pipeline theory: throughput <= 1 / (slowest stage); inference is shared by p workers
        stage_eff = {"capture": v["cap_ms"], "preprocess": v["pre_ms"],
                     "inference": (v["inf_ms"] + v["post_ms"]) / p, "sink": v["sink_ms"]}
        bott = max(stage_eff, key=stage_eff.get)
        table.append({"config": f"Pthreads {p} worker" + ("s" if p > 1 else ""), "p": p,
                      "fps": v["fps"], "speedup": S, "eff": S / p, "kf": kf,
                      "lat": v["latency_ms"], "inf": v["inf_ms"],
                      "bound": 1000.0 / stage_eff[bott], "bottleneck": bott,
                      "n": v["n_runs"], "agg": v})

    pts = [t["agg"] for t in table[1:]]
    ps = [t["p"] for t in table[1:]]
    cap = f"Median of runs {pts[0]['runs'][0]}-{pts[0]['runs'][-1]}, bars = min-max. " \
          f"{workload(inp, frames, work)}, qcap={qcap}." + (f" {hw}." if hw else "")

    # FPS
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.errorbar(ps, [p["fps"] for p in pts], yerr=yerr(pts, "fps"), color=BLUE,
                marker="o", ms=6, capsize=3)
    ax.axhline(base, color=GRAY, ls="--", lw=1.2)
    ax.text(ps[-1], base, " serial", color=INK2, va="bottom", ha="right", fontsize=9)
    log2_axis(ax, ps, "Inference worker threads")
    ax.set_ylabel("Throughput (frames/s)"); ax.set_ylim(bottom=0)
    ax.set_title("Throughput vs inference workers")
    note(fig, cap); fig.savefig(os.path.join(outdir, f"fig_{prefix}fps.png")); plt.close(fig)

    # speedup
    fig, ax = plt.subplots(figsize=(5, 3.4))
    sp = [t["speedup"] for t in table[1:]]
    sp_err = [[(p["fps"] - p["fps_min"]) / base for p in pts],
              [(p["fps_max"] - p["fps"]) / base for p in pts]]
    ax.plot(ps, ps, color=GRAY, ls="--", lw=1.2)
    ax.text(ps[-1], ps[-1], "ideal (S = p) ", color=INK2, ha="right", va="bottom", fontsize=9)
    ax.errorbar(ps, sp, yerr=sp_err, color=BLUE, marker="o", ms=6, capsize=3)
    for x, y in zip(ps, sp):
        ax.annotate(f"{y:.2f}x", (x, y), textcoords="offset points", xytext=(6, -12),
                    fontsize=8, color=INK2)
    log2_axis(ax, ps, "Inference worker threads (p)")
    ax.set_ylabel("Speedup vs serial"); ax.set_ylim(bottom=0)
    ax.set_title("Speedup vs inference workers")
    note(fig, cap); fig.savefig(os.path.join(outdir, f"fig_{prefix}speedup.png")); plt.close(fig)

    # efficiency
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ef = [t["eff"] * 100 for t in table[1:]]
    ax.bar(range(len(ps)), ef, color=BLUE, width=0.55)
    ax.axhline(100, color=GRAY, ls="--", lw=1.2)
    for i, y in enumerate(ef):
        ax.text(i, y + 2, f"{y:.0f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(ps))); ax.set_xticklabels([str(p) for p in ps])
    ax.set_xlabel("Inference worker threads (p)"); ax.set_ylabel("Efficiency S/p (%)")
    ax.set_ylim(0, max(115, max(ef) + 12)); ax.set_title("Parallel efficiency")
    note(fig, cap); fig.savefig(os.path.join(outdir, f"fig_{prefix}efficiency.png")); plt.close(fig)

    # latency
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.errorbar(ps, [p["latency_ms"] for p in pts], yerr=yerr(pts, "latency_ms"),
                color=BLUE, marker="o", ms=6, capsize=3)
    ax.axhline(s["latency_ms"], color=GRAY, ls="--", lw=1.2)
    ax.text(ps[-1], s["latency_ms"], " serial", color=INK2, va="bottom", ha="right", fontsize=9)
    log2_axis(ax, ps, "Inference worker threads")
    ax.set_ylabel("Mean frame latency (ms)"); ax.set_ylim(bottom=0)
    ax.set_title("End-to-end latency vs inference workers")
    note(fig, cap); fig.savefig(os.path.join(outdir, f"fig_{prefix}latency.png")); plt.close(fig)

    # Karp-Flatt
    kp = [(t["p"], t["kf"]) for t in table if t["kf"] is not None]
    if kp:
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.bar(range(len(kp)), [e * 100 for _, e in kp], color=BLUE, width=0.55)
        for i, (_, e) in enumerate(kp):
            ax.text(i, e * 100 + 0.4, f"{e * 100:.1f}%", ha="center", fontsize=9)
        ax.set_xticks(range(len(kp))); ax.set_xticklabels([str(p) for p, _ in kp])
        ax.set_xlabel("Inference worker threads (p)")
        ax.set_ylabel("Experimental serial fraction e (%)")
        ax.set_title("Karp-Flatt metric")
        note(fig, cap + "  e = (1/S - 1/p) / (1 - 1/p)")
        fig.savefig(os.path.join(outdir, f"fig_{prefix}karp_flatt.png")); plt.close(fig)

    # stage balance: per-frame compute time of each stage, per config
    stages = [("capture", "cap_ms"), ("preprocess", "pre_ms"), ("inference", "inf_ms"),
              ("postprocess", "post_ms"), ("sink (draw)", "sink_ms")]
    labels = ["serial"] + [f"{p}w" for p in ps]
    aggs = [s] + pts
    if all(a["post_ms"] == 0 for a in aggs):            # synthetic: no postprocess stage
        stages = [st_ for st_ in stages if st_[1] != "post_ms"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    k = len(stages); w = 0.8 / k - 0.02
    for j, (name, col) in enumerate(stages):
        xs = [i + (j - (k - 1) / 2) * (w + 0.02) for i in range(len(aggs))]
        ax.bar(xs, [a[col] for a in aggs], width=w, color=STAGE_COLORS[j], label=name)
    ax.set_xticks(range(len(aggs))); ax.set_xticklabels(labels)
    ax.set_xlabel("Configuration"); ax.set_ylabel("Compute time per frame (ms)")
    ax.set_title("Stage balance (busy time, queue waits excluded)")
    ax.legend(frameon=False, fontsize=8, ncol=len(stages), loc="upper left")
    ax.set_ylim(0, max(a[col] for a in aggs for _, col in stages) * 1.3)
    note(fig, cap + "  Inference time is per frame in one worker.")
    fig.savefig(os.path.join(outdir, f"fig_{prefix}stage_balance.png")); plt.close(fig)

    with open(f"summary_{prefix}scaling.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["config", "workers", "runs_used", "fps_median", "fps_min", "fps_max",
                     "speedup", "efficiency", "karp_flatt_e", "latency_ms_median",
                     "inf_ms_per_frame", "pipeline_bound_fps", "bottleneck_stage"])
        for t in table:
            a = t["agg"]
            wr.writerow([t["config"], t["p"], t["n"], f"{a['fps']:.2f}", f"{a['fps_min']:.2f}",
                         f"{a['fps_max']:.2f}", f"{t['speedup']:.3f}",
                         "" if t["eff"] is None else f"{t['eff']:.3f}",
                         "" if t["kf"] is None else f"{t['kf']:.4f}",
                         f"{t['lat']:.2f}", f"{t['inf']:.3f}", f"{t['bound']:.1f}", t["bottleneck"]])
    return table, cap


# ---- experiment 2: queue capacity -------------------------------------------
def qcap_exp(agg, outdir, hw):
    pth = sorted(((k, v) for k, v in agg.items() if k[0] == "pthreads"), key=lambda kv: kv[0][2])
    if not pth:
        print("  results_qcap.csv has no pthreads rows; skipping")
        return None
    workers, frames, work = pth[0][0][1], pth[0][0][4], pth[0][0][5]
    pth = [kv for kv in pth if kv[0][1] == workers]
    qs = [k[2] for k, _ in pth]
    pts = [v for _, v in pth]
    cap = f"{workers} inference workers, {frames} frames, work={work}. Median of runs " \
          f"{pts[0]['runs'][0]}-{pts[0]['runs'][-1]}, bars = min-max." + (f" {hw}." if hw else "")

    for metric, ylabel, title, fname in [
            ("latency_ms", "Mean frame latency (ms)", "Latency vs queue capacity", "fig_qcap_latency.png"),
            ("fps", "Throughput (frames/s)", "Throughput vs queue capacity", "fig_qcap_fps.png")]:
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.errorbar(qs, [p[metric] for p in pts], yerr=yerr(pts, metric), color=BLUE,
                    marker="o", ms=6, capsize=3)
        log2_axis(ax, qs, "Queue capacity per queue (qcap)")
        ax.set_ylabel(ylabel); ax.set_ylim(bottom=0); ax.set_title(title)
        note(fig, cap); fig.savefig(os.path.join(outdir, fname)); plt.close(fig)

    rows = []
    for q, p in zip(qs, pts):
        in_flight = p["fps"] * p["latency_ms"] / 1000.0     # Little's law L = lambda * W
        rows.append({"qcap": q, "fps": p["fps"], "fps_min": p["fps_min"], "fps_max": p["fps_max"],
                     "lat": p["latency_ms"], "lat_min": p["latency_ms_min"],
                     "lat_max": p["latency_ms_max"], "inflight": in_flight, "n": p["n_runs"]})
    with open("summary_qcap.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["qcap", "workers", "runs_used", "fps_median", "fps_min", "fps_max",
                     "latency_ms_median", "latency_ms_min", "latency_ms_max",
                     "frames_in_flight_littles_law"])
        for r in rows:
            wr.writerow([r["qcap"], workers, r["n"], f"{r['fps']:.2f}", f"{r['fps_min']:.2f}",
                         f"{r['fps_max']:.2f}", f"{r['lat']:.2f}", f"{r['lat_min']:.2f}",
                         f"{r['lat_max']:.2f}", f"{r['inflight']:.1f}"])
    return rows, cap, workers


# ---- experiment 3 (V2): OpenMP data parallelism and hybrid ----------------
def omp_exp(agg, outdir, hw, prefix="", inp="synthetic"):
    ser = [v for k, v in agg.items() if k[0] == "serial"]
    if not ser:
        print("  results_omp.csv has no serial rows; skipping")
        return None
    s = ser[0]
    base = s["fps"]
    k0 = next(k for k in agg if k[0] == "serial")
    frames, work = k0[4], k0[5]
    cap = f"Median of runs {s['runs'][0]}-{s['runs'][-1]}, bars = min-max. " \
          f"{workload(inp, frames, work)}." + (f" {hw}." if hw else "")

    # A) data parallel: serial loop, T OpenMP threads inside each stage
    dp = [(1, s)] + sorted((k[3], v) for k, v in agg.items() if k[0] == "openmp")
    dp_rows = []
    for t, v in dp:
        S = v["fps"] / base
        dp_rows.append({"t": t, "fps": v["fps"], "S": S, "E": S / t,
                        "kf": (1 / S - 1 / t) / (1 - 1 / t) if t > 1 else None,
                        "lat": v["latency_ms"], "inf": v["inf_ms"], "agg": v})

    ts = [r["t"] for r in dp_rows]
    pts = [r["agg"] for r in dp_rows]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(ts, ts, color=GRAY, ls="--", lw=1.2)
    ax.text(ts[-1], ts[-1], "ideal (S = T) ", color=INK2, ha="right", va="bottom", fontsize=9)
    sp_err = [[(p["fps"] - p["fps_min"]) / base for p in pts],
              [(p["fps_max"] - p["fps"]) / base for p in pts]]
    ax.errorbar(ts, [r["S"] for r in dp_rows], yerr=sp_err, color=BLUE, marker="o", ms=6, capsize=3)
    for r in dp_rows:
        ax.annotate(f"{r['S']:.2f}x", (r["t"], r["S"]), textcoords="offset points",
                    xytext=(6, -12), fontsize=8, color=INK2)
    log2_axis(ax, ts, "OpenMP threads (T)")
    ax.set_ylabel("Speedup vs serial"); ax.set_ylim(bottom=0)
    ax.set_title("OpenMP data-parallel speedup")
    note(fig, cap); fig.savefig(os.path.join(outdir, f"fig_{prefix}omp_speedup.png")); plt.close(fig)

    # B) hybrid: W pthread inference workers x T OpenMP threads each
    hy = sorted(((k[1], k[3], v) for k, v in agg.items() if k[0] == "pthreads"),
                key=lambda x: (x[0] * x[1], -x[0]))
    hy_rows = [{"w": w, "t": t, "threads": w * t, "fps": v["fps"], "S": v["fps"] / base,
                "lat": v["latency_ms"], "inf": v["inf_ms"], "agg": v} for w, t, v in hy]

    # latency: pipeline parallelism vs data parallelism at the same thread count
    pairs = []
    for r in dp_rows:
        match = [h for h in hy_rows if h["t"] == 1 and h["w"] == r["t"]]
        if r["t"] > 1 and match:
            pairs.append((r["t"], r, match[0]))
    if pairs:
        fig, ax = plt.subplots(figsize=(5, 3.4))
        x = list(range(len(pairs))); w = 0.36
        ax.bar([i - w / 2 - 0.01 for i in x], [p[1]["lat"] for p in pairs], width=w,
               color=STAGE_COLORS[0], label="OpenMP (data parallel)")
        ax.bar([i + w / 2 + 0.01 for i in x], [p[2]["lat"] for p in pairs], width=w,
               color=STAGE_COLORS[1], label="Pthreads (pipeline)")
        for i, p in enumerate(pairs):
            ax.text(i - w / 2, p[1]["lat"], f"{p[1]['lat']:.1f}", ha="center", va="bottom", fontsize=8)
            ax.text(i + w / 2, p[2]["lat"], f"{p[2]['lat']:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([f"{p[0]} threads" for p in pairs])
        ax.set_ylabel("Mean frame latency (ms)"); ax.set_title("Latency: data vs pipeline parallelism")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.set_ylim(0, max(p[2]["lat"] for p in pairs) * 1.25)
        note(fig, cap + "  Pipeline uses qcap=8.")
        fig.savefig(os.path.join(outdir, f"fig_{prefix}omp_vs_pthreads_latency.png")); plt.close(fig)

    if hy_rows:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        labels = [f"{h['w']}x{h['t']}" for h in hy_rows]
        ys = list(range(len(hy_rows)))[::-1]
        ax.barh(ys, [h["fps"] for h in hy_rows], color=BLUE, height=0.6)
        for y, h in zip(ys, hy_rows):
            ax.text(h["fps"], y, f" {h['fps']:.0f} FPS, {h['lat']:.0f} ms", va="center", fontsize=8)
        ax.axvline(base, color=GRAY, ls="--", lw=1.2)
        ax.set_yticks(ys); ax.set_yticklabels(labels)
        ax.set_ylabel("workers x OpenMP threads"); ax.set_xlabel("Throughput (frames/s)")
        ax.grid(axis="x", color="#e6e6e6"); ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(h["fps"] for h in hy_rows) * 1.35)
        ax.set_title("Hybrid Pthreads x OpenMP (dashed = serial)")
        note(fig, cap + "  Total threads = workers x T (+ capture, preprocess, sink).")
        fig.savefig(os.path.join(outdir, f"fig_{prefix}hybrid_fps.png")); plt.close(fig)

    with open(f"summary_{prefix}omp.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["experiment", "workers", "omp_threads", "total_compute_threads", "fps_median",
                     "fps_min", "fps_max", "speedup", "latency_ms_median", "inf_ms_per_frame"])
        for r in dp_rows:
            a = r["agg"]
            wr.writerow(["data_parallel", 1, r["t"], r["t"], f"{a['fps']:.2f}", f"{a['fps_min']:.2f}",
                         f"{a['fps_max']:.2f}", f"{r['S']:.3f}", f"{r['lat']:.2f}", f"{r['inf']:.3f}"])
        for h in hy_rows:
            a = h["agg"]
            wr.writerow(["hybrid", h["w"], h["t"], h["threads"], f"{a['fps']:.2f}", f"{a['fps_min']:.2f}",
                         f"{a['fps_max']:.2f}", f"{h['S']:.3f}", f"{h['lat']:.2f}", f"{h['inf']:.3f}"])
    return dp_rows, hy_rows, cap


# ---- V3: CUDA (results_cuda.csv, results_infer.csv from Colab) -------------
def read_plain(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def cuda_exp(path, outdir, hw):
    rows = read_plain(path)
    for r in rows:
        for k in ["batch", "pinned", "threads"]:
            r[k] = int(r[k])
        for k in ["h2d_ms", "kernel_ms", "d2h_ms", "host_ms", "total_ms", "batch_ms"]:
            r[k] = float(r[k])
    gpu_hw = rows[0].get("hw") if rows else None          # recorded by v3_bench (Colab)
    hw = f"{gpu_hw} + Colab CPU" if gpu_hw else hw
    cap = "Per-frame times, CUDA events (GPU) and wall clock (CPU)." + (f" {hw}." if hw else "")
    parts = [("H2D copy", "h2d_ms"), ("kernel", "kernel_ms"), ("D2H copy", "d2h_ms"), ("host", "host_ms")]
    md = []
    for stage, title in [("pre", "preprocess (letterbox)"), ("post", "postprocess (decode + NMS)")]:
        cpu = sorted((r for r in rows if r["stage"] == stage and r["device"] == "cpu"), key=lambda r: r["threads"])
        gpu = [r for r in rows if r["stage"] == stage and r["device"] == "gpu"]
        if not gpu:
            continue
        gpu.sort(key=lambda r: (-r["pinned"], r["batch"]))
        labels = [f"CPU {r['threads']}t" for r in cpu] + \
                 [f"GPU B={r['batch']}" + ("" if r["pinned"] else " pageable") for r in gpu]
        allr = cpu + gpu
        used = [pp for pp in parts if any(r[pp[1]] > 0 for r in gpu)]
        fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(allr) + 1.4))
        ys = list(range(len(allr)))[::-1]
        ax.barh([ys[i] for i in range(len(cpu))], [r["total_ms"] for r in cpu], color=GRAY, height=0.6)
        for j, (name, col) in enumerate(used):
            left = [sum(r[c] for _, c in used[:j]) for r in gpu]
            ax.barh(ys[len(cpu):], [r[col] for r in gpu], left=left, color=STAGE_COLORS[j],
                    height=0.6, label=name)
        for y, r in zip(ys, allr):
            ax.text(r["total_ms"], y, f" {r['total_ms']:.3f} ms", va="center", fontsize=8)
        ax.set_yticks(ys); ax.set_yticklabels(labels)
        ax.grid(axis="x", color="#e6e6e6"); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Time per frame (ms)"); ax.set_xlim(0, max(r["total_ms"] for r in allr) * 1.3)
        ax.set_title(f"CUDA vs CPU: {title}")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        note(fig, cap + " Gray = CPU (real.c).")
        fig.savefig(os.path.join(outdir, f"fig_cuda_{stage}.png")); plt.close(fig)

        md += [f"## V3 CUDA: {title}", "", cap, "",
               "| Config | H2D ms | kernel ms | D2H ms | host ms | total ms/frame | batch latency ms | vs CPU 1 thread | check |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        base = cpu[0]["total_ms"] if cpu else None
        for lab, r in zip(labels, allr):
            sp = f"{base / r['total_ms']:.1f}x" if base else "-"
            md.append(f"| {lab} | {r['h2d_ms']:.4f} | {r['kernel_ms']:.4f} | {r['d2h_ms']:.4f} | "
                      f"{r['host_ms']:.4f} | {r['total_ms']:.4f} | {r['batch_ms']:.3f} | {sp} | {r['check']} |")
        md.append("")
    return md


def infer_exp(path, outdir, hw):
    rows = read_plain(path)
    for r in rows:
        r["batch"] = int(r["batch"])
        for k in ["batch_ms", "ms_per_frame", "fps"]:
            r[k] = float(r[k])
    hw = (rows[0]["hw"] + " + Colab CPU") if rows and rows[0].get("hw") else hw
    cap = "YOLOv8n 320x320, ONNX Runtime, median of timed runs (includes host-device copies)." + \
          (f" {hw}." if hw else "")
    md = ["## V3: YOLOv8n inference, CPU vs GPU and batch size", "", cap, "",
          "| Device | Batch | ms per batch (latency) | ms per frame | FPS |", "|---|---:|---:|---:|---:|"]
    for metric, ylabel, title, fname in [
            ("fps", "Throughput (frames/s)", "Inference throughput vs batch size", "fig_infer_fps.png"),
            ("batch_ms", "Time per batch (ms)", "Batch latency vs batch size", "fig_infer_latency.png")]:
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for j, dev in enumerate(["gpu", "cpu"]):
            pts = sorted((r for r in rows if r["device"] == dev), key=lambda r: r["batch"])
            if not pts:
                continue
            xs, ys = [r["batch"] for r in pts], [r[metric] for r in pts]
            ax.plot(xs, ys, color=STAGE_COLORS[j], marker="o", ms=6, label=dev.upper())
            ax.annotate(f"{ys[-1]:.0f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 0),
                        fontsize=8, color=INK2, va="center")
        bs = sorted({r["batch"] for r in rows})
        log2_axis(ax, bs, "Batch size (frames per forward pass)")
        ax.set_ylabel(ylabel); ax.set_ylim(bottom=0); ax.set_title(title)
        ax.legend(frameon=False, fontsize=8)
        note(fig, cap); fig.savefig(os.path.join(outdir, fname)); plt.close(fig)
    for r in sorted(rows, key=lambda r: (r["device"] != "gpu", r["batch"])):
        md.append(f"| {r['device'].upper()} | {r['batch']} | {r['batch_ms']:.2f} | {r['ms_per_frame']:.2f} | {r['fps']:.1f} |")
    md.append("")
    return md


# ---- V4: MPI (results_mpi.csv from Colab / Kaggle / WSL2) -------------------
def mpi_exp(path, outdir, hw):
    raw = read_plain(path)
    num_i = ["run", "procs", "omp", "chunk", "frames", "work", "bcast_mb", "cpus"]
    for r in raw:
        for k in r:
            if k in num_i:
                r[k] = int(r[k])
            elif k not in ("checksum", "weights"):
                r[k] = float(r[k])
    ok = True
    by_job = {}
    for r in raw:
        by_job.setdefault((r["frames"], r["work"]), set()).add(r["checksum"])
    for (fr, wk), sums in sorted(by_job.items()):
        state = "PASS" if len(sums) == 1 else "FAIL"
        ok &= len(sums) == 1
        print(f"  [{path}] frames={fr} work={wk}: checksum {', '.join(sorted(sums))}  {state}")
    if any(r["weights"] != "OK" for r in raw):
        ok = False
        print(f"  [{path}] Bcast weights checksum WRONG on some rank  FAIL")

    groups = {}
    for r in raw:
        groups.setdefault((r["procs"], r["omp"], r["chunk"], r["work"]), []).append(r)
    agg = {}
    for key, rs in groups.items():
        kept = [r for r in rs if r["run"] != 1] or rs
        a = {"n": len(kept), "runs": sorted(r["run"] for r in kept)}
        for m in ["fps", "total_s", "latency_ms", "comp_s_avg", "comm_s_avg", "cap_s", "sink_s", "bcast_ms"]:
            vals = [r[m] for r in kept]
            a[m] = statistics.median(vals); a[m + "_min"] = min(vals); a[m + "_max"] = max(vals)
        agg[key] = a
    cpus = raw[0]["cpus"] if raw else 0
    work0 = statistics.mode([k[3] for k in agg if k[1] == 1 and k[2] == 4])
    frames = raw[0]["frames"]
    maxp = max(k[0] for k in agg)
    a0 = next(iter(agg.values()))
    cap = f"Median of runs {a0['runs'][0]}-{a0['runs'][-1]}, bars = min-max. {frames} frames, " \
          f"synthetic work={work0}, chunk=4. {cpus} logical CPUs" + (f", {hw}" if hw else "") + "."

    base = agg.get((1, 1, 4, work0))
    sc = sorted((k[0], v) for k, v in agg.items() if k[1] == 1 and k[2] == 4 and k[3] == work0)
    md = ["## V4 MPI: scaling with processes (Scatterv / Gatherv per round)", "", cap, "",
          "| Processes | FPS (min-max) | Speedup | Efficiency | Karp-Flatt e | Latency ms | "
          "Compute % | Comm + wait % | Bcast 13 MB ms |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rows = []
    for p, v in sc:
        S = v["fps"] / base["fps"] if base else float("nan")
        kf = (1 / S - 1 / p) / (1 - 1 / p) if p > 1 and base else None
        cpct = 100 * v["comp_s_avg"] / v["total_s"]; mpct = 100 * v["comm_s_avg"] / v["total_s"]
        rows.append((p, v, S, kf, cpct, mpct))
        md.append(f"| {p} | {v['fps']:.1f} ({v['fps_min']:.0f}-{v['fps_max']:.0f}) | {S:.2f}x | "
                  f"{100 * S / p:.0f}% | {'-' if kf is None else f'{kf * 100:.1f}%'} | {v['latency_ms']:.1f} | "
                  f"{cpct:.0f}% | {mpct:.0f}% | {v['bcast_ms']:.1f} |")
    md.append("")

    if rows and base:
        ps = [r[0] for r in rows]
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.plot(ps, ps, color=GRAY, ls="--", lw=1.2)
        ax.text(ps[-1], ps[-1], "ideal (S = P) ", color=INK2, ha="right", va="bottom", fontsize=9)
        err = [[(r[1]["fps"] - r[1]["fps_min"]) / base["fps"] for r in rows],
               [(r[1]["fps_max"] - r[1]["fps"]) / base["fps"] for r in rows]]
        ax.errorbar(ps, [r[2] for r in rows], yerr=err, color=BLUE, marker="o", ms=6, capsize=3)
        for r in rows:
            ax.annotate(f"{r[2]:.2f}x", (r[0], r[2]), textcoords="offset points", xytext=(6, -12),
                        fontsize=8, color=INK2)
        if cpus:
            ax.axvline(cpus, color=GRAY, lw=1, ls=":")
            ax.text(cpus, ax.get_ylim()[1] * 0.95, f" {cpus} CPUs", color=INK2, fontsize=8, va="top")
        log2_axis(ax, ps, "MPI processes (P)")
        ax.set_ylabel("Speedup vs 1 process"); ax.set_ylim(bottom=0)
        ax.set_title("MPI speedup")
        note(fig, cap); fig.savefig(os.path.join(outdir, "fig_mpi_speedup.png")); plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 3.4))
        xs = list(range(len(rows)))
        comp = [r[4] for r in rows]; comm = [r[5] for r in rows]
        ax.bar(xs, comp, color=STAGE_COLORS[0], width=0.55, label="compute")
        ax.bar(xs, comm, bottom=comp, color=STAGE_COLORS[1], width=0.55, label="communication + wait")
        for x, c, m in zip(xs, comp, comm):
            ax.text(x, c + m + 1, f"{m:.0f}%", ha="center", fontsize=8, color=INK)
        ax.set_xticks(xs); ax.set_xticklabels([str(r[0]) for r in rows])
        ax.set_xlabel("MPI processes (P)"); ax.set_ylabel("Share of wall time per rank (%)")
        ax.set_ylim(0, 125); ax.set_title("Where each rank spends its time")
        ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
        note(fig, cap + " Average over ranks; the label is the communication + wait share.")
        fig.savefig(os.path.join(outdir, "fig_mpi_time_split.png")); plt.close(fig)

    gran = []
    for w in sorted({k[3] for k in agg}):
        b, m = agg.get((1, 1, 4, w)), agg.get((maxp, 1, 4, w))
        if b and m:
            gran.append((w, b, m, m["fps"] / b["fps"]))
    if len(gran) > 1:
        md += [f"## V4 MPI: granularity (work per frame) at P = {maxp}", "",
               "| work | ms of compute per frame (P=1) | FPS P=1 | FPS P=%d | Speedup | Comm + wait %% |" % maxp,
               "|---:|---:|---:|---:|---:|---:|"]
        for w, b, m, S in gran:
            md.append(f"| {w} | {1000 * b['comp_s_avg'] / frames:.2f} | {b['fps']:.1f} | {m['fps']:.1f} | "
                      f"{S:.2f}x | {100 * m['comm_s_avg'] / m['total_s']:.0f}% |")
        md.append("")
        fig, ax = plt.subplots(figsize=(5, 3.4))
        xs = list(range(len(gran)))
        ax.bar(xs, [g[3] for g in gran], color=BLUE, width=0.55)
        ax.axhline(maxp, color=GRAY, ls="--", lw=1.2)
        for x, g in zip(xs, gran):
            ax.text(x, g[3] + 0.05, f"{g[3]:.2f}x", ha="center", fontsize=9)
        ax.set_xticks(xs); ax.set_xticklabels([f"work={g[0]}\n{1000 * g[1]['comp_s_avg'] / frames:.1f} ms/frame" for g in gran])
        ax.set_ylabel(f"Speedup at P = {maxp}"); ax.set_ylim(0, maxp * 1.15)
        ax.set_title(f"Speedup at P = {maxp} vs compute per frame")
        note(fig, cap.replace(f"work={work0}, ", "") + f" Dashed = ideal ({maxp}x).")
        fig.savefig(os.path.join(outdir, "fig_mpi_granularity.png")); plt.close(fig)

    ch = sorted((k[2], v) for k, v in agg.items() if k[0] == maxp and k[1] == 1 and k[3] == work0)
    if len(ch) > 1:
        md += [f"## V4 MPI: chunk size (frames per rank per round) at P = {maxp}", "",
               "| chunk | MB per Scatterv | FPS | Latency ms | Comm + wait % |", "|---:|---:|---:|---:|---:|"]
        for c, v in ch:
            md.append(f"| {c} | {c * maxp * FRAME_BYTES / 1e6:.2f} | {v['fps']:.1f} | {v['latency_ms']:.1f} | "
                      f"{100 * v['comm_s_avg'] / v['total_s']:.0f}% |")
        md.append("")

    hy = sorted((k[0], k[1], v) for k, v in agg.items() if k[2] == 4 and k[3] == work0 and k[0] * k[1] == maxp)
    if len(hy) > 1 and base:
        md += [f"## V4 hybrid: MPI processes x OpenMP threads = {maxp}", "",
               "| Processes x threads | FPS | Speedup vs 1x1 | Latency ms |", "|---|---:|---:|---:|"]
        for p, t, v in sorted(hy, key=lambda x: -x[0]):
            md.append(f"| {p} x {t} | {v['fps']:.1f} | {v['fps'] / base['fps']:.2f}x | {v['latency_ms']:.1f} |")
        md.append("")
    return md, ok


# ---- markdown report table --------------------------------------------------
def write_markdown(scal, qres, ores=None, vscal=None, vores=None, extra=None):
    lines = []
    lines += md_scaling(scal, "Scaling with inference workers")
    lines += md_qcap(qres)
    lines += md_omp(ores, "V2")
    lines += md_scaling(vscal, "Real video: scaling with inference workers")
    lines += md_omp(vores, "Real video")
    lines += extra or []
    with open("results_table.md", "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


def md_scaling(scal, title):
    lines = []
    if scal:
        table, cap = scal
        lines += [f"## {title}", "", cap, "",
                  "| Config | FPS | Speedup | Efficiency | Karp-Flatt e | Latency ms | "
                  "Inference ms/frame | Pipeline bound FPS (bottleneck) |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for t in table:
            eff = "-" if t["eff"] is None else f"{t['eff'] * 100:.0f}%"
            kf = "-" if t["kf"] is None else f"{t['kf'] * 100:.1f}%"
            lines.append(f"| {t['config']} | {t['fps']:.1f} | {t['speedup']:.2f}x | {eff} | {kf} | "
                         f"{t['lat']:.1f} | {t['inf']:.2f} | {t['bound']:.0f} ({t['bottleneck']}) |")
        lines.append("")
    return lines


def md_qcap(qres):
    lines = []
    if qres:
        rows, cap, workers = qres
        lines += ["## Queue capacity", "", cap, "",
                  "| qcap | FPS (min-max) | Latency ms (min-max) | Frames in flight (Little's law) |",
                  "|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['qcap']} | {r['fps']:.1f} ({r['fps_min']:.0f}-{r['fps_max']:.0f}) | "
                         f"{r['lat']:.1f} ({r['lat_min']:.1f}-{r['lat_max']:.1f}) | {r['inflight']:.1f} |")
        lines.append("")
    return lines


def md_omp(ores, label):
    lines = []
    if ores:
        dp_rows, hy_rows, cap = ores
        lines += [f"## {label}: OpenMP data parallelism (serial frame loop, T threads inside each stage)", "",
                  cap, "",
                  "| OpenMP threads | FPS | Speedup | Efficiency | Karp-Flatt e | Latency ms | Inference ms/frame |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        for r in dp_rows:
            kf = "-" if r["kf"] is None else f"{r['kf'] * 100:.1f}%"
            lines.append(f"| {r['t']} | {r['fps']:.1f} | {r['S']:.2f}x | {r['E'] * 100:.0f}% | {kf} | "
                         f"{r['lat']:.2f} | {r['inf']:.2f} |")
        lines += ["", f"## {label}: hybrid Pthreads pipeline x OpenMP", "",
                  "| Workers x OpenMP threads | Compute threads | FPS (min-max) | Speedup | Latency ms | "
                  "Inference ms/frame |", "|---|---:|---:|---:|---:|---:|"]
        for h in hy_rows:
            a = h["agg"]
            lines.append(f"| {h['w']} x {h['t']} | {h['threads']} | {h['fps']:.1f} "
                         f"({a['fps_min']:.0f}-{a['fps_max']:.0f}) | {h['S']:.2f}x | {h['lat']:.1f} | "
                         f"{h['inf']:.2f} |")
        lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scaling", default="results.csv")
    ap.add_argument("--qcap", default="results_qcap.csv")
    ap.add_argument("--omp", default="results_omp.csv")
    ap.add_argument("--video", default="results_video.csv")
    ap.add_argument("--cuda", default="results_cuda.csv")
    ap.add_argument("--infer", default="results_infer.csv")
    ap.add_argument("--mpi", default="results_mpi.csv")
    ap.add_argument("--out", default="plots")
    ap.add_argument("--hw", default="", help='hardware note for plot captions, e.g. "i5-8265U, 4C/8T"')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ok, scal, qres, ores, vscal, vores = True, None, None, None, None, None
    print("Correctness (output checksums):")
    if os.path.exists(a.scaling):
        rows = load(a.scaling)
        ok &= check_checksums(rows, a.scaling)
        scal = scaling(aggregate(rows), a.out, a.hw, inp=first_input(rows))
    else:
        print(f"  {a.scaling} not found; skipping scaling experiment")
    if os.path.exists(a.qcap):
        rows = load(a.qcap)
        ok &= check_checksums(rows, a.qcap)
        qres = qcap_exp(aggregate(rows), a.out, a.hw)
    else:
        print(f"  {a.qcap} not found; skipping queue-capacity experiment")
    if os.path.exists(a.omp):
        rows = load(a.omp)
        ok &= check_checksums(rows, a.omp)
        ores = omp_exp(aggregate(rows), a.out, a.hw, inp=first_input(rows))
    else:
        print(f"  {a.omp} not found; skipping OpenMP experiment")
    if os.path.exists(a.video):
        rows = load(a.video)
        ok &= check_checksums(rows, a.video)
        ag = aggregate(rows)
        vscal = scaling(ag, a.out, a.hw, prefix="video_", inp=first_input(rows))
        vores = omp_exp(ag, a.out, a.hw, prefix="video_", inp=first_input(rows))
    else:
        print(f"  {a.video} not found; skipping real-video experiment")
    extra = []
    if os.path.exists(a.cuda):
        extra += cuda_exp(a.cuda, a.out, a.hw)
    if os.path.exists(a.infer):
        extra += infer_exp(a.infer, a.out, a.hw)
    if os.path.exists(a.mpi):
        md, mok = mpi_exp(a.mpi, a.out, "")
        extra += md; ok &= mok
    print()
    write_markdown(scal, qres, ores, vscal, vores, extra)
    print(f"\nwrote {a.out}/*.png, summary_*.csv, results_table.md")
    if not ok:
        print("WARNING: checksum mismatch - a parallel version produced different output!")
        sys.exit(1)


if __name__ == "__main__":
    main()
