#!/usr/bin/env python3
"""Make the report plots from the CSVs written by bench.py / ecolor / flux_bench.

  python3 scripts/plot.py --results results --outdir results/plots

Per graph:
  speedup_<graph>.png      speedup over sequential Misra-Gries + self-speedup
Across graphs:
  colors.png               colors / (Δ+1) for every algorithm
  rounds.png               repair rounds vs Δ: vertex vs (vertex,color) reservations
  parallelism.png          attempts per round (available parallelism)
  residue.png              fraction of edges the hybrid must repair vs Δ
  lengths.png              fan and alternating-path length distributions
  perf.png                 cache misses / instructions per edge (if --perf was used)
  flux.png                 solver time per step vs #colors (if flux.csv exists)
A summary table (best time per graph/algorithm) is written to summary.csv.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--outdir", default=None)
args = ap.parse_args()
R = args.results
out = args.outdir or os.path.join(R, "plots")
os.makedirs(out, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=150)
    plt.close(fig)


df = pd.read_csv(os.path.join(R, "results.csv"))
bad = df[df.valid != 1]
if len(bad):
    print("WARNING: invalid colorings in results:\n", bad[["graph", "algo", "threads"]])
df = df[df.valid == 1]
num = ["time_s", "colors", "rounds", "attempts", "stripped", "m", "delta", "cycles",
       "instructions", "cache_misses", "l1d_misses", "peak_rss_mb"]
med = df.groupby(["graph", "algo", "threads"], as_index=False)[
    [c for c in num if c in df.columns]].median()
graphs = sorted(med.graph.unique())
seqs = [a for a in ["seq-mg", "seq-mg-rand", "seq-greedy", "boost-mg"] if a in set(med.algo)]
pars = [a for a in med.algo.unique() if a not in seqs]
cmap = plt.get_cmap("tab20")
color_of = {a: cmap(i % 20) for i, a in enumerate(sorted(med.algo.unique()))}

# ---- speedup / self-speedup per graph
for g in graphs:
    d = med[med.graph == g]
    seq = d[d.algo == "seq-mg"].time_s
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a in pars:
        da = d[d.algo == a].sort_values("threads")
        if len(da) < 2:
            continue
        if len(seq):
            ax[0].plot(da.threads, seq.iloc[0] / da.time_s, marker="o", ms=3, label=a, color=color_of[a])
        t1 = da[da.threads == da.threads.min()].time_s.iloc[0]
        ax[1].plot(da.threads, t1 / da.time_s, marker="o", ms=3, label=a, color=color_of[a])
    mx = d.threads.max()
    ax[1].plot([1, mx], [1, mx], "k:", lw=0.8)
    ax[0].axhline(1, color="k", lw=0.8, ls=":")
    for x, title in zip(ax, ["speedup over sequential Misra–Gries", "self-speedup T(1)/T(p)"]):
        x.set_xscale("log", base=2)
        x.set_yscale("log", base=2)
        x.set_xlabel("threads")
        x.set_title(title)
        x.grid(alpha=0.3)
    ax[0].legend(fontsize=6, ncol=2)
    d0 = d.iloc[0]
    fig.suptitle(f"{g}  (m={int(d0.m):,}, Δ={int(d0.delta)})")
    save(fig, f"speedup_{g}.png")

# "top" = each parallel algorithm at its max thread count + sequential at 1 thread
top = med[med.threads == med.groupby(["graph", "algo"]).threads.transform("max")]

# ---- summary table
summ = top.pivot_table(index="graph", columns="algo", values="time_s")
summ.to_csv(os.path.join(out, "summary.csv"))

# ---- medians with 95% bootstrap confidence intervals for every configuration
rng = np.random.default_rng(0)
rows = []
for (g, a, t), d in df.groupby(["graph", "algo", "threads"]):
    x = d.time_s.to_numpy()
    if len(x) >= 2:
        b = np.median(rng.choice(x, size=(2000, len(x)), replace=True), axis=1)
        lo, hi = np.percentile(b, [2.5, 97.5])
    else:
        lo = hi = x[0]
    rows.append(dict(graph=g, algo=a, threads=t, reps=len(x), median_s=np.median(x),
                     ci_lo_s=lo, ci_hi_s=hi, rel_ci=(hi - lo) / max(np.median(x), 1e-12)))
pd.DataFrame(rows).to_csv(os.path.join(out, "summary_ci.csv"), index=False)

# ---- colors
algs = seqs + [a for a in pars if "-loc" not in a]
fig, ax = plt.subplots(figsize=(max(7, 1.8 * len(graphs)), 4.5))
w = 0.85 / max(1, len(algs))
for i, a in enumerate(algs):
    ys = []
    for g in graphs:
        r = top[(top.graph == g) & (top.algo == a)]
        ys.append(r.colors.iloc[0] / (r.delta.iloc[0] + 1) if len(r) else np.nan)
    ax.bar([j + i * w for j in range(len(graphs))], ys, w, label=a, color=color_of[a])
ax.axhline(1, color="k", ls="--", lw=0.8)
ax.set_xticks([j + 0.42 for j in range(len(graphs))])
ax.set_xticklabels(graphs, rotation=20, fontsize=8)
ax.set_ylabel("colors / (Δ+1)")
ax.set_title("colors used (dashed = Δ+1; greedy family may exceed it)")
ax.legend(fontsize=6, ncol=3)
save(fig, "colors.png")

# ---- rounds and parallelism: vertex vs color grain
pairs = [("par-rand", "par-rand-fg"), ("par-det", "par-det-fg"), ("hybrid-rand", "hybrid-rand-fg")]
for metric, fname, ylab in [("rounds", "rounds.png", "repair rounds"),
                            ("par", "parallelism.png", "attempts per round")]:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for a in [x for p in pairs for x in p]:
        r = top[(top.algo == a) & (top.rounds > 0)].sort_values("delta")
        if not len(r):
            continue
        y = r.rounds if metric == "rounds" else r.attempts / r.rounds
        ax.plot(r.delta, y, marker="o" if a.endswith("-fg") else "s",
                ls="-" if a.endswith("-fg") else "--", label=a, color=color_of[a])
    if metric == "rounds":
        dd = np.array(sorted(top.delta.unique()))
        if len(dd):
            ax.plot(dd, dd, "k:", lw=0.8, label="Δ")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Δ")
    ax.set_ylabel(ylab)
    ax.set_title(f"{ylab}: vertex (dashed) vs (vertex,color) reservations (solid)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    save(fig, fname)

# ---- hybrid residue
fig, ax = plt.subplots(figsize=(6, 4))
for a in [a for a in pars if a.startswith("hybrid")]:
    r = top[top.algo == a].sort_values("delta")
    if len(r):
        ax.plot(r.delta, r.stripped / r.m, marker="o", label=a, color=color_of[a])
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Δ")
ax.set_ylabel("edges repaired / m")
ax.set_title("residue after greedy that must be repaired")
ax.grid(alpha=0.3)
ax.legend(fontsize=7)
save(fig, "residue.png")

# ---- fan / path length distributions
hp = os.path.join(R, "hist.csv")
if os.path.exists(hp):
    h = pd.read_csv(hp)
    h = h[h.algo.isin(["seq-mg", "par-rand-fg", "hybrid-rand-fg"])]
    h = h.groupby(["graph", "algo", "kind", "bucket_lo"], as_index=False)["count"].max()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, kind in enumerate(["fan", "path"]):
        for (g, a), d in h[h.kind == kind].groupby(["graph", "algo"]):
            d = d.sort_values("bucket_lo")
            ax[i].plot(d.bucket_lo + 0.5, d["count"] / d["count"].sum(), marker=".", label=f"{g}/{a}")
        ax[i].set_xscale("symlog")
        ax[i].set_yscale("log")
        ax[i].set_xlabel(f"{kind} length (log2 buckets)")
        ax[i].set_ylabel("fraction of steps")
        ax[i].set_title(f"{kind} length distribution")
        ax[i].grid(alpha=0.3)
    ax[0].legend(fontsize=5)
    save(fig, "lengths.png")

# ---- hardware counters
if "cache_misses" in top.columns and (top.cache_misses > 0).any():
    p = top[(top.cache_misses > 0)].copy()
    p["miss_per_edge"] = p.cache_misses / p.m
    p["instr_per_edge"] = p.instructions / p.m
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for i, col in enumerate(["miss_per_edge", "instr_per_edge"]):
        pv = p.pivot_table(index="graph", columns="algo", values=col)
        pv.plot.bar(ax=ax[i], legend=(i == 0), fontsize=7)
        ax[i].set_title(col.replace("_", " "))
        ax[i].set_yscale("log")
    ax[0].legend(fontsize=5, ncol=2)
    save(fig, "perf.png")

# ---- CFD application
fp = os.path.join(R, "flux.csv")
if os.path.exists(fp):
    f = pd.read_csv(fp)
    f = f[f.kernel == "colored"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for (g, t), d in f.groupby(["graph", "threads"]):
        d = d.sort_values("colors")
        ax.plot(d.colors, d.step_s * 1e3, marker="o", ls="none", label=f"{g}, {t} thr")
        for _, r in d.iterrows():
            ax.annotate(r.coloring, (r.colors, r.step_s * 1e3), fontsize=5)
    ax.set_xlabel("colors")
    ax.set_ylabel("ms per solver step")
    ax.set_title("face-flux solver: time per step vs number of colors")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6)
    save(fig, "flux.png")

print("plots written to", out)
