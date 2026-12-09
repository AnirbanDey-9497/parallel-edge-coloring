#!/usr/bin/env python3
"""Plots for the follow-up experiments (run by scripts/zaratan_extra.sbatch).

  python3 scripts/plot_extra.py --sweep results_sweep --ablation results_ablation \\
      --numa results_numa --base results --outdir results_extra_plots

  sweep_rounds.png    rounds vs Δ (controlled-Δ families), vertex vs (vertex,color)
                      reservations, random vs smallest-free colors, with Δ and Δ²
  sweep_time.png      time vs Δ for the same runs
  ablation.png        time and rounds of each ablation, per graph
  numa.png            median time with and without numactl --interleave=all
  dynamic.png         batch-dynamic speedup over recoloring vs batch size
  gpu.png             GPU time per solver step: colored (by coloring) vs atomic
  hard_paths.png      avg / max alternating-path length on hard inputs
  gpu_dofs.png        colored vs atomic as work per face grows (crossover)
  gpu_kernels.png     all face-loop strategies vs atomic, per device (v3 runs)
  cpu_flux.png        CPU face-loop strategies vs atomic, per thread count
  *_repro.csv         which strategies gave bit-identical results across runs
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--sweep", default="results_sweep")
ap.add_argument("--ablation", default="results_ablation")
ap.add_argument("--numa", default="results_numa")
ap.add_argument("--base", default="results")
ap.add_argument("--dyn", default="results_dyn")
ap.add_argument("--gpu", default="results_gpu")
ap.add_argument("--hard", default="results_hard")
ap.add_argument("--cpuflux", default="results_cpu_flux")
ap.add_argument("--outdir", default="results_extra_plots")
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)


def load(d):
    p = os.path.join(d, "results.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    bad = df[df.valid != 1]
    if len(bad):
        print(f"WARNING {d}: invalid runs\n", bad[["graph", "algo", "threads"]])
    return df[df.valid == 1]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, name), dpi=150)
    plt.close(fig)
    print("wrote", name)


STYLE = {
    "par-rand": dict(ls="--", marker="s", label="vertex reservations"),
    "par-rand-fg": dict(ls="-", marker="o", label="(vertex,color), random colors"),
    "par-rand-fg-sf": dict(ls=":", marker="^", label="(vertex,color), smallest-free colors"),
    "par-rand-fg-up": dict(ls="-", marker="*", label="(vertex,color), uniform random colors"),
    "hybrid-rand-fg-up": dict(ls="-", marker="P", label="hybrid, (vertex,color), uniform"),
    "hybrid-rand": dict(ls="--", marker="x", label="hybrid, vertex"),
    "hybrid-rand-fg": dict(ls="-", marker="D", label="hybrid, (vertex,color)"),
}

# ---------------- Δ sweep
sw = load(args.sweep)
if sw is not None:
    sw["family"] = np.where(sw.graph.str.startswith("hubs"), "hub graphs (fixed background)",
                            "near-regular graphs")
    med = sw.groupby(["family", "graph", "algo", "threads"], as_index=False)[
        ["time_s", "rounds", "delta"]].median()
    for metric, fname, ylab in [("rounds", "sweep_rounds.png", "repair rounds"),
                                ("time_s", "sweep_time.png", "time (s)")]:
        fams = sorted(med.family.unique())
        fig, axes = plt.subplots(1, len(fams), figsize=(6 * len(fams), 4.5), squeeze=False)
        for ax, fam in zip(axes[0], fams):
            d = med[med.family == fam]
            t = d.threads.max()
            d = d[d.threads == t]
            for a, st in STYLE.items():
                r = d[d.algo == a].sort_values("delta")
                if len(r):
                    ax.plot(r.delta, r[metric], **st)
            if metric == "rounds":
                dd = np.array(sorted(d.delta.unique()), dtype=float)
                if len(dd):
                    ax.plot(dd, dd, "k-", lw=0.6, alpha=0.5, label="Δ")
                    ax.plot(dd, dd ** 2, "k--", lw=0.6, alpha=0.5, label="Δ² (FM bound shape)")
                    pred = np.log(dd) / np.log(1 / (1 - 1 / np.e))
                    ax.plot(dd, pred, "g-.", lw=1.0, label="idealized prediction: ln Δ / ln(e/(e-1))")
                    ax.set_ylim(1, max(d[metric].max(), dd.max()) * 10)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Δ")
            ax.set_ylabel(ylab)
            ax.set_title(f"{fam}, {t} threads")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        save(fig, fname)

# ---------------- ablations
ab = load(args.ablation)
if ab is not None:
    t = ab.threads.max()
    d = ab[ab.threads == t].groupby(["graph", "algo"], as_index=False)[["time_s", "rounds"]].median()
    graphs = sorted(d.graph.unique())
    algos = sorted(d.algo.unique(), key=lambda a: (not a.startswith("par-rand-fg"), a))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    w = 0.85 / max(1, len(algos))
    for ax, metric in zip(axes, ["time_s", "rounds"]):
        for i, a in enumerate(algos):
            ys = [d[(d.graph == g) & (d.algo == a)][metric].median() for g in graphs]
            ax.bar([j + i * w for j in range(len(graphs))], ys, w, label=a)
        ax.set_xticks([j + 0.42 for j in range(len(graphs))])
        ax.set_xticklabels(graphs, rotation=15, fontsize=7)
        ax.set_yscale("log")
        ax.set_title(f"{metric} at {t} threads")
    axes[0].legend(fontsize=6)
    save(fig, "ablation.png")
    d.pivot_table(index="graph", columns="algo", values="time_s").to_csv(
        os.path.join(args.outdir, "ablation_time.csv"))
    d.pivot_table(index="graph", columns="algo", values="rounds").to_csv(
        os.path.join(args.outdir, "ablation_rounds.csv"))

# ---------------- NUMA
nu, base = load(args.numa), load(args.base)
if nu is not None and base is not None:
    t = nu.threads.max()
    a = nu[nu.threads == t].groupby(["graph", "algo"]).time_s.median().rename("interleave")
    b = base[base.threads == t].groupby(["graph", "algo"]).time_s.median().rename("default")
    j = pd.concat([a, b], axis=1).dropna()
    if len(j):
        j["ratio"] = j["default"] / j["interleave"]
        j.to_csv(os.path.join(args.outdir, "numa.csv"))
        fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(j)), 4))
        ax.bar(range(len(j)), j.ratio)
        ax.axhline(1, color="k", lw=0.8)
        ax.set_xticks(range(len(j)))
        ax.set_xticklabels([f"{g}\n{al}" for g, al in j.index], rotation=60, fontsize=5)
        ax.set_ylabel("default time / interleaved time")
        ax.set_title(f"effect of numactl --interleave=all at {t} threads (>1 = interleave faster)")
        save(fig, "numa.png")

# ---------------- batch-dynamic
dp = os.path.join(args.dyn, "dyn.csv")
if os.path.exists(dp):
    dy = pd.read_csv(dp)
    if (dy.valid != 1).any():
        print("WARNING: invalid dynamic updates:\n", dy[dy.valid != 1])
    dy = dy[dy.valid == 1]
    t = dy.threads.max()
    d = dy[dy.threads == t].groupby(["graph", "batch"], as_index=False)[
        ["speedup_repair_only", "speedup_local", "speedup_with_build"]].median()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (g, x) in enumerate(d.groupby("graph")):
        c = plt.get_cmap("tab10")(i)
        ax.plot(x.batch, x.speedup_repair_only, "-o", color=c, label=f"{g}: repair only")
        ax.plot(x.batch, x.speedup_with_build, "--s", color=c, ms=3, label=f"{g}: incl. rebuild")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("batch size (edges inserted + deleted)")
    ax.set_ylabel("speedup over recoloring from scratch")
    ax.set_title(f"batch-dynamic updates, {t} threads")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6)
    save(fig, "dynamic.png")

# ---------------- GPU
gp = os.path.join(args.gpu, "flux_gpu.csv")
if os.path.exists(gp):
    gu = pd.read_csv(gp)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, ((g, dev), x) in enumerate(gu.groupby(["graph", "device"])):
        c = plt.get_cmap("tab10")(i)
        col = x[x.kernel == "gpu-colored"].sort_values("colors")
        ax.plot(col.colors, col.step_ms, "o", color=c, label=f"{g} ({dev})")
        for _, r in col.iterrows():
            ax.annotate(r.coloring, (r.colors, r.step_ms), fontsize=5)
        at = x[x.kernel == "gpu-atomic"].step_ms
        if len(at):
            ax.axhline(at.iloc[0], color=c, ls="--", lw=0.8)
    ax.set_xlabel("colors (= kernel launches per step)")
    ax.set_ylabel("ms per solver step")
    ax.set_title("GPU face loop: colored (points) vs atomic (dashed)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6)
    save(fig, "gpu.png")

# ---------------- hard inputs: path lengths
hd = load(args.hard)
if hd is not None and "max_path" in hd.columns:
    t = hd.threads.max()
    h = hd[(hd.algo.isin(["seq-mg", "seq-mg-rand", "par-rand-fg", "par-rand-fg-sf"])) &
           ((hd.threads == t) | hd.algo.str.startswith("seq"))]
    h = h.groupby(["graph", "algo"], as_index=False)[["avg_path", "max_path"]].median()
    graphs = sorted(h.graph.unique())
    algs = sorted(h.algo.unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    w = 0.85 / max(1, len(algs))
    for ax, metric in zip(axes, ["avg_path", "max_path"]):
        for i, a in enumerate(algs):
            ys = [h[(h.graph == g) & (h.algo == a)][metric].median() for g in graphs]
            ax.bar([j + i * w for j in range(len(graphs))], ys, w, label=a)
        ax.set_xticks([j + 0.42 for j in range(len(graphs))])
        ax.set_xticklabels(graphs, rotation=25, fontsize=6)
        ax.set_yscale("symlog")
        ax.set_title(metric.replace("_", " ") + " (edges flipped per step)")
    axes[0].legend(fontsize=6)
    save(fig, "hard_paths.png")

# ---------------- GPU: work per face sweep (crossover of colored vs atomic)
gd = os.path.join(args.gpu, "flux_gpu_dofs.csv")
if os.path.exists(gd):
    g = pd.read_csv(gd)
    col = g[g.kernel == "gpu-colored"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    # left: best colored schedule vs atomic, per mesh and device
    best = col.groupby(["graph", "device", "dofs"], as_index=False).speedup_vs_atomic.max()
    for (gr, dev), x in best.groupby(["graph", "device"]):
        x = x.sort_values("dofs")
        axes[0].plot(x.dofs, x.speedup_vs_atomic, "-o", label=f"{gr} ({dev})")
    axes[0].axhline(1, color="k", lw=0.8)
    axes[0].set_xlabel("values per cell (5 = finite volume, more = higher-order DG)")
    axes[0].set_ylabel("atomic time / best colored time  (>1: coloring wins)")
    axes[0].set_title("where does coloring overtake atomics?")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=6)
    # right: per coloring on the largest mesh, first device
    big = col[col.m == col.m.max()]
    dev0 = big.device.iloc[0] if len(big) else ""
    for a, x in big[big.device == dev0].groupby("coloring"):
        x = x.sort_values("dofs")
        k = int(x.colors.iloc[0])
        axes[1].plot(x.dofs, x.speedup_vs_atomic, "-o", label=f"{a} ({k} colors)")
    axes[1].axhline(1, color="k", lw=0.8)
    axes[1].set_xlabel("values per cell")
    axes[1].set_ylabel("atomic time / colored time")
    axes[1].set_title(f"by coloring, largest mesh ({dev0})")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=6)
    save(fig, "gpu_dofs.png")
    best.pivot_table(index=["graph", "dofs"], columns="device", values="speedup_vs_atomic").to_csv(
        os.path.join(args.outdir, "gpu_dofs.csv"))

# ---------------- GPU v3: all strategies, reproducibility
g3 = os.path.join(args.gpu, "flux_gpu_v3.csv")
if os.path.exists(g3):
    g = pd.read_csv(g3)
    g = g[(g.skipped == 0) & (g.kernel != "cpu-serial")]
    g["strategy"] = np.where(g.kernel == "gpu-colored", "colored (best)", g.kernel.str.replace("gpu-", ""))
    best = g.groupby(["graph", "m", "device", "dofs", "strategy"], as_index=False).speedup_vs_atomic.max()
    big = best[best.m == best.m.max()]
    devs = sorted(big.device.unique())
    fig, axes = plt.subplots(1, len(devs), figsize=(6.5 * len(devs), 4.5), squeeze=False)
    for ax, dev in zip(axes[0], devs):
        for st, x in big[big.device == dev].groupby("strategy"):
            x = x.sort_values("dofs")
            ax.plot(x.dofs, x.speedup_vs_atomic, "-o", label=st)
        ax.axhline(1, color="k", lw=0.8)
        ax.set_xlabel("values per cell")
        ax.set_ylabel("atomic time / strategy time  (>1: faster than atomic)")
        ax.set_title(f"{dev}, {big.graph.iloc[0]}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    save(fig, "gpu_kernels.png")
    rep = g.groupby(["device", "kernel"]).bitwise_repro.mean().unstack(0)
    rep.to_csv(os.path.join(args.outdir, "gpu_repro.csv"))
    print("GPU reproducibility (fraction of configs bit-identical across runs):\n", rep)

# ---------------- CPU face loop strategies
cp = os.path.join(args.cpuflux, "flux.csv")
if os.path.exists(cp):
    c = pd.read_csv(cp)
    if "bitwise_repro" in c.columns:
        c = c[c.kernel != "serial"].copy()
        c["strategy"] = np.where(c.kernel == "colored", "colored/" + c.coloring, c.kernel)
        big = c[c.m == c.m.max()]
        pv = big.pivot_table(index="strategy", columns="threads", values="speedup_vs_atomic")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        pv.plot.bar(ax=ax)
        ax.axhline(1, color="k", lw=0.8)
        ax.set_ylabel("atomic time / strategy time")
        ax.set_title(f"CPU face loop, {big.graph.iloc[0]}  (>1: faster than atomic)")
        ax.tick_params(axis="x", labelrotation=25, labelsize=7)
        save(fig, "cpu_flux.png")
        c.groupby(["threads", "strategy"]).bitwise_repro.mean().unstack(0).to_csv(
            os.path.join(args.outdir, "cpu_repro.csv"))
