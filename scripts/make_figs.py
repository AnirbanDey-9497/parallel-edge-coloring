"""Paper figures for the parallel Delta+1 edge coloring project.
Usage: python3 make_figs.py <results_dir> <out_dir>
"""
import sys, os
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
GREY, GREY_L, INK, INK2 = "#8c8c8c", "#c8c8c8", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight",
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left"})

def load(p):
    d = pd.read_csv(os.path.join(R, p)); return d[d.valid == 1] if "valid" in d else d

def short(g): return g.replace(".bin", "").replace("x120x120", "").replace("_16", "")

def save(fig, name):
    for ext in ("png", "pdf"): fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)

# ---------- Fig: strong scaling of hybrid ----------
allr = pd.concat([load(f"results_{x}/results.csv") for x in ["full_run", "up_main", "new", "big"]])
h = allr[allr.algo == "hybrid-rand-fg-up"].groupby(["graph", "threads"]).time_s.median().unstack()
fig, ax = plt.subplots(figsize=(4.2, 3.2))
th = np.array([1, 2, 4, 8, 16, 32, 64, 128])
ax.plot(th, th, color=GREY_L, lw=1, ls="--"); ax.text(40, 52, "ideal", color=INK2, fontsize=8)
series = [("uk-2002.bin", BLUE), ("delaunay_n24.bin", ORANGE), ("soc-LiveJournal1.bin", AQUA), ("wing_fine.bin", VIOLET)]
for g, c in series:
    t = h.loc[g].dropna(); s = t.loc[1] / t
    ax.plot(s.index, s.values, color=c, lw=2, marker="o", ms=4)
    ax.lines[-1].set_label(f"{short(g)} ({s.iloc[-1]:.0f}×)")
ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
ax.set_xticks(th); ax.set_xticklabels(th); ax.set_yticks([1, 2, 4, 8, 16, 32, 64]); ax.set_yticklabels([1, 2, 4, 8, 16, 32, 64])
ax.set_xlabel("Threads"); ax.set_ylabel("Self-speedup of hybrid")
ax.set_title("Hybrid scales 22–32× on 128 cores")
ax.set_xlim(1, 160); ax.legend(frameon=False, fontsize=8, loc="upper left")
save(fig, "fig_scaling")

# ---------- Fig: ablation (rounds and time) ----------
a = load("results_ablation/results.csv"); a = a[a.threads == 128]
variants = [("par-rand", "Vertex grain", GREY_L), ("par-rand-fg-sf", "(v,c) + smallest free", GREY),
            ("par-rand-fg", "(v,c) + offset pick", "#84b9f3"), ("par-rand-fg-up", "(v,c) + uniform pick", BLUE),
            ("par-rand-fg-up-fixedP", "(v,c) + uniform, fixed batch", ORANGE)]
graphs = ["rmat22_16", "com-youtube.bin", "soc-LiveJournal1.bin", "hubs2000000_8_D16384_K8", "reg500000_D64", "tet120x120x120"]
names = ["rmat22", "youtube", "LiveJournal", "hubs Δ=16k", "reg Δ=64", "tet120"]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
y = np.arange(len(graphs)); bh = 0.16
for k, (alg, lab, c) in enumerate(variants):
    rr = a[a.algo == alg].groupby("graph")[["rounds", "time_s"]].median().reindex(graphs)
    off = (k - 2) * bh
    axes[0].barh(y + off, rr.rounds, height=bh * 0.9, color=c, label=lab)
    axes[1].barh(y + off, rr.time_s, height=bh * 0.9, color=c)
for ax, t, xl in [(axes[0], "Repair rounds", "Rounds (log)"), (axes[1], "Time at 128 threads", "Seconds (log)")]:
    ax.set_xscale("log"); ax.set_title(t); ax.set_xlabel(xl); ax.grid(axis="x", color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
axes[0].set_yticks(y); axes[0].set_yticklabels(names); axes[0].invert_yaxis()
fig.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.26), fontsize=8)
fig.suptitle("(Vertex,color) grain cuts rounds from ≈Δ to tens; a fixed batch helps skewed graphs", x=0.02, ha="left", fontsize=10, weight="bold", y=1.03)
save(fig, "fig_ablation")

# ---------- Fig: dynamic ----------
d = load("results_dyn/dyn.csv")
g = d.groupby(["graph", "batch"])[["speedup_repair_only", "speedup_with_build"]].median().reset_index()
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharex=True)
for (gr, c) in [("rmat22_16", BLUE), ("soc-LiveJournal1.bin", ORANGE), ("tet120x120x120", AQUA), ("com-youtube.bin", VIOLET)]:
    s = g[g.graph == gr]
    for ax, col in [(axes[0], "speedup_repair_only"), (axes[1], "speedup_with_build")]:
        ax.plot(s.batch, s[col], color=c, lw=2, marker="o", ms=4)
        ax.lines[-1].set_label(short(gr))
for ax, t in [(axes[0], "Repair only vs static recolor"), (axes[1], "Including graph rebuild")]:
    ax.set_xscale("log"); ax.set_yscale("log"); ax.axhline(1, color=GREY, lw=1); ax.set_title(t)
    ax.set_xlabel("Batch size (insertions + deletions each)"); ax.set_xlim(60, 2e6)
axes[0].set_ylabel("Speedup over recoloring from scratch")
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
from matplotlib.ticker import FixedLocator, NullLocator
axes[1].yaxis.set_major_locator(FixedLocator([1, 2, 3, 4, 5])); axes[1].yaxis.set_minor_locator(NullLocator()); axes[1].set_yticklabels(["1", "2", "3", "4", "5"])
fig.suptitle("Batch updates: repair alone is up to 380× faster; graph rebuild caps the end-to-end gain at 1–5×", x=0.02, ha="left", fontsize=10, weight="bold", y=1.04)
save(fig, "fig_dynamic")

# ---------- Fig: flux kernels CPU + GPU ----------
c = load("results_cpu_flux/flux.csv"); c = c[c.threads == c.threads.max()]
gpu = pd.read_csv(os.path.join(R, "results_gpu/flux_gpu_v3.csv"))
gpu = gpu[(gpu.graph == "wing_fine.bin") & (gpu.skipped == 0)]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [1, 1.3]})
meshes = ["tet80x80x80", "tet120x120x120", "wing_coarse.bin", "wing_medium.bin", "wing_fine.bin"]
x = np.arange(len(meshes)); bw = 0.26
for k, (kern, col, lab, cc) in enumerate([("gather", "-", "Gather (owner computes)", BLUE),
                                           ("colored", "hybrid-rand-fg-up", "Colored (Δ+1 coloring)", GREY),
                                           ("atomic-shuffled", "-", "Atomic, shuffled edges", GREY_L)]):
    v = c[(c.kernel == kern) & (c.coloring == col)].groupby("graph").speedup_vs_atomic.median().reindex(meshes)
    axes[0].bar(x + (k - 1) * bw, v, width=bw * 0.92, color=cc, label=lab)
axes[0].axhline(1, color=INK2, lw=1); axes[0].set_ylim(0, 2.45)
axes[0].set_xticks(x); axes[0].set_xticklabels([short(m).replace("x80x80", "") for m in meshes], rotation=30, ha="right")
axes[0].set_ylabel("Speedup over atomic kernel (atomic = 1)"); axes[0].set_title("CPU, 128 threads (Rusanov flux)")
axes[0].legend(frameon=False, fontsize=7, loc="upper left", ncol=1, bbox_to_anchor=(0, 1.02))
for kern, col, lab, cc in [("gpu-gather-recompute", "-", "Gather, recompute", BLUE), ("gpu-colored", "hybrid-rand-fg", "Colored", GREY),
                            ("gpu-gather-buffer", "-", "Gather, buffer", GREY_L), ("gpu-atomic-shuffled", "-", "Atomic, shuffled", "#b0b0b0")]:
    v = gpu[(gpu.kernel == kern) & (gpu.coloring == col)].groupby("dofs").speedup_vs_atomic.median()
    axes[1].plot(v.index, v.values, color=cc, lw=2.2 if cc == BLUE else 1.6, marker="o", ms=3.5)
    axes[1].annotate(lab, (v.index[-1], v.values[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
axes[1].axhline(1, color=INK2, lw=1); axes[1].text(21, 1.04, "atomic = 1", fontsize=7, color=INK2)
axes[1].set_xlabel("Values per cell (DG basis size)"); axes[1].set_title("H100, wing_fine (80M faces)")
axes[1].set_xlim(3, 68)
fig.suptitle("Coloring never beats atomics; owner-computes gather wins up to ~45 values per cell and is bit-reproducible", x=0.02, ha="left", fontsize=10, weight="bold", y=1.04)
save(fig, "fig_flux")
print("ok", sorted(os.listdir(OUT)))

# ---------- Fig: batch policies (needs results_ab) ----------
abp = os.path.join(R, "results_ab/results.csv")
if os.path.exists(abp):
    b = load("results_ab/results.csv")
    t = b.groupby(["graph", "algo"]).time_s.median().unstack()
    base = t["par-rand-fg-up"]
    t = t.assign(delta=b.groupby("graph").delta.first()).sort_values("delta")
    labels = [short(g) for g in t.index]
    labels = [l.replace("hubs2000000_8_D16384_K8", "hubs").replace("reg500000_D64", "reg") for l in labels]
    yy = np.arange(len(t))
    fx = base.reindex(t.index) / t["par-rand-fg-up-fixedP"]; ab = base.reindex(t.index) / t["par-rand-fg-up-ab"]
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for k in range(len(t)):
        ax.plot([min(fx.iloc[k], ab.iloc[k]), max(fx.iloc[k], ab.iloc[k])], [yy[k]] * 2, color="#e6e6e6", lw=3, zorder=1)
    ax.scatter(fx, yy, s=42, color=GREY, zorder=2, label="Fixed batch (10\u2076 edges)")
    ax.scatter(ab, yy, s=42, color=BLUE, zorder=3, label="Balanced adaptive (-ab)")
    ax.axvline(1, color=INK2, lw=1);
    ax.set_xscale("log", base=2); ax.set_xticks([0.25, 0.5, 1, 2]); ax.set_xticklabels(["0.25\u00d7", "0.5\u00d7", "1\u00d7", "2\u00d7"])
    ax.set_xlim(0.2, 2.6)
    ax.set_yticks(yy); ax.set_yticklabels([f"{l} (\u0394={int(d):,})" for l, d in zip(labels, t.delta)]); ax.invert_yaxis()
    ax.set_xlabel("Speedup over the original adaptive batch (from scratch, 128 threads)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2)
    ax.set_title("-ab beats the original rule on all 12 graphs (1.5\u00d7 geo-mean);\nfixed batch is often faster but 5.5\u00d7 slower on reg")
    save(fig, "fig_batch")
