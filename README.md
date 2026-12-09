# Parallel (Δ+1)-Edge Coloring on Multicore CPUs

CMSC 858N project (Anirban, Ethan, Yinuo). C++17 + [ParlayLib](https://github.com/cmuparlay/parlaylib).

Vizing's theorem says every simple graph can be edge-colored with Δ+1 colors, and
Misra–Gries (1992) does it sequentially. Whether it can be done in polylog depth
is open (Greenlaw–Hoover–Ruzzo, Appendix B.9.3). Elkin–Khuzman (2026) and
Fineman–Mohammadi (2026) give parallel algorithms. This repo provides strong
baselines, a parallel repair framework with a new (vertex, color) reservation
scheme, an application benchmark, a correctness checker and a benchmark harness.

## Build and test

```bash
bash scripts/build.sh        # fetches ParlayLib, builds with CMake (or plain g++ if no CMake)
./build/test_coloring        # 66 graphs × every algorithm and variant
```

Boost is optional. If CMake finds it, the `boost-mg` baseline is enabled.

## Run

```bash
./build/ecolor -a list                                   # all algorithms
./build/ecolor -g tet:60,60,60 -a all                    # synthetic CFD-style tet mesh (Δ = 4)
./build/ecolor -i data/soc-LiveJournal1.bin -a seq-mg,hybrid-rand-fg -r 3 --perf --csv results/results.csv
PARLAY_NUM_THREADS=16 ./build/ecolor -g rmat:20,16 -a par-rand,par-rand-fg
./build/flux_bench -g tet:80,80,80 -c greedy,seq-greedy,seq-mg,hybrid-rand-fg
```

| option | meaning |
|---|---|
| `-i FILE` | SNAP edge list `.txt`, MatrixMarket `.mtx`, tet list `.tet` (dual graph), or `.bin` |
| `-g SPEC` | `tet:NX,NY,NZ` (Kuhn tet mesh dual, Δ ≤ 4), `grid:X,Y[,Z]`, `rmat:SCALE,EF[,SEED]`, `er:N,M[,SEED]` |
| `-a ALGOS` | comma list, `all`, or `list` |
| `-r REPS` | repetitions (seeds `seed..seed+REPS-1`) |
| `--csv OUT` | one row per run: times, colors, rounds, attempts, footprints, fan/path stats, peak RSS, counters |
| `--rounds OUT` | per-round batch size and winners |
| `--hist OUT` | fan and alternating-path length histograms (log2 buckets) |
| `--perf` | hardware counters (cycles, instructions, cache refs/misses, L1D misses), summed over all threads |
| `--prefix P` | repair batch size; `0` = adaptive (default), huge = all pending edges every round |
| `--save-bin OUT` | cache the graph in binary form |

An independent checker (`include/checker.h`) validates every output: all edges
colored, no two edges at a vertex share a color, and at most Δ+1 colors (the
greedy family is exempt from the limit). The exit code is non-zero if any run fails.

## Algorithms

| name | what it does |
|---|---|
| `seq-mg` | Sequential Misra–Gries (id order, smallest free colors) |
| `seq-mg-rand` | Sequential Misra–Gries with random edge order and random free colors |
| `seq-greedy` | Sequential first-fit greedy, with a bitset color search (≤ 2Δ−1 colors) |
| `boost-mg` | Boost Graph Library `edge_coloring` (Misra–Gries), if Boost is available |
| `greedy` | Parallel speculative greedy (tentative colors, conflict resolution, retry) |
| `greedy-jp` | Parallel Jones–Plassmann on the line graph, random order (= sequential greedy in that order) |
| `greedy-jp-id` | Jones–Plassmann in edge-id order (= `seq-greedy` exactly) |
| `par-{det,rand}[-fg][-loc]` | Parallel Misra–Gries repair loop from scratch |
| `hybrid-{det,rand}[-fg][-loc]` | `greedy`, uncolor edges with color > Δ, then the repair loop |

Repair-loop options:
- `det`: deterministic reservations with a fixed order, so output is identical for every thread count.
- `rand`: fresh random priorities every round.
- `-fg`: (vertex, color) reservations (below).
- `-loc`: process each batch in memory order.

### The repair loop (`include/parallel_repair.h`)

```
repeat until no uncolored edges:
  take a batch of uncolored edges in priority order
  PLAN     each edge computes its Misra–Gries fan + cd-path read-only → footprint
  RESERVE  write_min(priority) on every footprint item
  CHECK    an edge wins if it holds all its reservations
  APPLY    winners perform their step in parallel
```

**Vertex reservations** (default): the footprint is a set of vertices, so winners
are vertex-disjoint. Every repair touching a hub reserves the hub, so a hub admits
one repair per round, which means at least Δ rounds.

**(Vertex, color) reservations (`-fg`)**: the plan records every (vertex, color)
pair whose state it reads ("edge E has color k at v", "k is free at v") or will
write, plus the step's final edge recolorings. Winners only need disjoint
*pairs*, so many repairs can touch the same hub at once if they use different
colors there. Replaying the recorded ops (instead of recomputing) keeps every
fact the plan relied on true. Free colors are chosen pseudo-randomly so repairs
at a hub don't all pick the same color, and per-vertex spinlocks protect the
hash tables during APPLY.

**Locality (`-loc`)**: priorities, and so the winners, stay the same, but each
batch is processed in edge-id order, which follows memory layout.

These variants implement the shared loop and the "choose non-conflicting repairs"
step. They are not line-by-line implementations of the Elkin–Khuzman or
Fineman–Mohammadi independent-set constructions, and they don't claim those
papers' round bounds.

### CFD application benchmark (`src/flux_bench.cpp`)

This is a finite-volume face loop: cells are vertices, faces are edges, and each
face computes a Rusanov flux for the 3D Euler equations and scatters it into both
cells. It compares:
- **colored**: one parallel pass per color class, no atomics;
- **atomic**: one pass with atomic adds;
- **serial**: the reference that every result is validated against.

It reports time per step, speedup versus atomics, error, and the break-even
number of steps after which a better (slower-to-compute) coloring pays off.

## Early observations (2-core dev box; Zaratan numbers will replace these)

* **(Vertex, color) reservations remove the hub bottleneck.** On R-MAT 18
  (Δ = 24,120) pure parallel repair drops from 24,179 rounds to 82. On R-MAT 16,
  attempts per round (available parallelism) go from about 375 to about 36,000.
  On 2 cores each attempt costs more (hash-table reservations), so the
  wall-clock payoff has to be measured on 128 cores.
* **Locality matters.** `-loc` cuts repair time by about 25% on meshes with
  identical winners.
* **Strong sequential greedy.** With bitset color search, `seq-greedy` colors
  R-MAT 18 in 1.0 s and reaches exactly Δ colors. On structured tet meshes
  in id order it also finds Δ (4), better than Vizing's Δ+1. Random-order greedy
  (`greedy-jp`, speculative `greedy`) uses 7 on the same meshes.
* **Boost is not a competitive baseline on hubs.** It took 5.8 s on a 3,000-edge
  star and didn't finish R-MAT 18 in 9 minutes. Our `seq-mg` takes about 3 s.
* **Colors matter in the application.** On a 2.6M-face tet mesh, the colored
  face loop takes 121 ms/step with 4 colors versus 224 ms/step with 7
  (1.85×). Each color class is one full pass over cell memory.
* **Hybrid** repairs well under 1% of edges on power-law graphs and about 2–4%
  on meshes.

Not implemented: the near-linear sequential algorithm of Assadi et al. (2024).
It's a very intricate research algorithm. `seq-mg-rand` (random order and random
free colors, the randomization behind recent fast Vizing algorithms) is included
as a proxy, and that substitution should be stated in any paper.

## Follow-up experiments (`scripts/zaratan_extra.sbatch`)

1. **Controlled-Δ sweep.** Two synthetic families where only Δ changes:
   - `hubs:N,AVG,D,K`: a fixed sparse background plus K hubs of degree D;
   - `reg:N,D`: near-D-regular random graphs, with no hubs.

   It records rounds and time versus Δ for vertex vs (vertex, color)
   reservations, with Δ and Δ² reference lines.
2. **Ablations.** Each removes one ingredient of the (vertex, color) scheme:
   - `-sf`: smallest free colors instead of random ones;
   - `--prefix`: fixed batch size instead of adaptive (labelled `-fixedP`);
   - `par-det-fg`: deterministic instead of random priorities;
   - `-loc`: batches processed in memory order.
3. **Rigor.** 7 seeds at 128 threads, 95% bootstrap confidence intervals
   (`plots/summary_ci.csv`), and a comparison with and without
   `numactl --interleave=all`.

Plots: `python3 scripts/plot_extra.py` writes `sweep_rounds.png`,
`sweep_time.png`, `ablation.png` and `numa.png`.

Early result (2 cores): the random free-color choice is essential. With
smallest-free colors, (vertex, color) reservations fall back to about Δ rounds
(1,999 vs 25 at Δ = 2,000). On near-regular graphs (Δ = 64, no hubs), rounds
still drop from 2,993 to 240.

First Zaratan results (R-MAT 20, 15.7M edges, Δ = 62,799):
- **Vertex reservations:** 62,918 rounds; 36.2 s at 1 thread and 12.1 s at
  128 threads (3.0×).
- **(Vertex, color) reservations:** 109 rounds; 59.7 s at 1 thread and 4.5 s
  at 128 threads (13.3×).
- **CFD face loop at 128 threads:** atomics (23.6 ms/step) beat every colored
  version (48.6–59.6 ms). On CPUs, coloring's benefit is reproducible,
  atomic-free results; its speed benefit is a GPU question.

## Hard inputs, big graphs, dynamic updates, GPU (`zaratan_dyn`, `_big`, `_gpu`)

**Hard inputs (#4).** These need no disk:
- `clique:N`: complete graph; odd N needs exactly Δ+1 colors.
- `circ:N,D`: circulant, exactly D-regular; odd N needs Δ+1.
- `trap:K,L`: K precolored gadgets, each with one uncolored edge whose
  deterministic Misra–Gries step must flip an alternating path of exactly
  L+1 edges. The fan is [Y, Z1, Z2] with d = 0, which forces the path from X
  through Z1 down the 0/2 chain. A test checks this exactly.

First results (2 cores):

| graph | algorithm | path length per step |
|---|---|---|
| trap, L = 1000 | `seq-mg`, `par-rand`, `par-rand-fg-sf` | exactly 1,001 |
| trap, L = 1000 | random free colors (`seq-mg-rand`, `par-rand-fg`) | 182 on average |
| K₄₀₁ | `seq-mg` | 27.6 on average |
| K₄₀₁ | `seq-mg-rand` | 1.6 on average |

All exact algorithms use exactly Δ+1 colors on odd cliques and circulants.
Sequential greedy needs 511 colors on K₄₀₁.

**Big graphs (#5).** The loader streams: `.gz` files and `-` (stdin) are
parsed in 64 MB chunks, keeping only the numbers (4 bytes each).
`zaratan_big.sbatch` pipes Orkut and Friendster (1.8B edges) from SNAP
straight into the program and caches them on the compute node's local `/tmp`,
so it never touches the class quota. It needs internet access on compute
nodes. Repair batches are capped at 2²⁶ edges to bound memory.

**Batch-dynamic updates (#7, `dyn_bench`).** A random 10% of edges is held
out. Each batch deletes b present edges and inserts b held-out ones, then
restores a valid (Δ'+1)-coloring by rebuilding the graph, carrying colors
over (stripping colors above a smaller palette) and repairing only the
uncolored edges. Three speedups versus recoloring from scratch are reported:
- **repair-only:** the algorithmic work;
- **local:** repair plus color transfer;
- **with rebuild:** what this simple, rebuild-based version actually achieves.

On 2 cores, R-MAT 18 with b = 100 gives about 300× for repair-only and 2× with
rebuild. The O(m) rebuild and transfer dominate, and a truly dynamic graph
structure would remove them; that is future work.

**GPU work-per-face sweep.** `flux_gpu --dofs 1,2,4,6,8,10` runs a
DG-style face kernel with P basis coefficients per variable: 5P values per
cell, P face quadrature points, O(5P²) work per face, 5P values read and
updated per cell. P = 1 is exactly the finite-volume kernel. The question is
where coloring overtakes atomics as per-face work grows, as it does in
high-order DG (Giuliani–Krivodonova). Each configuration is validated against
a serial CPU reference over 2 steps, then timed over 50. Results go to
`results_gpu/flux_gpu_dofs.csv` and the plot is `gpu_dofs.png`.

First H100 result (finite-volume kernel, 49M faces): atomics 8.3 ms/step;
colored 11.6 ms with 4 colors and 13.4 ms with 7. Fewer colors is about 16%
faster, but atomics still win by about 1.4×.

**Face-loop strategies and reproducibility (v4).** Both `flux_gpu` and
`flux_bench` now compare:
- **atomic:** scatter with atomic adds;
- **atomic-shuffled:** the same, but over faces in random order. This tests
  whether coloring loses because each color class destroys cache reuse.
- **gather:** each face's flux is written once to a buffer, then each cell
  sums its faces in a fixed order. It is deterministic and uses no atomics and
  no coloring. On the GPU there is also **gather-recompute**: no buffer, each
  flux computed twice.
- **colored** schedules.

Every kernel is also run twice and compared bit for bit (`bitwise_repro`).
Atomics are expected to differ between runs; the gather and colored versions
should not. GPU results go to `results_gpu/flux_gpu_v3.csv`.

H100/A100 results so far (finite-volume to DG-like work, 5–50 values per
cell): atomics are 1.25–1.4× faster than the best colored schedule at every
size on both GPUs. The gap narrows up to about 20 values per cell, then levels
off. The color count matters only for light kernels (about 15% at 5 values per
cell, 1–3% at 20 or more).

**Uniform free-color pick (`-up`).** This picks a uniformly random free color
using bit counting. On the Δ = 2,000 hub graph it takes 17 rounds; the
idealized analysis (a constant 1/e fraction of hub repairs succeeds per round)
predicts ln Δ / ln(e/(e−1)) ≈ 17. The offset pick takes 25 and smallest-free
takes 1,999. It is also faster in wall time on every graph tested.
`zaratan_v4.sbatch` runs the -up variants across the Δ sweep and the main
graphs, plus the CPU face-loop strategies.

**GPU (#6, `flux_gpu`).** This is the same face-flux benchmark with CUDA
kernels: colored (one launch per color class, plain stores) versus
`atomicAdd` on doubles, validated against a serial CPU reference. It builds
only when CMake finds `nvcc` (`module load cuda`). The device code was
compile-checked for sm_80/sm_90 but has not yet run on a GPU. Cost on
Zaratan: A100 48 SU/GPU-hour, H100 144 SU/GPU-hour.

## Datasets

```bash
bash scripts/get_datasets.sh       # SNAP roadNet-PA, com-YouTube, LiveJournal → data/*.bin
python3 scripts/mesh_to_dual.py wing.ugrid data/wing.txt   # NASA meshes (meshio), cells → vertices
./build/ecolor -i data/wing.txt -a seq-mg --save-bin data/wing.bin
```

## Zaratan

Standard nodes have 128 cores (2× AMD EPYC 7763) and 512 GB RAM.

```bash
# login node, once
module load gcc cmake python
module load boost                            # optional, enables boost-mg
bash scripts/build.sh && ./build/test_coloring
python3 -m venv .venv && source .venv/bin/activate && pip install pandas matplotlib
bash scripts/get_datasets.sh

sbatch scripts/zaratan_quick.sbatch          # 15-min smoke test (debug partition)
sbatch scripts/zaratan.sbatch                # full experiment (thread sweeps, extras, CFD, plots)
```

Outputs:
- `results/results.csv`, `rounds.csv`, `hist.csv`, `flux.csv`
- `results/plots/*.png`: speedup, colors, rounds and parallelism (vertex vs
  color grain), hybrid residue, fan/path lengths, hardware counters, CFD
  time vs colors
- `results/plots/summary.csv`

## Layout

```
include/graph.h            CSR graph with edge ids, hashing
include/graph_io.h         loaders, generators (tet mesh dual, grid, R-MAT, ER), binary cache
include/color_state.h      per-vertex color tables, free-color search, first-fit search
include/misra_gries.h      Misra–Gries: vertex-grain step, color-grain plan/apply, stats, seq drivers
include/greedy.h           speculative greedy, Jones–Plassmann, sequential greedy, strip_colors
include/parallel_repair.h  parallel repair loop (det/rand × vertex/color × locality)
include/algorithms.h       algorithm registry used by all binaries
include/boost_baseline.h   optional Boost baseline
include/perf.h             per-thread hardware counters, peak RSS
include/checker.h          independent correctness checker
src/ecolor.cpp             coloring CLI
src/flux_bench.cpp         CFD face-flux application benchmark (CPU)
src/flux_gpu_host.cpp      GPU face-flux benchmark, host side (+ src/flux_gpu_kernels.cu)
src/dyn_bench.cpp          batch-dynamic update benchmark
include/flux_physics.h     shared host/device Rusanov flux
tests/test_coloring.cpp    correctness, determinism, JP equivalence, table consistency
scripts/                   build.sh, bench.py, plot.py, plot_extra.py, get_datasets.sh,
                           mesh_to_dual.py, zaratan{,_quick,_extra,_dyn,_big,_gpu}.sbatch
```

## References

* J. Misra, D. Gries. A constructive proof of Vizing's theorem. IPL 1992.
* M. Elkin, A. Khuzman. Efficient Parallel (Δ+1)-Edge-Coloring. arXiv 2601.13822, 2026.
* J. Fineman, M. Mohammadi. More Efficient Parallel (Δ+1)-Edge Coloring. 2026.
* S. Assadi et al. Vizing's theorem in near-linear time. 2024.
* G. Blelloch, J. Fineman, P. Gibbons, J. Shun. Internally deterministic parallel algorithms can be fast. PPoPP 2012.
* M. Jones, P. Plassmann. A parallel graph coloring heuristic. SIAM J. Sci. Comput. 1993.
* A. Gebremedhin, F. Manne. Scalable parallel graph coloring algorithms. 2000.
* W. Liang, X. Shen, Q. Hu. Parallel algorithms for the edge-coloring and edge-coloring update problems. JPDC 1996.
* T. Januario. Efficient implementations of edge coloring based on Vizing's theorem (MSc thesis, UFMG). Related sequential work with greedy preprocessing; must be cited.
* A. Giuliani, L. Krivodonova. Edge coloring for conflict-free GPU face updates in DG/FV solvers.
* R. Greenlaw, H. Hoover, W. Ruzzo. Limits to Parallel Computation, Appendix B.9.3.
