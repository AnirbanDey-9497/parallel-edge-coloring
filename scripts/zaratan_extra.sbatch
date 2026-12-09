#!/bin/bash
#SBATCH --job-name=edgecolor-extra
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --time=06:00:00
#SBATCH --output=slurm-extra-%j.out
# Follow-up experiments (run after / independently of zaratan.sbatch):
#   1) controlled-Δ sweep: rounds and time vs Δ, vertex vs (vertex,color)
#   2) ablations of the (vertex,color) scheme
#   3) rigor: 7 seeds at 128 threads, with and without numactl interleaving
# Submit from this repo's root:  sbatch scripts/zaratan_extra.sbatch
# DATA can point at another checkout's data folder (default: ./data).
set -eo pipefail
source /etc/profile || true
module load gcc cmake python
module load boost 2>/dev/null || true
cd "$SLURM_SUBMIT_DIR"
DATA=${DATA:-data}
echo "node: $(hostname)  cores: $(nproc)  data: $DATA"

bash scripts/build.sh
./build/test_coloring
source ~/venvs/ec/bin/activate || true

# ---- 1) controlled-Δ sweep (synthetic, no disk use)
HUBS=""; for D in 16 64 256 1024 4096 16384 65536; do HUBS="$HUBS hubs:2000000,8,$D,8"; done
REGS=""; for D in 4 8 16 32 64 128 256; do REGS="$REGS reg:500000,$D"; done
python3 scripts/bench.py -g $HUBS $REGS --outdir results_sweep --seq-algos "seq-mg,seq-greedy" \
  --algos "par-rand,par-rand-fg,par-rand-fg-sf,hybrid-rand,hybrid-rand-fg" \
  --threads 1 128 --reps 3 --timeout 1800

# ---- 2) ablations on representative graphs
ABG="$(ls $DATA/soc-LiveJournal1.bin $DATA/com-youtube.bin 2>/dev/null || true)"
ABGEN="rmat:22,16 tet:120,120,120 hubs:2000000,8,16384,8 reg:500000,64"
ABL="par-rand,par-rand-fg,par-rand-fg-sf,par-rand-fg-loc,par-det-fg,hybrid-rand-fg,hybrid-rand-fg-loc"
python3 scripts/bench.py --graphs $ABG -g $ABGEN --outdir results_ablation --seq-algos "" \
  --algos "$ABL" --threads 1 128 --reps 3 --perf
# fixed batch size instead of adaptive (labelled "-fixedP")
python3 scripts/bench.py --graphs $ABG -g $ABGEN --outdir results_ablation --seq-algos "" \
  --algos "par-rand-fg" --threads 128 --reps 3 --extra="--prefix 1000000" --tag=-fixedP

# ---- 3) rigor: 7 seeds at 128 threads, default vs interleaved memory
RG="$(ls $DATA/*.bin 2>/dev/null || true)"
CORE="greedy,par-rand,par-rand-fg,hybrid-rand,hybrid-rand-fg"
python3 scripts/bench.py --graphs $RG -g rmat:22,16 tet:120,120,120 --outdir results_seeds \
  --seq-algos "seq-mg" --algos "$CORE" --threads 128 --reps 7
if command -v numactl >/dev/null; then
  python3 scripts/bench.py --graphs $RG -g rmat:22,16 tet:120,120,120 --outdir results_numa \
    --seq-algos "" --algos "$CORE" --threads 128 --reps 7 --numactl
else
  echo "numactl not available: skipping NUMA comparison"
fi

python3 scripts/plot.py --results results_sweep
python3 scripts/plot.py --results results_seeds
python3 scripts/plot_extra.py --sweep results_sweep --ablation results_ablation \
  --numa results_numa --base results_seeds --outdir results_extra_plots
echo "done: results_sweep/ results_ablation/ results_seeds/ results_numa/ results_extra_plots/"
