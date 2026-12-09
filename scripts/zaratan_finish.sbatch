#!/bin/bash
#SBATCH --job-name=edgecolor-finish
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --time=12:00:00
#SBATCH --output=slurm-finish-%j.out
# Runs what zaratan_extra.sbatch and zaratan_v4.sbatch did not reach before
# their time limits (both finished their Δ sweeps except the last graph):
#   A) last sweep graph (reg:500000,256) for both sweeps, at 128 threads
#   B) ablations (extra stage 2) at 128 threads, now including -up
#   C) -up variants on the main graphs, full thread sweep (v4 stage 2)
#   D) CPU face-loop strategies with reproducibility (v4 stage 3)
# Submit from the repo root:  sbatch scripts/zaratan_finish.sbatch
set -eo pipefail
source /etc/profile || true
module purge; module load gcc cmake python
module load boost 2>/dev/null || true
cd "$SLURM_SUBMIT_DIR"
DATA=${DATA:-data}
[ -d external_parlaylib ] || { echo "external_parlaylib missing"; exit 1; }
export BUILD_DIR=build-finish
bash scripts/build.sh
./build-finish/test_coloring
source ~/venvs/ec/bin/activate || true
B="--bindir ./build-finish"

echo "=== A) last sweep graph"
python3 scripts/bench.py $B -g reg:500000,256 --outdir results_sweep --seq-algos "" \
  --algos "par-rand,par-rand-fg,par-rand-fg-sf,hybrid-rand,hybrid-rand-fg" --threads 128 --reps 3 --timeout 3600
python3 scripts/bench.py $B -g reg:500000,256 --outdir results_up_sweep --seq-algos "" \
  --algos "par-rand-fg-sf,par-rand-fg,par-rand-fg-up,hybrid-rand-fg-up" --threads 128 --reps 3 --timeout 3600

echo "=== B) ablations at 128 threads"
ABG="$(ls $DATA/soc-LiveJournal1.bin $DATA/com-youtube.bin 2>/dev/null || true)"
ABGEN="rmat:22,16 tet:120,120,120 hubs:2000000,8,16384,8 reg:500000,64"
ABL="par-rand,par-rand-fg,par-rand-fg-up,par-rand-fg-sf,par-rand-fg-loc,par-det-fg,hybrid-rand-fg,hybrid-rand-fg-up,hybrid-rand-fg-loc"
python3 scripts/bench.py $B --graphs $ABG -g $ABGEN --outdir results_ablation --seq-algos "" \
  --algos "$ABL" --threads 128 --reps 3 --perf --timeout 3600
python3 scripts/bench.py $B --graphs $ABG -g $ABGEN --outdir results_ablation --seq-algos "" \
  --algos "par-rand-fg-up" --threads 128 --reps 3 --extra="--prefix 1000000" --tag=-fixedP --timeout 3600

echo "=== C) -up on the main graphs, full thread sweep"
GRAPHS=$(ls $DATA/*.bin 2>/dev/null || true)
python3 scripts/bench.py $B --graphs $GRAPHS -g tet:120,120,120 rmat:22,16 --outdir results_up_main \
  --seq-algos "" --algos "par-rand-fg-up,hybrid-rand-fg-up" \
  --threads 1 2 4 8 16 32 64 128 --reps 3 --perf --timeout 3600

echo "=== D) CPU face loop"
for M in tet:80,80,80 tet:120,120,120; do
  python3 scripts/bench.py $B -g $M --flux --threads 1 16 128 --steps 20 --outdir results_cpu_flux \
    --flux-colorings "greedy,seq-greedy,seq-mg,hybrid-rand-fg-up"
done

python3 scripts/plot.py --results results_up_main
python3 scripts/plot_extra.py --sweep results_up_sweep --ablation results_ablation --numa results_numa \
  --base results_seeds --outdir results_extra_plots_final
echo "done"
