#!/bin/bash
#SBATCH --job-name=edgecolor-seeds
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --time=08:00:00
#SBATCH --output=slurm-seeds-%j.out
# Stage 3 of zaratan_extra.sbatch on its own (rigor): 7 seeds at 128 threads,
# with and without numactl --interleave=all. Builds in build-seeds so it can
# run while other jobs use build/. Submit from the repo root:
#   sbatch scripts/zaratan_seeds.sbatch
set -eo pipefail
source /etc/profile || true
module purge; module load gcc cmake python
module load boost 2>/dev/null || true
cd "$SLURM_SUBMIT_DIR"
DATA=${DATA:-data}
[ -d external_parlaylib ] || { echo "external_parlaylib missing"; exit 1; }
export BUILD_DIR=build-seeds
bash scripts/build.sh
./build-seeds/test_coloring
source ~/venvs/ec/bin/activate || true

RG="$(ls $DATA/*.bin 2>/dev/null || true)"
CORE="greedy,par-rand,par-rand-fg,par-rand-fg-up,hybrid-rand,hybrid-rand-fg,hybrid-rand-fg-up"
python3 scripts/bench.py --bindir ./build-seeds --graphs $RG -g rmat:22,16 tet:120,120,120 \
  --outdir results_seeds --seq-algos "seq-mg" --algos "$CORE" --threads 128 --reps 7
if command -v numactl >/dev/null; then
  python3 scripts/bench.py --bindir ./build-seeds --graphs $RG -g rmat:22,16 tet:120,120,120 \
    --outdir results_numa --seq-algos "" --algos "$CORE" --threads 128 --reps 7 --numactl
else
  echo "numactl not available: skipping NUMA comparison"
fi
python3 scripts/plot.py --results results_seeds
python3 scripts/plot_extra.py --sweep none --ablation none --numa results_numa --base results_seeds \
  --outdir results_extra_plots_seeds
echo "done: results_seeds/ results_numa/"
