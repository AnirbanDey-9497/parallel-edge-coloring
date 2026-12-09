#!/bin/bash
#SBATCH --job-name=edgecolor-ab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --time=03:00:00
#SBATCH --output=slurm-ab-%j.out
# Balanced adaptive batch policy (-ab): grow the batch only when >=90% of it
# wins, halve below 50%. Compares against the original adaptive policy and the
# fixed batch (P = 10^6) on the ablation inputs plus every graph in $DATA, at
# 128 threads, 5 reps. Builds in build-ab. Submit from the repo root:
#   sbatch scripts/zaratan_ab.sbatch
set -eo pipefail
source /etc/profile || true
module purge; module load gcc cmake python
module load boost 2>/dev/null || true
cd "$SLURM_SUBMIT_DIR"
DATA=${DATA:-data}
[ -d external_parlaylib ] || { echo "external_parlaylib missing"; exit 1; }
export BUILD_DIR=build-ab
bash scripts/build.sh
./build-ab/test_coloring
source ~/venvs/ec/bin/activate || true

RG="$(ls $DATA/*.bin 2>/dev/null || true)"
GEN="rmat:22,16 tet:120,120,120 hubs:2000000,8,16384,8 reg:500000,64"
ALGOS="par-rand-ab,par-rand-fg-up,par-rand-fg-up-ab,hybrid-rand,hybrid-rand-fg-up,hybrid-rand-fg-up-ab"
python3 scripts/bench.py --bindir ./build-ab --graphs $RG -g $GEN \
  --outdir results_ab --seq-algos "" --algos "$ALGOS" --threads 128 --reps 5
# fixed-batch reference on the same build
python3 scripts/bench.py --bindir ./build-ab --graphs $RG -g $GEN \
  --outdir results_ab --seq-algos "" --algos "par-rand-fg-up" --threads 128 --reps 5 \
  --extra="--prefix 1000000" --tag=-fixedP
echo "done: results_ab/"
