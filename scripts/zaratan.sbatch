#!/bin/bash
#SBATCH --job-name=edgecolor
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --time=12:00:00
#SBATCH --output=slurm-edgecolor-%j.out
# Full experiment on one whole Zaratan node (128 cores, 512 GB).
# Submit from the repo root:  sbatch scripts/zaratan.sbatch
# (add  -A <your_allocation>  if your default account is not the class one)
#
# Graphs: every data/*.bin (SNAP graphs from get_datasets.sh, plus any mesh
# you converted, e.g. the NASA wing) and synthetic tet meshes / R-MAT.
set -eo pipefail
source /etc/profile || true
module load gcc cmake python
module load boost 2>/dev/null || echo "no boost module: boost-mg baseline will be skipped"
cd "$SLURM_SUBMIT_DIR"
echo "node: $(hostname)  cores: $(nproc)  gcc: $(g++ -dumpfullversion)"
echo "perf_event_paranoid: $(cat /proc/sys/kernel/perf_event_paranoid)"

bash scripts/build.sh          # built on the compute node so -march=native matches it
./build/test_coloring

source ~/venvs/ec/bin/activate
mkdir -p results
GRAPHS=$(ls data/*.bin 2>/dev/null || true)
GEN="tet:40,40,40 tet:80,80,80 tet:120,120,120 rmat:22,16"
CORE="greedy,greedy-jp,par-rand,par-rand-fg,hybrid-rand,hybrid-rand-fg"
EXTRA="greedy-jp-id,par-rand-fg-loc,par-det-fg,hybrid-rand-fg-loc,hybrid-det-fg"

# 1) sequential baselines + core algorithms, full thread sweep, perf counters
python3 scripts/bench.py --graphs $GRAPHS -g $GEN --algos "$CORE" \
  --threads 1 2 4 8 16 32 64 128 --reps 3 --perf

# 2) remaining variants at 1 and 128 threads (no sequential re-runs)
python3 scripts/bench.py --graphs $GRAPHS -g $GEN --seq-algos "" --algos "$EXTRA" \
  --threads 1 128 --reps 3 --perf

# 3) CFD face-flux application on meshes
MESHES="tet:80,80,80 tet:120,120,120 $(ls data/wing*.bin 2>/dev/null || true)"
for M in $MESHES; do
  if [ -f "$M" ]; then SRC="--graphs $M"; else SRC="-g $M"; fi
  python3 scripts/bench.py $SRC --flux --threads 1 8 32 128 --steps 20
done

python3 scripts/plot.py --results results
echo "done: results/*.csv and results/plots/"
