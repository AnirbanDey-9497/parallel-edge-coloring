#!/bin/bash
#SBATCH --job-name=edgecolor-quick
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --output=slurm-quick-%j.out
# 15-minute smoke test on the debug partition: build, unit tests, a few runs
# at 1/16/128 threads, perf counters, CFD benchmark. Run this first:
#   sbatch scripts/zaratan_quick.sbatch
set -eo pipefail
source /etc/profile || true
module load gcc cmake python
module load boost 2>/dev/null || true
cd "$SLURM_SUBMIT_DIR"
echo "node: $(hostname)  cores: $(nproc)  gcc: $(g++ -dumpfullversion)"
echo "perf_event_paranoid: $(cat /proc/sys/kernel/perf_event_paranoid)"
bash scripts/build.sh
./build/test_coloring
for t in 1 16 128; do
  echo "=== $t threads"
  PARLAY_NUM_THREADS=$t ./build/ecolor -g rmat:20,16 --perf \
    -a greedy,par-rand,par-rand-fg,hybrid-rand,hybrid-rand-fg
  PARLAY_NUM_THREADS=$t ./build/flux_bench -g tet:80,80,80 --steps 5 --reps 1
done
