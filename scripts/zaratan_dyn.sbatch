#!/bin/bash
#SBATCH --job-name=edgecolor-dyn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --time=04:00:00
#SBATCH --output=slurm-dyn-%j.out
# Hard inputs (#4) and batch-dynamic updates (#7). Submit from the repo root:
#   sbatch scripts/zaratan_dyn.sbatch
set -eo pipefail
source /etc/profile || true
module load gcc cmake python
module load boost 2>/dev/null || true
cd "$SLURM_SUBMIT_DIR"
DATA=${DATA:-data}
bash scripts/build.sh
./build/test_coloring
source ~/venvs/ec/bin/activate || true

# ---- 4) hard inputs: class-2 graphs and adversarial long-path gadgets
HARD="clique:1001 clique:2001 circ:1000001,8 circ:1000001,32 circ:200001,256"
TRAPS="trap:10000,100 trap:1000,1000 trap:100,10000 trap:10,100000"
python3 scripts/bench.py -g $HARD $TRAPS --outdir results_hard \
  --seq-algos "seq-mg,seq-mg-rand,seq-greedy" \
  --algos "greedy,par-rand,par-rand-fg,par-rand-fg-sf,hybrid-rand-fg" \
  --threads 1 128 --reps 3 --timeout 3600

# ---- 7) batch-dynamic updates: local repair vs recoloring from scratch
for G in "-i $DATA/soc-LiveJournal1.bin" "-i $DATA/com-youtube.bin" "-g rmat:22,16" "-g tet:120,120,120"; do
  mkdir -p results_dyn
  for T in 16 128; do
    PARLAY_NUM_THREADS=$T ./build/dyn_bench $G --batches 100,1000,10000,100000,1000000 \
      --rounds 3 --csv results_dyn/dyn.csv || echo "!! dyn_bench failed: $G"
  done
done

python3 scripts/plot.py --results results_hard
python3 scripts/plot_extra.py --dyn results_dyn --outdir results_extra_plots || true
echo "done: results_hard/ results_dyn/"
