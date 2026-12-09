#!/bin/bash
#SBATCH --job-name=edgecolor-v4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --time=06:00:00
#SBATCH --output=slurm-v4-%j.out
# Uniform free-color pick (-up) everywhere it matters, and the CPU face-loop
# comparison with gather / shuffled atomics / reproducibility.
# Submit from the repo root:  sbatch scripts/zaratan_v4.sbatch
set -eo pipefail
source /etc/profile || true
module purge; module load gcc cmake python
module load boost 2>/dev/null || true
cd "$SLURM_SUBMIT_DIR"
DATA=${DATA:-data}
[ -d external_parlaylib ] || { echo "external_parlaylib missing (no internet on compute nodes)"; exit 1; }
# separate build folder: other jobs may still be running from build/
export BUILD_DIR=build-v4
bash scripts/build.sh
./build-v4/test_coloring
source ~/venvs/ec/bin/activate || true

# 1) Δ sweep with all three free-color pick modes (theory check: -up rounds
#    should track ln Δ / ln(1/(1-1/e)))
HUBS=""; for D in 16 64 256 1024 4096 16384 65536; do HUBS="$HUBS hubs:2000000,8,$D,8"; done
REGS=""; for D in 4 8 16 32 64 128 256; do REGS="$REGS reg:500000,$D"; done
python3 scripts/bench.py --bindir ./build-v4 -g $HUBS $REGS --outdir results_up_sweep --seq-algos "" \
  --algos "par-rand-fg-sf,par-rand-fg,par-rand-fg-up,hybrid-rand-fg-up" \
  --threads 1 128 --reps 3 --timeout 1800

# 2) -up variants on the main graphs, full thread sweep (adds to the core results)
GRAPHS=$(ls $DATA/*.bin 2>/dev/null || true)
python3 scripts/bench.py --bindir ./build-v4 --graphs $GRAPHS -g tet:120,120,120 rmat:22,16 --outdir results_up_main \
  --seq-algos "" --algos "par-rand-fg-up,hybrid-rand-fg-up" \
  --threads 1 2 4 8 16 32 64 128 --reps 3 --perf

# 3) CPU face loop: atomic vs shuffled atomic vs gather vs colored, with
#    bitwise reproducibility, at 1/16/128 threads
for M in tet:80,80,80 tet:120,120,120; do
  python3 scripts/bench.py --bindir ./build-v4 -g $M --flux --threads 1 16 128 --steps 20 --outdir results_cpu_flux \
    --flux-colorings "greedy,seq-greedy,seq-mg,hybrid-rand-fg-up"
done

python3 scripts/plot.py --results results_up_main
python3 scripts/plot_extra.py --sweep results_up_sweep --outdir results_extra_plots_v4
echo "done: results_up_sweep/ results_up_main/ results_cpu_flux/ results_extra_plots_v4/"
