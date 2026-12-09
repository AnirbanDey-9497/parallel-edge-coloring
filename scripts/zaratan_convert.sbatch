#!/bin/bash
#SBATCH --job-name=edgecolor-convert
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --time=08:00:00
#SBATCH --output=slurm-convert-%j.out
# Converts the downloads from scripts/get_more_datasets.sh into data/*.bin and
# benchmarks them:
#   NASA BSCW wing grids -> data/wing_<res>.bin (cell dual graph, self-checked)
#   delaunay_n24, uk-2002 -> data/<name>.bin (streamed from the .tar.gz)
# then the core algorithms at 1/16/64/128 threads (results_new/) and the CPU
# face-loop strategies on the wing meshes (results_cpu_flux/).
# Submit from the repo root:  sbatch scripts/zaratan_convert.sbatch
set -eo pipefail
source /etc/profile || true
module purge; module load gcc cmake python
cd "$SLURM_SUBMIT_DIR"
[ -d external_parlaylib ] || { echo "external_parlaylib missing"; exit 1; }
export BUILD_DIR=build-convert
bash scripts/build.sh
source ~/venvs/ec/bin/activate || true
EC=./build-convert/ecolor

echo "=== NASA wing grids"
for r in coarse medium fine; do
  f=$(find data_big/nasa/$r -iname "*ugrid" 2>/dev/null | head -1)
  if [ -z "$f" ]; then echo "no UGRID file for $r, skipping"; continue; fi
  [ -f data/wing_$r.bin ] || python3 scripts/mesh_to_dual.py "$f" data/wing_$r.bin
  $EC -i data/wing_$r.bin -a seq-mg 2>&1 | tail -2
done

echo "=== SuiteSparse graphs (streamed, 1-indexed MatrixMarket)"
for g in delaunay_n24 uk-2002; do
  t=data_big/$g.tar.gz
  if [ ! -f "$t.ok" ]; then echo "missing $t, skipping"; continue; fi
  [ -f data/$g.bin ] || tar -xzOf $t $g/$g.mtx | $EC -i - --name $g -a greedy --save-bin data/$g.bin
done
ls -lh data

NEW=$(ls data/wing_*.bin data/delaunay_n24.bin data/uk-2002.bin 2>/dev/null || true)
python3 scripts/bench.py --bindir ./build-convert --graphs $NEW --outdir results_new \
  --seq-algos "seq-mg,seq-greedy" \
  --algos "greedy,par-rand,par-rand-fg-up,hybrid-rand,hybrid-rand-fg-up" \
  --threads 1 16 64 128 --reps 3 --perf --timeout 3600
for M in $(ls data/wing_*.bin 2>/dev/null); do
  python3 scripts/bench.py --bindir ./build-convert --graphs $M --flux --threads 1 16 128 --steps 20 \
    --outdir results_cpu_flux --flux-colorings "greedy,seq-greedy,seq-mg,hybrid-rand-fg-up"
done
python3 scripts/plot.py --results results_new
echo "done: data/*.bin results_new/ results_cpu_flux/"
