#!/bin/bash
#SBATCH --job-name=edgecolor-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=slurm-gpu-%j.out
# GPU face-flux benchmark: atomic, atomic on shuffled faces (locality test),
# gather with a face buffer, gather with recomputation, and colored schedules
# (one launch per color), with a bitwise reproducibility check per kernel,
# for increasing work per face (5, 10, 20, 30, 40, 50 values per cell; 5 is
# the finite-volume kernel, more mimics high-order DG). Finds where coloring
# overtakes atomics.
# A100 (48 SU/GPU-hour):  sbatch scripts/zaratan_gpu.sbatch
# H100 (144 SU/GPU-hour): sbatch --gres=gpu:h100:1 scripts/zaratan_gpu.sbatch
# Submit from the repo root. Compute nodes have no internet: external_parlaylib
# must already exist (build once on the login node, or link it).
set -eo pipefail
source /etc/profile || true
# clean module state; H100 nodes are Intel (icelake), A100 nodes AMD (zen2 tree)
module purge; if grep -q GenuineIntel /proc/cpuinfo; then ARCH=icelake; else ARCH=zen2; fi; module load gcc cmake cuda/12.3.0/gcc/11.3.0/$ARCH
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
[ -d external_parlaylib ] || { echo "external_parlaylib missing (no internet on compute nodes)"; exit 1; }
B=build-gpu-$SLURM_JOB_ID
cmake -S . -B $B -DCMAKE_BUILD_TYPE=Release
cmake --build $B -j 16 --target flux_gpu
mkdir -p results_gpu

# override with: MESHES="data/wing_fine.bin data/delaunay_n24.bin" sbatch ...
MESHES=${MESHES:-"tet:80,80,80 tet:120,120,120 tet:160,160,160 $(ls data/wing*.bin 2>/dev/null || true)"}
for M in $MESHES; do
  if [ -f "$M" ]; then SRC="-i $M"; else SRC="-g $M"; fi
  ./$B/flux_gpu $SRC -c greedy,seq-greedy,greedy-jp-id,seq-mg,hybrid-rand-fg \
    --dofs 1,2,4,6,8,10 --steps 50 --vsteps 2 --reps 3 --csv results_gpu/flux_gpu_v3.csv
done
rm -rf $B
echo "done: results_gpu/flux_gpu_v3.csv"
