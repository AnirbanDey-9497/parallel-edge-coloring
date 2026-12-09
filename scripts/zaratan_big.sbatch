#!/bin/bash
#SBATCH --job-name=edgecolor-big
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --time=14:00:00
#SBATCH --output=slurm-big-%j.out
# Billion-edge graphs (Orkut 117M edges, Friendster 1.8B edges).
# Compute nodes have no internet: download the .gz files on the login node
# first (see README), into SRC_DIR (default: data_big). The job parses them
# straight from .gz and caches a .bin on the node's local /tmp (wiped after
# the job), so no large uncompressed copy is written to scratch.
# Submit from the repo root:  sbatch scripts/zaratan_big.sbatch
set -eo pipefail
source /etc/profile || true
module purge; module load gcc cmake python
cd "$SLURM_SUBMIT_DIR"
SRC_DIR=${SRC_DIR:-data_big}
TMP=${TMPDIR:-/tmp}/edgecolor_$SLURM_JOB_ID
mkdir -p "$TMP"
trap 'rm -rf "$TMP"' EXIT
echo "node: $(hostname)  local disk: $(df -h /tmp | tail -1)"
[ -d external_parlaylib ] || { echo "external_parlaylib missing"; exit 1; }
export BUILD_DIR=build-big
bash scripts/build.sh
source ~/venvs/ec/bin/activate || true

GRAPHS=""
for g in com-orkut com-friendster; do
  f="$SRC_DIR/$g.ungraph.txt.gz"
  if [ ! -f "$f" ]; then echo "missing $f, skipping $g"; continue; fi
  echo "converting $g ..."
  /usr/bin/time -v ./build-big/ecolor -i "$f" --name $g -a greedy --save-bin "$TMP/$g.bin" 2>&1 \
    | grep -E "graph|greedy|Maximum resident|Elapsed" || true
  GRAPHS="$GRAPHS $TMP/$g.bin"
done
[ -n "$GRAPHS" ] || { echo "no graphs found in $SRC_DIR"; exit 1; }
ls -lh "$TMP"

# sequential baselines once; parallel algorithms at 16/64/128 threads
# (1-thread runs of the parallel codes would take hours at this size)
python3 scripts/bench.py --bindir ./build-big --graphs $GRAPHS --outdir results_big \
  --seq-algos "seq-mg,seq-greedy" --seq-timeout 10800 \
  --algos "greedy,par-rand,par-rand-fg-up,hybrid-rand,hybrid-rand-fg-up" \
  --threads 16 64 128 --reps 2 --perf --timeout 5400

python3 scripts/plot.py --results results_big
echo "done: results_big/"
