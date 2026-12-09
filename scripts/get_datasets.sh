#!/usr/bin/env bash
# Download the SNAP graphs and convert them to ecolor's binary format.
# Run on Zaratan (login node is fine), from the repo root, after building.
set -euo pipefail
mkdir -p data
cd data

get() {  # name url
  if [ ! -f "$1.txt" ]; then
    wget -q --show-progress -O "$1.txt.gz" "$2"
    gunzip -f "$1.txt.gz"
  fi
  [ -f "$1.bin" ] || ../build/ecolor -i "$1.txt" -a greedy --save-bin "$1.bin"
}

get roadNet-PA   https://snap.stanford.edu/data/roadNet-PA.txt.gz        # low degree
get com-youtube  https://snap.stanford.edu/data/bigdata/communities/com-youtube.ungraph.txt.gz  # medium social
get soc-LiveJournal1 https://snap.stanford.edu/data/soc-LiveJournal1.txt.gz  # high-degree hubs

echo "NASA wing meshes: download the .ugrid files from"
echo "  https://turbmodels.larc.nasa.gov (Supercritical Wing / CRM grids)"
echo "and convert with: python3 ../scripts/mesh_to_dual.py <grid> <name>.txt"
echo "Fallback structured tet meshes need no download: ecolor -g tet:100,100,100"
ls -lh
