#!/usr/bin/env bash
# Build ecolor + tests. Uses CMake if available, otherwise plain g++.
set -euo pipefail
cd "$(dirname "$0")/.."
B=${BUILD_DIR:-build}   # e.g. BUILD_DIR=build-v4 bash scripts/build.sh
[ -d external_parlaylib ] || git clone --depth 1 https://github.com/cmuparlay/parlaylib.git external_parlaylib
if command -v cmake >/dev/null && cmake --version | awk 'NR==1{split($3,v,"."); exit !(v[1]>3 || (v[1]==3 && v[2]>=16))}'; then
  cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$B" -j "${SLURM_CPUS_PER_TASK:-8}"
else
  echo "cmake >= 3.16 not found, building with g++ directly"
  mkdir -p "$B"
  FLAGS="-std=c++17 -O3 -march=native -pthread -Iinclude -Iexternal_parlaylib/include"
  if echo '#include <boost/graph/edge_coloring.hpp>' | g++ -std=c++17 -x c++ -fsyntax-only - 2>/dev/null; then
    FLAGS="$FLAGS -DHAVE_BOOST"; echo "Boost found: boost-mg enabled"
  fi
  g++ $FLAGS -DNDEBUG src/ecolor.cpp -o "$B/ecolor" &
  g++ $FLAGS -DNDEBUG src/flux_bench.cpp -o "$B/flux_bench" &
  g++ $FLAGS -DNDEBUG src/dyn_bench.cpp -o "$B/dyn_bench" &
  g++ $FLAGS tests/test_coloring.cpp -o "$B/test_coloring" &
  wait
fi
echo "built: $(ls $B/ecolor $B/flux_bench $B/dyn_bench $B/test_coloring)"
