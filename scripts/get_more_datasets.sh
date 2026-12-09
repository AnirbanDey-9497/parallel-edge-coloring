#!/usr/bin/env bash
# Download (login node; compute nodes have no internet) the NASA BSCW wing
# grids (mixed-element, cell-centered: coarse/medium/fine) and two SuiteSparse
# graphs (delaunay_n24: unstructured 2D triangulation, 16.8M vertices, ~50M
# edges; uk-2002: web graph, 18.5M vertices, ~260M undirected edges, huge hubs)
# into data_big/. Run in the background:
#   nohup bash scripts/get_more_datasets.sh > data_big/get_more.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.." && mkdir -p data_big && cd data_big

fetch() {  # file, url1, url2...
  local f=$1; shift
  if [ -f "$f.ok" ]; then echo "have $f"; return 0; fi
  for u in "$@"; do
    echo "trying $u"
    if wget -c -q --show-progress -O "$f" "$u" && gzip -t "$f" 2>/dev/null; then
      touch "$f.ok"; echo "OK $f ($(du -h "$f" | cut -f1))"; return 0
    fi
    echo "failed: $u"; rm -f "$f"
  done
  echo "!! could not download $f"
}

for r in coarse medium fine; do
  f=bscw_${r}_mixed_cc.tar.gz
  fetch $f "https://c3.nasa.gov/dashlink/static/media/other/$f" \
           "https://c3.ndc.nasa.gov/dashlink/static/media/other/$f"
done
fetch delaunay_n24.tar.gz https://suitesparse-collection-website.herokuapp.com/MM/DIMACS10/delaunay_n24.tar.gz \
                          https://sparse.tamu.edu/MM/DIMACS10/delaunay_n24.tar.gz
fetch uk-2002.tar.gz https://suitesparse-collection-website.herokuapp.com/MM/LAW/uk-2002.tar.gz \
                     https://sparse.tamu.edu/MM/LAW/uk-2002.tar.gz

# unpack the NASA grids (small); SuiteSparse archives are streamed by the job
mkdir -p nasa
for r in coarse medium fine; do
  f=bscw_${r}_mixed_cc.tar.gz
  [ -f "$f.ok" ] && [ ! -f "nasa/$r.done" ] && mkdir -p nasa/$r && tar -xzf $f -C nasa/$r && touch nasa/$r.done
done
echo "=== UGRID files found:"; find nasa -iname "*ugrid*" -exec ls -lh {} \;
echo "=== done"; ls -lh
