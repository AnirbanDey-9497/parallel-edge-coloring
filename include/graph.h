// Simple undirected graph in CSR form, with explicit edge ids.
// Each undirected edge e = {eu[e], ev[e]} (eu < ev) appears twice in the
// adjacency: once at eu[e] and once at ev[e], both tagged with id e.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>

#include <parlay/primitives.h>
#include <parlay/sequence.h>

namespace ec {

using vid = uint32_t;
using eid = uint32_t;

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}
inline uint64_t splitmix_salt(uint64_t a, uint64_t b) {
  return splitmix64(splitmix64(a) ^ (b * 0xD1B54A32D192ED03ULL));
}

struct Graph {
  vid n = 0;
  size_t m = 0;
  parlay::sequence<vid> eu, ev;      // endpoints of edge e, eu[e] < ev[e]
  parlay::sequence<size_t> off;      // n+1 offsets into nbr / adj_e
  parlay::sequence<vid> nbr;         // neighbor
  parlay::sequence<eid> adj_e;       // edge id of (v, nbr)
  vid max_deg = 0;
  std::string name;
  // optional starting partial coloring (e.g. adversarial "trap" instances);
  // empty = start uncolored
  parlay::sequence<int32_t> init_col;

  size_t deg(vid v) const { return off[v + 1] - off[v]; }
  // id of edge {u,v}, or m if absent (edges are sorted by (eu, ev))
  size_t find_edge(vid u, vid v) const {
    if (u > v) std::swap(u, v);
    size_t lo = 0, hi = m;
    while (lo < hi) {
      size_t mid = (lo + hi) / 2;
      if (eu[mid] < u || (eu[mid] == u && ev[mid] < v)) lo = mid + 1;
      else hi = mid;
    }
    return (lo < m && eu[lo] == u && ev[lo] == v) ? lo : m;
  }
  vid other(eid e, vid v) const { return eu[e] == v ? ev[e] : eu[e]; }
};

// Build a simple graph: removes self loops and duplicate edges, ignores
// direction. Vertex count is max(n_hint, max id + 1).
inline Graph build_graph(parlay::sequence<std::pair<vid, vid>> E,
                         vid n_hint = 0) {
  Graph G;
  auto F = parlay::map(
      parlay::filter(E, [](auto p) { return p.first != p.second; }),
      [](auto p) {
        return p.first < p.second ? p : std::make_pair(p.second, p.first);
      });
  E.clear();
  parlay::sort_inplace(F);
  auto U = parlay::unique(F);
  F.clear();

  vid n = n_hint;
  if (!U.empty()) {
    vid mx = parlay::reduce(
        parlay::map(U, [](auto p) { return p.second; }), parlay::maxm<vid>());
    n = std::max<vid>(n, mx + 1);
  }
  size_t m = U.size();
  G.n = n;
  G.m = m;
  G.eu = parlay::map(U, [](auto p) { return p.first; });
  G.ev = parlay::map(U, [](auto p) { return p.second; });

  // directed entries (vertex, edge id)
  auto dir = parlay::tabulate(2 * m, [&](size_t i) {
    return i < m ? std::make_pair(G.eu[i], (eid)i)
                 : std::make_pair(G.ev[i - m], (eid)(i - m));
  });
  dir = parlay::integer_sort(dir, [](auto p) { return p.first; });

  G.off = parlay::sequence<size_t>(n + 1, 0);
  size_t M2 = 2 * m;
  parlay::parallel_for(0, M2 + 1, [&](size_t i) {
    long cur = (i == M2) ? (long)n : (long)dir[i].first;
    long prev = (i == 0) ? -1 : (long)dir[i - 1].first;
    for (long v = prev + 1; v <= cur; v++) G.off[v] = i;
  });
  G.adj_e = parlay::map(dir, [](auto p) { return p.second; });
  G.nbr = parlay::tabulate(M2, [&](size_t i) {
    return G.other(dir[i].second, dir[i].first);
  });
  if (n > 0)
    G.max_deg = (vid)parlay::reduce(
        parlay::tabulate(n, [&](vid v) { return G.deg(v); }),
        parlay::maxm<size_t>());
  return G;
}

}  // namespace ec
