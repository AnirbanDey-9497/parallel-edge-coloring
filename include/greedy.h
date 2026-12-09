// Parallel speculative greedy edge coloring (Gebremedhin–Manne style, applied
// to edges = vertex coloring of the line graph, without building it).
//
// Each round, for all still-uncolored edges in parallel:
//   1. tentative: let w be the endpoint with more uncolored edges and r the
//      edge's rank among them. Start from the r-th smallest color free at w
//      and take the first color from there that is free at both endpoints.
//      This spreads a hub's edges over distinct free colors instead of all
//      trying color 0 (or scanning past committed colors) at once.
//   2. conflicts: at each vertex, among uncolored edges with the same
//      tentative color keep the one with the smallest random priority
//      (re-drawn every round, so conflict chains stay short); others lose.
//   3. commit winners (per vertex, so table writes never race).
// Uses at most deg(u)+deg(v)-1 + start colors per edge; in practice close to
// sequential greedy. Not limited to Δ+1.
#pragma once

#include <limits>
#include <vector>

#include "color_state.h"
#include "graph_io.h"

namespace ec {

struct GreedyStats {
  size_t rounds = 0;
  std::vector<size_t> active_per_round;
};

inline GreedyStats greedy_parallel(ColorState& S, uint64_t seed = 1, bool spread = true) {
  const Graph& G = S.G;
  GreedyStats st;
  size_t m = G.m;
  parlay::sequence<int32_t> tent(m, NOCOLOR);
  parlay::sequence<uint32_t> rank_lo(m, 0), rank_hi(m, 0);  // rank at eu / ev
  parlay::sequence<uint32_t> unc(G.n, 0);
  parlay::sequence<uint8_t> lose(m, 0);
  parlay::sequence<uint8_t> vflag(G.n, 0);
  parlay::sequence<size_t> fl_off(G.n, 0);  // offset of v's free list (active v)

  auto U = parlay::filter(parlay::iota<eid>(m), [&](eid e) { return S.col[e] == NOCOLOR; });
  while (!U.empty()) {
    st.rounds++;
    st.active_per_round.push_back(U.size());

    uint64_t rseed = splitmix64(seed * 0x51ED27ULL + st.rounds);
    auto prio = [&](eid e) { return (splitmix64(rseed ^ e) & ~0xFFFFFFFFULL) | e; };

    // vertices with an uncolored edge
    parlay::parallel_for(0, U.size(), [&](size_t i) {
      vflag[G.eu[U[i]]] = 1;
      vflag[G.ev[U[i]]] = 1;
    });
    auto A = parlay::pack_index<vid>(vflag);
    parlay::parallel_for(0, A.size(), [&](size_t i) { vflag[A[i]] = 0; });

    // ranks of uncolored edges at each active vertex
    parlay::parallel_for(0, A.size(), [&](size_t ai) {
      vid v = A[ai];
      uint32_t r = 0;
      for (size_t i = G.off[v]; i < G.off[v + 1]; i++) {
        eid e = G.adj_e[i];
        if (S.col[e] != NOCOLOR) continue;
        if (G.eu[e] == v) rank_lo[e] = r; else rank_hi[e] = r;
        r++;
      }
      unc[v] = r;
    }, 64);

    // free lists: the unc[v] smallest free colors at each active vertex
    auto sz = parlay::map(A, [&](vid v) { return (size_t)unc[v]; });
    size_t tot = parlay::scan_inplace(sz);
    parlay::sequence<int32_t> fl(tot);
    parlay::parallel_for(0, A.size(), [&](size_t ai) {
      vid v = A[ai];
      fl_off[v] = sz[ai];
      int32_t c = 0;
      for (uint32_t j = 0; j < unc[v]; c++)
        if (S.free_at(v, c)) fl[sz[ai] + j++] = c;
    }, 16);

    // 1. tentative colors
    parlay::parallel_for(0, U.size(), [&](size_t i) {
      eid e = U[i];
      vid a = G.eu[e], b = G.ev[e];
      int32_t c = 0;
      if (spread) {
        bool wa = unc[a] >= unc[b];
        c = fl[fl_off[wa ? a : b] + (wa ? rank_lo[e] : rank_hi[e])];
      }
      while (!(S.free_at(a, c) && S.free_at(b, c))) c++;
      tent[e] = c;
      lose[e] = 0;
    });

    // 2. conflicts among tentative colors at each vertex
    parlay::parallel_for(0, A.size(), [&](size_t ai) {
      vid v = A[ai];
      if (unc[v] < 2) return;
      std::vector<std::pair<int32_t, uint64_t>> t;
      t.reserve(unc[v]);
      for (size_t i = G.off[v]; i < G.off[v + 1]; i++) {
        eid e = G.adj_e[i];
        if (S.col[e] == NOCOLOR) t.push_back({tent[e], prio(e)});
      }
      std::sort(t.begin(), t.end());
      for (size_t i = 1; i < t.size(); i++)
        if (t[i].first == t[i - 1].first)
          __atomic_store_n(&lose[(eid)(t[i].second & 0xFFFFFFFFULL)], (uint8_t)1,
                           __ATOMIC_RELAXED);
    }, 64);

    // 3. commit: tables per vertex, then colors per edge
    parlay::parallel_for(0, A.size(), [&](size_t ai) {
      vid v = A[ai];
      for (size_t i = G.off[v]; i < G.off[v + 1]; i++) {
        eid e = G.adj_e[i];
        if (S.col[e] == NOCOLOR && !lose[e]) S.tab_insert(v, tent[e], e);
      }
    }, 64);
    parlay::parallel_for(0, U.size(), [&](size_t i) {
      eid e = U[i];
      if (!lose[e]) S.col[e] = tent[e];
    });
    U = parlay::filter(U, [&](eid e) { return S.col[e] == NOCOLOR; });
  }
  return st;
}

// Uncolor every edge whose color is >= k (keeps a proper partial coloring
// that only uses colors [0, k)). Returns the number of edges uncolored.
inline size_t strip_colors(ColorState& S, int32_t k) {
  const Graph& G = S.G;
  parlay::parallel_for(0, G.n, [&](vid v) {
    for (size_t i = G.off[v]; i < G.off[v + 1]; i++) {
      eid e = G.adj_e[i];
      if (S.col[e] >= k) S.tab_erase(v, S.col[e]);
    }
  }, 64);
  size_t cnt = parlay::count_if(S.col, [&](int32_t c) { return c >= k; });
  parlay::parallel_for(0, G.m, [&](eid e) {
    if (S.col[e] >= k) S.col[e] = NOCOLOR;
  });
  return cnt;
}

}  // namespace ec

namespace ec {

// Sequential first-fit greedy in edge-id order (classic baseline, <= 2Δ-1).
inline void greedy_sequential(ColorState& S) {
  const Graph& G = S.G;
  for (eid e = 0; e < G.m; e++)
    if (S.col[e] == NOCOLOR) S.color(e, S.first_common_free(G.eu[e], G.ev[e]));
}

// Jones–Plassmann greedy on the line graph, without building it.
// Every edge gets a random priority. At each vertex the incident edges form
// a chain in priority order; an edge may color itself (first-fit) once its
// predecessor at both endpoints is colored. Ready edges never share a
// vertex, so a round colors them all in parallel without conflicts. The
// output equals sequential greedy in priority order (deterministic for a
// seed). Depth is >= Δ: a hub's edges are colored one per round.
// id_order = true uses priority "smaller edge id first", so the output equals
// greedy_sequential exactly (often fewer colors on meshes, but longer
// dependency chains).
inline GreedyStats greedy_jp(ColorState& S, uint64_t seed = 1, bool id_order = false) {
  const Graph& G = S.G;
  GreedyStats st;
  constexpr eid NONE = std::numeric_limits<eid>::max();
  auto pr = [&](eid e) -> uint64_t {
    if (id_order) return ~(uint64_t)e;
    return (splitmix_salt(seed, e) & ~0xFFFFFFFFULL) | e;
  };
  parlay::sequence<eid> succ_lo(G.m, NONE), succ_hi(G.m, NONE);
  parlay::sequence<uint8_t> cnt(G.m, 0);
  // chains: at each vertex sort uncolored incident edges by priority (high first)
  parlay::parallel_for(0, G.n, [&](vid v) {
    std::vector<std::pair<uint64_t, eid>> t;
    for (size_t i = G.off[v]; i < G.off[v + 1]; i++) {
      eid e = G.adj_e[i];
      if (S.col[e] == NOCOLOR) t.push_back({pr(e), e});
    }
    std::sort(t.begin(), t.end(), [](auto& a, auto& b) { return a.first > b.first; });
    for (size_t i = 0; i + 1 < t.size(); i++) {
      eid hi = t[i].second, lo = t[i + 1].second;
      if (G.eu[hi] == v) succ_lo[hi] = lo; else succ_hi[hi] = lo;
      __atomic_add_fetch(&cnt[lo], (uint8_t)1, __ATOMIC_RELAXED);
    }
  }, 16);
  auto F = parlay::filter(parlay::iota<eid>(G.m), [&](eid e) {
    return S.col[e] == NOCOLOR && cnt[e] == 0;
  });
  while (!F.empty()) {
    st.rounds++;
    st.active_per_round.push_back(F.size());
    parlay::parallel_for(0, F.size(), [&](size_t i) {
      eid e = F[i];
      int32_t c = S.first_common_free(G.eu[e], G.ev[e]);
      S.col[e] = c;
      S.tab_insert(G.eu[e], c, e);
      S.tab_insert(G.ev[e], c, e);
    });
    auto nxt = parlay::flatten(parlay::map(F, [&](eid e) {
      parlay::sequence<eid> r;
      for (eid s : {succ_lo[e], succ_hi[e]})
        if (s != NONE && __atomic_sub_fetch(&cnt[s], (uint8_t)1, __ATOMIC_ACQ_REL) == 0)
          r.push_back(s);
      return r;
    }));
    F = std::move(nxt);
  }
  return st;
}

}  // namespace ec
