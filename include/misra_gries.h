// Misra–Gries step: color one uncolored edge with a palette of Δ+1 colors
// using a fan rotation and (if needed) a cd-alternating-path flip.
//
// For edge e = (X, f0):
//   1. Build a fan F = [f0, f1, ..., fk] around X: f_{i+1} is the endpoint of
//      the edge at X whose color d_i is free at f_i. Stop when d_k (free at
//      f_k) is free at X, or the d_k-edge at X goes back into the fan.
//   2. c = a free color at X, d = d_k. If d is not free at X, flip the
//      cd-path that starts at X (so d becomes free at X).
//   3. Find the first w = f_i such that [f0..f_i] is still a fan and d is
//      free at w; rotate the fan prefix and give (X, w) color d.
// Correctness holds for ANY choice of free colors (smallest or random).
//
// Two parallel-safe forms are provided:
//
//  (a) Vertex grain: mg_step<false> computes the footprint (vertex set);
//      mg_step<true> recomputes and applies. Safe if no other thread touches
//      any footprint vertex.
//
//  (b) Color grain: mg_plan_fine() computes, read-only, the full outcome of
//      the step as explicit edge recolorings (ops) plus every (vertex, color)
//      pair whose state it read or will write (keys). mg_apply_ops() replays
//      the ops without re-reading anything. If no other concurrent step
//      touches any of the same (vertex, color) pairs, every fact the plan
//      relied on ("edge E has color k at v" / "k is free at v") is still true,
//      so the replay is exactly a valid Misra–Gries step. Two repairs at the
//      same hub can now run in the same round if they use different colors
//      there. Free colors are picked pseudo-randomly (free_pick) so repairs at
//      a hub do not all pick the same color.
#pragma once

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

#include "color_state.h"

namespace ec {

// ---- statistics: fan / path length histograms, aggregated over threads ----
constexpr int HBUCKETS = 34;  // bucket b holds lengths in [2^(b-1), 2^b), bucket 0 = 0
inline int hbucket(size_t x) { return x == 0 ? 0 : 64 - __builtin_clzll(x); }

struct MGStats {
  size_t steps = 0, fan_sum = 0, path_sum = 0, fan_max = 0, path_max = 0;
  size_t fan_h[HBUCKETS] = {}, path_h[HBUCKETS] = {};
  void add(size_t f, size_t p) {
    steps++;
    fan_sum += f;
    path_sum += p;
    fan_max = std::max(fan_max, f);
    path_max = std::max(path_max, p);
    fan_h[std::min(hbucket(f), HBUCKETS - 1)]++;
    path_h[std::min(hbucket(p), HBUCKETS - 1)]++;
  }
  void merge(const MGStats& o) {
    steps += o.steps;
    fan_sum += o.fan_sum;
    path_sum += o.path_sum;
    fan_max = std::max(fan_max, o.fan_max);
    path_max = std::max(path_max, o.path_max);
    for (int i = 0; i < HBUCKETS; i++) { fan_h[i] += o.fan_h[i]; path_h[i] += o.path_h[i]; }
  }
};

struct MGScratch;
inline std::mutex& mg_registry_lock() { static std::mutex m; return m; }
inline std::vector<MGScratch*>& mg_registry() { static std::vector<MGScratch*> r; return r; }

struct MGScratch {
  std::vector<vid> fan;
  std::vector<eid> fanE;
  std::vector<eid> pathE;
  std::vector<eid> pathSorted;
  std::unordered_set<vid> fanset;
  std::vector<int32_t> newc;
  MGStats stats;
  MGScratch() {
    std::lock_guard<std::mutex> g(mg_registry_lock());
    mg_registry().push_back(this);
  }
};

inline MGScratch& mg_scratch() {
  thread_local MGScratch s;
  return s;
}

inline void mg_stats_reset() {
  std::lock_guard<std::mutex> g(mg_registry_lock());
  for (auto* s : mg_registry()) s->stats = MGStats();
}
inline MGStats mg_stats_collect() {
  std::lock_guard<std::mutex> g(mg_registry_lock());
  MGStats t;
  for (auto* s : mg_registry()) t.merge(s->stats);
  return t;
}

// Pick the "center" X of edge e: the lower-degree endpoint keeps fans short.
inline vid mg_center(const Graph& G, eid e) {
  return G.deg(G.eu[e]) <= G.deg(G.ev[e]) ? G.eu[e] : G.ev[e];
}

// shared fan construction; pick(v, i) returns a free color at v (i = fan index)
template <class Pick, class OnRead>
inline bool build_fan(const ColorState& S, vid X, eid e, MGScratch& sc, Pick pick,
                      OnRead on_read, int32_t& d) {
  const Graph& G = S.G;
  auto& fan = sc.fan;
  auto& fanE = sc.fanE;
  fan.clear();
  fanE.clear();
  sc.fanset.clear();
  fan.push_back(G.other(e, X));
  fanE.push_back(e);
  auto in_fan = [&](vid y) {
    if (fan.size() <= 32) {
      for (vid z : fan) if (z == y) return true;
      return false;
    }
    if (sc.fanset.empty()) sc.fanset.insert(fan.begin(), fan.end());
    return sc.fanset.count(y) > 0;
  };
  while (true) {
    d = pick(fan.back(), fan.size());
    on_read(fan.back(), d);
    on_read(X, d);
    int64_t ex = S.get(X, d);
    if (ex < 0) return true;  // d free at X
    vid y = G.other((eid)ex, X);
    if (in_fan(y)) return false;
    fan.push_back(y);
    if (!sc.fanset.empty()) sc.fanset.insert(y);
    fanE.push_back((eid)ex);
  }
}

// ======================= (a) vertex grain ===================================
template <bool Apply>
inline bool mg_step(ColorState& S, eid e, std::vector<vid>* footprint = nullptr) {
  const Graph& G = S.G;
  MGScratch& sc = mg_scratch();
  vid X = mg_center(G, e);
  auto& fan = sc.fan;
  auto& fanE = sc.fanE;

  int32_t d;
  bool d_free_at_X = build_fan(
      S, X, e, sc, [&](vid v, size_t) { return S.free_color(v); }, [](vid, int32_t) {}, d);
  if (footprint) {
    footprint->push_back(X);
    footprint->insert(footprint->end(), fan.begin(), fan.end());
  }

  int32_t c = S.free_color(X);
  auto& pathE = sc.pathE;
  pathE.clear();
  if (!d_free_at_X) {
    vid cur = X;
    int32_t want = d;
    while (true) {
      int64_t pe = S.get(cur, want);
      if (pe < 0) break;
      pathE.push_back((eid)pe);
      cur = G.other((eid)pe, cur);
      if (footprint) footprint->push_back(cur);
      want = (want == d) ? c : d;
    }
  }
  if (!Apply) return true;
  sc.stats.add(fan.size(), pathE.size());

  for (eid pe : pathE) S.uncolor(pe);
  for (size_t i = 0; i < pathE.size(); i++) S.color(pathE[i], (i % 2 == 0) ? c : d);

  long w = -1;
  for (size_t i = 0; i < fan.size(); i++) {
    if (i > 0 && !S.is_free(fan[i - 1], S.col[fanE[i]])) break;  // prefix no longer a fan
    if (S.is_free(fan[i], d)) { w = (long)i; break; }
  }
  if (w < 0) return false;  // cannot happen for a proper (Δ+1)-partial coloring

  auto& newc = sc.newc;
  newc.resize(w + 1);
  for (long j = 0; j < w; j++) newc[j] = S.col[fanE[j + 1]];
  newc[w] = d;
  for (long j = 1; j <= w; j++) S.uncolor(fanE[j]);
  for (long j = 0; j <= w; j++) S.color(fanE[j], newc[j]);
  return true;
}

// ======================= (b) color grain ====================================
inline uint64_t pkey(vid v, int32_t c) { return ((uint64_t)v << 32) | (uint32_t)c; }

struct FinePlan {
  std::vector<uint64_t> keys;                  // sorted, unique (vertex,color) pairs
  std::vector<std::pair<eid, int32_t>> ops;    // edge -> final color
  size_t fan_len = 0, path_len = 0;
};

// Read-only. Returns false only if the coloring is not a proper partial
// (Δ+1)-coloring (cannot happen).
// pick_mode: how free colors are chosen
//   PICK_SMALLEST : smallest free color (ablation: all repairs at a hub pick
//                   the same color, so they conflict)
//   PICK_OFFSET   : first free color at/after a random start (default; cheap,
//                   but favours free colors that follow long used runs)
//   PICK_UNIFORM  : uniformly random free color (matches the analysis)
enum PickMode : int { PICK_SMALLEST = 0, PICK_OFFSET = 1, PICK_UNIFORM = 2 };

inline int32_t pick_free(const ColorState& S, vid v, uint64_t salt, int mode) {
  if (mode == PICK_SMALLEST) return S.free_color(v);
  if (mode == PICK_UNIFORM) return S.free_pick_uniform(v, salt);
  return S.free_pick(v, salt);
}

inline bool mg_plan_fine(const ColorState& S, eid e, uint64_t salt, FinePlan& P,
                         int pick_mode = PICK_OFFSET) {
  const Graph& G = S.G;
  MGScratch& sc = mg_scratch();
  P.keys.clear();
  P.ops.clear();
  auto read = [&](vid v, int32_t k) { P.keys.push_back(pkey(v, k)); };
  vid X = mg_center(G, e);
  auto& fan = sc.fan;
  auto& fanE = sc.fanE;

  int32_t d;
  bool d_free_at_X = build_fan(
      S, X, e, sc,
      [&](vid v, size_t i) { return pick_free(S, v, splitmix_salt(salt, i), pick_mode); },
      read, d);
  int32_t c = pick_free(S, X, splitmix_salt(salt, 0xC0FFEE), pick_mode);
  read(X, c);

  // cd-path from X, starting with the d-edge at X
  auto& pathE = sc.pathE;
  pathE.clear();
  if (!d_free_at_X) {
    vid cur = X;
    int32_t want = d;
    while (true) {
      read(cur, c);
      read(cur, d);
      int64_t pe = S.get(cur, want);
      if (pe < 0) break;
      pathE.push_back((eid)pe);
      cur = G.other((eid)pe, cur);
      want = (want == d) ? c : d;
    }
  }
  auto& ps = sc.pathSorted;
  ps.assign(pathE.begin(), pathE.end());
  std::sort(ps.begin(), ps.end());
  auto inP = [&](int64_t x) { return x >= 0 && std::binary_search(ps.begin(), ps.end(), (eid)x); };
  auto swp = [&](int32_t k) { return k == c ? d : c; };
  // color of an edge after the (simulated) path flip
  auto colAfter = [&](eid x) { return inP(x) ? swp(S.col[x]) : S.col[x]; };
  // is k free at v after the (simulated) path flip?
  auto freeAfter = [&](vid v, int32_t k) {
    read(v, k);
    if (!d_free_at_X && (k == c || k == d)) {
      int32_t o = swp(k);
      read(v, o);
      int64_t E0 = S.get(v, k), E1 = S.get(v, o);
      bool used = (E0 >= 0 && !inP(E0)) || (E1 >= 0 && inP(E1));
      return !used;
    }
    return S.get(v, k) < 0;
  };

  long w = -1;
  for (size_t i = 0; i < fan.size(); i++) {
    if (i > 0 && !freeAfter(fan[i - 1], colAfter(fanE[i]))) break;
    if (freeAfter(fan[i], d)) { w = (long)i; break; }
  }
  if (w < 0) return false;

  // final colors: rotation of fan prefix overrides the flip for its edges
  for (long j = 0; j < w; j++) P.ops.push_back({fanE[j], colAfter(fanE[j + 1])});
  P.ops.push_back({fanE[w], d});
  for (size_t i = 0; i < pathE.size(); i++) {
    eid pe = pathE[i];
    bool in_prefix = false;
    for (long j = 1; j <= w && !in_prefix; j++) in_prefix = (fanE[j] == pe);
    if (!in_prefix) P.ops.push_back({pe, (i % 2 == 0) ? c : d});
  }
  // writes: old and new color at both endpoints of every changed edge
  for (auto [x, nc] : P.ops) {
    int32_t old = S.col[x];
    for (vid v : {G.eu[x], G.ev[x]}) {
      if (old >= 0) read(v, old);
      read(v, nc);
    }
  }
  std::sort(P.keys.begin(), P.keys.end());
  P.keys.erase(std::unique(P.keys.begin(), P.keys.end()), P.keys.end());
  P.fan_len = fan.size();
  P.path_len = pathE.size();
  return true;
}

// Per-vertex spinlocks guard the hash-table structure while concurrent
// winners write *different* colors at the same vertex.
struct VertexLocks {
  std::unique_ptr<std::atomic<uint8_t>[]> l;
  explicit VertexLocks(size_t n) : l(new std::atomic<uint8_t>[n]) {
    parlay::parallel_for(0, n, [&](size_t i) { l[i].store(0, std::memory_order_relaxed); });
  }
  void lock(vid v) {
    int spins = 0;
    while (l[v].exchange(1, std::memory_order_acquire))
      while (l[v].load(std::memory_order_relaxed))
        if (++spins > 256) { std::this_thread::yield(); spins = 0; }
  }
  void unlock(vid v) { l[v].store(0, std::memory_order_release); }
};

// Replays a plan. locks == nullptr for sequential use.
inline void mg_apply_ops(ColorState& S, const FinePlan& P, VertexLocks* locks) {
  const Graph& G = S.G;
  auto erase = [&](vid v, int32_t k) {
    if (locks) locks->lock(v);
    S.tab_erase(v, k);
    if (locks) locks->unlock(v);
  };
  auto insert = [&](vid v, int32_t k, eid x) {
    if (locks) locks->lock(v);
    S.tab_insert(v, k, x);
    if (locks) locks->unlock(v);
  };
  for (auto [x, nc] : P.ops) {
    int32_t old = S.col[x];
    if (old >= 0) { erase(G.eu[x], old); erase(G.ev[x], old); }
  }
  for (auto [x, nc] : P.ops) {
    S.col[x] = nc;
    insert(G.eu[x], nc, x);
    insert(G.ev[x], nc, x);
  }
  mg_scratch().stats.add(P.fan_len, P.path_len);
}

// ======================= sequential drivers =================================
struct SeqStats { size_t steps = 0; bool ok = true; };

// Classic: edges in id order, smallest free colors.
inline SeqStats misra_gries_sequential(ColorState& S) {
  SeqStats st;
  for (eid e = 0; e < S.G.m; e++)
    if (S.col[e] == NOCOLOR) {
      st.steps++;
      if (!mg_step<true>(S, e)) st.ok = false;
    }
  return st;
}

// Randomized variant: random edge order and random free colors (the
// randomization used by recent fast Vizing algorithms to keep paths short).
inline SeqStats misra_gries_sequential_random(ColorState& S, uint64_t seed) {
  SeqStats st;
  auto order = parlay::sort(parlay::tabulate(S.G.m, [&](eid e) {
    return std::make_pair(splitmix_salt(seed, e), e);
  }));
  FinePlan P;
  for (auto [h, e] : order)
    if (S.col[e] == NOCOLOR) {
      st.steps++;
      if (!mg_plan_fine(S, e, h, P)) { st.ok = false; continue; }
      mg_apply_ops(S, P, nullptr);
    }
  return st;
}

}  // namespace ec
