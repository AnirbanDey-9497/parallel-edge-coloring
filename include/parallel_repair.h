// Parallel (Δ+1)-edge coloring by rounds of non-conflicting Misra–Gries
// repairs. This is the loop both Elkin–Khuzman and Fineman–Mohammadi share:
//
//   repeat until no uncolored edges:
//     take a batch of uncolored edges (in priority order)
//     PLAN    each edge computes its fan + cd-path read-only -> footprint
//     RESERVE each edge does write_min(priority) on every footprint item
//     CHECK   an edge wins if it holds all its reservations
//     APPLY   winners run their Misra–Gries step in parallel
//     losers retry next round
//
// Options (RepairOpts):
//   order  Det : deterministic reservations (Blelloch, Fineman, Gibbons, Shun
//                2012) with one fixed pseudo-random order -> identical output
//                for every run and thread count.
//          Rand: fresh random priorities every round (Luby-style).
//   grain  Vertex: footprint = set of vertices. Winners are vertex-disjoint.
//                A hub admits only one repair per round -> >= Δ rounds.
//          Color : footprint = set of (vertex, color) pairs (see
//                mg_plan_fine). Winners may share a vertex if they touch
//                different colors there; per-vertex spinlocks protect the
//                hash tables during APPLY.
//   pick_mode  : (color grain) how free colors are chosen: smallest (-sf,
//                ablation), offset-random (default), uniform (-up).
//   sort_batch : process each batch in edge-id (memory) order instead of
//                priority order. Priorities are unchanged, so the set of
//                winners is the same; only cache locality changes.
//   prefix : batch size; 0 = adaptive (double when >= 50% win, halve when
//            < 25% win), otherwise fixed (huge = everything every round).
//
// The edge with the smallest priority in a batch always wins, so every round
// makes progress.
//
// Note: these are implementation frameworks for the "choose non-conflicting
// repairs" step, not line-by-line implementations of either paper's
// fan-graph / independent-set machinery or their round bounds.
#pragma once

#include <atomic>
#include <limits>
#include <memory>
#include <vector>

#include "misra_gries.h"

namespace ec {

enum class Order { Det, Rand };
enum class Grain { Vertex, Color };

struct RepairOpts {
  Order order = Order::Rand;
  Grain grain = Grain::Vertex;
  bool sort_batch = false;
  int pick_mode = 1;         // color grain: 0 smallest free, 1 offset-random (default), 2 uniform
  uint64_t seed = 1;
  size_t prefix = 0;
  int adapt = 0;             // adaptive batch policy: 0 = grow at >=50% wins (original),
                             // 1 = balanced: grow only at >=90% wins, halve below 50%
};

struct RepairStats {
  size_t rounds = 0;
  size_t attempts = 0;        // total plans computed
  size_t repaired = 0;        // edges colored
  size_t footprint_sum = 0;   // total footprint size over attempts
  size_t max_footprint = 0;
  std::vector<size_t> prefix_per_round, winners_per_round;
  bool ok = true;
};

// Concurrent open-addressing table: (vertex,color) key -> min priority.
struct PairTable {
  static constexpr uint64_t EMPTY = std::numeric_limits<uint64_t>::max();
  std::unique_ptr<std::atomic<uint64_t>[]> key, pri;
  size_t cap = 0;
  void ensure(size_t need) {
    if (need <= cap) return;
    size_t c = 1024;
    while (c < need) c <<= 1;
    key.reset(new std::atomic<uint64_t>[c]);
    pri.reset(new std::atomic<uint64_t>[c]);
    parlay::parallel_for(0, c, [&](size_t i) {
      key[i].store(EMPTY, std::memory_order_relaxed);
      pri[i].store(EMPTY, std::memory_order_relaxed);
    });
    cap = c;
  }
  size_t slot(uint64_t k) {
    size_t mk = cap - 1, h = splitmix64(k) & mk;
    while (true) {
      uint64_t cur = key[h].load(std::memory_order_relaxed);
      if (cur == k) return h;
      if (cur == EMPTY) {
        uint64_t exp = EMPTY;
        if (key[h].compare_exchange_strong(exp, k)) return h;
        if (exp == k) return h;
      }
      h = (h + 1) & mk;
    }
  }
  void reserve(size_t s, uint64_t p) {
    uint64_t old = pri[s].load(std::memory_order_relaxed);
    while (p < old && !pri[s].compare_exchange_weak(old, p)) {}
  }
  void clear(size_t s) {
    key[s].store(EMPTY, std::memory_order_relaxed);
    pri[s].store(EMPTY, std::memory_order_relaxed);
  }
};

inline RepairStats parallel_repair(ColorState& S, const RepairOpts& opt) {
  const Graph& G = S.G;
  RepairStats st;
  const bool fine = opt.grain == Grain::Color;

  auto U = parlay::filter(parlay::iota<eid>(G.m), [&](eid e) { return S.col[e] == NOCOLOR; });
  {
    // fixed pseudo-random order (Det ignores the seed)
    uint64_t s = (opt.order == Order::Det) ? 0x5EEDULL : opt.seed;
    auto keyed = parlay::map(U, [&](eid e) { return std::make_pair(splitmix_salt(s, e), e); });
    parlay::sort_inplace(keyed);
    U = parlay::map(keyed, [](auto p) { return p.second; });
  }
  size_t N = U.size();
  if (N == 0) return st;

  constexpr uint64_t FREE = std::numeric_limits<uint64_t>::max();
  std::unique_ptr<std::atomic<uint64_t>[]> res;   // vertex grain
  PairTable tab;                                  // color grain
  std::unique_ptr<VertexLocks> locks;
  if (fine) {
    locks.reset(new VertexLocks(G.n));
  } else {
    res.reset(new std::atomic<uint64_t>[G.n]);
    parlay::parallel_for(0, G.n, [&](vid v) { res[v].store(FREE, std::memory_order_relaxed); });
  }

  parlay::sequence<size_t> carry;   // pending positions into U; position = Det priority
  size_t next = 0;
  size_t P = opt.prefix ? opt.prefix
                        : std::min<size_t>({N, size_t(1) << 26, std::max<size_t>(64, N / 100)});
  parlay::sequence<std::vector<vid>> fp;        // vertex footprints
  parlay::sequence<FinePlan> plans;             // color-grain plans
  parlay::sequence<std::vector<size_t>> slots;  // color-grain table slots

  while (next < N || !carry.empty()) {
    st.rounds++;
    size_t take = std::min(N - next, P > carry.size() ? P - carry.size() : 0);
    auto cur = parlay::append(carry, parlay::iota<size_t>(take));
    parlay::parallel_for(carry.size(), cur.size(), [&](size_t i) { cur[i] += next; });
    next += take;
    size_t k = cur.size();
    if (opt.sort_batch)  // memory order; does not change priorities
      cur = parlay::integer_sort(cur, [&](size_t x) { return (size_t)U[x]; });

    uint64_t rseed = splitmix_salt(opt.seed * 0x77ULL, st.rounds);
    auto prio = [&](size_t i) -> uint64_t {
      if (opt.order == Order::Det) return cur[i];
      return (splitmix_salt(rseed, cur[i]) & ~0xFFFFFFFFULL) | (uint64_t)i;
    };
    auto salt = [&](size_t i) -> uint64_t {
      eid e = U[cur[i]];
      return opt.order == Order::Det ? splitmix_salt(0x5A17ULL, e) : splitmix_salt(rseed, e);
    };

    parlay::sequence<uint8_t> win;
    parlay::sequence<uint8_t> okv(k, 1);
    size_t fsum = 0, fmax = 0;

    if (!fine) {
      if (fp.size() < k) fp.resize(k);
      parlay::parallel_for(0, k, [&](size_t i) {  // PLAN
        fp[i].clear();
        mg_step<false>(S, U[cur[i]], &fp[i]);
        auto& f = fp[i];
        std::sort(f.begin(), f.end());
        f.erase(std::unique(f.begin(), f.end()), f.end());
      }, 1);
      parlay::parallel_for(0, k, [&](size_t i) {  // RESERVE
        uint64_t pr = prio(i);
        for (vid v : fp[i]) {
          uint64_t old = res[v].load(std::memory_order_relaxed);
          while (pr < old && !res[v].compare_exchange_weak(old, pr)) {}
        }
      }, 1);
      win = parlay::tabulate(k, [&](size_t i) -> uint8_t {  // CHECK
        uint64_t pr = prio(i);
        for (vid v : fp[i])
          if (res[v].load(std::memory_order_relaxed) != pr) return 0;
        return 1;
      });
      parlay::parallel_for(0, k, [&](size_t i) {  // APPLY
        if (win[i]) okv[i] = mg_step<true>(S, U[cur[i]]);
      }, 1);
      parlay::parallel_for(0, k, [&](size_t i) {  // RESET
        for (vid v : fp[i]) res[v].store(FREE, std::memory_order_relaxed);
      }, 1);
      auto fsz = parlay::tabulate(k, [&](size_t i) { return fp[i].size(); });
      fsum = parlay::reduce(fsz);
      fmax = parlay::reduce(fsz, parlay::maxm<size_t>());
    } else {
      if (plans.size() < k) { plans.resize(k); slots.resize(k); }
      parlay::parallel_for(0, k, [&](size_t i) {  // PLAN
        okv[i] = mg_plan_fine(S, U[cur[i]], salt(i), plans[i], opt.pick_mode);
      }, 1);
      auto fsz = parlay::tabulate(k, [&](size_t i) { return plans[i].keys.size(); });
      fsum = parlay::reduce(fsz);
      fmax = parlay::reduce(fsz, parlay::maxm<size_t>());
      tab.ensure(2 * fsum + 1);
      parlay::parallel_for(0, k, [&](size_t i) {  // RESERVE
        uint64_t pr = prio(i);
        auto& sl = slots[i];
        sl.resize(plans[i].keys.size());
        for (size_t j = 0; j < sl.size(); j++) {
          sl[j] = tab.slot(plans[i].keys[j]);
          tab.reserve(sl[j], pr);
        }
      }, 1);
      win = parlay::tabulate(k, [&](size_t i) -> uint8_t {  // CHECK
        if (!okv[i]) return 0;
        uint64_t pr = prio(i);
        for (size_t s : slots[i])
          if (tab.pri[s].load(std::memory_order_relaxed) != pr) return 0;
        return 1;
      });
      parlay::parallel_for(0, k, [&](size_t i) {  // APPLY
        if (win[i]) mg_apply_ops(S, plans[i], locks.get());
      }, 1);
      parlay::parallel_for(0, k, [&](size_t i) {  // RESET
        for (size_t s : slots[i]) tab.clear(s);
      }, 1);
    }

    size_t w = parlay::count(win, (uint8_t)1);
    if (parlay::count(okv, (uint8_t)0) > 0) st.ok = false;
    st.attempts += k;
    st.repaired += w;
    st.footprint_sum += fsum;
    st.max_footprint = std::max(st.max_footprint, fmax);
    st.prefix_per_round.push_back(k);
    st.winners_per_round.push_back(w);

    auto lost = parlay::pack(cur, parlay::map(win, [](uint8_t b) { return !b; }));
    if (opt.sort_batch) parlay::sort_inplace(lost);  // keep carry in priority order
    carry = std::move(lost);

    if (!opt.prefix) {
      // cap the adaptive batch so per-round memory stays bounded on
      // billion-edge graphs (plans + reservation table scale with the batch)
      constexpr size_t MAX_BATCH = size_t(1) << 26;
      if (opt.adapt == 1) {
        // balanced: keep wasted (losing) plans under ~10% before growing
        if (10 * w >= 9 * k) P = std::min(std::min(N, MAX_BATCH), 2 * P);
        else if (2 * w < k) P = std::max<size_t>(64, P / 2);
      } else {
        if (2 * w >= k) P = std::min(std::min(N, MAX_BATCH), 2 * P);
        else if (4 * w < k) P = std::max<size_t>(64, P / 2);
      }
    }
    if (!st.ok) break;
  }
  return st;
}

// backwards-compatible signature
inline RepairStats parallel_repair(ColorState& S, Order order, uint64_t seed = 1,
                                   size_t prefix = 0) {
  RepairOpts o;
  o.order = order;
  o.seed = seed;
  o.prefix = prefix;
  return parallel_repair(S, o);
}

}  // namespace ec
