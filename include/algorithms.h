// Algorithm registry shared by ecolor and flux_bench.
//
//   seq-mg        sequential Misra–Gries (id order, smallest free colors)
//   seq-mg-rand   sequential Misra–Gries, random edge order + random free colors
//   seq-greedy    sequential first-fit greedy (<= 2Δ-1 colors)
//   boost-mg      Boost Graph Library edge_coloring (if built with Boost)
//   greedy        parallel speculative greedy
//   greedy-jp     parallel Jones–Plassmann greedy (same output as seq greedy
//                 in random priority order)
//   greedy-jp-id  Jones–Plassmann in edge-id order (= seq-greedy's output)
//   {par|hybrid}-{det|rand}[-fg][-loc]
//                 parallel Misra–Gries repair loop; hybrid = greedy first,
//                 strip colors > Δ, then repair. -fg = (vertex,color)
//                 reservations, -sf / -up (after -fg) = smallest-free /
//                 uniformly random free colors instead of offset-random ones,
//                 -loc = process batches in memory order.
#pragma once

#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

#include "boost_baseline.h"
#include "checker.h"
#include "color_state.h"
#include "greedy.h"
#include "misra_gries.h"
#include "parallel_repair.h"
#include "perf.h"

namespace ec {

struct Timer {
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  double next() {
    auto t = std::chrono::steady_clock::now();
    double s = std::chrono::duration<double>(t - t0).count();
    t0 = t;
    return s;
  }
};

struct Result {
  std::string algo;
  double total = 0, greedy_t = 0, repair_t = 0;
  size_t greedy_rounds = 0, greedy_colors = 0, stripped = 0;
  RepairStats rs;
  MGStats mg;
  std::vector<long long> perf;
  CheckResult chk;
  parlay::sequence<int32_t> col;
};

inline std::vector<std::string> all_algorithms() {
  std::vector<std::string> a = {"seq-mg", "seq-mg-rand", "seq-greedy"};
#ifdef HAVE_BOOST
  a.push_back("boost-mg");
#endif
  for (auto s : {"greedy", "greedy-jp", "greedy-jp-id", "par-det", "par-rand", "par-det-fg", "par-rand-fg",
                 "par-rand-loc", "par-rand-fg-loc", "par-rand-fg-sf", "par-rand-fg-up", "hybrid-det", "hybrid-rand",
                 "hybrid-det-fg", "hybrid-rand-fg", "hybrid-rand-fg-up", "hybrid-rand-fg-loc",
                 "par-rand-fg-up-ab", "hybrid-rand-fg-up-ab", "par-rand-ab"})
    a.push_back(s);
  return a;
}

inline bool is_repair_algo(const std::string& a, bool& hybrid, RepairOpts& o) {
  std::string s = a;
  if (s.rfind("par-", 0) == 0) { hybrid = false; s = s.substr(4); }
  else if (s.rfind("hybrid-", 0) == 0) { hybrid = true; s = s.substr(7); }
  else return false;
  auto take = [&](const std::string& t) {
    if (s.rfind(t, 0) == 0) { s = s.substr(t.size()); return true; }
    return false;
  };
  if (take("det")) o.order = Order::Det;
  else if (take("rand")) o.order = Order::Rand;
  else return false;
  o.grain = take("-fg") ? Grain::Color : Grain::Vertex;
  if (o.grain == Grain::Color && take("-sf")) o.pick_mode = 0;
  else if (o.grain == Grain::Color && take("-up")) o.pick_mode = 2;
  o.sort_batch = take("-loc");
  if (take("-ab")) o.adapt = 1;
  return s.empty();
}

inline Result run_algorithm(const Graph& G, const std::string& algo, uint64_t seed,
                            size_t prefix = 0, bool measure_perf = false) {
  Result R;
  R.algo = algo;
  ColorState S(G);
  // Boost always colors from scratch, so it ignores a starting partial coloring
  if (!G.init_col.empty() && algo != "boost-mg") S.load(G.init_col);
  int32_t limit = (int32_t)G.max_deg + 1;
  bool needs_limit = true;
  mg_stats_reset();
  PerfCounters pc;
  if (measure_perf) pc.start();
  Timer t;
  bool hybrid;
  RepairOpts ro;
  if (algo == "seq-mg") {
    auto st = misra_gries_sequential(S);
    R.total = R.repair_t = t.next();
    R.rs.repaired = st.steps;
    R.rs.ok = st.ok;
  } else if (algo == "seq-mg-rand") {
    auto st = misra_gries_sequential_random(S, seed);
    R.total = R.repair_t = t.next();
    R.rs.repaired = st.steps;
    R.rs.ok = st.ok;
  } else if (algo == "seq-greedy") {
    greedy_sequential(S);
    R.total = R.greedy_t = t.next();
    needs_limit = false;
  } else if (algo == "boost-mg") {
#ifdef HAVE_BOOST
    R.total = R.repair_t = boost_misra_gries(S);
    t.next();
#else
    throw std::runtime_error("boost-mg: built without Boost");
#endif
  } else if (algo == "greedy") {
    auto gs = greedy_parallel(S, seed);
    R.total = R.greedy_t = t.next();
    R.greedy_rounds = gs.rounds;
    needs_limit = false;
  } else if (algo == "greedy-jp" || algo == "greedy-jp-id") {
    auto gs = greedy_jp(S, seed, algo == "greedy-jp-id");
    R.total = R.greedy_t = t.next();
    R.greedy_rounds = gs.rounds;
    needs_limit = false;
  } else if (is_repair_algo(algo, hybrid, ro)) {
    ro.seed = seed;
    ro.prefix = prefix;
    if (hybrid) {
      auto gs = greedy_parallel(S, seed);
      R.greedy_rounds = gs.rounds;
      R.greedy_colors = G.m ? parlay::reduce(S.col, parlay::maxm<int32_t>()) + 1 : 0;
      R.stripped = strip_colors(S, limit);
      R.greedy_t = t.next();
    }
    R.rs = parallel_repair(S, ro);
    R.repair_t = t.next();
    R.total = R.greedy_t + R.repair_t;
  } else {
    throw std::runtime_error("unknown algorithm " + algo);
  }
  if (measure_perf) R.perf = pc.stop();
  else R.perf.assign(PerfCounters::NEV, -1);
  R.mg = mg_stats_collect();
  R.chk = check_coloring(G, S.col, needs_limit ? limit : 0);
  if (!R.rs.ok) { R.chk.ok = false; R.chk.msg += "step failed; "; }
  R.col = std::move(S.col);
  return R;
}

}  // namespace ec
