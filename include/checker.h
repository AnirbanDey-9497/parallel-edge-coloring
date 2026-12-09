// Independent correctness checker. Uses only the graph and the color array,
// not the ColorState tables, so it also catches bookkeeping bugs.
#pragma once

#include <string>

#include "graph.h"

namespace ec {

struct CheckResult {
  bool ok = false;
  size_t uncolored = 0;
  size_t conflicts = 0;     // pairs of same-colored edges at a vertex
  int32_t max_color = -1;
  size_t num_colors = 0;    // distinct colors used
  std::string msg;
};

// limit: max allowed number of colors (e.g. Δ+1), or 0 for no limit
inline CheckResult check_coloring(const Graph& G, const parlay::sequence<int32_t>& col,
                                  size_t limit = 0) {
  CheckResult r;
  r.uncolored = parlay::count_if(col, [](int32_t c) { return c < 0; });
  r.max_color = G.m ? parlay::reduce(col, parlay::maxm<int32_t>()) : -1;
  auto bad = parlay::tabulate(G.n, [&](vid v) {
    std::vector<int32_t> cs;
    cs.reserve(G.deg(v));
    for (size_t i = G.off[v]; i < G.off[v + 1]; i++) {
      int32_t c = col[G.adj_e[i]];
      if (c >= 0) cs.push_back(c);
    }
    std::sort(cs.begin(), cs.end());
    size_t b = 0;
    for (size_t i = 1; i < cs.size(); i++) b += (cs[i] == cs[i - 1]);
    return b;
  });
  r.conflicts = parlay::reduce(bad);
  if (r.max_color >= 0) {
    parlay::sequence<uint8_t> used(r.max_color + 1, 0);
    parlay::parallel_for(0, G.m, [&](size_t e) {
      if (col[e] >= 0 && !used[col[e]]) used[col[e]] = 1;  // benign race
    });
    r.num_colors = parlay::count(used, (uint8_t)1);
  }
  r.ok = r.uncolored == 0 && r.conflicts == 0 &&
         (limit == 0 || (size_t)(r.max_color + 1) <= limit);
  if (r.uncolored) r.msg += std::to_string(r.uncolored) + " uncolored; ";
  if (r.conflicts) r.msg += std::to_string(r.conflicts) + " conflicts; ";
  if (limit && (size_t)(r.max_color + 1) > limit)
    r.msg += "uses color " + std::to_string(r.max_color) + " > limit " +
             std::to_string(limit - 1) + "; ";
  if (r.ok) r.msg = "OK";
  return r;
}

}  // namespace ec
