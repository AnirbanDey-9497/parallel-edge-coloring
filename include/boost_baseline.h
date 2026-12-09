// Optional baseline: Boost Graph Library's Misra–Gries edge coloring
// (boost/graph/edge_coloring.hpp). Compiled only when Boost is found
// (HAVE_BOOST). Times only the edge_coloring() call, not graph conversion.
#pragma once
#ifdef HAVE_BOOST
#include <chrono>

#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/edge_coloring.hpp>
#include <boost/graph/properties.hpp>

#include "color_state.h"

namespace ec {

inline double boost_misra_gries(ColorState& S) {
  const Graph& G = S.G;
  struct EP { eid id; size_t color; };
  using BG = boost::adjacency_list<boost::vecS, boost::vecS, boost::undirectedS,
                                   boost::no_property, EP>;
  BG g(G.n);
  for (eid e = 0; e < G.m; e++) boost::add_edge(G.eu[e], G.ev[e], EP{e, 0}, g);
  auto t0 = std::chrono::steady_clock::now();
  boost::edge_coloring(g, boost::get(&EP::color, g));
  double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  for (auto [it, end] = boost::edges(g); it != end; ++it) {
    eid e = g[*it].id;
    S.color(e, (int32_t)g[*it].color);
  }
  return t;
}

}  // namespace ec
#endif
