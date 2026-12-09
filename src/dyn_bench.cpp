// dyn_bench: batch-dynamic (Δ+1)-edge coloring by local repair.
//
// Sliding-window workload: a random fraction of the edges is held out; the
// rest is colored statically. Then, for each batch size b, repeatedly:
//   delete b random present edges, insert b held-out edges (deleted edges go
//   back to the held-out pool), and restore a valid (Δ'+1)-coloring by
//     1. rebuilding the CSR graph               (t_build)
//     2. carrying over the old colors, and stripping colors > Δ' if Δ shrank
//                                               (t_transfer)
//     3. repairing only the uncolored edges with the parallel repair loop
//                                               (t_repair)
// and compare against recoloring the new graph from scratch (t_static).
// Deletions never break a proper coloring; insertions add uncolored edges.
// Three speedups vs recoloring from scratch are reported:
//   repair-only  t_static / t_repair: the algorithmic work of local repair
//   local        t_static / (t_transfer + t_repair)
//   with build   t_static / (t_build + t_transfer + t_repair): what this
//                rebuild-based implementation actually achieves. A truly
//                dynamic graph structure would remove most of t_build and
//                t_transfer (both O(m) here).
//
//   dyn_bench (-i FILE | -g SPEC) [--hold F] [--batches B1,B2,...] [--rounds R]
//             [--static ALGO] [--repair OPTS] [--csv OUT] [--seed S]
//   --repair: rand-fg (default), rand, det-fg, det, ... (same suffixes as par-*)
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "algorithms.h"
#include "graph_io.h"

using namespace ec;
using Edge = std::pair<vid, vid>;

static std::vector<std::string> split(const std::string& s, char d) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, d)) if (!x.empty()) out.push_back(x);
  return out;
}

int main(int argc, char** argv) {
  std::string in, gen, csv, static_algo = "hybrid-rand-fg", repair = "rand-fg";
  std::string batches = "1000,10000,100000,1000000";
  double hold = 0.1;
  int rounds = 5;
  uint64_t seed = 1;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; exit(2); }
      return argv[++i];
    };
    if (a == "-i") in = val();
    else if (a == "-g") gen = val();
    else if (a == "--hold") hold = std::stod(val());
    else if (a == "--batches") batches = val();
    else if (a == "--rounds") rounds = std::stoi(val());
    else if (a == "--static") static_algo = val();
    else if (a == "--repair") repair = val();
    else if (a == "--csv") csv = val();
    else if (a == "--seed") seed = std::stoull(val());
    else { std::cerr << "unknown option " << a << "\n"; return 2; }
  }
  if (in.empty() == gen.empty()) {
    std::cerr << "usage: dyn_bench (-i FILE | -g SPEC) [--hold F] [--batches B,...] [--rounds R]\n"
                 "                 [--static ALGO] [--repair rand-fg|rand|det-fg|...] [--csv OUT]\n";
    return 2;
  }
  bool hyb;
  RepairOpts ro;
  if (!is_repair_algo("par-" + repair, hyb, ro)) { std::cerr << "bad --repair\n"; return 2; }
  ro.seed = seed;

  Graph G0 = in.empty() ? make_graph(gen) : load_graph(in);
  std::string gname = G0.name;
  size_t threads = parlay::num_workers();
  // random split: held-out pool vs initial graph
  auto all = parlay::tabulate(G0.m, [&](size_t e) {
    return std::make_pair(splitmix_salt(seed, e), Edge{G0.eu[e], G0.ev[e]});
  });
  parlay::sort_inplace(all);
  size_t h = (size_t)(hold * G0.m);
  std::vector<Edge> pool(h);
  parlay::parallel_for(0, h, [&](size_t i) { pool[i] = all[i].second; });
  auto init = parlay::map(all.cut(h, all.size()), [](auto& p) { return p.second; });
  vid n = G0.n;
  G0 = Graph();
  all.clear();

  Graph G = build_graph(init, n);
  Result R0 = run_algorithm(G, static_algo, seed);
  if (!R0.chk.ok) { fprintf(stderr, "initial coloring invalid\n"); return 1; }
  parlay::sequence<int32_t> col = std::move(R0.col);
  fprintf(stderr, "graph %s: n=%u, initial m=%zu Δ=%u, pool=%zu, %zu threads; static %s %.3fs\n",
          gname.c_str(), n, G.m, G.max_deg, pool.size(), threads, static_algo.c_str(), R0.total);

  std::ofstream out;
  if (!csv.empty()) {
    bool exists = std::ifstream(csv).good();
    out.open(csv, std::ios::app);
    if (!exists)
      out << "graph,n,m,delta,threads,repair,batch,round,inserted,deleted,stripped,repaired,"
             "rounds,t_build,t_transfer,t_repair,t_update,t_static,speedup_repair_only,"
             "speedup_local,speedup_with_build,valid\n";
  }
  printf("%9s %3s %9s %8s %8s %9s %9s %9s %9s %9s %8s %8s %8s %s\n", "batch", "rnd", "m", "Δ",
         "repaired", "build(s)", "xfer(s)", "repair(s)", "static(s)", "repair×", "local×",
         "+build×", "rounds", "check");
  bool ok = true;
  size_t pool_pos = 0;
  uint64_t step = 0;
  for (auto& bs : split(batches, ',')) {
    size_t b = std::stoull(bs);
    if (b > pool.size() || b > G.m / 2) { fprintf(stderr, "skip batch %zu (too large)\n", b); continue; }
    for (int r = 0; r < rounds; r++, step++) {
      // choose deletions: b distinct random present edges
      auto del = parlay::sequence<uint8_t>(G.m, 0);
      {
        auto keys = parlay::tabulate(G.m, [&](size_t e) {
          return std::make_pair(splitmix_salt(seed * 977 + step, e), (eid)e);
        });
        auto pick = parlay::sort(keys);
        parlay::parallel_for(0, b, [&](size_t i) { del[pick[i].second] = 1; });
      }
      // insertions: next b edges of the pool (circular)
      std::vector<Edge> ins(b);
      for (size_t i = 0; i < b; i++) ins[i] = pool[(pool_pos + i) % pool.size()];
      // deleted edges replace the inserted ones in the pool
      auto delE = parlay::map(parlay::pack_index<size_t>(del), [&](size_t e) {
        return Edge{G.eu[e], G.ev[e]};
      });
      for (size_t i = 0; i < b; i++) pool[(pool_pos + i) % pool.size()] = delE[i];
      pool_pos = (pool_pos + b) % pool.size();

      Timer t;
      auto keep = parlay::pack(parlay::tabulate(G.m, [&](size_t e) { return Edge{G.eu[e], G.ev[e]}; }),
                               parlay::map(del, [](uint8_t d) { return !d; }));
      auto E = parlay::append(keep, parlay::sequence<Edge>(ins.begin(), ins.end()));
      Graph G2 = build_graph(std::move(E), n);
      double t_build = t.next();

      // carry colors over; strip colors above the new palette if Δ shrank
      parlay::sequence<int32_t> c2(G2.m);
      parlay::parallel_for(0, G2.m, [&](size_t e) {
        size_t o = G.find_edge(G2.eu[e], G2.ev[e]);
        c2[e] = o < G.m ? col[o] : NOCOLOR;
      });
      ColorState S(G2);
      S.load(c2);
      size_t stripped = strip_colors(S, (int32_t)G2.max_deg + 1);
      double t_transfer = t.next();

      RepairStats rs = parallel_repair(S, ro);
      double t_repair = t.next();
      CheckResult chk = check_coloring(G2, S.col, G2.max_deg + 1);
      ok &= chk.ok && rs.ok;

      Result Rs = run_algorithm(G2, static_algo, seed + step);
      double t_static = Rs.total;
      double local = t_transfer + t_repair, total = t_build + local;
      printf("%9zu %3d %9zu %8u %8zu %9.4f %9.4f %9.4f %9.4f %9.1f %8.1f %8.1f %8zu %s\n", b, r,
             G2.m, G2.max_deg, rs.repaired, t_build, t_transfer, t_repair, t_static,
             t_static / std::max(t_repair, 1e-9), t_static / local, t_static / total, rs.rounds,
             chk.msg.c_str());
      fflush(stdout);
      if (out.is_open())
        out << gname << "," << n << "," << G2.m << "," << G2.max_deg << "," << threads << ","
            << repair << "," << b << "," << r << "," << b << "," << b << "," << stripped << ","
            << rs.repaired << "," << rs.rounds << "," << t_build << "," << t_transfer << ","
            << t_repair << "," << local << "," << t_static << ","
            << t_static / std::max(t_repair, 1e-9) << "," << t_static / local << ","
            << t_static / total << "," << (chk.ok && rs.ok ? 1 : 0) << "\n";
      G = std::move(G2);
      col = std::move(S.col);
    }
  }
  return ok ? 0 : 1;
}
