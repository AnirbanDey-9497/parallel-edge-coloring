// ecolor: driver for (Δ+1)-edge coloring experiments.
//
//   ecolor (-i FILE | -g SPEC) [-a ALGOS] [-r REPS] [--csv OUT] [--rounds OUT]
//          [--hist OUT] [--perf] [--seed S] [--prefix P] [--save-bin OUT]
//
//   FILE : SNAP edge list (.txt), MatrixMarket (.mtx), tet list (.tet), any of
//          these gzipped (.gz), "-" for an edge list on stdin, or .bin
//   --name N : graph name used in output (e.g. for stdin input)
//   SPEC : tet:NX,NY,NZ | grid:X,Y[,Z] | rmat:SCALE,EF[,SEED] | er:N,M[,SEED]
//   ALGOS: comma list (see include/algorithms.h), "all", or "list" to print them
//   --perf : hardware counters (cycles, instructions, cache refs/misses, L1D misses)
//   --hist : fan / path length histograms (log2 buckets) per run
//   --tag T: append T to algorithm names in CSV output (label ablations)
//   threads: set PARLAY_NUM_THREADS
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "algorithms.h"
#include "graph_io.h"

using namespace ec;

static std::vector<std::string> split(const std::string& s, char d) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, d)) if (!x.empty()) out.push_back(x);
  return out;
}

static std::ofstream open_csv(const std::string& fn, const std::string& header) {
  std::ofstream f;
  if (fn.empty()) return f;
  bool exists = std::ifstream(fn).good();
  f.open(fn, std::ios::app);
  if (!exists) f << header << "\n";
  return f;
}

int main(int argc, char** argv) {
  std::string in, gen, algos = "all", csv, rounds_csv, hist_csv, save_bin, tag, name;
  int reps = 1;
  uint64_t seed = 1;
  size_t prefix = 0;
  bool perf = false;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; exit(2); }
      return argv[++i];
    };
    if (a == "-i") in = val();
    else if (a == "-g") gen = val();
    else if (a == "-a") algos = val();
    else if (a == "-r") reps = std::stoi(val());
    else if (a == "--csv") csv = val();
    else if (a == "--rounds") rounds_csv = val();
    else if (a == "--hist") hist_csv = val();
    else if (a == "--perf") perf = true;
    else if (a == "--seed") seed = std::stoull(val());
    else if (a == "--prefix") prefix = std::stoull(val());
    else if (a == "--save-bin") save_bin = val();
    else if (a == "--tag") tag = val();
    else if (a == "--name") name = val();
    else { std::cerr << "unknown option " << a << "\n"; return 2; }
  }
  if (algos == "list") {
    for (auto& a : all_algorithms()) printf("%s\n", a.c_str());
    return 0;
  }
  if (in.empty() == gen.empty()) {
    std::cerr << "usage: ecolor (-i FILE | -g SPEC) [-a ALGOS|all|list] [-r REPS] [--csv OUT]\n"
                 "       [--rounds OUT] [--hist OUT] [--perf] [--seed S] [--prefix P]\n"
                 "       [--save-bin OUT]\n";
    return 2;
  }

  Timer t;
  Graph G = in.empty() ? make_graph(gen) : load_graph(in);
  if (!name.empty()) G.name = name;
  double load_t = t.next();
  if (!save_bin.empty()) ec::save_bin(G, save_bin);
  size_t threads = parlay::num_workers();
  fprintf(stderr, "graph %s: n=%u m=%zu Δ=%u  (loaded in %.2fs, %zu threads)\n",
          G.name.c_str(), G.n, G.m, G.max_deg, load_t, threads);

  std::vector<std::string> list = algos == "all" ? all_algorithms() : split(algos, ',');

  std::string hdr = "graph,n,m,delta,algo,threads,rep,time_s,greedy_s,repair_s,colors,"
                    "max_color_plus1,valid,greedy_rounds,greedy_colors,stripped,rounds,"
                    "repaired,attempts,avg_footprint,max_footprint,avg_fan,max_fan,"
                    "avg_path,max_path,peak_rss_mb";
  for (int i = 0; i < PerfCounters::NEV; i++) hdr += std::string(",") + PerfCounters::name(i);
  auto out = open_csv(csv, hdr);
  auto rout = open_csv(rounds_csv, "graph,algo,threads,round,prefix,winners");
  auto hout = open_csv(hist_csv, "graph,delta,algo,threads,kind,bucket_lo,bucket_hi,count");

  printf("%-18s %9s %9s %9s %7s %8s %9s %7s %7s %s\n", "algo", "time(s)", "greedy", "repair",
         "colors", "rounds", "repaired", "avgfan", "avgpath", "check");
  bool all_ok = true;
  for (auto& algo : list) {
    for (int r = 0; r < reps; r++) {
      Result R;
      try {
        R = run_algorithm(G, algo, seed + r, prefix, perf);
      } catch (std::exception& ex) {
        fprintf(stderr, "%s: %s\n", algo.c_str(), ex.what());
        all_ok = false;
        break;
      }
      all_ok &= R.chk.ok;
      double avg_fp = R.rs.attempts ? (double)R.rs.footprint_sum / R.rs.attempts : 0;
      double avg_fan = R.mg.steps ? (double)R.mg.fan_sum / R.mg.steps : 0;
      double avg_path = R.mg.steps ? (double)R.mg.path_sum / R.mg.steps : 0;
      size_t rounds = R.greedy_rounds && !R.rs.rounds ? R.greedy_rounds : R.rs.rounds;
      printf("%-18s %9.4f %9.4f %9.4f %7zu %8zu %9zu %7.2f %7.2f %s\n", algo.c_str(), R.total,
             R.greedy_t, R.repair_t, R.chk.num_colors, rounds, R.rs.repaired, avg_fan,
             avg_path, R.chk.msg.c_str());
      if (perf && R.perf[0] >= 0)
        printf("%18s cycles=%.3g instr=%.3g cache_miss=%.3g l1d_miss=%.3g\n", "", (double)R.perf[0],
               (double)R.perf[1], (double)R.perf[3], (double)R.perf[4]);
      fflush(stdout);
      std::string label = algo + tag;
      if (out.is_open()) {
        out << G.name << "," << G.n << "," << G.m << "," << G.max_deg << "," << label << ","
            << threads << "," << r << "," << R.total << "," << R.greedy_t << ","
            << R.repair_t << "," << R.chk.num_colors << "," << R.chk.max_color + 1 << ","
            << (R.chk.ok ? 1 : 0) << "," << R.greedy_rounds << "," << R.greedy_colors << ","
            << R.stripped << "," << R.rs.rounds << "," << R.rs.repaired << ","
            << R.rs.attempts << "," << avg_fp << "," << R.rs.max_footprint << "," << avg_fan
            << "," << R.mg.fan_max << "," << avg_path << "," << R.mg.path_max << ","
            << peak_rss_mb();
        for (auto v : R.perf) out << "," << v;
        out << "\n";
        out.flush();
      }
      if (r == 0 && rout.is_open())
        for (size_t i = 0; i < R.rs.prefix_per_round.size(); i++)
          rout << G.name << "," << label << "," << threads << "," << i << ","
               << R.rs.prefix_per_round[i] << "," << R.rs.winners_per_round[i] << "\n";
      if (r == 0 && hout.is_open() && R.mg.steps)
        for (int b = 0; b < HBUCKETS; b++)
          for (int kind = 0; kind < 2; kind++) {
            size_t c = kind ? R.mg.path_h[b] : R.mg.fan_h[b];
            if (!c) continue;
            size_t lo = b ? (1ULL << (b - 1)) : 0, hi = b ? (1ULL << b) - 1 : 0;
            hout << G.name << "," << G.max_deg << "," << label << "," << threads << ","
                 << (kind ? "path" : "fan") << "," << lo << "," << hi << "," << c << "\n";
          }
    }
  }
  return all_ok ? 0 : 1;
}
