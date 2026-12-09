// flux_bench: what does an edge coloring buy a real face-based solver?
//
// Mimics the finite-volume face loop that motivates edge coloring in CFD
// (e.g. Giuliani & Krivodonova): cells are vertices, faces are edges, each
// face computes a Rusanov flux for the 3D Euler equations from its two cells
// and scatters it into both cells' residuals.
//
// Kernels (each step: zero residual, face loop, explicit update):
//   colored : one parallel loop per color class; a class is a matching, so
//             the scatter needs no atomics. Cost grows with #colors (one
//             barrier + pass per color) and with locality inside classes.
//   atomic  : one parallel loop over all faces with atomic adds.
//   atomic-shuffled : same, faces in random order (locality test).
//   gather  : flux once per face into a buffer, then each cell sums its
//             faces in fixed order: deterministic, no atomics, no coloring.
// repro column: whether repeated runs give bit-identical results.
//   serial  : single-thread reference; every result is validated against it.
//
//   flux_bench (-i FILE | -g SPEC) [-c ALGOS] [--steps S] [--reps R] [--csv OUT]
//
// Output per coloring: colors, coloring time, time/step, speedup vs atomic,
// max relative error vs serial, and break-even steps vs the first coloring
// (how many steps until spending more time on a better coloring pays off).
#include <array>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "algorithms.h"
#include "graph_io.h"

using namespace ec;

constexpr int NV = 5;  // rho, mx, my, mz, E
constexpr double GAMMA = 1.4;

struct Faces {
  parlay::sequence<std::array<double, 3>> nrm;  // unit normal per face (eu -> ev)
};

static inline void rusanov(const double* L, const double* R, const double* n, double* F) {
  auto prim = [&](const double* U, double& un, double& p, double& c) {
    double r = U[0], ir = 1.0 / r;
    double m2 = U[1] * U[1] + U[2] * U[2] + U[3] * U[3];
    p = (GAMMA - 1) * (U[4] - 0.5 * m2 * ir);
    un = (U[1] * n[0] + U[2] * n[1] + U[3] * n[2]) * ir;
    c = std::sqrt(GAMMA * std::fabs(p) * ir);
  };
  double unL, pL, cL, unR, pR, cR;
  prim(L, unL, pL, cL);
  prim(R, unR, pR, cR);
  double FL[NV] = {L[0] * unL, L[1] * unL + pL * n[0], L[2] * unL + pL * n[1],
                   L[3] * unL + pL * n[2], (L[4] + pL) * unL};
  double FR[NV] = {R[0] * unR, R[1] * unR + pR * n[0], R[2] * unR + pR * n[1],
                   R[3] * unR + pR * n[2], (R[4] + pR) * unR};
  double s = std::max(std::fabs(unL) + cL, std::fabs(unR) + cR);
  for (int k = 0; k < NV; k++) F[k] = 0.5 * (FL[k] + FR[k]) - 0.5 * s * (R[k] - L[k]);
}

static inline void atomic_add(double* p, double v) {
  uint64_t* q = reinterpret_cast<uint64_t*>(p);
  uint64_t old = __atomic_load_n(q, __ATOMIC_RELAXED), nw;
  do {
    double d;
    memcpy(&d, &old, 8);
    d += v;
    memcpy(&nw, &d, 8);
  } while (!__atomic_compare_exchange_n(q, &old, nw, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
}

struct Solver {
  const Graph& G;
  Faces F;
  parlay::sequence<double> U0, U, Rr;
  double dt = 1e-4;
  explicit Solver(const Graph& g) : G(g) {
    F.nrm = parlay::tabulate(G.m, [&](size_t e) {
      double a = (splitmix_salt(11, e) >> 11) * (1.0 / 9007199254740992.0) * 2 * M_PI;
      double z = (splitmix_salt(12, e) >> 11) * (2.0 / 9007199254740992.0) - 1;
      double r = std::sqrt(1 - z * z);
      return std::array<double, 3>{r * std::cos(a), r * std::sin(a), z};
    });
    U0 = parlay::sequence<double>(NV * (size_t)G.n);
    parlay::parallel_for(0, G.n, [&](size_t v) {
      double h = (splitmix_salt(13, v) >> 11) * (1.0 / 9007199254740992.0);
      double* u = &U0[NV * v];
      u[0] = 1.0 + 0.2 * h;
      u[1] = 0.1 * (h - 0.5);
      u[2] = 0.05 * h;
      u[3] = -0.05 * h;
      u[4] = 2.5 + 0.5 * h;
    });
    Rr = parlay::sequence<double>(NV * (size_t)G.n, 0.0);
  }
  void reset() { U = U0; }
  template <class FaceLoop>
  void step(FaceLoop face_loop) {
    parlay::parallel_for(0, Rr.size(), [&](size_t i) { Rr[i] = 0; });
    face_loop();
    parlay::parallel_for(0, U.size(), [&](size_t i) { U[i] += dt * Rr[i]; });
  }
  inline void flux_only(eid e, double* f) {
    rusanov(&U[NV * (size_t)G.eu[e]], &U[NV * (size_t)G.ev[e]], F.nrm[e].data(), f);
  }
  inline void face(eid e, double* R, bool atomic) {
    vid a = G.eu[e], b = G.ev[e];
    double f[NV];
    rusanov(&U[NV * (size_t)a], &U[NV * (size_t)b], F.nrm[e].data(), f);
    for (int k = 0; k < NV; k++) {
      if (atomic) {
        atomic_add(&R[NV * (size_t)a + k], -f[k]);
        atomic_add(&R[NV * (size_t)b + k], f[k]);
      } else {
        R[NV * (size_t)a + k] -= f[k];
        R[NV * (size_t)b + k] += f[k];
      }
    }
  }
};

static std::vector<std::string> split(const std::string& s, char d) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, d)) if (!x.empty()) out.push_back(x);
  return out;
}

int main(int argc, char** argv) {
  std::string in, gen, algos = "seq-greedy,greedy,seq-mg,hybrid-rand-fg", csv;
  int steps = 20, reps = 3;
  uint64_t seed = 1;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; exit(2); }
      return argv[++i];
    };
    if (a == "-i") in = val();
    else if (a == "-g") gen = val();
    else if (a == "-c") algos = val();
    else if (a == "--steps") steps = std::stoi(val());
    else if (a == "--reps") reps = std::stoi(val());
    else if (a == "--csv") csv = val();
    else if (a == "--seed") seed = std::stoull(val());
    else { std::cerr << "unknown option " << a << "\n"; return 2; }
  }
  if (in.empty() == gen.empty()) {
    std::cerr << "usage: flux_bench (-i FILE | -g SPEC) [-c ALGOS] [--steps S] [--reps R] [--csv OUT]\n";
    return 2;
  }
  Graph G = in.empty() ? make_graph(gen) : load_graph(in);
  size_t threads = parlay::num_workers();
  fprintf(stderr, "graph %s: n=%u m=%zu Δ=%u, %d steps, %zu threads\n", G.name.c_str(), G.n,
          G.m, G.max_deg, steps, threads);
  Solver S(G);

  // serial reference
  S.reset();
  Timer t;
  for (int s = 0; s < steps; s++) {
    std::fill(S.Rr.begin(), S.Rr.end(), 0.0);
    for (eid e = 0; e < G.m; e++) S.face(e, S.Rr.data(), false);
    for (size_t i = 0; i < S.U.size(); i++) S.U[i] += S.dt * S.Rr[i];
  }
  double serial_step = t.next() / steps;
  auto Uref = S.U;
  auto max_err = [&]() {
    return parlay::reduce(parlay::tabulate(S.U.size(), [&](size_t i) {
      return std::fabs(S.U[i] - Uref[i]) / std::max(1.0, std::fabs(Uref[i]));
    }), parlay::maxm<double>());
  };
  bool last_repro = true;  // were all reps bit-identical?
  auto best_of = [&](auto face_loop) {
    double best = 1e100;
    parlay::sequence<double> first;
    last_repro = true;
    for (int r = 0; r < std::max(reps, 2); r++) {
      S.reset();
      S.step(face_loop);  // warm-up step (counted in result, not in time)
      S.reset();
      Timer tt;
      for (int s = 0; s < steps; s++) S.step(face_loop);
      best = std::min(best, tt.next() / steps);
      if (r == 0) first = S.U;
      else last_repro &= memcmp(first.data(), S.U.data(), first.size() * sizeof(double)) == 0;
    }
    return best;
  };

  double atomic_step = best_of([&] {
    parlay::parallel_for(0, G.m, [&](size_t e) { S.face((eid)e, S.Rr.data(), true); });
  });
  double atomic_err = max_err();
  bool atomic_repro = last_repro;

  auto perm = parlay::map(parlay::sort(parlay::tabulate(G.m, [&](size_t e) {
    return std::make_pair(splitmix_salt(99, e), (eid)e);
  })), [](auto p) { return p.second; });
  double shuf_step = best_of([&] {
    parlay::parallel_for(0, G.m, [&](size_t i) { S.face(perm[i], S.Rr.data(), true); });
  });
  double shuf_err = max_err();
  bool shuf_repro = last_repro;

  parlay::sequence<double> Fb((size_t)NV * G.m);
  double gather_step = best_of([&] {
    parlay::parallel_for(0, G.m, [&](size_t e) { S.flux_only((eid)e, &Fb[NV * e]); });
    parlay::parallel_for(0, G.n, [&](size_t v) {
      for (int k = 0; k < NV; k++) {
        double sm = 0;
        for (size_t i = G.off[v]; i < G.off[v + 1]; i++) {
          eid e = G.adj_e[i];
          double x = Fb[NV * (size_t)e + k];
          sm += (G.eu[e] == (vid)v) ? -x : x;
        }
        S.Rr[NV * v + k] += sm;
      }
    }, 256);
  });
  double gather_err = max_err();
  bool gather_repro = last_repro;

  std::ofstream out;
  if (!csv.empty()) {
    bool exists = std::ifstream(csv).good();
    out.open(csv, std::ios::app);
    if (!exists)
      out << "graph,n,m,delta,threads,kernel,coloring,colors,color_time_s,step_s,"
             "speedup_vs_atomic,max_rel_err,breakeven_steps,bitwise_repro\n";
  }
  printf("%-18s %7s %10s %11s %10s %10s %14s %6s\n", "kernel", "colors", "color(s)", "step(ms)",
         "vs atomic", "max err", "breakeven", "repro");
  auto pline = [&](const std::string& k, double st, double err, bool rp) {
    printf("%-18s %7s %10s %11.3f %10.2f %10.1e %14s %6s\n", k.c_str(), "-", "-", st * 1e3,
           atomic_step / st, err, "-", rp ? "yes" : "NO");
  };
  pline("serial", serial_step, 0.0, true);
  pline("atomic", atomic_step, atomic_err, atomic_repro);
  pline("atomic-shuffled", shuf_step, shuf_err, shuf_repro);
  pline("gather", gather_step, gather_err, gather_repro);
  auto row = [&](const std::string& kern, const std::string& col, size_t K, double ct, double st,
                 double err, double be, bool rp) {
    if (out.is_open())
      out << G.name << "," << G.n << "," << G.m << "," << G.max_deg << "," << threads << ","
          << kern << "," << col << "," << K << "," << ct << "," << st << "," << atomic_step / st
          << "," << err << "," << be << "," << (rp ? 1 : 0) << "\n";
  };
  row("serial", "-", 0, 0, serial_step, 0, -1, true);
  row("atomic", "-", 0, 0, atomic_step, atomic_err, -1, atomic_repro);
  row("atomic-shuffled", "-", 0, 0, shuf_step, shuf_err, -1, shuf_repro);
  row("gather", "-", 0, 0, gather_step, gather_err, -1, gather_repro);
  bool ok = atomic_err < 1e-9 && shuf_err < 1e-9 && gather_err < 1e-9;

  double base_ct = -1, base_st = -1;
  for (auto& algo : split(algos, ',')) {
    Result R = run_algorithm(G, algo, seed);
    if (!R.chk.ok) { fprintf(stderr, "%s: invalid coloring\n", algo.c_str()); ok = false; continue; }
    size_t K = R.chk.max_color + 1;
    // color classes, edge-id order inside each class (locality)
    auto byc = parlay::integer_sort(parlay::iota<eid>(G.m), [&](eid e) { return (size_t)R.col[e]; });
    parlay::sequence<size_t> off(K + 1, 0);
    parlay::parallel_for(0, G.m + 1, [&](size_t i) {
      long cur = i == G.m ? (long)K : R.col[byc[i]];
      long prev = i == 0 ? -1 : R.col[byc[i - 1]];
      for (long k = prev + 1; k <= cur; k++) off[k] = i;
    });
    double st = best_of([&] {
      for (size_t k = 0; k < K; k++)
        parlay::parallel_for(off[k], off[k + 1], [&](size_t i) { S.face(byc[i], S.Rr.data(), false); });
    });
    double err = max_err();
    if (err > 1e-9) { fprintf(stderr, "%s: result differs from serial (%.2e)\n", algo.c_str(), err); ok = false; }
    double be = -1;
    if (base_st < 0) { base_ct = R.total; base_st = st; }
    else if (st < base_st) be = (R.total - base_ct) / (base_st - st);
    char bes[32] = "-";
    if (be >= 0) snprintf(bes, sizeof bes, "%.0f", std::max(0.0, be));
    printf("%-18s %7zu %10.4f %11.3f %10.2f %10.1e %14s %6s\n", ("colored/" + algo).c_str(), K,
           R.total, st * 1e3, atomic_step / st, err, bes, last_repro ? "yes" : "NO");
    fflush(stdout);
    row("colored", algo, K, R.total, st, err, be, last_repro);
  }
  return ok ? 0 : 1;
}
