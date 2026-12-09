// flux_gpu: the face-flux benchmark on a GPU (A100 / H100), with tunable
// work per face.
//
// Same mesh, physics and colorings as flux_bench (CPU). Face-loop strategies:
//   atomic           one kernel per step, atomicAdd on doubles
//   atomic-shuffled  same, faces in random order (tests the locality hypothesis)
//   gather-buffer    flux once per face into a buffer, each cell sums its faces
//                    in fixed order: deterministic, no atomics, no coloring
//   gather-recompute each cell recomputes its faces' fluxes: deterministic,
//                    2x flux work, no buffer
//   colored/<algo>   one launch per color class, plain stores: deterministic
// Reproducibility: each kernel's validation run is done twice and the two
// results compared bit for bit (bitwise_repro = 1 if identical).
// --dofs P1,P2,... sets the basis size P (5P values per cell; P = 1 is the
// finite-volume kernel, larger P mimics high-order DG, see flux_physics.h).
// For every P, each kernel is first validated against a serial CPU reference
// over --vsteps steps, then timed over --steps steps (best of --reps).
//
//   flux_gpu (-i FILE | -g SPEC) [-c ALGOS] [--dofs 1,2,4,8,10] [--steps S]
//            [--vsteps V] [--reps R] [--csv OUT]
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "algorithms.h"
#include "flux_gpu.h"
#include "flux_physics.h"
#include "graph_io.h"

using namespace ec;

static std::vector<std::string> split(const std::string& s, char d) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, d)) if (!x.empty()) out.push_back(x);
  return out;
}

// serial CPU reference for basis size P
template <int P>
static void cpu_ref_p(const Graph& G, const parlay::sequence<double>& nrm,
                      parlay::sequence<double>& U, int steps) {
  constexpr int W = NV * P;
  parlay::sequence<double> R(U.size());
  for (int s = 0; s < steps; s++) {
    std::fill(R.begin(), R.end(), 0.0);
    double g[W];
    for (size_t e = 0; e < G.m; e++) {
      size_t a = G.eu[e], b = G.ev[e];
      dg_face<P>(&U[W * a], &U[W * b], &nrm[3 * e], g);
      for (int k = 0; k < W; k++) { R[W * a + k] -= g[k]; R[W * b + k] += g[k]; }
    }
    for (size_t i = 0; i < U.size(); i++) U[i] += DT * R[i];
  }
}

static bool cpu_ref(int P, const Graph& G, const parlay::sequence<double>& nrm,
                    parlay::sequence<double>& U, int steps) {
  switch (P) {
    case 1: cpu_ref_p<1>(G, nrm, U, steps); return true;
    case 2: cpu_ref_p<2>(G, nrm, U, steps); return true;
    case 4: cpu_ref_p<4>(G, nrm, U, steps); return true;
    case 6: cpu_ref_p<6>(G, nrm, U, steps); return true;
    case 8: cpu_ref_p<8>(G, nrm, U, steps); return true;
    case 10: cpu_ref_p<10>(G, nrm, U, steps); return true;
    default: return false;
  }
}

int main(int argc, char** argv) {
  std::string in, gen, algos = "greedy,seq-greedy,greedy-jp-id,seq-mg,hybrid-rand-fg", csv;
  std::string dofs = "1";
  int steps = 50, vsteps = 2, reps = 3;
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
    else if (a == "--dofs") dofs = val();
    else if (a == "--steps") steps = std::stoi(val());
    else if (a == "--vsteps") vsteps = std::stoi(val());
    else if (a == "--reps") reps = std::stoi(val());
    else if (a == "--csv") csv = val();
    else if (a == "--seed") seed = std::stoull(val());
    else { std::cerr << "unknown option " << a << "\n"; return 2; }
  }
  if (in.empty() == gen.empty()) {
    std::cerr << "usage: flux_gpu (-i FILE | -g SPEC) [-c ALGOS] [--dofs 1,2,4,8,10] [--steps S]\n"
                 "                [--vsteps V] [--reps R] [--csv OUT]\n";
    return 2;
  }
  Graph G = in.empty() ? make_graph(gen) : load_graph(in);
  const size_t n = G.n, m = G.m;

  // cell -> incident faces (CSR, fixed order) for the gather kernels
  parlay::sequence<int64_t> csr_off(n + 1);
  parlay::parallel_for(0, n + 1, [&](size_t v) { csr_off[v] = (int64_t)G.off[v]; });
  parlay::sequence<uint32_t> csr_adj = parlay::map(G.adj_e, [](eid e) { return (uint32_t)e; });
  // random face permutation for the shuffled-atomic locality test
  auto shuffled = parlay::map(parlay::sort(parlay::tabulate(m, [&](size_t e) {
    return std::make_pair(splitmix_salt(99, e), (uint32_t)e);
  })), [](auto p) { return p.second; });

  parlay::sequence<double> nrm(3 * m);
  parlay::parallel_for(0, m, [&](size_t e) {
    double a = (splitmix_salt(11, e) >> 11) * (1.0 / 9007199254740992.0) * 2 * M_PI;
    double z = (splitmix_salt(12, e) >> 11) * (2.0 / 9007199254740992.0) - 1;
    double r = std::sqrt(1 - z * z);
    nrm[3 * e] = r * std::cos(a);
    nrm[3 * e + 1] = r * std::sin(a);
    nrm[3 * e + 2] = z;
  });

  // colorings once per mesh: color classes as (order, offsets)
  struct Col { std::string algo; size_t K; double t; parlay::sequence<uint32_t> order; std::vector<int64_t> off; };
  std::vector<Col> cols;
  bool ok = true;
  for (auto& algo : split(algos, ',')) {
    Result R = run_algorithm(G, algo, seed);
    if (!R.chk.ok) { fprintf(stderr, "%s: invalid coloring\n", algo.c_str()); ok = false; continue; }
    Col c;
    c.algo = algo;
    c.K = R.chk.max_color + 1;
    c.t = R.total;
    c.order = parlay::integer_sort(parlay::iota<uint32_t>(m), [&](uint32_t e) { return (size_t)R.col[e]; });
    c.off.assign(c.K + 1, 0);
    for (size_t e = 0; e < m; e++) c.off[R.col[e] + 1]++;
    for (size_t k = 0; k < c.K; k++) c.off[k + 1] += c.off[k];
    cols.push_back(std::move(c));
  }

  std::ofstream out;
  if (!csv.empty()) {
    bool exists = std::ifstream(csv).good();
    out.open(csv, std::ios::app);
    if (!exists)
      out << "graph,n,m,delta,device,dofs,kernel,coloring,colors,color_time_s,step_ms,"
             "speedup_vs_atomic,max_rel_err,bitwise_repro,skipped\n";
  }

  for (auto& ps : split(dofs, ',')) {
    int P = std::stoi(ps);
    const size_t W = (size_t)NV * P;
    // initial state: mean values as in flux_bench, small higher coefficients
    parlay::sequence<double> U0(W * n, 0.0);
    parlay::parallel_for(0, n, [&](size_t v) {
      double h = (splitmix_salt(13, v) >> 11) * (1.0 / 9007199254740992.0);
      double base[NV] = {1.0 + 0.2 * h, 0.1 * (h - 0.5), 0.05 * h, -0.05 * h, 2.5 + 0.5 * h};
      for (int k = 0; k < NV; k++) {
        U0[W * v + k * P] = base[k];
        for (int p = 1; p < P; p++) U0[W * v + k * P + p] = 1e-3 * (h - 0.5) / p;
      }
    });
    // CPU reference (vsteps steps) and its timing
    parlay::sequence<double> Uref = U0;
    Timer t;
    if (!cpu_ref(P, G, nrm, Uref, vsteps)) { fprintf(stderr, "unsupported P=%d\n", P); return 2; }
    double cpu_ms = t.next() / vsteps * 1e3;

    GpuMesh mesh;
    mesh.n = n;
    mesh.m = m;
    mesh.P = P;
    mesh.eu = G.eu.data();
    mesh.ev = G.ev.data();
    mesh.nrm = nrm.data();
    mesh.U0 = U0.data();
    mesh.csr_off = csr_off.data();
    mesh.csr_adj = csr_adj.data();
    parlay::sequence<double> Ugpu(W * n), Ugpu2(W * n);
    auto max_err = [&]() {
      return parlay::reduce(parlay::tabulate(Ugpu.size(), [&](size_t i) {
        return std::fabs(Ugpu[i] - Uref[i]) / std::max(1.0, std::fabs(Uref[i]));
      }), parlay::maxm<double>());
    };
    // validate twice (vsteps, copy back; compare to CPU and to each other
    // bit for bit), then time (steps, reps, no copy)
    bool repro = false, skipped = false;
    auto measure = [&](GpuRun run, double& ms, double& err, std::string& dev) -> bool {
      GpuResult v, v2;
      v.U = Ugpu.data();
      v2.U = Ugpu2.data();
      GpuRun rv = run;
      rv.steps = vsteps;
      rv.reps = 1;
      if (!gpu_flux_run(mesh, rv, v)) { fprintf(stderr, "GPU error: %s\n", v.err.c_str()); return false; }
      skipped = v.skipped;
      dev = v.device;
      if (skipped) { ms = err = 0; repro = false; return true; }
      if (!gpu_flux_run(mesh, rv, v2)) { fprintf(stderr, "GPU error: %s\n", v2.err.c_str()); return false; }
      err = max_err();
      repro = memcmp(Ugpu.data(), Ugpu2.data(), Ugpu.size() * sizeof(double)) == 0;
      GpuResult r;
      run.steps = steps;
      run.reps = reps;
      if (!gpu_flux_run(mesh, run, r)) { fprintf(stderr, "GPU error: %s\n", r.err.c_str()); return false; }
      ms = r.ms_per_step;
      return true;
    };

    GpuRun ra;
    ra.mode = GPU_ATOMIC;
    double atomic_ms, atomic_err;
    std::string dev;
    if (!measure(ra, atomic_ms, atomic_err, dev)) return 1;
    bool atomic_repro = repro;
    ok &= atomic_err < 1e-9;
    fprintf(stderr, "graph %s: n=%zu m=%zu Δ=%u, P=%d (%zu values/cell), %d steps, GPU %s\n",
            G.name.c_str(), n, m, G.max_deg, P, W, steps, dev.c_str());
    auto row = [&](const std::string& kern, const std::string& col, size_t K, double ct, double ms,
                   double err, bool rp, bool sk) {
      if (out.is_open())
        out << G.name << "," << n << "," << m << "," << G.max_deg << ",\"" << dev << "\"," << W
            << "," << kern << "," << col << "," << K << "," << ct << "," << ms << ","
            << (sk ? 0.0 : atomic_ms / ms) << "," << err << "," << (rp ? 1 : 0) << ","
            << (sk ? 1 : 0) << "\n";
    };
    auto line = [&](const std::string& name, const std::string& K, const std::string& ct, double ms,
                    double err, bool rp, bool sk) {
      if (sk) { printf("%-28s %7s %10s %11s %10s %10s %6s\n", name.c_str(), K.c_str(), ct.c_str(),
                       "skipped", "-", "-", "-"); return; }
      printf("%-28s %7s %10s %11.3f %10.2f %10.1e %6s\n", name.c_str(), K.c_str(), ct.c_str(), ms,
             atomic_ms / ms, err, rp ? "yes" : "NO");
      fflush(stdout);
    };
    printf("values/cell=%zu\n%-28s %7s %10s %11s %10s %10s %6s\n", W, "kernel", "colors", "color(s)",
           "step(ms)", "vs atomic", "max err", "repro");
    printf("%-28s %7s %10s %11.3f %10.2f %10s %6s\n", "cpu-serial", "-", "-", cpu_ms, atomic_ms / cpu_ms, "-", "yes");
    line("gpu-atomic", "-", "-", atomic_ms, atomic_err, atomic_repro, false);
    row("cpu-serial", "-", 0, 0, cpu_ms, 0, true, false);
    row("gpu-atomic", "-", 0, 0, atomic_ms, atomic_err, atomic_repro, false);
    // other uncolored strategies
    struct Alt { const char* name; int mode; };
    for (Alt a : {Alt{"gpu-atomic-shuffled", GPU_ATOMIC_SHUFFLED}, Alt{"gpu-gather-buffer", GPU_GATHER_BUFFER},
                  Alt{"gpu-gather-recompute", GPU_GATHER_RECOMPUTE}}) {
      GpuRun r;
      r.mode = a.mode;
      r.order = shuffled.data();
      double ms, err;
      if (!measure(r, ms, err, dev)) return 1;
      if (!skipped && err > 1e-9) { fprintf(stderr, "%s P=%d: differs from CPU (%.2e)\n", a.name, P, err); ok = false; }
      line(a.name, "-", "-", ms, err, repro, skipped);
      row(a.name, "-", 0, 0, ms, err, repro, skipped);
    }
    for (auto& c : cols) {
      GpuRun rc;
      rc.mode = GPU_COLORED;
      rc.K = (int64_t)c.K;
      rc.off = c.off.data();
      rc.order = c.order.data();
      double ms, err;
      if (!measure(rc, ms, err, dev)) return 1;
      if (!skipped && err > 1e-9) { fprintf(stderr, "%s P=%d: GPU result differs from CPU (%.2e)\n", c.algo.c_str(), P, err); ok = false; }
      char ct[32];
      snprintf(ct, sizeof ct, "%.4f", c.t);
      line("gpu-colored/" + c.algo, std::to_string(c.K), ct, ms, err, repro, skipped);
      row("gpu-colored", c.algo, c.K, c.t, ms, err, repro, skipped);
    }
  }
  return ok ? 0 : 1;
}
