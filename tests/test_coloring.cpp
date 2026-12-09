// Correctness tests: every algorithm on many small graphs, including
// class-2 graphs (odd cliques, Petersen, odd cycles) that need exactly Δ+1.
#include <cstdio>
#include <string>
#include <vector>

#include "checker.h"
#include "graph_io.h"
#include "greedy.h"
#include "misra_gries.h"
#include "parallel_repair.h"
#include "algorithms.h"

using namespace ec;

static int failures = 0;

// tables must agree exactly with col[]
static bool tables_consistent(const ColorState& S) {
  const Graph& G = S.G;
  for (vid v = 0; v < G.n; v++) {
    size_t cnt = 0;
    for (size_t i = G.off[v]; i < G.off[v + 1]; i++) {
      eid e = G.adj_e[i];
      if (S.col[e] < 0) continue;
      cnt++;
      if (S.get(v, S.col[e]) != (int64_t)e) return false;
    }
    size_t in_table = 0;
    for (size_t i = S.toff[v]; i < S.toff[v + 1]; i++) in_table += S.tkey[i] != NOCOLOR;
    if (in_table != cnt) return false;
  }
  return true;
}

static Graph from_edges(std::vector<std::pair<vid, vid>> e, const std::string& name) {
  parlay::sequence<std::pair<vid, vid>> E(e.begin(), e.end());
  Graph G = build_graph(std::move(E));
  G.name = name;
  return G;
}

static Graph complete(vid n) {
  std::vector<std::pair<vid, vid>> e;
  for (vid i = 0; i < n; i++)
    for (vid j = i + 1; j < n; j++) e.push_back({i, j});
  return from_edges(e, "K" + std::to_string(n));
}

static Graph cycle(vid n) {
  std::vector<std::pair<vid, vid>> e;
  for (vid i = 0; i < n; i++) e.push_back({i, (i + 1) % n});
  return from_edges(e, "C" + std::to_string(n));
}

static Graph star(vid n) {
  std::vector<std::pair<vid, vid>> e;
  for (vid i = 1; i <= n; i++) e.push_back({0, i});
  return from_edges(e, "star" + std::to_string(n));
}

static Graph petersen() {
  std::vector<std::pair<vid, vid>> e;
  for (vid i = 0; i < 5; i++) {
    e.push_back({i, (i + 1) % 5});
    e.push_back({i, i + 5});
    e.push_back({5 + i, 5 + (i + 2) % 5});
  }
  return from_edges(e, "petersen");
}

static void expect(bool cond, const std::string& what) {
  if (!cond) {
    failures++;
    printf("  FAIL: %s\n", what.c_str());
  }
}

static void test_graph(const Graph& G) {
  size_t limit = G.max_deg + 1;
  std::string tag = G.name + " (n=" + std::to_string(G.n) + " m=" + std::to_string(G.m) +
                    " Δ=" + std::to_string(G.max_deg) + ")";
  // every registered algorithm (the registry runs the checker; Δ+1 limit
  // for everything except the greedy family)
  for (auto& algo : all_algorithms()) {
    if (algo == "boost-mg" && (G.m > 20000 || G.max_deg > 400)) continue;  // Boost is very slow on big Δ
    for (uint64_t seed : {1, 2}) {
      Result R = run_algorithm(G, algo, seed);
      expect(R.chk.ok, tag + " " + algo + " seed " + std::to_string(seed) + ": " + R.chk.msg);
    }
  }
  // table bookkeeping + determinism + batch-size variants of the repair loop
  parlay::sequence<int32_t> det_ref, detfg_ref;
  for (int rep = 0; rep < 2; rep++)
    for (Order o : {Order::Det, Order::Rand})
      for (Grain gr : {Grain::Vertex, Grain::Color})
        for (bool loc : {false, true})
          for (size_t prefix : {(size_t)0, (size_t)1, (size_t)1 << 40}) {
            if (prefix > 1 && G.m > 3000) continue;  // all-at-once is slow on dense graphs
            ColorState S(G);
            RepairOpts ro;
            ro.order = o; ro.grain = gr; ro.sort_batch = loc; ro.seed = 7 + rep; ro.prefix = prefix;
            auto st = parallel_repair(S, ro);
            auto r = check_coloring(G, S.col, limit);
            std::string name = std::string(o == Order::Det ? "det" : "rand") +
                               (gr == Grain::Color ? "-fg" : "") + (loc ? "-loc" : "") +
                               " prefix=" + std::to_string(prefix);
            expect(st.ok && r.ok && tables_consistent(S), tag + " " + name + ": " + r.msg);
            if (o == Order::Det && prefix == 0) {
              auto& ref = gr == Grain::Color ? detfg_ref : det_ref;
              if (ref.empty()) ref = S.col;
              else expect(ref == S.col, tag + " " + name + " not deterministic");
            }
          }
  for (Grain gr : {Grain::Vertex, Grain::Color}) {
    ColorState S(G);
    greedy_parallel(S);
    strip_colors(S, (int32_t)limit);
    expect(tables_consistent(S), tag + " strip consistent");
    RepairOpts ro;
    ro.grain = gr;
    auto st = parallel_repair(S, ro);
    auto r = check_coloring(G, S.col, limit);
    expect(st.ok && r.ok && tables_consistent(S), tag + " hybrid: " + r.msg);
  }
  {  // Jones–Plassmann = sequential first-fit in the same priority order
    ColorState A(G), B(G);
    greedy_jp(A, 5);
    auto order = parlay::sort(parlay::tabulate(G.m, [&](eid e) {
      return std::make_pair(~((splitmix_salt(5, e) & ~0xFFFFFFFFULL) | e), e);
    }));
    for (auto [k, e] : order) B.color(e, B.first_common_free(G.eu[e], G.ev[e]));
    expect(A.col == B.col && tables_consistent(A), tag + " greedy-jp != sequential greedy");
    ColorState C(G), D(G);
    greedy_jp(C, 0, true);
    greedy_sequential(D);
    expect(C.col == D.col, tag + " greedy-jp-id != seq-greedy");
  }
}

int main() {
  std::vector<Graph> gs;
  for (vid n : {2, 3, 4, 5, 6, 7, 9, 12, 17}) gs.push_back(complete(n));
  for (vid n : {3, 5, 8, 11}) gs.push_back(cycle(n));
  gs.push_back(star(1));
  gs.push_back(star(50));
  gs.push_back(petersen());
  gs.push_back(tet_mesh(3, 3, 3));
  gs.push_back(tet_mesh(6, 5, 4));
  gs.push_back(grid(10, 10, 1));
  gs.push_back(grid(5, 6, 7));
  for (uint64_t s = 1; s <= 20; s++) gs.push_back(erdos_renyi(30 + s * 7, 60 + s * 40, s));
  for (uint64_t s = 1; s <= 10; s++) gs.push_back(erdos_renyi(200, 8000, s));  // dense
  for (uint64_t s = 1; s <= 8; s++) gs.push_back(rmat(10, 8, s));              // hubs
  gs.push_back(rmat(14, 16, 42));
  gs.push_back(star(3000));                                                   // one giant hub
  {  // two hubs sharing many leaves (long alternating paths)
    std::vector<std::pair<vid, vid>> e;
    for (vid i = 2; i < 600; i++) { e.push_back({0, i}); e.push_back({1, i}); }
    e.push_back({0, 1});
    gs.push_back(from_edges(e, "twohubs"));
  }

  gs.push_back(trap(20, 50));            // precolored adversarial gadgets
  gs.push_back(circulant(1001, 8));      // odd circulant: class 2
  gs.push_back(clique(31));
  gs.push_back(hub_graph(5000, 6, 300, 3));
  gs.push_back(regular_graph(2000, 12));

  {  // the trap forces deterministic Misra–Gries to flip exactly L+1 edges
    Graph T = trap(5, 77);
    Result R = run_algorithm(T, "seq-mg", 1);
    expect(R.chk.ok && R.mg.path_max == 78 && R.mg.steps == 5,
           "trap: seq-mg path_max=" + std::to_string(R.mg.path_max) + " (expected 78)");
  }
  {  // stdin-free streaming parser: gz and plain give the same graph
    FILE* f = fopen("/tmp/ec_test_edges.txt", "w");
    fprintf(f, "# comment\n%% c\n0 1\n1 2 9\n\n2 0\nx\n3\n4 5");  // no trailing newline
    fclose(f);
    int rc = system("gzip -kf /tmp/ec_test_edges.txt");
    Graph A = load_graph("/tmp/ec_test_edges.txt"), B = load_graph("/tmp/ec_test_edges.txt.gz");
    expect(rc == 0 && A.m == 4 && B.m == 4 && A.n == 6 && A.eu == B.eu && A.ev == B.ev,
           "streaming parser: m=" + std::to_string(A.m));
  }

  for (auto& G : gs) {
    printf("%s n=%u m=%zu D=%u\n", G.name.c_str(), G.n, G.m, G.max_deg);
    fflush(stdout);
    test_graph(G);
  }
  printf("%zu graphs tested, %d failures\n", gs.size(), failures);
  return failures ? 1 : 0;
}
