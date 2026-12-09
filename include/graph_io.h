// Graph loaders and synthetic generators.
//   load_edge_list : SNAP-style text ("u v" per line, '#'/'%' comments) or
//                    MatrixMarket (.mtx, 1-indexed, header line skipped)
//   load_tets      : tetrahedral mesh as "a b c d" per line -> dual graph
//   tet_mesh       : structured Kuhn tet mesh of nx*ny*nz cubes -> dual graph
//   grid2 / grid3  : 4- / 6-neighbour grids
//   rmat           : R-MAT power-law graph (hubs)
//   erdos_renyi    : uniform random graph
//   hub_graph      : sparse background + K hubs of degree ~D (controlled Δ)
//   regular_graph  : near-D-regular random graph (controlled Δ, no hubs)
//   clique, circulant : class-2 graphs that need exactly Δ+1 colors
//   trap           : precolored gadgets forcing long alternating paths
//   binary cache   : save_bin / load_bin
#pragma once

#include <array>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "graph.h"

namespace ec { constexpr int32_t NOCOLOR_INIT = -1; }

namespace ec {

inline bool ends_with(const std::string& s, const std::string& t) {
  return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
}

// ---- streaming text parser ------------------------------------------------
// Reads FILE (a path, a .gz path via gzip -dc, or "-" for stdin) in 64 MB
// chunks and keeps only the first `want` integers of every non-comment line
// ('#' or '%' at line start), as uint32 in a flat array. Lines with fewer
// numbers are skipped. Never holds the whole text in memory, so a 30 GB edge
// list can be piped straight from a download:  curl URL | gunzip | ecolor -i -
struct LineParser {
  size_t want;
  std::vector<uint32_t> out;
  uint64_t cur[8] = {}, x = 0;
  size_t got = 0;
  bool start = true, comment = false, innum = false;
  explicit LineParser(size_t w) : want(w) {}
  inline void finish_num() {
    if (innum) {
      if (got < want) cur[got++] = x;
      innum = false;
      x = 0;
    }
  }
  inline void end_line() {
    finish_num();
    if (!comment && got == want)
      for (size_t k = 0; k < want; k++) out.push_back((uint32_t)cur[k]);
    got = 0;
    start = true;
    comment = false;
  }
  void feed(const char* p, size_t n) {
    for (size_t i = 0; i < n; i++) {
      char c = p[i];
      if (c == '\n') { end_line(); continue; }
      if (comment) continue;
      if (start) {
        start = false;
        if (c == '#' || c == '%') { comment = true; continue; }
      }
      if (c >= '0' && c <= '9') { x = x * 10 + (uint64_t)(c - '0'); innum = true; }
      else finish_num();
    }
  }
};

inline std::vector<uint32_t> parse_stream(const std::string& fn, size_t want) {
  FILE* f = nullptr;
  bool piped = false;
  if (fn == "-") f = stdin;
  else if (ends_with(fn, ".gz")) {
    if (fn.find('\'') != std::string::npos) throw std::runtime_error("bad file name " + fn);
    f = popen(("gzip -dc '" + fn + "'").c_str(), "r");
    piped = true;
  } else f = fopen(fn.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + fn);
  LineParser P(want);
  std::vector<char> buf(1 << 26);
  size_t r;
  while ((r = fread(buf.data(), 1, buf.size(), f)) > 0) P.feed(buf.data(), r);
  P.end_line();
  if (piped) pclose(f);
  else if (f != stdin) fclose(f);
  return std::move(P.out);
}

inline std::string base_name(const std::string& fn) {
  if (fn == "-") return "stdin";
  std::string b = fn.substr(fn.find_last_of('/') + 1);
  if (ends_with(b, ".gz")) b = b.substr(0, b.size() - 3);
  return b;
}

inline Graph load_edge_list(const std::string& fn) {
  auto flat = parse_stream(fn, 2);
  size_t rows = flat.size() / 2;
  bool mtx = ends_with(fn, ".mtx") || ends_with(fn, ".mtx.gz");
  size_t start = (mtx && rows > 0) ? 1 : 0;  // .mtx: first row is "rows cols nnz"
  uint32_t base = mtx ? 1 : 0;               // .mtx is 1-indexed
  parlay::sequence<std::pair<vid, vid>> E(rows - start);
  parlay::parallel_for(start, rows, [&](size_t i) {
    E[i - start] = {(vid)(flat[2 * i] - base), (vid)(flat[2 * i + 1] - base)};
  });
  std::vector<uint32_t>().swap(flat);
  Graph G = build_graph(std::move(E));
  G.name = base_name(fn);
  return G;
}

// Dual graph of a tetrahedral mesh: tets are vertices, two tets are
// adjacent if they share a face. Max degree <= 4.
inline Graph dual_from_tets(const parlay::sequence<std::array<uint32_t, 4>>& T) {
  using Face = std::pair<std::array<uint32_t, 3>, uint32_t>;
  auto faces = parlay::tabulate(4 * T.size(), [&](size_t i) {
    size_t t = i / 4, skip = i % 4;
    std::array<uint32_t, 3> f;
    int k = 0;
    for (int j = 0; j < 4; j++)
      if ((size_t)j != skip) f[k++] = T[t][j];
    std::sort(f.begin(), f.end());
    return Face{f, (uint32_t)t};
  });
  parlay::sort_inplace(faces);
  auto idx = parlay::filter(parlay::iota(faces.size() ? faces.size() - 1 : 0),
                            [&](size_t i) { return faces[i].first == faces[i + 1].first; });
  auto E = parlay::map(idx, [&](size_t i) {
    return std::make_pair((vid)faces[i].second, (vid)faces[i + 1].second);
  });
  return build_graph(std::move(E), (vid)T.size());
}

inline Graph load_tets(const std::string& fn) {
  auto flat = parse_stream(fn, 4);
  parlay::sequence<std::array<uint32_t, 4>> T(flat.size() / 4);
  parlay::parallel_for(0, T.size(), [&](size_t i) {
    for (int j = 0; j < 4; j++) T[i][j] = (uint32_t)flat[4 * i + j];
  });
  Graph G = dual_from_tets(T);
  G.name = base_name(fn) + "-dual";
  return G;
}

// Structured tetrahedral mesh: each cube split into 6 tets (Kuhn /
// Freudenthal triangulation, conforming across cubes).
inline Graph tet_mesh(size_t nx, size_t ny, size_t nz) {
  auto pid = [&](size_t x, size_t y, size_t z) {
    return (uint32_t)(x + (nx + 1) * (y + (ny + 1) * z));
  };
  static const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2},
                                  {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  size_t cells = nx * ny * nz;
  auto T = parlay::tabulate(6 * cells, [&](size_t i) {
    size_t c = i / 6, p = i % 6;
    size_t x = c % nx, y = (c / nx) % ny, z = c / (nx * ny);
    size_t q[3] = {x, y, z};
    std::array<uint32_t, 4> t;
    t[0] = pid(q[0], q[1], q[2]);
    for (int k = 0; k < 3; k++) {
      q[perms[p][k]]++;
      t[k + 1] = pid(q[0], q[1], q[2]);
    }
    return t;
  });
  Graph G = dual_from_tets(T);
  G.name = "tet" + std::to_string(nx) + "x" + std::to_string(ny) + "x" +
           std::to_string(nz);
  return G;
}

inline Graph grid(size_t nx, size_t ny, size_t nz) {
  size_t N = nx * ny * nz;
  auto E = parlay::flatten(parlay::tabulate(N, [&](size_t i) {
    size_t x = i % nx, y = (i / nx) % ny, z = i / (nx * ny);
    parlay::sequence<std::pair<vid, vid>> r;
    if (x + 1 < nx) r.push_back({(vid)i, (vid)(i + 1)});
    if (y + 1 < ny) r.push_back({(vid)i, (vid)(i + nx)});
    if (z + 1 < nz) r.push_back({(vid)i, (vid)(i + nx * ny)});
    return r;
  }));
  Graph G = build_graph(std::move(E), (vid)N);
  G.name = "grid" + std::to_string(nx) + "x" + std::to_string(ny) +
           (nz > 1 ? "x" + std::to_string(nz) : "");
  return G;
}

inline Graph rmat(int scale, size_t edge_factor, uint64_t seed = 1,
                  double a = 0.57, double b = 0.19, double c = 0.19) {
  size_t n = (size_t)1 << scale, m = n * edge_factor;
  auto E = parlay::tabulate(m, [&](size_t i) {
    vid u = 0, v = 0;
    for (int l = 0; l < scale; l++) {
      double r = (splitmix64(seed * 0x1234567ULL + i * 64 + l) >> 11) *
                 (1.0 / 9007199254740992.0);
      int bu = 0, bv = 0;
      if (r < a) {
      } else if (r < a + b) bv = 1;
      else if (r < a + b + c) bu = 1;
      else bu = bv = 1;
      u = (u << 1) | bu;
      v = (v << 1) | bv;
    }
    // scramble ids so hubs are not all at low ids
    u = (vid)(splitmix64(u ^ seed) % n);
    v = (vid)(splitmix64(v ^ seed) % n);
    return std::make_pair(u, v);
  });
  Graph G = build_graph(std::move(E), (vid)n);
  G.name = "rmat" + std::to_string(scale) + "_" + std::to_string(edge_factor);
  return G;
}

inline Graph erdos_renyi(size_t n, size_t m, uint64_t seed = 1) {
  auto E = parlay::tabulate(m, [&](size_t i) {
    uint64_t h = splitmix64(seed * 0x9E37ULL + i);
    return std::make_pair((vid)(h % n), (vid)((h >> 32) % n));
  });
  Graph G = build_graph(std::move(E), (vid)n);
  G.name = "er" + std::to_string(n) + "_" + std::to_string(m);
  return G;
}

// Controlled-Δ family 1: sparse random background graph with average degree
// AVG, plus K hub vertices (ids 0..K-1) each joined to D random vertices.
// Δ ≈ D while m and the background stay fixed, so only the hubs change.
inline Graph hub_graph(size_t n, size_t avg, size_t D, size_t K, uint64_t seed = 1) {
  size_t mb = n * avg / 2;
  auto E = parlay::tabulate(mb + K * D, [&](size_t i) {
    if (i < mb) {
      uint64_t h = splitmix_salt(seed, i);
      return std::make_pair((vid)(h % n), (vid)((h >> 32) % n));
    }
    size_t j = i - mb, hub = j / D;
    uint64_t h = splitmix_salt(seed ^ 0xABCULL, j);
    return std::make_pair((vid)hub, (vid)(K + h % (n - K)));
  });
  Graph G = build_graph(std::move(E), (vid)n);
  G.name = "hubs" + std::to_string(n) + "_" + std::to_string(avg) + "_D" + std::to_string(D) +
           "_K" + std::to_string(K);
  return G;
}

// Controlled-Δ family 2: near-D-regular random graph (configuration model:
// random pairing of n*D stubs; self loops and duplicates removed, so Δ <= D).
inline Graph regular_graph(size_t n, size_t D, uint64_t seed = 1) {
  size_t S = n * D;
  auto stubs = parlay::sort(parlay::tabulate(S, [&](size_t i) {
    return std::make_pair(splitmix_salt(seed, i), (vid)(i / D));
  }));
  auto E = parlay::tabulate(S / 2, [&](size_t i) {
    return std::make_pair(stubs[2 * i].second, stubs[2 * i + 1].second);
  });
  Graph G = build_graph(std::move(E), (vid)n);
  G.name = "reg" + std::to_string(n) + "_D" + std::to_string(D);
  return G;
}

// ---- hard inputs ---------------------------------------------------------
// Complete graph K_N. Odd N needs exactly Δ+1 = N colors (class 2).
inline Graph clique(size_t N) {
  auto E = parlay::flatten(parlay::tabulate(N, [&](size_t i) {
    return parlay::tabulate(N - 1 - i, [&](size_t j) { return std::make_pair((vid)i, (vid)(i + 1 + j)); });
  }));
  Graph G = build_graph(std::move(E), (vid)N);
  G.name = "K" + std::to_string(N);
  return G;
}

// Circulant graph: i ~ i±1, ..., i±D/2 (mod N), exactly D-regular for even
// D < N. With N odd, every color class is a matching of <= (N-1)/2 edges but
// m = N*D/2, so it needs Δ+1 colors: a sparse, scalable class-2 family.
inline Graph circulant(size_t N, size_t D) {
  size_t h = D / 2;
  auto E = parlay::tabulate(N * h, [&](size_t i) {
    size_t v = i / h, k = i % h + 1;
    return std::make_pair((vid)v, (vid)((v + k) % N));
  });
  Graph G = build_graph(std::move(E), (vid)N);
  G.name = "circ" + std::to_string(N) + "_D" + std::to_string(D);
  return G;
}

// Adversarial instance for Misra–Gries with smallest-free colors: K disjoint
// gadgets, each with one uncolored edge X–Y and a precolored partial coloring
// (Δ = 3) that forces the deterministic step to flip a 0/2-alternating chain
// of length L+1:
//   X–Z1:0  X–Z2:1  Y–w1:1  Y–w2:2  Z1–q1:2  q1–q2:0  q2–q3:2 ...
// Fan around X: [Y, Z1, Z2] with d = 0 (stops at Z1), c = free(X) = 2, so the
// cd-path X–Z1–q1–q2–... must be flipped end to end. Random free-color
// choices (free_pick) escape whenever they pick a color other than 0 at Y.
inline Graph trap(size_t K, size_t L) {
  size_t B = L + 6;  // vertices per gadget
  struct CE { vid u, v; int32_t c; };
  auto edges = parlay::flatten(parlay::tabulate(K, [&](size_t t) {
    vid b = (vid)(t * B);
    vid X = b, Y = b + 1, Z1 = b + 2, Z2 = b + 3, w1 = b + 4, w2 = b + 5;
    parlay::sequence<CE> r = {{X, Y, NOCOLOR_INIT}, {X, Z1, 0}, {X, Z2, 1}, {Y, w1, 1},
                              {Y, w2, 2}, {Z1, b + 6, 2}};
    for (size_t i = 0; i + 1 < L; i++)
      r.push_back({(vid)(b + 6 + i), (vid)(b + 7 + i), (i % 2 == 0) ? 0 : 2});
    return r;
  }));
  auto E = parlay::map(edges, [](const CE& x) { return std::make_pair(x.u, x.v); });
  Graph G = build_graph(std::move(E), (vid)(K * B));
  G.init_col = parlay::sequence<int32_t>(G.m, NOCOLOR_INIT);
  parlay::parallel_for(0, edges.size(), [&](size_t i) {
    size_t e = G.find_edge(edges[i].u, edges[i].v);
    if (e < G.m) G.init_col[e] = edges[i].c;
  });
  G.name = "trap" + std::to_string(K) + "_L" + std::to_string(L);
  return G;
}

inline void save_bin(const Graph& G, const std::string& fn) {
  FILE* f = fopen(fn.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + fn);
  uint64_t hdr[2] = {G.n, G.m};
  fwrite(hdr, sizeof(uint64_t), 2, f);
  fwrite(G.eu.data(), sizeof(vid), G.m, f);
  fwrite(G.ev.data(), sizeof(vid), G.m, f);
  fclose(f);
}

inline Graph load_bin(const std::string& fn) {
  FILE* f = fopen(fn.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + fn);
  uint64_t hdr[2];
  if (fread(hdr, sizeof(uint64_t), 2, f) != 2) throw std::runtime_error("bad bin");
  parlay::sequence<vid> a(hdr[1]), b(hdr[1]);
  if (fread(a.data(), sizeof(vid), hdr[1], f) != hdr[1] ||
      fread(b.data(), sizeof(vid), hdr[1], f) != hdr[1])
    throw std::runtime_error("bad bin");
  fclose(f);
  auto E = parlay::tabulate(hdr[1], [&](size_t i) { return std::make_pair(a[i], b[i]); });
  Graph G = build_graph(std::move(E), (vid)hdr[0]);
  G.name = fn.substr(fn.find_last_of('/') + 1);
  return G;
}

// "tet:40,40,40" "grid:1000,1000" "grid:100,100,100" "rmat:20,16" "er:1000000,8000000"
inline Graph make_graph(const std::string& spec) {
  auto colon = spec.find(':');
  std::string kind = spec.substr(0, colon);
  std::vector<size_t> a;
  if (colon != std::string::npos) {
    std::string rest = spec.substr(colon + 1);
    size_t p = 0;
    while (p < rest.size()) {
      size_t q = rest.find(',', p);
      if (q == std::string::npos) q = rest.size();
      a.push_back(std::stoull(rest.substr(p, q - p)));
      p = q + 1;
    }
  }
  auto need = [&](size_t k) {
    if (a.size() < k) throw std::runtime_error("bad graph spec: " + spec);
  };
  if (kind == "tet") { need(3); return tet_mesh(a[0], a[1], a[2]); }
  if (kind == "grid") { need(2); return grid(a[0], a[1], a.size() > 2 ? a[2] : 1); }
  if (kind == "rmat") { need(2); return rmat((int)a[0], a[1], a.size() > 2 ? a[2] : 1); }
  if (kind == "er") { need(2); return erdos_renyi(a[0], a[1], a.size() > 2 ? a[2] : 1); }
  if (kind == "hubs") { need(4); return hub_graph(a[0], a[1], a[2], a[3], a.size() > 4 ? a[4] : 1); }
  if (kind == "clique") { need(1); return clique(a[0]); }
  if (kind == "circ") { need(2); return circulant(a[0], a[1]); }
  if (kind == "trap") { need(2); return trap(a[0], a[1]); }
  if (kind == "reg") { need(2); return regular_graph(a[0], a[1], a.size() > 2 ? a[2] : 1); }
  throw std::runtime_error("unknown generator: " + kind);
}

inline Graph load_graph(const std::string& fn) {
  if (ends_with(fn, ".bin")) return load_bin(fn);
  if (ends_with(fn, ".tet") || ends_with(fn, ".tets") || ends_with(fn, ".tet.gz")) return load_tets(fn);
  return load_edge_list(fn);
}

}  // namespace ec
