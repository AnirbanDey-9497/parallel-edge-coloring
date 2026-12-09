// Mutable edge-coloring state shared by all algorithms.
//
//   col[e]          color of edge e, or -1 if uncolored
//   table at v      open-addressing hash map  color -> edge id  (size ~2*deg)
//   bits  at v      bitset over colors [0, deg(v)] marking used colors, so a
//                   free color at v can be found in O(deg/64). A vertex with
//                   deg(v) incident edges always has a free color in [0,deg(v)].
//
// Memory is O(m) regardless of the number of colors, so it scales to
// high-degree graphs (LiveJournal-like hubs).
//
// Concurrency: all methods on vertex v touch only v's table/bits. Callers
// must make sure no two threads write the same vertex at the same time.
#pragma once

#include <atomic>
#include <cassert>
#include <cstdint>
#include <vector>

#include "graph.h"

namespace ec {

constexpr int32_t NOCOLOR = -1;

struct ColorState {
  const Graph& G;
  parlay::sequence<int32_t> col;
  parlay::sequence<size_t> toff;     // table offset per vertex (n+1)
  parlay::sequence<int32_t> tkey;    // color, -1 = empty
  parlay::sequence<eid> tval;        // edge id
  parlay::sequence<size_t> boff;     // bitset word offset per vertex (n+1)
  parlay::sequence<uint64_t> bits;
  // hint: every bitset word below hint[v] is full (no free color there).
  // Raised lazily by searches, lowered by erasures. Racy updates only ever
  // write values that are valid for the current (unchanging) state.
  mutable parlay::sequence<uint32_t> hint;

  explicit ColorState(const Graph& g) : G(g) {
    col = parlay::sequence<int32_t>(G.m, NOCOLOR);
    auto cap = parlay::tabulate(G.n, [&](vid v) {
      size_t c = 2;
      while (c < 2 * G.deg(v)) c <<= 1;
      return c;
    });
    auto words = parlay::tabulate(G.n, [&](vid v) {
      return (G.deg(v) + 1 + 63) / 64;
    });
    size_t tt = parlay::scan_inplace(cap);
    size_t tw = parlay::scan_inplace(words);
    toff = parlay::sequence<size_t>(G.n + 1);
    boff = parlay::sequence<size_t>(G.n + 1);
    parlay::parallel_for(0, G.n, [&](vid v) { toff[v] = cap[v]; boff[v] = words[v]; });
    toff[G.n] = tt;
    boff[G.n] = tw;
    tkey = parlay::sequence<int32_t>(tt, NOCOLOR);
    tval = parlay::sequence<eid>(tt, 0);
    bits = parlay::sequence<uint64_t>(tw, 0);
    hint = parlay::sequence<uint32_t>(G.n, 0);
  }
  uint32_t get_hint(vid v) const { return __atomic_load_n(&hint[v], __ATOMIC_RELAXED); }
  void set_hint(vid v, uint32_t h) const { __atomic_store_n(&hint[v], h, __ATOMIC_RELAXED); }

  // start from a given proper partial coloring (-1 = uncolored)
  void load(const parlay::sequence<int32_t>& c) {
    parlay::parallel_for(0, G.n, [&](vid v) {
      for (size_t i = G.off[v]; i < G.off[v + 1]; i++) {
        eid e = G.adj_e[i];
        if (c[e] >= 0) tab_insert(v, c[e], e);
      }
    }, 64);
    parlay::parallel_for(0, G.m, [&](size_t e) { col[e] = c[e]; });
  }

  // ---- per-vertex hash table --------------------------------------------
  static size_t hc(int32_t c) { return (uint32_t)c * 0x9E3779B1u; }
  size_t mask(vid v) const { return toff[v + 1] - toff[v] - 1; }

  // edge at v with color c, or -1
  int64_t get(vid v, int32_t c) const {
    size_t o = toff[v], mk = mask(v), i = hc(c) & mk;
    while (true) {
      int32_t k = tkey[o + i];
      if (k == c) return tval[o + i];
      if (k == NOCOLOR) return -1;
      i = (i + 1) & mk;
    }
  }
  bool is_free(vid v, int32_t c) const { return get(v, c) < 0; }

  void tab_insert(vid v, int32_t c, eid e) {
    size_t o = toff[v], mk = mask(v), i = hc(c) & mk;
    while (tkey[o + i] != NOCOLOR) {
      assert(tkey[o + i] != c);
      i = (i + 1) & mk;
    }
    tkey[o + i] = c;
    tval[o + i] = e;
    if ((size_t)c <= G.deg(v)) bits[boff[v] + c / 64] |= (1ULL << (c % 64));
  }

  void tab_erase(vid v, int32_t c) {
    size_t o = toff[v], mk = mask(v), i = hc(c) & mk;
    while (tkey[o + i] != c) {
      assert(tkey[o + i] != NOCOLOR);
      i = (i + 1) & mk;
    }
    // backward-shift deletion for linear probing
    size_t j = i;
    while (true) {
      j = (j + 1) & mk;
      int32_t k = tkey[o + j];
      if (k == NOCOLOR) break;
      size_t h = hc(k) & mk;
      bool move = (i <= j) ? (h <= i || h > j) : (h <= i && h > j);
      if (move) {
        tkey[o + i] = k;
        tval[o + i] = tval[o + j];
        i = j;
      }
    }
    tkey[o + i] = NOCOLOR;
    if ((size_t)c <= G.deg(v)) {
      bits[boff[v] + c / 64] &= ~(1ULL << (c % 64));
      if ((uint32_t)(c / 64) < get_hint(v)) set_hint(v, (uint32_t)(c / 64));
    }
  }

  // smallest free color at v, always in [0, deg(v)] when v has an uncolored
  // edge (or in general, since at most deg(v) colors are in use)
  int32_t free_color(vid v) const {
    size_t b = boff[v], e = boff[v + 1];
    for (size_t w = b + get_hint(v); w < e; w++)
      if (~bits[w]) {
        if (w - b != get_hint(v)) set_hint(v, (uint32_t)(w - b));
        return (int32_t)((w - b) * 64 + __builtin_ctzll(~bits[w]));
      }
    assert(false);
    return NOCOLOR;
  }

  // a free color at v chosen pseudo-randomly from `salt`: the first free color
  // at or after (salt mod (deg+1)), wrapping around. Spreading choices this way
  // lets many repairs at one hub pick different colors (fine-grained mode).
  int32_t free_pick(vid v, uint64_t salt) const {
    size_t b = boff[v], nw = boff[v + 1] - b, nbits = G.deg(v) + 1;
    size_t start = salt % nbits, sw = start / 64, sb = start % 64;
    uint64_t lastmask = (nbits % 64) ? ((1ULL << (nbits % 64)) - 1) : ~0ULL;
    for (size_t k = 0; k <= nw; k++) {
      size_t w = (sw + k) % nw;
      uint64_t f = ~bits[b + w];
      if (w == nw - 1) f &= lastmask;
      if (k == 0) f &= (~0ULL << sb);
      else if (k == nw) f &= (sb ? ((1ULL << sb) - 1) : 0);
      if (f) return (int32_t)(w * 64 + __builtin_ctzll(f));
    }
    assert(false);
    return NOCOLOR;
  }

  // is color k free at v? Uses the bitset when k <= deg(v), else the table.
  bool free_at(vid v, int32_t k) const {
    if ((size_t)k <= G.deg(v)) return !((bits[boff[v] + k / 64] >> (k % 64)) & 1);
    return is_free(v, k);
  }

  // a free color at v chosen uniformly at random (from `salt`) among all free
  // colors in [0, deg(v)]: counts free bits, then selects the r-th one.
  // O(deg/64). This matches the uniform-choice assumption of the analysis.
  int32_t free_pick_uniform(vid v, uint64_t salt) const {
    size_t b = boff[v], nw = boff[v + 1] - b, nbits = G.deg(v) + 1;
    uint64_t lastmask = (nbits % 64) ? ((1ULL << (nbits % 64)) - 1) : ~0ULL;
    auto freew = [&](size_t w) { return ~bits[b + w] & (w == nw - 1 ? lastmask : ~0ULL); };
    size_t nfree = 0;
    for (size_t w = 0; w < nw; w++) nfree += __builtin_popcountll(freew(w));
    assert(nfree > 0);
    size_t r = salt % nfree;
    for (size_t w = 0; w < nw; w++) {
      uint64_t f = freew(w);
      size_t c = __builtin_popcountll(f);
      if (r < c) {
        for (size_t i = 0; i < r; i++) f &= f - 1;
        return (int32_t)(w * 64 + __builtin_ctzll(f));
      }
      r -= c;
    }
    assert(false);
    return NOCOLOR;
  }

  // smallest color free at both a and b (first-fit greedy). Walks the free
  // bits of the higher-degree endpoint 64 colors at a time (starting at its
  // hint) and tests each candidate at the other endpoint in O(1).
  // Must not run concurrently with writes to a or b.
  int32_t first_common_free(vid a, vid b) const {
    if (G.deg(a) < G.deg(b)) std::swap(a, b);
    size_t base = boff[a], nw = boff[a + 1] - base, nbits = G.deg(a) + 1;
    size_t w0 = get_hint(a);
    while (w0 < nw && bits[base + w0] == ~0ULL) w0++;
    if (w0 != get_hint(a) && w0 < nw) set_hint(a, (uint32_t)w0);
    for (size_t w = w0; w < nw; w++) {
      uint64_t f = ~bits[base + w];
      if (w == nw - 1 && nbits % 64) f &= (1ULL << (nbits % 64)) - 1;
      while (f) {
        int32_t k = (int32_t)(w * 64 + __builtin_ctzll(f));
        if (free_at(b, k)) return k;
        f &= f - 1;
      }
    }
    for (int32_t k = (int32_t)nbits;; k++)  // colors above deg(a): use the table
      if (is_free(a, k) && free_at(b, k)) return k;
  }

  // ---- edge operations (touch both endpoints) ----------------------------
  void color(eid e, int32_t c) {
    assert(col[e] == NOCOLOR);
    col[e] = c;
    tab_insert(G.eu[e], c, e);
    tab_insert(G.ev[e], c, e);
  }
  void uncolor(eid e) {
    int32_t c = col[e];
    if (c == NOCOLOR) return;
    tab_erase(G.eu[e], c);
    tab_erase(G.ev[e], c);
    col[e] = NOCOLOR;
  }

  size_t num_uncolored() const {
    return parlay::count_if(col, [](int32_t c) { return c == NOCOLOR; });
  }
};

}  // namespace ec
