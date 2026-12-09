// CUDA kernels for the face-flux benchmark (A100 / H100), templated on the
// number of basis coefficients per variable P (5P values per cell).
#include <cuda_runtime.h>

#include <algorithm>
#include <string>
#include <vector>

#include "flux_gpu.h"
#include "flux_physics.h"

namespace ec {

namespace {

struct Dev {
  int64_t n, m;
  const uint32_t* eu;
  const uint32_t* ev;
  const double* nrm;
  double* U;
  double* R;
};

__global__ void k_zero(double* R, int64_t len) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < len) R[i] = 0.0;
}

__global__ void k_update(double* U, const double* R, int64_t len) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < len) U[i] += DT * R[i];
}

template <int P>
__device__ inline void face_flux(const Dev& d, uint32_t e, double* G) {
  constexpr int W = NV * P;
  uint32_t a = d.eu[e], b = d.ev[e];
  double L[W], Rr[W], n[3];
  for (int k = 0; k < W; k++) { L[k] = d.U[W * (int64_t)a + k]; Rr[k] = d.U[W * (int64_t)b + k]; }
  for (int k = 0; k < 3; k++) n[k] = d.nrm[3 * (int64_t)e + k];
  dg_face<P>(L, Rr, n, G);
}

template <int P>
__device__ inline void scatter_atomic(const Dev& d, uint32_t e, const double* G) {
  constexpr int W = NV * P;
  uint32_t a = d.eu[e], b = d.ev[e];
  for (int k = 0; k < W; k++) {
    atomicAdd(&d.R[W * (int64_t)a + k], -G[k]);
    atomicAdd(&d.R[W * (int64_t)b + k], G[k]);
  }
}

template <int P>
__global__ void k_atomic(Dev d) {
  constexpr int W = NV * P;
  int64_t e = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (e >= d.m) return;
  double G[W];
  face_flux<P>(d, (uint32_t)e, G);
  scatter_atomic<P>(d, (uint32_t)e, G);
}

// same as k_atomic but faces visited through a permutation (destroys the
// spatial locality of neighbouring threads; tests the cache-reuse hypothesis)
template <int P>
__global__ void k_atomic_ordered(Dev d, const uint32_t* order) {
  constexpr int W = NV * P;
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i >= d.m) return;
  uint32_t e = order[i];
  double G[W];
  face_flux<P>(d, e, G);
  scatter_atomic<P>(d, e, G);
}

// one color class: a matching, so plain (non-atomic) scatter is race-free
template <int P>
__global__ void k_colored(Dev d, const uint32_t* order, int64_t lo, int64_t hi) {
  constexpr int W = NV * P;
  int64_t i = lo + blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i >= hi) return;
  uint32_t e = order[i];
  double G[W];
  face_flux<P>(d, e, G);
  uint32_t a = d.eu[e], b = d.ev[e];
  for (int k = 0; k < W; k++) {
    d.R[W * (int64_t)a + k] -= G[k];
    d.R[W * (int64_t)b + k] += G[k];
  }
}

// gather, phase 1: each face writes its flux once to a face buffer
template <int P>
__global__ void k_face_buffer(Dev d, double* F) {
  constexpr int W = NV * P;
  int64_t e = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (e >= d.m) return;
  double G[W];
  face_flux<P>(d, (uint32_t)e, G);
  for (int k = 0; k < W; k++) F[W * e + k] = G[k];
}

// gather, phase 2: each cell sums its faces' fluxes in a fixed order
template <int P>
__global__ void k_gather_buffer(Dev d, const int64_t* off, const uint32_t* adj, const double* F) {
  constexpr int W = NV * P;
  int64_t v = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (v >= d.n) return;
  int64_t lo = off[v], hi = off[v + 1];
  for (int k = 0; k < W; k++) {
    double s = 0.0;
    for (int64_t i = lo; i < hi; i++) {
      uint32_t e = adj[i];
      double g = F[W * (int64_t)e + k];
      s += (d.eu[e] == (uint32_t)v) ? -g : g;
    }
    d.R[W * v + k] = s;
  }
}

// gather without a buffer: each cell recomputes the flux of each of its faces
template <int P>
__global__ void k_gather_recompute(Dev d, const int64_t* off, const uint32_t* adj) {
  constexpr int W = NV * P;
  int64_t v = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (v >= d.n) return;
  double acc[W], G[W];
  for (int k = 0; k < W; k++) acc[k] = 0.0;
  for (int64_t i = off[v]; i < off[v + 1]; i++) {
    uint32_t e = adj[i];
    face_flux<P>(d, e, G);
    double s = (d.eu[e] == (uint32_t)v) ? -1.0 : 1.0;
    for (int k = 0; k < W; k++) acc[k] += s * G[k];
  }
  for (int k = 0; k < W; k++) d.R[W * v + k] = acc[k];
}

#define CK(x)                                                         \
  do {                                                                \
    cudaError_t _e = (x);                                             \
    if (_e != cudaSuccess) {                                          \
      res.err = std::string(#x) + ": " + cudaGetErrorString(_e);      \
      return false;                                                   \
    }                                                                 \
  } while (0)

template <int P>
bool run_p(const GpuMesh& mesh, const GpuRun& run, GpuResult& res) {
  constexpr int W = NV * P;
  const int64_t n = mesh.n, m = mesh.m, S = W * n;
  const bool gather = run.mode == GPU_GATHER_BUFFER || run.mode == GPU_GATHER_RECOMPUTE;
  const bool needs_order = run.mode == GPU_COLORED || run.mode == GPU_ATOMIC_SHUFFLED;

  // memory check (the face buffer is m*W doubles)
  size_t need = m * (2 * sizeof(uint32_t) + 3 * sizeof(double)) + 2 * S * sizeof(double);
  if (needs_order) need += m * sizeof(uint32_t);
  if (gather) need += (n + 1) * sizeof(int64_t) + 2 * m * sizeof(uint32_t);
  if (run.mode == GPU_GATHER_BUFFER) need += (size_t)m * W * sizeof(double);
  size_t freeb = 0, totalb = 0;
  CK(cudaMemGetInfo(&freeb, &totalb));
  if (need + (size_t(512) << 20) > freeb) {
    res.skipped = true;
    res.err = "skipped: needs " + std::to_string(need >> 20) + " MiB, " +
              std::to_string(freeb >> 20) + " MiB free";
    return true;
  }

  Dev d{n, m, nullptr, nullptr, nullptr, nullptr, nullptr};
  uint32_t *eu, *ev, *order = nullptr, *adj = nullptr;
  int64_t* off = nullptr;
  double *nrm, *U, *R, *F = nullptr;
  CK(cudaMalloc(&eu, m * sizeof(uint32_t)));
  CK(cudaMalloc(&ev, m * sizeof(uint32_t)));
  CK(cudaMalloc(&nrm, 3 * m * sizeof(double)));
  CK(cudaMalloc(&U, S * sizeof(double)));
  CK(cudaMalloc(&R, S * sizeof(double)));
  CK(cudaMemcpy(eu, mesh.eu, m * sizeof(uint32_t), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(ev, mesh.ev, m * sizeof(uint32_t), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(nrm, mesh.nrm, 3 * m * sizeof(double), cudaMemcpyHostToDevice));
  if (needs_order) {
    CK(cudaMalloc(&order, m * sizeof(uint32_t)));
    CK(cudaMemcpy(order, run.order, m * sizeof(uint32_t), cudaMemcpyHostToDevice));
  }
  if (gather) {
    CK(cudaMalloc(&off, (n + 1) * sizeof(int64_t)));
    CK(cudaMalloc(&adj, 2 * m * sizeof(uint32_t)));
    CK(cudaMemcpy(off, mesh.csr_off, (n + 1) * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(adj, mesh.csr_adj, 2 * m * sizeof(uint32_t), cudaMemcpyHostToDevice));
  }
  if (run.mode == GPU_GATHER_BUFFER) CK(cudaMalloc(&F, (size_t)m * W * sizeof(double)));
  d.eu = eu;
  d.ev = ev;
  d.nrm = nrm;
  d.U = U;
  d.R = R;

  const int T = 128;
  auto blocks = [&](int64_t len) { return (unsigned)((len + T - 1) / T); };
  auto step = [&]() {
    switch (run.mode) {
      case GPU_ATOMIC:
        k_zero<<<blocks(S), T>>>(R, S);
        k_atomic<P><<<blocks(m), T>>>(d);
        break;
      case GPU_ATOMIC_SHUFFLED:
        k_zero<<<blocks(S), T>>>(R, S);
        k_atomic_ordered<P><<<blocks(m), T>>>(d, order);
        break;
      case GPU_COLORED:
        k_zero<<<blocks(S), T>>>(R, S);
        for (int64_t k = 0; k < run.K; k++) {
          int64_t lo = run.off[k], hi = run.off[k + 1];
          if (hi > lo) k_colored<P><<<blocks(hi - lo), T>>>(d, order, lo, hi);
        }
        break;
      case GPU_GATHER_BUFFER:  // writes every R entry, no zeroing needed
        k_face_buffer<P><<<blocks(m), T>>>(d, F);
        k_gather_buffer<P><<<blocks(n), T>>>(d, off, adj, F);
        break;
      case GPU_GATHER_RECOMPUTE:
        k_gather_recompute<P><<<blocks(n), T>>>(d, off, adj);
        break;
    }
    k_update<<<blocks(S), T>>>(U, R, S);
  };

  cudaEvent_t t0, t1;
  CK(cudaEventCreate(&t0));
  CK(cudaEventCreate(&t1));
  double best = 1e100;
  for (int r = 0; r < run.reps; r++) {
    CK(cudaMemcpy(U, mesh.U0, S * sizeof(double), cudaMemcpyHostToDevice));
    step();  // warm-up
    CK(cudaGetLastError());
    CK(cudaMemcpy(U, mesh.U0, S * sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(t0));
    for (int s = 0; s < run.steps; s++) step();
    CK(cudaEventRecord(t1));
    CK(cudaEventSynchronize(t1));
    CK(cudaGetLastError());
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    best = std::min(best, (double)ms / run.steps);
  }
  res.ms_per_step = best;
  if (res.U) CK(cudaMemcpy(res.U, U, S * sizeof(double), cudaMemcpyDeviceToHost));
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
  cudaFree(eu);
  cudaFree(ev);
  cudaFree(nrm);
  cudaFree(U);
  cudaFree(R);
  if (order) cudaFree(order);
  if (off) cudaFree(off);
  if (adj) cudaFree(adj);
  if (F) cudaFree(F);
  res.ok = true;
  return true;
}

}  // namespace

bool gpu_flux_run(const GpuMesh& mesh, const GpuRun& run, GpuResult& res) {
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
    res.err = "no CUDA device";
    return false;
  }
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  res.device = prop.name;
  switch (mesh.P) {
    case 1: return run_p<1>(mesh, run, res);
    case 2: return run_p<2>(mesh, run, res);
    case 4: return run_p<4>(mesh, run, res);
    case 6: return run_p<6>(mesh, run, res);
    case 8: return run_p<8>(mesh, run, res);
    case 10: return run_p<10>(mesh, run, res);
    default: res.err = "unsupported P (use 1,2,4,6,8,10)"; return false;
  }
}

}  // namespace ec
