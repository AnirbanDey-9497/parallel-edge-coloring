// Interface between the host driver (g++, ParlayLib) and the CUDA kernels
// (nvcc). Plain types only, so the .cu file needs no ParlayLib.
#pragma once

#include <cstdint>
#include <string>

namespace ec {

// basis sizes compiled into the GPU kernels (values per cell = 5 * P)
constexpr int GPU_P_LIST[] = {1, 2, 4, 6, 8, 10};

struct GpuMesh {
  int64_t n = 0, m = 0;
  int P = 1;                          // basis coefficients per variable
  const uint32_t* eu = nullptr;       // m
  const uint32_t* ev = nullptr;       // m
  const double* nrm = nullptr;        // 3*m
  const double* U0 = nullptr;         // 5*P*n
  const int64_t* csr_off = nullptr;   // n+1   (cell -> incident faces, for gather)
  const uint32_t* csr_adj = nullptr;  // 2m
};

// Face-loop strategies (one step = zero/accumulate residual, then update):
enum GpuMode : int {
  GPU_ATOMIC = 0,           // one launch over faces, atomicAdd scatter
  GPU_COLORED = 1,          // one launch per color class, plain scatter
  GPU_GATHER_BUFFER = 2,    // flux once per face into a buffer, then each cell
                            // sums its faces in fixed order (deterministic)
  GPU_GATHER_RECOMPUTE = 3, // each cell recomputes the flux of each of its
                            // faces (2x flux work, no buffer, deterministic)
  GPU_ATOMIC_SHUFFLED = 4,  // atomic, faces in random order (locality test)
};

struct GpuRun {
  int mode = GPU_ATOMIC;
  int64_t K = 0;
  const int64_t* off = nullptr;     // colored: K+1 class offsets
  const uint32_t* order = nullptr;  // colored: faces by class; shuffled: permutation
  int steps = 20;
  int reps = 3;
};

struct GpuResult {
  bool ok = false;
  bool skipped = false;    // e.g. not enough GPU memory for the face buffer
  std::string err, device;
  double ms_per_step = 0;  // best over reps
  double* U = nullptr;     // caller-provided 5*P*n output (state after `steps`)
};

// Returns false (and sets err) if no GPU, unsupported P, or a CUDA error.
bool gpu_flux_run(const GpuMesh& mesh, const GpuRun& run, GpuResult& res);

}  // namespace ec
