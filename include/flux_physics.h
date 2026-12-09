// Shared physics for the face-flux benchmarks (CPU flux_bench and GPU
// flux_gpu). Usable from host and device code; no ParlayLib dependency.
//
// rusanov(): Rusanov flux for the 3D Euler equations across one face.
//
// dg_face<P>(): a discontinuous-Galerkin-style face kernel with P basis
// coefficients per variable, i.e. 5P values per cell (P = 1 is exactly the
// finite-volume kernel). At each of Q = P face quadrature points it
// reconstructs both cells' states from their coefficients, evaluates the
// Rusanov flux, and projects it back onto the P basis functions. Work per
// face is O(5·P²) and each face reads and updates 5P values per cell, which
// mimics how high-order DG solvers (the setting of Giuliani & Krivodonova)
// increase the cost of every face update. Basis: monomials x^p at Gauss-like
// points x_q in (-1,1), weights 1/Q; no transcendental functions, so CPU and
// GPU results agree to rounding.
#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define EC_HD __host__ __device__
#else
#define EC_HD
#endif

namespace ec {

constexpr int NV = 5;  // rho, mx, my, mz, E
constexpr double GAMMA = 1.4;
constexpr double DT = 1e-4;

EC_HD inline void rusanov(const double* L, const double* R, const double* n, double* F) {
  double unL, pL, cL, unR, pR, cR;
  {
    double ir = 1.0 / L[0], m2 = L[1] * L[1] + L[2] * L[2] + L[3] * L[3];
    pL = (GAMMA - 1) * (L[4] - 0.5 * m2 * ir);
    unL = (L[1] * n[0] + L[2] * n[1] + L[3] * n[2]) * ir;
    cL = sqrt(GAMMA * fabs(pL) * ir);
  }
  {
    double ir = 1.0 / R[0], m2 = R[1] * R[1] + R[2] * R[2] + R[3] * R[3];
    pR = (GAMMA - 1) * (R[4] - 0.5 * m2 * ir);
    unR = (R[1] * n[0] + R[2] * n[1] + R[3] * n[2]) * ir;
    cR = sqrt(GAMMA * fabs(pR) * ir);
  }
  double FL[NV] = {L[0] * unL, L[1] * unL + pL * n[0], L[2] * unL + pL * n[1],
                   L[3] * unL + pL * n[2], (L[4] + pL) * unL};
  double FR[NV] = {R[0] * unR, R[1] * unR + pR * n[0], R[2] * unR + pR * n[1],
                   R[3] * unR + pR * n[2], (R[4] + pR) * unR};
  double s = fmax(fabs(unL) + cL, fabs(unR) + cR);
  for (int k = 0; k < NV; k++) F[k] = 0.5 * (FL[k] + FR[k]) - 0.5 * s * (R[k] - L[k]);
}

// Cell layout for dg_face: value (v, p) at index v*P + p.
// G (size 5P) receives the projected face flux: cell L gets -G, cell R +G.
template <int P>
EC_HD inline void dg_face(const double* UL, const double* UR, const double* n, double* G) {
  for (int k = 0; k < NV * P; k++) G[k] = 0.0;
  for (int q = 0; q < P; q++) {
    double x = (2.0 * q + 1.0) / P - 1.0;  // quadrature point in (-1,1)
    double phi[P];
    phi[0] = 1.0;
    for (int p = 1; p < P; p++) phi[p] = phi[p - 1] * x;
    double L[NV], R[NV], F[NV];
    for (int v = 0; v < NV; v++) {
      double a = 0.0, b = 0.0;
      for (int p = 0; p < P; p++) {
        a += UL[v * P + p] * phi[p];
        b += UR[v * P + p] * phi[p];
      }
      L[v] = a;
      R[v] = b;
    }
    rusanov(L, R, n, F);
    const double w = 1.0 / P;
    for (int v = 0; v < NV; v++)
      for (int p = 0; p < P; p++) G[v * P + p] += w * phi[p] * F[v];
  }
}

}  // namespace ec
