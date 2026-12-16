// Conditioning study vs Mach number, with and without row/column scaling (WP L1-E, #44).
//
// System: backward-Euler step of the 1D Euler equations in conservative variables
// U = (rho, rho u, E) in SI units (air, p = 1e5 Pa, rho = 1.2 kg/m^3), linearized at rest state
// + u = M c, upwind (Roe-type |A|) fluxes, transmissive ends, material CFL u dt/dx = 1, so the
// acoustic CFL is (u + c) dt / dx = 1 + 1/M (T1 Rem. 5.4, "Low Mach"). Cells are grouped into
// "elements" of q cells, so the matrix has the line structure of the DG slab Jacobian: dense
// element blocks of size b = 3q and inter-element couplings of rank m = 3. (It is the N = 0
// surrogate of the space-time DG Jacobian; the conditioning in the variables does not depend on
// the element interior.)
//
// Scalings compared (all diagonal, D_r J D_c):
//   none      the Jacobian in SI units;
//   physical  columns by the reference magnitudes U_ref = (rho, rho c, rho c^2), rows by
//             dt / U_ref (residual magnitudes);
//   Ruiz      equilibrate_ruiz, 4 sweeps.
// Reported: 1-norm condition estimate (Hager/Higham, from a dense LU) of the matrix that is
// factored, and the normwise backward error and the max forward error of the network line
// solve, both measured in reference units (the physically scaled system), whatever scaling was
// used for the factorization.

#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "precond_cases.hpp"
#include "stdg/precond/network.hpp"
#include "stdg/solver/dense_lu.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::precond;
using namespace stdg::precond::testing;

namespace {

using Mat3 = std::array<real, 9>;

Mat3 mul(const Mat3& a, const Mat3& b) {
  Mat3 c{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) c[sz(3 * i + j)] += a[sz(3 * i + k)] * b[sz(3 * k + j)];
  return c;
}

Mat3 inv(const Mat3& a) {
  const real det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
                   a[2] * (a[3] * a[7] - a[4] * a[6]);
  return {(a[4] * a[8] - a[5] * a[7]) / det, (a[2] * a[7] - a[1] * a[8]) / det,
          (a[1] * a[5] - a[2] * a[4]) / det, (a[5] * a[6] - a[3] * a[8]) / det,
          (a[0] * a[8] - a[2] * a[6]) / det, (a[2] * a[3] - a[0] * a[5]) / det,
          (a[3] * a[7] - a[4] * a[6]) / det, (a[1] * a[6] - a[0] * a[7]) / det,
          (a[0] * a[4] - a[1] * a[3]) / det};
}

// |A| = A sign(A), sign by the scaled Newton iteration S <- (mu S + (mu S)^{-1}) / 2,
// mu = |det S|^(-1/3) (Higham, "Functions of Matrices", 2008, Sect. 5.5).
Mat3 abs_matrix(const Mat3& A) {
  Mat3 S = A;
  for (int it = 0; it < 100; ++it) {
    const Mat3 Si = inv(S);
    const real det = S[0] * (S[4] * S[8] - S[5] * S[7]) - S[1] * (S[3] * S[8] - S[5] * S[6]) +
                     S[2] * (S[3] * S[7] - S[4] * S[6]);
    const real mu = it < 20 ? std::pow(std::abs(det), -1.0 / 3.0) : 1.0;
    Mat3 Sn;
    real d = 0, nrm = 0;
    for (std::size_t k = 0; k < 9; ++k) {
      Sn[k] = 0.5 * (mu * S[k] + Si[k] / mu);
      d = std::max(d, std::abs(Sn[k] - S[k]));
      nrm = std::max(nrm, std::abs(Sn[k]));
    }
    S = Sn;
    if (d <= 1e-15 * nrm) break;
  }
  return mul(A, S);
}

struct Case {
  NetworkStructure s;
  std::array<real, 3> uref{};
  real dt = 0;
};

constexpr real gam = 1.4, p0 = 1e5, rho0 = 1.2;

// K elements of q cells on a pipe of length 1 m.
Case build(std::unique_ptr<NetworkMatrix>& M, real mach, index_t K, index_t q) {
  const real c = std::sqrt(gam * p0 / rho0), u = mach * c;
  const real H = c * c / (gam - 1.0) + 0.5 * u * u;
  const Mat3 A{0.0, 1.0, 0.0, 0.5 * (gam - 3.0) * u * u, (3.0 - gam) * u, gam - 1.0,
               u * (0.5 * (gam - 1.0) * u * u - H), H - (gam - 1.0) * u * u, gam * u};
  const Mat3 Aa = abs_matrix(A);
  const index_t ncell = K * q;
  const real dx = 1.0 / static_cast<real>(ncell), dt = dx / u;
  Case cs;
  cs.s.pipes = {{K, 3 * q, 3, false}};
  cs.uref = {rho0, rho0 * c, rho0 * c * c};
  cs.dt = dt;
  M = std::make_unique<NetworkMatrix>(cs.s);
  BlockLine& L = M->pipe(0);
  const index_t b = 3 * q;
  Mat3 Dg, Lo, Up;  // row i: Lo x_{i-1} + Dg x_i + Up x_{i+1}
  for (std::size_t k = 0; k < 9; ++k) {
    Dg[k] = Aa[k] / dx + ((k % 4 == 0) ? 1.0 / dt : 0.0);
    Lo[k] = -(0.5 * A[k] + 0.5 * Aa[k]) / dx;
    Up[k] = (0.5 * A[k] - 0.5 * Aa[k]) / dx;
  }
  for (index_t e = 0; e < K; ++e) {
    auto B = L.diag(e);
    for (index_t j = 0; j < q; ++j) {
      const index_t cell = e * q + j;
      for (index_t r = 0; r < 3; ++r)
        for (index_t cc = 0; cc < 3; ++cc) {
          const std::size_t k = sz(3 * r + cc);
          real d = Dg[k];
          // Transmissive ends: boundary flux A U of the end cell instead of the upwind flux.
          if (cell == 0) d += (0.5 * A[k] - 0.5 * Aa[k]) / dx - A[k] / dx;
          if (cell == ncell - 1) d += A[k] / dx - (0.5 * A[k] + 0.5 * Aa[k]) / dx;
          B[sz((3 * j + r) * b + 3 * j + cc)] = d;
          if (j > 0) B[sz((3 * j + r) * b + 3 * (j - 1) + cc)] = Lo[k];
          if (j + 1 < q) B[sz((3 * j + r) * b + 3 * (j + 1) + cc)] = Up[k];
        }
    }
    // Inter-element couplings (rank 3): first cell of e <- last cell of e-1, and vice versa.
    if (e > 0) {
      LowRank& Lw = L.lower(e);
      for (index_t r = 0; r < 3; ++r) {
        Lw.left()[sz(r * 3 + r)] = 1.0;
        for (index_t cc = 0; cc < 3; ++cc) Lw.right()[sz(r * b + 3 * (q - 1) + cc)] = Lo[sz(3 * r + cc)];
      }
    }
    if (e + 1 < K) {
      LowRank& Uw = L.upper(e);
      for (index_t r = 0; r < 3; ++r) {
        Uw.left()[sz((3 * (q - 1) + r) * 3 + r)] = 1.0;
        for (index_t cc = 0; cc < 3; ++cc) Uw.right()[sz(r * b + cc)] = Up[sz(3 * r + cc)];
      }
    }
  }
  return cs;
}

real cond1(std::vector<real> A, std::size_t n) {
  real anorm = 0;
  for (std::size_t j = 0; j < n; ++j) {
    real s = 0;
    for (std::size_t i = 0; i < n; ++i) s += std::abs(A[i * n + j]);
    anorm = std::max(anorm, s);
  }
  std::vector<index_t> piv(n);
  if (solver::lu_factor(A, static_cast<index_t>(n), piv) != 0) return INFINITY;
  const real rc = solver::lu_rcond_estimate(A, static_cast<index_t>(n), piv, anorm);
  return rc > 0 ? 1.0 / rc : INFINITY;
}

struct Result {
  real cond = 0, backward = 0, forward = 0;
};

enum class Mode { none, physical, ruiz };

Result run(real mach, Mode mode) {
  std::unique_ptr<NetworkMatrix> Mp;
  const Case cs = build(Mp, mach, 24, 4);
  NetworkMatrix& M = *Mp;
  const std::size_t n = sz(M.size());
  const auto A = M.to_dense();  // unscaled
  // Physical scales (also used to measure all errors in reference units).
  std::vector<real> prow(n), pcol(n);
  for (std::size_t i = 0; i < n; ++i) {
    pcol[i] = cs.uref[i % 3];
    prow[i] = cs.dt / cs.uref[i % 3];
  }
  Lcg g{2024};
  std::vector<real> xt(n), v(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) xt[i] = cs.uref[i % 3] * g.next();
  M.apply(xt, v);
  Scaling sc{std::vector<real>(n, 1.0), std::vector<real>(n, 1.0)};
  if (mode == Mode::physical) {
    sc.row = prow;
    sc.col = pcol;
    M.scale(sc.row, sc.col);
  } else if (mode == Mode::ruiz) {
    sc = equilibrate_ruiz(M, 4);
  }
  Result r;
  r.cond = cond1(M.to_dense(), n);
  NetworkSolver S(M);
  STDG_CHECK(S.factorize());
  auto x = v;
  for (std::size_t i = 0; i < n; ++i) x[i] *= sc.row[i];
  S.solve_in_place(x);
  for (std::size_t i = 0; i < n; ++i) x[i] *= sc.col[i];
  // Backward error of the physically scaled system D_r A D_c y = D_r v, y = D_c^{-1} x.
  std::vector<real> As(A), ys(n), vs(n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) As[i * n + j] *= prow[i] * pcol[j];
    ys[i] = x[i] / pcol[i];
    vs[i] = v[i] * prow[i];
  }
  r.backward = backward_error(As, ys, vs);
  for (std::size_t i = 0; i < n; ++i)
    r.forward = std::max(r.forward, std::abs(x[i] - xt[i]) / cs.uref[i % 3]);
  return r;
}

}  // namespace

STDG_TEST(conditioning_vs_mach) {
  std::printf("  %-7s | %-26s | %-26s | %-26s\n", "Mach", "cond1: none / phys / Ruiz",
              "backward: none/phys/Ruiz", "forward: none/phys/Ruiz");
  for (const real mach : {0.5, 0.1, 1e-2, 1e-3, 1e-4}) {
    const Result a = run(mach, Mode::none), b = run(mach, Mode::physical), c = run(mach, Mode::ruiz);
    std::printf("  %-7.0e | %8.1e %8.1e %8.1e | %8.1e %8.1e %8.1e | %8.1e %8.1e %8.1e\n", mach,
                a.cond, b.cond, c.cond, a.backward, b.backward, c.backward, a.forward, b.forward,
                c.forward);
    // Scaling removes the unit disparity (energy vs density columns differ by c^2 ~ 1e5).
    STDG_CHECK(b.cond < 1e-2 * a.cond);
    STDG_CHECK(c.cond <= 10.0 * b.cond);
    // With scaling the solve is backward stable in reference units and the forward error is
    // bounded by cond * eps.
    STDG_CHECK(b.backward <= 1e-15 && c.backward <= 1e-15);
    STDG_CHECK(b.forward <= 10.0 * b.cond * 0x1p-52);
    STDG_CHECK(c.forward <= 10.0 * c.cond * 0x1p-52);
  }
}

int main() { return stdg::test::run_all(); }
