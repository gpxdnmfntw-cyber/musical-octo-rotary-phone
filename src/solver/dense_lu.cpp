// Dense LU with partial pivoting (right-looking, row-major). Owner: WP L0-C.
// Algorithm: Gaussian elimination with partial pivoting, e.g. Golub & Van Loan,
// Matrix Computations, 4th ed., Johns Hopkins University Press (2013), Sec. 3.4.

#include "stdg/solver/dense_lu.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace stdg::solver {

index_t lu_factor(std::span<real> a, index_t n, std::span<index_t> piv) {
  expects(n >= 0, "lu_factor: n >= 0");
  expects(a.size() == static_cast<std::size_t>(n * n), "lu_factor: a.size() == n*n");
  expects(piv.size() == static_cast<std::size_t>(n), "lu_factor: piv.size() == n");
  real* A = a.data();
  index_t* p = piv.data();
  index_t info = 0;
  for (index_t k = 0; k < n; ++k) {
    // Pivot search in column k.
    index_t r = k;
    real amax = std::abs(A[k * n + k]);
    for (index_t i = k + 1; i < n; ++i) {
      const real v = std::abs(A[i * n + k]);
      if (v > amax) {
        amax = v;
        r = i;
      }
    }
    p[k] = r;
    if (r != k) {
      for (index_t j = 0; j < n; ++j) std::swap(A[k * n + j], A[r * n + j]);
    }
    const real pivot = A[k * n + k];
    if (pivot == real{0} || !std::isfinite(pivot)) {
      if (info == 0) info = k + 1;
      continue;  // leave column as is; factorization of the rest proceeds
    }
    const real inv = real{1} / pivot;
    for (index_t i = k + 1; i < n; ++i) {
      real* Ai = A + i * n;
      const real l = Ai[k] * inv;
      Ai[k] = l;
      if (l == real{0}) continue;
      const real* Ak = A + k * n;
      for (index_t j = k + 1; j < n; ++j) Ai[j] -= l * Ak[j];
    }
  }
  return info;
}

namespace {
// lu_solve runs on every preconditioner application, so its size checks are
// debug-only (BlockJacobi validates the sizes once per call).
inline void debug_expects([[maybe_unused]] bool cond, [[maybe_unused]] const char* what) {
#ifndef NDEBUG
  expects(cond, what);
#endif
}
}  // namespace

void lu_solve(std::span<const real> lu, index_t n, std::span<const index_t> piv,
              std::span<real> b) {
  debug_expects(n >= 0, "lu_solve: n >= 0");
  debug_expects(lu.size() == static_cast<std::size_t>(n * n), "lu_solve: lu.size() == n*n");
  debug_expects(piv.size() == static_cast<std::size_t>(n), "lu_solve: piv.size() == n");
  debug_expects(b.size() == static_cast<std::size_t>(n), "lu_solve: b.size() == n");
  const real* A = lu.data();
  const index_t* p = piv.data();
  real* x = b.data();
  // Apply row interchanges: x <- P b.
  for (index_t k = 0; k < n; ++k) {
    if (p[k] != k) std::swap(x[k], x[p[k]]);
  }
  // Forward substitution with unit lower L.
  for (index_t i = 1; i < n; ++i) {
    const real* Ai = A + i * n;
    real s = x[i];
    for (index_t j = 0; j < i; ++j) s -= Ai[j] * x[j];
    x[i] = s;
  }
  // Back substitution with U.
  for (index_t i = n - 1; i >= 0; --i) {
    const real* Ai = A + i * n;
    real s = x[i];
    for (index_t j = i + 1; j < n; ++j) s -= Ai[j] * x[j];
    x[i] = s / Ai[i];
  }
}

real LuReport::pivot_ratio() const noexcept {
  if (info != 0 || !finite) return std::numeric_limits<real>::infinity();
  if (pivot_min == real{0}) return std::numeric_limits<real>::infinity();
  return pivot_max / pivot_min;
}

LuReport lu_factor_checked(std::span<real> a, index_t n, std::span<index_t> piv) {
  expects(n >= 0, "lu_factor_checked: n >= 0");
  expects(a.size() == static_cast<std::size_t>(n * n), "lu_factor_checked: a.size() == n*n");
  LuReport r;
  // ||A||_1 before the factorization overwrites A (NaN propagates by design).
  for (index_t j = 0; j < n; ++j) {
    real s = 0;
    for (index_t i = 0; i < n; ++i) s += std::abs(a[static_cast<std::size_t>(i * n + j)]);
    if (!(s <= r.norm1)) r.norm1 = s;  // also takes NaN
  }
  r.info = lu_factor(a, n, piv);
  r.pivot_min = n > 0 ? std::numeric_limits<real>::infinity() : real{1};
  r.pivot_max = n > 0 ? real{0} : real{1};
  for (index_t i = 0; i < n; ++i) {
    const real d = std::abs(a[static_cast<std::size_t>(i * n + i)]);
    r.pivot_min = std::min(r.pivot_min, d);
    r.pivot_max = std::max(r.pivot_max, d);
  }
  r.finite = std::isfinite(r.norm1);
  for (const real x : a) {
    if (!std::isfinite(x)) {
      r.finite = false;
      break;
    }
  }
  return r;
}

void lu_solve_transpose(std::span<const real> lu, index_t n, std::span<const index_t> piv,
                        std::span<real> b) {
  expects(n >= 0, "lu_solve_transpose: n >= 0");
  expects(lu.size() == static_cast<std::size_t>(n * n), "lu_solve_transpose: lu.size() == n*n");
  expects(piv.size() == static_cast<std::size_t>(n), "lu_solve_transpose: piv.size() == n");
  expects(b.size() == static_cast<std::size_t>(n), "lu_solve_transpose: b.size() == n");
  // P A = L U  =>  A^T = U^T L^T P: solve U^T w = b, L^T z = w, x = P^T z.
  const real* A = lu.data();
  real* x = b.data();
  for (index_t i = 0; i < n; ++i) {
    real s = x[i];
    for (index_t j = 0; j < i; ++j) s -= A[j * n + i] * x[j];
    x[i] = s / A[i * n + i];
  }
  for (index_t i = n - 1; i >= 0; --i) {
    real s = x[i];
    for (index_t j = i + 1; j < n; ++j) s -= A[j * n + i] * x[j];
    x[i] = s;
  }
  for (index_t k = n - 1; k >= 0; --k) {
    if (piv[static_cast<std::size_t>(k)] != k) std::swap(x[k], x[piv[static_cast<std::size_t>(k)]]);
  }
}

real lu_rcond_estimate(std::span<const real> lu, index_t n, std::span<const index_t> piv,
                       real anorm1) {
  expects(n >= 0, "lu_rcond_estimate: n >= 0");
  if (n == 0) return 1;
  if (!(anorm1 > 0) || !std::isfinite(anorm1)) return 0;
  for (index_t i = 0; i < n; ++i) {
    const real d = lu[static_cast<std::size_t>(i * n + i)];
    if (d == real{0} || !std::isfinite(d)) return 0;
  }
  const auto un = static_cast<std::size_t>(n);
  auto norm1 = [](const std::vector<real>& v) {
    real s = 0;
    for (const real x : v) s += std::abs(x);
    return s;
  };
  // Higham (1988), Algorithm 4.1 with the alternating-vector safeguard.
  std::vector<real> x(un, real{1} / static_cast<real>(n)), xi(un), z(un);
  std::vector<real> y = x;
  lu_solve(lu, n, piv, y);
  real est = norm1(y);
  if (n == 1) return std::isfinite(est) && est > 0 ? 1 / (anorm1 * est) : 0;
  index_t jprev = -1;
  for (int iter = 0; iter < 5; ++iter) {
    for (std::size_t i = 0; i < un; ++i) xi[i] = y[i] >= 0 ? real{1} : real{-1};
    z = xi;
    lu_solve_transpose(lu, n, piv, z);
    index_t j = 0;
    real zmax = 0;
    for (std::size_t i = 0; i < un; ++i) {
      if (std::abs(z[i]) > zmax) {
        zmax = std::abs(z[i]);
        j = static_cast<index_t>(i);
      }
    }
    real zx = 0;
    for (std::size_t i = 0; i < un; ++i) zx += z[i] * x[i];
    if ((iter > 0 && zmax <= zx) || j == jprev) break;
    jprev = j;
    std::fill(x.begin(), x.end(), real{0});
    x[static_cast<std::size_t>(j)] = 1;
    y = x;
    lu_solve(lu, n, piv, y);
    est = std::max(est, norm1(y));
  }
  // Alternating-sign vector (catches cases the power-like iteration misses).
  real sgn = 1;
  for (std::size_t i = 0; i < un; ++i) {
    x[i] = sgn * (1 + static_cast<real>(i) / static_cast<real>(n - 1));
    sgn = -sgn;
  }
  y = x;
  lu_solve(lu, n, piv, y);
  est = std::max(est, 2 * norm1(y) / (3 * static_cast<real>(n)));
  if (!std::isfinite(est) || est <= 0) return 0;
  return 1 / (anorm1 * est);
}

}  // namespace stdg::solver
