// Dense LU with partial pivoting (right-looking, row-major). Owner: WP L0-C.
// Algorithm: Gaussian elimination with partial pivoting, e.g. Golub & Van Loan,
// Matrix Computations, 4th ed., Johns Hopkins University Press (2013), Sec. 3.4.

#include "stdg/solver/dense_lu.hpp"

#include <cmath>
#include <utility>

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

void lu_solve(std::span<const real> lu, index_t n, std::span<const index_t> piv,
              std::span<real> b) {
  expects(n >= 0, "lu_solve: n >= 0");
  expects(lu.size() == static_cast<std::size_t>(n * n), "lu_solve: lu.size() == n*n");
  expects(piv.size() == static_cast<std::size_t>(n), "lu_solve: piv.size() == n");
  expects(b.size() == static_cast<std::size_t>(n), "lu_solve: b.size() == n");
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

}  // namespace stdg::solver
