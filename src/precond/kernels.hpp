#pragma once
// Internal dense kernels of stdg::precond (row-major, explicit leading dimensions). WP L1-E.

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "stdg/core.hpp"

namespace stdg::precond::detail {

using std::size_t;

[[nodiscard]] inline size_t sz(index_t i) { return static_cast<size_t>(i); }

/// C (m x n, ldc) += alpha * A (m x k, lda) * B (k x n, ldb).
inline void gemm_add(size_t m, size_t n, size_t k, real alpha, const real* A, size_t lda,
                     const real* B, size_t ldb, real* C, size_t ldc) {
  for (size_t i = 0; i < m; ++i) {
    real* ci = C + i * ldc;
    for (size_t l = 0; l < k; ++l) {
      const real a = alpha * A[i * lda + l];
      if (a == 0.0) continue;
      const real* bl = B + l * ldb;
      for (size_t j = 0; j < n; ++j) ci[j] += a * bl[j];
    }
  }
}

/// y (m) += alpha * A (m x n, lda) * x (n).
inline void gemv_add(size_t m, size_t n, real alpha, const real* A, size_t lda, const real* x,
                     real* y) {
  for (size_t i = 0; i < m; ++i) {
    real s = 0.0;
    const real* ai = A + i * lda;
    for (size_t j = 0; j < n; ++j) s += ai[j] * x[j];
    y[i] += alpha * s;
  }
}

[[nodiscard]] inline real max_abs(const real* a, size_t n) {
  real m = 0.0;
  for (size_t i = 0; i < n; ++i) m = std::max(m, std::abs(a[i]));
  return m;
}

}  // namespace stdg::precond::detail
