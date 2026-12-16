#pragma once
// Small dense LU factorization with partial pivoting. Owner: WP L0-C.
//
// Used for the element-block-Jacobi preconditioner (blocks of size
// (N+1)^2 * nvar, up to a few hundred). Row-major storage, in place, no
// allocation, no SUNDIALS dependency.

#include <span>

#include "stdg/core.hpp"

namespace stdg::solver {

/// LU-factorize the row-major n-by-n matrix `a` in place with partial (row)
/// pivoting: P A = L U, L unit lower triangular (stored strictly below the
/// diagonal), U upper triangular (on and above). `piv[k]` is the row
/// interchanged with row k at elimination step k.
///
/// Returns 0 on success, or k+1 if the pivot at step k is exactly zero or not
/// finite (A is singular to working precision; same convention as LAPACK
/// xGETRF's INFO). The factorization is completed in either case.
/// Preconditions: a.size() == n*n, piv.size() == n, n >= 0.
[[nodiscard]] index_t lu_factor(std::span<real> a, index_t n, std::span<index_t> piv);

/// Solve A x = b in place (`b` holds x on return) using the output of
/// lu_factor. Preconditions as for lu_factor; b.size() == n.
void lu_solve(std::span<const real> lu, index_t n, std::span<const index_t> piv,
              std::span<real> b);

}  // namespace stdg::solver
