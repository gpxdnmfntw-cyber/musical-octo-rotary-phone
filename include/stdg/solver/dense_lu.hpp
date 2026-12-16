#pragma once
// Small dense LU factorization with partial pivoting. Owner: WP L0-C.
//
// Used for the element-block-Jacobi preconditioner (blocks of size
// (N+1)^2 * nvar, up to a few hundred). Row-major storage, in place, no
// allocation (except the optional condition estimate), no SUNDIALS dependency.
//
// References: G.H. Golub, C.F. Van Loan, Matrix Computations, 4th ed. (2013),
// Sec. 3.4; W.W. Hager, Condition estimates, SIAM J. Sci. Stat. Comput. 5
// (1984) 311-316; N.J. Higham, FORTRAN codes for estimating the one-norm of a
// real or complex matrix, with applications to condition estimation, ACM Trans.
// Math. Softw. 14 (1988) 381-396.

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

/// Diagnostics of lu_factor_checked().
struct LuReport {
  /// As the return value of lu_factor (0, or k+1 for the first zero/non-finite pivot).
  index_t info = 0;
  /// False if the computed factors contain a NaN/Inf anywhere (including the
  /// strictly upper triangle, which lu_factor's pivot test never inspects).
  bool finite = true;
  real pivot_min = 0;  ///< min_i |U_ii| (0 if a pivot is zero; NaN if non-finite)
  real pivot_max = 0;  ///< max_i |U_ii|
  real norm1 = 0;      ///< ||A||_1 of the input matrix (max absolute column sum)

  /// max|U_ii| / min|U_ii| (+Inf if singular or non-finite; 1 for n = 0). A
  /// cheap lower bound proxy for the conditioning, not an estimate of cond(A).
  [[nodiscard]] real pivot_ratio() const noexcept;
  /// True if info == 0 and the factors are finite.
  [[nodiscard]] bool ok() const noexcept { return info == 0 && finite; }
};

/// lu_factor plus conditioning diagnostics: pivot extrema, ||A||_1 (computed
/// before the factorization overwrites A) and a scan of the factors for
/// NaN/Inf. Costs O(n^2) on top of the O(n^3) factorization.
[[nodiscard]] LuReport lu_factor_checked(std::span<real> a, index_t n, std::span<index_t> piv);

/// Solve A^T x = b in place using the output of lu_factor.
void lu_solve_transpose(std::span<const real> lu, index_t n, std::span<const index_t> piv,
                        std::span<real> b);

/// Estimate of the reciprocal 1-norm condition number 1 / (||A||_1 ||A^{-1}||_1)
/// from the LU factors (Hager's method in the form of Higham, 1988; the same
/// algorithm as LAPACK xGECON/xLACON). `anorm1` is ||A||_1 of the original
/// matrix (LuReport::norm1). The estimate of ||A^{-1}||_1 is a lower bound that
/// is usually within a factor 3 of the true value; costs a few O(n^2) solves
/// and allocates O(n). Returns 0 if the factors are singular/non-finite.
[[nodiscard]] real lu_rcond_estimate(std::span<const real> lu, index_t n,
                                     std::span<const index_t> piv, real anorm1);

/// Solve A x = b in place (`b` holds x on return) using the output of
/// lu_factor. Preconditions as for lu_factor; b.size() == n.
void lu_solve(std::span<const real> lu, index_t n, std::span<const index_t> piv,
              std::span<real> b);

}  // namespace stdg::solver
