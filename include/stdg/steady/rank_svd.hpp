#pragma once
// Direct two-sided enclosure of sigma_min and sigma_max of a dense matrix (WP-SS, SS-RANK,
// issue #189; ruling D89, ADR 0089). Householder bidiagonalization (Golub-Kahan, the
// transformations are not accumulated), then bisection with Sturm counts on the Golub-Kahan
// tridiagonal of the bidiagonal. No sweep cap, no tolerance that can be missed: the operation
// count is fixed by the size and the number of halvings by the number format.
//
// The enclosure is  |sigma~ - sigma| <= delta  for sigma_min and sigma_max, with delta the
// derived backward-error bound of the method (D16). The derivation, with its constants, is in
// src/steady/rank_svd.cpp (section "Error bound") and docs/steady.md section 6.
//
// References: G.H. Golub, W. Kahan, Calculating the singular values and pseudo-inverse of a
// matrix, SIAM J. Numer. Anal. 2 (1965) 205-224; G.H. Golub, C.F. Van Loan, Matrix
// Computations, 4th ed. (2013), Sec. 5.4.8 and 8.6; N.J. Higham, Accuracy and Stability of
// Numerical Algorithms, 2nd ed. (2002), Ch. 19; J.W. Demmel, Applied Numerical Linear Algebra
// (1997), Sec. 5.3 and 5.4 (Sturm counts); W. Kahan, Accurate eigenvalues of a symmetric
// tri-diagonal matrix, Stanford CS41 (1966).

#include <span>
#include <vector>

#include "stdg/core.hpp"

namespace stdg::steady {

/// Outcome of a rank check (ADR 0089 §4). `not_evaluated` fails tests (c) and (d) of ADR 0082.
enum class RankOutcome { regular, deficient, not_evaluated };

[[nodiscard]] const char* to_string(RankOutcome o) noexcept;

/// The table of ADR 0089 §4, with gamma_n = `gamma_n` and the enclosure sigma~ +- delta:
///   deficient      pivot failure, or sigma~_min <= gamma_n sigma~_max (ADR 0026 §5, computed values);
///   regular        no pivot failure and sigma~_min - delta > gamma_n (sigma~_max + delta);
///   not_evaluated  neither. Non-finite values or delta are never regular.
[[nodiscard]] RankOutcome classify_rank(real sigma_min, real sigma_max, real delta, real gamma_n,
                                        bool pivot_failure) noexcept;

/// Result of svd_enclosure().
struct SvdEnclosure {
  /// false: the input has a non-finite entry or an entry above 1e150, or the error bound of the
  /// reduction exceeds its validity limit (sum of reflector bounds S > 1/2). No values then.
  bool ok = false;
  real sigma_min = 0, sigma_max = 0;  ///< sigma~ (computed)
  real delta = 0;                     ///< |sigma~ - sigma| <= delta, both values
  real delta_reduction = 0;           ///< backward error of the bidiagonalization (Weyl)
  real delta_bisection = 0;           ///< Sturm count and last interval, larger of the two values
  real frobenius = 0;                 ///< upper bound of ||A||_F
  real reflector_sum = 0;             ///< S of the derivation (sum of the reflector bounds)
  long halvings_min = 0, halvings_max = 0;
  double seconds_reduction = 0, seconds_bisection = 0;
  std::vector<real> d, e;  ///< the bidiagonal (n entries, n-1 entries), n = min(rows, cols)
};

/// sigma_min and sigma_max of the row-major rows x cols matrix `a` (any shape; the smaller
/// dimension gives the count of singular values). Cost about 4 m n^2 - 4 n^3 / 3 flops for the
/// reduction (m >= n), memory 8 m n bytes.
[[nodiscard]] SvdEnclosure svd_enclosure(std::span<const real> a, index_t rows, index_t cols);

/// Extreme singular values of the upper bidiagonal matrix with diagonal d (n) and
/// superdiagonal e (n-1) by bisection with Sturm counts; abs_error is the bound of the
/// error of both values (Sturm count perturbation and last interval), derived in rank_svd.cpp.
struct BidiagonalExtremes {
  bool ok = false;
  real sigma_min = 0, sigma_max = 0;
  real abs_error = 0;
  long halvings_min = 0, halvings_max = 0;
};
[[nodiscard]] BidiagonalExtremes bidiagonal_extremes(std::span<const real> d, std::span<const real> e);

/// delta of one-sided Jacobi (jacobi_svd) with `sweeps` sweeps on a rows x cols matrix with
/// ||A||_F <= frobenius and largest singular value sigma_max (derivation in rank_svd.cpp).
/// +Inf if the validity limit of the bound is exceeded.
[[nodiscard]] real jacobi_delta(index_t rows, index_t cols, int sweeps, real frobenius, real sigma_max) noexcept;

/// Upper bound of ||A||_F of a row-major matrix, with the rounding of its evaluation.
[[nodiscard]] real frobenius_upper_bound(std::span<const real> a) noexcept;

}  // namespace stdg::steady
