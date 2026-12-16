#pragma once
// Slab-size guard from the largest real growth rate (T4 5.3) and its ingredients. WP L2b-PK.
//
// For u' = omega u the slab-end value of DG(N) is R_N(z) u^-, z = omega h, with R_N = P_N/Q_{N+1}
// the (N, N+1) Pade approximant (T4 Prop. 5.2).
//   even N: Q_{N+1} has one positive real zero p_N; the slab matrix is singular there, and R_N < 0
//           beyond it. The slab interior turns negative before p_N for N >= 4. T4 binds
//           h omega <= p_N / 2.
//   odd N:  no real pole. The slab interior polynomial of a growing mode first reaches zero at
//           z*_N (1.50, 3.24, 5.02, 6.81 for N = 1, 3, 5, 7; T4 prints 5.03 for N = 5, an
//           erratum: z*_5 = 5.0234). T4 binds h omega <= z*_N (no margin; see march.hpp).
// p_N and z*_N are computed here from their definitions, not tabulated: p_N is the root of the
// closed-form Q_{N+1}; z*_N is the smallest z > 0 at which min_s u(s; z) = 0 for the DG(N)
// solution of u' = z u, u^- = 1.
// The growth rate omega is the largest real eigenvalue of the linearised system. The guard
// is applied only for omega > 0. Complex growing modes (odd N; feedback oscillations) are not
// bounded by this guard (T4 5.3 states no quantitative bound for them); they are reported.

#include <complex>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/kinetics/galerkin.hpp"
#include "stdg/kinetics/model.hpp"

namespace stdg::kinetics {

/// Coefficients of P_N and Q_{N+1} in powers of z (T4 Prop. 5.2), long double.
[[nodiscard]] std::vector<long double> pade_numerator(std::size_t N);
[[nodiscard]] std::vector<long double> pade_denominator(std::size_t N);

/// Smallest positive real zero of Q_{N+1} (exists for even N); NaN if there is none (odd N).
[[nodiscard]] real pade_real_pole(std::size_t N);

/// Eigenvalues of a dense real n x n matrix (row-major): Householder reduction to Hessenberg
/// form and the Francis double-shift QR iteration. Throws if the iteration does not deflate.
[[nodiscard]] std::vector<std::complex<real>> eigenvalues(std::span<const real> a, std::size_t n);

/// Largest real eigenvalue (-inf if all eigenvalues are complex), plus the largest real part
/// over all eigenvalues.
struct GrowthRate {
  real omega_real = -std::numeric_limits<real>::infinity();
  real max_real_part = -std::numeric_limits<real>::infinity();
};
[[nodiscard]] GrowthRate growth_rate(std::span<const real> a, std::size_t n);

/// Linearisation of the core equations (n, d, poisons) about the state y at reactivity rho
/// (the full rho of T4 2.1 except the poison terms, which are taken from y): matrix
/// E^{-1} dF/dy (Lambda > 0) or, for Lambda = 0, the reduced matrix after eliminating the
/// algebraic n-row (T4 5.5). Returns the row-major matrix and its dimension.
[[nodiscard]] std::vector<real> core_linearisation(const KineticsModel& m, std::span<const real> y, real rho,
                                                   std::size_t& dim);

/// Minimum over s in [0, 1] of the DG(N) solution polynomial of u' = z u (h = 1), u^- = 1.
template <std::size_t N>
[[nodiscard]] real dg_scalar_interior_min(real z);

/// z*_N: smallest z > 0 with dg_scalar_interior_min(z) = 0 (computed once, by bisection).
template <std::size_t N>
[[nodiscard]] real dg_interior_sign_limit();

/// Guard limit on h omega (T4 5.3, binding): p_N / 2 for even N, z*_N for odd N.
template <std::size_t N>
[[nodiscard]] real step_guard_limit() {
  if constexpr (N % 2 == 0) {
    static const real v = 0.5 * pade_real_pole(N);
    return v;
  } else {
    return dg_interior_sign_limit<N>();
  }
}

// ------------------------------------------------------------------ template definitions

namespace detail {
/// Coefficients of the DG(N) solution of u' = z u on one slab with u^- = 1 (h = 1).
template <std::size_t N>
std::array<long double, N + 1> dg_scalar_solution(real z) {
  const auto& o = GalerkinOps<N>::get();
  constexpr std::size_t n1 = N + 1;
  std::array<long double, n1 * n1> A{};
  std::array<long double, n1> b{};
  for (std::size_t i = 0; i < n1; ++i) {
    for (std::size_t k = 0; k < n1; ++k) A[i * n1 + k] = static_cast<long double>(o.k(i, k)) - 0.5L * z * o.m(i, k);
    b[i] = o.L[i];
  }
  for (std::size_t c = 0; c < n1; ++c) {
    std::size_t p = c;
    for (std::size_t r = c + 1; r < n1; ++r)
      if (std::abs(A[r * n1 + c]) > std::abs(A[p * n1 + c])) p = r;
    for (std::size_t k = 0; k < n1; ++k) std::swap(A[c * n1 + k], A[p * n1 + k]);
    std::swap(b[c], b[p]);
    for (std::size_t r = c + 1; r < n1; ++r) {
      const long double f = A[r * n1 + c] / A[c * n1 + c];
      for (std::size_t k = c; k < n1; ++k) A[r * n1 + k] -= f * A[c * n1 + k];
      b[r] -= f * b[c];
    }
  }
  std::array<long double, n1> x{};
  for (std::size_t i = n1; i-- > 0;) {
    long double s = b[i];
    for (std::size_t k = i + 1; k < n1; ++k) s -= A[i * n1 + k] * x[k];
    x[i] = s / A[i * n1 + i];
  }
  return x;
}
long double cheb_eval_ld(const long double* c, std::size_t n, long double x);
long double poly_min_on_interval(const long double* c, std::size_t n);
}  // namespace detail

template <std::size_t N>
real dg_scalar_interior_min(real z) {
  const auto c = detail::dg_scalar_solution<N>(z);
  return static_cast<real>(detail::poly_min_on_interval(c.data(), c.size()));
}

template <std::size_t N>
real dg_interior_sign_limit() {
  static const real v = [] {
    // March z upward until the interior minimum is negative (the min is 1 at z = 0), then bisect.
    real lo = 0, hi = 0.25;
    while (dg_scalar_interior_min<N>(hi) > 0) {
      lo = hi;
      hi += 0.25;
      expects(hi < 100, "dg_interior_sign_limit: no sign change below z = 100");
    }
    for (int it = 0; it < 200 && hi - lo > 4 * std::numeric_limits<real>::epsilon() * hi; ++it) {
      const real mid = 0.5 * (lo + hi);
      (dg_scalar_interior_min<N>(mid) > 0 ? lo : hi) = mid;
    }
    return lo;
  }();
  return v;
}

}  // namespace stdg::kinetics
