#pragma once
// Exact Galerkin operators of the upwind time-DG(N) in the Chebyshev basis (T4 section 5.1,
// variant E; section 6.2E). WP L2b-PK (#57).
//
// Slab [t_n, t_n + h], reference coordinate xi in [-1, 1], t = t_n + h (xi + 1)/2. A component
// is u(xi) = sum_k u_k T_k(xi) (Chebyshev coefficients, D15). It is tested with T_i, i = 0..N.
// Every integral is exact (rational closed forms evaluated in long double):
//
//   I_m       = int T_m dxi            = 2/(1-m^2) for even m, 0 for odd m
//   M_ik      = int T_i T_k            = (I_{i+k} + I_{|i-k|}) / 2           k = 0..2N
//   T3_ikp    = int T_i T_k T_p        = (I_{i+k+p} + I_{|i+k-p|} + I_{|i-k|+p} + I_{||i-k|-p|}) / 4
//   A_ik      = int T_i T_k'           (T_k' from the Chebyshev derivative recurrence)
//   L_k       = T_k(-1) = (-1)^k       (upwind trace at the slab start)
//   K_ik      = A_ik + L_i L_k         (DG time operator with the upwind jump)
//
// The upwind DG(N) equation E u' = F(u) (T4 0.1) is, row i,
//   E [ sum_k K_ik u_k - L_i u^- ] - (h/2) int T_i F(u) dxi = 0.
// Products of unknowns are tested exactly with T3. A non-polynomial factor r(t) (prescribed
// rho_ext, feedback reactivity, capture correction) is first interpolated at the M = 2N+1 CGL
// nodes of the slab (padded interpolation, T4 5.4). Its degree-2N coefficients r_p then enter
// sum_p T3_ikp r_p: the interpolant multiplies the unknown exactly and the product is tested
// exactly.

#include <array>
#include <cmath>
#include <cstddef>

#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/typed.hpp"
#include "stdg/core.hpp"

namespace stdg::kinetics {

template <std::size_t N>
struct GalerkinOps {
  static_assert(N >= 1, "kinetics slab: DG degree N >= 1 (N = 0 is implicit Euler; not provided)");
  static constexpr std::size_t n1 = N + 1;   ///< trial/test functions per component
  static constexpr std::size_t P = 2 * N;    ///< padded degree (M = 2N+1 CGL nodes)
  static constexpr std::size_t np = P + 1;

  std::array<real, n1> L{};             ///< T_k(-1)
  std::array<real, np> I{};             ///< int T_m, m = 0..2N
  std::array<real, n1 * np> M{};        ///< M_ik, k = 0..2N (row i, stride np)
  std::array<real, n1 * n1> K{};        ///< A_ik + L_i L_k
  std::array<real, n1 * n1 * np> T3{};  ///< T3_ikp at [(i*n1 + k)*np + p]

  [[nodiscard]] real m(std::size_t i, std::size_t k) const noexcept { return M[i * np + k]; }
  [[nodiscard]] real k(std::size_t i, std::size_t j) const noexcept { return K[i * n1 + j]; }
  [[nodiscard]] real t3(std::size_t i, std::size_t k, std::size_t p) const noexcept {
    return T3[(i * n1 + k) * np + p];
  }

  /// Padded CGL nodes xi_m = cos(pi m / 2N), m = 0..2N (descending).
  [[nodiscard]] static const std::array<real, np>& nodes() { return cheb::cgl_nodes<P>(); }

  GalerkinOps() {
    auto Im = [](std::size_t mm) -> long double {
      return (mm % 2 == 1) ? 0.0L : 2.0L / (1.0L - static_cast<long double>(mm) * static_cast<long double>(mm));
    };
    auto ad = [](std::size_t a, std::size_t b) { return a > b ? a - b : b - a; };
    for (std::size_t i = 0; i < n1; ++i) L[i] = (i % 2 == 0) ? 1.0 : -1.0;
    for (std::size_t mm = 0; mm < np; ++mm) I[mm] = static_cast<real>(Im(mm));
    std::array<long double, n1 * np> Ml{};
    for (std::size_t i = 0; i < n1; ++i)
      for (std::size_t kk = 0; kk < np; ++kk) {
        Ml[i * np + kk] = 0.5L * (Im(i + kk) + Im(ad(i, kk)));
        M[i * np + kk] = static_cast<real>(Ml[i * np + kk]);
      }
    for (std::size_t i = 0; i < n1; ++i)
      for (std::size_t kk = 0; kk < n1; ++kk)
        for (std::size_t p = 0; p < np; ++p)
          T3[(i * n1 + kk) * np + p] = static_cast<real>(
              0.25L * (Im(i + kk + p) + Im(ad(i + kk, p)) + Im(ad(i, kk) + p) + Im(ad(ad(i, kk), p))));
    // T_k' = sum_{l < k, k-l odd} c_l T_l with c_l = 2k (l > 0), k (l = 0).
    for (std::size_t i = 0; i < n1; ++i)
      for (std::size_t kk = 0; kk < n1; ++kk) {
        long double a = 0;
        for (std::size_t l = 0; l < kk; ++l)
          if ((kk - l) % 2 == 1) a += (l == 0 ? static_cast<long double>(kk) : 2.0L * static_cast<long double>(kk)) * Ml[i * np + l];
        K[i * n1 + kk] = static_cast<real>(a + static_cast<long double>(L[i] * L[kk]));
      }
  }

  [[nodiscard]] static const GalerkinOps& get() {
    static const GalerkinOps ops;
    return ops;
  }
};

/// Coefficients (degree 2N) of the padded CGL interpolant of f(t) on the slab [t0, t0 + h].
template <std::size_t N, class F>
[[nodiscard]] cheb::typed::coeffs<2 * N> padded_interpolant(F&& f, real t0, real h) {
  const auto nod = cheb::typed::sample<2 * N>([&](real xi) { return f(t0 + 0.5 * h * (xi + 1)); });
  return cheb::typed::from_nodes(nod);
}

}  // namespace stdg::kinetics
