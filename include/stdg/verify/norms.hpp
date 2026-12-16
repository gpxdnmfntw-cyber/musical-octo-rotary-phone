#pragma once
// Error norms over Chebyshev elements and convergence-rate utilities (WP L1-V).
//
// An element is an interval [a, b] carrying a Chebyshev series (coefficients c_0..c_N of
// T_n(xi), xi = (2 s - a - b)/(b - a)). The error e(s) = u_h(s) - u(s) of a numerical
// Chebyshev field against an exact (arbitrary callable) solution is integrated per element
// from its values at the padded CGL nodes xi_k = cos(pi k/M): the integrand |e|^q (q = 1, 2)
// is sampled at the M+1 nodes, transformed with the DCT-I of stdg::cheb and integrated
// exactly in Chebyshev coefficients (Clenshaw-Curtis). L-inf is the maximum over the padded
// nodes (which include the element endpoints). M = 64 by default, so smooth fields are
// integrated to round-off, and fields with a jump to O(M^-2) per cell (L1: O(h) global;
// use the cell-wise helper to exclude cells containing the discontinuity if required).
//
// Convergence rates: p_k = ln(e_{k-1}/e_k)/ln(h_{k-1}/h_k) between successive refinements,
// and the least-squares slope of ln e vs ln h.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

#include "stdg/cheb/calculus.hpp"
#include "stdg/cheb/runtime.hpp"
#include "stdg/core.hpp"

namespace stdg::verify {

struct ErrorNorms {
  real l1 = 0, l2 = 0, linf = 0;  ///< l1 = int |e|, l2 = sqrt(int e^2), linf = max |e| (not normalised)
  real measure = 0;               ///< total length of the accumulated elements
  /// Domain-averaged forms (L1 / |Omega|, L2 / sqrt|Omega|), independent of the domain size.
  [[nodiscard]] real l1_mean() const noexcept { return measure > 0 ? l1 / measure : 0; }
  [[nodiscard]] real l2_mean() const noexcept { return measure > 0 ? l2 / std::sqrt(measure) : 0; }
};

/// Accumulates norms element by element. Padding M+1 CGL nodes (default M = 64).
template <std::size_t M = 64>
class ErrorAccumulator {
public:
  /// Add element [a, b] with error function e(s) (callable real -> real).
  template <class ErrFn>
  void add_error(real a, real b, ErrFn&& e) {
    std::array<real, M + 1> v1{}, v2{};
    std::array<real, M + 1> nodes{};
    cheb::cgl_nodes(M, nodes);
    for (std::size_t k = 0; k <= M; ++k) {
      const real s = 0.5 * (a + b) + 0.5 * (b - a) * nodes[k];
      const real ev = e(s);
      v1[k] = std::abs(ev);
      v2[k] = ev * ev;
      linf_ = std::max(linf_, v1[k]);
    }
    const real h = b - a;
    l1_ += 0.5 * h * integrate(v1);
    l2sq_ += 0.5 * h * integrate(v2);
    measure_ += h;
  }
  /// Add element [a, b] with Chebyshev coefficients `c` (degree c.size()-1) and exact solution
  /// `exact(s)`; `scale` multiplies the error (use it for non-dimensionalisation).
  template <class ExactFn>
  void add(real a, real b, std::span<const real> c, ExactFn&& exact, real scale = 1) {
    add_error(a, b, [&](real s) {
      const real xi = (2 * s - a - b) / (b - a);
      return scale * (cheb::eval(c, xi) - exact(s));
    });
  }
  [[nodiscard]] ErrorNorms result() const noexcept {
    return {l1_, std::sqrt(l2sq_), linf_, measure_};
  }

private:
  static real integrate(const std::array<real, M + 1>& v) {
    std::array<real, M + 1> c{};
    cheb::values_to_coeffs(v, c);
    return cheb::integral(c);
  }
  real l1_ = 0, l2sq_ = 0, linf_ = 0, measure_ = 0;
};

/// Observed order between two successive refinements.
[[nodiscard]] inline real observed_order(real h_coarse, real e_coarse, real h_fine, real e_fine) {
  return std::log(e_coarse / e_fine) / std::log(h_coarse / h_fine);
}

/// Pairwise observed orders for a refinement sequence (h and e of equal length >= 2).
[[nodiscard]] inline std::vector<real> pairwise_orders(std::span<const real> h, std::span<const real> e) {
  expects(h.size() == e.size() && h.size() >= 2, "pairwise_orders: need >= 2 levels");
  std::vector<real> r;
  for (std::size_t i = 1; i < h.size(); ++i) r.push_back(observed_order(h[i - 1], e[i - 1], h[i], e[i]));
  return r;
}

/// Least-squares slope of ln e over ln h.
[[nodiscard]] inline real fitted_order(std::span<const real> h, std::span<const real> e) {
  expects(h.size() == e.size() && h.size() >= 2, "fitted_order: need >= 2 levels");
  const auto n = static_cast<real>(h.size());
  real sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (std::size_t i = 0; i < h.size(); ++i) {
    const real x = std::log(h[i]), y = std::log(e[i]);
    sx += x;
    sy += y;
    sxx += x * x;
    sxy += x * y;
  }
  return (n * sxy - sx * sy) / (n * sxx - sx * sx);
}

/// Result of the derived order criterion (no hand-picked tolerance, PLAN.md D16).
struct OrderVerdict {
  real p_last;        ///< observed order of the finest pair
  real p_prev;        ///< observed order of the next finer-to-coarser pair
  real p_limit;       ///< extrapolated asymptotic order
  real uncertainty;   ///< |p_last - p_prev|, the extrapolation uncertainty
  bool pass;
};

/// Order criterion derived from the data and the theory (no hand-picked tolerance). For a
/// refinement sequence the errors behave as e(h) = C h^p (1 + a h^q + ...), so the observed
/// orders converge to the theoretical order p. From the two finest pairs (p_prev, p_last)
/// the asymptotic order is extrapolated as p_limit = p_last + (p_last - p_prev) (geometric
/// convergence of the observed orders with ratio 1/2, the slowest rate for q >= 1 and a
/// refinement factor 2) and the extrapolation uncertainty is |p_last - p_prev|. The study
/// passes iff the expected order lies in [min(p_prev,p_last,p_limit) - unc,
/// max(p_prev,p_last,p_limit) + unc] (the hull of the three estimates, widened by the
/// uncertainty, so that a monotone approach from either side and a mild overshoot are
/// accepted); the lower edge is dropped when `two_sided` is false (superconvergence is then
/// not penalised). The
/// comparison carries a slack of 1e-12 for the round-off of the logarithms only. Needs >= 3
/// levels. An unconverged mesh (large unc) is therefore not failed for a wrong reason, but
/// it also cannot confirm a wrong order: if the interval does not contain the expected
/// order, refine further.
[[nodiscard]] inline OrderVerdict order_verdict(std::span<const real> h, std::span<const real> e,
                                                real expected, bool two_sided = true) {
  expects(h.size() >= 3 && h.size() == e.size(), "order_verdict: need >= 3 levels");
  const auto pw = pairwise_orders(h, e);
  const real pl = pw[pw.size() - 1], pp = pw[pw.size() - 2];
  OrderVerdict v{pl, pp, pl + (pl - pp), std::abs(pl - pp), false};
  const real slack = 1e-12;
  const real hi = std::max({pl, pp, v.p_limit}), lo = std::min({pl, pp, v.p_limit});
  const bool lower = hi + v.uncertainty + slack >= expected;
  const bool upper = !two_sided || lo - v.uncertainty - slack <= expected;
  v.pass = lower && upper;
  return v;
}

/// Round-off bound for an identity evaluated with n_ops accumulated floating-point operations
/// (worst-case linear growth, Higham, "Accuracy and Stability of Numerical Algorithms",
/// 2nd ed., SIAM (2002), Ch. 3: |error| <= gamma_n sum|terms|, gamma_n = n u/(1 - n u),
/// u = eps/2). Returns gamma_n * scale where `scale` is the sum of the absolute values of
/// the terms entering the identity.
[[nodiscard]] inline real roundoff_bound(std::size_t n_ops, real scale) {
  const real u = 0.5 * std::numeric_limits<real>::epsilon();
  const real n = static_cast<real>(n_ops);
  return n * u / (1 - n * u) * scale;
}

}  // namespace stdg::verify
