#pragma once
// Prescribed time dependence of boundary data, pump head and valve openings (WP L1-C,
// issue #45). Every series is a Chebyshev series in time on [t0, t1] (PLAN.md D15); outside
// the interval the end values are held. A constant is a one-term series without interval.

#include <span>
#include <vector>

#include "stdg/core.hpp"

namespace stdg::net {

class TimeSeries {
public:
  /// The constant zero.
  TimeSeries() : c_{0.0} {}

  [[nodiscard]] static TimeSeries constant(real v);
  /// sum_k c_k T_k(xi), xi = (2t - t0 - t1)/(t1 - t0); requires t1 > t0 and >= 1 coefficient.
  [[nodiscard]] static TimeSeries chebyshev(real t0, real t1, std::vector<real> coeffs);
  /// Linear from v0 at t0 to v1 at t1 (exactly two Chebyshev terms).
  [[nodiscard]] static TimeSeries ramp(real t0, real t1, real v0, real v1);
  /// Interpolant through values at the CGL (cos(pi j/N)) times of [t0, t1], given in
  /// ascending time (v.size() >= 2; the nodes are t0 + (t1-t0)(1 - cos(pi j/N))/2).
  [[nodiscard]] static TimeSeries from_cgl_values(real t0, real t1, std::span<const real> v);

  [[nodiscard]] bool is_constant() const { return c_.size() == 1; }
  [[nodiscard]] real t0() const { return t0_; }
  [[nodiscard]] real t1() const { return t1_; }
  [[nodiscard]] const std::vector<real>& coefficients() const { return c_; }

  /// Value at time t (end values held outside [t0, t1]).
  [[nodiscard]] real value(real t) const;
  /// d/dt (zero outside the interval and for constants).
  [[nodiscard]] real derivative(real t) const;
  /// Chebyshev coefficients of the series on the slab window [ta, tb] in tau = (2t - ta - tb)/(tb - ta),
  /// degree out.size()-1 >= 1, by CGL interpolation. Exact if the series is a polynomial of
  /// degree <= out.size()-1 that lies inside [t0, t1] on the window.
  void project(real ta, real tb, std::span<real> out) const;
  /// Min and max over [t0, t1] sampled at 65 CGL times (bound check helper).
  void range(real& lo, real& hi) const;

private:
  std::vector<real> c_;
  real t0_ = 0.0, t1_ = 0.0;
};

}  // namespace stdg::net
