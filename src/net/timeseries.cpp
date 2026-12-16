// Chebyshev time series (WP L1-C, issue #45).

#include "stdg/net/timeseries.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "stdg/cheb/runtime.hpp"

namespace stdg::net {

TimeSeries TimeSeries::constant(real v) {
  TimeSeries s;
  s.c_ = {v};
  return s;
}

TimeSeries TimeSeries::chebyshev(real t0, real t1, std::vector<real> coeffs) {
  expects(!coeffs.empty(), "TimeSeries: need at least one coefficient");
  TimeSeries s;
  if (coeffs.size() == 1) return constant(coeffs[0]);
  expects(t1 > t0, "TimeSeries: need t1 > t0");
  s.c_ = std::move(coeffs);
  s.t0_ = t0;
  s.t1_ = t1;
  return s;
}

TimeSeries TimeSeries::ramp(real t0, real t1, real v0, real v1) {
  return chebyshev(t0, t1, {0.5 * (v0 + v1), 0.5 * (v1 - v0)});
}

TimeSeries TimeSeries::from_cgl_values(real t0, real t1, std::span<const real> v) {
  expects(v.size() >= 2, "TimeSeries::from_cgl_values: need >= 2 values");
  std::vector<real> desc(v.rbegin(), v.rend());  // xi_k = cos(pi k/N) descends; time ascends
  std::vector<real> c(v.size());
  cheb::values_to_coeffs(desc, c);
  return chebyshev(t0, t1, std::move(c));
}

real TimeSeries::value(real t) const {
  if (is_constant()) return c_[0];
  const real xi = std::clamp((2.0 * t - t0_ - t1_) / (t1_ - t0_), -1.0, 1.0);
  return cheb::eval(c_, xi);
}

real TimeSeries::derivative(real t) const {
  if (is_constant() || t < t0_ || t > t1_) return 0.0;
  std::vector<real> d(c_.size());
  cheb::derivative(c_, d);
  const real xi = (2.0 * t - t0_ - t1_) / (t1_ - t0_);
  return cheb::eval(d, xi) * 2.0 / (t1_ - t0_);
}

void TimeSeries::project(real ta, real tb, std::span<real> out) const {
  expects(out.size() >= 2 && tb > ta, "TimeSeries::project: need degree >= 1 and tb > ta");
  const std::size_t N = out.size() - 1;
  std::vector<real> xi(N + 1), f(N + 1);
  cheb::cgl_nodes(N, xi);
  for (std::size_t k = 0; k <= N; ++k) f[k] = value(ta + 0.5 * (tb - ta) * (1.0 + xi[k]));
  cheb::values_to_coeffs(f, out);
}

void TimeSeries::range(real& lo, real& hi) const {
  lo = hi = c_[0];
  if (is_constant()) return;
  constexpr std::size_t N = 64;
  std::vector<real> xi(N + 1);
  cheb::cgl_nodes(N, xi);
  lo = std::numeric_limits<real>::infinity();
  hi = -lo;
  for (real x : xi) {
    const real v = cheb::eval(c_, x);
    lo = std::min(lo, v);
    hi = std::max(hi, v);
  }
}

}  // namespace stdg::net
