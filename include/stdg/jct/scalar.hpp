#pragma once
// Scalar-type helpers for the junction kernels (WP-JCT, issue #87). Every pointwise junction
// kernel is written once, templated on the scalar T: real (values), euler::dual<n> (values
// with the exact first derivatives used for the Jacobian blocks) and std::complex<real>
// (complex-step verification in the tests). The same convention as stdg::pump (PR #114,
// include/stdg/pump/scalar.hpp); the two copies merge when both are on the integration branch.
//
// Non-rational functions enter through lift(f, df, x): the value f = F(val(x)) with first
// derivative df = F'(val(x)). For a dual number this is the chain rule; for a complex-step
// argument x0 + i h it is F(x0) + i h F'(x0), which is all a complex step resolves. Branches
// (sign of a velocity, |.|, min, max) are taken on val(x): frozen within a linearization
// (T1 C10, T6 §3.1 and §9 item 4).

#include <cmath>
#include <complex>
#include <cstddef>
#include <type_traits>

#include "stdg/core.hpp"
#include "stdg/euler/dual.hpp"

namespace stdg::jct {

using euler::dual;

[[nodiscard]] constexpr real val(real x) noexcept { return x; }
template <std::size_t n>
[[nodiscard]] constexpr real val(const dual<n>& x) noexcept {
  return x.v;
}
[[nodiscard]] inline real val(const std::complex<real>& x) noexcept { return x.real(); }

/// F(x) from F(val(x)) = f and F'(val(x)) = df (first-order jet).
template <class T>
[[nodiscard]] inline T lift(real f, real df, const T& x) {
  if constexpr (std::is_same_v<T, real>) {
    (void)df;
    (void)x;
    return f;
  } else {
    return T(f) + df * (x - T(val(x)));
  }
}
/// F(x, y) from its value and the two partial derivatives at (val(x), val(y)).
template <class T>
[[nodiscard]] inline T lift2(real f, real dfx, real dfy, const T& x, const T& y) {
  if constexpr (std::is_same_v<T, real>) {
    (void)dfx;
    (void)dfy;
    (void)x;
    (void)y;
    return f;
  } else {
    return T(f) + dfx * (x - T(val(x))) + dfy * (y - T(val(y)));
  }
}

template <class T>
[[nodiscard]] inline T sqrt_t(const T& x) {
  const real s = std::sqrt(val(x));
  return lift(s, s > 0 ? 0.5 / s : 0.0, x);
}
/// x^e for real e and val(x) > 0.
template <class T>
[[nodiscard]] inline T pow_t(const T& x, real e) {
  const real p = std::pow(val(x), e);
  return lift(p, e * p / val(x), x);
}
/// x |x| (C^1, derivative 2|x|).
template <class T>
[[nodiscard]] inline T signed_square(const T& x) {
  return val(x) < 0 ? -(x * x) : x * x;
}
template <class T>
[[nodiscard]] inline T abs_t(const T& x) {
  return val(x) < 0 ? -x : x;
}
/// The larger / smaller argument by value (active branch; the first on ties).
template <class T>
[[nodiscard]] inline T max_t(const T& a, const T& b) {
  if (std::isnan(val(a))) return a;  // a NaN operand propagates (review of #178, B2)
  if (std::isnan(val(b))) return b;
  return val(b) > val(a) ? b : a;
}
template <class T>
[[nodiscard]] inline T min_t(const T& a, const T& b) {
  if (std::isnan(val(a))) return a;  // a NaN operand propagates (review of #178, B2)
  if (std::isnan(val(b))) return b;
  return val(b) < val(a) ? b : a;
}
/// mid(a, b, c) = max(c, min(a, b)) (T6 Def 6.7(iv)).
template <class T>
[[nodiscard]] inline T mid_t(const T& a, const T& b, const T& c) {
  return max_t(c, min_t(a, b));
}
/// The real part is finite.
template <class T>
[[nodiscard]] inline bool finite_t(const T& x) {
  return std::isfinite(val(x));
}

}  // namespace stdg::jct
