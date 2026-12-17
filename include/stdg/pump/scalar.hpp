#pragma once
// Scalar-type helpers for the pump kernels (WP-PUMP). Every pointwise pump kernel is written
// once, templated on the scalar T: real (values), euler::dual<n> (values with the exact
// first derivatives used for the Jacobian blocks) and std::complex<real> (complex-step
// verification in the tests).
//
// Non-rational functions (sqrt, pow, the homologous Chebyshev series) enter through
// lift(f, df, x): the value f = F(val(x)) with first-order derivative df = F'(val(x)). For
// a dual number this is the chain rule; for a complex-step argument x = x0 + i h, with h of
// the order of 1e-30, it is F(x0) + i h F'(x0), which is the complex extension of F to all
// orders that the complex step can resolve. Branches (sign of a velocity, |.|) are taken on
// val(x), i.e. frozen within a linearisation (T1 C10, T6 §3.1).

#include <cmath>
#include <complex>
#include <cstddef>
#include <type_traits>

#include "stdg/core.hpp"
#include "stdg/euler/dual.hpp"

namespace stdg::pump {

using euler::dual;

[[nodiscard]] constexpr real val(real x) noexcept { return x; }
template <std::size_t n>
[[nodiscard]] constexpr real val(const dual<n>& x) noexcept {
  return x.v;
}
[[nodiscard]] inline real val(const std::complex<real>& x) noexcept { return x.real(); }

/// F(x) from F(val(x)) = f and F'(val(x)) = df (first-order jet, see the file comment).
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

template <class T>
[[nodiscard]] inline T sqrt_t(const T& x) {
  const real s = std::sqrt(val(x));
  return lift(s, s > 0 ? 0.5 / s : 0.0, x);
}

/// x^e for real exponent e and val(x) > 0.
template <class T>
[[nodiscard]] inline T pow_t(const T& x, real e) {
  const real p = std::pow(val(x), e);
  return lift(p, e * p / val(x), x);
}

/// x |x| (C^1; derivative 2|x|).
template <class T>
[[nodiscard]] inline T signed_square(const T& x) {
  return val(x) < 0 ? -(x * x) : x * x;
}

}  // namespace stdg::pump
