#pragma once
// Scalar layer of the n-phase Baer-Nunziato kernels. Owner: WP-BN (issue #80).
//
// Every kernel in stdg::bn is written once, templated on the scalar type T:
//   real                    values;
//   stdg::euler::dual<n>    values with exact partial derivatives (forward mode, T1 C10:
//                           non-smooth branches are differentiated on the active branch);
//   std::complex<real>      analytic continuation, used by the tests for complex-step
//                           derivatives (branches are taken on the real part);
//   long double             reference values of the rounding tests (analytic EOS only).
// The functions below are the only non-rational operations the kernels use.

#include <cmath>
#include <complex>
#include <cstddef>
#include <type_traits>

#include "stdg/core.hpp"
#include "stdg/euler/dual.hpp"

namespace stdg::bn {

using euler::dual;
using euler::is_dual_v;

template <class T>
struct is_complex : std::false_type {};
template <class R>
struct is_complex<std::complex<R>> : std::true_type {};
template <class T>
inline constexpr bool is_complex_v = is_complex<T>::value;

/// Value (real part) of a scalar.
[[nodiscard]] constexpr real val(real x) noexcept { return x; }
template <std::size_t n>
[[nodiscard]] constexpr real val(const dual<n>& x) noexcept {
  return x.v;
}
[[nodiscard]] inline real val(const std::complex<real>& x) noexcept { return x.real(); }
/// long double: the higher-precision reference of the rounding tests (test_bn_rounding).
[[nodiscard]] constexpr real val(long double x) noexcept { return static_cast<real>(x); }

/// |x|, branch chosen on the value (derivative sign(x), 0 at the kink for duals).
template <class T>
[[nodiscard]] constexpr T abs_of(const T& x) noexcept {
  if constexpr (is_dual_v<T>) {
    return euler::abs(x);
  } else {
    return val(x) < 0 ? -x : x;
  }
}

template <class T>
[[nodiscard]] inline T sqrt_of(const T& x) noexcept {
  if constexpr (is_dual_v<T>) {
    return euler::sqrt(x);
  } else {
    return std::sqrt(x);
  }
}

template <class T>
[[nodiscard]] inline T log_of(const T& x) noexcept {
  if constexpr (is_dual_v<T>) {
    T r(std::log(x.v));
    for (std::size_t i = 0; i < r.d.size(); ++i) r.d[i] = x.d[i] / x.v;
    return r;
  } else {
    return std::log(x);
  }
}

/// log(1 + x), accurate for small |x|.
template <class T>
[[nodiscard]] inline T log1p_of(const T& x) noexcept {
  if constexpr (is_dual_v<T>) {
    T r(std::log1p(x.v));
    for (std::size_t i = 0; i < r.d.size(); ++i) r.d[i] = x.d[i] / (1.0 + x.v);
    return r;
  } else if constexpr (is_complex_v<T>) {
    // log1p of the real part plus the first-order imaginary part (complex-step use only).
    return T(std::log1p(x.real()), x.imag() / (1.0 + x.real()));
  } else {
    return std::log1p(x);
  }
}

template <class T>
[[nodiscard]] inline T exp_of(const T& x) noexcept {
  if constexpr (is_dual_v<T>) {
    const real e = std::exp(x.v);
    T r(e);
    for (std::size_t i = 0; i < r.d.size(); ++i) r.d[i] = e * x.d[i];
    return r;
  } else {
    return std::exp(x);
  }
}

/// The larger / smaller argument by value (active branch; first on ties).
template <class T>
[[nodiscard]] constexpr T larger(const T& a, const T& b) noexcept {
  return val(b) > val(a) ? b : a;
}
template <class T>
[[nodiscard]] constexpr T smaller(const T& a, const T& b) noexcept {
  return val(b) < val(a) ? b : a;
}

/// A scalar with value v and derivative dv_da a' + dv_db b' (real and dual only).
template <class T>
[[nodiscard]] constexpr T chain(real v, real dv_da, real dv_db, const T& a, const T& b) noexcept {
  return euler::chain2(v, dv_da, dv_db, a, b);
}

}  // namespace stdg::bn
