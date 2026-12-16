#pragma once
// Scalar types for the heat-structure kernels. Owner: WP-HS (issue #96).
//
// Every residual kernel of stdg::heat is written once, templated on the scalar type S:
//   * S = real                 values;
//   * S = std::complex<real>   complex-step verification of the Jacobian (tests);
//   * S = dual<n>              exact forward-mode derivatives in n directions (the Jacobian
//                              blocks and J v of the slab component).
// Branches (safeguard factor, table extension, laminar/turbulent blend clamp) are decided on
// the real part and differentiated on the active branch ("frozen", T1 C10).
// dual<n> provides value() and log() for ADL so that the EOS surrogate A runtime
// (stdg::eos::surrogate_a, "any scalar X") accepts it.

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <type_traits>

#include "stdg/core.hpp"

namespace stdg::heat {

using cplx = std::complex<real>;

/// Value v and n partial derivatives d.
template <std::size_t n>
struct dual {
  real v = 0;
  std::array<real, n> d{};
  constexpr dual() = default;
  constexpr dual(real value) : v(value) {}  // NOLINT(google-explicit-constructor): constants
};

template <class T>
struct is_dual : std::false_type {};
template <std::size_t n>
struct is_dual<dual<n>> : std::true_type {};
template <class T>
inline constexpr bool is_dual_v = is_dual<T>::value;

[[nodiscard]] constexpr real value(real x) noexcept { return x; }
[[nodiscard]] inline real value(const cplx& x) noexcept { return x.real(); }
template <std::size_t n>
[[nodiscard]] constexpr real value(const dual<n>& x) noexcept {
  return x.v;
}

/// f(x) for a smooth scalar function with value fv = f(value(x)) and derivative df.
template <std::size_t n>
[[nodiscard]] constexpr dual<n> chain(const dual<n>& x, real fv, real df) noexcept {
  dual<n> r(fv);
  for (std::size_t i = 0; i < n; ++i) r.d[i] = df * x.d[i];
  return r;
}

template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator-(const dual<n>& a) noexcept {
  return chain(a, -a.v, -1.0);
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator+(const dual<n>& a, const dual<n>& b) noexcept {
  dual<n> r(a.v + b.v);
  for (std::size_t i = 0; i < n; ++i) r.d[i] = a.d[i] + b.d[i];
  return r;
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator-(const dual<n>& a, const dual<n>& b) noexcept {
  dual<n> r(a.v - b.v);
  for (std::size_t i = 0; i < n; ++i) r.d[i] = a.d[i] - b.d[i];
  return r;
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator*(const dual<n>& a, const dual<n>& b) noexcept {
  dual<n> r(a.v * b.v);
  for (std::size_t i = 0; i < n; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
  return r;
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator/(const dual<n>& a, const dual<n>& b) noexcept {
  const real q = a.v / b.v;
  dual<n> r(q);
  for (std::size_t i = 0; i < n; ++i) r.d[i] = (a.d[i] - q * b.d[i]) / b.v;
  return r;
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator+(const dual<n>& a, real b) noexcept {
  dual<n> r = a;
  r.v += b;
  return r;
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator+(real a, const dual<n>& b) noexcept {
  return b + a;
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator-(const dual<n>& a, real b) noexcept {
  return a + (-b);
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator-(real a, const dual<n>& b) noexcept {
  return (-b) + a;
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator*(const dual<n>& a, real b) noexcept {
  return chain(a, a.v * b, b);
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator*(real a, const dual<n>& b) noexcept {
  return b * a;
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator/(const dual<n>& a, real b) noexcept {
  return chain(a, a.v / b, 1.0 / b);
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator/(real a, const dual<n>& b) noexcept {
  return chain(b, a / b.v, -a / (b.v * b.v));
}
template <std::size_t n>
constexpr dual<n>& operator+=(dual<n>& a, const dual<n>& b) noexcept {
  return a = a + b;
}
template <std::size_t n>
constexpr dual<n>& operator-=(dual<n>& a, const dual<n>& b) noexcept {
  return a = a - b;
}
template <std::size_t n>
constexpr dual<n>& operator*=(dual<n>& a, const dual<n>& b) noexcept {
  return a = a * b;
}
template <std::size_t n>
constexpr dual<n>& operator+=(dual<n>& a, real b) noexcept {
  a.v += b;
  return a;
}
template <std::size_t n>
constexpr dual<n>& operator-=(dual<n>& a, real b) noexcept {
  a.v -= b;
  return a;
}
template <std::size_t n>
constexpr dual<n>& operator*=(dual<n>& a, real b) noexcept {
  a.v *= b;
  for (real& x : a.d) x *= b;
  return a;
}
template <std::size_t n>
[[nodiscard]] inline dual<n> log(const dual<n>& a) {
  return chain(a, std::log(a.v), 1.0 / a.v);
}
template <std::size_t n>
[[nodiscard]] inline dual<n> exp(const dual<n>& a) {
  const real e = std::exp(a.v);
  return chain(a, e, e);
}
template <std::size_t n>
[[nodiscard]] inline dual<n> sqrt(const dual<n>& a) {
  const real s = std::sqrt(a.v);
  return chain(a, s, 0.5 / s);
}
template <std::size_t n>
[[nodiscard]] inline dual<n> atan(const dual<n>& a) {
  return chain(a, std::atan(a.v), 1.0 / (1.0 + a.v * a.v));
}
template <std::size_t n>
[[nodiscard]] inline dual<n> pow(const dual<n>& a, real p) {
  const real f = std::pow(a.v, p);
  return chain(a, f, p * f / a.v);
}

// ---- generic math (real, complex, dual) ---------------------------------------------------
template <class S>
[[nodiscard]] inline S s_exp(const S& x) {
  using std::exp;
  return exp(x);
}
template <class S>
[[nodiscard]] inline S s_log(const S& x) {
  using std::log;
  return log(x);
}
template <class S>
[[nodiscard]] inline S s_sqrt(const S& x) {
  using std::sqrt;
  return sqrt(x);
}
template <class S>
[[nodiscard]] inline S s_atan(const S& x) {
  using std::atan;
  return atan(x);
}
/// x^p for x > 0 (real exponent).
template <class S>
[[nodiscard]] inline S s_pow(const S& x, real p) {
  if constexpr (std::is_same_v<S, real>) {
    return std::pow(x, p);
  } else if constexpr (std::is_same_v<S, cplx>) {
    return std::exp(p * std::log(x));
  } else {
    return pow(x, p);
  }
}
/// |x| differentiated on the active branch (sign of the real part).
template <class S>
[[nodiscard]] inline S s_abs(const S& x) {
  return value(x) < 0 ? S(-1.0) * x : x;
}

}  // namespace stdg::heat
