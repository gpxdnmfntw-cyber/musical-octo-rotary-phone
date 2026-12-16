#pragma once
// Forward-mode derivative numbers for exact (analytic) Jacobians of the Euler kernels.
// Owner: WP L1-A (issue #38).
//
// Every kernel in stdg::euler is written once, templated on the scalar type T. With
// T = real it returns values; with T = dual<n> it returns values together with the exact
// partial derivatives with respect to n seeded inputs. Thermodynamic partials enter only
// through the EOS (eos.hpp, `thermo`), which supplies them analytically; the rest is
// rational algebra on the state, differentiated exactly by the chain rule below. Branches
// (|.|, min, max) are differentiated on the active branch ("frozen", T1 C10).

#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>

#include "stdg/core.hpp"

namespace stdg::euler {

/// Value v and partial derivatives d[0..n-1].
template <std::size_t n>
struct dual {
  real v = 0;
  std::array<real, n> d{};

  constexpr dual() = default;
  constexpr dual(real value) : v(value) {}  // NOLINT(google-explicit-constructor): constants
  /// The i-th seeded independent variable with value `value`.
  [[nodiscard]] static constexpr dual variable(real value, std::size_t i) {
    dual x(value);
    x.d[i] = 1;
    return x;
  }
};

template <class T>
struct is_dual : std::false_type {};
template <std::size_t n>
struct is_dual<dual<n>> : std::true_type {};
template <class T>
inline constexpr bool is_dual_v = is_dual<T>::value;

[[nodiscard]] constexpr real value(real x) noexcept { return x; }
template <std::size_t n>
[[nodiscard]] constexpr real value(const dual<n>& x) noexcept {
  return x.v;
}

/// x with value v and derivative dv_da * a' + dv_db * b' (chain rule through a function of
/// two arguments whose partials are known analytically).
template <class T>
[[nodiscard]] constexpr T chain2(real v, real dv_da, real dv_db, const T& a, const T& b) noexcept {
  if constexpr (is_dual_v<T>) {
    T r(v);
    for (std::size_t i = 0; i < r.d.size(); ++i) r.d[i] = dv_da * a.d[i] + dv_db * b.d[i];
    return r;
  } else {
    (void)dv_da;
    (void)dv_db;
    (void)a;
    (void)b;
    return v;
  }
}

template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator-(const dual<n>& a) noexcept {
  dual<n> r(-a.v);
  for (std::size_t i = 0; i < n; ++i) r.d[i] = -a.d[i];
  return r;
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
  return a + dual<n>(b);
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator+(real a, const dual<n>& b) noexcept {
  return dual<n>(a) + b;
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator-(const dual<n>& a, real b) noexcept {
  return a - dual<n>(b);
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator-(real a, const dual<n>& b) noexcept {
  return dual<n>(a) - b;
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator*(const dual<n>& a, real b) noexcept {
  dual<n> r(a.v * b);
  for (std::size_t i = 0; i < n; ++i) r.d[i] = a.d[i] * b;
  return r;
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator*(real a, const dual<n>& b) noexcept {
  return b * a;
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator/(const dual<n>& a, real b) noexcept {
  dual<n> r(a.v / b);
  for (std::size_t i = 0; i < n; ++i) r.d[i] = a.d[i] / b;
  return r;
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> operator/(real a, const dual<n>& b) noexcept {
  return dual<n>(a) / b;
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
constexpr dual<n>& operator/=(dual<n>& a, const dual<n>& b) noexcept {
  return a = a / b;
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
/// f(x) for a smooth scalar function with value fv = f(value(x)) and derivative df (chain
/// rule through a function of one argument whose derivative is known analytically).
template <std::size_t n>
[[nodiscard]] constexpr dual<n> chain(const dual<n>& x, real fv, real df) noexcept {
  dual<n> r(fv);
  for (std::size_t i = 0; i < n; ++i) r.d[i] = df * x.d[i];
  return r;
}
template <std::size_t n>
[[nodiscard]] inline dual<n> sqrt(const dual<n>& a) noexcept {
  const real s = std::sqrt(a.v);
  dual<n> r(s);
  const real h = s > 0 ? 0.5 / s : 0.0;
  for (std::size_t i = 0; i < n; ++i) r.d[i] = h * a.d[i];
  return r;
}
template <std::size_t n>
[[nodiscard]] inline dual<n> log(const dual<n>& a) noexcept {
  dual<n> r(std::log(a.v));
  for (std::size_t i = 0; i < n; ++i) r.d[i] = a.d[i] / a.v;
  return r;
}
template <std::size_t n>
[[nodiscard]] inline dual<n> exp(const dual<n>& a) noexcept {
  const real e = std::exp(a.v);
  dual<n> r(e);
  for (std::size_t i = 0; i < n; ++i) r.d[i] = e * a.d[i];
  return r;
}
template <std::size_t n>
[[nodiscard]] inline dual<n> atan(const dual<n>& a) noexcept {
  dual<n> r(std::atan(a.v));
  const real h = 1.0 / (1.0 + a.v * a.v);
  for (std::size_t i = 0; i < n; ++i) r.d[i] = h * a.d[i];
  return r;
}
/// a^p for a real exponent p (a > 0).
template <std::size_t n>
[[nodiscard]] inline dual<n> pow(const dual<n>& a, real p) noexcept {
  const real v = std::pow(a.v, p);
  dual<n> r(v);
  const real h = p * std::pow(a.v, p - 1);
  for (std::size_t i = 0; i < n; ++i) r.d[i] = h * a.d[i];
  return r;
}
template <std::size_t n>
[[nodiscard]] constexpr dual<n> abs(const dual<n>& a) noexcept {
  // Derivative sign(a) with sign(0) = 0 (frozen branch at the kink).
  if (a.v > 0) return a;
  if (a.v < 0) return -a;
  return dual<n>(0.0);
}

/// |x| for real or dual arguments.
template <class T>
[[nodiscard]] constexpr T absolute(const T& x) noexcept {
  if constexpr (is_dual_v<T>) {
    return abs(x);
  } else {
    return x < 0 ? -x : x;
  }
}
/// sqrt for real or dual arguments.
template <class T>
[[nodiscard]] inline T square_root(const T& x) noexcept {
  if constexpr (is_dual_v<T>) {
    return sqrt(x);
  } else {
    return std::sqrt(x);
  }
}
/// The larger argument by value (derivative of the active branch; first on ties).
template <class T>
[[nodiscard]] constexpr T max_of(const T& a, const T& b) noexcept {
  return value(b) > value(a) ? b : a;
}
/// The smaller argument by value (derivative of the active branch; first on ties).
template <class T>
[[nodiscard]] constexpr T min_of(const T& a, const T& b) noexcept {
  return value(b) < value(a) ? b : a;
}

}  // namespace stdg::euler
