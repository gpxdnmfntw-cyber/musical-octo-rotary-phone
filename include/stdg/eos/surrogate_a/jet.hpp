#pragma once
// Truncated bivariate Taylor jets (total order <= 3) over a generic scalar X.
// Owner: WP L2-B (issue #55).
//
// A jet holds the Taylor coefficients c(i,j) of f(x0 + dx, y0 + dy) in dx^i dy^j, i + j <= 3.
// Truncated multiplication is graded: the coefficient of total order n depends only on the
// coefficients of order <= n of the factors, so a jet obtained by differentiating (order
// lowered by one) stays exact up to order 3 - (number of differentiations).
// X may be double, std::complex<double> (complex-step tests) or a dual number; only +,-,*,/
// with X and construction X(real) are required. No allocation.

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>

#include "stdg/core.hpp"

namespace stdg::eos::surrogate_a {

inline constexpr int jet_size = 10;

/// Storage index of the multi-index (i, j), i + j <= 3: graded, i descending within a grade.
[[nodiscard]] constexpr int jet_index(int i, int j) noexcept {
  const int n = i + j;
  return n * (n + 1) / 2 + (n - i);
}

namespace detail {

struct mi {
  int i, j;
};
inline constexpr std::array<mi, jet_size> jet_mi = {
    {{0, 0}, {1, 0}, {0, 1}, {2, 0}, {1, 1}, {0, 2}, {3, 0}, {2, 1}, {1, 2}, {0, 3}}};

struct mul_term {
  int a, b, r;
};
inline constexpr std::size_t n_mul_terms = 35;
[[nodiscard]] constexpr std::array<mul_term, n_mul_terms> make_mul_terms() {
  std::array<mul_term, n_mul_terms> t{};
  std::size_t k = 0;
  for (int a = 0; a < jet_size; ++a)
    for (int b = 0; b < jet_size; ++b) {
      const int i = jet_mi[static_cast<std::size_t>(a)].i + jet_mi[static_cast<std::size_t>(b)].i;
      const int j = jet_mi[static_cast<std::size_t>(a)].j + jet_mi[static_cast<std::size_t>(b)].j;
      if (i + j <= 3) t[k++] = {a, b, jet_index(i, j)};
    }
  return t;
}
inline constexpr auto mul_terms = make_mul_terms();
static_assert(make_mul_terms()[n_mul_terms - 1].r >= 0);

// ---- scalar helpers (customisation points for X) ------------------------------------
/// Real part / value of a scalar, used only for branching decisions (clamps, status).
[[nodiscard]] inline real re(real x) noexcept { return x; }
template <class R>
[[nodiscard]] inline real re(const std::complex<R>& z) noexcept {
  return static_cast<real>(z.real());
}
template <class X>
  requires requires(const X& x) { value(x); }
[[nodiscard]] inline real re(const X& x) noexcept {
  return value(x);  // ADL: dual numbers expose value()
}

[[nodiscard]] inline real ln(real x) { return std::log(x); }
template <class R>
[[nodiscard]] inline std::complex<R> ln(const std::complex<R>& z) {
  return std::log(z);
}
template <class X>
  requires requires(const X& x) { log(x); }
[[nodiscard]] inline X ln(const X& x) {
  return log(x);  // ADL for dual numbers that provide log
}

}  // namespace detail

template <class X>
struct jet {
  std::array<X, jet_size> c{};

  constexpr jet() = default;
  /// Constant jet.
  constexpr explicit jet(const X& v) { c[0] = v; }
  /// Independent variable number `var` (0: first, 1: second) with value v.
  [[nodiscard]] static constexpr jet variable(const X& v, int var) {
    jet r(v);
    r.c[static_cast<std::size_t>(var == 0 ? 1 : 2)] = X(1.0);
    return r;
  }
  [[nodiscard]] constexpr const X& value() const noexcept { return c[0]; }
  /// Taylor coefficient of dx^i dy^j.
  [[nodiscard]] constexpr const X& coef(int i, int j) const noexcept {
    return c[static_cast<std::size_t>(jet_index(i, j))];
  }
  /// Partial derivative d^{i+j} f / dx^i dy^j (= coefficient times i! j!).
  [[nodiscard]] constexpr X deriv(int i, int j) const {
    static constexpr real fact[4] = {1, 1, 2, 6};
    return coef(i, j) * X(fact[i] * fact[j]);
  }
};

template <class X>
[[nodiscard]] constexpr jet<X> operator+(jet<X> a, const jet<X>& b) {
  for (std::size_t k = 0; k < jet_size; ++k) a.c[k] = a.c[k] + b.c[k];
  return a;
}
template <class X>
[[nodiscard]] constexpr jet<X> operator-(jet<X> a, const jet<X>& b) {
  for (std::size_t k = 0; k < jet_size; ++k) a.c[k] = a.c[k] - b.c[k];
  return a;
}
template <class X>
[[nodiscard]] constexpr jet<X> operator-(jet<X> a) {
  for (std::size_t k = 0; k < jet_size; ++k) a.c[k] = X(0.0) - a.c[k];
  return a;
}
/// Jet times scalar.
template <class X>
[[nodiscard]] constexpr jet<X> scaled(jet<X> a, const X& s) {
  for (std::size_t k = 0; k < jet_size; ++k) a.c[k] = a.c[k] * s;
  return a;
}
/// Jet plus scalar.
template <class X>
[[nodiscard]] constexpr jet<X> shifted(jet<X> a, const X& s) {
  a.c[0] = a.c[0] + s;
  return a;
}
template <class X>
[[nodiscard]] constexpr jet<X> operator*(const jet<X>& a, const jet<X>& b) {
  jet<X> r;
  for (const auto& t : detail::mul_terms)
    r.c[static_cast<std::size_t>(t.r)] =
        r.c[static_cast<std::size_t>(t.r)] + a.c[static_cast<std::size_t>(t.a)] * b.c[static_cast<std::size_t>(t.b)];
  return r;
}
/// 1/a by the geometric series in the zero-constant part (a.c[0] != 0).
template <class X>
[[nodiscard]] constexpr jet<X> reciprocal(const jet<X>& a) {
  const X inv0 = X(1.0) / a.c[0];
  jet<X> u = a;
  u.c[0] = X(0.0);
  u = scaled(u, X(0.0) - inv0);  // u = -delta/a0
  jet<X> r(X(1.0));
  jet<X> pw(X(1.0));
  for (int k = 1; k <= 3; ++k) {
    pw = pw * u;
    r = r + pw;
  }
  return scaled(r, inv0);
}
template <class X>
[[nodiscard]] constexpr jet<X> operator/(const jet<X>& a, const jet<X>& b) {
  return a * reciprocal(b);
}
/// Partial derivative with respect to variable `var`; the result is exact up to order 2.
template <class X>
[[nodiscard]] constexpr jet<X> differentiate(const jet<X>& a, int var) {
  jet<X> r;
  for (int i = 0; i <= 3; ++i)
    for (int j = 0; i + j <= 2; ++j) {
      const int ii = var == 0 ? i + 1 : i;
      const int jj = var == 0 ? j : j + 1;
      r.c[static_cast<std::size_t>(jet_index(i, j))] =
          a.coef(ii, jj) * X(static_cast<real>(var == 0 ? ii : jj));
    }
  return r;
}

}  // namespace stdg::eos::surrogate_a
