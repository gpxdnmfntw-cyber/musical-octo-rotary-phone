#pragma once
// Truncated bivariate power-series algebra (order K <= 3) used for the chain rule through
// the patch map, the blend and the thermodynamic relations. WP L2-C (issue #54).
//
// A jet<S, K> holds the coefficients c_ij of dx^i dy^j / (i! j!)-normalised increments,
// i.e. c_ij = (1 / (i! j!)) d^{i+j} F / dx^i dy^j, for i + j <= K, of a function F(x, y)
// at one point. Products, reciprocals, logarithms and compositions of jets are exact
// (truncated) operations, so derivatives of composed functions involve no differencing.
// This is an evaluation device local to one point; it is not a stored representation
// (all stored table data are Chebyshev coefficients, PLAN.md D15).

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>

#include "stdg/core.hpp"
#include "stdg/eos/surrogate_b/scalar.hpp"

namespace stdg::eos::surrogate_b {

template <class S, int K>
struct jet {
  static constexpr int order = K;
  static constexpr std::size_t size = static_cast<std::size_t>((K + 1) * (K + 2) / 2);
  std::array<S, size> c{};

  /// Position of the coefficient of dx^i dy^j (graded by total degree).
  [[nodiscard]] static constexpr std::size_t idx(int i, int j) noexcept {
    return static_cast<std::size_t>((i + j) * (i + j + 1) / 2 + j);
  }
  [[nodiscard]] constexpr const S& operator()(int i, int j) const noexcept { return c[idx(i, j)]; }
  [[nodiscard]] constexpr S& operator()(int i, int j) noexcept { return c[idx(i, j)]; }
  [[nodiscard]] constexpr const S& value() const noexcept { return c[0]; }

  [[nodiscard]] static constexpr jet constant(const S& v) noexcept {
    jet r;
    r.c[0] = v;
    return r;
  }
  /// The first independent variable at value v.
  [[nodiscard]] static constexpr jet variable_x(const S& v) noexcept {
    jet r;
    r.c[0] = v;
    r(1, 0) = S(real{1});
    return r;
  }
  /// The second independent variable at value v.
  [[nodiscard]] static constexpr jet variable_y(const S& v) noexcept {
    jet r;
    r.c[0] = v;
    r(0, 1) = S(real{1});
    return r;
  }

  /// Partial derivative d^{i+j} F / dx^i dy^j.
  [[nodiscard]] constexpr S d(int i, int j) const noexcept {
    constexpr std::array<real, 4> fact{1, 1, 2, 6};
    return (fact[static_cast<std::size_t>(i)] * fact[static_cast<std::size_t>(j)]) * (*this)(i, j);
  }

  /// Jet of dF/dx (valid to order K - 1; the order-K coefficients are zero).
  [[nodiscard]] constexpr jet dx() const noexcept {
    jet r;
    for (int i = 0; i + 1 <= K; ++i)
      for (int j = 0; i + 1 + j <= K; ++j) r(i, j) = static_cast<real>(i + 1) * (*this)(i + 1, j);
    return r;
  }
  /// Jet of dF/dy (valid to order K - 1).
  [[nodiscard]] constexpr jet dy() const noexcept {
    jet r;
    for (int j = 0; j + 1 <= K; ++j)
      for (int i = 0; i + j + 1 <= K; ++i) r(i, j) = static_cast<real>(j + 1) * (*this)(i, j + 1);
    return r;
  }
};

template <class S, int K>
[[nodiscard]] constexpr jet<S, K> operator+(jet<S, K> a, const jet<S, K>& b) noexcept {
  for (std::size_t n = 0; n < a.size; ++n) a.c[n] = a.c[n] + b.c[n];
  return a;
}
template <class S, int K>
[[nodiscard]] constexpr jet<S, K> operator-(jet<S, K> a, const jet<S, K>& b) noexcept {
  for (std::size_t n = 0; n < a.size; ++n) a.c[n] = a.c[n] - b.c[n];
  return a;
}
template <class S, int K>
[[nodiscard]] constexpr jet<S, K> operator-(jet<S, K> a) noexcept {
  for (std::size_t n = 0; n < a.size; ++n) a.c[n] = -a.c[n];
  return a;
}
/// Scale by a scalar (S or real).
template <class S, int K, class X>
[[nodiscard]] constexpr jet<S, K> scaled(jet<S, K> a, const X& s) noexcept {
  for (std::size_t n = 0; n < a.size; ++n) a.c[n] = a.c[n] * s;
  return a;
}
/// Add a scalar to the value.
template <class S, int K, class X>
[[nodiscard]] constexpr jet<S, K> shifted(jet<S, K> a, const X& s) noexcept {
  a.c[0] = a.c[0] + s;
  return a;
}

namespace detail {

/// Index triples (ia, ib, ir) of the truncated product: coefficient ia of a times
/// coefficient ib of b contributes to coefficient ir of the result.
template <int K>
struct product_table {
  static constexpr std::size_t count = static_cast<std::size_t>((K + 1) * (K + 2) * (K + 3) * (K + 4) / 24);
  std::array<std::array<unsigned char, 3>, count> t{};
  constexpr product_table() noexcept {
    const auto idx = [](int i, int j) { return static_cast<unsigned char>((i + j) * (i + j + 1) / 2 + j); };
    std::size_t n = 0;
    for (int i1 = 0; i1 <= K; ++i1)
      for (int j1 = 0; i1 + j1 <= K; ++j1)
        for (int i2 = 0; i1 + j1 + i2 <= K; ++i2)
          for (int j2 = 0; i1 + j1 + i2 + j2 <= K; ++j2)
            t[n++] = {idx(i1, j1), idx(i2, j2), idx(i1 + i2, j1 + j2)};
  }
};
template <int K>
inline constexpr product_table<K> product_table_v{};

}  // namespace detail

/// Truncated product.
template <class S, int K>
[[nodiscard]] constexpr jet<S, K> operator*(const jet<S, K>& a, const jet<S, K>& b) noexcept {
  jet<S, K> r;
  for (const auto& e : detail::product_table_v<K>.t) r.c[e[2]] = r.c[e[2]] + a.c[e[0]] * b.c[e[1]];
  return r;
}

/// sum_k g[k] (a - a_0)^k, k = 0..K: composition of a univariate function with series
/// coefficients g (g[k] = G^(k)(a_0) / k!) with the jet a.
template <class S, int K>
[[nodiscard]] constexpr jet<S, K> compose1(const S* g, const jet<S, K>& a) noexcept {
  jet<S, K> d = a;
  d.c[0] = S(real{0});
  jet<S, K> r = jet<S, K>::constant(g[0]);
  jet<S, K> pw = d;
  for (int k = 1; k <= K; ++k) {
    r = r + scaled(pw, g[k]);
    if (k < K) pw = pw * d;
  }
  return r;
}

template <class S, int K>
[[nodiscard]] constexpr jet<S, K> reciprocal(const jet<S, K>& a) noexcept {
  std::array<S, 4> g{};
  const S inv = S(real{1}) / a.c[0];
  g[0] = inv;
  for (std::size_t k = 1; k < 4; ++k) g[k] = -g[k - 1] * inv;
  return compose1(g.data(), a);
}

template <class S, int K>
[[nodiscard]] jet<S, K> log(const jet<S, K>& a) noexcept {
  std::array<S, 4> g{};
  const S inv = S(real{1}) / a.c[0];
  g[0] = log_of(a.c[0]);
  S pw = inv;
  for (std::size_t k = 1; k < 4; ++k) {
    g[k] = ((k % 2 == 1 ? real{1} : real{-1}) / static_cast<real>(k)) * pw;
    pw = pw * inv;
  }
  return compose1(g.data(), a);
}

/// sum_{i+j<=K} F[i][j] (x - x_0)^i (y - y_0)^j: composition of a bivariate function with
/// series coefficients F (F[i][j] = d^{i+j}F / (i! j!)) with the jets x and y.
template <class S, int K>
[[nodiscard]] constexpr jet<S, K> compose2(const std::array<std::array<S, 4>, 4>& F,
                                           const jet<S, K>& x, const jet<S, K>& y) noexcept {
  jet<S, K> dx = x, dy = y;
  dx.c[0] = S(real{0});
  dy.c[0] = S(real{0});
  // px[i] = dx^i, py[j] = dy^j
  std::array<jet<S, K>, 4> px, py;
  px[0] = jet<S, K>::constant(S(real{1}));
  py[0] = px[0];
  for (std::size_t k = 1; k <= static_cast<std::size_t>(K); ++k) {
    px[k] = px[k - 1] * dx;
    py[k] = py[k - 1] * dy;
  }
  jet<S, K> r = jet<S, K>::constant(F[0][0]);
  for (std::size_t i = 0; i <= static_cast<std::size_t>(K); ++i)
    for (std::size_t j = 0; i + j <= static_cast<std::size_t>(K); ++j) {
      if (i + j == 0) continue;
      r = r + scaled(i == 0 ? py[j] : (j == 0 ? px[i] : px[i] * py[j]), F[i][j]);
    }
  return r;
}

}  // namespace stdg::eos::surrogate_b
