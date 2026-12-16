#pragma once
// Chebyshev series, exact derivatives by the differentiated three-term recurrences, and
// jets of series through smooth coordinate maps. Owner: WP L2-B (issue #55).
//
// Stored polynomials are never evaluated outside [-1,1]. Outside, the argument is clamped to
// the edge and the series is continued by the degree-3 Chebyshev series in the extended
// variable d = x - x_c whose coefficients reproduce the derivatives of orders 0..3 at the
// edge (T3 D10.1 with r = 3; C^3 across the edge, cubic growth). Inside, d = 0 and the same
// formula returns the exact jet of the stored series.

#include <array>
#include <cstddef>
#include <span>

#include "stdg/eos/surrogate_a/jet.hpp"
#include "stdg/eos/surrogate_a/table.hpp"

namespace stdg::eos::surrogate_a {

/// Derivatives T_n^(k)(x), k = 0..3, n = 0..deg, by
///   T_{n+1}^(k) = 2 x T_n^(k) + 2 k T_n^(k-1) - T_{n-1}^(k).
template <class X>
void cheb_derivatives(const X& x, std::size_t deg, std::array<std::array<X, 4>, max_degree + 1>& t) {
  expects(deg <= max_degree, "Chebyshev degree exceeds max_degree");
  for (std::size_t k = 0; k < 4; ++k) t[0][k] = X(0.0);
  t[0][0] = X(1.0);
  if (deg == 0) return;
  for (std::size_t k = 0; k < 4; ++k) t[1][k] = X(0.0);
  t[1][0] = x;
  t[1][1] = X(1.0);
  for (std::size_t n = 1; n < deg; ++n) {
    for (std::size_t k = 0; k < 4; ++k) {
      X v = X(2.0) * x * t[n][k] - t[n - 1][k];
      if (k > 0) v = v + X(2.0 * static_cast<real>(k)) * t[n][k - 1];
      t[n + 1][k] = v;
    }
  }
}

/// Clamp a reference coordinate to [-1,1] (decision on the real part; unchanged inside).
template <class X>
[[nodiscard]] X clamp_ref(const X& x) {
  const real r = detail::re(x);
  if (r < -1.0) return X(-1.0);
  if (r > 1.0) return X(1.0);
  return x;
}

/// Taylor coefficients tau_k = f^(k)/k!, k = 0..3, of the series c at x in [-1,1].
template <class X>
[[nodiscard]] std::array<X, 4> series_taylor(std::span<const real> c, const X& x) {
  expects(!c.empty(), "empty series");
  std::array<std::array<X, 4>, max_degree + 1> t;
  cheb_derivatives(x, c.size() - 1, t);
  std::array<X, 4> d{X(0.0), X(0.0), X(0.0), X(0.0)};
  static constexpr real ifact[4] = {1.0, 1.0, 0.5, 1.0 / 6.0};
  for (std::size_t n = 0; n < c.size(); ++n)
    for (std::size_t k = 0; k < 4; ++k) d[k] = d[k] + X(c[n]) * t[n][k];
  for (std::size_t k = 0; k < 4; ++k) d[k] = d[k] * X(ifact[k]);
  return d;
}

/// Chebyshev coefficients b_0..b_3 (in T_m(d)) of the cubic with Taylor coefficients tau.
/// d^2 = (T_0 + T_2)/2, d^3 = (3 T_1 + T_3)/4.
template <class X>
[[nodiscard]] std::array<X, 4> taylor_to_cheb3(const std::array<X, 4>& tau) {
  return {tau[0] + tau[2] * X(0.5), tau[1] + tau[3] * X(0.75), tau[2] * X(0.5), tau[3] * X(0.25)};
}

/// T_0..T_3 of a jet argument.
template <class X>
[[nodiscard]] std::array<jet<X>, 4> cheb_jets(const jet<X>& z) {
  std::array<jet<X>, 4> t;
  t[0] = jet<X>(X(1.0));
  t[1] = z;
  for (std::size_t n = 1; n < 3; ++n) t[n + 1] = scaled(z * t[n], X(2.0)) - t[n - 1];
  return t;
}

/// Jet of the series c at the jet argument `arg` (reference coordinate, possibly outside
/// [-1,1]); `clamped` receives the clamped constant part.
template <class X>
[[nodiscard]] jet<X> series_jet(std::span<const real> c, const jet<X>& arg, X& clamped) {
  clamped = clamp_ref(arg.c[0]);
  const auto b = taylor_to_cheb3(series_taylor(c, clamped));
  jet<X> z = arg;
  z.c[0] = arg.c[0] - clamped;  // extended variable d (exactly 0 inside)
  const auto tj = cheb_jets(z);
  jet<X> r;
  for (std::size_t m = 0; m < 4; ++m) r = r + scaled(tj[m], b[m]);
  return r;
}
template <class X>
[[nodiscard]] jet<X> series_jet(std::span<const real> c, const jet<X>& arg) {
  X dummy;
  return series_jet(c, arg, dummy);
}

/// Jet of the tensor series sigma(x,y) = sum c_ij T_i(x) T_j(y) at jet arguments (x, y);
/// clamping and the degree-3 extension as in series_jet, tensor product form.
template <class X>
[[nodiscard]] jet<X> tensor_jet(std::span<const real> c, std::size_t nx, std::size_t ny,
                                const jet<X>& x, const jet<X>& y) {
  expects(c.size() == (nx + 1) * (ny + 1), "tensor coefficient size");
  expects(nx <= max_degree && ny <= max_degree, "tensor degree exceeds max_degree");
  const X xc = clamp_ref(x.c[0]);
  const X yc = clamp_ref(y.c[0]);
  std::array<std::array<X, 4>, max_degree + 1> tx, ty;
  cheb_derivatives(xc, nx, tx);
  cheb_derivatives(yc, ny, ty);
  // w[b][i] = sum_j c_ij T_j^(b)(y)
  std::array<std::array<X, max_degree + 1>, 4> w;
  for (std::size_t b = 0; b < 4; ++b)
    for (std::size_t i = 0; i <= nx; ++i) {
      X acc = X(0.0);
      for (std::size_t j = 0; j <= ny; ++j) acc = acc + X(c[i * (ny + 1) + j]) * ty[j][b];
      w[b][i] = acc;
    }
  // tau[a][b] = S^(a,b)/(a! b!)
  static constexpr real ifact[4] = {1.0, 1.0, 0.5, 1.0 / 6.0};
  std::array<std::array<X, 4>, 4> tau;
  for (std::size_t a = 0; a < 4; ++a)
    for (std::size_t b = 0; b < 4; ++b) {
      X acc = X(0.0);
      for (std::size_t i = 0; i <= nx; ++i) acc = acc + tx[i][a] * w[b][i];
      tau[a][b] = acc * X(ifact[a] * ifact[b]);
    }
  // Chebyshev form in the extended variables: B = M tau M^T.
  std::array<std::array<X, 4>, 4> m1;  // rows b over tau index a (x direction), then y
  for (std::size_t b = 0; b < 4; ++b) {
    const std::array<X, 4> col{tau[0][b], tau[1][b], tau[2][b], tau[3][b]};
    const auto r = taylor_to_cheb3(col);
    for (std::size_t a = 0; a < 4; ++a) m1[a][b] = r[a];  // m1[a][b]: x-cheb index a, y-taylor index b
  }
  std::array<std::array<X, 4>, 4> bc;
  for (std::size_t a = 0; a < 4; ++a) bc[a] = taylor_to_cheb3(m1[a]);
  jet<X> zx = x, zy = y;
  zx.c[0] = x.c[0] - xc;
  zy.c[0] = y.c[0] - yc;
  const auto tjx = cheb_jets(zx);
  const auto tjy = cheb_jets(zy);
  jet<X> total;
  for (std::size_t a = 0; a < 4; ++a) {
    jet<X> row;
    for (std::size_t b = 0; b < 4; ++b) row = row + scaled(tjy[b], bc[a][b]);
    total = total + tjx[a] * row;
  }
  return total;
}

/// Real-valued Clenshaw evaluation of a series (any argument; used for table geometry only).
[[nodiscard]] inline real clenshaw(std::span<const real> c, real x) noexcept {
  real b1 = 0, b2 = 0;
  for (std::size_t k = c.size(); k-- > 1;) {
    const real b0 = 2 * x * b1 - b2 + c[k];
    b2 = b1;
    b1 = b0;
  }
  return c.empty() ? 0.0 : x * b1 - b2 + c[0];
}

}  // namespace stdg::eos::surrogate_a
