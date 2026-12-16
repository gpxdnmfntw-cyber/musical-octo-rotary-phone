#pragma once
// Strong types separating Chebyshev coefficients from CGL nodal values (WP L1-0,
// issue #34; PLAN.md D15). Mixing the two representations is a compile error.
//
//   typed::coeffs<N>      N+1 coefficients c_n of sum_n c_n T_n               (1D)
//   typed::coeffs2<N0,N1> (N0+1)(N1+1) coefficients, axis 0 fastest         (2D, tensor.hpp)
//   typed::nodal<M>       values f(x_k), x_k = cos(pi k/M), k = 0..M, descending (1D)
//   typed::nodal2<M0,M1>  values on the tensor CGL grid, axis 0 fastest        (2D)
//
// There are no implicit conversions between these types, to or from std::array, or between
// different degrees. The only conversions are
//
//   to_nodes<M>(coeffs<N>)      padded evaluation at the M+1 CGL nodes, M >= N
//   from_nodes(nodal<M>)        DCT-I (values_to_coeffs_matrix<M>), result coeffs<M>
//   project<N>(coeffs<K>)       unweighted L^2 projection Pi_N (l2_projection_matrix)
//
// and the 2D overloads to_nodes<M0,M1>, from_nodes, project<N0,N1> acting axis by axis.
// A nonlinear term is evaluated as  project<N>(from_nodes(g(to_nodes<M>(u))))  with the
// padding M chosen so that the integrand is exact (D15).
//
// Coefficient / value access: operator[] and operator() read and write single entries;
// view() gives a read-only std::span<const real> for I/O; from_view() / store() copy in /
// out of caller-provided contiguous storage (e.g. the solver vector). There is no mutable
// raw-array access outside stdg::cheb. All types are standard-layout, trivially copyable
// and exactly the size of the underlying array (zero overhead, checked in the tests).
//
// The legacy alias stdg::cheb::coeffs<N> = std::array<real, N+1> (basis.hpp) is kept for
// the existing array-based API until its users have migrated to stdg::cheb::typed.

#include <array>
#include <cstddef>
#include <span>
#include <type_traits>

#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/calculus.hpp"
#include "stdg/cheb/matrix.hpp"
#include "stdg/cheb/projection.hpp"
#include "stdg/cheb/tensor.hpp"
#include "stdg/core.hpp"

namespace stdg::cheb::typed {

struct coeff_tag {};
struct nodal_tag {};

namespace detail {
struct access;
}

/// Strong wrapper over a flat array of prod(Ext...) reals (axis 0 fastest).
template <class Tag, std::size_t... Ext>
class series {
public:
  static_assert(sizeof...(Ext) >= 1);
  static constexpr std::size_t rank = sizeof...(Ext);
  static constexpr std::size_t size = (std::size_t{1} * ... * Ext);
  static constexpr std::array<std::size_t, rank> extents{Ext...};

  constexpr series() noexcept = default;  // all zero
  /// Explicit adoption of raw storage (the only way in besides from_view and sample).
  explicit constexpr series(const std::array<real, size>& a) noexcept : a_(a) {}

  /// Copy in from contiguous storage of exactly `size` entries.
  [[nodiscard]] static constexpr series from_view(std::span<const real, size> v) noexcept {
    series s;
    for (std::size_t i = 0; i < size; ++i) s.a_[i] = v[i];
    return s;
  }
  /// Copy out to contiguous storage of exactly `size` entries.
  constexpr void store(std::span<real, size> out) const noexcept {
    for (std::size_t i = 0; i < size; ++i) out[i] = a_[i];
  }
  /// Read-only view for I/O.
  [[nodiscard]] constexpr std::span<const real, size> view() const noexcept {
    return std::span<const real, size>(a_);
  }

  constexpr real& operator[](std::size_t i) noexcept { return a_[i]; }
  constexpr const real& operator[](std::size_t i) const noexcept { return a_[i]; }

  /// Multi-index access (axis 0 fastest), same layout as tensor<Ext...>.
  template <class... I>
    requires(sizeof...(I) == rank && (std::is_convertible_v<I, std::size_t> && ...))
  constexpr real& operator()(I... idx) noexcept {
    return a_[cheb::tensor<Ext...>::index(idx...)];
  }
  template <class... I>
    requires(sizeof...(I) == rank && (std::is_convertible_v<I, std::size_t> && ...))
  constexpr const real& operator()(I... idx) const noexcept {
    return a_[cheb::tensor<Ext...>::index(idx...)];
  }

  // Linear structure (both representations are vector spaces).
  constexpr series& operator+=(const series& o) noexcept {
    for (std::size_t i = 0; i < size; ++i) a_[i] += o.a_[i];
    return *this;
  }
  constexpr series& operator-=(const series& o) noexcept {
    for (std::size_t i = 0; i < size; ++i) a_[i] -= o.a_[i];
    return *this;
  }
  constexpr series& operator*=(real s) noexcept {
    for (std::size_t i = 0; i < size; ++i) a_[i] *= s;
    return *this;
  }
  friend constexpr series operator+(series a, const series& b) noexcept { return a += b; }
  friend constexpr series operator-(series a, const series& b) noexcept { return a -= b; }
  friend constexpr series operator*(series a, real s) noexcept { return a *= s; }
  friend constexpr series operator*(real s, series a) noexcept { return a *= s; }
  friend constexpr series operator-(series a) noexcept { return a *= -1.0; }

  friend constexpr bool operator==(const series&, const series&) = default;

private:
  friend struct detail::access;
  std::array<real, size> a_{};
};

template <std::size_t N>
using coeffs = series<coeff_tag, N + 1>;
template <std::size_t N0, std::size_t N1>
using coeffs2 = series<coeff_tag, N0 + 1, N1 + 1>;
template <std::size_t M>
using nodal = series<nodal_tag, M + 1>;
template <std::size_t M0, std::size_t M1>
using nodal2 = series<nodal_tag, M0 + 1, M1 + 1>;

namespace detail {

struct access {
  template <class Tag, std::size_t... E>
  static constexpr const std::array<real, series<Tag, E...>::size>& raw(
      const series<Tag, E...>& s) noexcept {
    return s.a_;
  }
};

}  // namespace detail

/// Pointwise (Hadamard) product of two nodal fields: the value-space product, exact for
/// the product polynomial when the padding M is large enough.
template <std::size_t... E>
[[nodiscard]] constexpr series<nodal_tag, E...> operator*(const series<nodal_tag, E...>& a,
                                                          const series<nodal_tag, E...>& b) noexcept {
  series<nodal_tag, E...> r;
  for (std::size_t i = 0; i < series<nodal_tag, E...>::size; ++i) r[i] = a[i] * b[i];
  return r;
}

/// Apply f(real) -> real at every nodal value.
template <class F, std::size_t... E>
[[nodiscard]] constexpr series<nodal_tag, E...> map(F&& f, const series<nodal_tag, E...>& a) {
  series<nodal_tag, E...> r;
  for (std::size_t i = 0; i < series<nodal_tag, E...>::size; ++i) r[i] = f(a[i]);
  return r;
}

/// Nodal values of f(x) at the M+1 CGL nodes.
template <std::size_t M, class F>
[[nodiscard]] nodal<M> sample(F&& f) {
  const auto& x = cheb::cgl_nodes<M>();
  nodal<M> r;
  for (std::size_t k = 0; k <= M; ++k) r[k] = f(x[k]);
  return r;
}

/// Nodal values of f(x, y) on the tensor CGL grid (axis 0 = x fastest).
template <std::size_t M0, std::size_t M1, class F>
[[nodiscard]] nodal2<M0, M1> sample(F&& f) {
  const auto& x = cheb::cgl_nodes<M0>();
  const auto& y = cheb::cgl_nodes<M1>();
  nodal2<M0, M1> r;
  for (std::size_t j = 0; j <= M1; ++j)
    for (std::size_t i = 0; i <= M0; ++i) r(i, j) = f(x[i], y[j]);
  return r;
}

// ------------------------------------------------------------------ conversions (1D)

/// Padded evaluation: values of the degree-N series c at the M+1 CGL nodes (M >= N).
template <std::size_t M, std::size_t E>
  requires(M + 1 >= E && E >= 2)
[[nodiscard]] nodal<M> to_nodes(const series<coeff_tag, E>& c) {
  return nodal<M>(cheb::matvec(cheb::padded_values_matrix<E - 1, M>(), detail::access::raw(c)));
}

/// DCT-I: Chebyshev coefficients of the degree-M CGL interpolant of the nodal values.
template <std::size_t E>
[[nodiscard]] coeffs<E - 1> from_nodes(const series<nodal_tag, E>& f) {
  static_assert(E >= 2);
  return coeffs<E - 1>(cheb::matvec(cheb::values_to_coeffs_matrix<E - 1>(), detail::access::raw(f)));
}

/// Unweighted L^2 projection Pi_N onto P_N of a series of any degree (zero-padded copy
/// when the degree is <= N).
template <std::size_t N, std::size_t E>
[[nodiscard]] constexpr coeffs<N> project(const series<coeff_tag, E>& c) noexcept {
  return coeffs<N>(cheb::l2_project<N, E>(detail::access::raw(c)));
}

// ------------------------------------------------------------------ conversions (2D)

/// Padded evaluation on the tensor CGL grid, axis by axis (M0 >= N0, M1 >= N1).
template <std::size_t M0, std::size_t M1, std::size_t E0, std::size_t E1>
  requires(M0 + 1 >= E0 && M1 + 1 >= E1 && E0 >= 2 && E1 >= 2)
[[nodiscard]] nodal2<M0, M1> to_nodes(const series<coeff_tag, E0, E1>& c) {
  const cheb::tensor<E0, E1> t{detail::access::raw(c)};
  const auto a = cheb::apply_axis<0>(cheb::padded_values_matrix<E0 - 1, M0>(), t);
  const auto b = cheb::apply_axis<1>(cheb::padded_values_matrix<E1 - 1, M1>(), a);
  return nodal2<M0, M1>(b.data);
}

/// 2D DCT-I.
template <std::size_t E0, std::size_t E1>
[[nodiscard]] coeffs2<E0 - 1, E1 - 1> from_nodes(const series<nodal_tag, E0, E1>& f) {
  const cheb::tensor<E0, E1> t{detail::access::raw(f)};
  const auto a = cheb::apply_axis<0>(cheb::values_to_coeffs_matrix<E0 - 1>(), t);
  const auto b = cheb::apply_axis<1>(cheb::values_to_coeffs_matrix<E1 - 1>(), a);
  return coeffs2<E0 - 1, E1 - 1>(b.data);
}

/// Tensor-product L^2 projection onto P_N0 x P_N1.
template <std::size_t N0, std::size_t N1, std::size_t E0, std::size_t E1>
[[nodiscard]] coeffs2<N0, N1> project(const series<coeff_tag, E0, E1>& c) {
  const cheb::tensor<E0, E1> t{detail::access::raw(c)};
  const auto a = cheb::apply_axis<0>(cheb::l2_projection_matrix<N0, E0>(), t);
  const auto b = cheb::apply_axis<1>(cheb::l2_projection_matrix<N1, E1>(), a);
  return coeffs2<N0, N1>(b.data);
}

// ------------------------------------------------------------------ evaluation

/// Point evaluation sum_n c_n T_n(x) (Clenshaw).
template <std::size_t E>
[[nodiscard]] constexpr real eval(const series<coeff_tag, E>& c, real x) noexcept {
  return cheb::eval(detail::access::raw(c), x);
}

/// d/dxi of a coefficient series; the result has the same degree (top coefficient 0).
template <std::size_t E>
[[nodiscard]] constexpr series<coeff_tag, E> derivative(const series<coeff_tag, E>& c) noexcept {
  return series<coeff_tag, E>(cheb::derivative(detail::access::raw(c)));
}

}  // namespace stdg::cheb::typed
