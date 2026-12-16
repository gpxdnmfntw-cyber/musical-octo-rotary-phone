#pragma once
// Tensor-product application of 1D operators to coefficient arrays. Owner: WP L0-A.
//
// A d-dimensional coefficient array with extents (n0, n1, ..., n_{d-1}) is stored flat
// with axis 0 fastest: c[(k * n1 + j) * n0 + i] for d = 3 (issue #1, item 7).
// apply_axis<Axis, n0, n1, ...>(A, c) applies the R x C matrix A (C = n_Axis) along axis
// Axis, giving an array whose extent along Axis is R. Allocation-free, constexpr.

#include <array>
#include <cstddef>

#include "stdg/cheb/matrix.hpp"
#include "stdg/core.hpp"

namespace stdg::cheb {
namespace detail {

template <std::size_t... Ext>
inline constexpr std::array<std::size_t, sizeof...(Ext)> extents_v{Ext...};

template <std::size_t... Ext>
constexpr std::size_t prod_range(std::size_t lo, std::size_t hi) noexcept {
  std::size_t p = 1;
  for (std::size_t d = lo; d < hi; ++d) p *= extents_v<Ext...>[d];
  return p;
}

}  // namespace detail

/// Total number of entries of an array with the given extents.
template <std::size_t... Ext>
inline constexpr std::size_t tensor_size = (std::size_t{1} * ... * Ext);

/// Apply the R x C matrix A along axis Axis of an array with extents Ext... (axis 0
/// fastest). Requires Ext[Axis] == C; the result has extent R along Axis.
template <std::size_t Axis, std::size_t... Ext, std::size_t R, std::size_t C>
[[nodiscard]] constexpr std::array<real, tensor_size<Ext...> / C * R> apply_axis(
    const matrix<R, C>& A, const std::array<real, tensor_size<Ext...>>& in) noexcept {
  static_assert(sizeof...(Ext) >= 1, "at least one extent required");
  static_assert(Axis < sizeof...(Ext), "axis out of range");
  static_assert(detail::extents_v<Ext...>[Axis] == C,
                "matrix columns must match the axis extent");
  constexpr std::size_t inner = detail::prod_range<Ext...>(0, Axis);
  constexpr std::size_t outer = detail::prod_range<Ext...>(Axis + 1, sizeof...(Ext));
  std::array<real, tensor_size<Ext...> / C * R> out{};
  for (std::size_t o = 0; o < outer; ++o) {
    for (std::size_t r = 0; r < R; ++r) {
      const std::size_t dst = (o * R + r) * inner;
      for (std::size_t c = 0; c < C; ++c) {
        const real a = A(r, c);
        if (a == 0) continue;
        const std::size_t src = (o * C + c) * inner;
        for (std::size_t i = 0; i < inner; ++i) out[dst + i] += a * in[src + i];
      }
    }
  }
  return out;
}

}  // namespace stdg::cheb
