#pragma once
// Tensor-product application of 1D operators to coefficient arrays. Owner: WP L0-A.
//
// A d-dimensional coefficient array with extents (n0, n1, ..., n_{d-1}) is stored flat
// with axis 0 fastest: c[(k * n1 + j) * n0 + i] for d = 3 (issue #1, item 7).
// Applying the R x C matrix A (C = n_Axis) along axis Axis gives an array whose extent
// along Axis is R. Three interfaces share one kernel:
//
//   * tensor<n0, n1, ...> (extents in the type, preferred):
//       apply_axis<Axis>(A, t) -> tensor<..., R, ...>
//       apply_axis_into<Axis>(A, t_in, t_out)        (caller-provided output)
//       apply_axis_inplace<Axis>(A, t)               (R == C)
//   * raw contiguous storage (slab kernels working on slices of a solver vector):
//       apply_axis_into<Axis, n0, n1, ...>(A, std::span<const real, S_in>,
//                                             std::span<real, S_out>)
//       apply_axis_inplace<Axis, n0, n1, ...>(A, std::span<real, S>)   (R == C)
//   * flat std::array (original interface, kept for compatibility):
//       apply_axis<Axis, n0, n1, ...>(A, std::array<real, n0*n1*...>)
//     Only the total size is checked by the type here, so extents that are permuted but
//     have the same product are not detected; prefer the tensor overloads.
//
// All variants are allocation-free; all but the span apply_axis_into are constexpr.
// Every output entry is the plain sum  sum_c A(r,c) in(c)  accumulated in the order
// c = 0..C-1 starting from +0.0, with no shortcut for zero matrix entries: 0 * NaN and
// 0 * Inf are NaN, so a non-finite input reaches every output that reads its fibre. This
// is required so that a diverged Newton state cannot look finite after a sparse operator
// (e.g. the strictly upper-triangular derivative matrix). All variants give bitwise
// identical results.

#include <array>
#include <cstddef>
#include <functional>
#include <span>
#include <type_traits>
#include <utility>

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

/// Coefficient array with compile-time extents (axis 0 fastest). Aggregate: initialise
/// as tensor<3, 4>{{...}} or assign `.data` directly.
template <std::size_t... Ext>
struct tensor {
  static_assert(sizeof...(Ext) >= 1, "at least one extent required");
  static constexpr std::size_t rank = sizeof...(Ext);
  static constexpr std::array<std::size_t, rank> extents{Ext...};
  static constexpr std::size_t size = tensor_size<Ext...>;

  std::array<real, size> data{};

  constexpr real& operator[](std::size_t i) noexcept { return data[i]; }
  constexpr real operator[](std::size_t i) const noexcept { return data[i]; }

  /// Flat index of the multi-index (i0, i1, ...) (axis 0 fastest).
  template <class... I>
    requires(sizeof...(I) == rank)
  [[nodiscard]] static constexpr std::size_t index(I... idx) noexcept {
    const std::array<std::size_t, rank> ix{static_cast<std::size_t>(idx)...};
    std::size_t f = 0;
    for (std::size_t d = rank; d-- > 0;) f = f * extents[d] + ix[d];
    return f;
  }
  template <class... I>
    requires(sizeof...(I) == rank)
  constexpr real& operator()(I... idx) noexcept {
    return data[index(idx...)];
  }
  template <class... I>
    requires(sizeof...(I) == rank)
  constexpr real operator()(I... idx) const noexcept {
    return data[index(idx...)];
  }

  friend constexpr bool operator==(const tensor&, const tensor&) = default;
};

namespace detail {

template <std::size_t Axis, std::size_t R, std::size_t... Ext, std::size_t... I>
auto with_extent_impl(std::index_sequence<I...>) -> tensor<(I == Axis ? R : Ext)...>;

/// True if Axis is a valid axis of extents Ext... and that extent equals C.
template <std::size_t Axis, std::size_t C, std::size_t... Ext>
consteval bool axis_matches() noexcept {
  if constexpr (Axis < sizeof...(Ext))
    return extents_v<Ext...>[Axis] == C;
  else
    return false;
}

template <std::size_t Axis, std::size_t C, std::size_t... Ext>
constexpr void check_axis() noexcept {
  static_assert(sizeof...(Ext) >= 1, "at least one extent required");
  static_assert(Axis < sizeof...(Ext), "axis out of range");
  static_assert(extents_v<Ext...>[Axis] == C, "matrix columns must match the axis extent");
}

/// Kernel: out[(o R + r) inner + i] = sum_c A(r, c) in[(o C + c) inner + i].
/// Every entry of out is written; in and out must not overlap.
template <std::size_t Axis, std::size_t... Ext, std::size_t R, std::size_t C>
constexpr void apply_axis_kernel(const matrix<R, C>& A, const real* in, real* out) noexcept {
  check_axis<Axis, C, Ext...>();
  constexpr std::size_t inner = prod_range<Ext...>(0, Axis);
  constexpr std::size_t outer = prod_range<Ext...>(Axis + 1, sizeof...(Ext));
  for (std::size_t o = 0; o < outer; ++o) {
    for (std::size_t r = 0; r < R; ++r) {
      real* dst = out + (o * R + r) * inner;
      for (std::size_t i = 0; i < inner; ++i) dst[i] = 0;
      for (std::size_t c = 0; c < C; ++c) {
        const real a = A(r, c);
        const real* src = in + (o * C + c) * inner;
        for (std::size_t i = 0; i < inner; ++i) dst[i] += a * src[i];
      }
    }
  }
}

}  // namespace detail

/// Type of tensor<Ext...> with the extent along Axis replaced by R.
template <std::size_t Axis, std::size_t R, std::size_t... Ext>
using tensor_with_extent = decltype(detail::with_extent_impl<Axis, R, Ext...>(
    std::make_index_sequence<sizeof...(Ext)>{}));

/// Apply the R x C matrix A along axis Axis of the flat array `in` with extents Ext...
/// (axis 0 fastest). Requires Ext[Axis] == C; the result has extent R along Axis.
/// Only the total size of `in` is checked against Ext...; see the header comment.
template <std::size_t Axis, std::size_t... Ext, std::size_t R, std::size_t C>
[[nodiscard]] constexpr std::array<real, tensor_size<Ext...> / C * R> apply_axis(
    const matrix<R, C>& A, const std::array<real, tensor_size<Ext...>>& in) noexcept {
  std::array<real, tensor_size<Ext...> / C * R> out{};
  detail::apply_axis_kernel<Axis, Ext...>(A, in.data(), out.data());
  return out;
}

/// Apply the R x C matrix A along axis Axis of t (extents taken from the type).
/// Constrained: does not participate in overload resolution unless Ext[Axis] == C.
template <std::size_t Axis, std::size_t R, std::size_t C, std::size_t... Ext>
  requires(detail::axis_matches<Axis, C, Ext...>())
[[nodiscard]] constexpr tensor_with_extent<Axis, R, Ext...> apply_axis(
    const matrix<R, C>& A, const tensor<Ext...>& t) noexcept {
  tensor_with_extent<Axis, R, Ext...> out{};
  detail::apply_axis_kernel<Axis, Ext...>(A, t.data.data(), out.data.data());
  return out;
}

/// Apply A along axis Axis of `in`, overwriting every entry of `out` (no allocation).
/// The type of `out` must be that of `in` with extent R along Axis.
/// Precondition: in and out are distinct objects (in-place: apply_axis_inplace).
/// Constrained on Ext[Axis] == C and on the output extents.
template <std::size_t Axis, std::size_t R, std::size_t C, std::size_t... Ext, std::size_t... Out>
  requires(detail::axis_matches<Axis, C, Ext...>() &&
           std::is_same_v<tensor<Out...>, tensor_with_extent<Axis, R, Ext...>>)
constexpr void apply_axis_into(const matrix<R, C>& A, const tensor<Ext...>& in,
                               tensor<Out...>& out) noexcept {
  detail::apply_axis_kernel<Axis, Ext...>(A, in.data.data(), out.data.data());
}

/// Raw-storage variant for slab kernels: `in` holds an array with extents Ext...;
/// every entry of `out` (extent R along Axis) is overwritten. No allocation.
/// Throws contract_violation if the two ranges overlap.
template <std::size_t Axis, std::size_t... Ext, std::size_t R, std::size_t C>
void apply_axis_into(const matrix<R, C>& A, std::span<const real, tensor_size<Ext...>> in,
                     std::span<real, tensor_size<Ext...> / C * R> out) {
  detail::check_axis<Axis, C, Ext...>();
  const std::less<const real*> lt;
  const bool overlap = lt(in.data(), out.data() + out.size()) &&
                       lt(static_cast<const real*>(out.data()), in.data() + in.size());
  expects(!overlap, "cheb::apply_axis_into: input and output overlap");
  detail::apply_axis_kernel<Axis, Ext...>(A, in.data(), out.data());
}

/// In-place application of a square C x C matrix along axis Axis of the array with
/// extents Ext... stored in `data`. Uses a stack buffer of C entries; no allocation.
template <std::size_t Axis, std::size_t... Ext, std::size_t C>
constexpr void apply_axis_inplace(const matrix<C, C>& A,
                                  std::span<real, tensor_size<Ext...>> data) noexcept {
  detail::check_axis<Axis, C, Ext...>();
  constexpr std::size_t inner = detail::prod_range<Ext...>(0, Axis);
  constexpr std::size_t outer = detail::prod_range<Ext...>(Axis + 1, sizeof...(Ext));
  std::array<real, C> fibre{};
  for (std::size_t o = 0; o < outer; ++o)
    for (std::size_t i = 0; i < inner; ++i) {
      real* base = data.data() + o * C * inner + i;
      for (std::size_t c = 0; c < C; ++c) fibre[c] = base[c * inner];
      for (std::size_t r = 0; r < C; ++r) {
        real s = 0;
        for (std::size_t c = 0; c < C; ++c) s += A(r, c) * fibre[c];
        base[r * inner] = s;
      }
    }
}

/// In-place application of a square matrix along axis Axis of a tensor.
template <std::size_t Axis, std::size_t C, std::size_t... Ext>
  requires(detail::axis_matches<Axis, C, Ext...>())
constexpr void apply_axis_inplace(const matrix<C, C>& A, tensor<Ext...>& t) noexcept {
  apply_axis_inplace<Axis, Ext...>(A, std::span<real, tensor_size<Ext...>>(t.data));
}

}  // namespace stdg::cheb
