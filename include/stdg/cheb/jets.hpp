#pragma once
// Chebyshev basis values with derivatives, generic scalar. WP L2-C (issue #54).
//
// basis_jets gives, for k = 0..order, the rows [T_0^(k)(x), ..., T_N^(k)(x)] of a degree-N
// basis by the differentiated three-term recurrences
//   T_{i+1}^(k) = 2 k T_i^(k-1) + 2 x T_i^(k) - T_{i-1}^(k),   T_0 = 1, T_1 = x,
// (Mason & Handscomb, "Chebyshev Polynomials", 2003, Sect. 2.4.2 for k = 1; higher k by
// differentiating the recurrence). The recurrences are stable for x in [-1, 1], which is
// where table data are evaluated (PLAN.md D15: stored series are evaluated on their
// declared interval only). The scalar type S may be real, a dual number or std::complex
// (complex-step differentiation in tests); it needs S(real), +, -, * with S and real.
//
// API as in basis.hpp / runtime.hpp: the argument is the degree N (N + 1 basis functions);
// the fixed-degree form returns a std::array, the runtime form writes a span whose size is
// checked; the unchecked pointer kernel lives in `detail` (used by the allocation-free
// surrogate kernels, which size their buffers from the table limits).

#include <array>
#include <cstddef>
#include <span>

#include "stdg/core.hpp"

namespace stdg::cheb {

namespace detail {

/// out[k * count + i] = d^k T_i / dx^k at x, for k = 0..order and i = 0..count-1, where
/// count = degree + 1 is the number of basis functions. No size check: out must hold
/// count * (order + 1) entries.
template <class S>
constexpr void basis_jets_kernel(const S& x, std::size_t count, std::size_t order, S* out) noexcept {
  if (count == 0) return;
  const S two_x = real{2} * x;
  for (std::size_t k = 0; k <= order; ++k) {
    S* row = out + k * count;
    const S* prev = k > 0 ? out + (k - 1) * count : nullptr;
    const real two_k = real{2} * static_cast<real>(k);
    row[0] = S(k == 0 ? real{1} : real{0});
    if (count > 1) row[1] = k == 0 ? x : S(k == 1 ? real{1} : real{0});
    for (std::size_t i = 1; i + 1 < count; ++i) {
      S v = two_x * row[i] - row[i - 1];
      if (prev != nullptr) v = v + two_k * prev[i];
      row[i + 1] = v;
    }
  }
}

}  // namespace detail

/// Number of entries basis_jets writes for degree N and derivatives up to `order`.
[[nodiscard]] constexpr std::size_t basis_jets_size(std::size_t N, std::size_t order) noexcept {
  return (N + 1) * (order + 1);
}

/// Degree-N basis and its derivatives up to `order` at x: out[k * (N + 1) + i] = T_i^(k)(x).
/// Throws contract_violation if out is shorter than basis_jets_size(N, order).
template <class S>
void basis_jets(const S& x, std::size_t N, std::size_t order, std::span<S> out) {
  expects(out.size() >= basis_jets_size(N, order), "cheb::basis_jets: output span too short");
  detail::basis_jets_kernel(x, N + 1, order, out.data());
}

/// Fixed-degree form: the Order + 1 rows of length N + 1, row-major.
template <std::size_t N, std::size_t Order, class S>
[[nodiscard]] constexpr std::array<S, (N + 1) * (Order + 1)> basis_jets(const S& x) noexcept {
  std::array<S, (N + 1) * (Order + 1)> out{};
  detail::basis_jets_kernel(x, N + 1, Order, out.data());
  return out;
}

}  // namespace stdg::cheb
