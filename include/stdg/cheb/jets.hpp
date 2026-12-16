#pragma once
// Chebyshev basis values with derivatives, runtime degree, generic scalar. WP L2-C (issue #54).
//
// basis_jets fills, for k = 0..order, the rows [T_0^(k)(x), ..., T_{n-1}^(k)(x)] by the
// differentiated three-term recurrences
//   T_{i+1}^(k) = 2 k T_i^(k-1) + 2 x T_i^(k) - T_{i-1}^(k),   T_0 = 1, T_1 = x,
// (Mason & Handscomb, "Chebyshev Polynomials", 2003, Sect. 2.4.2 for k = 1; higher k by
// differentiating the recurrence). The recurrences are stable for x in [-1, 1], which is
// where table data are evaluated (PLAN.md D15: stored series are evaluated on their
// declared interval only). The scalar type S may be real, a dual number or std::complex
// (complex-step differentiation in tests); it needs S(real), +, -, * with S and real.

#include <cstddef>

#include "stdg/core.hpp"

namespace stdg::cheb {

/// out[k * n + i] = d^k T_i / dx^k at x, for k = 0..order and i = 0..n-1. Allocation-free.
template <class S>
constexpr void basis_jets(const S& x, std::size_t n, std::size_t order, S* out) noexcept {
  if (n == 0) return;
  const S two_x = real{2} * x;
  for (std::size_t k = 0; k <= order; ++k) {
    S* row = out + k * n;
    const S* prev = k > 0 ? out + (k - 1) * n : nullptr;
    const real two_k = real{2} * static_cast<real>(k);
    row[0] = S(k == 0 ? real{1} : real{0});
    if (n > 1) row[1] = k == 0 ? x : S(k == 1 ? real{1} : real{0});
    for (std::size_t i = 1; i + 1 < n; ++i) {
      S v = two_x * row[i] - row[i - 1];
      if (prev != nullptr) v = v + two_k * prev[i];
      row[i + 1] = v;
    }
  }
}

}  // namespace stdg::cheb
