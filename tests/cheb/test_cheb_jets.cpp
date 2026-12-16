// basis_jets: Chebyshev basis values with derivatives up to third order, generic scalar.
// WP L2-C (issue #54). Degree-based API (as basis_values<N>), span size checked.

#include <cmath>
#include <complex>
#include <span>
#include <vector>

#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/jets.hpp"
#include "test_util.hpp"

using stdg::real;

STDG_TEST(values_and_first_derivative_match_fixed_degree_api) {
  constexpr std::size_t N = 12;
  for (const real x : {-1.0, -0.63, 0.0, 0.2, 0.999, 1.0}) {
    std::array<real, 4 * (N + 1)> j{};
    stdg::cheb::basis_jets(x, N, 3, std::span<real>(j));
    // The fixed-degree form is the same kernel.
    STDG_CHECK((stdg::cheb::basis_jets<N, 3>(x) == j));
    const auto t = stdg::cheb::basis_values<N>(x);
    const auto d = stdg::cheb::basis_derivative_values<N>(x);
    for (std::size_t i = 0; i <= N; ++i) {
      STDG_CHECK(j[i] == t[i]);
      // Same recurrence, different order of the additions: equal up to round-off.
      STDG_CHECK_CLOSE(j[(N + 1) + i], d[i], 16 * std::numeric_limits<real>::epsilon() * (1 + std::abs(d[i])));
    }
  }
}

STDG_TEST(endpoint_derivatives_closed_form) {
  // T_n^(k)(1) = prod_{m<k} (n^2 - m^2) / (2m + 1) (Mason & Handscomb 2003, Sect. 2.4.2);
  // T_n^(k)(-1) = (-1)^{n+k} T_n^(k)(1). Integers, exact in floating point at these degrees.
  constexpr std::size_t n = 20;
  for (const real x : {1.0, -1.0}) {
    std::vector<real> j(4 * n);
    stdg::cheb::basis_jets(x, n - 1, 3, std::span<real>(j));
    for (std::size_t i = 0; i < n; ++i) {
      const real i2 = static_cast<real>(i * i);
      const std::array<real, 4> ref{1, i2, i2 * (i2 - 1) / 3, i2 * (i2 - 1) * (i2 - 4) / 15};
      for (std::size_t k = 0; k < 4; ++k) {
        const real sign = (x < 0 && (i + k) % 2 == 1) ? -1.0 : 1.0;
        STDG_CHECK(j[k * n + i] == sign * ref[k]);
      }
    }
  }
}

STDG_TEST(derivative_rows_vs_complex_step) {
  // Row k+1 is the derivative of row k: Im T^(k)(x + i h) / h with h = 1e-30.
  using cplx = std::complex<real>;
  constexpr std::size_t n = 24;
  const real h = 1e-30;
  for (const real x : {-0.97, -0.4, 0.05, 0.71}) {
    std::vector<real> j(4 * n);
    std::vector<cplx> jc(4 * n);
    stdg::cheb::basis_jets(x, n - 1, 3, std::span<real>(j));
    stdg::cheb::basis_jets(cplx(x, h), n - 1, 3, std::span<cplx>(jc));
    for (std::size_t k = 0; k < 3; ++k)
      for (std::size_t i = 0; i < n; ++i) {
        const real ref = j[(k + 1) * n + i];
        STDG_CHECK_CLOSE(jc[k * n + i].imag() / h, ref, 64 * std::numeric_limits<real>::epsilon() * (1 + std::abs(ref)));
      }
  }
}

STDG_TEST(lower_order_and_short_series) {
  std::array<real, 3> one{7, 7, 7};
  stdg::cheb::basis_jets(0.3, 0, 2, std::span<real>(one));
  STDG_CHECK(one[0] == 1 && one[1] == 0 && one[2] == 0);
  std::array<real, 4> two{};
  stdg::cheb::basis_jets(0.3, 1, 1, std::span<real>(two));
  STDG_CHECK(two[0] == 1 && two[1] == 0.3 && two[2] == 0 && two[3] == 1);
  STDG_CHECK(stdg::cheb::basis_jets_size(1, 1) == 4);
}

STDG_TEST(span_size_is_checked) {
  volatile std::size_t length = 7;  // not a compile-time constant: the kernel is never reached
  std::vector<real> short_out(length);
  bool thrown = false;
  try {
    stdg::cheb::basis_jets(0.3, 3, 1, std::span<real>(short_out));  // needs 8 entries
  } catch (const stdg::contract_violation&) {
    thrown = true;
  }
  STDG_CHECK(thrown);
}

int main() { return stdg::test::run_all(); }
