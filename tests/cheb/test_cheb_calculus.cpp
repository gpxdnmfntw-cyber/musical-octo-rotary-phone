// Derivative, antiderivative and integral of Chebyshev series (WP L0-A).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

#include "cheb_test_util.hpp"
#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/calculus.hpp"
#include "stdg/cheb/product.hpp"
#include "test_util.hpp"

using namespace stdg::cheb;
using namespace stdg::cheb::testing;

namespace {

/// Chebyshev coefficients of the monomial xi^m in P_N (m <= N), built by repeated
/// multiplication by xi. All coefficients are dyadic rationals with at most ~N bits, so
/// the result is exact in double for the degrees used here.
template <std::size_t N>
coeffs<N> monomial(std::size_t m) {
  coeffs<N> c{};
  c[0] = 1;
  for (std::size_t k = 0; k < m; ++k) {
    const auto r = mul_xi(c);
    for (std::size_t n = 0; n <= N; ++n) c[n] = r[n];  // r[N+1] == 0 since k < m <= N
  }
  return c;
}

}  // namespace

STDG_TEST(monomials_are_exact) {
  // Independent check of the monomial helper: x^m at test points.
  for_each_degree<1, 12>([]<std::size_t N>() {
    for (std::size_t m = 0; m <= N; ++m) {
      const auto c = monomial<N>(m);
      for (double x : test_points) {
        const double Nr = static_cast<double>(N + 1);
        STDG_CHECK_CLOSE(eval(c, x), std::pow(x, static_cast<double>(m)),
                         2 * Nr * Nr * eps * abs_sum(c));
      }
    }
  });
}

STDG_TEST(derivative_of_T_n_is_n_U_n_minus_1) {
  // Defining property: T_n' = n U_{n-1}. Compared pointwise via Clenshaw.
  double worst = 0;
  for_each_degree<1, 12>([&]<std::size_t N>() {
    for (std::size_t n = 0; n <= N; ++n) {
      coeffs<N> e{};
      e[n] = 1;
      const auto d = derivative(e);
      STDG_CHECK(d[N] == 0.0);
      const auto dm = matvec(derivative_matrix<N>(), e);
      for (std::size_t m = 0; m <= N; ++m) STDG_CHECK(dm[m] == d[m]);
      // Coefficients of T_n' are integers (exact); the only error is Clenshaw's,
      // bounded by (N+1)^2 eps ||d||_1 with ||d||_1 <= n^2.
      const double S = abs_sum(d);
      for (double x : test_points) {
        const long double ref = n == 0 ? 0.0L : static_cast<long double>(n) * cheb_U(n - 1, x);
        const double err = std::abs(eval(d, x) - static_cast<double>(ref));
        const double Nr = static_cast<double>(N + 1);
        STDG_CHECK(err <= 2 * Nr * Nr * eps * std::max(S, 1.0));
        if (S > 0) worst = std::max(worst, err / (eps * S));
      }
    }
  });
  std::printf("  T_n' vs n U_{n-1}: max |err| / (eps ||d||_1) = %.2f\n", worst);
}

STDG_TEST(derivative_of_monomials_exact) {
  // (xi^m)' = m xi^{m-1}: both sides are exact dyadic coefficient vectors, so the
  // derivative recurrence (integer multiples and additions of dyadic numbers) is exact.
  for_each_degree<1, 12>([]<std::size_t N>() {
    for (std::size_t m = 1; m <= N; ++m) {
      const auto d = derivative(monomial<N>(m));
      auto ref = monomial<N>(m - 1);
      for (auto& v : ref) v *= static_cast<double>(m);
      for (std::size_t n = 0; n <= N; ++n) STDG_CHECK(d[n] == ref[n]);
    }
  });
}

STDG_TEST(antiderivative_inverts_derivative) {
  std::mt19937_64 rng(3);
  double worst = 0;
  for_each_degree<1, 12>([&]<std::size_t N>() {
    for (int rep = 0; rep < 20; ++rep) {
      const auto c = random_coeffs<N + 1>(rng);
      const auto F = antiderivative(c);
      static_assert(std::tuple_size_v<decltype(F)> == N + 2);
      // F(-1) = 0 by construction: sum of N+2 terms of size <= ||F||_1.
      const double SF = abs_sum(F);
      STDG_CHECK_CLOSE(trace_minus(F), 0.0, 2 * static_cast<double>(N + 2) * eps * SF);
      // F' = c. The derivative recurrence sums up to N+1 terms 2n|b_n| <= 2 sum|c|,
      // hence the error is <= c (N+1) eps ||c||_1 with a modest constant.
      const auto dF = derivative(F);
      const double S = abs_sum(c);
      for (std::size_t n = 0; n <= N; ++n) {
        const double err = std::abs(dF[n] - c[n]);
        STDG_CHECK(err <= 4 * static_cast<double>(N + 2) * eps * S);
        worst = std::max(worst, err / (eps * S));
      }
      STDG_CHECK(dF[N + 1] == 0.0);
    }
  });
  std::printf("  (int c)' - c: max |err| / (eps ||c||_1) = %.2f\n", worst);
}

STDG_TEST(integral_of_monomials_and_consistency) {
  for_each_degree<1, 12>([]<std::size_t N>() {
    const auto w = integral_weights<N + 1>();
    for (std::size_t m = 0; m <= N; ++m) {
      const auto c = monomial<N>(m);
      const double ref = (m % 2 == 1) ? 0.0 : 2.0 / static_cast<double>(m + 1);
      // Terms 2|c_n|/|n^2-1| <= 2|c_n|: bound (N+1) eps * 2 ||c||_1.
      const double tol = 2 * static_cast<double>(N + 1) * eps * 2 * abs_sum(c);
      STDG_CHECK_CLOSE(integral(c), ref, tol);
      double s = 0;
      for (std::size_t n = 0; n <= N; ++n) s += w[n] * c[n];
      STDG_CHECK_CLOSE(s, ref, tol);
      // Fundamental theorem: int_{-1}^{1} c = F(1) - F(-1) = F(1).
      const auto F = antiderivative(c);
      STDG_CHECK_CLOSE(trace_plus(F), ref, 4 * static_cast<double>(N + 2) * eps * abs_sum(F));
    }
  });
}

STDG_TEST(constexpr_usable) {
  constexpr coeffs<3> c{1.0, 2.0, 3.0, 4.0};
  constexpr auto d = derivative(c);
  static_assert(d[0] == 2.0 + 3.0 * 4.0 && d[1] == 12.0 && d[2] == 24.0 && d[3] == 0.0);
  constexpr auto F = antiderivative(c);
  static_assert(F.size() == 5);
  static_assert(integral(std::array<double, 3>{0.0, 0.0, 1.0}) == -2.0 / 3.0);
  STDG_CHECK(true);
}

int main() { return stdg::test::run_all(); }
