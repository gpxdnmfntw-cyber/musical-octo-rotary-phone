// CGL nodes, DCT-I transforms, Clenshaw evaluation and traces (WP L0-A).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>

#include "cheb_test_util.hpp"
#include "stdg/cheb/basis.hpp"
#include "test_util.hpp"

using namespace stdg::cheb;
using namespace stdg::cheb::testing;

STDG_TEST(cgl_nodes_exact_symmetry_and_accuracy) {
  for_each_degree<1, 16>([]<std::size_t N>() {
    const auto& x = cgl_nodes<N>();
    STDG_CHECK(x[0] == 1.0);
    STDG_CHECK(x[N] == -1.0);
    for (std::size_t k = 0; k <= N; ++k) {
      STDG_CHECK(x[N - k] == -x[k]);  // exact antisymmetry by construction
      if (k > 0) STDG_CHECK(x[k] < x[k - 1]);
      const long double ref = std::cos(std::numbers::pi_v<long double> * static_cast<long double>(k) /
                                       static_cast<long double>(N));
      // Correctly rounded up to the long double evaluation error: <= 1 ulp of 1.
      STDG_CHECK_CLOSE(x[k], static_cast<double>(ref), eps);
    }
  });
}

STDG_TEST(dct_matrices_are_mutually_inverse) {
  double worst = 0;
  for_each_degree<1, 12>([&]<std::size_t N>() {
    const auto& V = coeffs_to_values_matrix<N>();
    const auto& F = values_to_coeffs_matrix<N>();
    for (std::size_t i = 0; i <= N; ++i)
      for (std::size_t j = 0; j <= N; ++j) {
        double s = 0, S = 0;
        for (std::size_t k = 0; k <= N; ++k) {
          s += F(i, k) * V(k, j);
          S += std::abs(F(i, k) * V(k, j));
        }
        const double err = std::abs(s - (i == j ? 1.0 : 0.0));
        // Entries carry <= 1 ulp each (node table), the sum adds (N+1) rounding errors.
        STDG_CHECK(err <= 2 * static_cast<double>(N + 2) * eps * S);
        worst = std::max(worst, err / (eps * S));
      }
  });
  std::printf("  F*V - I: max |err| / (eps * sum|terms|) = %.2f\n", worst);
}

STDG_TEST(dct_recovers_chebyshev_polynomials_from_nodal_samples) {
  // Defining property: the CGL interpolant of T_m (m <= N) is T_m itself.
  double worst = 0;
  for_each_degree<1, 12>([&]<std::size_t N>() {
    const auto& x = cgl_nodes<N>();
    for (std::size_t m = 0; m <= N; ++m) {
      std::array<double, N + 1> f{};
      for (std::size_t k = 0; k <= N; ++k) f[k] = static_cast<double>(cheb_T(m, x[k]));
      const auto c = values_to_coeffs<N>(f);
      const auto& F = values_to_coeffs_matrix<N>();
      for (std::size_t n = 0; n <= N; ++n) {
        double S = 0;
        for (std::size_t k = 0; k <= N; ++k) S += std::abs(F(n, k) * f[k]);
        const double err = std::abs(c[n] - (n == m ? 1.0 : 0.0));
        STDG_CHECK(err <= 2 * static_cast<double>(N + 2) * eps * S);
        worst = std::max(worst, err / (eps * S));
      }
    }
  });
  std::printf("  DCT of sampled T_m: max |err| / (eps * sum|terms|) = %.2f\n", worst);
}

STDG_TEST(transform_round_trip) {
  std::mt19937_64 rng(42);
  double worst = 0;
  for_each_degree<1, 12>([&]<std::size_t N>() {
    for (int rep = 0; rep < 20; ++rep) {
      const auto c = random_coeffs<N + 1>(rng);
      const auto v = coeffs_to_values<N>(c);
      const auto c2 = values_to_coeffs<N>(v);
      // Two matrix-vector products: |F||V| |c| <= 4 ||c||_1 (row sums of |F| <= 2,
      // |V| entries <= 1), each with N+1 accumulated roundings.
      const double S = abs_sum(c);
      for (std::size_t n = 0; n <= N; ++n) {
        const double err = std::abs(c2[n] - c[n]);
        STDG_CHECK(err <= 8 * static_cast<double>(N + 2) * eps * S);
        worst = std::max(worst, err / (eps * S));
      }
    }
  });
  std::printf("  coeffs->values->coeffs: max |err| / (eps ||c||_1) = %.2f\n", worst);
}

STDG_TEST(clenshaw_matches_reference_and_traces) {
  std::mt19937_64 rng(7);
  double worst = 0;
  for_each_degree<1, 12>([&]<std::size_t N>() {
    for (int rep = 0; rep < 20; ++rep) {
      const auto c = random_coeffs<N + 1>(rng);
      const double S = abs_sum(c);
      for (double x : test_points) {
        long double ref = 0;
        for (std::size_t n = 0; n <= N; ++n) ref += c[n] * cheb_T(n, x);
        const double err = std::abs(eval(c, x) - static_cast<double>(ref));
        // Rounding errors in the Clenshaw recurrence propagate through U_n(x), |U_n| <= n+1,
        // so the forward error is bounded by ~ (N+1)^2 eps ||c||_1.
        const double Nr = static_cast<double>(N + 1);
        STDG_CHECK(err <= 2 * Nr * Nr * eps * S);
        worst = std::max(worst, err / (eps * S));
      }
      long double rp = 0, rm = 0;
      for (std::size_t n = 0; n <= N; ++n) {
        rp += c[n];
        rm += (n % 2 == 0 ? 1 : -1) * static_cast<long double>(c[n]);
      }
      STDG_CHECK_CLOSE(trace_plus(c), static_cast<double>(rp), static_cast<double>(N + 1) * eps * S);
      STDG_CHECK_CLOSE(trace_minus(c), static_cast<double>(rm), static_cast<double>(N + 1) * eps * S);
      const auto ep = trace_functional<N>(+1);
      const auto em = trace_functional<N>(-1);
      double sp = 0, sm = 0;
      for (std::size_t n = 0; n <= N; ++n) {
        sp += ep[n] * c[n];
        sm += em[n] * c[n];
      }
      STDG_CHECK(sp == trace_plus(c));
      STDG_CHECK(sm == trace_minus(c));
    }
  });
  std::printf("  Clenshaw: max |err| / (eps ||c||_1) = %.2f\n", worst);
}

int main() { return stdg::test::run_all(); }
