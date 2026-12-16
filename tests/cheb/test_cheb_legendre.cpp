// Legendre <-> Chebyshev conversion and lifting vectors (WP L0-A).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

#include "cheb_test_util.hpp"
#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/calculus.hpp"
#include "stdg/cheb/legendre.hpp"
#include "stdg/cheb/lifting.hpp"
#include "stdg/cheb/product.hpp"
#include "test_util.hpp"

using namespace stdg::cheb;
using namespace stdg::cheb::testing;

STDG_TEST(legendre_columns_reproduce_bonnet_recurrence) {
  // Column j of A must be the Chebyshev series of P_j (reference: Bonnet's recurrence
  // in long double). Coefficients of P_j are positive and sum to P_j(1) = 1, so the
  // Clenshaw bound (N+1)^2 eps ||A e_j||_1 is (N+1)^2 eps.
  double worst = 0;
  for_each_degree<1, 12>([&]<std::size_t N>() {
    const auto& A = legendre_to_chebyshev<N>();
    for (std::size_t j = 0; j <= N; ++j) {
      coeffs<N> col{};
      for (std::size_t n = 0; n <= N; ++n) {
        col[n] = A(n, j);
        STDG_CHECK(col[n] >= 0.0);
        if (n > j || (j - n) % 2 == 1) STDG_CHECK(col[n] == 0.0);
      }
      const double Nr = static_cast<double>(N + 1);
      for (double x : test_points) {
        const double err = std::abs(eval(col, x) - static_cast<double>(legendre_P(j, x)));
        STDG_CHECK(err <= 2 * Nr * Nr * eps * abs_sum(col));
        worst = std::max(worst, err / eps);
      }
    }
  });
  std::printf("  P_j via A vs Bonnet recurrence: max |err| / eps = %.2f\n", worst);
}

STDG_TEST(conversion_matrices_are_inverse) {
  double worst = 0;
  for_each_degree<1, 12>([&]<std::size_t N>() {
    const auto& A = legendre_to_chebyshev<N>();
    const auto& B = chebyshev_to_legendre<N>();
    for (int order = 0; order < 2; ++order)
      for (std::size_t i = 0; i <= N; ++i)
        for (std::size_t j = 0; j <= N; ++j) {
          double s = 0, S = 0;
          for (std::size_t k = 0; k <= N; ++k) {
            const double t = order == 0 ? A(i, k) * B(k, j) : B(i, k) * A(k, j);
            s += t;
            S += std::abs(t);
          }
          // Both matrices are accurate to ~1 ulp per entry (long double computation,
          // single final rounding); the product adds N+1 roundings.
          const double err = std::abs(s - (i == j ? 1.0 : 0.0));
          STDG_CHECK(err <= 2 * static_cast<double>(N + 2) * eps * S);
          worst = std::max(worst, err / (eps * S));
        }
  });
  std::printf("  AB - I, BA - I: max |err| / (eps * sum|terms|) = %.2f\n", worst);
}

STDG_TEST(chebyshev_to_legendre_reproduces_series) {
  // sum_n c_n T_n(x) == sum_j b_j P_j(x) with b = B c, P_j by Bonnet in long double.
  std::mt19937_64 rng(21);
  double worst = 0;
  for_each_degree<1, 12>([&]<std::size_t N>() {
    const auto& B = chebyshev_to_legendre<N>();
    for (int rep = 0; rep < 10; ++rep) {
      const auto c = random_coeffs<N + 1>(rng);
      const auto b = matvec(B, c);
      // |B| |c| bounds the propagated rounding of b; |P_j| <= 1.
      double S = 0;
      for (std::size_t j = 0; j <= N; ++j)
        for (std::size_t n = 0; n <= N; ++n) S += std::abs(B(j, n) * c[n]);
      for (double x : test_points) {
        long double ref_leg = 0;
        for (std::size_t j = 0; j <= N; ++j) ref_leg += b[j] * legendre_P(j, x);
        const double Nr = static_cast<double>(N + 1);
        const double err = std::abs(static_cast<double>(ref_leg) - eval(c, x));
        STDG_CHECK(err <= 2 * Nr * Nr * eps * std::max(S, abs_sum(c)));
        worst = std::max(worst, err / (eps * std::max(S, abs_sum(c))));
      }
    }
  });
  std::printf("  Chebyshev series vs Legendre series: max |err| / (eps * scale) = %.2f\n", worst);
}

STDG_TEST(lifting_vectors_represent_point_evaluation) {
  // Defining property: int_{-1}^{1} l^{+-} T_m dxi = T_m(+-1) for m = 0..N, computed with
  // the exact product and the integral (independent of the Legendre construction).
  double worst = 0;
  for_each_degree<1, 12>([&]<std::size_t N>() {
    const auto& lp = lift_plus<N>();
    const auto& lm = lift_minus<N>();
    for (std::size_t n = 0; n <= N; ++n) STDG_CHECK(lm[n] == (n % 2 == 0 ? lp[n] : -lp[n]));
    // Trace of l^+ at +1 is sum_j (2j+1)/2 = (N+1)^2 / 2 (P_j(1) = 1): growth with N.
    const double Nr = static_cast<double>(N + 1);
    STDG_CHECK_CLOSE(trace_plus(lp), Nr * Nr / 2, 2 * Nr * eps * abs_sum(lp));
    for (std::size_t m = 0; m <= N; ++m) {
      coeffs<N> e{};
      e[m] = 1;
      for (int side = 0; side < 2; ++side) {
        const auto& l = side == 0 ? lp : lm;
        const auto p = product(l, e);
        // Terms: |l_n|/2 times |2/(1-k^2)| <= 2, so S <= 2 ||l||_1, up to 2N+1 additions.
        double S = 0;
        const auto w = integral_weights<2 * N + 1>();
        for (std::size_t k = 0; k <= 2 * N; ++k) S += std::abs(w[k] * p[k]);
        const double ref = side == 0 ? 1.0 : (m % 2 == 0 ? 1.0 : -1.0);
        const double err = std::abs(integral(p) - ref);
        STDG_CHECK(err <= 2 * static_cast<double>(2 * N + 2) * eps * S);
        worst = std::max(worst, err / (eps * S));
      }
    }
  });
  std::printf("  int l^{+-} T_m - T_m(+-1): max |err| / (eps * sum|terms|) = %.2f\n", worst);
}

STDG_TEST(lifting_vectors_are_legendre_kernel) {
  // Cross-check against the Legendre expansion evaluated pointwise:
  // l^+(x) = sum_j (2j+1)/2 P_j(x) (Bonnet in long double).
  for_each_degree<1, 12>([]<std::size_t N>() {
    const auto& lp = lift_plus<N>();
    const double Nr = static_cast<double>(N + 1);
    for (double x : test_points) {
      long double ref = 0;
      for (std::size_t j = 0; j <= N; ++j)
        ref += (2.0L * static_cast<long double>(j) + 1) / 2 * legendre_P(j, x);
      STDG_CHECK_CLOSE(eval(lp, x), static_cast<double>(ref), 2 * Nr * Nr * eps * abs_sum(lp));
    }
  });
}

int main() { return stdg::test::run_all(); }
