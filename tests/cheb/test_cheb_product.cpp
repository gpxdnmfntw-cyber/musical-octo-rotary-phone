// Products of Chebyshev series and multiplication by xi (WP L0-A).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

#include "cheb_test_util.hpp"
#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/product.hpp"
#include "test_util.hpp"

using namespace stdg::cheb;
using namespace stdg::cheb::testing;

STDG_TEST(full_product_is_pointwise_product) {
  std::mt19937_64 rng(11);
  double worst = 0;
  for_each_degree<1, 12>([&]<std::size_t N>() {
    for (int rep = 0; rep < 20; ++rep) {
      const auto a = random_coeffs<N + 1>(rng);
      const auto b = random_coeffs<N + 1>(rng);
      const auto p = product(a, b);
      static_assert(std::tuple_size_v<decltype(p)> == 2 * N + 1);
      // ||p||_1 <= ||a||_1 ||b||_1; each p coefficient sums <= 2(N+1) products, and the
      // Clenshaw evaluation of degree 2N adds (2N+1)^2 eps ||p||_1.
      const double S = abs_sum(a) * abs_sum(b);
      const double M = static_cast<double>(2 * N + 1);
      for (double x : test_points) {
        const long double ref = static_cast<long double>(eval(a, x)) * eval(b, x);
        const double err = std::abs(eval(p, x) - static_cast<double>(ref));
        STDG_CHECK(err <= 2 * M * M * eps * S);
        worst = std::max(worst, err / (eps * S));
      }
    }
  });
  std::printf("  (ab)(x) - a(x) b(x): max |err| / (eps ||a||_1 ||b||_1) = %.2f\n", worst);
}

STDG_TEST(full_product_equals_padded_collocation) {
  // Independent route (dealiasing by padding): sample a and b at the 2N+1 CGL points of
  // degree 2N, multiply nodally, transform. Exact for the degree-2N product.
  std::mt19937_64 rng(12);
  double worst = 0;
  for_each_degree<1, 12>([&]<std::size_t N>() {
    constexpr std::size_t P = 2 * N;
    const auto& x = cgl_nodes<P>();
    for (int rep = 0; rep < 10; ++rep) {
      const auto a = random_coeffs<N + 1>(rng);
      const auto b = random_coeffs<N + 1>(rng);
      std::array<double, P + 1> v{};
      for (std::size_t k = 0; k <= P; ++k) v[k] = eval(a, x[k]) * eval(b, x[k]);
      const auto q = values_to_coeffs<P>(v);
      const auto p = product(a, b);
      const double S = abs_sum(a) * abs_sum(b);
      const double M = static_cast<double>(P + 1);
      for (std::size_t n = 0; n <= P; ++n) {
        // Nodal values carry the Clenshaw error (N+1)^2 eps ||a|| ||b||; the DCT has row
        // sums of |F| <= 2 and adds (2N+1) roundings.
        const double err = std::abs(p[n] - q[n]);
        STDG_CHECK(err <= 2 * M * M * eps * S);
        worst = std::max(worst, err / (eps * S));
      }
    }
  });
  std::printf("  product vs padded collocation: max |err| / (eps ||a||_1 ||b||_1) = %.2f\n", worst);
}

STDG_TEST(truncated_product_is_truncation_of_full_product) {
  std::mt19937_64 rng(13);
  for_each_degree<1, 12>([&]<std::size_t N>() {
    for (int rep = 0; rep < 10; ++rep) {
      const auto a = random_coeffs<N + 1>(rng);
      const auto b = random_coeffs<N + 1>(rng);
      const auto p = product(a, b);
      const auto t = product_truncated<N>(a, b);
      const double S = abs_sum(a) * abs_sum(b);
      // Same terms accumulated in a possibly different order.
      for (std::size_t n = 0; n <= N; ++n)
        STDG_CHECK_CLOSE(t[n], p[n], 2 * static_cast<double>(2 * N + 2) * eps * S);
    }
  });
}

STDG_TEST(product_of_chebyshev_polynomials_is_exact) {
  // T_m T_n = (T_{m+n} + T_{|m-n|}) / 2 exactly (no rounding: products of 1 and halves).
  for_each_degree<1, 12>([]<std::size_t N>() {
    for (std::size_t m = 0; m <= N; ++m)
      for (std::size_t n = 0; n <= N; ++n) {
        coeffs<N> a{}, b{};
        a[m] = 1;
        b[n] = 1;
        const auto p = product(a, b);
        std::array<double, 2 * N + 1> ref{};
        ref[m + n] += 0.5;
        ref[m > n ? m - n : n - m] += 0.5;
        STDG_CHECK(p == ref);
      }
  });
}

STDG_TEST(mul_xi_is_multiplication_by_xi) {
  std::mt19937_64 rng(14);
  for_each_degree<1, 12>([&]<std::size_t N>() {
    for (int rep = 0; rep < 10; ++rep) {
      const auto c = random_coeffs<N + 1>(rng);
      const auto r = mul_xi(c);
      const auto rm = matvec(mul_xi_matrix<N>(), c);
      STDG_CHECK(r == rm);
      const double S = abs_sum(c);
      const double M = static_cast<double>(N + 2);
      for (double x : test_points)
        STDG_CHECK_CLOSE(eval(r, x), x * eval(c, x), 2 * M * M * eps * S);
    }
  });
}

int main() { return stdg::test::run_all(); }
