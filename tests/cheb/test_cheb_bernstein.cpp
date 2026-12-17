// Chebyshev -> Bernstein conversion and Bernstein enclosure (stdg/cheb/bernstein.hpp).
// Checks: the Bernstein form reproduces the Chebyshev series (long double reference), the
// end rows give u(-1) and u(1), constants map to constants, the compile-time matrix equals
// the runtime conversion, and the bounds enclose min u and max |u| on [-1, 1].
#include <algorithm>
#include <cstdio>
#include <limits>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

#include "stdg/cheb/bernstein.hpp"
#include "stdg/cheb/runtime.hpp"
#include "test_util.hpp"

using stdg::real;
namespace cheb = stdg::cheb;
constexpr real eps = std::numeric_limits<real>::epsilon();

namespace {
long double cheb_T_ref(std::size_t n, long double x) {
  long double a = 1, b = x;
  if (n == 0) return a;
  for (std::size_t k = 2; k <= n; ++k) {
    const long double c = 2 * x * b - a;
    a = b;
    b = c;
  }
  return b;
}
long double bernstein_eval(const std::vector<real>& b, long double s) {
  const std::size_t N = b.size() - 1;
  long double v = 0;
  for (std::size_t j = 0; j <= N; ++j)
    v += b[j] * cheb::detail::binomial_ld(N, j) * std::pow(s, static_cast<long double>(j)) *
         std::pow(1 - s, static_cast<long double>(N - j));
  return v;
}
}  // namespace

STDG_TEST(bernstein_form_reproduces_the_series) {
  std::mt19937 gen(11);
  std::uniform_real_distribution<real> U(-1, 1);
  real worst = 0;
  for (std::size_t N = 0; N <= 16; ++N) {
    for (int trial = 0; trial < 5; ++trial) {
      std::vector<real> c(N + 1), b(N + 1);
      real S = 0;
      for (auto& v : c) {
        v = U(gen);
        S += std::abs(v);
      }
      cheb::chebyshev_to_bernstein(c, b);
      for (int k = 0; k <= 64; ++k) {
        const long double x = -1 + 2.0L * k / 64, s = (x + 1) / 2;
        long double ref = 0;
        for (std::size_t n = 0; n <= N; ++n) ref += c[n] * cheb_T_ref(n, x);
        const real err = static_cast<real>(std::abs(bernstein_eval(b, s) - ref)) / S;
        worst = std::max(worst, err);
      }
      // end rows: b_0 = u(-1), b_N = u(1)
      STDG_CHECK(std::abs(b.front() - cheb::eval(std::span<const real>(c), -1.0)) <= 16 * eps * S);
      STDG_CHECK(std::abs(b.back() - cheb::eval(std::span<const real>(c), 1.0)) <= 16 * eps * S);
    }
  }
  std::printf("  max |Bernstein form - series| / sum|c| over N <= 16: %.2e\n", worst);
  // The coefficients are rounded once from long double; the Bernstein sum of N + 1 terms of
  // size at most C(2N, N)/C(N, N/2) sum|c| (about 1e4 at N = 16) is then evaluated in long
  // double: error a few eps times that growth.
  STDG_CHECK(worst <= 1e5 * eps);
}

STDG_TEST(constants_and_matrix_agree) {
  // A constant series is the constant Bernstein polynomial (partition of unity).
  for (std::size_t N = 0; N <= 16; ++N) {
    std::vector<real> c(N + 1, 0.0), b(N + 1);
    c[0] = 2.5;
    cheb::chebyshev_to_bernstein(c, b);
    for (const real v : b) STDG_CHECK(std::abs(v - 2.5) <= 4 * eps);
  }
  // Compile-time matrix equals the runtime conversion of unit vectors.
  const auto& M = cheb::chebyshev_to_bernstein_matrix<7>();
  for (std::size_t k = 0; k <= 7; ++k) {
    std::vector<real> c(8, 0.0), b(8);
    c[k] = 1;
    cheb::chebyshev_to_bernstein(c, b);
    for (std::size_t j = 0; j <= 7; ++j) STDG_CHECK(M(j, k) == b[j]);
  }
  // T_1 of degree 1: b = (-1, 1).
  const auto& M1 = cheb::chebyshev_to_bernstein_matrix<1>();
  STDG_CHECK(M1(0, 1) == -1 && M1(1, 1) == 1 && M1(0, 0) == 1 && M1(1, 0) == 1);
}

STDG_TEST(bounds_enclose_the_polynomial) {
  std::mt19937 gen(3);
  std::uniform_real_distribution<real> U(-1, 1);
  for (int trial = 0; trial < 60; ++trial) {
    const std::size_t n = 1 + static_cast<std::size_t>(trial % 9);
    std::vector<real> c(n);
    for (auto& v : c) v = U(gen);
    real mn = 1e300, mx = 0;
    for (int k = 0; k <= 4000; ++k) {
      const real xi = -1 + 2.0 * k / 4000;
      const real v = cheb::eval(std::span<const real>(c), xi);
      mn = std::min(mn, v);
      mx = std::max(mx, std::abs(v));
    }
    const cheb::BernsteinBounds b = cheb::bernstein_bounds(c);
    STDG_CHECK(b.min <= mn + 1e-14);
    STDG_CHECK(b.max_abs >= mx - 1e-14);
  }
  // A positive series with positive Bernstein coefficients is certified non-negative.
  const std::vector<real> c = {1.0, 0.5, 0.25};  // 1 + 0.5 T1 + 0.25 T2
  STDG_CHECK(cheb::bernstein_bounds(c).min > 0);
  // T_2 = 2x^2 - 1 has minimum -1 at x = 0; its Bernstein coefficients are (1, -3, 1).
  const std::vector<real> t2 = {0.0, 0.0, 1.0};
  std::vector<real> b(3);
  cheb::chebyshev_to_bernstein(t2, b);
  STDG_CHECK(b[0] == 1 && b[1] == -3 && b[2] == 1);
}

int main() { return stdg::test::run_all(); }
