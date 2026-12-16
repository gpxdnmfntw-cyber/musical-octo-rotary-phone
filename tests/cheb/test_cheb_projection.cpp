// Unweighted L^2(-1,1) projection Pi_N onto P_N (issue #23, item 1).
//
// Pi_N g is characterised by Pi_N g in P_N and int (g - Pi_N g) T_k = 0 for k = 0..N.
// The tests check this characterisation with operations independent of the Legendre
// matrices (exact products by linearisation and the Chebyshev integral weights), plus
// idempotence, exact integral preservation, and Pi_N P_j = P_j (j <= N), Pi_N P_j = 0
// (j > N) with Legendre polynomials built by Bonnet's recurrence in coefficient space.
//
// Tolerances. The projection is a matrix-vector product with a matrix P rounded once
// from long double, so |fl(Pi_N g)_n - (Pi_N g)_n| <= (M+2) eps S_n, S_n = sum_m |P_nm g_m|
// (Higham 2002, Sect. 3.5). Integrals against T_k of a perturbation d are bounded by
// 2 sum |d_n| (|T_n T_k| <= 1 on [-1,1]); evaluating them in double adds at most
// c M eps times the sum of absolute values of the terms. All bounds below are of the
// form 4 (M+2) eps (sum_n S_n + ||g||_1 + ||Pi_N g||_1).
#include <array>
#include <cmath>
#include <cstdio>
#include <random>

#include "cheb_test_util.hpp"
#include "stdg/cheb/calculus.hpp"
#include "stdg/cheb/product.hpp"
#include "stdg/cheb/projection.hpp"
#include "test_util.hpp"

using namespace stdg::cheb;
using namespace stdg::cheb::testing;
using stdg::real;

namespace {

/// Chebyshev coefficients of the Legendre polynomial P_j (array length M > j), from
/// (j+1) P_{j+1} = (2j+1) x P_j - j P_{j-1} with x T_0 = T_1, x T_n = (T_{n+1}+T_{n-1})/2,
/// in long double.
template <std::size_t M>
std::array<real, M> legendre_in_chebyshev(std::size_t j) {
  std::array<long double, M + 1> p0{}, p1{};
  p0[0] = 1;
  p1[1] = 1;
  if (j == 0) p1 = p0;
  for (std::size_t k = 1; k < j; ++k) {
    std::array<long double, M + 1> xp{}, p2{};
    for (std::size_t n = 0; n < M; ++n) {
      if (n == 0) {
        xp[1] += p1[0];
      } else {
        xp[n + 1] += 0.5L * p1[n];
        xp[n - 1] += 0.5L * p1[n];
      }
    }
    const long double kr = static_cast<long double>(k);
    for (std::size_t n = 0; n <= M; ++n) p2[n] = ((2 * kr + 1) * xp[n] - kr * p0[n]) / (kr + 1);
    p0 = p1;
    p1 = p2;
  }
  std::array<real, M> r{};
  for (std::size_t n = 0; n < M; ++n) r[n] = static_cast<real>(p1[n]);
  return r;
}

template <std::size_t N, std::size_t M>
double projection_bound(const std::array<real, M>& g, const coeffs<N>& pg) {
  const auto& P = l2_projection_matrix<N, M>();
  double S = abs_sum(g) + abs_sum(pg);
  for (std::size_t n = 0; n <= N; ++n)
    for (std::size_t m = 0; m < M; ++m) S += std::abs(P(n, m) * g[m]);
  return 4 * static_cast<double>(M + 2) * eps * S;
}

/// Checks the characterisation of Pi_N for one input g of length M.
template <std::size_t N, std::size_t M>
double check_projection(const std::array<real, M>& g) {
  const coeffs<N> pg = l2_project<N>(g);
  const double tol = projection_bound<N, M>(g, pg);
  std::array<real, M> r = g;  // residual g - Pi_N g (length M >= N+1)
  for (std::size_t n = 0; n <= N; ++n) r[n] -= pg[n];
  double worst = 0;
  for (std::size_t k = 0; k <= N; ++k) {
    coeffs<N> e{};
    e[k] = 1;
    const double ip = integral(product(r, e));
    STDG_CHECK(std::abs(ip) <= tol);
    worst = std::max(worst, std::abs(ip) / tol);
  }
  // Integral preservation (k = 0 above, stated separately).
  STDG_CHECK_CLOSE(integral(pg), integral(g), tol);
  // Idempotence: projecting the projection (padded to length M) returns it bitwise.
  std::array<real, M> padded{};
  for (std::size_t n = 0; n <= N; ++n) padded[n] = pg[n];
  STDG_CHECK(l2_project<N>(padded) == pg);
  STDG_CHECK(l2_project<N>(pg) == pg);
  return worst;
}

}  // namespace

STDG_TEST(identity_on_p_n) {
  std::mt19937_64 rng(71);
  for_each_test_degree([&]<std::size_t N>() {
    const auto p = random_coeffs<N + 1>(rng);
    STDG_CHECK(l2_project<N>(p) == p);
    // Shorter input: zero-padded copy.
    const auto q = random_coeffs<N>(rng);
    const auto pq = l2_project<N>(q);
    for (std::size_t n = 0; n < N; ++n) STDG_CHECK(pq[n] == q[n]);
    STDG_CHECK(pq[N] == 0.0);
    // Identity block of the matrix is exact.
    const auto& P = l2_projection_matrix<N, 2 * N + 1>();
    for (std::size_t n = 0; n <= N; ++n)
      for (std::size_t m = 0; m <= N; ++m) STDG_CHECK(P(n, m) == (n == m ? 1.0 : 0.0));
  });
}

STDG_TEST(residual_orthogonal_to_p_n_and_integral_preserved) {
  std::mt19937_64 rng(72);
  double worst = 0;
  for_each_test_degree([&]<std::size_t N>() {
    for (int rep = 0; rep < 10; ++rep) {
      worst = std::max(worst, check_projection<N, N + 2>(random_coeffs<N + 2>(rng)));
      worst = std::max(worst, check_projection<N, N + 3>(random_coeffs<N + 3>(rng)));
      // Product of two degree-N series: Pi_N (ab), the reduction the Legendre-test
      // lifting assumes (as opposed to product_truncated).
      const auto a = random_coeffs<N + 1>(rng);
      const auto b = random_coeffs<N + 1>(rng);
      worst = std::max(worst, check_projection<N, 2 * N + 1>(product(a, b)));
    }
  });
  std::printf("  max |int (g - Pi_N g) T_k| / bound = %.3g (N <= 16)\n", worst);
}

STDG_TEST(legendre_modes) {
  // Pi_N P_j = P_j for j <= N and 0 for N < j <= 2N.
  for_each_test_degree([&]<std::size_t N>() {
    constexpr std::size_t M = 2 * N + 1;
    for (std::size_t j = 0; j < M; ++j) {
      const auto pj = legendre_in_chebyshev<M>(j);
      const auto pr = l2_project<N>(pj);
      const double tol = projection_bound<N, M>(pj, pr);
      for (std::size_t n = 0; n <= N; ++n) STDG_CHECK_CLOSE(pr[n], j <= N ? pj[n] : 0.0, tol);
    }
  });
}

STDG_TEST(differs_from_truncation) {
  // g = T_{N+2}, N even: Chebyshev truncation is 0 (integral 0), while Pi_N g keeps the
  // integral 2 / (1 - (N+2)^2) != 0. Shows that product_truncated is not Pi_N.
  for_each_test_degree([&]<std::size_t N>() {
    if constexpr (N % 2 == 0) {
      std::array<real, N + 3> g{};
      g[N + 2] = 1;
      const auto pg = l2_project<N>(g);
      const double Nr = static_cast<double>(N + 2);
      const double ref = 2 / (1 - Nr * Nr);
      STDG_CHECK_CLOSE(integral(pg), ref, (projection_bound<N, N + 3>(g, pg)));
      STDG_CHECK(std::abs(integral(pg)) > 0.5 * std::abs(ref));
    }
  });
  // For a product: |int product_truncated(a, b) - int ab| is O(1), Pi_N is exact.
  if constexpr (!in_test_range<5>) return;
  std::mt19937_64 rng(73);
  constexpr std::size_t N = 5;
  const auto a = random_coeffs<N + 1>(rng);
  const auto b = random_coeffs<N + 1>(rng);
  const auto ab = product(a, b);
  const double Iex = integral(ab);
  const auto pab = l2_project<N>(ab);
  STDG_CHECK_CLOSE(integral(pab), Iex, (projection_bound<N, 2 * N + 1>(ab, pab)));
  std::printf("  N=5 random a,b: |int trunc(ab) - int ab| = %.3g, |int Pi_N(ab) - int ab| = %.3g\n",
              std::abs(integral(product_truncated<N>(a, b)) - Iex), std::abs(integral(l2_project<N>(ab)) - Iex));
}

STDG_TEST(l2_project_is_constexpr) {
  constexpr std::array<double, 5> g{0.0, 0.0, 0.0, 0.0, 1.0};  // T_4
  constexpr auto p = l2_project<2>(g);
  // T_4 = 8x^4 - 8x^2 + 1; Pi_2 x^4 = (6/7) x^2 - 3/35, so Pi_2 T_4 = (48/7 - 8) x^2 + 1 - 24/35
  // = -(8/7) x^2 + 11/35 = -(4/7) T_2 + (11/35 - 4/7) T_0 = -(4/7) T_2 - (9/35) T_0.
  static_assert(p[1] == 0.0);
  STDG_CHECK_CLOSE(p[0], -9.0 / 35.0, 4 * eps);
  STDG_CHECK_CLOSE(p[2], -4.0 / 7.0, 4 * eps);
}

int main() { return stdg::test::run_all(); }
