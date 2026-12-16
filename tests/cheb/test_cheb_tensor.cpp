// Tensor-product application of 1D operators along an axis (WP L0-A).
#include <array>
#include <cmath>
#include <cstddef>
#include <random>

#include "cheb_test_util.hpp"
#include "stdg/cheb/calculus.hpp"
#include "stdg/cheb/matrix.hpp"
#include "stdg/cheb/product.hpp"
#include "stdg/cheb/tensor.hpp"
#include "test_util.hpp"

using namespace stdg::cheb;
using namespace stdg::cheb::testing;

namespace {

template <std::size_t R, std::size_t C>
matrix<R, C> random_matrix(std::mt19937_64& rng) {
  matrix<R, C> A{};
  A.a = random_coeffs<R * C>(rng);
  return A;
}

}  // namespace

STDG_TEST(one_dimensional_is_matvec) {
  std::mt19937_64 rng(51);
  const auto A = random_matrix<6, 4>(rng);
  const auto v = random_coeffs<4>(rng);
  const auto r = apply_axis<0, 4>(A, v);
  STDG_CHECK(r == matvec(A, v));
}

STDG_TEST(three_dimensional_against_index_loops) {
  // Extents (n0, n1, n2) = (3, 4, 5), layout c[(k * n1 + j) * n0 + i]; rectangular
  // operators change the extent of the axis they act on. Reference: explicit loops with
  // the same summation order, so results must agree bitwise.
  std::mt19937_64 rng(52);
  constexpr std::size_t n0 = 3, n1 = 4, n2 = 5;
  const auto c = random_coeffs<n0 * n1 * n2>(rng);
  auto at = [&](std::size_t i, std::size_t j, std::size_t k) { return c[(k * n1 + j) * n0 + i]; };

  const auto A0 = random_matrix<2, n0>(rng);
  const auto r0 = apply_axis<0, n0, n1, n2>(A0, c);
  static_assert(r0.size() == 2 * n1 * n2);
  for (std::size_t k = 0; k < n2; ++k)
    for (std::size_t j = 0; j < n1; ++j)
      for (std::size_t r = 0; r < 2; ++r) {
        double s = 0;
        for (std::size_t i = 0; i < n0; ++i) s += A0(r, i) * at(i, j, k);
        STDG_CHECK(r0[(k * n1 + j) * 2 + r] == s);
      }

  const auto A1 = random_matrix<6, n1>(rng);
  const auto r1 = apply_axis<1, n0, n1, n2>(A1, c);
  static_assert(r1.size() == n0 * 6 * n2);
  for (std::size_t k = 0; k < n2; ++k)
    for (std::size_t r = 0; r < 6; ++r)
      for (std::size_t i = 0; i < n0; ++i) {
        double s = 0;
        for (std::size_t j = 0; j < n1; ++j) s += A1(r, j) * at(i, j, k);
        STDG_CHECK(r1[(k * 6 + r) * n0 + i] == s);
      }

  const auto A2 = random_matrix<n2, n2>(rng);
  const auto r2 = apply_axis<2, n0, n1, n2>(A2, c);
  for (std::size_t r = 0; r < n2; ++r)
    for (std::size_t j = 0; j < n1; ++j)
      for (std::size_t i = 0; i < n0; ++i) {
        double s = 0;
        for (std::size_t k = 0; k < n2; ++k) s += A2(r, k) * at(i, j, k);
        STDG_CHECK(r2[(r * n1 + j) * n0 + i] == s);
      }
}

STDG_TEST(separable_derivative_and_mul_xi_2d) {
  // For c = a (x) b (c[j * n0 + i] = a_i b_j): D along axis 1 gives a (x) Db, and
  // multiplication by xi along axis 0 gives (xi a) (x) b; both exact (one product each).
  std::mt19937_64 rng(53);
  constexpr std::size_t N = 5;
  const auto a = random_coeffs<N + 1>(rng);
  const auto b = random_coeffs<N + 1>(rng);
  std::array<double, (N + 1) * (N + 1)> c{};
  for (std::size_t j = 0; j <= N; ++j)
    for (std::size_t i = 0; i <= N; ++i) c[j * (N + 1) + i] = a[i] * b[j];

  const auto dy = apply_axis<1, N + 1, N + 1>(derivative_matrix<N>(), c);
  const auto db = derivative(b);
  for (std::size_t j = 0; j <= N; ++j)
    for (std::size_t i = 0; i <= N; ++i) {
      // Exact derivative coefficients are integer combinations; tolerance is the
      // accumulation bound over at most N+1 terms of size 2N|a_i b_k|.
      double S = 0;
      for (std::size_t k = 0; k <= N; ++k) S += 2 * static_cast<double>(k) * std::abs(a[i] * b[k]);
      STDG_CHECK_CLOSE(dy[j * (N + 1) + i], a[i] * db[j], 2 * static_cast<double>(N + 2) * eps * S);
    }

  const auto xa = apply_axis<0, N + 1, N + 1>(mul_xi_matrix<N>(), c);
  static_assert(xa.size() == (N + 2) * (N + 1));
  const auto ma = mul_xi(a);
  for (std::size_t j = 0; j <= N; ++j)
    for (std::size_t i = 0; i <= N + 1; ++i)
      STDG_CHECK_CLOSE(xa[j * (N + 2) + i], ma[i] * b[j],
                       4 * eps * (std::abs(ma[i]) + abs_sum(a)) * std::abs(b[j]));
}

STDG_TEST(apply_axis_is_constexpr) {
  constexpr matrix<2, 2> S{{0.0, 1.0, 1.0, 0.0}};  // swap
  constexpr std::array<double, 4> c{1.0, 2.0, 3.0, 4.0};  // extents (2, 2)
  constexpr auto s0 = apply_axis<0, 2, 2>(S, c);
  constexpr auto s1 = apply_axis<1, 2, 2>(S, c);
  static_assert(s0 == std::array<double, 4>{2.0, 1.0, 4.0, 3.0});
  static_assert(s1 == std::array<double, 4>{3.0, 4.0, 1.0, 2.0});
  STDG_CHECK(true);
}

int main() { return stdg::test::run_all(); }
