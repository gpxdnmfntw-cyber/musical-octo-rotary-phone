// Runtime-degree Chebyshev kernels (issue #32): span-based eval, cgl_nodes, DCT-I,
// derivative and antiderivative. Checked against exact references (T_n' = n U_{n-1},
// int T_n, long double recurrences) and against the compile-time wrappers, which share
// the implementation (bitwise equal for eval / derivative / antiderivative / nodes).
//
// Tolerances follow the policy of cheb_test_util.hpp: c * n * eps * (sum of |terms|).
#include <array>
#include <cmath>
#include <random>
#include <vector>

#include "cheb_test_util.hpp"
#include "stdg/cheb/cheb.hpp"
#include "test_util.hpp"

using namespace stdg::cheb;
using namespace stdg::cheb::testing;
using stdg::real;
namespace cheb = stdg::cheb;

STDG_TEST(runtime_eval_matches_array_and_reference) {
  std::mt19937_64 rng(7);
  for_each_test_degree<1, 16>([&]<std::size_t N>() {
    const auto c = random_coeffs<N + 1>(rng);
    const std::span<const real> sc(c);
    const double S = abs_sum(c);
    for (double x : test_points) {
      STDG_CHECK(eval(sc, x) == eval(c, x));  // same kernel: bitwise
      long double ref = 0;
      for (std::size_t n = 0; n <= N; ++n) ref += c[n] * cheb_T(n, x);
      STDG_CHECK_CLOSE(eval(sc, x), static_cast<double>(ref), 8.0 * (N + 2) * eps * (1 + S));
    }
  });
  STDG_CHECK(eval(std::span<const real>{}, 0.3) == 0.0);
  const std::array<real, 1> k{2.5};
  STDG_CHECK(eval(std::span<const real>(k), -0.7) == 2.5);
}

STDG_TEST(runtime_nodes_match_templates_and_are_antisymmetric) {
  for_each_test_degree<1, 16>([]<std::size_t N>() {
    std::vector<real> x(N + 1);
    cgl_nodes(N, x);
    const auto& xt = cgl_nodes<N>();
    for (std::size_t k = 0; k <= N; ++k) {
      STDG_CHECK(x[k] == xt[k]);
      STDG_CHECK(x[N - k] == -x[k]);
    }
    STDG_CHECK(x[0] == 1.0 && x[N] == -1.0);
  });
  std::vector<real> big(513);
  cgl_nodes(512, big);
  STDG_CHECK(big[256] == 0.0);
}

STDG_TEST(runtime_dct_roundtrip_and_exactness) {
  std::mt19937_64 rng(11);
  for_each_test_degree<1, 16>([&]<std::size_t N>() {
    const auto c = random_coeffs<N + 1>(rng);
    const double S = abs_sum(c);
    std::vector<real> x(N + 1), f(N + 1), c2(N + 1);
    cgl_nodes(N, x);
    for (std::size_t k = 0; k <= N; ++k) f[k] = eval(std::span<const real>(c), x[k]);
    values_to_coeffs(f, c2);  // exact for degree <= N polynomials
    for (std::size_t n = 0; n <= N; ++n)
      STDG_CHECK_CLOSE(c2[n], c[n], 8.0 * (N + 2) * eps * (1 + S));
    const auto ct = values_to_coeffs<N>(std::array<real, N + 1>(
        [&] { std::array<real, N + 1> a{}; for (std::size_t k = 0; k <= N; ++k) a[k] = f[k]; return a; }()));
    for (std::size_t n = 0; n <= N; ++n)
      STDG_CHECK_CLOSE(c2[n], ct[n], 8.0 * (N + 2) * eps * (1 + S));
  });
  // a larger degree, smooth function: spectral accuracy
  const std::size_t N = 64;
  std::vector<real> x(N + 1), f(N + 1), c(N + 1);
  cgl_nodes(N, x);
  for (std::size_t k = 0; k <= N; ++k) f[k] = std::exp(x[k]) * std::cos(3 * x[k]);
  values_to_coeffs(f, c);
  for (double p : test_points) STDG_CHECK_CLOSE(eval(c, p), std::exp(p) * std::cos(3 * p), 1e-14);
}

STDG_TEST(runtime_derivative_is_exact_on_basis_and_matches_array) {
  std::mt19937_64 rng(13);
  for_each_test_degree<1, 16>([&]<std::size_t N>() {
    // T_N' = N U_{N-1}
    std::vector<real> e(N + 1, 0.0), d(N + 1);
    e[N] = 1;
    derivative(e, d);
    STDG_CHECK(d[N] == 0.0);
    for (double x : test_points)
      STDG_CHECK_CLOSE(eval(d, x), static_cast<double>(N) * static_cast<double>(cheb_U(N - 1, x)),
                       16.0 * N * N * eps);
    const auto c = random_coeffs<N + 1>(rng);
    std::array<real, N + 1> da{};
    derivative(std::span<const real>(c), std::span<real>(da));
    const auto dt = cheb::derivative(c);
    for (std::size_t n = 0; n <= N; ++n) STDG_CHECK(da[n] == dt[n]);
  });
}

STDG_TEST(runtime_antiderivative_inverts_derivative) {
  std::mt19937_64 rng(17);
  for_each_test_degree<1, 16>([&]<std::size_t N>() {
    const auto c = random_coeffs<N + 1>(rng);
    std::vector<real> F(N + 2), dF(N + 2);
    antiderivative(std::span<const real>(c), F);
    STDG_CHECK_CLOSE(eval(F, -1.0), 0.0, 8.0 * N * eps * (1 + abs_sum(c)));
    derivative(F, dF);
    STDG_CHECK(dF[N + 1] == 0.0);
    for (std::size_t n = 0; n <= N; ++n)
      STDG_CHECK_CLOSE(dF[n], c[n], 16.0 * N * N * eps * (1 + abs_sum(c)));
    // F(1) = int_{-1}^1 f
    STDG_CHECK_CLOSE(eval(F, 1.0), integral(c), 16.0 * N * eps * (1 + abs_sum(c)));
    const auto Ft = cheb::antiderivative(c);
    for (std::size_t n = 0; n <= N + 1; ++n) STDG_CHECK(F[n] == Ft[n]);
  });
}

STDG_TEST(runtime_cgl_integral_weights) {
  for (std::size_t N = 1; N <= 40; ++N) {
    std::vector<real> w(N + 1), xi(N + 1);
    cgl_integral_weights(N, w);
    cgl_nodes(N, xi);
    real sum = 0;
    for (real v : w) sum += v;
    STDG_CHECK_CLOSE(sum, 2.0, 4.0 * static_cast<real>(N + 1) * eps);
    for (std::size_t j = 0; j <= N; ++j) {
      STDG_CHECK(w[j] > 0);
      STDG_CHECK_CLOSE(w[j], w[N - j], 4.0 * static_cast<real>(N + 1) * eps);
    }
    // exact on T_k, k <= N: sum_j w_j T_k(xi_j) = int T_k = 2/(1-k^2) (k even), 0 (k odd)
    for (std::size_t k = 0; k <= N; ++k) {
      std::vector<real> e(k + 1, 0.0);
      e[k] = 1;
      real q = 0;
      for (std::size_t j = 0; j <= N; ++j) q += w[j] * eval(e, xi[j]);
      const real kr = static_cast<real>(k);
      const real ex = (k % 2 == 1) ? 0.0 : 2.0 / (1.0 - kr * kr);
      STDG_CHECK_CLOSE(q, ex, 8.0 * static_cast<real>(N + 1) * eps);
    }
  }
  std::vector<real> bad(3);
  bool thrown = false;
  try { cgl_integral_weights(3, bad); } catch (const stdg::contract_violation&) { thrown = true; }
  STDG_CHECK(thrown);
}

STDG_TEST(runtime_size_preconditions) {
  std::vector<real> a(4), b(3), n(5);
  bool t1 = false, t2 = false, t3 = false, t4 = false;
  try { derivative(a, b); } catch (const stdg::contract_violation&) { t1 = true; }
  try { antiderivative(a, n.size() == 5 ? std::span<real>(b) : std::span<real>(a)); } catch (const stdg::contract_violation&) { t2 = true; }
  try { cgl_nodes(4, std::span<real>(a)); } catch (const stdg::contract_violation&) { t3 = true; }
  try { values_to_coeffs(a, b); } catch (const stdg::contract_violation&) { t4 = true; }
  STDG_CHECK(t1 && t2 && t3 && t4);
}

int main() { return stdg::test::run_all(); }
