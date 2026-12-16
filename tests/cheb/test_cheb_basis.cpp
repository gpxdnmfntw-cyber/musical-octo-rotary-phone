// CGL nodes, DCT-I transforms, Clenshaw evaluation and traces (WP L0-A).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <type_traits>

#include "cheb_test_util.hpp"
#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/tensor.hpp"
#include "test_util.hpp"

using namespace stdg::cheb;
using namespace stdg::cheb::testing;

STDG_TEST(cgl_nodes_exact_symmetry_and_accuracy) {
  for_each_test_degree([]<std::size_t N>() {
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
  for_each_test_degree([&]<std::size_t N>() {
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
  for_each_test_degree([&]<std::size_t N>() {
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
  for_each_test_degree([&]<std::size_t N>() {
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
  for_each_test_degree([&]<std::size_t N>() {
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

STDG_TEST(trace_functional_rejects_invalid_sign) {
  for_each_test_degree([]<std::size_t N>() {
    STDG_CHECK(trace_functional<N>(endpoint::plus) == trace_functional<N>(+1));
    STDG_CHECK(trace_functional<N>(endpoint::minus) == trace_functional<N>(-1));
  });
  for (int bad : {0, 2, -2}) {
    bool thrown = false;
    try {
      (void)trace_functional<4>(bad);
    } catch (const stdg::contract_violation&) {
      thrown = true;
    }
    STDG_CHECK(thrown);
  }
}

namespace {

/// Bounds for the basis recurrences at |x| <= 1 (rounding errors propagate through the
/// recurrence with amplification |U_m(x)| <= m+1; see the Clenshaw test):
///   |fl(T_n) - T_n|   <= 2 (n+1)^2 eps    (local errors <= 3 eps, |T_k| <= 1),
///   |fl(T_n') - T_n'| <= (n+1)^4 eps      (local errors <= (3k^2 + 2) eps plus 2|dT_k|,
///                                          |T_k'| <= k^2, summed with weight n-k).
double tol_T(std::size_t n) {
  const double r = static_cast<double>(n + 1);
  return 2 * r * r * eps;
}
double tol_dT(std::size_t n) {
  const double r = static_cast<double>(n + 1);
  return r * r * r * r * eps;
}

}  // namespace

STDG_TEST(basis_values_and_derivative_rows) {
  std::mt19937_64 rng(8);
  double worst_t = 0, worst_d = 0;
  for_each_test_degree([&]<std::size_t N>() {
    for (double x : test_points) {
      const auto t = basis_values<N>(x);
      const auto d = basis_derivative_values<N>(x);
      const auto row = basis_row<N>(x);
      const auto drow = basis_derivative_row<N>(x);
      for (std::size_t n = 0; n <= N; ++n) {
        const long double rt = cheb_T(n, x);
        const long double rd = n == 0 ? 0.0L : static_cast<long double>(n) * cheb_U(n - 1, x);  // T_n' = n U_{n-1}
        STDG_CHECK_CLOSE(t[n], static_cast<double>(rt), tol_T(n));
        STDG_CHECK_CLOSE(d[n], static_cast<double>(rd), tol_dT(n));
        STDG_CHECK(row(0, n) == t[n]);
        STDG_CHECK(drow(0, n) == d[n]);
        worst_t = std::max(worst_t, std::abs(t[n] - static_cast<double>(rt)) / tol_T(n));
        worst_d = std::max(worst_d, std::abs(d[n] - static_cast<double>(rd)) / tol_dT(n));
        if (x == 1.0 || x == -1.0) {  // exact integers at the end points
          const double sgn = (x < 0 && n % 2 == 1) ? -1.0 : 1.0;
          STDG_CHECK(t[n] == sgn);
          const double dsgn = (x < 0 && n % 2 == 0) ? -1.0 : 1.0;  // T_n'(+-1) = (+-1)^{n+1} n^2
          STDG_CHECK(d[n] == dsgn * static_cast<double>(n * n));
        }
      }
      // Point evaluation as a functional: row . c = sum c_n T_n(x).
      for (int rep = 0; rep < 5; ++rep) {
        const auto c = random_coeffs<N + 1>(rng);
        long double ref = 0;
        double tol = 0;
        for (std::size_t n = 0; n <= N; ++n) {
          ref += c[n] * cheb_T(n, x);
          tol += std::abs(c[n]) * (tol_T(n) + static_cast<double>(N + 1) * eps);
        }
        STDG_CHECK_CLOSE(matvec(row, c)[0], static_cast<double>(ref), tol);
      }
    }
  });
  std::printf("  basis rows (N<=16): max err / bound: T_n %.3f, T_n' %.3f\n", worst_t, worst_d);
}

STDG_TEST(patch_point_evaluation_2d) {
  // f(x, y) = sum_ij c_ij T_i(x) T_j(y), c with extents (N+1, M+1): contracting axis 0 with
  // basis_row<N>(x) and then axis 1 with basis_row<M>(y) evaluates f; derivative rows give
  // the partial derivatives. Reference: long double sums of recurrence values.
  std::mt19937_64 rng(9);
  auto run = [&]<std::size_t N, std::size_t M>() {
    using T = tensor<N + 1, M + 1>;
    for (int rep = 0; rep < 5; ++rep) {
      const T c{random_coeffs<T::size>(rng)};
      double S = 0;
      for (double v : c.data) S += std::abs(v);
      for (double x : test_points)
        for (double y : {-1.0, -0.4142, 0.3, 0.9}) {
          const auto f = apply_axis<1>(basis_row<M>(y), apply_axis<0>(basis_row<N>(x), c));
          const auto fx = apply_axis<1>(basis_row<M>(y), apply_axis<0>(basis_derivative_row<N>(x), c));
          const auto fy = apply_axis<1>(basis_derivative_row<M>(y), apply_axis<0>(basis_row<N>(x), c));
          static_assert(std::is_same_v<std::remove_cvref_t<decltype(f)>, tensor<1, 1>>);
          long double rf = 0, rfx = 0, rfy = 0;
          for (std::size_t j = 0; j <= M; ++j)
            for (std::size_t i = 0; i <= N; ++i) {
              const long double ti = cheb_T(i, x), tj = cheb_T(j, y);
              const long double di = i == 0 ? 0.0L : static_cast<long double>(i) * cheb_U(i - 1, x);
              const long double dj = j == 0 ? 0.0L : static_cast<long double>(j) * cheb_U(j - 1, y);
              rf += c(i, j) * ti * tj;
              rfx += c(i, j) * di * tj;
              rfy += c(i, j) * ti * dj;
            }
          // Per term: error of the basis values plus the two accumulations.
          const double acc = static_cast<double>(N + M + 2) * eps;
          const double Nn = static_cast<double>(N * N), Mm = static_cast<double>(M * M);
          STDG_CHECK_CLOSE(f[0], static_cast<double>(rf), S * (tol_T(N) + tol_T(M) + acc));
          STDG_CHECK_CLOSE(fx[0], static_cast<double>(rfx), S * (tol_dT(N) + Nn * (tol_T(M) + acc)));
          STDG_CHECK_CLOSE(fy[0], static_cast<double>(rfy), S * (tol_dT(M) + Mm * (tol_T(N) + acc)));
        }
    }
  };
  if constexpr (in_test_range<1>) run.template operator()<1, 1>();
  if constexpr (in_test_range<7>) run.template operator()<5, 7>();
  if constexpr (in_test_range<16>) run.template operator()<16, 3>();
  if constexpr (in_test_range<16>) run.template operator()<16, 16>();
}

int main() { return stdg::test::run_all(); }
