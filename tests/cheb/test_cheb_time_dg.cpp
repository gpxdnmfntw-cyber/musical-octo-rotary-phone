// Upwind time-DG operator L_tau = d/dtau + l^- ev_{-1}: inverse, Pade property and
// superconvergence order 2N+1 at slab ends (WP L0-A).
//
// For u' = lambda u on a slab of length dt mapped to tau in [-1, 1], the slab solution
// u in P_N solves (L_tau - (z/2) I) u = l^- y0 with z = lambda dt, and the slab-end value
// u(1) = R(z) y0 is the [N/N+1] Pade approximant of exp(z) (Lesaint & Raviart 1974); the
// Pade coefficients used below are those of E. Hairer & G. Wanner, "Solving Ordinary
// Differential Equations II", 2nd ed., Springer 1996, Sect. IV.3:
//   P(z) = sum_{k=0}^{K} (K+J-k)! K! / ((K+J)! k! (K-k)!) z^k,
//   Q(z) = sum_{k=0}^{J} (K+J-k)! J! / ((K+J)! k! (J-k)!) (-z)^k,  K = N, J = N+1,
// with exp(z) - P/Q = O(z^{K+J+1}) = O(z^{2N+2}), hence global order 2N+1.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>

#include "cheb_test_util.hpp"
#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/calculus.hpp"
#include "stdg/cheb/lifting.hpp"
#include "stdg/cheb/product.hpp"
#include "stdg/cheb/projection.hpp"
#include "test_util.hpp"

using namespace stdg::cheb;
using namespace stdg::cheb::testing;

namespace {

/// [K/J] Pade approximant of exp at z, in long double.
long double pade_exp(std::size_t K, std::size_t J, long double z) {
  auto fact = [](std::size_t n) {
    long double f = 1;
    for (std::size_t i = 2; i <= n; ++i) f *= static_cast<long double>(i);
    return f;
  };
  long double P = 0, Q = 0, zk = 1;
  for (std::size_t k = 0; k <= std::max(K, J); ++k) {
    const long double common = fact(K + J - k) / (fact(K + J) * fact(k));
    if (k <= K) P += common * fact(K) / fact(K - k) * zk;
    if (k <= J) Q += common * fact(J) / fact(J - k) * ((k % 2 == 0) ? zk : -zk);
    zk *= z;
  }
  return P / Q;
}

/// Solve M x = b (n x n, row-major) by Gaussian elimination with partial pivoting in long
/// double; also returns M^{-1} for the error bound.
template <std::size_t n>
void solve_ld(std::array<long double, n * n> M, std::array<long double, n>& x,
              std::array<long double, n * n>& Minv) {
  std::array<long double, n * n> X{};
  for (std::size_t i = 0; i < n; ++i) X[i * n + i] = 1;
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < n; ++i)
      if (std::fabs(M[i * n + k]) > std::fabs(M[p * n + k])) p = i;
    for (std::size_t j = 0; j < n; ++j) {
      std::swap(M[k * n + j], M[p * n + j]);
      std::swap(X[k * n + j], X[p * n + j]);
    }
    for (std::size_t i = k + 1; i < n; ++i) {
      const long double m = M[i * n + k] / M[k * n + k];
      for (std::size_t j = 0; j < n; ++j) {
        M[i * n + j] -= m * M[k * n + j];
        X[i * n + j] -= m * X[k * n + j];
      }
    }
  }
  for (std::size_t k = n; k-- > 0;)
    for (std::size_t j = 0; j < n; ++j) {
      long double s = X[k * n + j];
      for (std::size_t i = k + 1; i < n; ++i) s -= M[k * n + i] * X[i * n + j];
      X[k * n + j] = s / M[k * n + k];
    }
  Minv = X;
  const auto b = x;
  for (std::size_t i = 0; i < n; ++i) {
    long double s = 0;
    for (std::size_t j = 0; j < n; ++j) s += X[i * n + j] * b[j];
    x[i] = s;
  }
}

/// Slab-end amplification u(1) for y0 = 1 using the library operator L_tau and l^-,
/// together with a first-order bound on the error caused by the double-precision
/// rounding of L_tau and l^- (relative perturbations <= eps entrywise):
///   |du| <= eps |M^{-1}| (|M| |u| + |l^-|),  |d u(1)| <= sum_n |du_n|.
template <std::size_t N>
std::pair<long double, long double> slab_amplification(long double z) {
  constexpr std::size_t n1 = N + 1;
  const auto& L = time_dg_operator<N>();
  const auto& lm = lift_minus<N>();
  std::array<long double, n1 * n1> M{};
  std::array<long double, n1> u{};
  for (std::size_t i = 0; i < n1; ++i) {
    for (std::size_t j = 0; j < n1; ++j) M[i * n1 + j] = L(i, j);
    M[i * n1 + i] -= z / 2;
    u[i] = lm[i];
  }
  std::array<long double, n1 * n1> Minv{};
  solve_ld<n1>(M, u, Minv);
  long double end = 0;
  for (std::size_t i = 0; i < n1; ++i) end += u[i];
  long double bound = 0;
  for (std::size_t i = 0; i < n1; ++i) {
    long double ri = 0;
    for (std::size_t j = 0; j < n1; ++j) {
      long double mu = std::fabs(static_cast<long double>(lm[j]));
      for (std::size_t k = 0; k < n1; ++k) mu += std::fabs(M[j * n1 + k] * u[k]);
      ri += std::fabs(Minv[i * n1 + j]) * mu;
    }
    bound += ri;
  }
  return {end, bound * static_cast<long double>(eps)};
}

}  // namespace

STDG_TEST(time_dg_operator_definition) {
  // L u == u' + l^- u(-1) for random u (componentwise, same arithmetic up to ordering).
  std::mt19937_64 rng(31);
  for_each_test_degree([&]<std::size_t N>() {
    const auto& L = time_dg_operator<N>();
    const auto& lm = lift_minus<N>();
    for (int rep = 0; rep < 10; ++rep) {
      const auto u = random_coeffs<N + 1>(rng);
      const auto Lu = matvec(L, u);
      const auto du = derivative(u);
      const double um = trace_minus(u);
      for (std::size_t n = 0; n <= N; ++n) {
        double S = std::abs(lm[n]) * abs_sum(u);
        for (std::size_t k = 0; k <= N; ++k) S += 2 * static_cast<double>(k) * std::abs(u[k]);
        STDG_CHECK_CLOSE(Lu[n], du[n] + lm[n] * um, 4 * static_cast<double>(N + 2) * eps * S);
      }
    }
  });
}

STDG_TEST(time_dg_inverse_is_inverse) {
  // Componentwise residual bound for a matrix inverse computed in higher precision and
  // rounded once: |L X - I| <= gamma_{N+2} |L| |X| with gamma_n ~ n eps (rounding of X
  // plus accumulation of the product), Higham (2002), Sect. 3.5 / 14.1.
  double worst = 0;
  double cond_max = 0;
  for_each_test_degree([&]<std::size_t N>() {
    const auto& L = time_dg_operator<N>();
    const auto& X = time_dg_inverse<N>();
    double nL = 0, nX = 0;
    for (std::size_t i = 0; i <= N; ++i) {
      double rl = 0, rx = 0;
      for (std::size_t j = 0; j <= N; ++j) {
        rl += std::abs(L(i, j));
        rx += std::abs(X(i, j));
      }
      nL = std::max(nL, rl);
      nX = std::max(nX, rx);
    }
    cond_max = std::max(cond_max, nL * nX);
    for (int order = 0; order < 2; ++order)
      for (std::size_t i = 0; i <= N; ++i)
        for (std::size_t j = 0; j <= N; ++j) {
          double s = 0, S = 0;
          for (std::size_t k = 0; k <= N; ++k) {
            const double t = order == 0 ? L(i, k) * X(k, j) : X(i, k) * L(k, j);
            s += t;
            S += std::abs(t);
          }
          const double err = std::abs(s - (i == j ? 1.0 : 0.0));
          STDG_CHECK(err <= 2 * static_cast<double>(N + 2) * eps * S);
          worst = std::max(worst, err / (eps * S));
        }
  });
  std::printf("  L X - I, X L - I: max |err| / (eps (|L||X|)_ij) = %.2f; max kappa_inf(L) (N<=16) = %.3g\n",
              worst, cond_max);
}

STDG_TEST(time_dg_reproduces_constants) {
  // u' = 0 with inflow 1: u = L^{-1} l^- must be the constant 1.
  for_each_test_degree([]<std::size_t N>() {
    const auto u = matvec(time_dg_inverse<N>(), lift_minus<N>());
    const auto& X = time_dg_inverse<N>();
    const auto& lm = lift_minus<N>();
    for (std::size_t n = 0; n <= N; ++n) {
      double S = 0;
      for (std::size_t k = 0; k <= N; ++k) S += std::abs(X(n, k) * lm[k]);
      STDG_CHECK_CLOSE(u[n], n == 0 ? 1.0 : 0.0, 2 * static_cast<double>(N + 2) * eps * S);
    }
  });
}

namespace {

/// Slab solve u = L_tau^{-1} (g + l^- u_prev) with the library tables, and the rounding
/// bound for the coefficients: rhs_k = g_k + l^-_k u_prev carries <= eps |rhs_k|, the
/// once-rounded inverse X differs from L_tau^{-1} by <= eps |X| entrywise, and the
/// product accumulates N+1 terms, so |du_n| <= (N+3) eps sum_k |X_nk| (|g_k| + |l^-_k u_prev|)
/// (Higham 2002, Sect. 3.5); the bound returned is 2 x that per coefficient.
template <std::size_t N>
std::pair<coeffs<N>, coeffs<N>> slab_solve(const coeffs<N>& g, double u_prev) {
  const auto& X = time_dg_inverse<N>();
  const auto& lm = lift_minus<N>();
  coeffs<N> rhs{}, b{};
  for (std::size_t k = 0; k <= N; ++k) rhs[k] = g[k] + lm[k] * u_prev;
  const auto u = matvec(X, rhs);
  for (std::size_t n = 0; n <= N; ++n) {
    double S = 0;
    for (std::size_t k = 0; k <= N; ++k) S += std::abs(X(n, k)) * (std::abs(g[k]) + std::abs(lm[k] * u_prev));
    b[n] = 2 * static_cast<double>(N + 3) * eps * S;
  }
  return {u, b};
}

}  // namespace

STDG_TEST(slab_solve_conserves_integral_of_rhs) {
  // For any g in P_N: u(1) = u_prev + int g (integrate u' + l^-(u(-1) - u_prev) = g and use
  // int l^- = 1). Bound: sum of the coefficient bounds (trace_plus is a plain sum) plus
  // the accumulation in trace_plus and integral.
  std::mt19937_64 rng(33);
  double worst = 0;
  for_each_test_degree([&]<std::size_t N>() {
    for (int rep = 0; rep < 20; ++rep) {
      const auto g = random_coeffs<N + 1>(rng);
      const double u_prev = random_coeffs<1>(rng)[0] * 4;
      const auto [u, b] = slab_solve<N>(g, u_prev);
      const double tol = abs_sum(b) + 2 * static_cast<double>(N + 2) * eps *
                                          (abs_sum(u) + std::abs(u_prev) + 2 * abs_sum(g));
      const double err = std::abs(trace_plus(u) - (u_prev + integral(g)));
      STDG_CHECK(err <= tol);
      worst = std::max(worst, err / tol);
    }
  });
  std::printf("  |u(1) - u_prev - int g|, g in P_N random: max err / bound = %.3g (N <= 16)\n", worst);
}

STDG_TEST(slab_solve_with_projected_rhs_conserves_integral_of_f) {
  // f of degree 2N (a product of two degree-N series), g = Pi_N f: u(1) = u_prev + int f.
  // With truncation instead of Pi_N the identity fails (printed, not asserted).
  std::mt19937_64 rng(34);
  double worst_trunc = 0;
  for_each_test_degree([&]<std::size_t N>() {
    for (int rep = 0; rep < 10; ++rep) {
      const auto a = random_coeffs<N + 1>(rng);
      const auto c = random_coeffs<N + 1>(rng);
      const auto f = product(a, c);
      const double u_prev = 0.5;
      const auto g = l2_project<N>(f);
      const auto [u, b] = slab_solve<N>(g, u_prev);
      // Bound for g = Pi_N f as in test_cheb_projection.cpp, plus the slab-solve bound.
      const auto& P = l2_projection_matrix<N, 2 * N + 1>();
      double Sg = abs_sum(f);
      for (std::size_t n = 0; n <= N; ++n)
        for (std::size_t m = 0; m <= 2 * N; ++m) Sg += std::abs(P(n, m) * f[m]);
      const double tol = abs_sum(b) + 4 * static_cast<double>(2 * N + 3) * eps *
                                          (Sg + abs_sum(u) + std::abs(u_prev) + 2 * abs_sum(g));
      STDG_CHECK_CLOSE(trace_plus(u), u_prev + integral(f), tol);
      const auto [ut, bt] = slab_solve<N>(product_truncated<N>(a, c), u_prev);
      worst_trunc = std::max(worst_trunc, std::abs(trace_plus(ut) - u_prev - integral(f)));
    }
  });
  std::printf("  rhs = truncation of f instead of Pi_N f: max |u(1) - u_prev - int f| = %.3g\n", worst_trunc);
}

STDG_TEST(slab_solve_exact_for_rhs_of_degree_below_N) {
  // deg f <= N-1: the exact solution u = u_prev + int_{-1}^{tau} f lies in P_N and
  // satisfies the slab equation (u(-1) = u_prev), so the slab solve reproduces it.
  // Reference: antiderivative (independent recurrence) in double, whose own rounding is
  // bounded by 4 (N+2) eps (||f||_1 + |u_prev|) per coefficient.
  std::mt19937_64 rng(35);
  double worst = 0;
  for_each_test_degree([&]<std::size_t N>() {
    for (int rep = 0; rep < 20; ++rep) {
      const auto f = random_coeffs<N>(rng);  // degree N-1
      coeffs<N> g{};
      for (std::size_t n = 0; n < N; ++n) g[n] = f[n];
      const double u_prev = random_coeffs<1>(rng)[0] * 4;
      const auto [u, b] = slab_solve<N>(g, u_prev);
      auto ref = antiderivative(f);  // length N+1, F(-1) = 0
      ref[0] += u_prev;
      const double ref_tol = 4 * static_cast<double>(N + 2) * eps * (abs_sum(f) + std::abs(u_prev));
      for (std::size_t n = 0; n <= N; ++n) {
        const double err = std::abs(u[n] - ref[n]);
        STDG_CHECK(err <= b[n] + ref_tol);
        worst = std::max(worst, err / (b[n] + ref_tol));
      }
    }
  });
  std::printf("  slab solve vs u_prev + antiderivative(f), deg f <= N-1: max err / bound = %.3g\n", worst);
}

STDG_TEST(slab_end_value_is_subdiagonal_pade) {
  constexpr std::array<long double, 10> zs{-200.0L, -20.0L, -3.0L, -1.0L, -0.1L,
                                           0.01L,   0.5L,   1.0L,  3.0L,  8.0L};
  double worst = 0, worst_rel = 0;
  for_each_test_degree([&]<std::size_t N>() {
    for (long double z : zs) {
      const auto [R, bound] = slab_amplification<N>(z);
      const long double ref = pade_exp(N, N + 1, z);
      const long double err = std::fabs(R - ref);
      // bound: first-order propagation of the double rounding of L_tau and l^-; factor 2
      // covers second-order terms and the long double solve.
      STDG_CHECK(err <= 2 * bound);
      worst = std::max(worst, static_cast<double>(err / bound));
      worst_rel = std::max(worst_rel, static_cast<double>(err / std::max(std::fabs(ref), 1.0L)));
    }
  });
  std::printf("  |u(1) - R_{N,N+1}(z)|: max / (conditioning bound) = %.3g, max / max(|R|,1) = %.3g\n",
              worst, worst_rel);
  // L-stability sanity check: R(z) -> 0 as z -> -inf (deg P < deg Q).
  if constexpr (!in_test_range<3>) return;
  const auto [R1, b1] = slab_amplification<3>(-1.0e6L);
  STDG_CHECK(std::fabs(R1) < 1e-5L);
  (void)b1;
}

STDG_TEST(slab_end_order_2N_plus_1) {
  // y' = y on [0, T], y(0) = 1, with m equal slabs: the global error at T is
  // ~ T C_N h^{2N+1}. Observed orders between successive halvings must approach 2N+1.
  // Admissible step sizes: relative error > K * (m * per-slab rounding bound) with K = 100,
  // where the bound (slab_amplification) is a worst-case first-order bound for the
  // rounding of L_tau and l^- to double, the only error source besides the scheme error.
  // A relative perturbation <= 1/K of each error perturbs the observed order by at most
  // 2 / (K ln 2) < 0.03. The finest admissible pair must give an order within 0.25 of
  // 2N+1 (the relative correction to the leading error term is O(h / (2N+2))).
  // In double precision this resolves N <= 4 (for N >= 5 the scheme error reaches the
  // admissible floor before the asymptotic regime is entered); for all N <= 16 the slab amplification is verified to be exactly the
  // [N/N+1] Pade approximant above, which implies order 2N+1.
  for_each_test_degree<1, 4>([]<std::size_t N>() {
    const long double T = 8.0L;
    double prev_err = -1, order = 0;
    int pairs = 0;
    std::printf("  N=%zu:", N);
    for (int m = 1; m <= 4096; m *= 2) {
      const long double h = T / static_cast<long double>(m);
      const auto [R, b] = slab_amplification<N>(h);  // lambda = 1, z = h
      long double y = 1;
      for (int s = 0; s < m; ++s) y *= R;
      const double err = static_cast<double>(std::fabs(y - std::exp(T)) / std::exp(T));
      const double floor = static_cast<double>(m) * static_cast<double>(b / R);
      if (err < 100 * floor) break;
      if (prev_err > 0) {
        order = std::log2(prev_err / err);
        ++pairs;
        std::printf(" h=%.4g err=%.3e p=%.3f;", static_cast<double>(h), err, order);
      }
      prev_err = err;
    }
    std::printf("\n");
    STDG_CHECK(pairs >= 3);
    STDG_CHECK(std::abs(order - static_cast<double>(2 * N + 1)) < 0.25);
  });
}

int main() { return stdg::test::run_all(); }
