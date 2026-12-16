// Galerkin operators, DG(N) amplification = Pade, step-guard constants, eigenvalues, Bernstein
// bounds (T4 5.2, 5.3, 5.6). WP L2b-PK (#57).
#include <cmath>
#include <complex>
#include <limits>
#include <random>

#include "reference.hpp"
#include "stdg/kinetics/slab.hpp"
#include "stdg/kinetics/step_guard.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::kinetics;

namespace {

ref::ld chebT(std::size_t k, ref::ld x) { return std::cos(static_cast<ref::ld>(k) * std::acos(x)); }
ref::ld chebTd(std::size_t k, ref::ld x) {  // T_k'(x) = k U_{k-1}(x)
  const ref::ld th = std::acos(x);
  return static_cast<ref::ld>(k) * std::sin(static_cast<ref::ld>(k) * th) / std::sin(th);
}

template <std::size_t N>
void check_ops() {
  const auto& o = GalerkinOps<N>::get();
  ref::Vec x, w;
  ref::gauss_legendre(40, x, w);
  real err = 0;
  for (std::size_t i = 0; i <= N; ++i) {
    for (std::size_t k = 0; k <= 2 * N; ++k) {
      ref::ld m = 0;
      for (std::size_t q = 0; q < x.size(); ++q) m += w[q] * chebT(i, x[q]) * chebT(k, x[q]);
      err = std::max(err, static_cast<real>(std::abs(m - o.m(i, k))));
      if (k <= N) {
        ref::ld a = 0;
        for (std::size_t q = 0; q < x.size(); ++q) a += w[q] * chebT(i, x[q]) * chebTd(k, x[q]);
        a += (i % 2 ? -1 : 1) * (k % 2 ? -1 : 1);
        err = std::max(err, static_cast<real>(std::abs(a - o.k(i, k))));
        for (std::size_t p = 0; p <= 2 * N; ++p) {
          ref::ld t = 0;
          for (std::size_t q = 0; q < x.size(); ++q) t += w[q] * chebT(i, x[q]) * chebT(k, x[q]) * chebT(p, x[q]);
          err = std::max(err, static_cast<real>(std::abs(t - o.t3(i, k, p))));
        }
      }
    }
  }
  STDG_CHECK(err < 1e-13);
}

template <std::size_t N>
real dg_amplification(real z) {
  const auto c = detail::dg_scalar_solution<N>(z);
  long double s = 0;
  for (const auto v : c) s += v;  // u(xi = 1)
  return static_cast<real>(s);
}

template <std::size_t N>
void check_pade() {
  const auto P = pade_numerator(N), Q = pade_denominator(N);
  for (const real z : {-1e4, -50.0, -3.0, -0.5, 0.3, 0.7, 1.4}) {
    long double p = 0, q = 0;
    for (std::size_t i = P.size(); i-- > 0;) p = p * z + P[i];
    for (std::size_t i = Q.size(); i-- > 0;) q = q * z + Q[i];
    const real r = static_cast<real>(p / q);
    STDG_CHECK_CLOSE(dg_amplification<N>(z), r, 1e-13 * std::max(1.0, std::abs(r)));
  }
  // order 2N+1: R_N(z) - e^z = O(z^{2N+2})
  const real z1 = 0.02, z2 = 0.01;
  const real e1 = std::abs(dg_amplification<N>(z1) - std::exp(z1)), e2 = std::abs(dg_amplification<N>(z2) - std::exp(z2));
  if (e2 > 1e-15) STDG_CHECK_CLOSE(std::log2(e1 / e2), 2.0 * N + 2, 0.05);
}

}  // namespace

STDG_TEST(galerkin_operators_exact) {
  check_ops<1>();
  check_ops<2>();
  check_ops<3>();
  check_ops<5>();
}

STDG_TEST(dg_amplification_is_subdiagonal_pade) {
  check_pade<1>();
  check_pade<2>();
  check_pade<3>();
  check_pade<4>();
  check_pade<6>();
}

STDG_TEST(padded_interpolation_reproduces_degree_2N) {
  // rho(t) of degree 2N = 6 on the slab [2, 2.5] is reproduced exactly (N = 3)
  auto f = [](real t) { return 0.3 - 0.2 * t + 0.05 * std::pow(t, 3) - 0.01 * std::pow(t, 6); };
  const auto c = padded_interpolant<3>(f, 2.0, 0.5);
  for (const real xi : {-1.0, -0.37, 0.2, 0.9, 1.0}) STDG_CHECK_CLOSE(cheb::typed::eval(c, xi), f(2.0 + 0.25 * (xi + 1)), 1e-14);
}

STDG_TEST(step_guard_constants_match_T4) {
  // real poles p_N of R_N (T4 5.3 table)
  STDG_CHECK_CLOSE(pade_real_pole(0), 1.0, 1e-14);
  STDG_CHECK_CLOSE(pade_real_pole(2), 3.6378, 5e-5);
  STDG_CHECK_CLOSE(pade_real_pole(4), 6.2867, 5e-5);
  STDG_CHECK_CLOSE(pade_real_pole(6), 8.9368, 5e-5);
  for (const std::size_t N : {std::size_t{1}, std::size_t{3}, std::size_t{5}, std::size_t{7}}) STDG_CHECK(std::isnan(pade_real_pole(N)));
  // odd N interior sign limits z*_N. T4 quotes 1.50, 3.24, 5.03, 6.81 (two decimals). An
  // independent monomial-basis DG solve with Gauss quadrature (NumPy) gives 3.241533,
  // 5.023405 and 6.8124. T4's 5.03 is 0.007 high, so the T4 values are checked to 0.01.
  // N = 1 is exactly 3/2 (u(0+) = 0 there).
  STDG_CHECK_CLOSE(dg_interior_sign_limit<1>(), 1.5, 1e-10);
  STDG_CHECK_CLOSE(dg_interior_sign_limit<3>(), 3.241533474, 1e-8);
  STDG_CHECK_CLOSE(dg_interior_sign_limit<5>(), 5.023405112, 1e-8);
  STDG_CHECK_CLOSE(dg_interior_sign_limit<3>(), 3.24, 0.01);
  STDG_CHECK_CLOSE(dg_interior_sign_limit<5>(), 5.03, 0.01);
  STDG_CHECK_CLOSE(dg_interior_sign_limit<7>(), 6.81, 0.01);
  // even N: interior minimum >= 1 at p_N/2; N = 4 interior turns negative near 5.19 (T4)
  STDG_CHECK(dg_scalar_interior_min<2>(0.5 * pade_real_pole(2)) >= 1 - 1e-12);
  STDG_CHECK(dg_scalar_interior_min<4>(0.5 * pade_real_pole(4)) >= 1 - 1e-12);
  STDG_CHECK(dg_scalar_interior_min<6>(0.5 * pade_real_pole(6)) >= 1 - 1e-12);
  STDG_CHECK(dg_scalar_interior_min<4>(5.15) > 0 && dg_scalar_interior_min<4>(5.25) < 0);
  STDG_CHECK_CLOSE(step_guard_limit<2>(), 0.5 * 3.6378, 5e-5);
  STDG_CHECK_CLOSE(step_guard_limit<1>(), 1.5, 1e-10);
}

STDG_TEST(eigenvalues_pke_matrix_vs_inhour_roots) {
  const std::vector<real> beta = {2.15e-4, 14.24e-4, 12.74e-4, 25.68e-4, 7.48e-4, 2.73e-4};
  const std::vector<real> lam = {0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01};
  const real Lambda = 2e-5;
  for (const real rho : {-0.01, -0.001, 0.0, 0.003, 0.008}) {
    KineticsModel m;
    m.dn = {Lambda, beta, lam};
    const auto y = m.steady_state(1.0);
    std::size_t dim = 0;
    const auto A = core_linearisation(m, y, rho, dim);
    const auto ev = eigenvalues(A, dim);
    // inhour roots by bisection in each interval (T4 Prop. 1.1)
    auto g = [&](long double w) {
      long double s = Lambda * w - rho;
      for (std::size_t i = 0; i < 6; ++i) s += beta[i] * w / (w + lam[i]);
      return s;
    };
    std::vector<long double> edges = {-1e7};
    for (std::size_t i = 6; i-- > 0;) edges.push_back(-lam[i]);
    edges.push_back(1e7);
    std::vector<real> roots;
    for (std::size_t k = 0; k + 1 < edges.size(); ++k) {
      long double lo = edges[k] + 1e-12L * std::abs(edges[k]) + 1e-15L, hi = edges[k + 1] - 1e-12L * std::abs(edges[k + 1]) - 1e-15L;
      for (int it = 0; it < 300; ++it) {
        const long double mid = 0.5L * (lo + hi);
        (g(mid) < 0 ? lo : hi) = mid;
      }
      roots.push_back(static_cast<real>(0.5L * (lo + hi)));
    }
    STDG_CHECK(ev.size() == 7);
    for (const real r : roots) {
      real best = 1e300;
      for (const auto& e : ev) best = std::min(best, std::abs(e - std::complex<real>(r, 0)));
      STDG_CHECK(best <= 1e-9 * std::max(1.0, std::abs(r)));
    }
    const GrowthRate gr = growth_rate(A, dim);
    STDG_CHECK_CLOSE(gr.omega_real, roots.back(), 1e-9 * std::max(1.0, std::abs(roots.back())));
    // Lambda = 0: reduced system (T4 5.5) gives the delayed roots in the limit
    KineticsModel m0 = m;
    m0.dn.Lambda = 0;
    if (rho < m.dn.beta_total()) {
      const auto A0 = core_linearisation(m0, y, rho, dim);
      STDG_CHECK(dim == 6);
      STDG_CHECK_CLOSE(growth_rate(A0, dim).omega_real, roots.back(), 1e-2 * std::abs(roots.back()) + 1e-6);
    }
  }
}

STDG_TEST(eigenvalues_general_matrices) {
  // block with complex pair 1 +- 2i, and real eigenvalues 3, -0.5
  const std::vector<real> A = {1, -2, 0, 0, 2, 1, 0, 0, 0, 0, 3, 0, 0, 0, 0, -0.5};
  // similarity transform with a random well-conditioned matrix
  std::mt19937 gen(7);
  std::uniform_real_distribution<real> U(-1, 1);
  ref::Mat S(16), Al(16);
  for (auto& v : S) v = U(gen);
  for (std::size_t i = 0; i < 4; ++i) S[i * 4 + i] += 3;
  for (std::size_t i = 0; i < 16; ++i) Al[i] = A[i];
  // B = S A S^{-1}: solve S^T X^T = (S A)^T column by column
  const ref::Mat SA = ref::matmul(S, Al, 4);
  std::vector<real> B(16);
  ref::Mat St(16);
  for (std::size_t i = 0; i < 4; ++i)
    for (std::size_t j = 0; j < 4; ++j) St[i * 4 + j] = S[j * 4 + i];
  for (std::size_t r = 0; r < 4; ++r) {
    ref::Vec rhs(4);
    for (std::size_t j = 0; j < 4; ++j) rhs[j] = SA[r * 4 + j];
    const ref::Vec x = ref::solve(St, rhs);
    for (std::size_t j = 0; j < 4; ++j) B[r * 4 + j] = static_cast<real>(x[j]);
  }
  const auto ev = eigenvalues(B, 4);
  for (const auto e : {std::complex<real>(1, 2), std::complex<real>(1, -2), std::complex<real>(3, 0), std::complex<real>(-0.5, 0)}) {
    real best = 1e300;
    for (const auto& x : ev) best = std::min(best, std::abs(x - e));
    STDG_CHECK(best < 1e-12);
  }
  const GrowthRate g = growth_rate(B, 4);
  STDG_CHECK_CLOSE(g.omega_real, 3.0, 1e-12);
  // random 12x12: trace and sum of eigenvalues agree
  std::vector<real> R(144);
  for (auto& v : R) v = U(gen);
  const auto er = eigenvalues(R, 12);
  std::complex<real> s = 0;
  real tr = 0;
  for (const auto& e : er) s += e;
  for (std::size_t i = 0; i < 12; ++i) tr += R[i * 12 + i];
  STDG_CHECK_CLOSE(s.real(), tr, 1e-12);
  STDG_CHECK(std::abs(s.imag()) < 1e-12);
}

STDG_TEST(bernstein_bounds_enclose_polynomial) {
  std::mt19937 gen(3);
  std::uniform_real_distribution<real> U(-1, 1);
  for (int trial = 0; trial < 50; ++trial) {
    const std::size_t n = 2 + static_cast<std::size_t>(trial % 6);
    std::vector<real> c(n);
    for (auto& v : c) v = U(gen);
    real mn = 1e300, mx = 0;
    for (int k = 0; k <= 2000; ++k) {
      const real xi = -1 + 2.0 * k / 2000;
      const real v = cheb::eval(std::span<const real>(c), xi);
      mn = std::min(mn, v);
      mx = std::max(mx, std::abs(v));
    }
    const BernsteinBounds b = bernstein_bounds(c);
    STDG_CHECK(b.min <= mn + 1e-14);
    STDG_CHECK(b.max_abs >= mx - 1e-14);
  }
  // endpoints: first/last Bernstein coefficients are u(0), u(1)
  const std::vector<real> c = {1.0, 0.5, 0.25};  // 1 + 0.5 T1 + 0.25 T2, min > 0
  const BernsteinBounds b = bernstein_bounds(c);
  STDG_CHECK(b.min > 0);
}

int main() { return stdg::test::run_all(); }
