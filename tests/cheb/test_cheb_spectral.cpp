// Spectral convergence of CGL interpolation for analytic functions (WP L0-A).
//
// Reference: L.N. Trefethen, "Approximation Theory and Approximation Practice", SIAM
// 2013, Theorem 8.2: if f is analytic in the open Bernstein ellipse E_rho (foci +-1,
// semi-axis sum rho > 1) and |f| <= M there, the degree-N Chebyshev (CGL) interpolant
// satisfies ||f - p_N||_inf <= 4 M rho^{-N} / (rho - 1).
//
// Each case checks the measured max error on a fine grid against this a-priori bound
// (minimised over rho) plus a rounding floor, and reports the measured decay rate.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <numbers>
#include <utility>
#include <vector>

#include "cheb_test_util.hpp"
#include "stdg/cheb/basis.hpp"
#include "test_util.hpp"

using namespace stdg::cheb;
using namespace stdg::cheb::testing;
using cplx = std::complex<double>;

namespace {

/// max |f| on the boundary of E_rho (sampled at 4096 points, +1% margin for sampling).
template <class F>
double ellipse_max(F&& f, double rho) {
  double M = 0;
  constexpr int K = 4096;
  for (int k = 0; k < K; ++k) {
    const double th = 2 * std::numbers::pi * k / K;
    const cplx w = std::polar(rho, th);
    const cplx z = 0.5 * (w + 1.0 / w);
    M = std::max(M, std::abs(f(z)));
  }
  return 1.01 * M;
}

/// min over rho in (1, rho_max) of 4 M(rho) rho^{-N} / (rho - 1) (geometric grid).
template <class F>
double trefethen_bound(F&& f, std::size_t N, double rho_max) {
  double best = INFINITY;
  constexpr int G = 400;
  for (int g = 1; g < G; ++g) {
    const double rho = std::exp(std::log(rho_max) * g / G);
    const double b = 4 * ellipse_max(f, rho) * std::pow(rho, -static_cast<double>(N)) / (rho - 1);
    best = std::min(best, b);
  }
  return best;
}

struct Sample {
  std::size_t N;
  double err;
  double bound;
};

template <std::size_t N, class F>
Sample interpolation_error(F&& f, double rho_max) {
  const auto& x = cgl_nodes<N>();
  std::array<double, N + 1> v{};
  for (std::size_t k = 0; k <= N; ++k) v[k] = std::real(f(cplx(x[k], 0)));
  const auto c = values_to_coeffs<N>(v);
  double err = 0;
  constexpr int P = 4001;
  for (int i = 0; i < P; ++i) {
    const double xi = std::cos(std::numbers::pi * i / (P - 1));
    err = std::max(err, std::abs(eval(c, xi) - std::real(f(cplx(xi, 0)))));
  }
  // Rounding floor: Clenshaw (N+1)^2 eps ||c||_1 plus the nodal data error amplified by the
  // DCT (row sums of |F| <= 2) and the reference evaluation of f.
  const double Nr = static_cast<double>(N + 1);
  const double floor = 2 * Nr * Nr * eps * abs_sum(c) + 4 * eps;
  return {N, err, trefethen_bound(f, N, rho_max) + floor};
}

template <class F, std::size_t... Ns>
std::vector<Sample> sweep(F&& f, double rho_max, std::index_sequence<Ns...>) {
  return {interpolation_error<Ns>(f, rho_max)...};
}

/// Least-squares slope of log(err) against N over samples with err > 1e3 * floor-ish.
double decay_rate(const std::vector<Sample>& s, double min_err) {
  double sx = 0, sy = 0, sxx = 0, sxy = 0;
  int n = 0;
  for (const auto& p : s) {
    if (p.err < min_err) continue;
    const double xN = static_cast<double>(p.N), y = std::log(p.err);
    sx += xN;
    sy += y;
    sxx += xN * xN;
    sxy += xN * y;
    ++n;
  }
  return -(n * sxy - sx * sy) / (n * sxx - sx * sx);
}

}  // namespace

STDG_TEST(runge_function_geometric_convergence) {
  // f = 1/(1 + 16 x^2): poles at +-i/4, so f is analytic in E_rho for
  // rho < rho* = 1/4 + sqrt(1 + 1/16); the error decays like rho*^{-N}.
  auto f = [](cplx z) { return 1.0 / (1.0 + 16.0 * z * z); };
  const double rho_star = 0.25 + std::sqrt(1.0 + 1.0 / 16.0);
  const auto s = sweep(f, rho_star, std::index_sequence<4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64>{});
  for (const auto& p : s) {
    std::printf("  N=%2zu  err=%.3e  bound=%.3e\n", p.N, p.err, p.bound);
    STDG_CHECK(p.err <= p.bound);
  }
  const double rate = decay_rate(s, 1e-12);
  std::printf("  measured decay rate %.4f per degree, predicted log(rho*) = %.4f\n", rate,
              std::log(rho_star));
  // The asymptotic error is C rho*^{-N} with C independent of N for a simple pole
  // (Trefethen 2013, Ch. 8); a 5% band on the fitted rate over N = 4..64 is generous.
  STDG_CHECK(std::abs(rate / std::log(rho_star) - 1) < 0.05);
}

STDG_TEST(entire_function_supergeometric_convergence) {
  // f = e^x sin(5x) is entire: the bound is minimised over rho in (1, 100]; the error
  // reaches rounding level at moderate N.
  auto f = [](cplx z) { return std::exp(z) * std::sin(5.0 * z); };
  const auto s = sweep(f, 100.0, std::index_sequence<4, 8, 12, 16, 20, 24, 28, 32>{});
  for (const auto& p : s) {
    std::printf("  N=%2zu  err=%.3e  bound=%.3e\n", p.N, p.err, p.bound);
    STDG_CHECK(p.err <= p.bound);
  }
  STDG_CHECK(s.back().err < 1e-13);
}

int main() { return stdg::test::run_all(); }
