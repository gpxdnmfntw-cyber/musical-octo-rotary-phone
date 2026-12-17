// Nonlinear quasi-1D Euler convergence with the systems slab at KINSOL's default
// tolerances (D16) and the slab's D17 scaling (WP L1-B): the isentropic simple wave (exact
// solution; the review case N = 3, K = 16/32 of #67) and a smooth flow with variable area
// and gravity (N = 2, 3, 4) against a fine-mesh reference. Orders are asserted; Newton and
// Krylov counts and the number of slabs KINSOL accepted at the initial guess are reported,
// and the latter must be zero (every slab of a transient iterates under D17).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

#include "stdg/dg/dg.hpp"
#include "stdg/dg/euler_law.hpp"
#include "system_march.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::dg;

namespace {

constexpr real pi = std::numbers::pi;
using Ideal = EulerLaw<euler::ideal_gas>;
const euler::ideal_gas gas{};
constexpr real gam = 1.4;

std::vector<real> uniform_breaks(index_t K) {
  std::vector<real> b(static_cast<std::size_t>(K) + 1);
  for (index_t i = 0; i <= K; ++i) b[static_cast<std::size_t>(i)] = static_cast<real>(i) / static_cast<real>(K);
  return b;
}

template <std::size_t N, class FA, class FP>
std::vector<std::array<cheb::typed::coeffs<N>, 2>> ap_fields(const std::vector<real>& b, FA A, FP phi) {
  std::vector<std::array<cheb::typed::coeffs<N>, 2>> r(b.size() - 1);
  const auto& x = cheb::cgl_nodes<N>();
  for (std::size_t e = 0; e + 1 < b.size(); ++e) {
    std::array<real, N + 1> va{}, vp{};
    for (std::size_t j = 0; j <= N; ++j) {
      const real s = b[e] + 0.5 * (b[e + 1] - b[e]) * (1 + x[j]);
      va[j] = A(s);
      vp[j] = phi(s);
    }
    r[e][0] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(va));
    r[e][1] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(vp));
  }
  return r;
}

// ------------------------------------------------------------------ isentropic simple wave
// p = rho^gamma, Riemann invariant u - 2c/(gamma-1) constant: c(u) = c0 + (gamma-1)/2 (u - U0);
// u is constant along x = xi + (u + c)(xi) t (no shock before t = 1/(pi (gamma+1) delta)).
constexpr real U0 = 0.3, c0 = 1.0, delta = 0.1;
real u_init(real x) { return U0 + delta * std::sin(2 * pi * x); }
svec<3> simple_wave_state(real u) {
  const real c = c0 + 0.5 * (gam - 1) * (u - U0);
  const real rho = std::pow(c * c / gam, 1 / (gam - 1));
  return euler::to_conservative(gas, rho, u, std::pow(rho, gam), 1.0);
}
svec<3> simple_wave_exact(real x, real t) {
  real xi = x;
  for (int it = 0; it < 60; ++it) {
    const real u = u_init(xi);
    const real g = xi + (U0 + c0 + 0.5 * (gam + 1) * (u - U0)) * t - x;
    const real dg = 1 + 0.5 * (gam + 1) * 2 * pi * delta * std::cos(2 * pi * xi) * t;
    xi -= g / dg;
    if (std::abs(g) < 1e-15) break;
  }
  return simple_wave_state(u_init(xi));
}

template <std::size_t N>
real simple_wave_error(index_t K, real T) {
  const auto b = uniform_breaks(K);
  SystemSlab<Ideal, N> s(Ideal{}, b, ap_fields<N>(b, [](real) { return 1.0; }, [](real) { return 0.0; }));
  s.set_initial_project([](real x) { return simple_wave_state(u_init(x)); });
  const real smax = U0 + delta + c0 + 0.5 * (gam - 1) * delta;
  const real dt0 = 0.5 / static_cast<real>(K) / smax;
  const auto n = static_cast<index_t>(std::ceil(T / dt0));
  solver::Context ctx;
  MarchOptions mo;
  mo.preconditioner = SlabSystem::Preconditioner::line;
  const auto c = test_march::march_counted(ctx, s, n, T / static_cast<real>(n), mo);
  STDG_CHECK(c.st.converged);
  STDG_CHECK(c.zero_iteration_slabs == 0);
  const auto e = s.l2_error([&](real x) { return simple_wave_exact(x, T); });
  const real err = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
  std::printf("      N = %zu, K = %3td: %3td slabs, Newton/slab %.2f, Krylov/Newton %.2f, zero-iteration slabs %ld, "
              "L2 error %.3e\n",
              N, static_cast<std::ptrdiff_t>(K), static_cast<std::ptrdiff_t>(n), c.st.newton_per_slab(),
              c.st.krylov_per_newton(), c.zero_iteration_slabs, err);
  return err;
}

template <std::size_t N>
void simple_wave_order(index_t K0) {
  const real e1 = simple_wave_error<N>(K0, 0.3), e2 = simple_wave_error<N>(2 * K0, 0.3);
  const real order = std::log2(e1 / e2);
  std::printf("    simple wave N = %zu: order %.2f\n", N, order);
  STDG_CHECK(order >= static_cast<real>(N) + 0.8);
}

// ------------------------------------------------------------------ variable area + gravity
real area(real s) { return 1 + 0.2 * std::sin(2 * pi * s + 1); }
real potential(real s) { return 0.3 * std::cos(2 * pi * s); }  // phi = -g.x along the pipe
svec<3> smooth_flow(real s) {
  return euler::to_conservative(gas, 1 + 0.1 * std::sin(2 * pi * s), 0.4 + 0.1 * std::cos(2 * pi * s),
                                1 + 0.1 * std::sin(2 * pi * s + 0.5), area(s));
}

template <std::size_t N>
SystemSlab<Ideal, N> run_flow(index_t K, real T, test_march::Counted* out) {
  const auto b = uniform_breaks(K);
  SystemSlab<Ideal, N> s(Ideal{}, b, ap_fields<N>(b, area, potential));
  s.set_initial_project(smooth_flow);
  const real dt0 = 0.5 / static_cast<real>(K) / 1.9;  // max |u| + c < 1.9
  const auto n = static_cast<index_t>(std::ceil(T / dt0));
  solver::Context ctx;
  MarchOptions mo;
  mo.preconditioner = SlabSystem::Preconditioner::line;
  const auto c = test_march::march_counted(ctx, s, n, T / static_cast<real>(n), mo);
  STDG_CHECK(c.st.converged);
  if (out != nullptr) *out = c;
  return s;
}

template <std::size_t N>
void variable_area_gravity_order(index_t K0) {
  const real T = 0.2;
  const auto ref = run_flow<N>(64, T, nullptr);
  real err[2] = {0, 0};
  for (int i = 0; i < 2; ++i) {
    const index_t K = K0 << i;
    test_march::Counted c;
    const auto s = run_flow<N>(K, T, &c);
    const auto e = s.l2_error([&](real x) { return ref.value_at(x); });
    err[i] = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
    std::printf("      N = %zu, K = %3td: %3ld slabs, Newton/slab %.2f, Krylov/Newton %.2f, zero-iteration slabs %ld, "
                "max Newton %ld, error vs K = 64: %.3e\n",
                N, static_cast<std::ptrdiff_t>(K), c.st.slabs, c.st.newton_per_slab(), c.st.krylov_per_newton(),
                c.zero_iteration_slabs, c.st.max_newton, err[i]);
    STDG_CHECK(c.zero_iteration_slabs == 0);
  }
  const real order = std::log2(err[0] / err[1]);
  std::printf("    variable A + gravity N = %zu: order %.2f\n", N, order);
  STDG_CHECK(order >= static_cast<real>(N) + 0.8);
}

}  // namespace

STDG_TEST(simple_wave_order_default_tolerances) {
  simple_wave_order<1>(16);
  simple_wave_order<2>(16);
  simple_wave_order<3>(16);  // review case: K = 16 / 32
}

STDG_TEST(variable_area_gravity_order_default_tolerances) {
  variable_area_gravity_order<2>(8);
  variable_area_gravity_order<3>(8);
  variable_area_gravity_order<4>(4);
}

int main() { return stdg::test::run_all(); }
