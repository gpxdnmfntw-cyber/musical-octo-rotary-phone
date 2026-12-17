// Open and closed pipe ends of the systems slab (WP L1-B): the ghost-state hook evaluated at
// the padded tau-nodes with their times, the Euler boundary conditions of the network
// format (wall, outflow, massflow, reservoir), the conservation balance with end fluxes,
// steady states with consistent boundary data, and the order of an open pipe driven by
// exact characteristic data. KINSOL default tolerances (D16) with D17 scaling.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <span>
#include <vector>

#include "stdg/dg/dg.hpp"
#include "stdg/dg/euler_boundary.hpp"
#include "stdg/dg/euler_law.hpp"
#include "system_laws.hpp"
#include "system_march.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::dg;

namespace {

constexpr real pi = std::numbers::pi;
std::mt19937 rng(2024);
real rnd(real a = 1) { return std::uniform_real_distribution<real>(-a, a)(rng); }
using IG = euler::ideal_gas;
using Ideal = EulerLaw<IG>;
const IG gas{};

std::vector<real> breaks(index_t K, real wiggle = 0.03) {
  std::vector<real> b(static_cast<std::size_t>(K) + 1);
  for (index_t i = 0; i <= K; ++i) {
    const real x = static_cast<real>(i) / static_cast<real>(K);
    b[static_cast<std::size_t>(i)] = x + wiggle * std::sin(2 * pi * x);
  }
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

real max_abs(std::span<const real> v) {
  real m = 0;
  for (const real x : v) m = std::max(m, std::abs(x));
  return m;
}

MarchOptions line() {
  MarchOptions mo;
  mo.preconditioner = SlabSystem::Preconditioner::line;
  return mo;
}

/// Delta totals - (residual totals - (dt/2)(Phi_end - Phi_start)) for one slab state U,
/// relative to the totals; and the end flux integrals.
template <class Slab>
std::array<real, 3> balance_defect(const Slab& s0, std::span<const real> U, typename Slab::state* phi_s = nullptr,
                                   typename Slab::state* phi_e = nullptr) {
  Slab s = s0;
  std::vector<real> R(U.size());
  s.residual(U, R);
  const auto dr = s.residual_totals(R);
  const auto [fs, fe] = s.end_flux_integrals(U);
  if (phi_s != nullptr) *phi_s = fs;
  if (phi_e != nullptr) *phi_e = fe;
  const auto t0 = s.totals();
  s.accept(U);
  const auto t1 = s.totals();
  std::array<real, 3> d{};
  for (std::size_t c = 0; c < 3; ++c)
    d[c] = std::abs(t1[c] - t0[c] - (dr[c] - 0.5 * s.dt() * (fe[c] - fs[c]))) / std::abs(t0[c]);
  return d;
}

}  // namespace

STDG_TEST(open_end_balance_identity) {
  // Constant A and phi: every component satisfies Delta totals = residual totals -
  // (dt/2)(Phi_end - Phi_start) at ANY slab state (T1 C9 with the end faces).
  constexpr std::size_t N = 3;
  const auto b = breaks(6);
  const EulerReservoirInlet<IG> in(gas, [](real t) { return 1.2 + 0.1 * t; }, [](real) { return 1.1; });
  const EulerPressureOutlet<IG> out(gas, [](real t) { return 0.9 - 0.05 * t; });
  SystemSlab<Ideal, N> s(Ideal{}, b, ap_fields<N>(b, [](real) { return 1.3; }, [](real) { return 0.2; }), Ends::open);
  s.set_boundary(-1, &in);
  s.set_boundary(+1, &out);
  s.set_initial_project([](real x) {
    return euler::to_conservative(gas, 1 + 0.2 * std::sin(2 * pi * x), 0.3 + 0.1 * std::cos(3 * x), 1 + 0.1 * x, 1.3);
  });
  s.set_dt(0.05);
  std::vector<real> U(static_cast<std::size_t>(s.size()));
  s.initial_guess(U);
  for (auto& x : U) x *= 1 + rnd(0.05);
  SystemSlab<Ideal, N>::state fs{}, fe{};
  const auto d = balance_defect(s, U, &fs, &fe);
  std::printf("    balance defects %.2e %.2e %.2e; end mass fluxes %.3f %.3f\n", d[0], d[1], d[2], fs[0], fe[0]);
  STDG_CHECK(std::max({d[0], d[1], d[2]}) <= 1e-14);
  STDG_CHECK(std::abs(fs[0]) > 0.1 && std::abs(fe[0]) > 0.1);  // the ends carry flux
}

STDG_TEST(uniform_flow_steady_with_consistent_data) {
  // Uniform (rho, u, p) in a constant-area pipe with consistent data is an exact steady
  // state for every inlet/outlet pair: the residual vanishes to round-off.
  constexpr std::size_t N = 2;
  const auto b = breaks(5);
  const real rho = 1.1, u = 0.35, p = 0.9, A = 1.4;
  const EulerPressureOutlet<IG> out(gas, [=](real) { return p; });
  const EulerMassFlowInlet<IG> mf(gas, [=](real) { return A * rho * u; }, [=](real) { return rho; });
  const EulerReservoirInlet<IG> res(gas, [=](real) { return p + 0.5 * rho * u * u; }, [=](real) { return rho; });
  for (const BoundaryCondition<3, 2>* in : {static_cast<const BoundaryCondition<3, 2>*>(&mf),
                                            static_cast<const BoundaryCondition<3, 2>*>(&res)}) {
    SystemSlab<Ideal, N> s(Ideal{}, b, ap_fields<N>(b, [=](real) { return A; }, [](real) { return 0.0; }), Ends::open);
    s.set_boundary(-1, in);
    s.set_boundary(+1, &out);
    s.set_initial_project([=](real) { return euler::to_conservative(gas, rho, u, p, A); });
    s.set_dt(0.3);
    std::vector<real> U(static_cast<std::size_t>(s.size())), R(U.size());
    s.initial_guess(U);
    s.residual(U, R);
    const real E = euler::to_conservative(gas, rho, u, p, A)[2];
    std::printf("    |R(uniform)|_inf = %.2e (A rho E = %.2f)\n", max_abs(R), E);
    STDG_CHECK(max_abs(R) <= 1e-14 * 16 * E);
  }
}

STDG_TEST(closed_pipe_walls) {
  // Walls at both ends. (a) Hydrostatic rest with gravity (constant area: with A and p
  // both varying in one element, A p / (gamma - 1) is not in V_N, so that rest state is not
  // representable in conservative unknowns): discretely steady. (b) A perturbation marched with walls and variable area, no gravity: the end
  // mass and energy fluxes vanish to round-off, so mass and energy are conserved.
  constexpr std::size_t N = 3;
  const auto b = breaks(6);
  const EulerWall wall;
  auto A = [](real x) { return 1 + 0.3 * std::sin(2 * pi * x); };
  {
    SystemSlab<Ideal, N> s(Ideal{}, b, ap_fields<N>(b, [](real) { return 1.3; }, [](real x) { return 0.8 * x; }),
                           Ends::open);
    s.set_boundary(-1, &wall);
    s.set_boundary(+1, &wall);
    s.set_initial_interpolate([](index_t, real, const svec<2>& a) {
      return euler::to_conservative(gas, 1.0, 0.0, 3.0 - a[1], a[0]);
    });
    s.set_dt(0.5);
    std::vector<real> U(static_cast<std::size_t>(s.size())), R(U.size());
    s.initial_guess(U);
    s.residual(U, R);
    std::printf("    walls, gravity: |R(rest)|_inf = %.2e\n", max_abs(R));
    STDG_CHECK(max_abs(R) <= 1e-14 * 16 * 3.0);
  }
  SystemSlab<Ideal, N> s(Ideal{}, b, ap_fields<N>(b, A, [](real) { return 0.0; }), Ends::open);
  s.set_boundary(-1, &wall);
  s.set_boundary(+1, &wall);
  s.set_initial_project([&](real x) {
    return euler::to_conservative(gas, 1 + 0.1 * std::exp(-50 * (x - 0.4) * (x - 0.4)), 0.0, 1.0, A(x));
  });
  real dmax = 0, fmax = 0;
  const auto t0 = s.totals();
  solver::Context ctx;
  const auto c = test_march::march_counted(ctx, s, 10, 0.05, line(), [&](std::span<const real> U) {
    SystemSlab<Ideal, N>::state fs{}, fe{};
    const auto d = balance_defect(s, U, &fs, &fe);
    dmax = std::max({dmax, d[0], d[2]});
    fmax = std::max({fmax, std::abs(fs[0]) / t0[0], std::abs(fe[0]) / t0[0], std::abs(fs[2]) / t0[2],
                     std::abs(fe[2]) / t0[2]});
  });
  STDG_CHECK(c.st.converged);
  const auto t1 = s.totals();
  std::printf("    walls march: Newton/slab %.2f, zero-iteration slabs %ld; balance defect %.2e, |end mass/energy flux| %.2e; "
              "drift mass %.2e energy %.2e\n",
              c.st.newton_per_slab(), c.zero_iteration_slabs, dmax, fmax, (t1[0] - t0[0]) / t0[0], (t1[2] - t0[2]) / t0[2]);
  STDG_CHECK(c.zero_iteration_slabs == 0);
  STDG_CHECK(dmax <= 1e-14);
  STDG_CHECK(fmax <= 1e-14);
}

STDG_TEST(open_pipe_massflow_ramp) {
  // Mass-flow inlet with a time ramp and a pressure outlet, variable area and gravity: every
  // slab iterates (D17), and the mass balance with the end fluxes holds to round-off.
  constexpr std::size_t N = 2;
  const auto b = breaks(8);
  const EulerMassFlowInlet<IG> in(gas, [](real t) { return 0.3 + 0.5 * t; }, [](real) { return 1.0; });
  const EulerPressureOutlet<IG> out(gas, [](real) { return 1.0; });
  auto A = [](real x) { return 1 + 0.2 * std::sin(pi * x); };
  SystemSlab<Ideal, N> s(Ideal{}, b, ap_fields<N>(b, A, [](real x) { return 0.3 * x; }), Ends::open);
  s.set_boundary(-1, &in);
  s.set_boundary(+1, &out);
  s.set_initial_project([&](real x) { return euler::to_conservative(gas, 1.0, 0.3 / A(x), 1.0 - 0.3 * x, A(x)); });
  real dmax = 0;
  solver::Context ctx;
  const auto c = test_march::march_counted(ctx, s, 20, 0.05, line(), [&](std::span<const real> U) {
    dmax = std::max(dmax, balance_defect(s, U)[0]);
  });
  STDG_CHECK(c.st.converged);
  const auto U = s.value(0, -1.0);
  std::printf("    massflow ramp: Newton/slab %.2f, Krylov/Newton %.2f, zero-iteration slabs %ld; mass balance defect %.2e; "
              "inlet A rho u at t = 1: %.4f (data %.4f)\n",
              c.st.newton_per_slab(), c.st.krylov_per_newton(), c.zero_iteration_slabs, dmax, U[1], 0.3 + 0.5 * 1.0);
  STDG_CHECK(c.zero_iteration_slabs == 0);
  STDG_CHECK(dmax <= 1e-14);
}

namespace {
/// Linear acoustics on [0, 1] with the exact whole-line solution as ghost data.
struct ExactAcousticsEnd final : BoundaryCondition<2, 0> {
  test_laws::LinearAcoustics law{};
  real s_end = 0;
  static real p0(real x) { return std::sin(2 * pi * x); }
  static real v0(real x) { return 0.5 * std::cos(2 * pi * x) + 0.2 * std::sin(4 * pi * x); }
  [[nodiscard]] svec<2> ghost(const BoundaryPoint& p, const svec<2>&, const svec<0>&) const override {
    return law.exact(p0, v0, s_end, p.t);
  }
  [[nodiscard]] smat<2> ghost_jacobian(const BoundaryPoint&, const svec<2>&, const svec<0>&) const override {
    return {};
  }
};

template <std::size_t N>
real open_acoustics_error(index_t K) {
  using Law = test_laws::LinearAcoustics;
  using Slab = SystemSlab<Law, N>;
  ExactAcousticsEnd left, right;
  left.s_end = 0;
  right.s_end = 1;
  const auto b = breaks(K, 0.0);
  Slab s(Law{}, b, std::vector<typename Slab::aux_series>(b.size() - 1), Ends::open);
  s.set_boundary(-1, &left);
  s.set_boundary(+1, &right);
  s.set_initial_project([](real x) { return svec<2>{ExactAcousticsEnd::p0(x), ExactAcousticsEnd::v0(x)}; });
  const real T = 0.7, dt0 = 0.5 / static_cast<real>(K) / 1.5;
  const auto n = static_cast<index_t>(std::ceil(T / dt0));
  solver::Context ctx;
  const auto c = test_march::march_counted(ctx, s, n, T / static_cast<real>(n), line());
  STDG_CHECK(c.st.converged);
  STDG_CHECK(c.zero_iteration_slabs == 0);
  const Law law{};
  const auto e = s.l2_error([&](real x) { return law.exact(ExactAcousticsEnd::p0, ExactAcousticsEnd::v0, x, T); });
  return std::hypot(e[0], e[1]);
}
}  // namespace

STDG_TEST(open_pipe_acoustics_order) {
  // Waves leave and enter through both ends (u0 = 0.5, c = 1: one incoming characteristic
  // at each end) with exact data sampled at the tau-nodes: order N + 1.
  auto check = [](auto tag, index_t K0) {
    constexpr std::size_t N = decltype(tag)::value;
    const real e1 = open_acoustics_error<N>(K0), e2 = open_acoustics_error<N>(2 * K0);
    const real order = std::log2(e1 / e2);
    std::printf("    open pipe N = %zu, K %td -> %td: %.3e -> %.3e, order %.2f\n", N, static_cast<std::ptrdiff_t>(K0),
                static_cast<std::ptrdiff_t>(2 * K0), e1, e2, order);
    STDG_CHECK(order >= static_cast<real>(N) + 0.8);
  };
  check(std::integral_constant<std::size_t, 1>{}, 16);
  check(std::integral_constant<std::size_t, 2>{}, 8);
  check(std::integral_constant<std::size_t, 3>{}, 8);
}

int main() { return stdg::test::run_all(); }
