// KINSOL marches of small networks (WP-JCT, issue #87; D16, D17, D18, D24): every slab with
// KINSOL defaults, the D17 scaling of the network and the L1-E network preconditioner.
//  (a) Natural circulation in a closed loop with four volume nodes, started from rest with a
//      light leg: every slab converges, mass is conserved to round-off per slab, the flow
//      goes up the light leg.
//  (b) Blowdown of a vessel through a critical-flow junction (D18 (ii)): isentropic blowdown
//      through a choked orifice has the closed form rho(t) = rho_i (1 + (gamma-1)/2 K t)^(-2/(gamma-1)),
//      K = C_D A_b c_i Gamma / V; the march converges to it as dt is refined.
//  (c) Choked discharge through an open end (D18 (i)): reservoir -> pipe -> outflow far below
//      the critical pressure. The uniform sonic state with the reservoir's stagnation state is
//      the discrete steady state (mass flux rho_0 c_0 Gamma); in a march from subsonic flow
//      the exit star state becomes sonic above the outflow pressure.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "jct_cases.hpp"
#include "stdg/jct/solve.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace jct_test;

namespace {

constexpr std::size_t N = 2;
using Net = jct::EulerNetwork<euler::ideal_gas, N>;
constexpr real gam = 1.4, Rgas = 287.0;
const real Gamma = std::pow(2 / (gam + 1), (gam + 1) / (2 * (gam - 1)));

real rho_of_T(real p, real T) { return p / (Rgas * T); }

/// Ideal-gas critical mass flux G_c(p_0, h_0) = rho_0 c_0 Gamma.
real gc_ideal(real p0, real h0) {
  const real rho0 = gam / (gam - 1) * p0 / h0, c0 = std::sqrt((gam - 1) * h0);
  return rho0 * c0 * Gamma;
}

const char* loop_net = R"(stdg-net 1
gravity 0 0 -9.80665
pipe L
  point 0 0 0
  point 0 0 2
  area const 0.1
  degree 2
  elements 3
endpipe
pipe T
  point 0 0 2
  point 1 0 2
  area const 0.1
  degree 2
  elements 2
endpipe
pipe R
  point 1 0 2
  point 1 0 0
  area const 0.1
  degree 2
  elements 3
endpipe
pipe B
  point 1 0 0
  point 0 0 0
  area const 0.1
  degree 2
  elements 2
endpipe
volume VBL V=0.02 B:end k_in=0.5 L:start
volume VTL V=0.02 L:end T:start
volume VTR V=0.02 T:end R:start k_out=0.5
volume VBR V=0.02 R:end B:start
)";

const char* vessel_net = R"(stdg-net 1
gravity 0 0 0
pipe S
  point 0 0 0
  point 0.1 0 0
  area const 1e-4
  degree 2
  elements 2
endpipe
volume VES V=1 S:start
wall W S:end
)";

const char* discharge_net = R"(stdg-net 1
gravity 0 0 0
pipe P
  point 0 0 0
  point 1 0 0
  area const 0.01
  degree 2
  elements 4
endpipe
reservoir R P:start p=2e5 T=400
outflow O P:end p=2e4 T=400
)";

jct::NetworkOptions options() {
  jct::NetworkOptions o;
  o.density_from_temperature = rho_of_T;
  return o;
}

}  // namespace

STDG_TEST(natural_circulation_loop_march) {
  const auto nw = build(loop_net);
  Net nt(nw, euler::ideal_gas{gam}, options());
  const euler::ideal_gas eos{gam};
  // Light (warm) leg L, the rest cold; pressure hydrostatic with the cold density.
  nt.set_initial(
      [&](std::size_t p, real, const dg::svec<2>& a) {
        const real rho = nt.network().pipes[p].name == "L" ? 1.0 : 1.2;
        return euler::to_conservative(eos, rho, 0.0, 1e5 - 1.2 * a[1], a[0]);
      },
      [&](std::size_t j) { return std::array<real, 2>{1.2, 1e5 - 1.2 * nt.node(j).phi}; });
  const real gmm = solver::rounding_bound(static_cast<long>(Net::operation_count()));
  solver::Context ctx;
  jct::NetworkStepper<Net> st(ctx, nt);
  std::vector<real> U, R;
  long newton = 0, krylov = 0;
  real defect = 0;
  const int slabs = 40;
  const auto m0 = nt.totals();
  for (int k = 0; k < slabs; ++k) {
    const auto before = nt.totals();
    const auto r = st.solve(0.02, U);
    STDG_CHECK(r.converged());
    if (!r.converged()) {
      std::printf("  slab %d: %s\n", k, r.message.c_str());
      return;
    }
    R.assign(U.size(), 0.0);
    nt.residual(U, R);
    const auto rt = nt.residual_totals(U, R);
    nt.accept(U);
    const auto after = nt.totals();
    defect = std::max(defect, std::abs(after[0] - before[0] - rt[0]) / before[0]);
    newton += r.stats.nonlinear_iterations;
    krylov += r.stats.linear_iterations;
  }
  const auto& L = nt.pipe(0);
  const auto q = L.value(L.elements() / 2, 0.0);
  const auto m1 = nt.totals();
  std::printf("  %d slabs of 0.02 s: Newton/slab %.2f, Krylov/Newton %.2f; light-leg velocity %.4f m/s\n", slabs,
              static_cast<real>(newton) / slabs, static_cast<real>(krylov) / static_cast<real>(std::max(newton, 1L)),
              q[1] / q[0]);
  std::printf("  mass: per-slab defect (totals change - residual totals) %.2e, drift %.2e\n", defect,
              (m1[0] - m0[0]) / m0[0]);
  STDG_CHECK(defect <= gmm);
  STDG_CHECK(q[1] > 0);  // up the light leg
}

STDG_TEST(critical_flow_blowdown_converges_to_closed_form) {
  const real p_i = 5e5, T_i = 500, CD = 0.8, Ab = 1e-3, t_end = 1.0;
  const real rho_i = rho_of_T(p_i, T_i), c_i = std::sqrt(gam * p_i / rho_i);
  const real Vtot = 1.0 + 1e-4 * 0.1;  // vessel and the closed stub
  const real K = CD * Ab * c_i * Gamma / Vtot;
  const real rho_exact = rho_i * std::pow(1 + 0.5 * (gam - 1) * K * t_end, -2 / (gam - 1));
  auto gc = std::make_shared<jct::ChebyshevSurface>(jct::ChebyshevSurface::interpolate(gc_ideal, 1e5, 6e5, 3.5e5, 5.5e5, 16, 16));
  real prev_err = 0;
  for (const int slabs : {5, 10}) {
    const auto nw = build(vessel_net);
    auto opt = options();
    opt.critical_flow.push_back({"VES", Ab, CD, gc, [](real) { return 1e5; }, [](real) { return rho_of_T(1e5, 300); }});
    Net nt(nw, euler::ideal_gas{gam}, opt);
    const euler::ideal_gas eos{gam};
    nt.set_initial([&](std::size_t, real, const dg::svec<2>& a) { return euler::to_conservative(eos, rho_i, 0.0, p_i, a[0]); },
                   [&](std::size_t) { return std::array<real, 2>{rho_i, p_i}; });
    // Start the critical flux at its choked value (the slab-start value of g is the predictor).
    nt.set_critical_flow(nt.node_index("VES"), 0, CD * gc_ideal(p_i, gam / (gam - 1) * p_i / rho_i));
    solver::Context ctx;
    jct::NetworkStepper<Net> st(ctx, nt);
    std::vector<real> U;
    long newton = 0;
    for (int k = 0; k < slabs; ++k) {
      const auto r = st.step(t_end / slabs, U);
      STDG_CHECK(r.converged());
      if (!r.converged()) {
        std::printf("  slab %d: %s\n", k, r.message.c_str());
        return;
      }
      newton += r.stats.nonlinear_iterations;
    }
    const real rho = nt.node(nt.node_index("VES")).prev[0];
    const real err = std::abs(rho - rho_exact) / rho_exact;
    std::printf("  %2d slabs: rho(1 s) %.12e, closed form %.12e, relative error %.2e (Newton/slab %.2f)\n", slabs, rho,
                rho_exact, err, static_cast<real>(newton) / slabs);
    if (prev_err > 0) STDG_CHECK(err < prev_err);  // slab-end order 2N+1 = 5: about 1/32 per halving
    prev_err = err;
  }
}

STDG_TEST(choked_open_end_discharge) {
  // Closed form: stagnation (p0, T0) of the reservoir, sonic uniform state.
  const real p0 = 2e5, T0 = 400;
  const real h0 = gam / (gam - 1) * Rgas * T0;
  const real hs = 2 * h0 / (gam + 1), cs = std::sqrt((gam - 1) * hs);
  const real ps = p0 * std::pow(hs / h0, gam / (gam - 1)), rhos = gam / (gam - 1) * ps / hs;
  std::printf("  closed form: p* %.6e, rho* %.6e, u* = c* %.6f, mass flux %.6e (rho0 c0 Gamma %.6e)\n", ps, rhos, cs,
              rhos * cs, gc_ideal(p0, h0));
  const auto nw = build(discharge_net);
  Net nt(nw, euler::ideal_gas{gam}, options());
  const euler::ideal_gas eos{gam};
  // (i) the closed form is the discrete steady state.
  nt.set_initial([&](std::size_t, real, const dg::svec<2>& a) { return euler::to_conservative(eos, rhos, cs, ps, a[0]); },
                 [&](std::size_t) { return std::array<real, 2>{rhos, ps}; });
  {
    nt.set_dt(1e-3);
    std::vector<real> U(nt.size()), Rr(nt.size()), T(nt.size()), aU(nt.size()), Tg(nt.size());
    nt.initial_guess(U);
    nt.residual(U, Rr);
    precond::NetworkMatrix J(nt.structure());
    nt.jacobian(U, J);
    for (std::size_t i = 0; i < U.size(); ++i) aU[i] = std::abs(U[i]);
    J.abs_apply(aU, T);
    solver::residual_group_max(T, nt.residual_groups(J), Tg);
    const real g = solver::rounding_bound(static_cast<long>(Net::operation_count()));
    real worst = 0;
    for (std::size_t i = 0; i < Rr.size(); ++i)
      if (Rr[i] != 0) worst = std::max(worst, std::abs(Rr[i]) / (g * Tg[i]));
    std::printf("  sonic state: max |R_i| / (gamma_n T_group(i)) %.2e\n", worst);
    STDG_CHECK(worst <= 1);
  }
  // (ii) a march from subsonic flow (u = c*/2, isentropic from the reservoir): once the
  // expansion reaches the exit, the exit star state is sonic, |u*| = c*(p*, rho^), with
  // p* above the outflow pressure (the cap of D18 (i) is active), and mass and energy leave
  // only through the open ends.
  {
    const real u = 0.5 * cs, h = h0 - 0.5 * u * u, p = p0 * std::pow(h / h0, gam / (gam - 1));
    const real rho = gam / (gam - 1) * p / h;
    nt.set_initial([&](std::size_t, real, const dg::svec<2>& a) { return euler::to_conservative(eos, rho, u, p, a[0]); },
                   [&](std::size_t) { return std::array<real, 2>{rho, p}; });
  }
  solver::Context ctx;
  jct::NetworkStepper<Net> st(ctx, nt);
  std::vector<real> U;
  const std::size_t out = nt.node_index("O");
  real sonic = 0, accepted = 0;
  for (int k = 0; k < 6; ++k) {
    const auto r = st.step(2e-4, U);
    STDG_CHECK(r.converged());
    if (!r.converged()) {
      std::printf("  slab %d: %s\n", k, r.message.c_str());
      return;
    }
    for (std::size_t kk = 0; kk < Net::gt; ++kk) {
      const auto x = nt.port_report(U, out, kk)[0];
      const real c = std::sqrt(gam * x.p / x.rho);
      STDG_CHECK(x.u < 0 && x.p > 2e4);  // outflow, above the outflow pressure
      sonic = std::max(sonic, std::abs(std::abs(x.u) - c) / c);
      // The star solve stops at the first iterate that passes its round-off test (ADR 0088 §2.1), so
      // row (M) = rho^ c (c - |u*|) of the choked branch is only known to the acceptance bound of
      // solve_star at the reported state: |M| <= |C| + |M| <= bound (PortReport::bound, the same
      // gamma_n times the sum of the magnitudes of the terms the solve tests against).
      const real m_row = std::abs(std::abs(x.u) - c) * x.rho * c;
      accepted = std::max(accepted, m_row / x.bound);
      STDG_CHECK(x.bound > 0 && m_row <= x.bound);
    }
  }
  const auto x = nt.port_report(U, out, 0)[0];
  std::printf("  6 slabs of 2e-4 s: exit u* %.6f, p* %.6e (outflow 2e4), max ||u*| - c*| / c* %.2e (%.2f of the acceptance bound)\n", x.u, x.p, sonic, accepted);
}

int main() { return stdg::test::run_all(); }
