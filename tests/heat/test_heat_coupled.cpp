// Heat structure coupled to a fluid in one KINSOL system (WP-HS, issue #96; T5 §9):
// single-pipe steady heat-up against the analytic energy balance mdot (h_out - h_in) = Q,
// exact J v against difference quotients, and the wall + fluid enthalpy balance of a
// transient (T5 Prop. 9.1) with D17 scaling and default KINSOL tolerances.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numbers>
#include <vector>

#include "eos/surrogate_a_fit.hpp"
#include "heat/test_fluid.hpp"
#include "stdg/eos/if97/if97.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/solver/scaling.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::heat;
namespace sa = stdg::eos::surrogate_a;

namespace {

constexpr real p0 = 15.5e6, T_in = 565.0, P_lin = 1.8e4, length = 1.0, area = 8.8e-5,
               mdot = 0.3, D_h = 0.0118;

const sa::entropy_eos& eos() {
  static const auto tb = sa::testing::make_liquid(2, 14e6, 17e6, 540, 615);
  static const sa::entropy_eos e(tb->view());
  return e;
}

real h_inlet() {
  return eos::if97::evaluate_pT(eos::if97::Equation::region1, p0, T_in)->props.h;
}

RadialModel rod_model() {
  Geometry g;
  g.layers.push_back({materials::uo2(), 4.1e-3, 2, 6});
  g.layers.push_back({materials::zircaloy(), 4.75e-3, 1, 4});
  Gap gap;
  gap.width = 8e-5;
  gap.h_contact = 6000;
  g.gaps.push_back(gap);
  return RadialModel(g);
}

struct Loop {
  testing::EnthalpyPipe pipe;
  HeatStructure rod;
  dg::SlabSystem sys;
  index_t ip = 0, ir = 0;
  Loop(std::size_t Nt, bool steady, std::function<real(std::size_t, real)> P)
      : pipe(eos(), 2, 4, Nt, steady, length, area, mdot, p0, h_inlet()),
        rod(rod_model(), AxialMesh::straight(length, pipe.elements(), pipe.degree()),
            {.time_degree = Nt, .steady = steady}) {
    rod.set_surface(Side::outer,
                    std::make_shared<LiquidConvection>(
                        eos(), LiquidConvection::Options{
                                   .hydraulic_diameter = D_h,
                                   .nusselt = {.correlation = TurbulentCorrelation::dittus_boelter,
                                               .prandtl_exponent = 0.4}}),
                    &pipe);
    rod.set_power({{0, 1.0}}, std::move(P));
    pipe.attach(rod, Side::outer);
    ip = sys.add(pipe);
    ir = sys.add(rod);
    pipe.set_component_index(ip);
    rod.set_component_index(ir);
  }
  void guess(std::vector<real>& U) const {
    U.assign(static_cast<std::size_t>(sys.size()), 0.0);
    pipe.initial_guess(sys.slice(std::span<real>(U), ip));
    rod.initial_guess(sys.slice(std::span<real>(U), ir));
  }
  /// KINSOL with default tolerances and D17 scaling. With `to_floor` (steady problems) the
  /// result is accepted as the new slab-start state and the solve repeated until it returns
  /// at its initial guess: the predictor residual B of ADR 0017 is then the residual of the
  /// last iterate, so the solve ends at the round-off floor 100 gamma_n T.
  int solve(solver::Context& ctx, std::vector<real>& U, bool to_floor) {
    solver::KinsolSolver kin(ctx, sys.problem({dg::SlabSystem::Preconditioner::block_jacobi, true}), {});
    int calls = 0;
    for (; calls < 8; ++calls) {
      const auto r = kin.solve(U);
      std::printf("    KINSOL: %s, Newton %ld, Krylov %ld\n", r.converged() ? "converged" : r.message.c_str(),
                  r.stats.nonlinear_iterations, r.stats.linear_iterations);
      STDG_CHECK(r.converged());
      if (!r.converged() || !to_floor) break;
      rod.accept(sys.slice(std::span<const real>(U), ir));
      pipe.accept(sys.slice(std::span<const real>(U), ip));
      if (r.stats.nonlinear_iterations == 0) break;
      guess(U);
    }
    return calls;
  }
};

}  // namespace

// The structure owns its stations (D51, ADR 0051 §1): a rod with the pipe's element boundaries
// and degree on a straight curve of the pipe's length is a coincident attachment, so its
// station positions are the pipe's nodes and its measures l_{k,j} = (h_k/2) int l_j equal the
// fluid's integral weights to rounding.
STDG_TEST(station_measures_equal_fluid_weights) {
  Loop lp(1, true, [](std::size_t, real) { return P_lin; });
  const AxialMesh& ax = lp.rod.axial();
  STDG_CHECK(ax.size() == lp.pipe.num_stations() && lp.rod.stations() == ax.size());
  STDG_CHECK(ax.begin() == 0.0 && ax.end() == ax.curve().length());
  const real gam = solver::rounding_bound(static_cast<long>(2 * lp.pipe.n1() + 4));
  real worst = 0, sum = 0;
  for (std::size_t s = 0; s < ax.size(); ++s) {
    const real w = lp.pipe.weight(s);
    STDG_CHECK(lp.rod.station_length(s) == ax.measure(s));
    worst = std::max(worst, std::abs(ax.measure(s) - w) / (gam * std::abs(w)));
    sum += ax.measure(s);
  }
  std::printf("  %zu stations: max |l_s - w_s| / (gamma_n |w_s|) = %.2e; sum l_s = %.17g m (pipe %.17g m)\n", ax.size(),
              worst, sum, length);
  STDG_CHECK(worst <= 1);
  STDG_CHECK(std::abs(sum - length) <= gam * length);
}

// Steady heat-up of a fuel rod in a 1 m pipe: mdot (h_out - h_in) = P' L.
STDG_TEST(steady_single_pipe_heatup) {
  solver::Context ctx;
  Loop lp(1, true, [](std::size_t, real) { return P_lin; });
  lp.pipe.set_uniform(h_inlet());
  lp.rod.set_uniform_temperature(620.0);
  std::vector<real> U;
  lp.guess(U);
  lp.solve(ctx, U, true);
  // D17 row magnitude T of the wall rows: with the fluid columns of the coupled assembly
  // (provided by the port, D32 §9) and the own blocks alone
  {
    const std::vector<index_t> off{0, lp.sys.offset(lp.ir), lp.sys.size()};
    const auto sc = lp.rod.compute_scaling(dg::SlabState(U, off), lp.ir);
    std::printf("  D17 scaling: U = %.4e, T = %.4e (fluid columns: %s), T_own = %.4e, S = %.4e\n", sc.U, sc.T,
                sc.fluid_columns ? "yes" : "no", sc.T_own, sc.S);
    STDG_CHECK(sc.fluid_columns && sc.T >= sc.T_own);
  }
  const auto U_p = lp.sys.slice(std::span<const real>(U), lp.ip);
  const real h_out = lp.pipe.outlet(U_p)[0];
  const real Q = P_lin * length;
  const real lhs = mdot * (h_out - h_inlet());
  // stations: element-major, CGL nodes descending in xi (node 0 is the downstream end)
  const std::size_t first = lp.pipe.n1() - 1, last = (lp.pipe.elements() - 1) * lp.pipe.n1();
  std::printf("  mdot (h_out - h_in) = %.12g W, P' L = %.12g W, relative difference %.1e\n", lhs, Q,
              std::abs(lhs - Q) / Q);
  std::printf("  outlet station: T_clad %.3f K, T_centre %.3f K; inlet station: %.3f K, %.3f K\n",
              lp.rod.surface_temperature(last, Side::outer), lp.rod.temperature(last, 0.0),
              lp.rod.surface_temperature(first, Side::outer), lp.rod.temperature(first, 0.0));
  STDG_CHECK(lp.rod.surface_temperature(last, Side::outer) > lp.rod.surface_temperature(first, Side::outer));
  // after the repeated solves the residual is at its round-off floor: the energy balance
  // holds to the rounding of the fluid enthalpy (|h| eps relative to the rise)
  STDG_CHECK_CLOSE(lhs, Q, 1e3 * std::numeric_limits<real>::epsilon() * h_out * mdot);
}

// Exact J v (both components, both directions of the coupling) against central differences.
STDG_TEST(coupled_jv) {
  for (const bool steady : {true, false}) {
    Loop lp(2, steady, [](std::size_t s, real t) { return P_lin * (1 + 0.05 * static_cast<real>(s)) * (1 + t); });
    lp.pipe.set_uniform(h_inlet());
    lp.rod.set_uniform_temperature(620.0);
    lp.pipe.set_dt(0.05);
    lp.rod.set_dt(0.05);
    std::vector<real> U;
    lp.guess(U);
    for (std::size_t k = 0; k < U.size(); ++k) U[k] *= 1 + 1e-3 * std::sin(1.7 * static_cast<real>(k));
    auto prob = lp.sys.problem({dg::SlabSystem::Preconditioner::block_jacobi, true});
    std::vector<real> v(U.size()), jv(U.size()), fp(U.size()), fm(U.size()), up(U.size()), um(U.size());
    for (std::size_t k = 0; k < U.size(); ++k) v[k] = std::cos(0.3 * static_cast<real>(k)) * std::abs(U[k]) * 1e-3;
    STDG_CHECK(prob.jac_times_vec(U, v, jv, true) == solver::CallbackStatus::ok);
    const real eps = 1e-4;
    for (std::size_t k = 0; k < U.size(); ++k) {
      up[k] = U[k] + eps * v[k];
      um[k] = U[k] - eps * v[k];
    }
    lp.sys.residual(up, fp);
    lp.sys.residual(um, fm);
    real err = 0, nrm = 0;
    for (std::size_t k = 0; k < U.size(); ++k) {
      err = std::max(err, std::abs((fp[k] - fm[k]) / (2 * eps) - jv[k]));
      nrm = std::max(nrm, std::abs(jv[k]));
    }
    std::printf("  %s: max |J v - central difference| / max |J v| = %.1e\n", steady ? "steady" : "N_t = 2", err / nrm);
    STDG_CHECK(err <= 1e-6 * nrm);
  }
}

// Transient after a 10 % power step from the steady state: wall + fluid enthalpy balance
//   dE_wall + dE_fluid = (dt/2) int [mdot (h_in - h_out) + P(t) L]_interp dtau
// holds up to the weighted residual sums (algebraic identity, T5 Prop. 7.2 + 9.1), and the
// converged slabs balance to the KINSOL tolerance.
STDG_TEST(transient_conservation) {
  solver::Context ctx;
  Loop st(1, true, [](std::size_t, real) { return P_lin; });
  st.pipe.set_uniform(h_inlet());
  st.rod.set_uniform_temperature(620.0);
  std::vector<real> U;
  st.guess(U);
  st.solve(ctx, U, true);

  const std::size_t Nt = 2;
  Loop lp(Nt, false, [](std::size_t, real) { return 1.1 * P_lin; });
  lp.rod.set_state(st.rod.state());
  lp.pipe.set_state(st.pipe.state());
  const real dt = 0.05;
  lp.rod.set_dt(dt);
  lp.pipe.set_dt(dt);
  const auto& to = lp.rod.time_ops();
  const std::size_t n1 = to.n1, nbw = lp.rod.block_size(), nw = lp.rod.wall_dofs();
  for (int slab = 0; slab < 5; ++slab) {
    lp.guess(U);
    lp.solve(ctx, U, false);
    std::vector<real> R(U.size());
    lp.sys.residual(U, R);
    const auto Up = lp.sys.slice(std::span<const real>(U), lp.ip);
    const auto Uw = lp.sys.slice(std::span<const real>(U), lp.ir);
    const auto Rp = lp.sys.slice(std::span<const real>(R), lp.ip);
    const auto Rw = lp.sys.slice(std::span<const real>(R), lp.ir);
    // weighted residual sums
    real wres = 0;
    const std::size_t nx = lp.pipe.n1();
    for (std::size_t el = 0; el < lp.pipe.elements(); ++el)
      for (std::size_t b = 0; b < n1; ++b)
        for (std::size_t a = 0; a < nx; ++a)
          wres += 0.5 * lp.pipe.dz() * to.weights[b] * detail::cheb_integral(a) * Rp[el * lp.pipe.block() + b * nx + a];
    for (std::size_t s = 0; s < lp.rod.stations(); ++s)
      for (std::size_t a = 0; a < n1; ++a)
        for (const Element& e : lp.rod.model().elements())
          wres += 2 * std::numbers::pi * lp.rod.station_length(s) * to.weights[a] * Rw[s * nbw + a * nw + e.offset];
    // energy change and boundary/source terms
    const real E0 = lp.rod.total_energy() + lp.pipe.energy();
    const auto hout = lp.pipe.outlet(Up);
    real flow = mdot * 2 * h_inlet();
    for (std::size_t b = 0; b < n1; ++b) flow -= mdot * to.weights[b] * hout[b];
    flow += 2 * 1.1 * P_lin * length;
    lp.rod.accept(Uw);
    lp.pipe.accept(Up);
    const real dE = lp.rod.total_energy() + lp.pipe.energy() - E0;
    const real balance = dE - 0.5 * dt * flow;
    std::printf("  slab %d: dE = %.6e J, inputs = %.6e J, dE - inputs = %.2e J, weighted residual = %.2e J, identity error %.1e J\n",
                slab, dE, 0.5 * dt * flow, balance, wres, balance - wres);
    STDG_CHECK(std::abs(balance - wres) <= 1e-12 * std::abs(E0));
    STDG_CHECK(std::abs(balance) <= 1e-4 * 0.5 * dt * 1.1 * P_lin * length);
  }
}

int main() { return stdg::test::run_all(); }
