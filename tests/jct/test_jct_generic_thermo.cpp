// Port thermodynamics for an EOS without closed forms (P1, issue #166; ADR 0068 §4):
// jct::GenericThermo over a forward EOS with a temperature and an entropy. The generic model does
// not know the closed forms; it is checked against them on the stiffened gas (water-like and
// ideal-gas parameters), whose forward EOS is given to it with its temperature and entropy:
//  * every map against the closed forms of jct::Thermo, values and exact first derivatives
//    (dual numbers), and the port kernel with each model;
//  * the counted loops: iteration counts reported, a map at its bound returns NaN and the port
//    is inadmissible (no exception), invalid inputs likewise;
//  * a KINSOL march of a network with the generic model reproduces the closed-form march.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <vector>

#include "jct_cases.hpp"
#include "stdg/jct/generic_thermo.hpp"
#include "stdg/jct/port.hpp"
#include "stdg/jct/solve.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace jct_test;
using jct::dual;

namespace {

/// The stiffened gas as a forward EOS with T = (e - q - p_inf/rho)/cv and
/// s = cv ln((p + p_inf)/rho^gamma) (consistent: T ds = de - p/rho^2 drho).
struct ThermalStiffened {
  euler::stiffened_gas g{};
  real cv = 416.0;
  [[nodiscard]] euler::eos_point pressure(real rho, real e) const noexcept { return g.pressure(rho, e); }
  [[nodiscard]] real internal_energy(real rho, real p) const noexcept { return g.internal_energy(rho, p); }
  [[nodiscard]] real temperature(real rho, real e) const noexcept { return (e - g.q - g.p_inf / rho) / cv; }
  [[nodiscard]] real entropy(real rho, real e) const noexcept {
    const real pi = (g.gamma - 1) * (rho * (e - g.q) - g.p_inf);
    return cv * std::log(pi / std::pow(rho, g.gamma));
  }
};
static_assert(jct::ThermalEos<ThermalStiffened>);
using Gen = jct::GenericThermo<ThermalStiffened>;
static_assert(jct::PortThermo<Gen>);

const ThermalStiffened water{{4.4, 6.0e8, -1.0e5}, 416.0};  // a nonzero reference energy q
const ThermalStiffened gas{{1.4, 0.0, 0.0}, 717.5};

/// Relative difference with the scale of both values (and a floor: the round-off scale).
real rel(real a, real b, real floor = 0) {
  const real s = std::abs(a) + std::abs(b) + floor;
  return s > 0 ? std::abs(a - b) / s : 0.0;
}

}  // namespace

STDG_TEST(maps_and_derivatives_match_closed_forms) {
  // Round-off level of the generic maps: an accepted inverse is at gamma_n (n the EOS count)
  // times the magnitude of its row; derivatives are lifted at that point. Allow the node count.
  const real tol = solver::rounding_bound(Gen::node_operation_count);
  struct S {
    const char* what;
    ThermalStiffened eos;
    real rho, p, u;
  };
  const S cases[] = {{"water 15.5 MPa", water, 740.0, 15.5e6, 3.0},
                     {"water 0.1 MPa", water, 990.0, 1.0e5, 0.5},
                     {"water p < 0 (D19)", water, 1000.0, -2.0e6, 0.5},
                     {"gas", gas, 1.2, 1.0e5, 80.0}};
  real worst_v = 0, worst_d = 0;  // worst_d in units of the conditioned bound below
  for (const auto& c : cases) {
    // A stiffened-gas state loses (|p| + gamma p_inf)/|p| digits in p (D19, T3): a partial that
    // is a difference of terms of the size (p + gamma p_inf)/rho is accurate to gamma_n times that.
    const real cond = (std::abs(c.p) + c.eos.g.gamma * c.eos.g.p_inf) / std::abs(c.p);
    const real tol_d = tol * cond;
    const jct::Thermo cf = jct::thermo_of(c.eos.g);
    const Gen gt(c.eos, c.rho * 1.01, c.p * 1.02 + (c.p < 0 ? 0 : 1e3));
    using D = dual<3>;
    const D rho = D::variable(c.rho, 0), p = D::variable(c.p, 1);
    const real h0 = cf.enthalpy(c.rho, c.p), H0 = h0 + 0.5 * c.u * c.u;
    const D h = D::variable(h0, 1), H = D::variable(H0, 2);
    // Pressures are compared on the round-off scale of a stiffened-gas pressure, p + p_inf. A
    // partial d_i is compared as d_i x_i (x_i the size of input i) on the scale of the value: a
    // partial that vanishes analytically is a difference of terms of that size.
    auto cmp = [&](const char* name, const D& a, const D& b, std::array<real, 3> xs, bool pressure = false) {
      const real floor = pressure ? c.eos.g.p_inf : 0.0;
      const real ev = rel(a.v, b.v, floor);
      real ed = 0;
      for (std::size_t i = 0; i < 3; ++i)
        ed = std::max(ed, std::abs(a.d[i] - b.d[i]) * xs[i] / (std::abs(a.v) + std::abs(b.v) + floor));
      worst_v = std::max(worst_v, ev);
      worst_d = std::max(worst_d, ed / tol_d);
      if (ev > tol || ed > tol_d) std::printf("    %s %s: value %.2e, derivative %.2e\n", c.what, name, ev, ed);
    };
    const real ap = std::abs(c.p) + c.eos.g.p_inf;
    const D rhoE = cf.rho_e(rho, p);
    cmp("pressure", gt.pressure(rho, rhoE), cf.pressure(rho, rhoE), {c.rho, ap, 0}, true);
    cmp("rho_e", gt.rho_e(rho, p), cf.rho_e(rho, p), {c.rho, ap, 0});
    cmp("enthalpy", gt.enthalpy(rho, p), cf.enthalpy(rho, p), {c.rho, ap, 0});
    cmp("density_ph", gt.density_ph(D::variable(c.p, 0), h), cf.density_ph(D::variable(c.p, 0), h), {ap, std::abs(h0), 0});
    cmp("sound_speed2", gt.sound_speed2(rho, p), cf.sound_speed2(rho, p), {c.rho, ap, 0});
    // The isentrope labels differ (s against k); rho on the isentrope through (rho, p) does not.
    const D p2 = D::variable(c.p * 0.97 + (c.p < 0 ? -1e5 : 0), 2);
    cmp("density on isentrope", gt.density_pk(p2, gt.isentrope(rho, p)), cf.density_pk(p2, cf.isentrope(rho, p)),
        {c.rho, ap, ap});
    cmp("stagnation_pressure", gt.stagnation_pressure(D::variable(c.p, 0), h, H),
        cf.stagnation_pressure(D::variable(c.p, 0), h, H), {ap, std::abs(h0), std::abs(H0)}, true);
    std::printf("  %s: stats calls %llu, iterations max %d mean %.2f, failures %llu\n", c.what,
                static_cast<unsigned long long>(gt.stats().calls), gt.stats().max_iterations, gt.stats().mean(),
                static_cast<unsigned long long>(gt.stats().failures));
    STDG_CHECK(gt.stats().failures == 0);
    STDG_CHECK(gt.stats().max_iterations <= gt.limits().newton);
  }
  std::printf("  generic vs closed forms: values %.2e (gamma_n %.2e); derivatives %.2e of gamma_n cond\n", worst_v,
              tol, worst_d);
  STDG_CHECK(worst_v <= tol);
  // Derivatives come from the identities at the accepted point.
  STDG_CHECK(worst_d <= 1);
}

STDG_TEST(port_kernel_with_both_models) {
  const jct::Thermo cf = jct::thermo_of(water.g);
  const Gen gt(water, 745.0, 15.5e6);
  const real tol = solver::rounding_bound(Gen::node_operation_count);
  using D = dual<7>;
  real worst_v = 0, worst_d = 0;
  for (const real us : {2.5, -2.5}) {  // node -> pipe and pipe -> node
    for (const bool open : {false, true}) {
      jct::PortData pd;
      pd.area = 0.03;
      pd.outward_sign = 1;
      pd.loss = {0.4, 0.7, 0.0, 0.0};
      pd.dphi = 3.0;
      const real rhoJ = 742.0, pJ = 15.51e6;
      const auto qv = euler::to_conservative(water.g, 741.0, 2.4, 15.49e6, pd.area);
      auto run = [&](const auto& th) {
        const D r = D::variable(rhoJ, 0), E = D::variable(cf.rho_e(rhoJ, pJ), 1);
        jct::NodeSide<D> J{};
        J.rho = r;
        J.p = th.pressure(r, E);
        J.h = th.enthalpy(r, J.p);
        const std::array<D, 3> q{D::variable(qv[0], 4), D::variable(qv[1], 5), D::variable(qv[2], 6)};
        return jct::port_point<D>(th, pd, J, D::variable(us, 2), D::variable(15.5e6, 3), q, 0.0, open);
      };
      const auto a = run(gt), b = run(cf);
      STDG_CHECK(a.valid && b.valid);
      // Partials as d_i x_i on the scale of the value (x_i the size of input i), as in the test
      // of the maps; inputs (rho_J, rho_J e_J, u*, p* + p_inf, q).
      const std::array<real, 7> xs{rhoJ, std::abs(cf.rho_e(rhoJ, pJ)), std::abs(us), 15.5e6 + water.g.p_inf,
                                   std::abs(qv[0]), std::abs(qv[1]), std::abs(qv[2])};
      auto cmp = [&](const D& x, const D& y, real scale) {
        worst_v = std::max(worst_v, std::abs(x.v - y.v) / scale);
        for (std::size_t i = 0; i < 7; ++i) worst_d = std::max(worst_d, std::abs(x.d[i] - y.d[i]) * xs[i] / scale);
      };
      const real pscale = 15.5e6 + water.g.p_inf;  // round-off scale of a stiffened-gas pressure
      cmp(a.C, b.C, pscale);
      cmp(a.M, b.M, pscale);
      // Flux scales: the mass flux, the momentum flux with p + p_inf, the energy flux.
      const std::array<real, 3> fs{std::abs(b.flux[0].v), std::abs(b.flux[1].v) + pd.area * water.g.p_inf,
                                   std::abs(b.flux[2].v)};
      for (std::size_t c = 0; c < 3; ++c) cmp(a.flux[c], b.flux[c], fs[c]);
    }
  }
  std::printf("  port rows and flux, generic vs closed forms: values %.2e, derivatives %.2e\n", worst_v, worst_d);
  // (|p| + gamma p_inf)/|p| digits are lost in a stiffened-gas pressure (D19, T3).
  const real cond = (15.5e6 + water.g.gamma * water.g.p_inf) / 15.5e6;
  STDG_CHECK(worst_v <= tol);
  STDG_CHECK(worst_d <= tol * cond);
}

STDG_TEST(counted_bound_and_invalid_inputs_return_nan) {
  // One Newton step without halving from a reference far from the state: the map cannot reach
  // its round-off level, returns NaN and counts a failure; the port is inadmissible (no
  // exception).
  jct::InverseLimits lim;
  lim.newton = 1;
  lim.halvings = 0;
  const Gen gt(gas, 0.2, 1.0e4, lim);
  const real rho = gt.density_pk(1.0e5, gt.isentrope(1.2, 1.0e5));
  std::printf("  density on an isentrope with one Newton step from a far reference: %g (failures %llu)\n", rho,
              static_cast<unsigned long long>(gt.stats().failures));
  STDG_CHECK(std::isnan(rho));
  STDG_CHECK(gt.stats().failures >= 1);
  jct::PortData pd;
  pd.area = 0.01;
  const jct::NodeSide<real> J{1.0e5, 1.4 / 0.4 * 1.0e5 / 1.2, 1.2};
  const auto q = euler::to_conservative(gas.g, 1.1, 10.0, 0.9e5, pd.area);
  const auto r = jct::port_point<real>(gt, pd, J, -10.0, 0.95e5, {q[0], q[1], q[2]});
  STDG_CHECK(!r.valid);
  // Default limits: the same evaluations succeed; invalid inputs give NaN.
  const Gen ok(gas, 0.2, 1.0e4);
  STDG_CHECK(rel(ok.density_pk(1.0e5, ok.isentrope(1.2, 1.0e5)), 1.2) <= solver::rounding_bound(Gen::node_operation_count));
  STDG_CHECK(std::isnan(ok.pressure(-1.0, 1.0e5)));
  STDG_CHECK(std::isnan(ok.rho_e(1.2, std::numeric_limits<real>::infinity())));
  STDG_CHECK(std::isnan(ok.sound_speed2(1.2, -2.0e5)));  // ideal gas: p < 0 is outside the EOS (e < 0)
  const auto r2 = jct::port_point<real>(ok, pd, J, -10.0, 0.95e5, {q[0], q[1], q[2]});
  STDG_CHECK(r2.valid);
}

namespace {

const char* pipe_net = R"(stdg-net 1
gravity 0 0 -9.80665
pipe A
  point 0 0 0
  point 4 0 1
  area const 0.03
  degree 2
  elements 3
endpipe
pipe B
  point 4 0 1
  point 8 0 1
  area const 0.02
  degree 2
  elements 3
endpipe
reservoir R A:start p=15.6e6 T=560
volume J V=0.01 z=1 A:end k_out=0.5 B:start
outflow O B:end p=15.5e6 T=560
)";

real rho_of_T(real p, real T) { return (p + water.g.p_inf) / ((water.g.gamma - 1) * water.cv * T); }

template <class Net>
std::vector<real> march(Net& nt, int slabs, real dt, long& newton) {
  const ThermalStiffened& w = water;
  nt.set_initial(
      [&](std::size_t, real, const dg::svec<2>& a) {
        return euler::to_conservative(w.g, 745.0, 0.0, 15.55e6 - 745.0 * a[1], a[0]);
      },
      [&](std::size_t j) { return std::array<real, 2>{745.0, 15.55e6 - 745.0 * nt.node(j).phi}; });
  solver::Context ctx;
  jct::NetworkStepper<Net> st(ctx, nt);
  std::vector<real> U;
  newton = 0;
  for (int k = 0; k < slabs; ++k) {
    const auto r = st.step(dt, U);
    STDG_CHECK(r.converged());
    if (!r.converged()) return {};
    newton += r.stats.nonlinear_iterations;
  }
  return U;
}

}  // namespace

STDG_TEST(network_march_with_generic_thermo) {
  constexpr std::size_t N = 2;
  using Law = dg::EulerLaw<ThermalStiffened>;
  using NetC = jct::EulerNetwork<ThermalStiffened, N, Law, jct::Thermo>;
  using NetG = jct::EulerNetwork<ThermalStiffened, N, Law, Gen>;
  const auto nw = build(pipe_net);
  jct::NetworkOptions opt;
  opt.density_from_temperature = rho_of_T;
  NetC nc(nw, water, jct::thermo_of(water.g), {}, opt);
  NetG ng(nw, water, Gen(water, 745.0, 15.55e6), {}, opt);
  long nnc = 0, nng = 0;
  const int slabs = 10;
  const auto Uc = march(nc, slabs, 2e-3, nnc);
  ng.thermo().reset_stats();
  const auto Ug = march(ng, slabs, 2e-3, nng);
  STDG_CHECK(!Uc.empty() && Uc.size() == Ug.size());
  if (Uc.empty() || Ug.size() != Uc.size()) return;
  std::vector<real> M(nc.size());
  nc.magnitude(M);
  real d = 0;
  for (std::size_t i = 0; i < Uc.size(); ++i) d = std::max(d, std::abs(Uc[i] - Ug[i]) / M[i]);
  const auto& st = ng.thermo().stats();
  std::printf("  %d slabs of 2 ms from rest: Newton %ld (closed forms) and %ld (generic); max |U_c - U_g| / U %.2e\n",
              slabs, nnc, nng, d);
  std::printf("  generic inverse maps: %llu iterated calls, mean %.2f, max %d iterations (limit %d), %llu failures\n",
              static_cast<unsigned long long>(st.calls), st.mean(), st.max_iterations, ng.thermo().limits().newton,
              static_cast<unsigned long long>(st.failures));
  // Both marches solve the same equations with KINSOL's default tolerance on the D17-scaled
  // residual (u^(1/3)): their states agree to that tolerance in units of the magnitudes U.
  STDG_CHECK(d <= solver::kinsol_default_fnormtol());
  STDG_CHECK(st.failures == 0);
  // The flow accelerates from the reservoir towards the outflow.
  const auto q = ng.pipe(1).value(1, 0.0);
  STDG_CHECK(q[1] > 0);
}

int main() { return stdg::test::run_all(); }
