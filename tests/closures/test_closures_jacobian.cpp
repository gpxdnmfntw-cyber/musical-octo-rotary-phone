// WP-CLOS (issue #92): exact derivatives of the closure set.
//
// (1) evaluate() with dual numbers in all 25 inputs (two phase points, the saturation point,
//     T_w) against complex-step derivatives of the same function with std::complex, at states
//     covering subcooled and saturated boiling, a wall below saturation, countercurrent flow,
//     trace phases, every boiling law, both drift models and both friction correlations.
//     Bound: 1e5 unit round-offs relative to the size of the directional derivatives of each
//     output (the convention of tests/bn): the outputs are sums of terms of very different
//     size (latent and sensible enthalpies, h ~ 1e6 J/kg times rates), so a correct
//     derivative carries the cancellation of the largest term, times the operation count; a
//     wrong derivative is wrong by O(1).
// (2) The saturation point (T9 Def. 2.2): dual derivatives in (p_1, p_2) against central
//     differences of re-solved real problems, with the bound taken from the differences
//     themselves: |D(h) - D(2h)| (the truncation error of D(2h) is four times that of D(h))
//     plus the rounding of the difference quotient, 4 eps |f| / h. IF97 pair and an analytic
//     stiffened-gas pair.

#include <cmath>
#include <cstdio>

#include "closures_test_util.hpp"

using namespace stdg;
using namespace stdg::closures;
using namespace stdg::closures::test;

namespace {

constexpr real jac_tol = 1e5 * eps;

struct Case {
  const char* name;
  inputs<real> in;
  closure_options o;
};

real check_case(const Case& c, const channel& ch) {
  const closure_set cs(c.o);
  const auto x = pack(c.in);
  // dual
  using D = dual<n_in>;
  std::array<D, n_in> xd;
  for (std::size_t j = 0; j < n_in; ++j) xd[j] = D::variable(x[j], j);
  const auto in_d = unpack(xd);
  const auto rd = evaluate(in_d.l, in_d.v, in_d.sat, in_d.Tw, ch, cs);
  STDG_CHECK(rd.status.status != euler::eos_status::invalid);
  const auto yd = outputs(rd);
  // complex step
  std::array<std::array<real, n_in>, n_out> C{};
  for (std::size_t j = 0; j < n_in; ++j) {
    std::array<cplx, n_in> z;
    for (std::size_t i = 0; i < n_in; ++i) z[i] = cplx(x[i], 0.0);
    const real h = 1e-30 * (std::abs(x[j]) > 0 ? std::abs(x[j]) : 1.0);
    z[j] = cplx(x[j], h);
    const auto in_c = unpack(z);
    const auto yc = outputs(evaluate(in_c.l, in_c.v, in_c.sat, in_c.Tw, ch, cs));
    for (std::size_t i = 0; i < n_out; ++i) C[i][j] = yc[i].imag() / h;
  }
  real worst = 0;
  for (std::size_t i = 0; i < n_out; ++i) {
    real scale = 0;
    for (std::size_t j = 0; j < n_in; ++j) scale = std::max(scale, std::abs(C[i][j] * x[j]));
    if (scale == 0) scale = 1;
    for (std::size_t j = 0; j < n_in; ++j) worst = std::max(worst, std::abs((yd[i].d[j] - C[i][j]) * x[j]) / scale);
  }
  // the real part of the dual evaluation is the real evaluation
  const auto yr = outputs(evaluate(c.in.l, c.in.v, c.in.sat, c.in.Tw, ch, cs));
  for (std::size_t i = 0; i < n_out; ++i) STDG_CHECK(yr[i] == yd[i].v);
  std::printf("  %-48s max |dual - complex step| / row scale = %.1e\n", c.name, worst);
  return worst;
}

}  // namespace

STDG_TEST(closure_jacobian_against_complex_step) {
  const channel ch{18.29e-3, 218.7};
  const real Ts = if97_saturation<real>(6.895e6, 6.895e6).T;
  std::vector<Case> cases;
  auto add = [&](const char* n, inputs<real> in, closure_options o) { cases.push_back({n, in, o}); };
  const auto G = options(boiling_law::gorenflo);
  add("subcooled boiling, Gorenflo", sg_state(0.05, Ts - 3, Ts - 0.5, 1.1, 1.4, Ts + 3.2), G);
  add("saturated boiling, alpha2 0.6, Gorenflo", sg_state(0.6, Ts + 0.02, Ts + 0.3, 1.8, 2.6, Ts + 2.9), G);
  add("saturated boiling, Thom", sg_state(0.6, Ts + 0.02, Ts + 0.3, 1.8, 2.6, Ts + 2.9), options(boiling_law::thom));
  add("saturated boiling, Jens-Lottes, pipe drift", sg_state(0.6, Ts + 0.02, Ts + 0.3, 1.8, 2.6, Ts + 2.9),
      options(boiling_law::jens_lottes, drift_model::pipe_ishii));
  add("two pressures (+0.5 bar vapour)", sg_state(0.4, Ts - 0.2, Ts + 1.0, 1.5, 2.0, Ts + 3.0, 6.895e6, 6.945e6), G);
  add("wall below saturation", sg_state(0.3, Ts - 4, Ts + 0.5, 1.2, 1.9, Ts - 1.0), G);
  add("countercurrent, laminar liquid", sg_state(0.5, Ts - 0.1, Ts + 0.2, -0.004, 1.5, Ts + 2.0), G);
  add("trace vapour (alpha2 = 1e-6)", sg_state(1e-6, Ts - 2, Ts - 1, 1.0, 1.2, Ts + 2.5), G);
  add("trace liquid (alpha1 = 1e-6)", sg_state(1 - 1e-6, Ts + 0.1, Ts + 5, 3.0, 6.0, Ts + 8.0), G);
  auto c77 = G;
  c77.friction.correlation = euler::friction_correlation::churchill_1977;
  c77.phi = 1.7;
  c77.roughness = 1e-4;
  add("Churchill 1977, Phi 1.7, rough", sg_state(0.6, Ts + 0.02, Ts + 0.3, 1.8, 2.6, Ts + 2.9), c77);
  real worst = 0;
  for (const auto& c : cases) worst = std::max(worst, check_case(c, ch));
  STDG_CHECK(worst <= jac_tol);
}

namespace {

template <class F>
void check_fd(const char* what, F&& f, real x0, real dual_d) {
  const real h = 1e-4 * std::abs(x0);
  const real d1 = (f(x0 + h) - f(x0 - h)) / (2 * h);
  const real d2 = (f(x0 + 2 * h) - f(x0 - 2 * h)) / (4 * h);
  const real bound = std::abs(d1 - d2) + 4 * eps * std::abs(f(x0)) / h;
  std::printf("  %-36s dual %.10e  FD %.10e  |diff| %.1e  bound %.1e\n", what, dual_d, d1, std::abs(dual_d - d1), bound);
  STDG_CHECK(std::abs(dual_d - d1) <= bound);
}

template <class Lq, class Vp>
void check_saturation(const char* name, const Lq& liq, const Vp& vap, real p1, real p2, real T0) {
  using D = dual<2>;
  const auto s = saturation(liq, vap, D::variable(p1, 0), D::variable(p2, 1), T0);
  auto Ts = [&](real a, real b) { return saturation(liq, vap, a, b, T0).T; };
  auto h1 = [&](real a, real b) { return saturation(liq, vap, a, b, T0).h1; };
  auto h2 = [&](real a, real b) { return saturation(liq, vap, a, b, T0).h2; };
  auto sg = [&](real a, real b) { return saturation(liq, vap, a, b, T0).sigma; };
  std::printf(" %s at p1 = %.4g, p2 = %.4g Pa: T_s = %.6f K\n", name, p1, p2, s.T.v);
  check_fd("dT_s/dp1", [&](real a) { return Ts(a, p2); }, p1, s.T.d[0]);
  check_fd("dT_s/dp2", [&](real b) { return Ts(p1, b); }, p2, s.T.d[1]);
  check_fd("dh_1s/dp1", [&](real a) { return h1(a, p2); }, p1, s.h1.d[0]);
  check_fd("dh_1s/dp2", [&](real b) { return h1(p1, b); }, p2, s.h1.d[1]);
  check_fd("dh_2s/dp1", [&](real a) { return h2(a, p2); }, p1, s.h2.d[0]);
  check_fd("dh_2s/dp2", [&](real b) { return h2(p1, b); }, p2, s.h2.d[1]);
  check_fd("dsigma/dp1", [&](real a) { return sg(a, p2); }, p1, s.sigma.d[0]);
}

}  // namespace

STDG_TEST(saturation_derivatives) {
  check_saturation("IF97 pair", if97_liquid{}, if97_vapour{}, 6.895e6, 6.945e6, 558.0);
  check_saturation("IF97 pair", if97_liquid{}, if97_vapour{}, 15.5e6, 15.5e6, 617.0);
  // an analytic stiffened-gas pair (illustrative water/steam-like constants, not a fit)
  const stiffened_gibbs liq{2.35, 1.0e9, 1816.0, -1167.0e3, 0.0};
  const stiffened_gibbs vap{1.43, 0.0, 1040.0, 2030.0e3, -23.0e3};
  const auto z = solve_saturation(liq, vap, 1e5, 1e5, 373.0);
  std::printf("  stiffened-gas pair: T_s(1 bar) = %.4f K\n", z.T);
  check_saturation("stiffened-gas pair", liq, vap, 1e5, 1.2e5, z.T);
}

// The T_w derivative of the three channels (T9 §9: part of the closure interface for WP-HS)
// against the analytic derivative of Def. 3.3 for T_w > T_s + 0:
// d/dT_w q''_1 = w_1 h_c1 (1 - psi'), q''_2: w_2 h_c2, q''_e: w_1 (m B x^(m-1) + h_c1 psi'),
// psi'(x) = x (x + 2 delta) / (x + delta)^2.
STDG_TEST(wall_temperature_derivative) {
  const channel ch{18.29e-3, 218.7};
  const real Ts = if97_saturation<real>(6.895e6, 6.895e6).T;
  const auto in = sg_state(0.4, Ts - 0.3, Ts + 0.4, 1.4, 1.9, Ts + 2.7);
  const auto o = options();
  using D = dual<1>;
  inputs<D> id;
  auto lift = [](const phase_point<real>& p) {
    phase_point<D> q;
    q.alpha = p.alpha; q.rho = p.rho; q.u = p.u; q.p = p.p; q.T = p.T; q.h = p.h; q.s = p.s;
    q.mu = p.mu; q.lambda = p.lambda; q.cp = p.cp;
    return q;
  };
  id.l = lift(in.l);
  id.v = lift(in.v);
  id.sat.T = in.sat.T; id.sat.h1 = in.sat.h1; id.sat.h2 = in.sat.h2; id.sat.sigma = in.sat.sigma;
  id.Tw = D::variable(in.Tw, 0);
  const auto r = evaluate(id.l, id.v, id.sat, id.Tw, ch, closure_set(o));
  const real x = in.Tw - Ts, dl = r.wall.delta.v;
  const real psip = x * (x + 2 * dl) / ((x + dl) * (x + dl));
  const auto c = nucleate_coefficients(o.law, in.v.p);
  const real w1 = r.wall.w1.v, hc1 = r.wall.hc1.v;
  const real d1 = w1 * hc1 * (1 - psip), d2 = r.wall.w2.v * r.wall.hc2.v;
  const real de = w1 * (c.m * nucleate_flux(c, x) / x + hc1 * psip);
  STDG_CHECK_CLOSE(r.wall.flux.to_liquid.d[0], d1, 64 * eps * w1 * hc1);
  STDG_CHECK_CLOSE(r.wall.flux.to_vapour.d[0], d2, 64 * eps * d2);
  STDG_CHECK_CLOSE(r.wall.flux.to_evaporation.d[0], de, 64 * eps * de);
  std::printf("  dq''/dT_w: liquid %.4e, vapour %.4e, evaporation %.4e W/m2K (delta %.4f K)\n", d1, d2, de, dl);
}

int main() { return stdg::test::run_all(); }
