// Self-tests of the steady quasi-1D nozzle references (WP L1-V).
//  * area-Mach relation: exact closed-form values for gamma = 1.4 (M = 2: 27/16, M = 1/2: 343/256) and
//    round trip to 1e-12;
//  * invariants of the full solution: mass flow, total enthalpy, isentropy, Rankine-Hugoniot
//    across the standing shock;
//  * discrete steady residual of the quasi-1D Euler equations by spectral differentiation.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

#include "stdg/cheb/runtime.hpp"
#include "stdg/verify/nozzle.hpp"
#include "stdg/verify/norms.hpp"
#include "test_util.hpp"

using namespace stdg::verify;

namespace {
const QuadraticNozzleArea kArea{1.0, 0.1, 3.0};
StagnationState air_stag() { return {StiffenedGas::ideal(1.4), 1e5, 1.2}; }
StagnationState water_stag() { return {StiffenedGas{4.4, 6e8, 0}, 1.2e7, 1000.0}; }
NozzleFlow::AreaFn area_fn() {
  return [](double s) { return kArea(s); };
}
double enthalpy0(const StagnationState& st, const Primitive& w) {
  return st.eos.energy(w.rho, w.p) + w.p / w.rho + 0.5 * w.u * w.u;
}
}  // namespace

STDG_TEST(area_mach_relation_known_values) {
  using nozzle_detail::area_ratio;
  using nozzle_detail::mach_from_area_ratio;
  // A/A*(M) for gamma = 1.4: M = 2 gives 27/16, M = 1/2 gives 343/256 (exact rationals).
  STDG_CHECK_CLOSE(area_ratio(1.4, 2.0), 1.6875, 1e-14);
  STDG_CHECK_CLOSE(area_ratio(1.4, 0.5), 1.33984375, 1e-13);
  STDG_CHECK_CLOSE(area_ratio(1.4, 1.0), 1.0, 1e-15);
  for (double g : {1.1, 1.4, 1.67, 4.4}) {
    for (double M : {1e-6, 1e-3, 0.01, 0.3, 0.999, 1.001, 1.5, 2.0, 5.0, 20.0}) {
      const double R = area_ratio(g, M);
      const double Mr = mach_from_area_ratio(g, R, M < 1);
      STDG_CHECK_CLOSE(Mr / M, 1.0, 2e-12);
    }
  }
}

STDG_TEST(subsonic_low_mach_and_invariants) {
  const auto st = air_stag();
  // virtual throat so that the inlet Mach number is 1e-3
  const double A_in = kArea(0.0);
  const double Mi = 1e-3;
  const double Astar = A_in / nozzle_detail::area_ratio(1.4, Mi);
  const auto f = NozzleFlow::subsonic(st, area_fn(), Astar);
  STDG_CHECK_CLOSE(f.mach(0.0), Mi, 1e-14);
  const double mdot = f.mass_flow();
  const double h0 = enthalpy0(st, st.at_mach(0));
  for (double s : {0.0, 0.1, 0.37, 0.5, 0.8, 1.0}) {
    const auto w = f.state(s);
    STDG_CHECK_CLOSE(w.rho * w.u * kArea(s) / mdot, 1.0, 1e-13);
    STDG_CHECK_CLOSE(enthalpy0(st, w) / h0, 1.0, 1e-13);
    STDG_CHECK_CLOSE(st.eos.adiabat(w.rho, w.p) / st.eos.adiabat(st.rho0, st.p0), 1.0, 1e-13);
    STDG_CHECK(f.mach(s) < 0.01);
  }
  std::printf("  low-Mach nozzle: p(throat)/p0 - 1 = %.6e (about -gamma/2 M^2 = %.3e)\n",
              f.state(0.5).p / st.p0 - 1, -0.7 * f.mach(0.5) * f.mach(0.5));
}

STDG_TEST(choked_flow_water_and_air) {
  for (const auto& st : {air_stag(), water_stag()}) {
    const auto f = NozzleFlow::choked(st, area_fn(), kArea.throat());
    STDG_CHECK_CLOSE(f.mach(kArea.throat()), 1.0, 1e-14);
    const auto wt = f.state(kArea.throat());
    const double c = st.eos.sound_speed(wt.rho, wt.p);
    STDG_CHECK_CLOSE(wt.u / c, 1.0, 1e-13);
    STDG_CHECK(f.mach(0.1) < 1 && f.mach(0.9) > 1);
    const double mdot = f.mass_flow();
    for (double s : {0.0, 0.3, 0.5, 0.7, 1.0}) {
      const auto w = f.state(s);
      STDG_CHECK_CLOSE(w.rho * w.u * kArea(s) / mdot, 1.0, 1e-13);
    }
    STDG_CHECK_CLOSE(f.state(0.5).rho * f.state(0.5).u * kArea(0.5) / mdot, 1.0, 1e-13);
  }
}

STDG_TEST(standing_shock_rankine_hugoniot_and_back_pressure) {
  for (const auto& st : {air_stag(), water_stag()}) {
    const double ssh = 0.8;
    const auto f = NozzleFlow::choked_with_shock(st, area_fn(), kArea.throat(), ssh);
    const double eps = 1e-12;
    const auto a = f.state(ssh - eps), b = f.state(ssh + eps);
    const double A = kArea(ssh);
    // mass, momentum, energy across the shock (A cancels in a constant-area jump)
    STDG_CHECK_CLOSE(a.rho * a.u / (b.rho * b.u), 1.0, 1e-9);
    STDG_CHECK_CLOSE((a.rho * a.u * a.u + a.p) / (b.rho * b.u * b.u + b.p), 1.0, 1e-9);
    STDG_CHECK_CLOSE(enthalpy0(st, a) / enthalpy0(st, b), 1.0, 1e-9);
    STDG_CHECK(a.u > st.eos.sound_speed(a.rho, a.p) && b.u < st.eos.sound_speed(b.rho, b.p));
    STDG_CHECK(b.p > a.p && b.rho > a.rho);
    (void)A;
    // global mass flow
    for (double s : {0.2, 0.6, 0.79, 0.81, 0.95, 1.0}) {
      const auto w = f.state(s);
      STDG_CHECK_CLOSE(w.rho * w.u * kArea(s) / f.mass_flow(), 1.0, 1e-12);
    }
    // back pressure round trip: exit pressure of this flow reproduces the shock position
    const double pb = f.state(1.0).p;
    const auto g = NozzleFlow::from_back_pressure(st, area_fn(), kArea.throat(), 1.0, pb);
    STDG_CHECK(g.regime() == NozzleRegime::choked_shock);
    STDG_CHECK_CLOSE(g.shock_position(), ssh, 1e-12);
  }
}

STDG_TEST(back_pressure_regimes) {
  const auto st = air_stag();
  const auto choked = NozzleFlow::choked(st, area_fn(), kArea.throat());
  const double p_design = choked.state(1.0).p;
  const auto sub = NozzleFlow::from_back_pressure(st, area_fn(), kArea.throat(), 1.0, 0.99e5);
  STDG_CHECK(sub.regime() == NozzleRegime::subsonic);
  STDG_CHECK_CLOSE(sub.state(1.0).p, 0.99e5, 1e-8);
  const auto d = NozzleFlow::from_back_pressure(st, area_fn(), kArea.throat(), 1.0, p_design);
  STDG_CHECK(d.regime() == NozzleRegime::choked_supersonic);
  bool threw = false;
  try {
    (void)NozzleFlow::from_back_pressure(st, area_fn(), kArea.throat(), 1.0, 0.5 * p_design);
  } catch (const stdg::contract_violation&) {
    threw = true;
  }
  STDG_CHECK(threw);
}

// Steady residual of d_s(A rho u) = 0, d_s(A(rho u^2+p)) - p A' = 0, d_s(A u (rho E + p)) = 0
// evaluated by Chebyshev differentiation of the exact fields (regions without shock).
STDG_TEST(steady_residual_spectral) {
  const auto st = air_stag();
  const auto f = NozzleFlow::choked(st, area_fn(), kArea.throat());
  // subsonic part [0.02, 0.45]; the sonic point has a sqrt-type branch in the Mach number
  // only through area_ratio(1)=1; fields are analytic in s on each side but not at s_throat.
  constexpr std::size_t N = 40;
  for (auto [a, b] : {std::pair{0.02, 0.45}, std::pair{0.55, 0.98}}) {
    std::array<double, N + 1> xi{}, m{}, q{}, e{};
    stdg::cheb::cgl_nodes(N, xi);
    std::array<double, N + 1> pa{};
    for (std::size_t k = 0; k <= N; ++k) {
      const double s = 0.5 * (a + b) + 0.5 * (b - a) * xi[k];
      const auto w = f.state(s);
      const double A = kArea(s);
      const double rE = st.eos.energy(w.rho, w.p) * w.rho + 0.5 * w.rho * w.u * w.u;
      m[k] = A * w.rho * w.u;
      q[k] = A * (w.rho * w.u * w.u + w.p);
      e[k] = A * w.u * (rE + w.p);
      pa[k] = w.p * kArea.derivative(s);
    }
    auto ddx = [&](const std::array<double, N + 1>& v) {
      std::array<double, N + 1> c{}, d{}, r{};
      stdg::cheb::values_to_coeffs(v, c);
      stdg::cheb::derivative(c, d);
      for (std::size_t k = 0; k <= N; ++k) r[k] = stdg::cheb::eval(d, xi[k]) * 2 / (b - a);
      return r;
    };
    const auto dm = ddx(m), dq = ddx(q), de = ddx(e);
    double rm = 0, rq = 0, re = 0;
    for (std::size_t k = 0; k <= N; ++k) {
      rm = std::max(rm, std::abs(dm[k]));
      rq = std::max(rq, std::abs(dq[k] - pa[k]));
      re = std::max(re, std::abs(de[k]));
    }
    const double mdot = f.mass_flow();
    std::printf("  steady residuals on [%.2f,%.2f]: mass %.2e mom %.2e energy %.2e (mdot %.3g)\n",
                a, b, rm, rq, re, mdot);
    STDG_CHECK(rm < 1e-9 * mdot);
    STDG_CHECK(rq < 1e-9 * 1e5 * kArea(0.5));
    STDG_CHECK(re < 1e-9 * mdot * 1e6);
  }
}

int main() { return stdg::test::run_all(); }
