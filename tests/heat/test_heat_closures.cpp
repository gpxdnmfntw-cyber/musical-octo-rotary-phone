// Wall heat-transfer closures and water transport properties (WP-HS, issue #96):
// IAPWS check tables, single-phase liquid convection with the EOS surrogate A, exact
// derivatives (complex step vs. dual numbers), smoothness of the laminar/turbulent blend.

#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>
#include <vector>

#include "eos/surrogate_a_fit.hpp"
#include "stdg/eos/if97/if97.hpp"
#include "stdg/heat/closure.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::heat;
namespace sa = stdg::eos::surrogate_a;

// IAPWS R12-08 Table 4 (industrial mu_2 = 1 is exact for these points, outside the
// critical region): mu in micro Pa s.
STDG_TEST(iapws_viscosity_table4) {
  const real pts[][3] = {{298.15, 998.0, 889.735100}, {298.15, 1200.0, 1437.649467},
                         {373.15, 1000.0, 307.883622}, {433.15, 1.0, 14.538324},
                         {873.15, 600.0, 77.430195}, {1173.15, 400.0, 64.154608}};
  for (const auto& p : pts) {
    const real mu = water::viscosity(p[1], p[0]) * 1e6;
    std::printf("  mu(%.2f K, %.0f kg/m^3) = %.6f (table %.6f) micro Pa s\n", p[0], p[1], mu, p[2]);
    STDG_CHECK_CLOSE(mu, p[2], 5e-7 * p[2]);
  }
}

// IAPWS R15-11 Table 4 (lambda_0 lambda_1, no critical enhancement) and Table 7 (industrial
// formulation with the enhancement, given cp, cv, (d rho/d p)_T and mu).
STDG_TEST(iapws_conductivity_tables) {
  const real pts[][3] = {{298.15, 0.0, 18.4341883}, {298.15, 998.0, 607.712868},
                         {298.15, 1200.0, 799.038144}, {873.15, 0.0, 79.1034659}};
  for (const auto& p : pts) {
    const real Tr = p[0] / water::T_star, Dr = p[1] / water::rho_star;
    const real lam = water::lambda0(Tr) * water::lambda1(Tr, Dr);
    std::printf("  lambda0 lambda1(%.2f K, %.0f kg/m^3) = %.7f (table %.7f) mW/(m K)\n", p[0], p[1], lam, p[2]);
    STDG_CHECK_CLOSE(lam, p[2], 5e-8 * p[2]);
  }
  // Table 7, first row: T = 620 K, p = 20 MPa
  const water::ThermoInputs<real> in{613.227777, 620.0, 7634.33705, 3037.93441, 5.20937820e-6};
  const real lam = water::conductivity(in) * 1e3;
  std::printf("  lambda(620 K, 20 MPa) = %.6f (table 481.485195) mW/(m K)\n", lam);
  STDG_CHECK_CLOSE(lam, 481.485195, 5e-7 * 481.485195);
  STDG_CHECK_CLOSE(water::viscosity(613.227777, 620.0) * 1e6, 70.9051068, 5e-7 * 70.9051068);
}

namespace {

struct Fixture {
  std::unique_ptr<sa::testing::owned_table> tb;
  std::unique_ptr<sa::entropy_eos> eos;
  Fixture() {
    tb = sa::testing::make_liquid(2, 14e6, 17e6, 540, 610);
    eos = std::make_unique<sa::entropy_eos>(tb->view());
  }
};
const Fixture& F() {
  static const Fixture f;
  return f;
}

/// Liquid conserved state (rho, rho u, rho E) at (p, T, u) from IF97.
std::array<real, 3> state(real p, real T, real u) {
  const auto st = eos::if97::evaluate_pT(eos::if97::Equation::region1, p, T);
  const real rho = st->props.rho, e = st->props.u;
  return {rho, rho * u, rho * (e + 0.5 * u * u)};
}

}  // namespace

// PWR channel state: the closure's liquid state against IF97 and its HTC against the
// correlation evaluated with IF97 properties.
STDG_TEST(liquid_convection_pwr_state) {
  const real p = 15.5e6, T = 580.0, u = 5.0, D = 0.0118;
  const auto y = state(p, T, u);
  const auto L = liquid_state<real>(*F().eos, y);
  const auto ref = eos::if97::evaluate_pT(eos::if97::Equation::region1, p, T)->props;
  std::printf("  T %.6f (IF97 %.6f), cp %.3f (IF97 %.3f), mu %.6e, lambda %.6f, Pr %.4f\n", L.T, T,
              L.cp, ref.cp, L.mu, L.lambda, L.mu * L.cp / L.lambda);
  STDG_CHECK(L.valid);
  STDG_CHECK_CLOSE(L.T, T, 1e-4);
  STDG_CHECK_CLOSE(L.cp, ref.cp, 1e-4 * ref.cp);
  for (const auto corr : {TurbulentCorrelation::dittus_boelter, TurbulentCorrelation::gnielinski}) {
    const LiquidConvection c(*F().eos, {.hydraulic_diameter = D, .correlation = corr,
                                        .prandtl_exponent = 0.4, .multiplier = 1.0});
    const real Re = L.rho * u * D / L.mu, Pr = L.mu * L.cp / L.lambda;
    real Nu = 0;
    if (corr == TurbulentCorrelation::dittus_boelter) {
      Nu = 0.023 * std::pow(Re, 0.8) * std::pow(Pr, 0.4);
    } else {
      const real f = std::pow(0.79 * std::log(Re) - 1.64, -2.0);
      Nu = f / 8 * (Re - 1000) * Pr / (1 + 12.7 * std::sqrt(f / 8) * (std::pow(Pr, 2.0 / 3.0) - 1));
    }
    const real h = c.htc<real>(y);
    std::printf("  %s: Re %.4e, Nu %.3f, h %.1f W/(m^2 K)\n",
                corr == TurbulentCorrelation::dittus_boelter ? "Dittus-Boelter" : "Gnielinski", Re, Nu, h);
    STDG_CHECK_CLOSE(h, Nu * L.lambda / D, 1e-12 * h);
    const auto q = c.eval(T + 20.0, std::span<const real>(y), 0.0);
    STDG_CHECK_CLOSE(q.total(), h * (T + 20 - L.T), 1e-12 * h * 20);
  }
}

// dq''/d(T_s, y) by dual numbers equals the complex-step derivative.
STDG_TEST(closure_derivatives) {
  const real D = 0.0118;
  for (const real u : {0.002, 0.02, 1.0, 5.0}) {  // laminar, blend, turbulent
    const auto y = state(15.5e6, 575.0, u);
    for (const auto corr : {TurbulentCorrelation::dittus_boelter, TurbulentCorrelation::gnielinski}) {
      const LiquidConvection c(*F().eos, {.hydraulic_diameter = D, .correlation = corr,
                                          .prandtl_exponent = 0.4, .multiplier = 1.0});
      const real Ts = 600.0;
      std::array<dualc, 3> yd;
      for (std::size_t k = 0; k < 3; ++k) {
        yd[k] = dualc(y[k]);
        yd[k].d[k + 1] = 1;
      }
      dualc Td(Ts);
      Td.d[0] = 1;
      const auto qd = c.eval(Td, std::span<const dualc>(yd), 0.0).total();
      real err = 0;
      for (std::size_t k = 0; k < 4; ++k) {
        std::array<cplx, 3> yc{y[0], y[1], y[2]};
        cplx Tc(Ts);
        const real hstep = 1e-30 * (k == 0 ? Ts : std::abs(y[k - 1]));
        if (k == 0) Tc += cplx(0, hstep); else yc[k - 1] += cplx(0, hstep);
        const real cs = c.eval(Tc, std::span<const cplx>(yc), 0.0).total().imag() / hstep;
        err = std::max(err, std::abs(cs - qd.d[k]) / std::abs(qd.d[k]));
      }
      std::printf("  u = %5.3f m/s, %s: Re %.3e, max relative |dual - complex step| = %.1e\n", u,
                  corr == TurbulentCorrelation::dittus_boelter ? "DB" : "Gn",
                  c.reynolds(liquid_state<real>(*F().eos, y)), err);
      STDG_CHECK(err <= 1e-10);
    }
  }
}

// Nu is continuous with continuous derivative across the blend ends (S7 is C^3).
STDG_TEST(blend_smoothness) {
  const LiquidConvection c(*F().eos, {.hydraulic_diameter = 0.01});
  for (const real Re0 : {LiquidConvection::re_laminar, LiquidConvection::re_turbulent}) {
    const real d = 1e-7 * Re0;
    dual1 a(Re0 - d), b(Re0 + d);
    a.d[0] = b.d[0] = 1;
    const auto na = c.nusselt(a, dual1(1.0)), nb = c.nusselt(b, dual1(1.0));
    std::printf("  Re = %.0f: Nu %.10f | %.10f, dNu/dRe %.6e | %.6e\n", Re0, na.v, nb.v, na.d[0], nb.d[0]);
    STDG_CHECK_CLOSE(na.v, nb.v, 1e-6 * na.v);
    STDG_CHECK_CLOSE(na.d[0], nb.d[0], 1e-6 * std::max(std::abs(na.d[0]), 1e-12) + 1e-12);
  }
}

int main() { return stdg::test::run_all(); }
