// Wall heat-transfer closures (WP-HS, issue #96; D32): the water transport adaptor,
// single-phase liquid convection with the EOS surrogate A, the exported Nusselt function
// (declared inputs, no default correlation, monotonicity check and dNu/dRe >= 0), exact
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

namespace ia = stdg::eos::transport::iapws;

namespace {
template <class F>
bool throws(F&& f) {
  try {
    f();
  } catch (const contract_violation&) {
    return true;
  }
  return false;
}
}  // namespace

#define STDG_CHECK_THROWS(expr) STDG_CHECK(throws([&] { (void)(expr); }))

// The heat closures take the water transport properties from stdg::eos::transport only
// (D32 §7): WaterTransport equals the IAPWS formulas (the R12-08/R15-11 check tables are
// tested in tests/eos/test_transport.cpp) to round-off, for real and dual arguments.
STDG_TEST(water_transport_adaptor) {
  const WaterTransport& w = water_transport();
  real worst_mu = 0, worst_lam = 0, worst_d = 0;
  for (const real T : {300.0, 450.0, 560.0, 600.0, 620.0})
    for (const real p : {1e6, 7e6, 15.5e6, 20e6}) {
      const auto st = eos::if97::evaluate_pT(eos::if97::Equation::region1, p, T);
      if (!st) continue;
      const auto& P = st->props;
      const real mu = w.viscosity(P.rho, T), mu_ref = ia::viscosity(P.rho, T);
      worst_mu = std::max(worst_mu, std::abs(mu / mu_ref - 1));
      const ia::thermo_inputs in{P.rho, T, P.cp, P.cv, 5e-7 + 1e-9 * (T - 300.0), mu_ref};
      const real lam = w.conductivity(in), lam_ref = ia::conductivity(in);
      worst_lam = std::max(worst_lam, std::abs(lam / lam_ref - 1));
      // dual: d mu/d rho, d mu/d T against the complex step of the IAPWS formula
      dual<2> rd(P.rho), Td(T);
      rd.d[0] = 1;
      Td.d[1] = 1;
      const auto md = w.viscosity(rd, Td);
      const real h = 1e-30;
      const real cr = ia::viscosity(cplx(P.rho, h * P.rho), cplx(T)).imag() / (h * P.rho);
      const real cT = ia::viscosity(cplx(P.rho), cplx(T, h * T)).imag() / (h * T);
      worst_d = std::max({worst_d, std::abs(md.d[0] / cr - 1), std::abs(md.d[1] / cT - 1)});
    }
  std::printf("  max relative |adaptor - IAPWS|: mu %.1e, lambda %.1e, d mu %.1e\n", worst_mu, worst_lam, worst_d);
  STDG_CHECK(worst_mu < 1e-12 && worst_lam < 1e-12 && worst_d < 1e-10);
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
    const LiquidConvection c(*F().eos, {.hydraulic_diameter = D,
                                        .nusselt = {.correlation = corr, .prandtl_exponent = 0.4}});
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
      const LiquidConvection c(*F().eos, {.hydraulic_diameter = D,
                                          .nusselt = {.correlation = corr, .prandtl_exponent = 0.4}});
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

// Nu is continuous with continuous derivatives across the blend ends (S7 is C^3).
STDG_TEST(blend_smoothness) {
  for (const auto corr : {TurbulentCorrelation::dittus_boelter, TurbulentCorrelation::gnielinski}) {
    const NusseltOptions o{.correlation = corr, .prandtl_exponent = 0.4};
    for (const real Re0 : {o.re_laminar, o.re_turbulent}) {
      const real d = 1e-7 * Re0;
      dual<1> a(Re0 - d), b(Re0 + d);
      a.d[0] = b.d[0] = 1;
      const auto na = nusselt(a, dual<1>(1.0), o), nb = nusselt(b, dual<1>(1.0), o);
      std::printf("  %s, Re = %.0f: Nu %.10f | %.10f, dNu/dRe %.6e | %.6e\n", to_string(corr), Re0, na.v, nb.v,
                  na.d[0], nb.d[0]);
      STDG_CHECK_CLOSE(na.v, nb.v, 1e-6 * na.v);
      STDG_CHECK_CLOSE(na.d[0], nb.d[0], 1e-6 * std::max(std::abs(na.d[0]), 1e-12) + 1e-12);
    }
  }
}

// The Nusselt function is a free templated function of (Re, Pr, options), with Nu_lam and the
// transition bounds as inputs; real, complex and dual evaluations agree, and the declared
// inputs are used (D32 §2).
STDG_TEST(nusselt_free_function) {
  NusseltOptions o{.correlation = TurbulentCorrelation::dittus_boelter, .prandtl_exponent = 0.3};
  STDG_CHECK(nusselt(100.0, 1.0, o) == 48.0 / 11.0);
  STDG_CHECK_CLOSE(nusselt(2e4, 1.5, o), 0.023 * std::pow(2e4, 0.8) * std::pow(1.5, 0.3), 1e-14 * 100);
  o.nu_laminar = 3.66;
  o.re_laminar = 3000;
  o.re_turbulent = 8000;
  STDG_CHECK(nusselt(2999.0, 1.0, o) == 3.66);
  STDG_CHECK_CLOSE(nusselt(8000.0, 1.0, o), 0.023 * std::pow(8000.0, 0.8), 1e-13 * 40);
  const real Re = 5200, Pr = 1.1;
  dual<2> Rd(Re), Pd(Pr);
  Rd.d[0] = 1;
  Pd.d[1] = 1;
  const auto nd = nusselt(Rd, Pd, o);
  const real h = 1e-30;
  const real cR = nusselt(cplx(Re, h * Re), cplx(Pr), o).imag() / (h * Re);
  const real cP = nusselt(cplx(Re), cplx(Pr, h * Pr), o).imag() / (h * Pr);
  std::printf("  Nu(5200, 1.1) = %.12f, dNu/dRe %.6e (cs %.6e), dNu/dPr %.6e (cs %.6e)\n", nd.v, nd.d[0], cR,
              nd.d[1], cP);
  STDG_CHECK_CLOSE(nd.v, nusselt(Re, Pr, o), 1e-14 * nd.v);
  STDG_CHECK_CLOSE(nd.d[0], cR, 1e-12 * std::abs(cR));
  STDG_CHECK_CLOSE(nd.d[1], cP, 1e-12 * std::abs(cP));
}

// No default correlation: an unnamed correlation or a Dittus-Boelter surface without its
// exponent is rejected (D32 §1).
STDG_TEST(correlation_must_be_named) {
  STDG_CHECK_THROWS(validate(NusseltOptions{}));
  STDG_CHECK_THROWS(validate(NusseltOptions{.correlation = TurbulentCorrelation::dittus_boelter}));
  STDG_CHECK_THROWS(LiquidConvection(*F().eos, {.hydraulic_diameter = 0.01}));
  STDG_CHECK_THROWS(validate(NusseltOptions{.correlation = TurbulentCorrelation::gnielinski, .re_laminar = 1e4,
                                            .re_turbulent = 5e3}));
  validate(NusseltOptions{.correlation = TurbulentCorrelation::gnielinski});
}

// Monotonicity (D32 §2): for the declared options, dNu/dRe >= 0 on a dense (Re, Pr) grid for
// both correlations and both Dittus-Boelter exponents, checked independently of
// check_nusselt (finer grid, central differences of the real function and the dual slope);
// check_nusselt agrees, and options that make Nu decrease (Nu_lam above Nu_turb(Re_lam)) are
// reported non-monotone and rejected by LiquidConvection.
STDG_TEST(nusselt_monotone_in_reynolds) {
  for (const auto& o : {NusseltOptions{.correlation = TurbulentCorrelation::dittus_boelter, .prandtl_exponent = 0.4},
                        NusseltOptions{.correlation = TurbulentCorrelation::dittus_boelter, .prandtl_exponent = 0.3},
                        NusseltOptions{.correlation = TurbulentCorrelation::gnielinski}}) {
    real min_slope = 1e300, min_step = 1e300;
    for (int i = 0; i <= 64; ++i) {
      const real Pr = 0.7 * std::pow(14.0 / 0.7, i / 64.0);
      real prev = nusselt(0.0, Pr, o);
      for (int j = 1; j <= 4000; ++j) {
        const real Re = 2e4 * j / 4000.0;
        const real n = nusselt(Re, Pr, o);
        min_step = std::min(min_step, n - prev);
        prev = n;
        dual<1> Rd(Re);
        Rd.d[0] = 1;
        min_slope = std::min(min_slope, nusselt(Rd, dual<1>(Pr), o).d[0]);
      }
    }
    const NusseltCheck c = check_nusselt(o, 0.7, 14.0);
    std::printf("  %s (n = %.1f): min dNu/dRe %.3e, min step %.3e; check_nusselt: monotone %d, margin %.3f, "
                "min slope %.3e\n",
                to_string(o.correlation), o.prandtl_exponent, min_slope, min_step, c.monotone, c.min_margin,
                c.min_slope);
    STDG_CHECK(min_slope >= 0 && min_step >= 0);
    STDG_CHECK(c.monotone);
  }
  const NusseltOptions bad{.correlation = TurbulentCorrelation::dittus_boelter, .prandtl_exponent = 0.4,
                           .nu_laminar = 30.0};
  const NusseltCheck c = check_nusselt(bad, 0.7, 14.0);
  std::printf("  Nu_lam = 30: monotone %d, margin %.3f, min slope %.3e\n", c.monotone, c.min_margin, c.min_slope);
  STDG_CHECK(!c.monotone && c.min_margin < 0 && c.min_slope < 0);
  STDG_CHECK_THROWS(LiquidConvection(*F().eos, {.hydraulic_diameter = 0.01, .nusselt = bad}));
  const LiquidConvection ok(*F().eos, {.hydraulic_diameter = 0.0118,
                                       .nusselt = {.correlation = TurbulentCorrelation::dittus_boelter,
                                                   .prandtl_exponent = 0.4}});
  std::printf("  %s\n", ok.report().c_str());
  STDG_CHECK(ok.monotonicity().monotone);
}

int main() { return stdg::test::run_all(); }
