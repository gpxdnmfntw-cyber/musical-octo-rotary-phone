// Steady radial conduction against analytic solutions (WP-HS, issue #96; T5 §5, §10 (iii),
// (iv)): solid cylinder with uniform source, annulus with Robin surfaces (series
// resistance), fuel/gap/clad with temperature-dependent conductivity (Kirchhoff transform).

#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "heat/heat_test_util.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::heat;

namespace {

HeatStructure steady_structure(Geometry g) {
  return HeatStructure(RadialModel(std::move(g)), testing::straight_stations(2), {.time_degree = 1, .steady = true});
}

std::vector<real> solve(HeatStructure& hs, real T0) {
  hs.set_uniform_temperature(T0);
  std::vector<real> W(static_cast<std::size_t>(hs.size()));
  hs.initial_guess(W);
  const int it = testing::newton(hs, W);
  STDG_CHECK(it > 0);
  hs.accept(W);
  return W;
}

}  // namespace

// Rod with uniform source and Robin surface: T = Tf + qR/(2h) + q(R^2 - r^2)/(4k) is
// quadratic in s = r^2 (exact for the axis element of any degree) and quadratic in r (exact
// for the r-form elements of degree >= 2).
STDG_TEST(rod_uniform_source) {
  const real R = 4.1e-3, k = 3.0, q = 3e8, h = 3e4, Tf = 580;
  auto exact = [&](real r) { return Tf + q * R / (2 * h) + q * (R * R - r * r) / (4 * k); };
  for (const auto& [ne, N] : {std::pair<std::size_t, std::size_t>{1, 1}, {1, 4}, {3, 2}, {3, 6}}) {
    Geometry g;
    g.layers.push_back({materials::constant(k, 3e6), R, ne, N});
    auto hs = steady_structure(g);
    hs.set_surface(Side::outer, std::make_shared<Robin>(h, Tf));
    hs.set_volumetric_source([&](std::size_t, std::size_t, real, real) { return q; });
    solve(hs, 600);
    real err = 0;
    for (int i = 0; i <= 40; ++i) {
      const real r = R * i / 40.0;
      err = std::max(err, std::abs(hs.temperature(0, r) - exact(r)));
    }
    std::printf("  rod, %zu element(s), N = %zu: max |T - T_exact| = %.2e K (T_center %.3f K)\n", ne, N,
                err, exact(0));
    STDG_CHECK(err <= 64 * std::numeric_limits<real>::epsilon() * exact(0));
  }
}

// Pipe wall with Robin data on both sides: heat flow per radian
//   Q = (T_i - T_o) / (1/(r_i h_i) + ln(r_o/r_i)/k + 1/(r_o h_o)),
// profile T = T_wi - (Q/k) ln(r/r_i). Spectral convergence in N, one or two elements.
STDG_TEST(annulus_series_resistance) {
  const real ri = 0.35, ro = 0.40, k = 16, hi = 2e4, Ti = 560, ho = 10, To = 300;
  const real Q = (Ti - To) / (1 / (ri * hi) + std::log(ro / ri) / k + 1 / (ro * ho));
  const real Twi = Ti - Q / (ri * hi);
  auto exact = [&](real r) { return Twi - Q / k * std::log(r / ri); };
  real prev = 1e300;
  for (std::size_t N : {1u, 2u, 3u, 4u, 6u, 8u, 10u}) {
    Geometry g;
    g.r_inner = ri;
    g.layers.push_back({materials::constant(k, 4e6), ro, 1, N});
    auto hs = steady_structure(g);
    hs.set_surface(Side::inner, std::make_shared<Robin>(hi, Ti));
    hs.set_surface(Side::outer, std::make_shared<Robin>(ho, To));
    const auto W = solve(hs, 400);
    real err = 0;
    for (int i = 0; i <= 40; ++i) {
      const real r = ri + (ro - ri) * i / 40.0;
      err = std::max(err, std::abs(hs.temperature(0, r) - exact(r)));
    }
    testing::OneComponent oc(W.size());
    hs.set_component_index(0);
    WallFlux<real> fi[1], fo[1];
    hs.surface_flux(oc.of(W), 0, Side::inner, fi);
    hs.surface_flux(oc.of(W), 0, Side::outer, fo);
    const real qi = -ri * fi[0].total(), qo = ro * fo[0].total();
    std::printf("  annulus N = %2zu: max |T - T_exact| = %.2e K, Q_in = %.12g, Q_out = %.12g, Q = %.12g W/rad/m\n",
                N, err, qi, qo, Q);
    // discrete balance: what enters at r_i leaves at r_o (T5 Prop. 7.2, steady), to the
    // rounding of the surface terms r_i h_i T (the size of the residual entries)
    STDG_CHECK_CLOSE(qi, qo, 64 * std::numeric_limits<real>::epsilon() * ri * hi * Ti);
    if (N >= 2) STDG_CHECK(err < prev);
    prev = err;
    if (N == 10) {
      STDG_CHECK(err <= 1e-9);
      STDG_CHECK_CLOSE(qi, Q, 1e-10 * Q);
    }
  }
}

// Fuel (k = 1/(A + B T), uniform source) / gap (constant conductance) / clad (k = c0 + c1 T),
// Robin outer surface. Kirchhoff transform U = int k dT gives the exact solution:
//   clad U(r) = U_co + Q ln(r_co / r),  fuel U(r) = U_s + q (R_f^2 - r^2)/4,  Q = q R_f^2/2.
STDG_TEST(fuel_gap_clad_kirchhoff) {
  const real A = 0.0375, B = 2.165e-4, c0 = 10.0, c1 = 0.012;
  const real Rf = 4.1e-3, wg = 8e-5, rci = Rf + wg, rco = 4.75e-3, hg = 5000, h = 3.5e4, Tf = 580,
             q = 4e8;
  const Material fuel("fuel k=1/(A+BT)", 250, 3000, [&](real T) { return 1 / (A + B * T); },
                      [](real) { return 3e6; });
  const Material clad("clad k=c0+c1T", 250, 1500, [&](real T) { return c0 + c1 * T; },
                      [](real) { return 2e6; });
  const real Qr = q * Rf * Rf / 2;
  const real Tco = Tf + Qr / (rco * h);
  auto Uc = [&](real T) { return c0 * T + 0.5 * c1 * T * T; };
  auto Tc_of = [&](real U) { return (-c0 + std::sqrt(c0 * c0 + 2 * c1 * U)) / c1; };
  auto clad_T = [&](real r) { return Tc_of(Uc(Tco) + Qr * std::log(rco / r)); };
  const real Tci = clad_T(rci);
  const real Tfs = Tci + Qr / (Rf * hg);
  auto Uf = [&](real T) { return std::log(A + B * T) / B; };
  auto fuel_T = [&](real r) { return (std::exp(B * (Uf(Tfs) + q * (Rf * Rf - r * r) / 4)) - A) / B; };
  std::printf("  exact: T_center %.6f, T_fuel_surface %.6f, T_clad_in %.6f, T_clad_out %.6f K\n",
              fuel_T(0), Tfs, Tci, Tco);
  real prev = 1e300;
  for (std::size_t N : {3u, 4u, 6u, 8u, 10u}) {
    Geometry g;
    g.layers.push_back({fuel, Rf, 2, N});
    g.layers.push_back({clad, rco, 1, N});
    g.gaps.push_back(Gap{.width = wg, .h_contact = hg, .gas = {}, .emissivity_inner = 0, .emissivity_outer = 0});
    auto hs = steady_structure(g);
    hs.set_surface(Side::outer, std::make_shared<Robin>(h, Tf));
    hs.set_volumetric_source(
        [&](std::size_t, std::size_t layer, real, real) { return layer == 0 ? q : 0.0; });
    solve(hs, 700);
    real err = 0;
    for (int i = 0; i <= 40; ++i) {
      const real rf = Rf * i / 40.0, rc = rci + (rco - rci) * i / 40.0;
      err = std::max(err, std::abs(hs.temperature(0, rf) - fuel_T(rf)));
      err = std::max(err, std::abs(hs.temperature(0, rc) - clad_T(rc)));
    }
    std::printf("  fuel/gap/clad N = %2zu: max |T - T_exact| = %.2e K\n", N, err);
    STDG_CHECK(err < prev);
    prev = err;
  }
  STDG_CHECK(prev <= 1e-9);
}

int main() { return stdg::test::run_all(); }
