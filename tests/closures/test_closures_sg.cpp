// WP-CLOS (issue #92): the evaporator resistance budget of T9 §7.2 and D36 at the SG design
// state, re-derived with the C++ closures; consistency with the WP-HS Nusselt function (#118).
//
// T9-D3 / D36 figures, in 1e-6 m^2 K/W, referred to the outer tube surface:
//   primary film 33.0, tube wall 65.4, DCD total 1/F12 132.6;
//   boiling side 23.5 (Gorenflo), 23.4 (Thom), 32.6 (Jens-Lottes);
//   fouling residual +10.7, +10.8, +1.6; U without fouling 8.20, 8.21, 7.63 kW/m^2K;
//   D36: Gorenflo +8.9 with the Gnielinski tube-side film, +5.5 with the tube conductivity
//   5 % lower as well; Jens-Lottes -0.2 and -3.6 in the same cases.
// The comparison is to the rounding of the printed value (half a unit in its last digit); the
// D36 figures are sums of rounded terms (+10.7 - 1.8 = +8.9, +8.9 - 3.4 = +5.5), so their
// comparison allows the rounding of every term. Unrounded, they are +8.8, +5.4, -0.2, -3.7.
// T9's checks evaluate the conductivity without the critical enhancement lambda_2 of R15-11
// (closures_test_util.hpp); the budget is reproduced with that conductivity and printed again
// with the full one (Gorenflo +10.9 instead of +10.7) for the record.
// Inputs as in t9_sg_budget.py: DCD F1, F4, F12, tube geometry, primary T_hot/T_cold/flow,
// the assumed tube conductivity 17.3 W/(m K) of the estimate (D36 item 5: the model uses the
// alloy 690 series of stdg::heat; the residual with it is printed for the record), the
// secondary liquid at 1.6 m/s (t9_channel, mid height) in the bundle subchannel of T9 §6.

#include <cmath>
#include <cstdio>
#include <memory>
#include <numbers>

#include "closures_test_util.hpp"
#include "eos/surrogate_a_fit.hpp"
#include "stdg/heat/materials.hpp"

using namespace stdg;
using namespace stdg::closures;
using namespace stdg::closures::test;

namespace {

constexpr real F1 = 2001.7e6, F4 = 6.895e6, F12 = 7541.0;
constexpr real AREA = 15205.0, N_TUBES = 13102, D_O = 0.01905, WALL = 0.0010668;
constexpr real T_HOT = 597.04, T_COLD = 563.71, M_PRIM = 10496.0, P_PRIM = 15.444e6;
constexpr real K_WALL = 17.3;
// t9_channel.py subchannel: triangular pitch 25.4 mm (assumed in T9), half tube per cell
const real A_SUB = std::sqrt(3.0) / 4.0 * 0.0254 * 0.0254 - std::numbers::pi * D_O * D_O / 8.0;
const real DH = 4.0 * A_SUB / (std::numbers::pi * D_O / 2.0);

bool printed_ok(const char* what, real a, real printed, real unit) {
  const bool ok = std::abs(a - printed) <= 0.5 * unit;
  std::printf("  %-58s %+9.4f  (printed %+g)%s\n", what, a, printed, ok ? "" : "  <-- outside the printed rounding");
  return ok;
}

/// Primary film resistance referred to the outer surface, with the named tube-side
/// correlation (D32: Dittus-Boelter n = 0.3 on the SG tube side; Gnielinski sensitivity).
real primary_resistance(heat::TurbulentCorrelation corr, bool enhancement) {
  const real d_i = D_O - 2 * WALL, Tm = 0.5 * (T_HOT + T_COLD);
  const auto P = if97_phase(true, 1.0, P_PRIM, Tm, 0.0, enhancement);
  const real G = M_PRIM / (N_TUBES * std::numbers::pi * d_i * d_i / 4);
  phase_point<real> Pu = P;
  Pu.u = G / P.rho;
  heat::NusseltOptions n;
  n.correlation = corr;
  n.prandtl_exponent = 0.3;
  const real h = convective_htc(Pu, d_i, n);
  std::printf("  primary: Re %.3e, Pr %.4f, h %.1f W/m2K (%s)\n", reynolds(Pu, d_i), P.mu * P.cp / P.lambda, h,
              heat::to_string(corr));
  return D_O / (d_i * h);
}

real wall_resistance(real k) { return 0.5 * D_O * std::log(D_O / (D_O - 2 * WALL)) / k; }

/// Wall superheat dT of B dT^m + h_c dT = q (the flux of the wetted wall at saturated
/// liquid, T9 Def. 3.3 with T_1 = T_s): Newton from the convective bound q/h_c, from the
/// right on a convex increasing function, stopped when an iterate no longer decreases.
real boiling_superheat(const boiling_coefficients<real>& c, real hc, real q) {
  real x = q / hc;
  for (int it = 0; it < 200; ++it) {
    const real f = nucleate_flux(c, x) + hc * x - q;
    const real fp = c.m * nucleate_flux(c, x) / x + hc;
    const real xn = x - f / fp;
    if (!(xn < x)) break;
    x = xn;
  }
  return x;
}

/// The budget with lambda with (enhancement) or without lambda_2. Without, it is the T9
/// computation (closures_test_util.hpp) and is compared with the printed figures; with, it is
/// printed for the record.
void budget(bool enhancement) {
  const bool assert_ = !enhancement;
  auto chk = [&](const char* what, real a, real printed, real unit) {
    if (assert_) {
      STDG_CHECK(printed_ok(what, a, printed, unit));
    } else {
      std::printf("  %-58s %+9.4f  (T9 with lambda_0 lambda_1 only: %+g)\n", what, a, printed);
    }
  };
  std::printf(" %s\n", enhancement ? "--- with the full R15-11 conductivity (lambda_2 included), for the record"
                                     : "--- as in T9 (lambda without lambda_2)");
  const auto sat = if97_saturation<real>(F4, F4);
  const auto L = if97_phase(true, 1.0, F4, sat.T, 1.6, enhancement);
  const real hc = convective_htc(L, DH, secondary_nusselt());
  const real q = F1 / AREA;
  std::printf("  secondary: D_h %.5f m, T_s %.4f K, h_c(1.6 m/s) %.1f W/m2K, q %.1f W/m2\n", DH, sat.T, hc, q);
  const real Rtot = 1.0 / F12;
  const real Rp = primary_resistance(heat::TurbulentCorrelation::dittus_boelter, enhancement);
  const real Rp_gn = primary_resistance(heat::TurbulentCorrelation::gnielinski, enhancement);
  const real Rw = wall_resistance(K_WALL);
  chk("DCD total 1/F12 [1e-6 m2K/W]", 1e6 * Rtot, 132.6, 0.1);
  chk("primary film, Dittus-Boelter n = 0.3", 1e6 * Rp, 33.0, 0.1);
  chk("tube wall, k = 17.3 W/mK", 1e6 * Rw, 65.4, 0.1);
  chk("Gnielinski - Dittus-Boelter primary film (D36)", 1e6 * (Rp_gn - Rp), 1.8, 0.1);
  std::printf("  Gnielinski h lower by %.2f %% (D32: 5.1 %%)\n", 100 * (1 - Rp / Rp_gn));

  struct Row {
    boiling_law law;
    real side, resid, U, resid_gn, resid_gn_k;
    bool d36;
  };
  const Row rows[] = {{boiling_law::gorenflo, 23.5, 10.7, 8.20, 8.9, 5.5, true},
                      {boiling_law::thom, 23.4, 10.8, 8.21, 0, 0, false},
                      {boiling_law::jens_lottes, 32.6, 1.6, 7.63, -0.2, -3.6, true}};
  const real Rw95 = wall_resistance(0.95 * K_WALL);
  for (const Row& r : rows) {
    const auto c = nucleate_coefficients(r.law, F4);
    const real dT = boiling_superheat(c, hc, q);
    const real Rs = dT / q;
    std::printf("  %s: wall superheat %.4f K\n", to_string(r.law), dT);
    chk("  boiling side", 1e6 * Rs, r.side, 0.1);
    chk("  fouling residual (T9 §7.2)", 1e6 * (Rtot - Rp - Rw - Rs), r.resid, 0.1);
    chk("  U without fouling [kW/m2K]", 1e-3 / (Rp + Rw + Rs), r.U, 0.01);
    if (r.d36) {
      // D36 composes these from rounded terms (residual - 1.8, then - 3.4): the comparison
      // allows the rounding of each term, half a unit of 0.1 per term (2 and 3 terms).
      chk("  residual, Gnielinski tube side (D36: 2 rounded terms)", 1e6 * (Rtot - Rp_gn - Rw - Rs), r.resid_gn, 0.2);
      chk("  residual, Gnielinski and k - 5 % (D36: 3 rounded terms)", 1e6 * (Rtot - Rp_gn - Rw95 - Rs), r.resid_gn_k,
          0.3);
    }
    // the alloy 690 series of stdg::heat at the mean tube wall temperature (D36 item 5)
    const real Tw_mean = 0.5 * (0.5 * (T_HOT + T_COLD) + sat.T);
    const real k690 = heat::materials::alloy690().k(Tw_mean);
    std::printf("    with alloy 690 (k(%.1f K) = %.3f W/mK): residual %+.2f\n", Tw_mean, k690,
                1e6 * (Rtot - Rp - wall_resistance(k690) - Rs));
  }
  // D36: Gorenflo is the law of the M2 gate and its residual is positive in every case;
  // Jens-Lottes is not admissible for the gate (negative residual in the D36 cases).
  const real Rs_g = boiling_superheat(nucleate_coefficients(boiling_law::gorenflo, F4), hc, q) / q;
  const real Rs_j = boiling_superheat(nucleate_coefficients(boiling_law::jens_lottes, F4), hc, q) / q;
  std::printf("  worst D36 case: Gorenflo %+.2f, Jens-Lottes %+.2f\n", 1e6 * (Rtot - Rp_gn - Rw95 - Rs_g),
              1e6 * (Rtot - Rp_gn - Rw95 - Rs_j));
  STDG_CHECK(Rtot - Rp_gn - Rw95 - Rs_g > 0);
  STDG_CHECK(Rtot - Rp_gn - Rw95 - Rs_j < 0);
}

}  // namespace

STDG_TEST(evaporator_resistance_budget) {
  budget(false);
  budget(true);
}

// The wall closure uses #118's Nusselt function: for a liquid state of the EOS surrogate A,
// convective_htc with the properties of heat::liquid_state equals
// heat::LiquidConvection::htc bit for bit, with its derivatives (same operations).
STDG_TEST(consistent_with_wp_hs_nusselt) {
  namespace sa = stdg::eos::surrogate_a;
  const auto tb = sa::testing::make_liquid(2, 14e6, 17e6, 540, 610);
  const sa::entropy_eos eos(tb->view());
  const real D = 0.0118;
  for (const auto corr : {heat::TurbulentCorrelation::dittus_boelter, heat::TurbulentCorrelation::gnielinski})
    for (const real u : {0.0, 0.002, 0.02, 1.0, 5.0}) {
      const auto st = eos::if97::evaluate_pT(eos::if97::Equation::region1, 15.5e6, 575.0);
      const real rho = st->props.rho, e = st->props.u;
      std::array<heat::dual<3>, 3> y{heat::dual<3>(rho), heat::dual<3>(rho * u), heat::dual<3>(rho * (e + 0.5 * u * u))};
      for (std::size_t k = 0; k < 3; ++k) y[k].d[k] = 1;
      heat::NusseltOptions n;
      n.correlation = corr;
      n.prandtl_exponent = 0.4;
      const heat::LiquidConvection lc(eos, {.hydraulic_diameter = D, .nusselt = n});
      const auto h_hs = lc.htc<heat::dual<3>>(std::span<const heat::dual<3>>(y));
      const auto Ls = heat::liquid_state<heat::dual<3>>(eos, std::span<const heat::dual<3>>(y));
      phase_point<heat::dual<3>> ph;
      ph.rho = Ls.rho;
      ph.u = Ls.u;
      ph.mu = Ls.mu;
      ph.lambda = Ls.lambda;
      ph.cp = Ls.cp;
      const auto h = convective_htc(ph, D, n);
      bool same = h.v == h_hs.v;
      for (std::size_t k = 0; k < 3; ++k) same = same && h.d[k] == h_hs.d[k];
      STDG_CHECK(same);
      if (u == 0.0) {
        // T9 (R-S) via review B3(a): dNu/dRe(0) = 0, so dh_c/d(rho u) = 0 at rest
        STDG_CHECK(h.d[1] == 0.0);
      }
    }
}

int main() { return stdg::test::run_all(); }
