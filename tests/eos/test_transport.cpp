// Transport properties of water (WP-FRIC #85, shared with WP-HS #96): IAPWS R12-08 viscosity
// and R15-11 thermal conductivity against the verification tables of the releases; Chebyshev
// surrogates against the reference equations; composition with the candidate-(A) EOS.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <random>
#include <array>
#include <vector>

#include "eos/surrogate_a_fit.hpp"
#include "stdg/eos/if97/if97.hpp"
#include "stdg/eos/transport/euler_adapter.hpp"
#include "stdg/eos/transport/transport.hpp"
#include "stdg/euler/dual.hpp"
#include "test_util.hpp"

using namespace stdg;
namespace tr = stdg::eos::transport;
namespace ia = stdg::eos::transport::iapws;
using cplx = std::complex<real>;

namespace {
constexpr real u_round = std::numeric_limits<real>::epsilon() / 2;
}

STDG_TEST(viscosity_matches_R12_08_table_4) {
  // T [K], rho [kg/m^3], mu [uPa s] (six decimals: tolerance half a unit of the last digit).
  constexpr real t4[][3] = {{298.15, 998, 889.735100},   {298.15, 1200, 1437.649467}, {373.15, 1000, 307.883622},
                            {433.15, 1, 14.538324},       {433.15, 1000, 217.685358},  {873.15, 1, 32.619287},
                            {873.15, 100, 35.802262},     {873.15, 600, 77.430195},    {1173.15, 1, 44.217245},
                            {1173.15, 100, 47.640433},    {1173.15, 400, 64.154608}};
  for (const auto& r : t4) STDG_CHECK_CLOSE(ia::viscosity(r[1], r[0]) * 1e6, r[2], 0.5e-6);
}

STDG_TEST(conductivity_matches_R15_11_tables_4_and_5) {
  // Table 4 (lambda_2 = 0), mW/(m K).
  STDG_CHECK_CLOSE(ia::conductivity_background(0.0, 298.15) * 1e3, 18.4341883, 0.5e-7);
  STDG_CHECK_CLOSE(ia::conductivity_background(998.0, 298.15) * 1e3, 607.712868, 0.5e-6);
  STDG_CHECK_CLOSE(ia::conductivity_background(1200.0, 298.15) * 1e3, 799.038144, 0.5e-6);
  STDG_CHECK_CLOSE(ia::conductivity_background(0.0, 873.15) * 1e3, 79.1034659, 0.5e-7);
  // Table 5: lambda_0(647.35 K) and lambda_1 (seven decimals).
  const real x = ia::T_star / 647.35;
  STDG_CHECK_CLOSE(std::exp(ia::ln_lambda0(x)), 51.5764797, 0.5e-7);
  constexpr real t5[][2] = {{1, 1.0068497}, {122, 2.1445173}, {222, 3.4840736}, {272, 4.2233708},
                            {322, 4.9681953}, {372, 5.6961250}, {422, 6.3973429}, {750, 11.5870532}};
  for (const auto& r : t5) STDG_CHECK_CLOSE(std::exp(ia::ln_lambda1(x, r[0] / ia::rho_star)), r[1], 0.5e-7);
}

STDG_TEST(conductivity_matches_R15_11_industrial_tables_7_to_9) {
  // Inputs and outputs as printed (nine significant digits). zeta(T_R) is computed by Eq. (25)
  // and compared with the printed value; mu is computed by R12-08 and compared as well.
  struct row {
    real T, rho, drdp, drdp_R, cp, cv, mu, lambda0, lambda1, lambda2, lambda, xi, Z;
  };
  constexpr row rows[] = {
      // Table 7 (region 1)
      {620, 613.227777, 5.20937820, 0.935037951, 7.63433705, 3.03793441, 70.9051068, 48.4911627, 9.66869008,
       12.6391714, 481.485195, 0.377694973, 0.166942638},
      {620, 699.226043, 1.84869007, 0.639306277, 5.32047725, 2.91692653, 84.1527945, 48.4911627, 11.1212177,
       5.75816285, 545.038940, 0.189692422, 0.113592223},
      // Table 8 (region 2)
      {650, 1.00452141, 3.36351419, 2.23819386, 2.07010035, 1.59675313, 23.4877453, 51.8787461, 1.00678943,
       0.129246457e-3, 52.2311024, 0.104305448e-2, 0.121437275e-2},
      {800, 218.030012, 6.61484493, 3.12182530, 5.90718707, 2.52343426, 39.3727534, 69.8329394, 2.44965343,
       6.64341394, 177.709914, 0.193491903, 0.137263826},
      // Table 9 (region 3)
      {647.35, 222, 177.778595, 3.11832789, 101.054488, 4.37466458, 31.2204749, 51.5764797, 3.48407362,
       187.183159, 366.879411, 1.58223683, 0.217577777},
      {647.35, 322, 6926.51138, 2.75192511, 3120.90124, 4.52163449, 39.3455495, 51.5764797, 4.96819532,
       985.582122, 1241.82415, 12.4722016, 0.0322306729}};
  real worst_lam = 0, worst_l2 = 0, worst_mu = 0, worst_zr = 0;
  for (const auto& r : rows) {
    const real x = ia::T_star / r.T, y = r.rho / ia::rho_star;
    STDG_CHECK_CLOSE(std::exp(ia::ln_lambda0(x)) / r.lambda0, 1.0, 1e-8);
    STDG_CHECK_CLOSE(std::exp(ia::ln_lambda1(x, y)) / r.lambda1, 1.0, 1e-8);
    const real mu = ia::viscosity(r.rho, r.T) * 1e6;
    worst_mu = std::max(worst_mu, std::abs(mu / r.mu - 1));
    const real zr = ia::zeta_reference(r.rho) * ia::rho_star / ia::p_star * 1e6;  // kg/m^3/MPa
    worst_zr = std::max(worst_zr, std::abs(zr / r.drdp_R - 1));
    ia::thermo_inputs in{r.rho, r.T, r.cp * 1e3, r.cv * 1e3, r.drdp * 1e-6, r.mu * 1e-6};
    const auto parts = ia::critical_enhancement(in);
    worst_l2 = std::max(worst_l2, std::abs(parts.lambda2 * 1e3 / r.lambda2 - 1));
    STDG_CHECK_CLOSE(parts.xi * 1e9 / r.xi, 1.0, 1e-6);
    STDG_CHECK_CLOSE(parts.Z / r.Z, 1.0, 1e-6);
    worst_lam = std::max(worst_lam, std::abs(ia::conductivity(in) * 1e3 / r.lambda - 1));
  }
  std::printf("  R15-11 tables 7-9: max rel. error lambda %.1e, lambda_2 %.1e, mu %.1e, zeta(T_R) %.1e\n",
              worst_lam, worst_l2, worst_mu, worst_zr);
  // Nine printed digits of inputs whose differences enter Delta chi: the outputs carry the
  // input rounding amplified by d ln(lambda_2)/d ln(zeta); 1e-6 covers it for these rows.
  STDG_CHECK(worst_mu < 1e-8 && worst_zr < 1e-8 && worst_lam < 1e-6 && worst_l2 < 1e-6);
}

STDG_TEST(surrogates_reproduce_the_reference_to_round_off) {
  const auto mu = tr::water_viscosity();
  const auto lam = tr::water_conductivity_background();
  for (const auto* s : {&mu, &lam}) {
    real cmax = 0;
    for (real c : s->coefficients()) cmax = std::max(cmax, std::abs(c));
    // round-off level of a tensor series of this size (the chopping criterion) times the
    // evaluation of exp: |delta g| <= (nx+1)(ny+1) u max|c|, |delta exp(g)/exp(g)| ~ |delta g|
    const real bound = static_cast<real>((s->degree_x() + 1) * (s->degree_y() + 1)) * u_round * cmax;
    std::printf("  surrogate degree (%zu, %zu): validation max rel. error %.2e (round-off bound %.2e)\n",
                s->degree_x(), s->degree_y(), s->max_rel_error(), bound);
    STDG_CHECK(s->max_rel_error() <= bound);
  }
  std::mt19937 g(5);
  std::uniform_real_distribution<real> U(0, 1);
  real worst_v = 0, worst_d = 0;
  for (int k = 0; k < 2000; ++k) {
    const real T = 273.15 + 900 * U(g), rho = 1250 * U(g);
    const auto p = mu(rho, T);
    STDG_CHECK(p.status == tr::range_status::in_range);
    worst_v = std::max(worst_v, std::abs(p.value / ia::viscosity(rho, T) - 1));
    // partials against complex step of the reference equation
    const real h = 1e-30;
    const real dT = ia::viscosity(cplx(rho), cplx(T, h * T)).imag() / (h * T);
    const real dr = rho > 0 ? ia::viscosity(cplx(rho, h * rho), cplx(T)).imag() / (h * rho) : p.d_rho;
    worst_d = std::max(worst_d, std::abs(p.d_T - dT) * T / p.value);
    worst_d = std::max(worst_d, std::abs(p.d_rho - dr) * std::max(rho, 1.0) / p.value);
    const auto q = lam(rho, T);
    worst_v = std::max(worst_v, std::abs(q.value / ia::conductivity_background(rho, T) - 1));
  }
  std::printf("  random points: max rel. error %.2e, scaled partials vs complex step %.2e\n", worst_v, worst_d);
  STDG_CHECK(worst_v < 1e-12 && worst_d < 1e-10);
  STDG_CHECK(mu(1300.0, 500.0).status == tr::range_status::extrapolated);
}

STDG_TEST(viscosity_of_state_composes_with_candidate_A) {
  using namespace stdg::eos::surrogate_a;
  const auto tb = testing::make_liquid(2);
  const entropy_eos eos(tb->view());
  const tr::water_viscosity_of_state<entropy_eos> visc(eos);
  std::mt19937 g(9);
  std::uniform_real_distribution<real> U(-0.9, 0.9);
  real worst = 0, worst_d = 0;
  for (int k = 0; k < 40; ++k) {
    const auto [rho, e] = testing::patch_point(tb->patches[static_cast<std::size_t>(k) % 2], U(g), U(g));
    const auto v = visc.viscosity(rho, e);
    STDG_CHECK(v.status == euler::eos_status::in_table);
    const real T = eos.state<real>(rho, e).temperature;
    worst = std::max(worst, std::abs(v.mu / ia::viscosity(rho, T) - 1));
    // partials against central differences of the composition
    const real hr = 1e-5 * rho, he = 1e-6 * std::abs(e);
    const real dr = (visc.viscosity(rho + hr, e).mu - visc.viscosity(rho - hr, e).mu) / (2 * hr);
    const real de = (visc.viscosity(rho, e + he).mu - visc.viscosity(rho, e - he).mu) / (2 * he);
    worst_d = std::max({worst_d, std::abs(v.mu_rho - dr) * rho / v.mu, std::abs(v.mu_e - de) * std::abs(e) / v.mu});
  }
  std::printf("  mu(rho, e) via candidate (A): max rel. error %.2e, partials vs FD %.2e\n", worst, worst_d);
  STDG_CHECK(worst < 1e-12 && worst_d < 1e-6);
  STDG_CHECK(visc.viscosity(-1.0, 1e6).status == euler::eos_status::invalid);
}

// ---------------------------------------------------------------------------------------
// lambda_2 templated (D32 §7: lambda and its exact derivatives from one place) and the
// jumps of the industrial zeta(T_R) at the density-range boundaries of Eq. (26).

namespace {
using d6 = euler::dual<6>;

/// IF97 inputs of lambda_2 at (rho, T): region 1 for T <= 623.15 K, region 3 above.
struct eos_point {
  bool ok = false;
  ia::thermo_inputs in{};
  real p = 0;
};
eos_point if97_inputs_on(stdg::eos::if97::Equation eq, real rho, real T);
eos_point if97_inputs(real rho, real T) {
  namespace f = stdg::eos::if97;
  return if97_inputs_on(T <= f::T_13 ? f::Equation::region1 : f::Equation::region3, rho, T);
}
eos_point if97_inputs_on(stdg::eos::if97::Equation eq, real rho, real T) {
  namespace f = stdg::eos::if97;
  const auto st = f::evaluate_rhoT(eq, rho, T);
  eos_point out;
  if (!st) return out;
  const auto& pr = st->props;
  if (!(pr.dpdrho_T > 0) || !(pr.cv > 0)) return out;
  out.ok = true;
  out.in = {rho, T, pr.cp, pr.cv, 1.0 / pr.dpdrho_T, ia::viscosity(rho, T)};
  out.p = pr.p;
  return out;
}

/// The six inputs as dual<6> seeded with the identity (partials of lambda_2 w.r.t. each).
ia::basic_thermo_inputs<d6> seeded(const ia::thermo_inputs& in) {
  const std::array<real, 6> v = {in.rho, in.T, in.cp, in.cv, in.drho_dp_T, in.mu};
  std::array<d6, 6> x{};
  for (std::size_t i = 0; i < 6; ++i) {
    x[i] = d6(v[i]);
    x[i].d[i] = 1.0;
  }
  return {x[0], x[1], x[2], x[3], x[4], x[5]};
}
}  // namespace

STDG_TEST(critical_enhancement_derivatives_against_complex_step) {
  // Partials of lambda_2 with respect to (rho, T, cp, cv, (d rho/d p)_T, mu): dual<6> vs
  // complex step through the same template, at the rows of R15-11 Tables 7-9 with lambda_2 > 0
  // and at PWR primary liquid states (15.5 MPa, 560-590 K) from IF97.
  std::vector<ia::thermo_inputs> pts;
  for (real T : {560.0, 575.0, 590.0, 620.0, 640.0, 647.35}) {
    for (real rho : {222.0, 322.0, 450.0, 600.0, 700.0, 750.0}) {
      const auto e = if97_inputs(rho, T);
      if (e.ok) pts.push_back(e.in);
    }
  }
  real worst = 0;
  std::size_t used = 0;
  for (const auto& in : pts) {
    const auto pd = ia::critical_enhancement(seeded(in));
    const real l2 = ia::critical_enhancement(in).lambda2;
    STDG_CHECK(pd.lambda2.v == l2);
    if (!(l2 > 0)) continue;
    ++used;
    const std::array<real, 6> v = {in.rho, in.T, in.cp, in.cv, in.drho_dp_T, in.mu};
    for (std::size_t i = 0; i < 6; ++i) {
      std::array<cplx, 6> z{};
      for (std::size_t k = 0; k < 6; ++k) z[k] = cplx(v[k]);
      const real h = 1e-30 * std::abs(v[i]);
      z[i] += cplx(0, h);
      const ia::basic_thermo_inputs<cplx> zi{z[0], z[1], z[2], z[3], z[4], z[5]};
      const real cs = ia::critical_enhancement(zi).lambda2.imag() / h;
      worst = std::max(worst, std::abs(pd.lambda2.d[i] - cs) * std::abs(v[i]) / l2);
    }
  }
  std::printf("  lambda_2 partials (%zu states): dual vs complex step, max scaled difference %.2e\n", used, worst);
  STDG_CHECK(used >= 10);
  STDG_CHECK(worst < 1e-13);
  // PWR primary liquid: share of lambda_2 in lambda (PR #118 measured 0.8 to 1.4 %)
  real lo = 1, hi = 0;
  for (real T : {560.0, 575.0, 590.0}) {
    const auto st = stdg::eos::if97::evaluate_pT(15.5e6, T);
    STDG_CHECK(st.has_value());
    const real rho = st->props.rho;
    const auto e = if97_inputs(rho, T);
    const real l2 = ia::critical_enhancement(e.in).lambda2, lam = ia::conductivity(e.in);
    lo = std::min(lo, l2 / lam);
    hi = std::max(hi, l2 / lam);
  }
  std::printf("  PWR primary (15.5 MPa, 560-590 K): lambda_2/lambda = %.2f %% to %.2f %%\n", 100 * lo, 100 * hi);
}

STDG_TEST(zeta_range_boundary_jumps) {
  // ADR 0032 §7 / D33 / D38 (ADR 0038): the industrial zeta(T_R, rho) of R15-11 Eq. (25) is
  // piecewise in density (Eq. 26) and the jumps are kept. At each range boundary rho_b the two
  // pieces are evaluated at the same state (rho_b, T) with IF97 inputs, in steps of 0.05 K:
  //   liquid side: 273.15 <= T <= 650 K (T < T_c: rho_b >= rho'(T); T >= T_c: rho_b > rho_c),
  //                region 1 up to 623.15 K, region 3 above;
  //   vapour side: 273.15 <= T <= 800 K (T < T_c: rho_b <= rho''(T); T >= T_c: rho_b < rho_c),
  //                region 2 or 3, whichever a p-T evaluation confirms (as the evidence program
  //                docs/decisions/evidence/0038_eq25_jumps.cpp).
  // The jumps of lambda, d lambda/d rho|_T and d lambda/d T|_rho are reported. Background terms
  // are continuous; the jump is that of lambda_2. Derivatives: exact partials of lambda_2
  // (dual<6>) times the derivatives of the IF97 inputs (central differences of IF97, continuous
  // across the boundary). Liquid side: derivative jumps relative to the derivative. Both sides:
  // derivative jumps scaled by lambda/rho and lambda/T (d lambda/dT passes through zero on the
  // vapour side). A report; nothing is asserted on the sizes (ADR 0038 §4). The round-off
  // bound of lambda is taken as 16 u lambda.
  namespace f = stdg::eos::if97;
  for (int side = 0; side < 2; ++side) {
    std::printf("  %s side\n", side ? "vapour (and low-density supercritical)" : "liquid");
    std::printf("  boundary  rho_b    T range [K]          states  lambda2>0  max|dlam|/lam  max|d(dlam/drho)|/|dlam/drho|"
                "  max|d(dlam/dT)|/|dlam/dT|  max rho|d(dlam/drho)|/lam  max T|d(dlam/dT)|/lam  (T of max|dlam|)\n");
    for (int j = 0; j < 4; ++j) {
      const real rho = ia::zeta_range_upper[static_cast<std::size_t>(j)] * ia::rho_star;
      real Tlo = 0, Thi = 0, wv = 0, wr = 0, wt = 0, sr = 0, sT = 0, Tw = 0;
      std::size_t n = 0, npos = 0;
      for (int k = 0; k <= 10537; ++k) {
        const real T = 273.15 + 0.05 * k;
        if (T > (side ? 800.0 : 650.0)) break;
        f::Equation eq = T <= f::T_13 ? f::Equation::region1 : f::Equation::region3;
        if (side == 0) {
          if (T < f::Tc) {
            const auto sat = f::saturation_T(T);
            if (!sat || !(rho >= sat->liquid.props.rho)) continue;
          } else if (!(rho > f::rhoc)) {
            continue;
          }
        } else {
          if (T < f::Tc) {
            const auto sat = f::saturation_T(T);
            if (!sat || !(rho <= sat->vapour.props.rho)) continue;
          } else if (!(rho < f::rhoc)) {
            continue;
          }
          bool found = false;
          for (const auto c : {f::Equation::region2, f::Equation::region3}) {
            const auto e0 = if97_inputs_on(c, rho, T);
            if (!e0.ok) continue;
            const auto chk = f::evaluate_pT(e0.p, T);
            if (chk && std::abs(chk->props.rho - rho) < 1e-6 * rho) {
              eq = c;
              found = true;
              break;
            }
          }
          if (!found) continue;
        }
        const auto e = if97_inputs_on(eq, rho, T);
        if (!e.ok) continue;
        // input derivatives by central differences of IF97 (same equation on both sides)
        const real hr = 1e-6 * rho, hT = 1e-6 * T;
        const auto rp = if97_inputs_on(eq, rho + hr, T), rm = if97_inputs_on(eq, rho - hr, T);
        const auto tp = if97_inputs_on(eq, rho, T + hT), tm = if97_inputs_on(eq, rho, T - hT);
        if (!(rp.ok && rm.ok && tp.ok && tm.ok)) continue;
        auto vec = [](const ia::thermo_inputs& a) {
          return std::array<real, 6>{a.rho, a.T, a.cp, a.cv, a.drho_dp_T, a.mu};
        };
        std::array<real, 6> drho{}, dT{};
        for (std::size_t i = 0; i < 6; ++i) {
          drho[i] = (vec(rp.in)[i] - vec(rm.in)[i]) / (2 * hr);
          dT[i] = (vec(tp.in)[i] - vec(tm.in)[i]) / (2 * hT);
        }
        drho[0] = 1;
        drho[1] = 0;
        dT[0] = 0;
        dT[1] = 1;
        // background (continuous) value and derivatives, exact by dual numbers
        euler::dual<2> r2(rho), T2(T);
        r2.d[0] = 1;
        T2.d[1] = 1;
        const auto bg = ia::conductivity_background(r2, T2);
        const auto lo = ia::critical_enhancement(seeded(e.in), j), hi = ia::critical_enhancement(seeded(e.in), j + 1);
        STDG_CHECK(lo.range == j && hi.range == j + 1);
        // the range of the release at the boundary density itself is the lower one (Eq. 26)
        STDG_CHECK(ia::critical_enhancement(e.in).range == j);
        STDG_CHECK(ia::conductivity_with_range(e.in).range == j);
        auto total = [&](const d6& l, const std::array<real, 6>& dir) {
          real s = 0;
          for (std::size_t i = 0; i < 6; ++i) s += l.d[i] * dir[i];
          return s;
        };
        const real lam = bg.v + lo.lambda2.v;
        const real dlr = bg.d[0] + total(lo.lambda2, drho), dlt = bg.d[1] + total(lo.lambda2, dT);
        const real jv = std::abs(hi.lambda2.v - lo.lambda2.v) / lam;
        const real jrabs = std::abs(total(hi.lambda2, drho) - total(lo.lambda2, drho));
        const real jtabs = std::abs(total(hi.lambda2, dT) - total(lo.lambda2, dT));
        const real jr = jrabs / std::abs(dlr), jt = jtabs / std::abs(dlt);
        ++n;
        if (lo.lambda2.v > 0 || hi.lambda2.v > 0) ++npos;
        if (Tlo == 0) Tlo = T;
        Thi = T;
        if (jv > wv) Tw = T;
        wv = std::max(wv, jv);
        if (std::isfinite(jr)) wr = std::max(wr, jr);
        if (std::isfinite(jt)) wt = std::max(wt, jt);
        sr = std::max(sr, jrabs * rho / lam);
        sT = std::max(sT, jtabs * T / lam);
        STDG_CHECK(std::isfinite(jv) && std::isfinite(jrabs) && std::isfinite(jtabs));
      }
      if (n == 0) {
        std::printf("  %d|%d      %6.1f   no %s state in the range\n", j, j + 1, rho, side ? "vapour" : "liquid");
        continue;
      }
      std::printf("  %d|%d      %6.1f   %7.2f-%7.2f       %5zu   %5zu      %.2e       %.2e                      %.2e"
                  "                  %.2e                   %.2e             (%.2f)\n",
                  j, j + 1, rho, Tlo, Thi, n, npos, wv, wr, wt, sr, sT, Tw);
      std::printf("            round-off bound of lambda 16u = %.1e; largest value jump %s it\n", 16 * u_round,
                  wv > 16 * u_round ? "EXCEEDS" : "is within");
    }
  }
  // The range index is returned next to lambda, and a boundary density belongs to the lower range.
  for (int j = 0; j < 4; ++j) {
    const real rb = ia::zeta_range_upper[static_cast<std::size_t>(j)] * ia::rho_star;
    STDG_CHECK(ia::zeta_range(rb) == j);
    STDG_CHECK(ia::zeta_range(std::nextafter(rb, 1e9)) == j + 1);
  }
  const auto v = if97_inputs_on(stdg::eos::if97::Equation::region2, 50.0, 700.0);
  STDG_CHECK(v.ok && ia::conductivity_with_range(v.in).range == 0);
  const auto l = if97_inputs(700.0, 560.0);
  STDG_CHECK(l.ok && ia::conductivity_with_range(l.in).range == 4);
  STDG_CHECK(ia::conductivity_with_range(l.in).lambda == ia::conductivity(l.in));
}

int main() { return stdg::test::run_all(); }
