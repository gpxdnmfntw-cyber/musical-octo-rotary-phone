// Transport properties of water (WP-FRIC #85, shared with WP-HS #96): IAPWS R12-08 viscosity
// and R15-11 thermal conductivity against the verification tables of the releases; Chebyshev
// surrogates against the reference equations; composition with the candidate-(A) EOS.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <random>

#include "eos/surrogate_a_fit.hpp"
#include "stdg/eos/transport/euler_adapter.hpp"
#include "stdg/eos/transport/transport.hpp"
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

int main() { return stdg::test::run_all(); }
