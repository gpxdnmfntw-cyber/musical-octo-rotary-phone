// The walls of gate M1 in their steady limit (WP-S1, issue #89; ADR 0069): the prescribed core
// heat rate (B1), the closed-form series of the steam generator tube wall (B2) with its
// Jacobian against a complex step, its parameter column and its constant-conductivity limit,
// and the stand-alone WP-HS rod and wall solves with the mismatch table.
//
// The coolant state of the stand-alone solves here is a stated trial state, not a certified
// M1 state (there is none yet, ADR 0068): the DCD cold- and hot-leg temperatures A4, A5 and the
// DCD mass flows, with the tube and core temperatures interpolated between them. It tests the
// code and shows the size of the mismatch; the gate report gives the same tables on the
// certified state once it exists.
//
// Bounds are round-off bounds stated next to each check (D16).

#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <numbers>
#include <vector>

#include "eos/surrogate_a_fit.hpp"
#include "stdg/cheb/runtime.hpp"
#include "stdg/eos/if97/if97.hpp"
#include "stdg/heat/materials.hpp"
#include "test_util.hpp"
#include "walls.hpp"

using namespace stdg;
using namespace stdg::apr1400;
namespace sa = stdg::eos::surrogate_a;
using cplx = std::complex<real>;

namespace {

constexpr real u = std::numeric_limits<real>::epsilon();
constexpr real pi = std::numbers::pi;

// Case data (plant.kv, steady-state.md s2; the driver reads the same keys).
constexpr real P_core = 3983e6, L_core = 3.810, c_U9 = 2.3003;           // A1, core.active_length, U9
constexpr real r_i = 0.0169164 / 2, r_o = 0.01905 / 2, tubes = 13102;     // sg.tube_*
constexpr real tube_flow = 20.69438, heated = 19.391;                    // primary.net TUBES, U10
constexpr real p_A3 = 15.513e6, T_A4 = 563.71, T_A5 = 597.04;             // A3, A4, A5
constexpr real H_sec = 7541;                                              // registry magnitude (B9)
constexpr real mdot_sg = 10495.623450277779, A_tubes = 2.944716;          // A14, TUBES area
constexpr real mdot_core = 20361.25749777778, A_core = 5.825;             // A12, CORE area
constexpr real rods = 56876, D_h_core = 0.01264;                          // core.fuel_rod_locations, core dh

const sa::entropy_eos& water() {
  static const auto tb = sa::testing::make_liquid(2, 14e6, 17e6, 540, 615);
  static const sa::entropy_eos e(tb->view());
  return e;
}

real T_sat_F4() { return eos::if97::Tsat(6.895e6); }

SgTubeWall wall(heat::Material m = heat::materials::alloy690()) {
  const real unheated = 0.5 * (tube_flow - heated);
  return SgTubeWall({r_i, r_o, tubes, unheated, tube_flow - unheated}, std::move(m), T_sat_F4());
}

heat::LiquidConvection film(real D_h, real n) {
  return heat::LiquidConvection(
      water(), {.hydraulic_diameter = D_h,
              .nusselt = {.correlation = heat::TurbulentCorrelation::dittus_boelter, .prandtl_exponent = n}});
}

/// (rho, rho u, rho E) of liquid water at (p, T) with mass flux G, from IF97 region 1.
std::vector<real> liquid(real p, real T, real G) {
  const auto st = eos::if97::evaluate_pT(eos::if97::Equation::region1, p, T);
  const real rho = st->props.rho, v = G / rho;
  return {rho, G, rho * (st->props.u + 0.5 * v * v)};
}

}  // namespace

// B1: int_0^L q' ds = P (Clenshaw-Curtis on the CGL interpolant of degree 32, exact for the
// interpolant; the cosine is entire, so the interpolation error is far below rounding), the
// peak-to-average ratio is c/(2 sin(c/2)), which U9 prints rounded as 1.26, and q' = 0 outside
// the active length.
STDG_TEST(core_heat_integrates_to_the_core_power) {
  const CoreHeat q(P_core, L_core, c_U9);
  constexpr std::size_t M = 32;
  std::vector<real> x(M + 1), v(M + 1), c(M + 1);
  cheb::cgl_nodes(M, x);
  for (std::size_t k = 0; k <= M; ++k) v[k] = q.linear_rate(0.5 * L_core * (1 + x[k]));
  cheb::values_to_coeffs(v, c);
  real integral = 0;
  for (std::size_t n = 0; n <= M; n += 2) integral += c[n] * 2 / (1 - static_cast<real>(n * n));
  integral *= 0.5 * L_core;
  std::printf("  int q' ds = %.17g W (P = %.17g W), relative %.2e; peak/average %.6f (U9 prints 1.26)\n", integral,
              P_core, integral / P_core - 1, q.peak_to_average());
  // Rounding of the 33-term sum and of the DCT: (M + 1) u relative.
  STDG_CHECK(std::abs(integral - P_core) <= static_cast<real>(M + 1) * u * P_core);
  STDG_CHECK(std::abs(q.peak_to_average() - 1.26) <= 0.005);  // 1.26 is printed to 0.01
  STDG_CHECK(q.linear_rate(-1e-9) == 0 && q.linear_rate(L_core + 1e-9) == 0);
  STDG_CHECK_CLOSE(q.linear_rate(0.5 * L_core), P_core / L_core * q.peak_to_average(), 4 * u * P_core / L_core);
}

// B2, constant-conductivity limit: with a constant k the series is the textbook resistance
// q = (T_f - T_sat) / (R_i + ln(r_o/r_i)/(2 pi k) + R_o). With k linear in T (the alloy 690
// series, and the same with its slope scaled by 1e-2 and 1e-4) the Kirchhoff wall term is
// k(T_mean) (T_wi - T_wo) / G exactly, so the series equals the constant-k resistance at the
// conductivity of the mean wall temperature: the quadratic root is the limit's continuation.
STDG_TEST(series_has_the_constant_conductivity_limit) {
  const real Tf = 580, hi = 4.0e4, Ts = T_sat_F4();
  const real k = 17.3;
  const SgTubeWall w = wall(heat::materials::constant(k, 4e6));
  STDG_CHECK(w.beta() == 0 && w.alpha() == k);
  const real Ri = 1 / (2 * pi * r_i * hi), Ro = 1 / (2 * pi * r_o * H_sec);
  const real ref = (Tf - Ts) / (Ri + std::log(r_o / r_i) / (2 * pi * k) + Ro);
  const real q = w.series(Tf, hi, H_sec).q_tube;
  std::printf("  constant k = %.1f: q = %.15g W/m, closed form %.15g W/m\n", k, q, ref);
  // A dozen operations on each side: 16 u relative.
  STDG_CHECK(std::abs(q - ref) <= 16 * u * ref);
  const heat::Material a690 = heat::materials::alloy690();
  const auto kc = a690.k_series();
  const std::vector<real> cc(a690.rhocp_series().begin(), a690.rhocp_series().end());
  for (const real eps : {1.0, 1e-2, 1e-4}) {
    const heat::Material m = heat::Material::from_series("lin", a690.T_lo(), a690.T_hi(), {kc[0], eps * kc[1]}, cc);
    const SgTubeWall we = wall(m);
    // the constant-k reference at the conductivity of the mean wall temperature
    const auto st = we.series(Tf, hi, H_sec);
    const real km = m.k<real>(0.5 * (st.T_wall_inner + st.T_wall_outer));
    const real r0 = (Tf - Ts) / (Ri + std::log(r_o / r_i) / (2 * pi * km) + Ro);
    const real d = std::abs(st.q_tube - r0) / r0;
    std::printf("  slope x %.0e: q = %.15g, constant-k at k(T_mean) %.15g, rel. diff %.2e\n", eps, st.q_tube, r0, d);
    // Kirchhoff with k linear: the wall term is exactly (Phi(T_wi) - Phi(T_wo))/G =
    // k(T_mean)(T_wi - T_wo)/G, so the constant-k series at k(T_mean) is the same q up to rounding.
    STDG_CHECK(d <= 64 * u);
  }
}

// B2, the root: the closed form satisfies the three equations of the series, with the wall
// term checked by an independent Kirchhoff integral (Chebyshev antiderivative of the k series
// of the material, cheb::antiderivative), and the root is the one continuous with the
// constant-conductivity limit.
STDG_TEST(series_root_satisfies_the_film_wall_film_equations) {
  const SgTubeWall w = wall();
  const heat::Material& m = w.material();
  std::vector<real> K(m.k_series().size() + 1, 0.0);
  cheb::antiderivative(m.k_series(), K);
  const real half = 0.5 * (m.T_hi() - m.T_lo());
  auto Phi = [&](real T) { return half * cheb::eval(K, (2 * T - m.T_lo() - m.T_hi()) / (m.T_hi() - m.T_lo())); };
  std::printf("  alloy 690: k = %.10g + %.10g T W/(m K); %s\n", w.alpha(), w.beta(), SgTubeWall::root_statement());
  for (const real Tf : {T_A4, 0.5 * (T_A4 + T_A5), T_A5}) {
    for (const real hi : {2e4, 4e4, 8e4}) {
      const auto s = w.series(Tf, hi, H_sec);
      const real q = s.q_tube;
      const real e_in = 2 * pi * r_i * hi * (Tf - s.T_wall_inner) - q;
      const real e_wall = 2 * pi * (Phi(s.T_wall_inner) - Phi(s.T_wall_outer)) / std::log(r_o / r_i) - q;
      const real e_out = 2 * pi * r_o * H_sec * (s.T_wall_outer - T_sat_F4()) - q;
      // The wall equation differences Phi at ~1e4 W/m against q ~ 5e3 W/m: rounding of Phi
      // (|Phi| ~ k T ~ 1.3e4) amplified by 2 pi / ln(r_o/r_i) ~ 53; bound 64 u Phi * 53.
      const real bound = 64 * u * 53 * std::abs(Phi(Tf));
      std::printf("  T_f %.2f K, h_i %.0f: q = %.6f W/m per tube, T_wi %.4f, T_wo %.4f K; residuals %.1e %.1e %.1e\n",
                  Tf, hi, q, s.T_wall_inner, s.T_wall_outer, e_in, e_wall, e_out);
      // The film equations difference temperatures near 600 K: rounding u T amplified by the
      // film conductance 2 pi r h; bound 64 u (2 pi r h) T.
      STDG_CHECK(std::abs(e_in) <= 64 * u * 2 * pi * r_i * hi * Tf);
      STDG_CHECK(std::abs(e_out) <= 64 * u * 2 * pi * r_o * H_sec * Tf);
      STDG_CHECK(std::abs(e_wall) <= bound);
      STDG_CHECK(s.T_wall_inner < Tf && s.T_wall_outer > T_sat_F4() && s.T_wall_inner > s.T_wall_outer);
    }
  }
  // Outside the heated length the term is zero.
  STDG_CHECK(w.series_rate(0.1, 590.0, 4e4, H_sec) == 0);
  STDG_CHECK(w.series_rate(tube_flow - 0.1, 590.0, 4e4, H_sec) == 0);
}

// B2, Jacobian and parameter column: the derivatives of the wall heat term in the liquid state
// y = (rho, rho u, rho E) and in H_SECONDARY, by dual numbers (the exact Jacobian of the pipe
// law), against a complex step of size 1e-30 relative (no cancellation, so the complex step is
// exact to rounding). Both evaluate the same chain (EOS surrogate, transport surrogates with
// their partials, Nusselt function, series); they differ by the rounding of that chain.
STDG_TEST(wall_term_jacobian_and_parameter_column_against_complex_step) {
  const SgTubeWall w = wall();
  const auto f = film(2 * r_i, 0.3);
  const real s_mid = 0.5 * tube_flow;
  real worst = 0;
  for (const real T : {T_A4, 0.5 * (T_A4 + T_A5), T_A5}) {
    const auto y = liquid(p_A3, T, mdot_sg / A_tubes);
    using D = heat::dual<4>;
    std::vector<D> yd(3);
    for (std::size_t k = 0; k < 3; ++k) {
      yd[k] = D(y[k]);
      yd[k].d[k] = 1;
    }
    D Hd(H_sec);
    Hd.d[3] = 1;
    const D q = w.heat_rate<D>(f, water(), std::span<const D>(yd), s_mid, Hd);
    std::printf("  T %.2f K: q' = %.6e W/m (all tubes); dq'/d(rho, rho u, rho E, H):", T, q.v);
    for (std::size_t k = 0; k < 4; ++k) {
      const real step = 1e-30 * (k < 3 ? std::abs(y[k]) : H_sec);
      std::vector<cplx> yc(y.begin(), y.end());
      cplx Hc(H_sec);
      if (k < 3) yc[k] += cplx(0, step);
      else Hc += cplx(0, step);
      const cplx qc = w.heat_rate<cplx>(f, water(), std::span<const cplx>(yc), s_mid, Hc);
      const real cs = qc.imag() / step;
      const real scale = std::abs(q.v) / (k < 3 ? std::abs(y[k]) : H_sec);  // |q| / |x|: column magnitude
      // q is proportional to T_f - T_sat (and c = Phi(T_f) - Phi(T_sat)): the relative
      // rounding of the chain is amplified by T_f / (T_f - T_sat), which is divided out.
      const real e = std::abs(q.d[k] - cs) / scale / (T / (T - T_sat_F4()));
      worst = std::max(worst, e);
      std::printf(" %.6e (cs %.6e)", q.d[k], cs);
    }
    std::printf("\n");
    STDG_CHECK(q.d[3] > 0);  // more secondary conductance removes more heat
    STDG_CHECK(q.d[1] > 0);  // more flow, thinner film resistance
  }
  // The chain has a few hundred operations (EOS patch series of degree 16 in two variables,
  // transport surrogates, powers, square root); 2^10 u relative to the column magnitude
  // |q|/|x|, times the cancellation factor T_f/(T_f - T_sat), covers its rounding.
  std::printf("  largest |dual - complex step| / (|q|/|x|) / (T_f/(T_f - T_sat)): %.2e\n", worst);
  STDG_CHECK(worst <= 1024 * u);
}

// ADR 0069 s4: the WP-HS tube wall solved stand-alone with the boundary data of the series,
// and the mismatch of its inner-surface heat flow per station (reported, not judged). Here on
// the trial state of the file comment: T_f linear from A5 (tube inlet) to A4 (tube outlet),
// the A14 mass flux, h_i from the tube-side film of U31 at that state.
STDG_TEST(standalone_wall_mismatch_table) {
  const SgTubeWall w = wall();
  const auto f = film(2 * r_i, 0.3);
  std::vector<CoolantStation> st;
  const std::size_t n = 12;
  for (std::size_t j = 0; j < n; ++j) {
    const real s = w.bundle().heated_begin + (w.bundle().heated_end - w.bundle().heated_begin) * (static_cast<real>(j) + 0.5) / static_cast<real>(n);
    const real T = T_A5 + (T_A4 - T_A5) * s / tube_flow;
    const auto y = liquid(p_A3, T, mdot_sg / A_tubes);
    st.push_back({s, T, f.htc<real>(std::span<const real>(y)), 0});
  }
  real prev = std::numeric_limits<real>::infinity();
  for (const std::size_t N : {1u, 2u, 4u}) {
    const auto r = check_wall(w, H_sec, st, 1, N);
    std::printf("  WP-HS wall, 1 element of degree %zu (trial state, not certified):\n%s", N, format_wall(r).c_str());
    real worst = 0;
    for (const auto& x : r) {
      STDG_CHECK(x.newton > 0);
      STDG_CHECK(std::isfinite(x.relative));
      worst = std::max(worst, std::abs(x.relative));
    }
    // The mismatch measures the radial discretization: it does not grow with the degree.
    STDG_CHECK(worst <= prev);
    prev = worst;
  }
}

// ADR 0069 s2: the WP-HS rod solved stand-alone (UO2 / gap / cladding, Robin surface with the
// rod-bundle film of U31, Dittus-Boelter n = 0.4) on the trial state: q_rod = 0.975 q'/rods,
// T_cool rising from A4 to A5 with the integrated power, the A12 mass flux. In a steady state
// all rod power reaches the coolant whatever the gap conductance is (ADR 0032 E8): checked to
// rounding.
STDG_TEST(standalone_rod_table) {
  const CoreHeat core(P_core, L_core, c_U9);
  const auto f = film(D_h_core, 0.4);
  RodData rod{heat::materials::uo2(0.9525), heat::materials::zircaloy(), 0.008192 / 2, 0.008357 / 2, 0.00950 / 2,
              11964.0};
  std::vector<CoolantStation> st;
  const std::size_t n = 8;
  for (std::size_t j = 0; j < n; ++j) {
    const real s = L_core * (static_cast<real>(j) + 0.5) / static_cast<real>(n);
    const real x = s / L_core - 0.5;
    // fraction of the core power deposited upstream of s (the U9 cosine integrates to sines)
    const real frac = (std::sin(c_U9 * x) + std::sin(0.5 * c_U9)) / (2 * std::sin(0.5 * c_U9));
    const real T = T_A4 + (T_A5 - T_A4) * frac;
    const auto y = liquid(p_A3, T, mdot_core / A_core);
    st.push_back({s, T, f.htc<real>(std::span<const real>(y)), 0.975 * core.linear_rate(s) / rods});
  }
  const auto r = solve_rod(rod, st);
  std::printf("  WP-HS rod (trial state, not certified; gap conductance %.0f W/(m2 K), U32 assumed):\n%s",
              rod.gap_conductance, format_rod(r).c_str());
  real tau = 0;
  for (const auto& x : r) {
    STDG_CHECK(x.newton > 0);
    // Steady energy balance of the structure (T5 Prop. 7.2): surface heat = deposited power, to
    // the rounding of the surface term h T_s (2 pi r_co h T_s ~ 1e5 W/m against q ~ 2e4 W/m).
    STDG_CHECK(std::abs(x.q_surface - x.q_lin) <= 256 * u * 2 * pi * rod.r_clad_outer * x.h * x.T_clad_outer);
    STDG_CHECK(x.T_center > x.T_fuel_surface && x.T_fuel_surface > x.T_clad_inner &&
               x.T_clad_inner > x.T_clad_outer && x.T_clad_outer > x.T_coolant);
    tau = std::max(tau, x.time_constant);
  }
  std::printf("  fuel_rod reference time (largest stored-energy time constant): %.3f s\n", tau);
  STDG_CHECK(tau > 0);
}

int main() { return stdg::test::run_all(); }
