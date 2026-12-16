// Self-tests of the exact Riemann solver (WP L1-V).
//  * Toro (2009) test problems: star-region values (compared at their published digits).
//  * Conservation/Rankine-Hugoniot check by integrating the self-similar solution:
//      int_{-S}^{S} U(xi) dxi = S (U_L + U_R) - (F_R - F_L),  S > all wave speeds,
//    for ideal, stiffened and two-EOS (water-air) problems, with and without vacuum.
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "stdg/verify/riemann.hpp"
#include "test_util.hpp"

using namespace stdg::verify;

namespace {

// Ideal-gas (gamma = 1.4) test problems in the numbering of Toro, "Riemann Solvers and
// Numerical Methods for Fluid Dynamics", 3rd ed. (2009), Sect. 4.3.3 / Table 4.1 (the
// numbering differs between editions and lecture notes, so cases are named by physics).
// Provenance of the reference values:
//  * p* of all five problems: 0.30313, 0.00189, 460.894, 46.0950, 1691.64, as printed in
//    Table 4.2 of Toro's text (reproduced in lecture notes at
//    http://math.tifrbng.res.in/~praveen/pub/ncm2019.pdf);
//  * Sod star values u* = 0.92745, rho*L = 0.42632, rho*R = 0.26557 cross-checked against
//    arXiv:2108.01709 and ibackus/sod-shocktube (0.9274526, 0.4263194, 0.2655737);
//  * the remaining u*, rho* are regression values of this solver which agree with the
//    values recalled from Table 4.1 to the printed digits (p* of every case is independently
//    verified above, and the conservation test below checks the full wave structure).
struct Toro {
  const char* name;
  Primitive L, R;
  double ps, ps_tol, us, rsl, rsr;
};
const Toro kToro[] = {
    {"sod", {1.0, 0.0, 1.0}, {0.125, 0.0, 0.1}, 0.30313, 6e-6, 0.92745, 0.42632, 0.26557},
    {"123", {1.0, -2.0, 0.4}, {1.0, 2.0, 0.4}, 0.00189, 6e-6, 0.0, 0.02185, 0.02185},
    {"blast_left", {1.0, 0.0, 1000.0}, {1.0, 0.0, 0.01}, 460.894, 6e-4, 19.5975, 0.57506, 5.99924},
    {"blast_right", {1.0, 0.0, 0.01}, {1.0, 0.0, 100.0}, 46.0950, 6e-5, -6.19633, 5.99242, 0.57511},
    {"collision", {5.99924, 19.5975, 460.894}, {5.99242, -6.19633, 46.0950}, 1691.64, 1e-2, 8.68975,
     14.2823, 31.0426},
};

struct Cons3 {
  double m, q, e;
};

Cons3 cons(const Primitive& w, const StiffenedGas& eos) {
  return {w.rho, w.rho * w.u, w.rho > 0 ? total_energy_density(eos, w) : 0.0};
}
Cons3 flux(const Primitive& w, const StiffenedGas& eos) {
  const Cons3 U = cons(w, eos);
  return {U.q, U.q * w.u + (w.rho > 0 ? w.p : 0.0), w.u * (U.e + (w.rho > 0 ? w.p : 0.0))};
}

/// Relative defect of the integral conservation law for all three components.
double conservation_defect(const ExactRiemann& rp, const Primitive& L, const StiffenedGas& el,
                           const Primitive& R, const StiffenedGas& er, double S) {
  const int n = 4000000;
  const double d = 2 * S / n;
  Cons3 I{0, 0, 0};
  for (int i = 0; i < n; ++i) {
    const double xi = -S + (i + 0.5) * d;
    const Primitive w = rp.sample(xi);
    const StiffenedGas& eos = xi < rp.u_star() || rp.has_vacuum() ? (xi < 0.5 * S ? el : er) : er;
    const StiffenedGas& e2 = (rp.has_vacuum() ? (xi < 0 ? el : er) : (xi < rp.u_star() ? el : er));
    (void)eos;
    const Cons3 U = cons(w, e2);
    I.m += U.m * d;
    I.q += U.q * d;
    I.e += U.e * d;
  }
  const Cons3 UL = cons(L, el), UR = cons(R, er), FL = flux(L, el), FR = flux(R, er);
  const double rm = S * (UL.m + UR.m) - (FR.m - FL.m);
  const double rq = S * (UL.q + UR.q) - (FR.q - FL.q);
  const double re = S * (UL.e + UR.e) - (FR.e - FL.e);
  auto rel = [](double a, double b, double scale) { return std::abs(a - b) / scale; };
  const double sm = std::max({std::abs(rm), std::abs(UL.m) * S, 1e-300});
  const double sq = std::max({std::abs(rq), std::abs(UL.q) * S, std::abs(FR.q - FL.q), 1e-300});
  const double se = std::max({std::abs(re), std::abs(UL.e) * S, std::abs(FR.e - FL.e), 1e-300});
  return std::max({rel(I.m, rm, sm), rel(I.q, rq, sq), rel(I.e, re, se)});
}

}  // namespace

STDG_TEST(toro_star_values) {
  const StiffenedGas air = StiffenedGas::ideal(1.4);
  for (const auto& t : kToro) {
    const ExactRiemann rp(t.L, t.R, air);
    STDG_CHECK(!rp.has_vacuum());
    STDG_CHECK_CLOSE(rp.p_star(), t.ps, t.ps_tol);
    STDG_CHECK_CLOSE(rp.u_star(), t.us, 6e-5);
    STDG_CHECK_CLOSE(rp.rho_star_left(), t.rsl, 6e-5 * std::max(1.0, t.rsl));
    STDG_CHECK_CLOSE(rp.rho_star_right(), t.rsr, 6e-5 * std::max(1.0, t.rsr));
  }
  // high-precision Sod values (Backus sod-shocktube: 0.30313017805, 0.92745262005, ...)
  const ExactRiemann sod(kToro[0].L, kToro[0].R, air);
  STDG_CHECK_CLOSE(sod.p_star(), 0.30313017805064707, 1e-10);
  STDG_CHECK_CLOSE(sod.u_star(), 0.92745262004895057, 1e-10);
  STDG_CHECK_CLOSE(sod.rho_star_left(), 0.42631942817849544, 1e-10);
}

STDG_TEST(wave_patterns) {
  const StiffenedGas air = StiffenedGas::ideal(1.4);
  const ExactRiemann sod({1.0, 0.0, 1.0}, {0.125, 0.0, 0.1}, air);
  STDG_CHECK(sod.left_wave() == WaveKind::rarefaction && sod.right_wave() == WaveKind::shock);
  const ExactRiemann t2({1.0, -2.0, 0.4}, {1.0, 2.0, 0.4}, air);
  STDG_CHECK(t2.left_wave() == WaveKind::rarefaction && t2.right_wave() == WaveKind::rarefaction);
  const ExactRiemann col({1, 5, 1}, {1, -5, 1}, air);
  STDG_CHECK(col.left_wave() == WaveKind::shock && col.right_wave() == WaveKind::shock);
  STDG_CHECK_CLOSE(col.u_star(), 0.0, 1e-12);
}

STDG_TEST(conservation_ideal_problems) {
  const StiffenedGas air = StiffenedGas::ideal(1.4);
  for (const auto& t : kToro) {
    const ExactRiemann rp(t.L, t.R, air);
    const double S = 100;
    const double d = conservation_defect(rp, t.L, air, t.R, air, S);
    std::printf("  %s conservation defect %.3e\n", t.name, d);
    STDG_CHECK(d < 5e-6);
  }
}

STDG_TEST(stiffened_water_and_water_air) {
  const StiffenedGas water{4.4, 6e8, 0};
  const StiffenedGas air = StiffenedGas::ideal(1.4);
  {  // single-EOS water shock tube
    const Primitive L{1000, 0, 1e9}, R{1000, 0, 1e5};
    const ExactRiemann rp(L, R, water);
    STDG_CHECK(rp.p_star() < 1e9 && rp.p_star() > 1e5);
    const double d = conservation_defect(rp, L, water, R, water, 6000);
    std::printf("  water-water p*=%.9g u*=%.9g defect %.3e\n", rp.p_star(), rp.u_star(), d);
    STDG_CHECK(d < 5e-6);
  }
  {  // water (left) - air (right), two EOS
    const Primitive L{1000, 0, 1e9}, R{50, 0, 1e5};
    const ExactRiemann rp(L, water, R, air);
    const double d = conservation_defect(rp, L, water, R, air, 6000);
    std::printf("  water-air p*=%.9g u*=%.9g rho*L=%.9g rho*R=%.9g defect %.3e\n", rp.p_star(),
                rp.u_star(), rp.rho_star_left(), rp.rho_star_right(), d);
    STDG_CHECK(d < 5e-6);
    // contact: pressure and velocity continuous
    const auto a = rp.sample(rp.u_star() - 1e-9), b = rp.sample(rp.u_star() + 1e-9);
    STDG_CHECK_CLOSE(a.p, b.p, 1e-6 * rp.p_star());
    STDG_CHECK_CLOSE(a.u, b.u, 1e-9);
  }
}

STDG_TEST(pressure_function_root_and_derivative) {
  const StiffenedGas g = StiffenedGas::ideal(1.4);
  const Primitive w{1.0, 0.0, 1.0};
  for (double p : {0.2, 0.9, 1.0, 1.3, 7.0}) {
    const double h = 1e-6 * p;
    const double fd = (ExactRiemann::pressure_function(p + h, w, g) -
                       ExactRiemann::pressure_function(p - h, w, g)) / (2 * h);
    STDG_CHECK_CLOSE(fd, ExactRiemann::pressure_function_derivative(p, w, g), 1e-6 * std::max(1.0, fd));
  }
  // continuity of f and f' at p = p_K (C^1 matching of shock and rarefaction branches)
  STDG_CHECK_CLOSE(ExactRiemann::pressure_function(1.0 - 1e-12, w, g), 0.0, 1e-11);
  STDG_CHECK_CLOSE(ExactRiemann::pressure_function_derivative(1.0 - 1e-9, w, g),
                   ExactRiemann::pressure_function_derivative(1.0 + 1e-9, w, g), 1e-7);
}

STDG_TEST(vacuum_cases) {
  const StiffenedGas air = StiffenedGas::ideal(1.4);
  {  // generated vacuum: strong receding rarefactions
    const Primitive L{1, -10, 1}, R{1, 10, 1};
    const ExactRiemann rp(L, R, air);
    STDG_CHECK(rp.has_vacuum());
    const auto mid = rp.sample(0.0);
    STDG_CHECK(mid.rho == 0.0);
    STDG_CHECK_CLOSE(rp.sample(-1000).rho, 1.0, 0);
    STDG_CHECK_CLOSE(rp.sample(1000).rho, 1.0, 0);
    const double d = conservation_defect(rp, L, air, R, air, 100);
    std::printf("  generated vacuum defect %.3e\n", d);
    STDG_CHECK(d < 5e-6);
  }
  {  // left initial vacuum
    const Primitive L{0, 0, 0}, R{1, 0, 1};
    const ExactRiemann rp(L, R, air);
    STDG_CHECK(rp.has_vacuum());
    STDG_CHECK(rp.sample(-100).rho == 0.0);
    STDG_CHECK_CLOSE(rp.sample(100).rho, 1.0, 0);
    // front speed -2 a/(g-1) with a = sqrt(1.4)
    const double front = -2 * std::sqrt(1.4) / 0.4;
    STDG_CHECK(rp.sample(front - 1e-9).rho == 0.0);
    STDG_CHECK(rp.sample(front + 1e-6).rho > 0.0);
    const double d = conservation_defect(rp, L, air, R, air, 100);
    STDG_CHECK(d < 5e-6);
  }
  {  // right initial vacuum
    const Primitive L{1, 0, 1}, R{0, 0, 0};
    const ExactRiemann rp(L, R, air);
    const double d = conservation_defect(rp, L, air, R, air, 100);
    STDG_CHECK(d < 5e-6);
  }
  {  // different p_inf with vacuum is rejected
    const StiffenedGas water{4.4, 6e8, 0};
    bool threw = false;
    try {
      ExactRiemann bad({1000, -3000, 1e5}, water, {1000, 3000, 1e5}, air);
    } catch (const stdg::contract_violation&) {
      threw = true;
    }
    STDG_CHECK(threw);
  }
}

STDG_TEST(random_states_conservation) {
  // deterministic pseudo-random ideal-gas problems (LCG), mixed wave patterns
  unsigned long long s = 88172645463325252ULL;
  auto uni = [&](double a, double b) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return a + (b - a) * static_cast<double>(s >> 11) / 9007199254740992.0;
  };
  const StiffenedGas g{1.67, 0.0, 0};
  for (int k = 0; k < 12; ++k) {
    const Primitive L{uni(0.1, 5), uni(-1, 1), uni(0.1, 5)}, R{uni(0.1, 5), uni(-1, 1), uni(0.1, 5)};
    const ExactRiemann rp(L, R, g);
    if (rp.has_vacuum()) continue;
    const double d = conservation_defect(rp, L, g, R, g, 20);
    STDG_CHECK(d < 5e-6);
  }
}

int main() { return stdg::test::run_all(); }
