// WP-CLOS (issue #92): smoothness at the regime boundaries (T9 §9, (R-S)), behaviour at
// vanishing phase down to the residual volume fraction (R-V), admissibility (D19), the
// balances of the process W and of the interphase processes, entropy production, options.
//
// C^1 is checked with exact (dual) derivatives on both sides of each branch point b. On each
// side separately the derivative is Lipschitz; its constant L is measured as the largest
// difference quotient of the exact derivative between consecutive points b +- h0 2^-k,
// k = 0..30, on each side separately (cells down to 1e-9 h0, below the smallest h tested, so
// L includes the second derivative next to b; rounding in the small cells can only enlarge L,
// by at most about eps |f'| / (1e-9 h0), far below any jump of the derivative). Across b the one-sided derivatives at b - h and b + h must then differ by at
// most L 2h (plus the rounding of the two derivatives, 64 unit round-offs each), for
// h = 1e-2, 1e-4, 1e-6 times h0: a jump in the derivative violates this for small h, a C^1
// function with Lipschitz derivative meets it.

#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <string>

#include "closures_test_util.hpp"

using namespace stdg;
using namespace stdg::closures;
using namespace stdg::closures::test;

namespace {

const channel CH{18.29e-3, 218.7};

using D = dual<1>;

phase_point<D> lift(const phase_point<real>& p) {
  phase_point<D> q;
  q.alpha = p.alpha;
  q.rho = p.rho;
  q.u = p.u;
  q.p = p.p;
  q.T = p.T;
  q.h = p.h;
  q.s = p.s;
  q.mu = p.mu;
  q.lambda = p.lambda;
  q.cp = p.cp;
  return q;
}

/// Derivatives of the 12 outputs with respect to one input (index j of pack()) at x_j = b.
std::array<real, n_out> derivative_at(inputs<real> in, std::size_t j, real b, const closure_set& o) {
  auto x = pack(in);
  x[j] = b;
  std::array<D, n_in> xd;
  for (std::size_t i = 0; i < n_in; ++i) xd[i] = D(x[i]);
  xd[j].d[0] = 1;
  const auto id = unpack(xd);
  const auto y = outputs(evaluate(id.l, id.v, id.sat, id.Tw, CH, o));
  std::array<real, n_out> d{};
  for (std::size_t i = 0; i < n_out; ++i) d[i] = y[i].d[0];
  return d;
}

/// Largest ratio jump / bound over the outputs of deriv(x) (exact derivatives at x) across b,
/// with the one-sided Lipschitz constants measured as described at the top.
template <std::size_t m, class F>
real c1_ratio(F&& deriv, real b, real h0, bool print = true) {
  std::array<real, m> L{};
  for (const real side : {-1.0, 1.0}) {
    // geometric grid b + side h0 2^-k, k = 0..30, on one side of b only
    std::array<real, m> prev = deriv(b + side * h0);
    real xp = h0;
    for (int k = 1; k <= 30; ++k) {
      const real xk = h0 * std::ldexp(1.0, -k);
      const std::array<real, m> d = deriv(b + side * xk);
      for (std::size_t i = 0; i < m; ++i) L[i] = std::max(L[i], std::abs(d[i] - prev[i]) / (xp - xk));
      prev = d;
      xp = xk;
    }
  }
  real worst = 0;
  for (const real f : {1e-2, 1e-4, 1e-6}) {
    const real h = f * h0;
    const std::array<real, m> dl = deriv(b - h), dr = deriv(b + h);
    for (std::size_t i = 0; i < m; ++i) {
      const real jump = std::abs(dr[i] - dl[i]);
      const real bound = L[i] * 2 * h + 64 * eps * (std::abs(dl[i]) + std::abs(dr[i]));
      worst = std::max(worst, jump / (bound > 0 ? bound : 1.0));
      if (print && jump > bound) std::printf("    output %zu: jump %.3e > bound %.3e at h = %.1e\n", i, jump, bound, h);
    }
  }
  return worst;
}

/// One-sided derivative jumps of the closure outputs in input j across b.
void check_c1(const char* what, const inputs<real>& in, std::size_t j, real b, real h0, const closure_set& o) {
  const real worst = c1_ratio<n_out>([&](real x) { return derivative_at(in, j, x, o); }, b, h0);
  std::printf("  %-44s max jump / bound = %.3f\n", what, worst);
  STDG_CHECK(worst <= 1.0);
}

}  // namespace

// Boiling onset T_w = T_s: q''_nb = B x_+^m (m >= 2) and psi_delta are C^1 with Lipschitz
// derivative (T9 §3.3, §3.4); h0 = 0.1 K (a few delta).
STDG_TEST(c1_at_boiling_onset) {
  const real Ts = if97_saturation<real>(6.895e6, 6.895e6).T;
  for (const boiling_law law : {boiling_law::gorenflo, boiling_law::thom, boiling_law::jens_lottes}) {
    const closure_set& o = set_of(law);
    const auto in = sg_state(0.3, Ts - 0.4, Ts + 0.2, 1.4, 1.9, Ts);
    char buf[64];
    std::snprintf(buf, sizeof buf, "T_w across T_s, %s", to_string(law));
    check_c1(buf, in, 24, Ts, 0.1, o);
  }
}

// Phase velocity through zero: wall friction is analytic at u_k = 0, h_c,k is constant below
// re_laminar (dNu/dRe = 0), the drag |u_r| u_r is C^1 (T9 Prop. 4.2(c), 5.2(a)); h0 = 1 mm/s.
STDG_TEST(c1_at_zero_velocity) {
  const real Ts = if97_saturation<real>(6.895e6, 6.895e6).T;
  const closure_set& o = set_of();
  for (const std::size_t j : {std::size_t{2}, std::size_t{12}}) {  // u_1, u_2
    const auto in = sg_state(0.4, Ts - 0.3, Ts + 0.4, 0.0, 0.0, Ts + 2.0);
    check_c1(j == 2 ? "u_1 through 0 (u_2 = 0)" : "u_2 through 0 (u_1 = 0)", in, j, 0.0, 1e-3, o);
  }
}

// h_c,k at u_k = 0 has zero derivative exactly (review of #120, B3(a)), and the friction
// slope is -32 Phi alpha_k mu_k / D_h^2 (T9 Prop. 4.2(c)) on both sides.
STDG_TEST(laminar_limits_at_rest) {
  const real Ts = if97_saturation<real>(6.895e6, 6.895e6).T;
  auto in = sg_state(0.4, Ts - 0.3, Ts + 0.4, 0.0, 0.0, Ts + 2.0);
  const auto o = options();
  for (const real u : {-1e-9, 0.0, 1e-9}) {
    auto l = lift(in.l);
    l.u = D::variable(u, 0);
    const auto h = convective_htc(l, CH.hydraulic_diameter, o.nusselt);
    STDG_CHECK(h.d[0] == 0.0);
    const auto tau = wall_friction(l, CH.hydraulic_diameter, D(o.phi), 0.0, o.friction);
    const real slope = -32 * o.phi * in.l.alpha * in.l.mu / (CH.hydraulic_diameter * CH.hydraulic_diameter);
    STDG_CHECK_CLOSE(tau.d[0], slope, 8 * eps * std::abs(slope));
  }
}

// Interphase Nusselt number analytic in the slip (depends on u_r^2): H_k has zero
// derivative in u_r at zero slip, and dH/du_r is odd in u_r.
STDG_TEST(interphase_conductances_even_in_slip) {
  const real Ts = if97_saturation<real>(6.895e6, 6.895e6).T;
  const auto in = sg_state(0.4, Ts - 0.3, Ts + 0.4, 1.0, 1.0, Ts + 2.0);
  for (const real s : {0.0, 0.3}) {
    auto l = lift(in.l), v = lift(in.v);
    v.u = D::variable(1.0 + s, 0);
    const auto Hp = interphase_conductances(interphase_nusselt::ranz_marshall_power_mean, l, v, D(in.sat.sigma), 2.0);
    v.u = D::variable(1.0 - s, 0);
    const auto Hm = interphase_conductances(interphase_nusselt::ranz_marshall_power_mean, l, v, D(in.sat.sigma), 2.0);
    STDG_CHECK(Hp.H1.v == Hm.H1.v && Hp.H2.v == Hm.H2.v);
    STDG_CHECK_CLOSE(Hp.H1.d[0], -Hm.H1.d[0], 8 * eps * std::abs(Hp.H1.d[0]));
    STDG_CHECK_CLOSE(Hp.H2.d[0], -Hm.H2.d[0], 8 * eps * std::abs(Hp.H2.d[0]));
    if (s == 0.0) STDG_CHECK(Hp.H1.d[0] == 0.0 && Hp.H2.d[0] == 0.0);
  }
  // Nu_ext(0) = 2 and Nu_ext -> 0.6 Re^1/2 Pr^1/3 (t9_smoothness (3)): the power-4 mean
  STDG_CHECK(nusselt_exterior(interphase_nusselt::ranz_marshall_power_mean, 0.0, 1.3) == 2.0);
}

// Nusselt transition band edges (C^3 septic smoothstep of #118) inside the wall closure:
// every output is C^1 in u_1 at the velocities of Re_1 = re_laminar and Re_1 = re_turbulent.
STDG_TEST(c1_at_nusselt_band_edges) {
  const real Ts = if97_saturation<real>(6.895e6, 6.895e6).T;
  const auto in = sg_state(0.4, Ts - 0.3, Ts + 0.4, 1.0, 1.0, Ts + 2.0);
  const closure_set& o = set_of();
  for (const real Re_edge : {o.options().nusselt.re_laminar, o.options().nusselt.re_turbulent}) {
    const real u_edge = Re_edge * in.l.mu / (in.l.rho * CH.hydraulic_diameter);
    char buf[64];
    std::snprintf(buf, sizeof buf, "u_1 across Re_1 = %.0f", Re_edge);
    check_c1(buf, in, 2, u_edge, 1e-2 * u_edge, o);
  }
}

// Negative controls of the C^1 check (T9 t9_smoothness (6)): the clipped wall weight
// min(1, alpha_1/alpha_dry) and the positive part x_+ have derivative jumps and fail it; the
// rational weight w_1 of T9 Def. 3.1 passes.
STDG_TEST(c1_check_negative_controls) {
  const real ad = 4 * 25e-6 / CH.hydraulic_diameter;
  auto clipped = [&](real a) {
    const D x = D::variable(a, 0);
    const D r = a < ad ? x / ad : D(1.0);
    return std::array<real, 1>{r.d[0]};
  };
  auto rational = [&](real a) {
    const D x = D::variable(a, 0);
    return std::array<real, 1>{wall_weights(x, D(1.0) - x, ad).w1.d[0]};
  };
  auto kink = [&](real a) { return std::array<real, 1>{pos(D::variable(a, 0)).d[0]}; };
  const real r1 = c1_ratio<1>(clipped, ad, 1e-2 * ad, false), r2 = c1_ratio<1>(rational, ad, 1e-2 * ad);
  const real r3 = c1_ratio<1>(kink, 0.0, 1e-2, false);
  std::printf("  min(1, alpha/alpha_dry): %.3e; x_+: %.3e; w_1: %.3f\n", r1, r3, r2);
  STDG_CHECK(r1 > 1 && r3 > 1 && r2 <= 1);
}

// (R-V) sources per unit alpha_k bounded for alpha_k -> 0, down to alpha_min = u^(1/3)
// (D19 default) and below (t9_smoothness (5)): the growth relative to alpha_k = 1e-2 is at
// most 1 + 1e-2/alpha_dry, the exact limit of w_1/alpha_1 = 1/(alpha_1 + alpha_dry).
STDG_TEST(vanishing_phase_bounded_per_alpha) {
  const real Ts = if97_saturation<real>(6.895e6, 6.895e6).T;
  const closure_set& cs = set_of();
  const closure_options& o = cs.options();
  const real alpha_dry = 4 * o.film_thickness / CH.hydraulic_diameter;
  std::vector<real> alphas;
  for (int e = 2; e <= 10; ++e) alphas.push_back(std::pow(10.0, -e));
  alphas.push_back(o.alpha_min);
  real worst = 0;
  std::array<real, 6> ref_l{}, ref_v{};
  for (std::size_t i = 0; i < alphas.size(); ++i) {
    const real a = alphas[i];
    // trace liquid: what acts on the liquid, per alpha_1
    auto tl = sg_state(1 - a, Ts - 0.2, Ts + 3.0, 1.0, 5.0, Ts + 4.0);
    tl.l.alpha = a;  // exactly (1 - (1 - a) carries the rounding of 1 - a)
    const auto rl = evaluate(tl.l, tl.v, tl.sat, tl.Tw, CH, cs);
    STDG_CHECK(rl.status.status == euler::eos_status::in_table);
    const std::array<real, 6> sl{rl.wall.flux.to_liquid / a, rl.gamma_wall / a, rl.tau_wall[0] / a,
                                 rl.drag_coeff / a, rl.H.H1 / a, rl.H.H2 / a};
    // trace vapour: what acts on the vapour, per alpha_2 (Gamma_w feeds it: bounded source)
    auto tv = sg_state(a, Ts - 0.2, Ts + 3.0, 1.0, 5.0, Ts + 4.0);
    tv.v.alpha = a;
    const auto rv = evaluate(tv.l, tv.v, tv.sat, tv.Tw, CH, cs);
    const std::array<real, 6> sv{rv.wall.flux.to_vapour / a, rv.tau_wall[1] / a, rv.drag_coeff / a, rv.H.H1 / a,
                                 rv.H.H2 / a, rv.gamma_interphase / a};
    if (i == 0) {
      ref_l = sl;
      ref_v = sv;
    }
    for (std::size_t k = 0; k < 6; ++k) {
      worst = std::max(worst, std::abs(sl[k] / ref_l[k]));
      worst = std::max(worst, std::abs(sv[k] / ref_v[k]));
      STDG_CHECK(std::isfinite(sl[k]) && std::isfinite(sv[k]));
    }
    if (a == o.alpha_min) STDG_CHECK(rl.status.phases_below_alpha_min == 0);
  }
  // the limit is approached from below; the ratios carry a few roundings (8 eps relative)
  const real limit = 1 + 1e-2 / alpha_dry;
  std::printf("  largest growth of a source per alpha_k from 1e-2 to 1e-10 and alpha_min: %.12f (limit %.12f)\n", worst,
              limit);
  STDG_CHECK(worst <= limit * (1 + 8 * eps));
}

// Balances (T9 Def. 2.3, T2 §4): the mixture mass and momentum are conserved by every
// exchange (momentum changes only by the wall friction), and the mixture energy gains exactly
// the wall heat a_w (q''_1 + q''_2 + q''_e). Rounding bound: 16 roundings of the largest term.
// Entropy: production >= 0 (T9 Prop. 4.2, 5.2, 5.4) on random admissible states.
STDG_TEST(balances_and_production) {
  const auto sat0 = if97_saturation<real>(6.895e6, 6.895e6);
  std::mt19937_64 rng(92);
  std::uniform_real_distribution<real> U(0.0, 1.0);
  real worst_m = 0, worst_q = 0, worst_e = 0, min_prod = 1;
  for (int k = 0; k < 400; ++k) {
    const real a2 = std::pow(10.0, -8 * U(rng)) * (U(rng) < 0.5 ? 1 : -1);
    const real alpha2 = a2 > 0 ? a2 : 1 + a2;
    const real dp = (U(rng) - 0.5) * 4e5;
    const real p1 = 6.895e6, p2 = p1 + dp;
    const real Ts = if97_saturation<real>(p1, p2).T;
    const auto in = sg_state(alpha2, Ts + (U(rng) - 0.7) * 10, Ts + (U(rng) - 0.3) * 20, (U(rng) - 0.3) * 4,
                             (U(rng) - 0.3) * 8, Ts + (U(rng) - 0.3) * 12, p1, p2);
    const closure_set& o = set_of(k % 3 == 0 ? boiling_law::gorenflo : k % 3 == 1 ? boiling_law::thom : boiling_law::jens_lottes,
                           k % 2 ? drift_model::bundle_bestion : drift_model::pipe_ishii);
    const auto r = evaluate(in.l, in.v, in.sat, in.Tw, CH, o);
    if (r.status.status == euler::eos_status::invalid) continue;
    const real U_ = interface_velocity(in.l, in.v);
    const real sm = r.rows[0].mass + r.rows[1].mass;
    const real scale_m = std::abs(r.gamma_wall) + std::abs(r.gamma_interphase);
    const real sq = r.rows[0].momentum + r.rows[1].momentum - r.tau_wall[0] - r.tau_wall[1];
    const real scale_q = std::abs(r.gamma_wall * in.l.u) + std::abs(r.gamma_interphase * U_) + std::abs(r.drag_force) +
                         std::abs(r.tau_wall[0]) + std::abs(r.tau_wall[1]);
    const real qw = CH.heated_area_density * r.wall.flux.total();
    const real se = r.rows[0].energy + r.rows[1].energy - qw;
    const real scale_e = std::abs(r.gamma_wall) * (std::abs(in.l.h) + std::abs(in.sat.h2) + in.l.u * in.l.u) +
                         std::abs(r.gamma_interphase) * (std::abs(r.rates.eI) + U_ * U_) +
                         std::abs(r.drag_force * U_) * 2 + std::abs(r.heat_interphase) +
                         CH.heated_area_density * (std::abs(r.wall.flux.to_liquid) + std::abs(r.wall.flux.to_vapour) +
                                                   std::abs(r.wall.flux.to_evaporation));
    worst_m = std::max(worst_m, std::abs(sm) / (16 * eps * (scale_m > 0 ? scale_m : 1)));
    worst_q = std::max(worst_q, std::abs(sq) / (16 * eps * (scale_q > 0 ? scale_q : 1)));
    worst_e = std::max(worst_e, std::abs(se) / (16 * eps * (scale_e > 0 ? scale_e : 1)));
    min_prod = std::min(min_prod, r.production);
  }
  (void)sat0;
  std::printf("  balance residuals / (16 eps scale): mass %.3f, momentum %.3f, energy %.3f; min production %.3e\n",
              worst_m, worst_q, worst_e, min_prod);
  STDG_CHECK(worst_m <= 1 && worst_q <= 1 && worst_e <= 1);
  STDG_CHECK(min_prod >= 0);
}

// D19: invalid exactly when an exact condition fails, extended for Jens-Lottes outside its
// data range while boiling, reported flags otherwise; options must be named.
STDG_TEST(admissibility_and_options) {
  const real Ts = if97_saturation<real>(6.895e6, 6.895e6).T;
  const auto o = options();
  const closure_set& cs = set_of();
  auto in = sg_state(0.4, Ts - 0.3, Ts + 0.4, 1.0, 1.5, Ts + 2.0);
  STDG_CHECK(evaluate(in.l, in.v, in.sat, in.Tw, CH, cs).status.status == euler::eos_status::in_table);
  auto bad = in;
  bad.l.alpha = 0.0;
  STDG_CHECK(evaluate(bad.l, bad.v, bad.sat, bad.Tw, CH, cs).status.status == euler::eos_status::invalid);
  bad = in;
  bad.l.h = in.sat.h2 + 1.0;
  STDG_CHECK(evaluate(bad.l, bad.v, bad.sat, bad.Tw, CH, cs).status.status == euler::eos_status::invalid);
  bad = in;
  bad.v.rho = in.l.rho;
  STDG_CHECK(evaluate(bad.l, bad.v, bad.sat, bad.Tw, CH, cs).status.status == euler::eos_status::invalid);
  bad = in;
  bad.Tw = std::numeric_limits<real>::quiet_NaN();
  STDG_CHECK(evaluate(bad.l, bad.v, bad.sat, bad.Tw, CH, cs).status.status == euler::eos_status::invalid);
  // Jens-Lottes outside 85-2500 psia while boiling: extended; not boiling: in_table
  const real p_hi = 2600 * boiling_constants::jl_psi;
  auto hp = sg_state(0.4, 600.0, 640.0, 1.0, 1.5, 660.0, p_hi, p_hi);
  hp.Tw = hp.sat.T + 2.0;
  const closure_set& oj = set_of(boiling_law::jens_lottes);
  auto st = evaluate(hp.l, hp.v, hp.sat, hp.Tw, CH, oj).status;
  STDG_CHECK(st.status == euler::eos_status::extended && st.boiling_law_outside_data && st.pressure_outside_checked_range);
  hp.Tw = hp.sat.T - 2.0;
  st = evaluate(hp.l, hp.v, hp.sat, hp.Tw, CH, oj).status;
  STDG_CHECK(st.status == euler::eos_status::in_table && st.wall_below_saturation_with_vapour);
  // options: every choice must be named
  auto throws = [&](closure_options oo) {
    try {
      (void)closure_set(oo);
    } catch (const contract_violation&) {
      return true;
    }
    return false;
  };
  auto o1 = o;
  o1.law = boiling_law::unset;
  STDG_CHECK(throws(o1));
  o1 = o;
  o1.onset = onset_model::unset;
  STDG_CHECK(throws(o1));
  o1 = o;
  o1.interphase = interphase_nusselt::unset;
  STDG_CHECK(throws(o1));
  o1 = o;
  o1.drift = drift_model::unset;
  STDG_CHECK(throws(o1));
  o1 = o;
  o1.nusselt.correlation = heat::TurbulentCorrelation::unset;
  STDG_CHECK(throws(o1));
  o1 = o;
  o1.phi = -1;
  STDG_CHECK(throws(o1));
  o1 = o;
  o1.contact_angle_deg = std::numeric_limits<real>::quiet_NaN();  // ADR 0074 §1: no default
  STDG_CHECK(throws(o1));
  o1 = o;
  o1.contact_angle_deg = 180.0;
  STDG_CHECK(throws(o1));
  o1 = o;
  o1.vapour_prandtl = prandtl_range{};  // ADR 0073 §5: computed, no default
  STDG_CHECK(throws(o1));
  o1 = o;
  o1.nusselt = heat::NusseltOptions{};  // no default correlation (D32, ADR 0073 §2)
  STDG_CHECK(throws(o1));
  STDG_CHECK(closure_options{}.nusselt.correlation == heat::TurbulentCorrelation::unset);
  std::printf("  %s\n", cs.report().c_str());
  // ADR 0073 §5: the check ran over the vapour range from IF97 and the transport properties
  const auto& mv = cs.vapour_monotonicity();
  STDG_CHECK(mv.monotone && mv.pr_lo == o.vapour_prandtl.lo && mv.pr_hi == o.vapour_prandtl.hi);
  STDG_CHECK(cs.liquid_monotonicity().monotone);
  // D30 (T9 §7.5, ADR 0074 §1, ADR 0076): the only `not read` item on a gate path is the
  // single-phase correlation (WP-HS), on the path of M1 and M2; Thom is `not read` and on no path
  int blockers = 0;
  for (const auto& it : d30_items()) {
    if (it.on_m2_path && !it.read) {
      ++blockers;
      STDG_CHECK(it.on_m1_path);
      std::printf("  D30 open gate item (M1, M2): %s (%s)\n", it.item, it.source);
    }
    if (std::strncmp(it.item, "Thom", 4) == 0) STDG_CHECK(!it.read && !it.on_m2_path && !it.on_m1_path);
  }
  STDG_CHECK(blockers == 1);
}

// ADR 0052 §5, ADR 0074 §2: evaluate() never throws. Every scalar input set to NaN, +-inf, 0,
// a negative value and 1e300, and a degenerate channel: the result is a status (invalid where
// a formula is undefined), never an exception.
STDG_TEST(evaluate_never_throws) {
  const real Ts = if97_saturation<real>(6.895e6, 6.895e6).T;
  const auto in = sg_state(0.4, Ts - 0.3, Ts + 0.4, 1.0, 1.5, Ts + 2.0);
  // Non-finite, zero, negative and extreme finite values, one input at a time. The extreme
  // finite values overflow or underflow intermediates (review B1 on #161); the result must then
  // be invalid ("non-finite result"), never a non-finite value with an admissible status.
  const real bad[] = {std::numeric_limits<real>::quiet_NaN(), std::numeric_limits<real>::infinity(),
                      -std::numeric_limits<real>::infinity(), 0.0, -1.0, 1e300, 1e150, 1e100, 1e30, 1e20, 1e10,
                      1e-30, 1e-150, 1e-300};
  int calls = 0, thrown = 0, invalid = 0, non_finite_result = 0, non_finite_admissible = 0;
  auto check = [&](const closure_result<real>& r) {
    const bool inv = r.status.status == euler::eos_status::invalid;
    invalid += inv;
    non_finite_result += inv && std::string(r.status.reason) == "non-finite result";
    if (inv) return;
    // every returned value is finite whenever the status is not invalid (ADR 0074 §2)
    bool ok = result_finite(r);
    for (const real y : outputs(r)) ok = ok && std::isfinite(y);
    non_finite_admissible += !ok;
    STDG_CHECK(ok);
  };
  for (const boiling_law law : {boiling_law::gorenflo, boiling_law::thom, boiling_law::jens_lottes}) {
    const closure_set& cs = set_of(law);
    const auto x0 = pack(in);
    for (std::size_t j = 0; j < n_in; ++j)
      for (const real b : bad) {
        auto x = x0;
        x[j] = b;
        const auto id = unpack(x);
        try {
          const auto r = evaluate(id.l, id.v, id.sat, id.Tw, CH, cs);
          check(r);
          // a non-finite input is always invalid (ADR 0074 §2)
          if (!std::isfinite(b)) STDG_CHECK(r.status.status == euler::eos_status::invalid);
        } catch (...) {
          ++thrown;
        }
        ++calls;
      }
    for (const channel ch : {channel{0.0, 218.7}, channel{-1.0, 218.7}, channel{bad[0], 218.7}, channel{18.29e-3, -1.0},
                             channel{18.29e-3, bad[1]}, channel{1e-300, 218.7}, channel{1e300, 218.7},
                             channel{18.29e-3, 1e300}}) {
      try {
        const auto r = evaluate(in.l, in.v, in.sat, in.Tw, ch, cs);
        check(r);
        if (ch.hydraulic_diameter <= 0 || !std::isfinite(ch.hydraulic_diameter) || ch.heated_area_density < 0 ||
            !std::isfinite(ch.heated_area_density))
          STDG_CHECK(r.status.status == euler::eos_status::invalid);
      } catch (...) {
        ++thrown;
      }
      ++calls;
    }
  }
  std::printf(
      "  %d evaluations with non-finite, zero, negative or extreme inputs: %d invalid (%d of them \"non-finite "
      "result\"), %d threw, %d admissible with a non-finite value\n",
      calls, invalid, non_finite_result, thrown, non_finite_admissible);
  STDG_CHECK(thrown == 0);
  STDG_CHECK(non_finite_admissible == 0);
}

int main() { return stdg::test::run_all(); }
