// WP-L3 (issue #91) gates: Riemann problems of the n-phase BN law in the space-time DG slab
// under the PAD loop (system_subcell.hpp), and the water / steam / N2 slab march.
//
//  * RP1 (Dumbser et al., Table 2, via test_bn_riemann.cpp), n = 2, transmissive ends:
//    normalized L1 errors against the exact solution (bn_riemann_exact.hpp) at K = 50, 100,
//    200 (reported with the observed orders), FV element-slab counts;
//  * the same problem with n = 3, the gas split into two identical phases (uniform
//    composition: the Dalton forces vanish): difference to n = 2 (reported);
//  * D6: a liquid / gas interface between near-pure phases (alpha = 1e-3 on each side)
//    advected at uniform velocity and pressure: the PAD loop, FV element-slabs, L1 error;
//  * water / steam / N2 periodic double shock tube with every process on (pressure,
//    velocity, heat relaxation, Maxwell-Stefan drag, mass transfer, Dalton forces, lock):
//    conservation identity per slab (asserted to its rounding bound), entropy, kappa,
//    gas slip, tau_star omega_tl, alpha_min sensitivity (reported).
// Each shock case also runs with every element on the subcell rows (ADR 0057 decision 5).
// Every case reports the DMP per field (indicator of D25, ADR 0057 decision 3) and the
// total entropy change per slab against its rounding bound (with the entropy flux through
// open ends); no sign of the entropy is asserted for these slabs with transport (ADR 0057
// decision 2). Asserted (D16, D19): every slab accepted under KINSOL defaults, every
// evaluated state admissible, the conservation identity. Everything else is reported.

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "bn_riemann_exact.hpp"
#include "l3_util.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;

namespace {

constexpr std::size_t N = 2;

/// Slab-start state at reference point xi of element e (FV-encoded: the subcell average).
template <class Slab>
typename Slab::state sample(const Slab& s, index_t e, real xi) {
  if (s.start_encoding()[static_cast<std::size_t>(e)] == 0) return s.value(e, xi);
  const auto edges = cheb::subcell_edges<Slab::n1 - 1>();
  std::size_t a = 0;
  while (a + 1 < Slab::n1 && xi > edges[a + 1]) ++a;
  return s.start_subcells(e)[a];
}

struct march_result {
  bool ok = true;
  std::string why;
  index_t slabs = 0;
  long newton = 0, fv = 0, subdivisions = 0, ptc = 0, failed = 0, fv_all_failed = 0, fv_all_failed_inadmissible = 0;
  index_t refuted = 0, undecided = 0, node_invalid = 0, dmp = 0, dmp_undecided = 0;
  real dmp_excess = 0;
  std::vector<std::string> dmp_field;
  std::vector<index_t> dmp_field_violations, dmp_field_undecided;
  std::vector<real> dmp_field_excess, dmp_field_range;
  // entropy per slab (ADR 0057 decision 3): (S1 - S0 + outflow - inflow) / rounding bound
  real dS_min = std::numeric_limits<real>::infinity(), dS_sum = 0, ends_flux_max = 0;
  bool open_ends = false;
};

void add(march_result& r, const dg::SystemSubcellStats& st) {
  r.ok = st.converged;
  r.why = st.first_failure;
  r.slabs += st.slabs;
  r.newton += st.newton;
  r.fv += st.troubled_element_slabs;
  r.subdivisions += st.subdivisions;
  r.ptc += st.ptc_retries;
  r.failed += st.failed_solves;
  r.fv_all_failed += st.fv_all_failed;
  r.fv_all_failed_inadmissible += st.fv_all_failed_inadmissible;
  r.refuted += st.refuted;
  r.undecided += st.undecided;
  r.node_invalid += st.node_invalid;
  r.dmp += st.dmp_violations;
  r.dmp_undecided += st.dmp_undecided;
  r.dmp_excess = std::max(r.dmp_excess, st.dmp_max_excess);
  if (r.dmp_field.empty() && !st.dmp_field.empty()) {
    r.dmp_field = st.dmp_field;
    r.dmp_field_violations.assign(st.dmp_field.size(), 0);
    r.dmp_field_undecided.assign(st.dmp_field.size(), 0);
    r.dmp_field_excess.assign(st.dmp_field.size(), 0.0);
    r.dmp_field_range.assign(st.dmp_field.size(), 0.0);
  }
  for (std::size_t j = 0; j < st.dmp_field.size(); ++j) {
    r.dmp_field_violations[j] += st.dmp_field_violations[j];
    r.dmp_field_undecided[j] += st.dmp_field_undecided[j];
    r.dmp_field_excess[j] = std::max(r.dmp_field_excess[j], st.dmp_field_excess[j]);
    r.dmp_field_range[j] = std::max(r.dmp_field_range[j], st.dmp_field_range[j]);
  }
}

/// Entropy balance of the accepted slabs: open at the slab start (on_slab, before accept),
/// closed at the next slab start or after the march.
template <class Slab>
struct entropy_balance {
  const Slab& s;
  march_result& r;
  bool pending = false;
  real S0 = 0, out = 0;  ///< slab-start entropy; outflow - inflow through the ends
  void open(std::span<const real> U) {
    close();
    S0 = l3::total_entropy(s);
    out = 0;
    if (!s.periodic()) {
      const real fl = l3::end_entropy_flux(s, U, -1), fr = l3::end_entropy_flux(s, U, +1);
      out = fr - fl;
      r.ends_flux_max = std::max({r.ends_flux_max, std::abs(fl), std::abs(fr)});
    }
    pending = true;
  }
  void close() {
    if (!pending) return;
    pending = false;
    const real S1 = l3::total_entropy(s);
    using law_t = std::remove_cvref_t<decltype(s.law())>;
    const auto nS = static_cast<std::size_t>(law_t::pointwise_operation_count) + 2 * 33;
    const real q = (S1 - S0 + out) / verify::roundoff_bound(nS, std::abs(S0) + std::abs(S1) + std::abs(out));
    r.dS_min = std::min(r.dS_min, q);
    r.dS_sum += S1 - S0 + out;
  }
};

/// Time grid of a case (case data; ruling on #91 item 2c, ADR 0055): uniform slabs of dt, or
/// with `startup` the grid dt / 8, dt / 4, dt / 2, then dt. After the D54 fix only RP1 still
/// declares it: its first slab at CFL 1/2 does not converge without it, not even with every
/// element on the subcell rows (line search and PTC both reach their limits; measured in
/// docs/gates/L3.md, finding 3). The interface and the water / steam / N2 tube run without it.
inline real case_dt(index_t k, real dt, bool startup) {
  return !startup || k >= 3 ? dt : dt / static_cast<real>(8 >> k);
}

/// March to t_end with slabs of at most dt (case_dt), one
/// march_system_subcell call per slab; `all_fv`: the all-FV companion run (ADR 0057 decision 5).
template <class Slab>
march_result march(Slab& s, real t_end, real dt, bool all_fv = false, bool startup = false,
                   const std::function<void(std::span<const real>)>& cb = {}) {
  solver::Context ctx;
  dg::SystemSubcellOptions mo;
  mo.all_fv = all_fv;
  march_result r;
  r.open_ends = !s.periodic();
  entropy_balance<Slab> eb{s, r};
  real t = 0;
  for (index_t k = 0; t < t_end * (1 - 1e-12); ++k) {
    const real d = std::min(case_dt(k, dt, startup), t_end - t);
    const auto st = dg::march_system_subcell(ctx, s, 1, d, mo, [&](std::span<const real> U) {
      eb.open(U);
      if (cb) cb(U);
    });
    eb.close();
    add(r, st);
    if (!r.ok) break;
    t += d;
  }
  return r;
}

void print_march(const march_result& r) {
  std::printf("%s, %td slabs, %.2f Newton/slab, %ld FV element-slabs (flags: %td refuted, %td undecided, %td "
              "invalid node), %ld failed solves (all-FV: %ld, of which %ld on an inadmissible iterate), %ld PTC "
              "retries, %ld subdivisions",
              r.ok ? "accepted" : ("FAILED: " + r.why).c_str(), static_cast<std::ptrdiff_t>(r.slabs),
              r.slabs > 0 ? static_cast<real>(r.newton) / static_cast<real>(r.slabs) : 0.0, r.fv,
              static_cast<std::ptrdiff_t>(r.refuted), static_cast<std::ptrdiff_t>(r.undecided),
              static_cast<std::ptrdiff_t>(r.node_invalid), r.failed, r.fv_all_failed, r.fv_all_failed_inadmissible, r.ptc,
              r.subdivisions);
  std::printf("\n    DMP (indicator, D25 / ADR 0057): %td element-slabs, %td undecided, largest excess %.3g of the data "
              "range; per field (element-slabs / undecided / excess / data range):",
              static_cast<std::ptrdiff_t>(r.dmp), static_cast<std::ptrdiff_t>(r.dmp_undecided), r.dmp_excess);
  for (std::size_t j = 0; j < r.dmp_field.size(); ++j)
    std::printf(" %s %td/%td/%.3g/%.3g", r.dmp_field[j].c_str(), static_cast<std::ptrdiff_t>(r.dmp_field_violations[j]),
                static_cast<std::ptrdiff_t>(r.dmp_field_undecided[j]), r.dmp_field_excess[j], r.dmp_field_range[j]);
  std::printf("\n    entropy per slab (reported, no sign asserted: ADR 0057): smallest change %.3g of its rounding "
              "bound, sum %.4g J/K/m",
              r.dS_min, r.dS_sum);
  if (r.open_ends) std::printf(" (with the end fluxes; largest end flux per slab %.3g)", r.ends_flux_max);
}

// ------------------------------------------------------------------------------ RP1

const riemann::gas ideal{1.4, 0.0};
const riemann::data rp1{ideal, ideal, {1.0, 0.0, 1.0}, {0.5, 0.0, 1.0}, {2.0, 0.0, 2.0}, {1.5, 0.0, 2.0}, 0.4, 0.8};
constexpr real rp1_t = 0.10;
const stiffened_gas ideal_eos{1.4, 0.0, 1.0, 0.0, 0.0};

/// RP1 data with the gas split theta : 1 - theta into n - 1 identical phases.
template <std::size_t n>
primitive_data<n> rp1_state(real x, real theta) {
  const bool left = x < 0;
  const real a0 = left ? rp1.alpha0_l : rp1.alpha0_r;
  const auto& p0 = left ? rp1.l0 : rp1.r0;
  const auto& p1 = left ? rp1.l1 : rp1.r1;
  primitive_data<n> w{};
  w.rho[0] = p0.rho;
  w.u[0] = p0.u;
  w.p[0] = p0.p;
  for (std::size_t k = 1; k < n; ++k) {
    w.alpha[k] = (1 - a0) * (n == 2 ? 1.0 : (k == 1 ? theta : 1 - theta));
    w.rho[k] = p1.rho;
    w.u[k] = p1.u;
    w.p[k] = p1.p;
  }
  return w;
}

template <std::size_t n>
auto rp1_law() {
  if constexpr (n == 2)
    return law2(std::tuple{ideal_eos, ideal_eos});
  else
    return law3(std::tuple{ideal_eos, ideal_eos, ideal_eos}, model_options{}, no_lock<3>());
}

template <std::size_t n>
struct rp1_run {
  using law_t = decltype(rp1_law<n>());
  using slab_t = dg::SystemSlab<law_t, N>;
  l3::transmissive<law_t::m> bc;
  slab_t s;
  march_result r;
  explicit rp1_run(std::size_t K, real theta = 0.3, bool all_fv = false)
      : s(rp1_law<n>(), l3::breaks(K, -0.5, 0.5),
          l3::fields<slab_t>(l3::breaks(K, -0.5, 0.5), [](std::size_t, real) { return std::array<real, 2>{1.0, 0.0}; }),
          dg::Ends::open) {
    s.set_boundary(-1, &bc);
    s.set_boundary(+1, &bc);
    const auto& L = s.law();
    s.set_initial_project([&](real x) { return to_conservative(L.eos, rp1_state<n>(x, theta), 1.0); });
    // CFL 1/2 on the largest sound speed of the data (gas, left: sqrt(1.4 / 0.5))
    const real smax = std::sqrt(1.4 / 0.5);
    const real h = 1.0 / static_cast<real>(K);
    r = march(s, rp1_t, 0.5 * h / smax, all_fv, /*startup=*/true);  // case data, see case_dt
  }
};

/// Normalized L1 errors (alpha_0, rho_0, u_0, p_0, rho_1, u_1, p_1), 8 samples per element.
template <class Run>
std::array<real, 7> rp1_errors(const Run& run, const riemann::solution& ex) {
  const auto& s = run.s;
  const auto& L = s.law();
  const auto K = s.elements();
  const real h = 1.0 / static_cast<real>(K);
  constexpr int P = 8;
  std::array<real, 7> err{}, lo{}, hi{};
  lo.fill(std::numeric_limits<real>::infinity());
  hi.fill(-std::numeric_limits<real>::infinity());
  for (index_t e = 0; e < K; ++e)
    for (int j = 0; j < P; ++j) {
      const real xi = -1 + (2 * j + 1) / static_cast<real>(P);
      const real x = -0.5 + (static_cast<real>(e) + 0.5 * (1 + xi)) * h;
      const auto w = to_primitive(L.eos, sample(s, e, xi), 1.0);
      real rho_g = 0, mom_g = 0, pa_g = 0, a_g = 0;  // gas phases merged (n = 3)
      for (std::size_t k = 1; k < w.ph.size(); ++k) {
        a_g += w.ph[k].alpha;
        rho_g += w.ph[k].alpha * w.ph[k].rho;
        mom_g += w.ph[k].alpha * w.ph[k].rho * w.ph[k].u;
        pa_g += w.ph[k].alpha * w.ph[k].p;
      }
      const auto ex_pt = ex.sample(x / rp1_t);
      const std::array<real, 7> num{w.ph[0].alpha, w.ph[0].rho, w.ph[0].u, w.ph[0].p, rho_g / a_g, mom_g / rho_g, pa_g / a_g};
      const std::array<real, 7> exa{ex_pt.alpha0, ex_pt.ph0.rho, ex_pt.ph0.u, ex_pt.ph0.p, ex_pt.ph1.rho, ex_pt.ph1.u, ex_pt.ph1.p};
      for (std::size_t v = 0; v < 7; ++v) {
        err[v] += std::abs(num[v] - exa[v]) * h / P;
        lo[v] = std::min(lo[v], exa[v]);
        hi[v] = std::max(hi[v], exa[v]);
      }
    }
  const real c1 = std::sqrt(rp1.eos1.gamma * (rp1.l1.p + rp1.eos1.pi) / rp1.l1.rho);
  for (std::size_t v = 0; v < 7; ++v) err[v] /= (v == 2 || v == 5) ? c1 : (hi[v] > lo[v] ? hi[v] - lo[v] : std::abs(hi[v]));
  return err;
}

}  // namespace

STDG_TEST(rp1_two_phase_against_the_exact_solution) {
  const auto ex = riemann::solve(rp1);
  STDG_CHECK(ex.converged && ex.consistent);
  std::array<std::array<real, 7>, 3> e{};
  const std::array<std::size_t, 3> Ks{50, 100, 200};
  bool ok = true;
  for (std::size_t i = 0; i < 3; ++i) {
    rp1_run<2> run(Ks[i]);
    std::printf("  RP1, n = 2, N = %zu, K = %zu: ", N, Ks[i]);
    print_march(run.r);
    ok = ok && run.r.ok;
    if (!run.r.ok) {
      std::printf("\n");
      break;
    }
    e[i] = rp1_errors(run, ex);
    std::printf("\n    L1 alpha_0 %.2e rho_0 %.2e u_0 %.2e p_0 %.2e rho_1 %.2e u_1 %.2e p_1 %.2e\n", e[i][0], e[i][1],
                e[i][2], e[i][3], e[i][4], e[i][5], e[i][6]);
  }
  STDG_CHECK(ok);
  if (ok) {
    std::printf("  observed orders K = 100 -> 200:");
    for (std::size_t v = 0; v < 7; ++v) std::printf(" %.2f", std::log2(e[1][v] / e[2][v]));
    std::printf(" (first-order expectation at discontinuities: 1/2 at contacts, 1 at shocks)\n");
  }
  // ADR 0057 decision 5: the same problem with every element on the subcell rows
  for (std::size_t i = 0; i < 3; ++i) {
    rp1_run<2> run(Ks[i], 0.3, true);
    std::printf("  RP1, n = 2, all FV, K = %zu: ", Ks[i]);
    print_march(run.r);
    STDG_CHECK(run.r.ok);
    if (!run.r.ok) {
      std::printf("\n");
      break;
    }
    const auto f = rp1_errors(run, ex);
    std::printf("\n    L1 alpha_0 %.2e rho_0 %.2e u_0 %.2e p_0 %.2e rho_1 %.2e u_1 %.2e p_1 %.2e\n", f[0], f[1], f[2], f[3],
                f[4], f[5], f[6]);
  }
}

STDG_TEST(rp1_three_phase_split_gas) {
  rp1_run<2> a(100);
  rp1_run<3> b(100);
  std::printf("  n = 2: ");
  print_march(a.r);
  std::printf("\n  n = 3: ");
  print_march(b.r);
  std::printf("\n");
  {
    rp1_run<3> c(100, 0.3, true);  // ADR 0057 decision 5
    std::printf("  n = 3, all FV: ");
    print_march(c.r);
    std::printf("\n");
    STDG_CHECK(c.r.ok);
  }
  STDG_CHECK(a.r.ok && b.r.ok);
  if (!(a.r.ok && b.r.ok)) return;
  const auto ex = riemann::solve(rp1);
  const auto ea = rp1_errors(a, ex), eb = rp1_errors(b, ex);
  real d = 0;
  for (std::size_t v = 0; v < 7; ++v) d = std::max(d, std::abs(ea[v] - eb[v]));
  // pointwise difference of the merged-gas states
  real dmax = 0;
  const auto& L2 = a.s.law();
  const auto& L3 = b.s.law();
  for (index_t e = 0; e < a.s.elements(); ++e)
    for (const real xi : {-0.75, 0.0, 0.75}) {
      const auto w2 = to_primitive(L2.eos, sample(a.s, e, xi), 1.0);
      const auto w3 = to_primitive(L3.eos, sample(b.s, e, xi), 1.0);
      dmax = std::max(dmax, std::abs(w3.ph[1].alpha + w3.ph[2].alpha - w2.ph[1].alpha));
      dmax = std::max(dmax, std::abs(w3.ph[0].p - w2.ph[0].p) / 2.0);
      dmax = std::max(dmax, std::abs(w3.ph[1].u - w2.ph[1].u) / std::sqrt(1.4));
    }
  std::printf("  n = 3 split gas against n = 2, K = 100: max difference of normalized L1 errors %.2e; pointwise "
              "(alpha_gas, p_0 / 2, u_1 / c) %.2e (KINSOL default tolerance, reported)\n", d, dmax);
}

// ------------------------------------------------------------------- D6 interface

STDG_TEST(near_pure_interface_triggers_the_subcell_fallback) {
  // Water | nitrogen interface, alpha = 1e-3 of the other phase on each side, uniform
  // velocity 10 m/s and pressure 7 MPa; periodic [0, 1], the interfaces at 0.3 and 0.7.
  // 1e-6 runs as well (measured in docs/gates/L3.md: 5 min, so not in ctest).
  using L2 = law<stiffened_gas, stiffened_gas>;
  using slab_t = dg::SystemSlab<L2, N>;
  constexpr std::size_t K = 40;
  const real tr = 1e-3, u = 10.0, p = 7e6, T = 300.0;
  const auto b = l3::breaks(K);
  for (const bool all_fv : {false, true}) {  // all FV: ADR 0057 decision 5
    slab_t s(L2(std::tuple{water, nitrogen()}), b,
             l3::fields<slab_t>(b, [](std::size_t, real) { return std::array<real, 2>{1.0, 0.0}; }));
    const auto& L = s.law();
    auto data = [&](real x) {
      real y = x - std::floor(x);
      const bool liquid = y >= 0.3 && y < 0.7;
      primitive_data<2> w{};
      w.alpha = {0.0, liquid ? tr : 1 - tr};
      w.rho = {density(water, p, T), density(nitrogen(), p, T)};
      w.u = {u, u};
      w.p = {p, p};
      return w;
    };
    // piecewise constant per element (the jumps on element faces): no projection overshoot
    s.set_initial_interpolate([&](index_t e, real, const std::array<real, 2>&) {
      return to_conservative(L.eos, data((static_cast<real>(e) + 0.5) / K), 1.0);
    });
    const real c = std::sqrt(water.gamma * (p + water.p_inf) / density(water, p, T));
    const real h = 1.0 / K;
    const real dt = 2 * h / (u + c), t_end = 10 * dt;  // acoustic CFL 2, 10 slabs
    const auto r = march(s, t_end, dt, all_fv);
    std::printf("  water | N2, alpha_trace = %.0e, K = %zu, N = %zu%s: ", tr, K, N, all_fv ? ", all FV" : "");
    print_march(r);
    std::printf("\n");
    STDG_CHECK(r.ok);
    if (!r.ok) continue;
    real e = 0, amin = 1;
    for (index_t el = 0; el < s.elements(); ++el)
      for (int j = 0; j < 8; ++j) {
        const real xi = -1 + (2 * j + 1) / 8.0;
        const real x = (static_cast<real>(el) + 0.5 * (1 + xi)) * h;
        const auto w = to_primitive(L.eos, sample(s, el, xi), 1.0);
        e += std::abs(w.ph[1].alpha - data(x - u * t_end).alpha[1]) * h / 8;
        amin = std::min({amin, w.ph[0].alpha, w.ph[1].alpha});
      }
    std::printf("    L1 error of alpha_gas %.3e (exact: two contacts of height %.3f moved by %.2e); smallest alpha %.3e\n", e,
                1 - 2 * tr, u * t_end, amin);
  }
}

// ------------------------------------------------------------ water / steam / N2

namespace {

struct wsn_result {
  march_result r;
  real cons = 0, dS_min = std::numeric_limits<real>::infinity(), S_gain = 0, kappa = 0, kappa_star = 0, slip = 0;
  real omega = 0, alpha_small = 1;
  long below = 0;
  std::vector<real> alpha0;  ///< final liquid fraction at 8 samples per element
};

wsn_result water_steam_nitrogen(real alpha_min, std::size_t K, real t_end, bool all_fv = false) {
  const stiffened_gas st = saturated_steam(7.0e6, 560.0);
  law3 L(std::tuple{water, st, nitrogen()});
  L.relax.kappa_p = relaxation<3>::uniform(1e-4);
  L.relax.kappa_u = relaxation<3>::uniform(3e3);
  L.relax.kappa_t = relaxation<3>::uniform(2e5);
  L.relax.kappa_g = 5.0;
  L.relax.diffusivity = relaxation<3>::uniform(1e-5);
  L.relax.tau_star = 1e-4;
  L.relax.alpha_min = alpha_min;
  using slab_t = dg::SystemSlab<law3, N>;
  const auto b = l3::breaks(K);
  slab_t s(L, b, l3::fields<slab_t>(b, [](std::size_t, real) { return std::array<real, 2>{1.0, 0.0}; }));
  const auto& LL = s.law();
  // periodic double shock tube: the high-pressure state in about [0.25, 0.75)
  // piecewise constant per element (the jumps on element faces): no projection overshoot
  s.set_initial_interpolate([&](index_t e, real, const std::array<real, 2>&) {
    const real x = (static_cast<real>(e) + 0.5) / static_cast<real>(K);
    const bool high = x >= 0.25 && x < 0.75;
    const real p = high ? 7.0e6 : 5.0e6, T = high ? 560.0 : 540.0;
    primitive_data<3> w{};
    w.alpha = high ? std::array<real, 3>{0.0, 0.5, 0.2} : std::array<real, 3>{0.0, 0.1, 0.3};
    w.rho = {density(water, p, T), density(st, p, T), density(nitrogen(), p, T)};
    w.p = {p, p, p};
    return to_conservative(LL.eos, w, 1.0);
  });
  const real c = std::sqrt(water.gamma * (7.0e6 + water.p_inf) / density(water, 7.0e6, 560.0));
  const real h = 1.0 / static_cast<real>(K);
  const real dt = 0.5 * h / c;  // CFL 1/2 on the liquid sound speed
  wsn_result out;
  // conserved groups: water + steam mass, N2 mass, total momentum, total energy
  const std::vector<std::vector<std::size_t>> groups{{index_u(3, 0, 0), index_u(3, 1, 0)},
                                                     {index_u(3, 2, 0)},
                                                     {index_u(3, 0, 1), index_u(3, 1, 1), index_u(3, 2, 1)},
                                                     {index_u(3, 0, 2), index_u(3, 1, 2), index_u(3, 2, 2)}};
  solver::Context ctx;
  dg::SystemSubcellOptions mo;
  mo.all_fv = all_fv;
  real t = 0;
  for (index_t k = 0; t < t_end * (1 - 1e-12); ++k) {
    const real d_t = std::min(case_dt(k, dt, false), t_end - t);
    t += d_t;
    const auto t0 = s.totals();
    const real S0 = l3::total_entropy(s);
    slab_t::state rt{}, rabs{};
    const auto st1 = dg::march_system_subcell(ctx, s, 1, d_t, mo, [&](std::span<const real> U) {
      std::vector<real> R(U.size());
      s.residual(U, R);
      rt = s.residual_totals(R);
      rabs = s.residual_totals(dg::term_magnitudes(s, U));
      const auto ind = relaxation_indicators(s, U);
      out.kappa = std::max(out.kappa, ind.kappa);
      out.kappa_star = ind.kappa_star;
      out.omega = std::max(out.omega, ind.omega_max);
      out.slip = std::max(out.slip, ind.gas_slip);
      out.alpha_small = std::min(out.alpha_small, ind.alpha_smallest);
      out.below += ind.below_alpha_min;
    });
    add(out.r, st1);
    if (!out.r.ok) return out;
    const auto t1 = s.totals();
    for (const auto& g : groups) {
      real d = 0, scale = 0;
      for (const std::size_t cc : g) {
        d += t1[cc] - t0[cc] - rt[cc];
        scale += std::abs(t1[cc]) + std::abs(t0[cc]) + std::abs(rabs[cc]);
      }
      const auto nops = static_cast<std::size_t>(slab_t::slab_operation_count) + K * slab_t::nb + slab_t::nc;
      out.cons = std::max(out.cons, std::abs(d) / verify::roundoff_bound(nops, scale));
    }
    const real S1 = l3::total_entropy(s);
    const auto nS = static_cast<std::size_t>(law3::pointwise_operation_count) + 2 * 33;
    out.dS_min = std::min(out.dS_min, (S1 - S0) / verify::roundoff_bound(nS, std::abs(S0) + std::abs(S1)));
    out.S_gain += S1 - S0;
    out.r.dS_min = out.dS_min;
    out.r.dS_sum = out.S_gain;
  }
  for (index_t e = 0; e < s.elements(); ++e)
    for (int j = 0; j < 8; ++j) out.alpha0.push_back(to_primitive(LL.eos, sample(s, e, -1 + (2 * j + 1) / 8.0), 1.0).ph[0].alpha);
  return out;
}

}  // namespace

STDG_TEST(water_steam_nitrogen_slab_march) {
  const real u = std::numeric_limits<real>::epsilon();
  const std::array<real, 2> amins{std::cbrt(u), std::pow(u, 0.25)};
  constexpr std::size_t K = 50;
  const real t_end = 1e-4;
  std::array<wsn_result, 2> res;
  for (std::size_t i = 0; i < 2; ++i) {
    res[i] = water_steam_nitrogen(amins[i], K, t_end);
    const auto& r = res[i];
    std::printf("  alpha_min = %.3e, K = %zu, N = %zu: ", amins[i], K, N);
    print_march(r.r);
    std::printf("\n    conservation identity %.2e of the rounding bound; entropy change %.4e J/K/m, smallest step %.3g of "
                "its rounding bound (reported); kappa %.3g (omega %.3g), kappa* %.3g; gas slip/c_g,min %.2e; smallest alpha %.3e, "
                "states below alpha_min %ld\n",
                r.cons, r.S_gain, r.dS_min, r.kappa, r.omega, r.kappa_star, r.slip, r.alpha_small, r.below);
    STDG_CHECK(r.r.ok);
    STDG_CHECK(r.cons <= 1.0);
  }
  {
    const auto f = water_steam_nitrogen(amins[0], K, t_end, true);  // ADR 0057 decision 5
    std::printf("  alpha_min = %.3e, K = %zu, N = %zu, all FV: ", amins[0], K, N);
    print_march(f.r);
    std::printf("\n    conservation identity %.2e of the rounding bound\n", f.cons);
    STDG_CHECK(f.r.ok);
    STDG_CHECK(f.cons <= 1.0);
  }
  // tau_star omega_tl of the declared lock time for the left state (design rule (M4)),
  // with the composition gradient of the data resolved over one element
  {
    const stiffened_gas st = saturated_steam(7.0e6, 560.0);
    law3 L(std::tuple{water, st, nitrogen()}, model_options{}, no_lock<3>());
    primitive_data<3> w{};
    w.alpha = {0.0, 0.5, 0.2};
    w.rho = {density(water, 7.0e6, 560.0), density(st, 7.0e6, 560.0), density(nitrogen(), 7.0e6, 560.0)};
    w.p = {7.0e6, 7.0e6, 7.0e6};
    const auto ws = to_primitive(L.eos, to_conservative(L.eos, w, 1.0), 1.0);
    const real g = static_cast<real>(K);  // |grad x| ~ O(1) jump over one element
    std::printf("  tau_star omega_tl = %.3g (tau_star = 1e-4 s, alpha_star = 1e-2, |grad x| ~ %.0f /m)\n",
                1e-4 * trace_liquid_frequency(ws, g, 1e-2), g);
  }
  if (res[0].r.ok && res[1].r.ok) {
    real d = 0;
    for (std::size_t j = 0; j < res[0].alpha0.size(); ++j) d += std::abs(res[1].alpha0[j] - res[0].alpha0[j]) / 8 / K;
    const real dl = std::log(amins[1]) - std::log(amins[0]);
    std::printf("  alpha_min sensitivity (ADR 0019 section 4): L1 change of alpha_0 per unit ln alpha_min %.3e; entropy "
                "gain %.4e | %.4e J/K/m\n", d / dl, res[0].S_gain, res[1].S_gain);
  }
}

int main() { return stdg::test::run_all(); }
