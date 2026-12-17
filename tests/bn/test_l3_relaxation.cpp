// WP-L3 (issue #91) gates: stiff relaxation in the space-time DG slab, and phase appearance
// and disappearance (PLAN.md D5, D6, D19, D27).
//
// Spatially uniform periodic states, so the slab is the time-DG discretization of the
// relaxation ODE with every process (pressure, velocity, heat, water/steam mass transfer,
// Maxwell-Stefan drag, trace-liquid lock for n = 3), exact Jacobians, KINSOL defaults and the
// D17 scaling, under the PAD loop of system_subcell.hpp. Slabs are many relaxation times long
// (stiff: kappa >> 1 for the pressure process).
//
// Asserted (exact facts and derived bounds only):
//   * every slab is accepted, every evaluated state admissible;
//   * conservation identity: Delta totals = residual totals for water + steam mass, N2 mass,
//     total momentum and total energy, to the rounding bound of the sums (Higham);
//   * entropy: the total entropy of the slab-start data does not decrease, to the rounding
//     bound of its evaluation. Criterion 2 of issue #91, for these slabs without transport
//     only (ADR 0057 decision 1): a measured property of the time-DG, not a theorem; the
//     theory track is asked to prove or refute it (#141). If refuted it becomes a report.
// Reported: approach to equilibrium (pressure, velocity, temperature, affinity), kappa and
// kappa* (D27), FV element-slabs, and for phase appearance the change of the figures of merit
// per unit ln alpha_min between alpha_min = u^(1/3) and u^(1/4) (ADR 0019 §4).

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "l3_util.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;

namespace {

constexpr std::size_t K = 3;

template <class Law>
struct uniform_run {
  bool ok = true;
  long slabs = 0, fv = 0, newton = 0, solves = 0;
  long undecided = 0;  ///< undecided PAD certificates (D25 section 3), reported
  real cons = 0;      ///< max identity defect / rounding bound
  real drift = 0;     ///< max |Delta totals| / |totals| over mass and energy groups (KINSOL tolerance)
  real dS_min = std::numeric_limits<real>::infinity();  ///< min (S_{n+1} - S_n) / rounding bound
  real S_gain = 0;
  real kappa = 0, kappa_star = 0, omega = 0, slip = 0, alpha_small = 1;
  long below = 0;
  std::vector<std::array<real, 6>> hist;  ///< t, |dp|/p, |du|, |dT|, T |affinity|, alpha_1
  std::string why;
};

/// Primitive state of the (uniform) slab-start data.
template <class Slab>
auto start_state(const Slab& s) {
  const auto& L = s.law();
  const auto q = s.start_encoding()[0] != 0 ? s.start_subcells(0)[0] : s.value(0, 0.0);
  return to_primitive(L.eos, q, 1.0);
}

/// Disequilibrium of the liquid-steam pair: |p0 - p1| / p0, |u0 - u1|, |T0 - T1| and the
/// mass-transfer affinity X of T2 (4.4) times T0 (J/kg), with the mixing term of the steam.
template <class W>
std::array<real, 4> diseq(const W& w) {
  const auto& a = w.ph[0];
  const auto& b = w.ph[1];
  const real Ts = a.temp + b.temp;
  const real eI = (b.temp * a.h() + a.temp * b.h()) / Ts;
  const real U = (b.temp * a.u + a.temp * b.u) / Ts;
  const real sigma1 = -(b.R * std::log(gas_composition(w).x[1]));
  const real X = (eI + 0.5 * (U - a.u) * (U - a.u) - a.g()) / a.temp - (eI + 0.5 * (U - b.u) * (U - b.u) - b.g()) / b.temp - sigma1;
  return {std::abs(a.p - b.p) / a.p, std::abs(a.u - b.u), std::abs(a.temp - b.temp), std::abs(X) * a.temp};
}

template <class Law, std::size_t N>
uniform_run<Law> run_uniform(const Law& law, const primitive_data<Law::n>& w0, real dt, int nslabs) {
  using slab_t = dg::SystemSlab<Law, N>;
  constexpr std::size_t n = Law::n;
  const auto b = l3::breaks(K);
  slab_t s(law, b, l3::fields<slab_t>(b, [](std::size_t, real) { return std::array<real, 2>{1.0, 0.0}; }));
  const Law& L = s.law();
  const auto q0 = to_conservative(L.eos, w0, 1.0);
  s.set_initial_interpolate([&](index_t, real, const std::array<real, 2>&) { return q0; });
  uniform_run<Law> r;
  // conserved groups: water + steam mass, the other phase masses, total momentum, total energy
  std::vector<std::vector<std::size_t>> groups{{index_u(n, 0, 0), index_u(n, 1, 0)}};
  for (std::size_t k = 2; k < n; ++k) groups.push_back({index_u(n, k, 0)});
  std::vector<std::size_t> mom, en;
  for (std::size_t k = 0; k < n; ++k) {
    mom.push_back(index_u(n, k, 1));
    en.push_back(index_u(n, k, 2));
  }
  groups.push_back(mom);
  groups.push_back(en);
  solver::Context ctx;
  dg::SystemSubcellOptions mo;
  mo.halve_dt = true;  // D24 opt-in subdivision (path parameter), reported
  real t = 0;
  {
    const auto w = start_state(s);
    const auto d = diseq(w);
    r.hist.push_back({t, d[0], d[1], d[2], d[3], w.ph[1].alpha});
  }
  for (int k = 0; k < nslabs && r.ok; ++k) {
    const auto t0 = s.totals();
    const real S0 = l3::total_entropy(s);
    typename slab_t::state rt{}, rabs{};
    const auto st = dg::march_system_subcell(ctx, s, 1, dt, mo, [&](std::span<const real> U) {
      std::vector<real> R(U.size());
      s.residual(U, R);
      rt = s.residual_totals(R);
      rabs = s.residual_totals(dg::term_magnitudes(s, U));  // sizes of the summed terms
      const auto ind = relaxation_indicators(s, U);
      r.kappa = std::max(r.kappa, ind.kappa);
      r.kappa_star = ind.kappa_star;
      r.omega = std::max(r.omega, ind.omega_max);
      r.slip = std::max(r.slip, ind.gas_slip);
      r.alpha_small = std::min(r.alpha_small, ind.alpha_smallest);
      r.below += ind.below_alpha_min;
    });
    r.ok = st.converged;
    if (!r.ok) {
      r.why = st.first_failure;
      break;
    }
    ++r.slabs;
    r.fv += st.troubled_element_slabs;
    r.undecided += st.undecided;
    r.newton += st.newton;
    r.solves += st.solves;
    t += dt;
    const auto t1 = s.totals();
    for (const auto& g : groups) {
      real d = 0, scale = 0, tot = 0, dtot = 0;
      for (const std::size_t c : g) {
        d += t1[c] - t0[c] - rt[c];
        scale += std::abs(t1[c]) + std::abs(t0[c]) + std::abs(rabs[c]);
        tot += std::abs(t0[c]);
        dtot += t1[c] - t0[c];
      }
      const auto nops = static_cast<std::size_t>(slab_t::slab_operation_count) + K * slab_t::nb + slab_t::nc;
      r.cons = std::max(r.cons, std::abs(d) / verify::roundoff_bound(nops, scale));
      if (&g != &groups[groups.size() - 2] && tot > 0) r.drift = std::max(r.drift, std::abs(dtot) / tot);
    }
    const real S1 = l3::total_entropy(s);
    // rounding bound of the entropy evaluation: the law's pointwise count plus the quadrature
    const real Sabs = std::abs(S0) + std::abs(S1);
    const auto nS = static_cast<std::size_t>(Law::pointwise_operation_count) + 2 * 33;
    r.dS_min = std::min(r.dS_min, (S1 - S0) / verify::roundoff_bound(nS, Sabs));
    r.S_gain += S1 - S0;
    const auto w = start_state(s);
    const auto d = diseq(w);
    r.hist.push_back({t, d[0], d[1], d[2], d[3], w.ph[1].alpha});
  }
  return r;
}

template <class Run>
void print_history(const Run& r, std::size_t every) {
  for (std::size_t i = 0; i < r.hist.size(); i += every) {
    const auto& h = r.hist[i];
    std::printf("    t = %.3e s: |dp|/p %.2e, |du| %.2e m/s, |dT| %.2e K, T|X| %.2e J/kg, alpha_1 %.4e\n", h[0], h[1], h[2],
                h[3], h[4], h[5]);
  }
}

template <class Run>
void print_run(const char* name, const Run& r) {
  std::printf("  %s: %s, %ld slabs, %ld solves, %.1f Newton/slab, %ld FV element-slabs, %ld undecided certificates; conservation identity %.2e of the "
              "rounding bound, drift %.1e; entropy gain %.4e J/K/m, min step %.3g of its rounding bound (asserted >= -1: measured, not a theorem); kappa %.3g "
              "(omega %.3g), kappa* %.3g; gas slip/c_g,min %.2e; smallest alpha %.3e, states below alpha_min %ld\n",
              name, r.ok ? "accepted" : ("FAILED: " + r.why).c_str(), r.slabs, r.solves,
              r.slabs > 0 ? static_cast<real>(r.newton) / static_cast<real>(r.slabs) : 0.0, r.fv, r.undecided, r.cons, r.drift,
              r.S_gain, r.dS_min, r.kappa, r.omega, r.kappa_star, r.slip, r.alpha_small, r.below);
}

template <class Run>
void check_run(const Run& r) {
  STDG_CHECK(r.ok);
  STDG_CHECK(r.cons <= 1.0);
  // measured, not proved (ADR 0057 decision 1); no transport in these slabs
  STDG_CHECK(r.dS_min >= -1.0);
}

const stiffened_gas steam_sat = saturated_steam(7.0e6, 560.0);

}  // namespace

STDG_TEST(two_phase_relaxation_to_equilibrium) {
  using L2 = law<stiffened_gas, stiffened_gas>;
  L2 L(std::tuple{water, steam_sat});
  L.relax.kappa_p = relaxation<2>::uniform(1e-4);
  L.relax.kappa_u = relaxation<2>::uniform(3e3);
  L.relax.kappa_t = relaxation<2>::uniform(2e5);
  L.relax.kappa_g = 5.0;
  primitive_data<2> w{};
  w.alpha = {0.0, 0.4};
  w.p = {7.3e6, 6.9e6};
  w.rho = {density(water, 7.3e6, 565.0), density(steam_sat, 6.9e6, 555.0)};
  w.u = {1.0, 4.0};
  for (const real dt : {1e-3, 5e-2}) {
    const auto r = run_uniform<L2, 2>(L, w, dt, 40);
    char name[96];
    std::snprintf(name, sizeof name, "n = 2, N = 2, dt = %.0e s", dt);
    print_run(name, r);
    print_history(r, 8);
    check_run(r);
  }
  const auto r3 = run_uniform<L2, 3>(L, w, 5e-2, 20);
  print_run("n = 2, N = 3, dt = 5e-2 s", r3);
  check_run(r3);
}

STDG_TEST(three_phase_relaxation_with_lock) {
  using L3 = law<stiffened_gas, stiffened_gas, stiffened_gas>;
  L3 L(std::tuple{water, steam_sat, nitrogen()});
  L.relax.kappa_p = relaxation<3>::uniform(1e-4);
  L.relax.kappa_u = relaxation<3>::uniform(3e3);
  L.relax.kappa_t = relaxation<3>::uniform(2e5);
  L.relax.kappa_g = 5.0;
  L.relax.diffusivity = relaxation<3>::uniform(1e-5);
  L.relax.tau_star = 1e-4;  // declared, one value per case (D27)
  primitive_data<3> w{};
  for (const real a0 : {0.3, 1e-3}) {  // ordinary liquid fraction and a trace liquid (lock active)
    w.alpha = {0.0, 0.6 * (1 - a0), 0.4 * (1 - a0)};
    w.p = {7.3e6, 6.9e6, 7.1e6};
    w.rho = {density(water, 7.3e6, 565.0), density(steam_sat, 6.9e6, 555.0), density(nitrogen(), 7.1e6, 550.0)};
    w.u = {1.0, 4.0, 2.0};
    const auto r = run_uniform<L3, 2>(L, w, 2e-2, 30);
    char name[96];
    std::snprintf(name, sizeof name, "n = 3, alpha_0 = %.0e, N = 2, dt = 2e-2 s", a0);
    print_run(name, r);
    print_history(r, 10);
    check_run(r);
  }
}

STDG_TEST(phase_appearance_and_disappearance) {
  // D6 / ADR 0019 §4: appearance from the seed alpha_1 = alpha_min in superheated liquid, at
  // alpha_min = u^(1/3) and u^(1/4); disappearance of a steam fraction in subcooled liquid.
  using L2 = law<stiffened_gas, stiffened_gas>;
  L2 L(std::tuple{water, steam_sat});
  L.relax.kappa_p = relaxation<2>::uniform(1e-4);
  L.relax.kappa_u = relaxation<2>::uniform(3e3);
  L.relax.kappa_t = relaxation<2>::uniform(2e5);
  L.relax.kappa_g = 100.0;  // faster transfer than above; heat transfer to the trace phase limits the rate
  const real u = std::numeric_limits<real>::epsilon();
  std::array<real, 2> fom_a{}, fom_t{};
  const std::array<real, 2> amins{std::cbrt(u), std::pow(u, 0.25)};
  for (std::size_t i = 0; i < 2; ++i) {
    L.relax.alpha_min = amins[i];
    primitive_data<2> w{};
    w.alpha = {0.0, amins[i]};
    w.p = {7.0e6, 7.0e6};
    w.rho = {density(water, 7.0e6, 575.0), density(steam_sat, 7.0e6, 560.0)};
    const auto r = run_uniform<L2, 2>(L, w, 0.5, 80);
    char name[96];
    std::snprintf(name, sizeof name, "appearance, alpha_min = %.3e", amins[i]);
    print_run(name, r);
    print_history(r, 16);
    check_run(r);
    fom_a[i] = r.hist.back()[5];
    fom_t[i] = std::numeric_limits<real>::quiet_NaN();
    for (const auto& h : r.hist)
      if (h[5] >= 0.5 * fom_a[i]) {
        fom_t[i] = h[0];
        break;
      }
  }
  const real dl = std::log(amins[1]) - std::log(amins[0]);
  std::printf("  appearance: alpha_1(t_end) %.5e | %.5e, change per unit ln alpha_min %.3e; first slab end with "
              "alpha_1 >= alpha_1(t_end)/2 at t = %.3e | %.3e s, change per unit ln alpha_min %.3e s\n",
              fom_a[0], fom_a[1], (fom_a[1] - fom_a[0]) / dl, fom_t[0], fom_t[1], (fom_t[1] - fom_t[0]) / dl);
  for (std::size_t i = 0; i < 2; ++i) {
    L.relax.alpha_min = amins[i];
    primitive_data<2> w{};
    w.alpha = {0.0, 1e-3};
    w.p = {7.0e6, 7.0e6};
    w.rho = {density(water, 7.0e6, 500.0), density(steam_sat, 7.0e6, 560.0)};
    const auto r = run_uniform<L2, 2>(L, w, 0.5, 80);
    char name[96];
    std::snprintf(name, sizeof name, "disappearance, alpha_min = %.3e", amins[i]);
    print_run(name, r);
    print_history(r, 16);
    check_run(r);
  }
}

int main() { return stdg::test::run_all(); }
