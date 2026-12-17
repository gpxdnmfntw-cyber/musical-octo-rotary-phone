// WP-L3 (issue #91) gate: convergence order of the n-phase BN slab on a smooth problem.
//
// Exact solution: an advected contact. Every phase has the same uniform velocity u and the
// same uniform pressure p; the volume fractions and the phase temperatures (hence the phase
// densities) vary smoothly and periodically. The relaxation processes that vanish at equal
// pressures and velocities (pressure, drag, for n = 3 Maxwell-Stefan drag and the lock) are
// switched on, so their exact Jacobians enter the Newton matrix; heat and mass transfer are
// off (they would act on the temperature differences). q(s, t) = q0(s - u t) is then an
// exact solution of the PDE.
//
// Gate (PLAN.md D16, D29): the two-sided order verdict of stdg::verify (no free tolerance)
// with the design order N + 1 of the L2 error over K = 8, 16, 32 elements with dt ~ h. Run at
// the default solve level (one KINSOL solve under default settings) and at the roundoff
// level (D29: the solve repeated from its iterate to KIN_INITIAL_GUESS_OK), under the PAD
// loop of system_subcell.hpp. The default-level verdict is reported (n = 2); the roundoff
// level is the design-order evidence and is asserted (n = 2 and 3), with the validity counts
// of ADR 0061 decision 4 (zero slabs not converged at the level, zero undecided
// certificates, zero FV element-slabs, zero failed solves), which are asserted at both levels.

#include <array>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

#include "l3_util.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;

namespace {

constexpr real pi = std::numbers::pi;
constexpr real u0 = 100.0, p0 = 7.0e6, T_end = 5.0e-4;

template <class Law>
Law contact_law() {
  if constexpr (Law::n == 2) {
    Law L(std::tuple{water, steam});
    L.relax.kappa_p = relaxation<2>::uniform(1e-4);
    L.relax.kappa_u = relaxation<2>::uniform(3e3);
    return L;
  } else {
    Law L(std::tuple{water, steam, nitrogen()});
    L.relax.kappa_p = relaxation<3>::uniform(1e-4);
    L.relax.kappa_u = relaxation<3>::uniform(3e3);
    L.relax.diffusivity = relaxation<3>::uniform(1e-5);
    L.relax.tau_star = 1e-4;
    return L;
  }
}

template <class Law>
primitive_data<Law::n> contact(real s) {
  constexpr std::size_t n = Law::n;
  const real w = 2 * pi * s;
  primitive_data<n> d{};
  const real a0 = 0.4 + 0.2 * std::sin(w);
  if constexpr (n == 2) {
    d.alpha = {0.0, 1 - a0};
  } else {
    d.alpha = {0.0, (1 - a0) * (0.6 + 0.1 * std::cos(w)), (1 - a0) * (0.4 - 0.1 * std::cos(w))};
  }
  for (std::size_t k = 0; k < n; ++k) {
    d.p[k] = p0;
    d.u[k] = u0;
    const real T = 560.0 + 15.0 * std::sin(w + static_cast<real>(k));
    const std::array<stiffened_gas, 3> eos{water, steam, nitrogen()};
    d.rho[k] = density(eos[k], p0, T);
  }
  return d;
}

struct level_result {
  real err = 0;  ///< L2 error of alpha_1 (component 0)
  real err_m = 0;  ///< L2 error of the liquid mass (component index_u(n, 0, 0))
  index_t slabs = 0;
  long newton = 0, fv = 0, repeats = 0, unreached = 0, bound = 0, failed = 0;
  index_t undecided = 0, dmp = 0;
  real ratio = 0;
  bool ok = true;
};

template <class Law, std::size_t N>
level_result run(index_t K, bool roundoff) {
  using slab_t = dg::SystemSlab<Law, N>;
  const auto b = l3::breaks(static_cast<std::size_t>(K));
  slab_t s(contact_law<Law>(), b, l3::fields<slab_t>(b, [](std::size_t, real) { return std::array<real, 2>{1.0, 0.0}; }));
  const Law& L = s.law();
  auto exact = [&](real x, real t) {
    real y = x - u0 * t;
    y -= std::floor(y);
    return to_conservative(L.eos, contact<Law>(y), 1.0);
  };
  s.set_initial_project([&](real x) { return exact(x, 0.0); });
  // liquid sound speed at the coldest point bounds the wave speeds: c^2 = gamma (p + p_inf) / rho
  const real c = std::sqrt(water.gamma * (p0 + water.p_inf) / density(water, p0, 545.0));
  const real h = 1.0 / static_cast<real>(K);
  const auto nsteps = static_cast<index_t>(std::ceil(T_end * (u0 + c) / h));
  solver::Context ctx;
  dg::SystemSubcellOptions mo;
  mo.roundoff = roundoff;
  const auto st = dg::march_system_subcell(ctx, s, nsteps, T_end / static_cast<real>(nsteps), mo);
  level_result r;
  r.ok = st.converged;
  r.slabs = st.slabs;
  r.newton = st.newton;
  r.fv = st.troubled_element_slabs;
  r.failed = st.failed_solves;
  r.repeats = st.roundoff_repeats;
  r.unreached = st.roundoff_unreached;
  r.bound = st.roundoff_bound_max;
  r.ratio = st.roundoff_ratio;
  r.undecided = st.undecided;
  r.dmp = st.dmp_violations;
  const auto e = s.l2_error([&](real x) { return exact(x, T_end); });
  r.err = e[0];
  r.err_m = e[index_u(Law::n, 0, 0)];
  return r;
}

template <class Law, std::size_t N>
void order_case(bool roundoff) {
  const std::array<index_t, 3> Ks{8, 16, 32};
  std::vector<real> h, ea, em;
  bool ok = true;
  long fv = 0, unreached = 0, failed = 0;
  index_t undecided = 0;
  for (const index_t K : Ks) {
    const auto r = run<Law, N>(K, roundoff);
    std::printf("      K = %2td: %td slabs, %.2f Newton/slab, %ld failed solves, %ld FV element-slabs, %td undecided certificates, "
                "%td DMP element-slabs (reported); %ld roundoff repeats, T8 Prop. 5.2 bound <= %ld calls/slab, %ld "
                "unreached (max |F|/(gamma_n T) %.3g); L2 alpha_1 %.3e, L2 liquid mass %.3e kg/m\n",
                static_cast<std::ptrdiff_t>(K), static_cast<std::ptrdiff_t>(r.slabs),
                r.slabs > 0 ? static_cast<real>(r.newton) / static_cast<real>(r.slabs) : 0.0, r.failed, r.fv,
                static_cast<std::ptrdiff_t>(r.undecided), static_cast<std::ptrdiff_t>(r.dmp), r.repeats, r.bound,
                r.unreached, r.ratio, r.err, r.err_m);
    ok = ok && r.ok;
    fv += r.fv;
    failed += r.failed;
    unreached += r.unreached;
    undecided += r.undecided;
    h.push_back(1.0 / static_cast<real>(K));
    ea.push_back(r.err);
    em.push_back(r.err_m);
  }
  const real p = static_cast<real>(N) + 1;
  const auto va = verify::order_verdict(h, ea, p), vm = verify::order_verdict(h, em, p);
  std::printf("    n = %zu, N = %zu, %s level: orders alpha_1 %.2f, %.2f (limit %.2f +- %.2f) %s; liquid mass %.2f, "
              "%.2f (limit %.2f +- %.2f) %s; expected %.0f\n",
              Law::n, N, roundoff ? "roundoff" : "default", va.p_prev, va.p_last, va.p_limit, va.uncertainty,
              va.pass ? "pass" : "FAIL", vm.p_prev, vm.p_last, vm.p_limit, vm.uncertainty, vm.pass ? "pass" : "FAIL", p);
  STDG_CHECK(ok);
  // Validity of order evidence (ADR 0061 decision 4, D25 section 3): zero undecided
  // certificates, zero FV element-slabs, zero failed solves in every run; at the roundoff
  // level zero slabs not converged at the level. Exact counts, asserted next to the verdict.
  STDG_CHECK(undecided == 0);
  STDG_CHECK(fv == 0);
  STDG_CHECK(failed == 0);
  if (roundoff) {
    STDG_CHECK(unreached == 0);
    STDG_CHECK(va.pass);
    STDG_CHECK(vm.pass);
  }
}

}  // namespace

STDG_TEST(two_phase_contact_order) {
  for (const bool ro : {false, true}) {
    order_case<law2, 1>(ro);
    order_case<law2, 2>(ro);
    order_case<law2, 3>(ro);
  }
}

STDG_TEST(three_phase_contact_order) {
  // roundoff level only (the default level of n = 2 shows the same errors; run time)
  order_case<law3, 1>(true);
  order_case<law3, 2>(true);
  order_case<law3, 3>(true);
}

int main() { return stdg::test::run_all(); }
