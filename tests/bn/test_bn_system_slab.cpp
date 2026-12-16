// stdg::bn::law in the space-time DG slab of WP L1-B: SystemSlab<bn::law<3 phases>> builds
// against the current SystemLaw concept (magnitude, FluctuationPair/Jacobian valid flags,
// pointwise_operation_count), preserves a three-phase rest state with jumps of alpha, rho
// and A between elements to round-off, and marches a smooth three-phase flow with pressure
// and velocity relaxation, the trace-liquid lock and Dalton forces with KINSOL defaults
// (PLAN.md D16) and the D17 scaling. Review B3 of #121.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

#include "bn_test_util.hpp"
#include "stdg/dg/dg.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;

namespace {

using Law = law3;  // water, steam, N2
static_assert(dg::SystemLaw<Law>);
static_assert(Law::pointwise_operation_count == 344);

constexpr real pi = std::numbers::pi;

template <std::size_t N>
using slab_t = dg::SystemSlab<Law, N>;

std::vector<real> uniform_breaks(std::size_t K) {
  std::vector<real> b(K + 1);
  for (std::size_t i = 0; i <= K; ++i) b[i] = static_cast<real>(i) / static_cast<real>(K);
  return b;
}

/// Constant fields (A_e, phi = 0) per element.
template <std::size_t N>
std::vector<typename slab_t<N>::aux_series> constant_fields(const std::vector<real>& A) {
  std::vector<typename slab_t<N>::aux_series> f(A.size());
  for (std::size_t e = 0; e < A.size(); ++e) {
    std::array<real, N + 1> va{}, vp{};
    va.fill(A[e]);
    f[e][0] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(va));
    f[e][1] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(vp));
  }
  return f;
}

Law make_law(bool relax) {
  Law L(std::tuple{water, steam, nitrogen()});
  L.relax.tau_star = 1e-4;  // the lock is declared (one value per case); alpha_min: D19 default
  if (relax) {
    L.relax.kappa_p = relaxation<3>::uniform(1e-4);
    L.relax.kappa_u = relaxation<3>::uniform(3e3);
  }
  return L;
}

dg::MarchOptions kinsol_defaults() {
  dg::MarchOptions mo;
  mo.preconditioner = dg::SlabSystem::Preconditioner::line;
  return mo;
}

}  // namespace

STDG_TEST(rest_state_with_jumps_is_preserved) {
  // At rest with equal pressures in all phases and a uniform gas composition (with Dalton
  // forces a composition jump is a force, T2 Remark 5.8(3)), jumps of alpha, rho and A
  // between elements: the residual of the slab-start state held constant in time is at
  // round-off (well-balanced Roe-type fluctuations, T2 Prop. 9.5(a); relaxation and lock
  // vanish at pressure and velocity equilibrium).
  constexpr std::size_t N = 2, K = 6;
  const auto b = uniform_breaks(K);
  std::vector<real> A(K);
  for (std::size_t e = 0; e < K; ++e) A[e] = 1.0 + 0.2 * static_cast<real>(e % 3);
  slab_t<N> s(make_law(false), b, constant_fields<N>(A));
  const Law& L = s.law();
  s.set_initial_interpolate([&](index_t e, real, const std::array<real, 2>& a) {
    const auto k = static_cast<std::size_t>(e);
    primitive_data<3> w{};
    const real a0 = 0.3 + 0.1 * static_cast<real>(k % 2) + 0.02 * static_cast<real>(k);
    const real fg = 1.0 + 0.05 * static_cast<real>(k % 3);  // common factor of the gas densities
    w.alpha = {0.0, 0.6 * (1 - a0), 0.4 * (1 - a0)};
    w.rho = {750.0 + 20.0 * static_cast<real>(k), 36.0 * fg, 40.0 * fg};
    w.p = {7.0e6, 7.0e6, 7.0e6};
    return to_conservative(L.eos, w, a[0]);
  });
  s.set_dt(1e-5);
  const auto n = static_cast<std::size_t>(s.size());
  std::vector<real> U(n), R(n);
  s.initial_guess(U);
  s.residual(U, R);
  constexpr std::size_t m = Law::m, nc = (N + 1) * (N + 1);
  // relative to the D17 magnitude of each component (A alpha_k rho_k (1, c_k, c_k^2), alpha_l)
  std::array<real, m> rmax{}, umax{};
  for (std::size_t e = 0; e < K; ++e) {
    const auto Ue = L.magnitude(s.value(static_cast<index_t>(e), 0.0), s.fields_at(static_cast<index_t>(e), 0.0));
    for (std::size_t c = 0; c < m; ++c) {
      umax[c] = std::max(umax[c], Ue[c]);
      for (std::size_t i = 0; i < nc; ++i) rmax[c] = std::max(rmax[c], std::abs(R[(e * m + c) * nc + i]));
    }
  }
  real worst = 0;
  for (std::size_t c = 0; c < m; ++c) worst = std::max(worst, rmax[c] / umax[c]);
  std::printf("  N = %zu, %zu periodic elements, alpha, rho, A jumps: max_c |R_c|_inf / U_c = %.1e\n", N, K, worst);
  STDG_CHECK(worst <= 64 * eps);
  // D17 hooks of the slab: magnitudes from law.magnitude, the law's declared count
  STDG_CHECK(slab_t<N>::slab_operation_count > Law::pointwise_operation_count);
}

STDG_TEST(three_phase_flow_marches_with_kinsol_defaults) {
  // Smooth periodic water / steam / N2 flow with phase pressure and velocity differences,
  // pressure and velocity relaxation, the lock and Dalton forces: 10 slabs at acoustic CFL
  // 0.5 with KINSOL defaults (D16) and the D17 scaling. Asserted: every slab converges, every
  // state stays admissible, and the phase masses (conservative rows: B = 0, S = 0 without
  // mass transfer) change exactly by the residual means (T1 C9).
  constexpr std::size_t N = 3, K = 8;
  const auto b = uniform_breaks(K);
  slab_t<N> s(make_law(true), b, constant_fields<N>(std::vector<real>(K, 1.0)));
  const Law& L = s.law();
  s.set_initial_project([&](real x) {
    const real sn = std::sin(2 * pi * x), cs = std::cos(2 * pi * x);
    primitive_data<3> w{};
    const real a0 = 0.4 + 0.1 * sn;
    const real x1 = 0.6 + 0.05 * cs;  // gas volume share of steam
    w.alpha = {0.0, x1 * (1 - a0), (1 - x1) * (1 - a0)};
    w.rho = {780.0 + 10.0 * cs, 36.0 + 2.0 * sn, 40.0 - 1.5 * sn};
    w.u = {1.0 + 0.5 * sn, 2.0 + 0.3 * cs, 1.5 - 0.4 * sn};
    w.p = {7.0e6 * (1 + 0.01 * sn), 7.0e6 * (1 + 0.012 * sn + 0.001), 7.0e6 * (1 + 0.012 * sn)};
    return to_conservative(L.eos, w, 1.0);
  });
  const real ds = 1.0 / static_cast<real>(K);
  real smax = 0;
  for (std::size_t e = 0; e < K; ++e)
    smax = std::max(smax, L.max_speed(s.value(static_cast<index_t>(e), 0.0), {1.0, 0.0}));
  const real dt = 0.5 * ds / smax;
  solver::Context ctx;
  const auto n = static_cast<std::size_t>(s.size());
  real ident = 0;
  long newton = 0, zero_it = 0;
  bool ok = true, admissible = true;
  const auto t0 = s.totals();
  for (int slab = 0; slab < 10; ++slab) {
    const auto tb = s.totals();
    std::array<real, Law::m> rm{};
    const dg::MarchStats st = dg::march(ctx, s, 1, dt, kinsol_defaults(), [&](std::span<const real> Us) {
      std::vector<real> Rs(n);
      s.residual(Us, Rs);
      rm = s.residual_totals(Rs);
    });
    ok = ok && st.converged;
    if (!st.converged) {
      std::printf("  slab %d: %s\n", slab, st.first_failure.c_str());
      break;
    }
    newton += st.newton;
    if (st.newton == 0) ++zero_it;
    const auto ta = s.totals();
    for (std::size_t k = 0; k < 3; ++k) {
      const std::size_t c = index_u(3, k, 0);
      ident = std::max(ident, std::abs(ta[c] - tb[c] - rm[c]) / std::abs(t0[c]));
    }
    for (std::size_t e = 0; e < K; ++e)
      for (real xi : {-1.0, 0.0, 1.0})
        admissible = admissible && L.admissible(s.value(static_cast<index_t>(e), xi), {1.0, 0.0});
  }
  std::printf("  N = %zu, K = %zu, dt = %.3e s (CFL 0.5 on max_speed): converged %d, %.1f Newton/slab, "
              "%ld zero-iteration slabs; phase-mass |dtotal - residual mean| = %.1e\n",
              N, K, dt, ok ? 1 : 0, static_cast<real>(newton) / 10.0, zero_it, ident);
  STDG_CHECK(ok);
  STDG_CHECK(admissible);
  STDG_CHECK(ident <= 1e-14);
}

int main() { return stdg::test::run_all(); }
