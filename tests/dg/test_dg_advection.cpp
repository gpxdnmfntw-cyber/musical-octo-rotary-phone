// Linear advection with the space-time DG slab (WP L0-D, issue #4; T1 tests 4, 5).
//   * order N+1 of the final-time L2 error, N = 1..6, CFL 0.5;
//   * CFL 10: final-time order >= N+1 (slab-end error dominated by the time-DG Pade
//     approximant R_{N,N+1}, T1 Rem. 7.3) and space-time L2 order N+1 (N = 1, 2);
//   * superconvergence 2N+1 of downwind values and element means at CFL 0.5 (N = 1, 2);
//   * discrete conservation (T1 C9) and the space-time energy identity (T1 Prop. 7.1).
// The asserted orders are N + 0.75 (resp. 2N + 0.75) on the finest mesh pair; the measured
// values are printed and tabulated in docs/dg.md.

#include <cstdio>
#include <vector>

#include "dg_cases.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::dg;
using namespace stdg::dg::cases;

namespace {

template <std::size_t N>
void convergence(real cfl, index_t K0, bool superconv, bool space_time) {
  solver::Context ctx;
  const RunResult a = run<LinearAdvection, N>(ctx, LinearAdvection{1.0}, advection(), K0, cfl, {},
                                              {}, Init::project, space_time, 0, K0);
  const RunResult b = run<LinearAdvection, N>(ctx, LinearAdvection{1.0}, advection(), 2 * K0, cfl,
                                              {}, {}, Init::project, space_time, 0, K0);
  STDG_CHECK(a.stats.converged && b.stats.converged);
  const real o = order(a.err, b.err);
  std::printf("  N=%zu CFL=%g K=%ld->%ld: L2(T) %.3e -> %.3e order %.2f", N, cfl, K0, 2 * K0, a.err,
              b.err, o);
  STDG_CHECK(o >= static_cast<real>(N) + 0.75);
  if (space_time) {
    const real ost = order(a.err_st, b.err_st);
    std::printf(", space-time order %.2f", ost);
    STDG_CHECK(ost >= static_cast<real>(N) + 0.75);
  }
  if (superconv) {
    const real od = order(a.err_downwind, b.err_downwind);
    const real om = order(a.err_mean, b.err_mean);
    std::printf(", downwind order %.2f, means order %.2f", od, om);
    STDG_CHECK(od >= 2 * static_cast<real>(N) + 0.75);
    STDG_CHECK(om >= 2 * static_cast<real>(N) + 0.75);
  }
  std::printf("\n");
  // Conservation (T1 C9): Delta mass == residual mean to round-off, and tiny itself.
  for (const RunResult* r : {&a, &b}) {
    STDG_CHECK(r->stats.max_mass_defect <= 1e-15);
    STDG_CHECK(r->mass_drift <= 1e-13);
  }
}

// ||u^{n+1}||^2 + ||u(t_n+) - u^n||^2 + sum_faces int [u]^2 |a| dt = ||u^n||^2 per slab.
template <std::size_t N>
void energy_identity(real cfl, real a) {
  solver::Context ctx;
  constexpr index_t K = 6;
  ScalarSlab<LinearAdvection, N> s(LinearAdvection{a}, PeriodicMesh{K, 1.0, 0.0});
  s.set_initial_project(adv_u0);
  const real dx = s.mesh().dx();
  const real dt = cfl * dx / std::abs(a);
  auto sq = [](const series<N>& p) { return cheb::integral(cheb::product(p, p)); };
  real worst = 0;
  auto cb = [&](std::span<const real> U) {
    constexpr std::size_t n1 = N + 1, nb = n1 * n1;
    real e_old = 0, e_new = 0, jt = 0, js = 0;
    for (index_t e = 0; e < K; ++e) {
      const auto Ue = U.subspan(static_cast<std::size_t>(e) * nb, nb);
      series<N> old{}, start{};
      const auto tr = s.trace(e);
      for (std::size_t k = 0; k < n1; ++k) old[k] = tr[k];
      for (std::size_t b = 0; b < n1; ++b)
        for (std::size_t k = 0; k < n1; ++k) start[k] += (b % 2 ? -1.0 : 1.0) * Ue[b * n1 + k];
      series<N> jump{};
      for (std::size_t k = 0; k < n1; ++k) jump[k] = start[k] - old[k];
      e_old += 0.5 * dx * sq(old);
      e_new += 0.5 * dx * sq(tau_end_trace<N>(Ue));
      jt += 0.5 * dx * sq(jump);
      const auto ul = xi_trace<N>(U.subspan(static_cast<std::size_t>((e + K - 1) % K) * nb, nb), +1);
      const auto ur = xi_trace<N>(Ue, -1);
      series<N> d{};
      for (std::size_t k = 0; k < n1; ++k) d[k] = ur[k] - ul[k];
      js += 0.5 * dt * std::abs(a) * sq(d);
    }
    worst = std::max(worst, std::abs(e_new + jt + js - e_old) / e_old);
  };
  MarchOptions mo;
  mo.fnorm_tol = 1e-13;
  const MarchStats st = march(ctx, s, 4, dt, mo, cb);
  STDG_CHECK(st.converged);
  std::printf("  energy identity N=%zu CFL=%g a=%g: max relative defect %.1e\n", N, cfl, a, worst);
  STDG_CHECK(worst <= 1e-12);
}

}  // namespace

STDG_TEST(advection_order_cfl05) {
  convergence<1>(0.5, 64, true, false);
  convergence<2>(0.5, 32, true, false);
  convergence<3>(0.5, 16, false, false);
  convergence<4>(0.5, 16, false, false);
  convergence<5>(0.5, 8, false, false);
  convergence<6>(0.5, 8, false, false);
}

STDG_TEST(advection_order_cfl10) {
  convergence<1>(10, 256, false, true);
  convergence<2>(10, 128, false, true);
  convergence<3>(10, 32, false, false);
  convergence<4>(10, 32, false, false);
  convergence<5>(10, 16, false, false);
  convergence<6>(10, 16, false, false);
}

STDG_TEST(advection_energy_identity) {
  for (real cfl : {0.3, 10.0}) {
    energy_identity<1>(cfl, 1.0);
    energy_identity<3>(cfl, -1.0);
    energy_identity<5>(cfl, 1.0);
  }
}

int main() { return stdg::test::run_all(); }
