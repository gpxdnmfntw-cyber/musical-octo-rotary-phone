// Inviscid Burgers with the space-time DG slab (WP L0-D, issue #4, #29; T1 tests 8, 9).
//   * order N+1 before shock formation (T = 0.3 < 0.64), N = 1..6, both the exact
//     product + Pi_N scheme (default) and CGL interpolation I_N;
//   * conservation (T1 C9): Delta mass == residual mean to round-off; element balance with a
//     single-valued numerical flux (T1 (H)) for every flux option;
//   * reproduction of the Python prototype P0 at identical settings.

#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <vector>

#include "dg_cases.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::dg;
using namespace stdg::dg::cases;

namespace {

template <std::size_t N>
void convergence(SlabOptions so, index_t K0) {
  solver::Context ctx;
  const RunResult a = run<Burgers, N>(ctx, Burgers{}, burgers(), K0, 0.5, so, {}, Init::project, false, 0, K0);
  const RunResult b = run<Burgers, N>(ctx, Burgers{}, burgers(), 2 * K0, 0.5, so, {}, Init::project, false, 0, K0);
  STDG_CHECK(a.stats.converged && b.stats.converged);
  const real o = order(a.err, b.err);
  std::printf("  %s N=%zu K=%ld->%ld: L2(T) %.3e -> %.3e order %.2f\n",
              so.volume == VolumeIntegration::projection ? "Pi_N" : "I_N ", N, K0, 2 * K0, a.err,
              b.err, o);
  STDG_CHECK(o >= static_cast<real>(N) + 0.75);
  for (const RunResult* r : {&a, &b}) {
    STDG_CHECK(r->stats.max_mass_defect <= 1e-15);
    STDG_CHECK(r->mass_drift <= 1e-12);
  }
}

// Slab-end (downwind) superconvergence at CFL 5 (T1 Rem. 7.3): with exact flux traces,
// Pi_N and the Godunov flux on the padded tau-grid (issue #29 amendment, Pi_N I_M with
// M >= 2N+1), the downwind values converge with 2N+1 like Rusanov; with I_N^tau G (mixed
// representations, violating (H)) they dropped to about N+1 (PR #31 review).
template <std::size_t N>
void downwind_order(SlabOptions so, index_t K0) {
  solver::Context ctx;
  const RunResult a = run<Burgers, N>(ctx, Burgers{}, burgers(), K0, 5.0, so, {}, Init::project, false, 0, K0);
  const RunResult b = run<Burgers, N>(ctx, Burgers{}, burgers(), 2 * K0, 5.0, so, {}, Init::project, false, 0, K0);
  STDG_CHECK(a.stats.converged && b.stats.converged);
  const real o = order(a.err_downwind, b.err_downwind);
  std::printf("  %s N=%zu CFL 5 K=%ld->%ld: downwind %.3e -> %.3e order %.2f (2N+1 = %zu)\n",
              so.flux == NumericalFlux::godunov ? "Godunov" : "Rusanov", N, K0, 2 * K0,
              a.err_downwind, b.err_downwind, o, 2 * N + 1);
  STDG_CHECK(o >= 2 * static_cast<real>(N) + 0.75);
}

// Element balance (T1 (3.4)) on a converged slab at CFL 2:
//   (dx/2) int (u_i(.,1) - u_i^n) + (dt/2) (int Phi_{i+1/2} - int Phi_{i-1/2}) = 0,
// with Phi single-valued (left and right evaluations agree).
template <std::size_t N>
void element_balance(SlabOptions so) {
  solver::Context ctx;
  constexpr index_t K = 8;
  ScalarSlab<Burgers, N> s(Burgers{}, PeriodicMesh{K, 1.0, 0.0}, so);
  s.set_initial_project(burgers_u0);
  const real dt = 2.0 / (static_cast<real>(K) * 0.75);
  real worst_bal = 0, worst_single = 0;
  const MarchOptions mo;
  auto cb = [&](std::span<const real> U) {
    constexpr std::size_t nb = (N + 1) * (N + 1);
    constexpr auto w = cheb::integral_weights<N + 1>();
    for (index_t i = 0; i < K; ++i) {
      const auto [pl, pr] = s.face_flux_integrals(U, i);
      const auto [ql, qr] = s.face_flux_integrals(U, (i + K - 1) % K);
      worst_single = std::max(worst_single, std::abs(pl - pr));
      const auto tr_new = tau_end_trace<N>(U.subspan(static_cast<std::size_t>(i) * nb, nb));
      const auto tr_old = s.trace(i);
      real dm = 0;
      for (std::size_t k = 0; k <= N; ++k) dm += w[k] * (tr_new[k] - tr_old[k]);
      std::vector<real> R(U.size());
      s.residual(U, R);
      real rmean = 0;  // (dx/2) int int R_i: the defect allowed by the solver tolerance
      rmean = element_integral<N>(std::span<const real>(R).subspan(static_cast<std::size_t>(i) * nb, nb));
      const real bal = 0.5 * s.mesh().dx() * (dm - rmean) + 0.5 * dt * (pl - qr);
      worst_bal = std::max(worst_bal, std::abs(bal));
    }
  };
  const MarchStats st = march(ctx, s, 2, dt, mo, cb);
  STDG_CHECK(st.converged);
  std::printf("  balance N=%zu vol=%d flux=%d speed=%d: |Phi_L - Phi_R| %.1e, element balance %.1e\n", N,
              static_cast<int>(so.volume), static_cast<int>(so.flux), static_cast<int>(so.speed),
              worst_single, worst_bal);
  STDG_CHECK(worst_single <= 1e-14);
  STDG_CHECK(worst_bal <= 1e-14);
}

template <std::size_t N>
void balance_all() {
  using VI = VolumeIntegration;
  using NF = NumericalFlux;
  using FS = FaceSpeed;
  for (VI v : {VI::projection, VI::interpolation}) {
    element_balance<N>({v, NF::rusanov, FS::slab_max});
    element_balance<N>({v, NF::rusanov, FS::pointwise});
    element_balance<N>({v, NF::godunov, FS::pointwise});
  }
}

// Discontinuous data (T1 review of PR #15): the volume term must be Pi_N d_xi f(u) with the
// derivative of the UNPROJECTED padded product (differentiate, then project). Then
// int Pi_N d_xi f = f(+1) - f(-1) with the exact traces used in D^-/+, and the mass change of
// a slab equals the residual mean exactly. "Project, then differentiate" leaves
// Pi_N f(+-1) - f(+-1) != 0, i.e. an O(1) defect at jumps.
//   (a) the identity at an arbitrary (unconverged, random) slab state, no solver involved;
//   (b) a converged march: mass defect at round-off, total mass drift at solver tolerance.
// (b) relies on the default exact J v: with KINSOL's difference quotient the slab-max speed
// can switch branch inside the increment (T1 C10 requires branches frozen within a linear
// solve), and the line search failed in the first slab for N = 3 with slab-max Rusanov.
real rough_u0(real x) {
  return (x < 0.5 ? 2.0 : -1.0) + 0.3 * std::sin(6 * std::numbers::pi * x);
}

template <std::size_t N>
void rough_conservation(SlabOptions so) {
  constexpr index_t K = 6;
  constexpr real amax = 2.3, T = 0.05;
  ScalarSlab<Burgers, N> s(Burgers{}, PeriodicMesh{K, 1.0, 0.0}, so);
  s.set_initial_project(rough_u0);
  const real m0 = s.mass();
  const real dt = 1.5 * s.mesh().dx() / amax;  // CFL 1.5, as in the review probe
  s.set_dt(dt);

  // (a) identity: mass(accept(U)) - mass = (dx/2) sum int int R(U) for any U.
  std::mt19937 rng(7);
  std::uniform_real_distribution<real> d(-0.5, 0.5);
  std::vector<real> U(static_cast<std::size_t>(s.size())), R(U.size());
  s.initial_guess(U);
  for (auto& x : U) x += d(rng);
  s.residual(U, R);
  const real dm_res = s.residual_mass(R);
  {
    ScalarSlab<Burgers, N> t = s;
    t.accept(U);
    const real id = std::abs(t.mass() - m0 - dm_res);
    std::printf("  rough N=%zu vol=%d flux=%d speed=%d: identity |dmass - res. mean| %.1e (|dmass| %.1e)",
                N, static_cast<int>(so.volume), static_cast<int>(so.flux),
                static_cast<int>(so.speed), id, std::abs(t.mass() - m0));
    STDG_CHECK(id <= 1e-14);
  }

  // (b) converged march to T.
  solver::Context ctx;
  const auto nsteps = static_cast<index_t>(std::ceil(T / dt));
  const MarchStats st = march(ctx, s, nsteps, T / static_cast<real>(nsteps), MarchOptions{});
  if (!st.converged)
    std::printf(" [failed: %s; slabs %ld/%ld, fnorm %.2e, newton %ld]", st.first_failure.c_str(), st.slabs, nsteps,
                st.final_fnorm, st.newton);
  STDG_CHECK(st.converged);
  const real drift = std::abs(s.mass() - m0);
  std::printf(", march defect %.1e, drift %.1e\n", st.max_mass_defect, drift);
  STDG_CHECK(st.max_mass_defect <= 1e-14);
  STDG_CHECK(drift <= 1e-12);
}

template <std::size_t N>
void rough_all() {
  using VI = VolumeIntegration;
  using NF = NumericalFlux;
  using FS = FaceSpeed;
  for (VI v : {VI::projection, VI::interpolation}) {
    rough_conservation<N>({v, NF::rusanov, FS::slab_max});
    rough_conservation<N>({v, NF::rusanov, FS::pointwise});
    rough_conservation<N>({v, NF::godunov, FS::pointwise});
  }
}

}  // namespace

STDG_TEST(burgers_rough_data_conservation) {
  rough_all<2>();
  rough_all<3>();
}

STDG_TEST(burgers_order_projection) {
  const SlabOptions so{};  // exact product + Pi_N, slab-max Rusanov speed
  convergence<1>(so, 64);
  convergence<2>(so, 32);
  convergence<3>(so, 32);
  convergence<4>(so, 32);
  convergence<5>(so, 32);
  convergence<6>(so, 32);
}

STDG_TEST(burgers_order_interpolation) {
  const SlabOptions so{VolumeIntegration::interpolation, NumericalFlux::rusanov, FaceSpeed::pointwise};
  convergence<1>(so, 64);
  convergence<2>(so, 32);
  convergence<3>(so, 32);
  convergence<4>(so, 32);
  convergence<5>(so, 32);
  convergence<6>(so, 32);
}

STDG_TEST(burgers_godunov_order) {
  const SlabOptions so{VolumeIntegration::projection, NumericalFlux::godunov, FaceSpeed::pointwise};
  convergence<2>(so, 32);
  convergence<4>(so, 32);
}

STDG_TEST(burgers_slab_end_order_cfl5) {
  const SlabOptions god{VolumeIntegration::projection, NumericalFlux::godunov, FaceSpeed::pointwise};
  const SlabOptions rus{};
  downwind_order<2>(rus, 128);
  downwind_order<2>(god, 128);
  downwind_order<3>(rus, 128);
  downwind_order<3>(god, 128);
}

STDG_TEST(burgers_element_balance) {
  balance_all<1>();
  balance_all<2>();
  balance_all<5>();
}

// P0 (prototypes/python/stdg1d.py, commit ea075d7, dense Newton to rms 1e-12) run with
// `run(problem, N, Ne, cfl, linear="dense")`; same settings here: CGL-interpolated u0,
// I_N volume flux, pointwise Rusanov.
STDG_TEST(reproduces_p0) {
  struct Ref {
    int prob;
    std::size_t N;
    index_t K;
    real cfl;
    real err;
  };
  const Ref refs[] = {
      {0, 1, 8, 0.5, 1.4147085497e-01},  {0, 2, 16, 0.5, 5.7519941919e-04},
      {0, 3, 16, 10, 1.2923869389e-01},  {0, 4, 16, 0.5, 1.0154329574e-06},
      {1, 1, 16, 0.5, 4.4735443159e-03}, {1, 2, 8, 2, 3.7377691828e-03},
      {1, 3, 16, 0.5, 3.0393938208e-05}, {1, 4, 16, 2, 8.2231650828e-06},
  };
  solver::Context ctx;
  const SlabOptions so{VolumeIntegration::interpolation, NumericalFlux::rusanov, FaceSpeed::pointwise};
  for (const Ref& r : refs) {
    RunResult res;
    auto go = [&]<std::size_t N>() {
      if (r.prob == 0)
        res = run<LinearAdvection, N>(ctx, LinearAdvection{1.0}, advection(), r.K, r.cfl, so, {},
                                      Init::interpolate);
      else
        res = run<Burgers, N>(ctx, Burgers{}, burgers(), r.K, r.cfl, so, {}, Init::interpolate);
    };
    switch (r.N) {
      case 1: go.template operator()<1>(); break;
      case 2: go.template operator()<2>(); break;
      case 3: go.template operator()<3>(); break;
      default: go.template operator()<4>(); break;
    }
    const real rel = std::abs(res.err - r.err) / r.err;
    std::printf("  P0 %s N=%zu K=%ld CFL=%g: C++ %.10e, P0 %.10e, rel. diff %.1e\n",
                r.prob == 0 ? "advection" : "burgers", r.N, r.K, r.cfl, res.err, r.err, rel);
    // Both solves stop at a residual of ~1e-12 (different norms), so agreement is expected
    // to ~1e-8 relative, not to round-off.
    STDG_CHECK(rel <= 1e-7);
  }
}

int main() { return stdg::test::run_all(); }
