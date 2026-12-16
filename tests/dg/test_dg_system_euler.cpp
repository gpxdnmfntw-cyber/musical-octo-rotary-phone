// Systems slab with the L1-A quasi-1D Euler kernels (WP L1-B): conservation, well-balanced
// rest states on a curved closed loop with area jumps and gravity, and convergence on an
// exact advected density wave; toy NCP system: conserved combination (T1 Sect. 9 test 12).
// KINSOL runs with its default tolerances (PLAN.md D16); the tests assert round-off
// identities and orders, and report solver-dependent quantities.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <vector>

#include "stdg/dg/dg.hpp"
#include "stdg/dg/euler_law.hpp"
#include "stdg/geom/centerline.hpp"
#include "system_laws.hpp"
#include "system_march.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::dg;

namespace {

constexpr real pi = std::numbers::pi;
std::mt19937 rng(99);
real rnd(real a = 1) { return std::uniform_real_distribution<real>(-a, a)(rng); }
using Ideal = EulerLaw<euler::ideal_gas>;
const euler::ideal_gas gas{};

std::vector<real> uniform_breaks(index_t K, real L = 1, real wiggle = 0) {
  std::vector<real> b(static_cast<std::size_t>(K) + 1);
  for (index_t i = 0; i <= K; ++i) {
    const real x = static_cast<real>(i) / static_cast<real>(K);
    b[static_cast<std::size_t>(i)] = L * (x + wiggle * std::sin(2 * pi * x));
  }
  return b;
}

/// Fields (A, phi) from functions of (element, s), interpolated at the CGL nodes.
template <std::size_t N, class FA, class FP>
std::vector<std::array<cheb::typed::coeffs<N>, 2>> ap_fields(const std::vector<real>& b, FA A, FP phi) {
  std::vector<std::array<cheb::typed::coeffs<N>, 2>> r(b.size() - 1);
  const auto& x = cheb::cgl_nodes<N>();
  for (std::size_t e = 0; e + 1 < b.size(); ++e) {
    std::array<real, N + 1> va{}, vp{};
    for (std::size_t j = 0; j <= N; ++j) {
      const real s = b[e] + 0.5 * (b[e + 1] - b[e]) * (1 + x[j]);
      va[j] = A(e, s);
      vp[j] = phi(e, s);
    }
    r[e][0] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(va));
    r[e][1] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(vp));
  }
  return r;
}

/// KINSOL with its default tolerances, forcing and iteration limits (D16) and the slab's D17
/// scaling; exact J v (default). Only the preconditioner is chosen.
MarchOptions kinsol_defaults(SlabSystem::Preconditioner p = SlabSystem::Preconditioner::line) {
  MarchOptions mo;
  mo.preconditioner = p;
  return mo;
}

}  // namespace

// ---------------------------------------------------------------------------- conservation

STDG_TEST(euler_conservation_constant_area) {
  // Constant A and phi: B d q~ = 0 and N = 0, so all three components are conserved (T1
  // Prop 3.3): Delta totals = sum (ds/2) int int R for ANY slab state (C9), the element
  // balance holds from both sides of every face (H), and over a march the totals change only
  // by the residual means left by the nonlinear solver.
  constexpr std::size_t N = 3;
  const auto b = uniform_breaks(8, 1.0, 0.04);
  SystemSlab<Ideal, N> s(Ideal{}, b,
                         ap_fields<N>(b, [](std::size_t, real) { return 1.3; }, [](std::size_t, real) { return 0.2; }));
  s.set_initial_project([](real x) {
    return euler::to_conservative(gas, 1 + 0.5 * std::sin(2 * pi * x), 0.5 * std::sin(2 * pi * x + 1),
                                  1 + 0.4 * std::cos(2 * pi * x), 1.3);
  });
  s.set_dt(0.05);
  const auto n = static_cast<std::size_t>(s.size());
  std::vector<real> U(n), R(n);
  s.initial_guess(U);
  for (auto& x : U) x *= 1 + rnd(0.05);
  s.residual(U, R);
  {
    SystemSlab<Ideal, N> c = s;
    const auto t0 = c.totals();
    const auto dr = c.residual_totals(R);
    c.accept(U);
    const auto t1 = c.totals();
    real err = 0, chg = 0;
    for (std::size_t k = 0; k < 3; ++k) {
      err = std::max(err, std::abs(t1[k] - t0[k] - dr[k]) / std::abs(t0[k]));
      chg = std::max(chg, std::abs(t1[k] - t0[k]) / std::abs(t0[k]));
    }
    std::printf("    random state: |dtotal - residual mean| %.2e (|dtotal| %.2e)\n", err, chg);
    STDG_CHECK(err <= 1e-14);
    STDG_CHECK(chg > 1e3 * err);
    real ferr = 0;
    for (index_t j = 0; j < c.elements(); ++j) {
      const auto [l, r] = c.face_flux_integrals(U, j);
      for (std::size_t k = 0; k < 3; ++k) ferr = std::max(ferr, std::abs(l[k] - r[k]) / (1 + std::abs(l[k])));
    }
    std::printf("    element balance, both face sides: %.2e\n", ferr);
    STDG_CHECK(ferr <= 1e-14);
  }
  solver::Context ctx;
  const auto t0 = s.totals();
  svec<3> resmean{};
  real ident = 0;
  for (int slab = 0; slab < 6; ++slab) {
    const auto tb = s.totals();
    real rm[3] = {0, 0, 0};
    const MarchStats st = march(ctx, s, 1, 0.05, kinsol_defaults(), [&](std::span<const real> Us) {
      std::vector<real> Rs(n);
      s.residual(Us, Rs);
      const auto dr = s.residual_totals(Rs);
      for (std::size_t k = 0; k < 3; ++k) rm[k] = dr[k];
    });
    STDG_CHECK(st.converged);
    const auto ta = s.totals();
    for (std::size_t k = 0; k < 3; ++k) {
      ident = std::max(ident, std::abs(ta[k] - tb[k] - rm[k]) / std::abs(t0[k]));
      resmean[k] += rm[k];
    }
  }
  const auto t1 = s.totals();
  std::printf("    march: |dtotal - residual mean| %.2e; drift %.2e %.2e %.2e (= accumulated residual means %.2e %.2e %.2e)\n",
              ident, t1[0] - t0[0], t1[1] - t0[1], t1[2] - t0[2], resmean[0], resmean[1], resmean[2]);
  STDG_CHECK(ident <= 1e-14);
}

STDG_TEST(euler_variable_area_conserves_mass_and_energy_only) {
  // With A(s) varying (no gravity) mass and energy are conserved; momentum has the genuine
  // source p d_s A (T1 Prop 3.4 with c = e_0, e_2).
  constexpr std::size_t N = 2;
  const auto b = uniform_breaks(6, 1.0, 0.03);
  SystemSlab<Ideal, N> s(Ideal{}, b,
                         ap_fields<N>(b, [](std::size_t, real x) { return 1 + 0.3 * std::sin(2 * pi * x); },
                                      [](std::size_t, real) { return 0.0; }));
  s.set_initial_project([](real x) {
    return euler::to_conservative(gas, 1 + 0.2 * std::sin(2 * pi * x), 0.3, 1.0, 1 + 0.3 * std::sin(2 * pi * x));
  });
  s.set_dt(0.05);
  const auto n = static_cast<std::size_t>(s.size());
  std::vector<real> U(n), R(n);
  s.initial_guess(U);
  for (auto& x : U) x *= 1 + rnd(0.05);
  s.residual(U, R);
  const auto t0 = s.totals();
  const auto dr = s.residual_totals(R);
  s.accept(U);
  const auto t1 = s.totals();
  const real e0 = std::abs(t1[0] - t0[0] - dr[0]), e1 = std::abs(t1[1] - t0[1] - dr[1]),
             e2 = std::abs(t1[2] - t0[2] - dr[2]);
  std::printf("    defects: mass %.2e, momentum %.2e (p dA source), energy %.2e\n", e0, e1, e2);
  STDG_CHECK(e0 <= 1e-14 * std::abs(t0[0]));
  STDG_CHECK(e2 <= 1e-14 * std::abs(t0[2]));
  STDG_CHECK(e1 > 1e6 * e0);
}

STDG_TEST(toy_ncp_conserved_combination) {
  // T1 Sect. 9 test 12: c = (1, 1), c^T B = 0, c^T S = 0: a + b conserved (identity at any
  // state), a alone is not.
  using Law = test_laws::ToyNcp;
  constexpr std::size_t N = 3;
  const auto b = uniform_breaks(8, 1.0, 0.04);
  std::vector<std::array<cheb::typed::coeffs<N>, 1>> f(b.size() - 1);
  for (auto& x : f) x[0] = cheb::typed::coeffs<N>(std::array<real, N + 1>{0.8, 0.1, 0, 0});
  SystemSlab<Law, N> s(Law{}, b, f);
  s.set_initial_project([](real x) { return svec<2>{0.6 + 0.3 * std::sin(2 * pi * x), 0.3 * std::cos(2 * pi * x)}; });
  s.set_dt(0.04);
  const auto n = static_cast<std::size_t>(s.size());
  std::vector<real> U(n), R(n);
  s.initial_guess(U);
  for (auto& x : U) x += rnd(0.05);
  s.residual(U, R);
  const auto t0 = s.totals();
  const auto dr = s.residual_totals(R);
  SystemSlab<Law, N> c = s;
  c.accept(U);
  const auto t1 = c.totals();
  const real dsum = std::abs((t1[0] + t1[1]) - (t0[0] + t0[1]) - (dr[0] + dr[1]));
  const real da = std::abs(t1[0] - t0[0] - dr[0]);
  std::printf("    toy NCP defects: a + b %.2e, a %.2e\n", dsum, da);
  STDG_CHECK(dsum <= 1e-14 * (std::abs(t0[0]) + std::abs(t0[1])));
  STDG_CHECK(da > 1e6 * dsum);
  solver::Context ctx;
  const MarchStats st = march(ctx, s, 5, 0.04, kinsol_defaults(SlabSystem::Preconditioner::block_jacobi));
  STDG_CHECK(st.converged);
  std::printf("    toy NCP march: %ld Newton / %ld Krylov over 5 slabs\n", st.newton, st.krylov);
}

// ---------------------------------------------------------------------------- well-balancing

STDG_TEST(euler_well_balanced_closed_loop_with_area_jumps_and_gravity) {
  // Closed circular loop in a vertical plane (geom::Centerline, closed), gravity g = (0,0,-1),
  // phi = -g.x = z from map_to_mesh, piecewise-constant area with jumps at every face,
  // rho = 1, u = 0, p = p0 - rho phi_h (phi_h the interpolated potential). This state lies in
  // V_N exactly and is discretely steady: the residual vanishes to round-off.
  constexpr std::size_t N = 3;
  std::vector<geom::Vec3> pts;
  const int np = 64;
  for (int k = 0; k <= np; ++k) {
    const real th = 2 * pi * k / np;
    pts.push_back({std::cos(th), 0.0, std::sin(th)});
  }
  pts.back() = pts.front();
  geom::FitOptions fo;
  fo.closed = true;
  fo.tol = 1e-10;
  const auto cl = geom::Centerline::fit(pts, fo);
  const auto br = geom::aligned_breakpoints(cl, cl.length() / 10);
  const geom::Vec3 g{0, 0, -1};
  const auto mesh = geom::map_to_mesh(cl, br, static_cast<int>(N), g);
  const auto pf = pipe_fields<N>(
      mesh, [](std::size_t e, real) { return 1.0 + 0.4 * std::sin(1.7 * static_cast<real>(e)); }, g);
  SystemSlab<Ideal, N> s(Ideal{}, pf.breaks, pf.fields);
  const real p0 = 5;
  s.set_initial_interpolate([&](index_t, real, const svec<2>& a) {
    return euler::to_conservative(gas, 1.0, 0.0, p0 - a[1], a[0]);
  });
  s.set_dt(1.0);
  const auto n = static_cast<std::size_t>(s.size());
  std::vector<real> U(n), R(n);
  s.initial_guess(U);
  s.residual(U, R);
  real rmax = 0, phimax = 0;
  for (const real v : R) rmax = std::max(rmax, std::abs(v));
  for (index_t e = 0; e < s.elements(); ++e) phimax = std::max(phimax, std::abs(s.fields_at(e, 0.3)[1]));
  std::printf("    loop: K = %td, max |phi| = %.2f, |R(rest)|_inf = %.2e\n", static_cast<std::ptrdiff_t>(s.elements()),
              phimax, rmax);
  STDG_CHECK(phimax > 0.9);
  STDG_CHECK(rmax <= 1e-14 * 16 * p0);
}

STDG_TEST(euler_stably_stratified_loop_perturbation) {
  // Same loop, smooth continuous area (T6: no face area jumps with flow), stably stratified
  // hydrostatic state rho = 1 - 0.3 phi, p = 5 - phi + 0.15 phi^2 (dp/dphi = -rho; entropy
  // increases upward) with a 1e-3 momentum perturbation. Every slab must iterate (D17: the
  // predictor residual sets the tolerance), mass is conserved to round-off, and the
  // perturbation stays bounded (Roe, #41 default); energy with gravity as a non-conservative
  // product is conserved only to truncation error and is reported.
  constexpr std::size_t N = 2;
  std::vector<geom::Vec3> pts;
  const int np = 64;
  for (int k = 0; k <= np; ++k) {
    const real th = 2 * pi * k / np;
    pts.push_back({std::cos(th), 0.0, std::sin(th)});
  }
  pts.back() = pts.front();
  geom::FitOptions fo;
  fo.closed = true;
  fo.tol = 1e-10;
  const auto cl = geom::Centerline::fit(pts, fo);
  const auto br = geom::aligned_breakpoints(cl, cl.length() / 12);
  const geom::Vec3 g{0, 0, -1};
  const auto mesh = geom::map_to_mesh(cl, br, static_cast<int>(N), g);
  const real L = cl.length();
  const auto pf = pipe_fields<N>(mesh, [&](std::size_t, real x) { return 1.0 + 0.2 * std::sin(2 * pi * x / L); }, g);
  SystemSlab<Ideal, N> s(Ideal{}, pf.breaks, pf.fields);
  s.set_initial_interpolate([&](index_t, real x, const svec<2>& a) {
    const real phi = a[1], rho = 1 - 0.3 * phi, p = 5 - phi + 0.15 * phi * phi;
    auto q = euler::to_conservative(gas, rho, 0.0, p, a[0]);
    q[1] = 1e-3 * std::sin(2 * pi * x / L);
    return q;
  });
  auto umax = [&] {
    real v = 0;
    for (index_t e = 0; e < s.elements(); ++e)
      for (const real xi : {-1.0, -0.5, 0.0, 0.5, 1.0}) v = std::max(v, std::abs(s.value(e, xi)[1]));
    return v;
  };
  const real u0 = umax();
  const auto t0 = s.totals();
  solver::Context ctx;
  const auto c = test_march::march_counted(ctx, s, 100, 0.5, kinsol_defaults());
  STDG_CHECK(c.st.converged);
  const auto t1 = s.totals();
  const real u1 = umax();
  std::printf("    stratified loop, 100 slabs of 0.5: Newton/slab %.2f, Krylov/Newton %.2f, zero-iteration slabs %ld\n",
              c.st.newton_per_slab(), c.st.krylov_per_newton(), c.zero_iteration_slabs);
  std::printf("    max |A rho u|: %.3e -> %.3e; mass defect/slab %.2e; energy drift %.2e (truncation)\n", u0, u1,
              c.st.max_mass_defect, (t1[2] - t0[2]) / t0[2]);
  STDG_CHECK(c.zero_iteration_slabs == 0);
  STDG_CHECK(c.st.max_mass_defect <= 1e-14 * std::abs(t0[0]));
  STDG_CHECK(u1 <= u0);
}

STDG_TEST(euler_well_balanced_smooth_area) {
  // Smooth A in P_N per element (continuous), no gravity, rho and p constant: exact rest state.
  constexpr std::size_t N = 4;
  const auto b = uniform_breaks(7, 2.0, 0.05);
  SystemSlab<Ideal, N> s(Ideal{}, b,
                         ap_fields<N>(b, [](std::size_t, real x) { return 1 + 0.5 * std::sin(pi * x) * std::sin(pi * x); },
                                      [](std::size_t, real) { return 0.0; }));
  s.set_initial_interpolate([](index_t, real, const svec<2>& a) { return euler::to_conservative(gas, 1.3, 0.0, 2.0, a[0]); });
  s.set_dt(0.5);
  const auto n = static_cast<std::size_t>(s.size());
  std::vector<real> U(n), R(n);
  s.initial_guess(U);
  s.residual(U, R);
  real rmax = 0;
  for (const real v : R) rmax = std::max(rmax, std::abs(v));
  std::printf("    smooth area: |R(rest)|_inf = %.2e\n", rmax);
  STDG_CHECK(rmax <= 1e-14 * 16 * 2.0);
}

// ---------------------------------------------------------------------------- convergence

namespace {

template <std::size_t N>
real density_wave_error(index_t K, real cfl, real T) {
  const real u = 1, p = 1, eps = 0.2;
  auto rho = [&](real x) { return 1 + eps * std::sin(2 * pi * x); };
  const auto b = uniform_breaks(K);
  SystemSlab<Ideal, N> s(Ideal{}, b,
                         ap_fields<N>(b, [](std::size_t, real) { return 1.0; }, [](std::size_t, real) { return 0.0; }));
  s.set_initial_project([&](real x) { return euler::to_conservative(gas, rho(x), u, p, 1.0); });
  const real c = std::sqrt(1.4 * p / (1 - eps));
  const real dt0 = cfl * (1.0 / static_cast<real>(K)) / (u + c);
  const auto nsteps = static_cast<index_t>(std::ceil(T / dt0));
  solver::Context ctx;
  const MarchStats st = march(ctx, s, nsteps, T / static_cast<real>(nsteps), kinsol_defaults());
  STDG_CHECK(st.converged);
  const auto e = s.l2_error([&](real x) { return euler::to_conservative(gas, rho(x - u * T), u, p, 1.0); });
  std::printf("      K = %3td: %td slabs, Newton/slab %.2f, Krylov/Newton %.2f, final |F| %.1e, L2(rho) %.3e\n",
              static_cast<std::ptrdiff_t>(K), static_cast<std::ptrdiff_t>(nsteps), st.newton_per_slab(),
              st.krylov_per_newton(), st.final_fnorm, e[0]);
  return e[0];
}

template <std::size_t N>
void density_wave_order(index_t K0) {
  const real e1 = density_wave_error<N>(K0, 0.5, 0.25), e2 = density_wave_error<N>(2 * K0, 0.5, 0.25);
  const real order = std::log2(e1 / e2);
  std::printf("    N = %zu: order %.2f\n", N, order);
  STDG_CHECK(order >= static_cast<real>(N) + 0.8);
}

}  // namespace

STDG_TEST(euler_density_wave_order) {
  // q = (rho(s - u t), rho u, p/(gamma-1) + rho u^2/2) with constant u, p is exact.
  density_wave_order<1>(16);
  density_wave_order<2>(8);
  density_wave_order<3>(8);
}

int main() { return stdg::test::run_all(); }
