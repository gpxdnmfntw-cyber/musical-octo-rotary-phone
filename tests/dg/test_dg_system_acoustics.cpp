// Linear acoustics with the systems slab (WP L1-B): spatial order N+1 against the exact
// solution, slab-end order 2N+1 of the time DG (T1 Prop 7.2: slab map = R_{N,N+1}(dt L_h),
// measured by refining dt on a fixed mesh against a fine-dt reference), block-Jacobi vs
// line-solve Krylov counts at large acoustic CFL (T1 Sect. 9 test 13, reported, not
// asserted), and a small-amplitude, tiny-CFL march (the D17 review case). KINSOL default
// tolerances and limits (D16) with the slab's D17 scaling.

#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

#include "stdg/dg/dg.hpp"
#include "system_laws.hpp"
#include "system_march.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::dg;
using test_laws::LinearAcoustics;

namespace {

constexpr real pi = std::numbers::pi;
real p0(real x) { return std::sin(2 * pi * x); }
real v0(real x) { return 0.5 * std::cos(2 * pi * x) + 0.2 * std::sin(4 * pi * x); }

std::vector<real> uniform_breaks(index_t K) {
  std::vector<real> b(static_cast<std::size_t>(K) + 1);
  for (index_t i = 0; i <= K; ++i) b[static_cast<std::size_t>(i)] = static_cast<real>(i) / static_cast<real>(K);
  return b;
}

/// KINSOL defaults (D16) and D17 scaling; only the preconditioner is chosen.
MarchOptions kinsol_defaults(SlabSystem::Preconditioner p = SlabSystem::Preconditioner::line) {
  MarchOptions mo;
  mo.preconditioner = p;
  return mo;
}

template <std::size_t N>
SystemSlab<LinearAcoustics, N> make(index_t K, real amplitude = 1) {
  const auto b = uniform_breaks(K);
  SystemSlab<LinearAcoustics, N> s(LinearAcoustics{}, b,
                                   std::vector<typename SystemSlab<LinearAcoustics, N>::aux_series>(b.size() - 1));
  s.set_initial_project([=](real x) { return svec<2>{amplitude * p0(x), amplitude * v0(x)}; });
  return s;
}

template <std::size_t N>
real spatial_error(index_t K) {
  auto s = make<N>(K);
  const real T = 0.5, dt0 = 0.5 / static_cast<real>(K) / 1.5;
  const auto n = static_cast<index_t>(std::ceil(T / dt0));
  solver::Context ctx;
  const MarchStats st = march(ctx, s, n, T / static_cast<real>(n), kinsol_defaults());
  STDG_CHECK(st.converged);
  const LinearAcoustics law{};
  const auto e = s.l2_error([&](real x) { return law.exact(p0, v0, x, T); });
  return std::hypot(e[0], e[1]);
}

/// Slab-end values after T = 0.5 with n slabs on a fixed mesh.
template <std::size_t N>
std::vector<real> slab_end(index_t K, index_t n) {
  auto s = make<N>(K);
  solver::Context ctx;
  const MarchStats st = march(ctx, s, n, 0.5 / static_cast<real>(n), kinsol_defaults());
  STDG_CHECK(st.converged);
  return {s.trace().begin(), s.trace().end()};
}

real dist(const std::vector<real>& a, const std::vector<real>& b) {
  real m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

}  // namespace

STDG_TEST(acoustics_spatial_order) {
  auto check = [](auto tag, index_t K0) {
    constexpr std::size_t N = decltype(tag)::value;
    const real e1 = spatial_error<N>(K0), e2 = spatial_error<N>(2 * K0);
    const real order = std::log2(e1 / e2);
    std::printf("    N = %zu, CFL 0.5, K %td -> %td: %.3e -> %.3e, order %.2f\n", N, static_cast<std::ptrdiff_t>(K0),
                static_cast<std::ptrdiff_t>(2 * K0), e1, e2, order);
    STDG_CHECK(order >= static_cast<real>(N) + 0.8);
  };
  check(std::integral_constant<std::size_t, 1>{}, 16);
  check(std::integral_constant<std::size_t, 2>{}, 8);
  check(std::integral_constant<std::size_t, 3>{}, 16);
}

STDG_TEST(acoustics_slab_end_order_2N_plus_1) {
  // Fixed mesh (K = 8): the spatial operator L_h is the same for every dt, so the slab-end
  // error against a fine-dt reference is the time-DG error R_{N,N+1} - exp, O(dt^{2N+1}).
  auto check = [](auto tag, index_t n0) {
    constexpr std::size_t N = decltype(tag)::value;
    const index_t K = 8;
    const auto ref = slab_end<N>(K, 2048);
    const real e1 = dist(slab_end<N>(K, n0), ref), e2 = dist(slab_end<N>(K, 2 * n0), ref);
    const real order = std::log2(e1 / e2);
    std::printf("    N = %zu, acoustic CFL %.1f -> %.1f: %.3e -> %.3e, slab-end order %.2f\n", N,
                1.5 * 8 * 0.5 / static_cast<real>(n0), 1.5 * 8 * 0.5 / static_cast<real>(2 * n0), e1, e2, order);
    STDG_CHECK(order >= 2.0 * static_cast<real>(N) + 0.6);
  };
  check(std::integral_constant<std::size_t, 1>{}, 32);
  check(std::integral_constant<std::size_t, 2>{}, 16);
  check(std::integral_constant<std::size_t, 3>{}, 16);
}

STDG_TEST(acoustics_line_vs_block_jacobi) {
  // T1 Sect. 9 test 13: Krylov iterations per Newton step, acoustic CFL 1 and 12. The counts
  // depend on the solver and are reported only (D16). Krylov dimension and restarts are
  // the wrapper's defaults (resource limits, not tolerances).
  constexpr std::size_t N = 2;
  for (const real cfl : {1.0, 12.0}) {
    for (const auto p : {SlabSystem::Preconditioner::block_jacobi, SlabSystem::Preconditioner::line}) {
      auto s = make<N>(32);
      solver::Context ctx;
      const real dt = cfl / 32.0 / 1.5;
      const MarchStats st = march(ctx, s, 2, dt, kinsol_defaults(p));
      STDG_CHECK(st.converged);
      std::printf("    CFL %4.1f %-12s Newton/slab %.1f, Krylov/Newton %.1f\n", cfl,
                  p == SlabSystem::Preconditioner::line ? "line" : "block-Jacobi", st.newton_per_slab(),
                  st.krylov_per_newton());
    }
  }
}

STDG_TEST(acoustics_small_amplitude_tiny_cfl) {
  // Review case for D17 (#67): amplitude 1e-3, N = 2, K = 16, acoustic CFL 5e-4. With unit
  // scaling KINSOL accepted 63 % of the slabs at the initial guess; with the D17 scaling
  // predictor residual sets the tolerance, so no slab may be accepted without an iteration.
  // The relative error is reported next to the same run at amplitude 1 (linear problem).
  constexpr std::size_t N = 2;
  const index_t K = 16;
  const real dt = 5e-4 / 16 / 1.5, T = 200 * dt;
  const LinearAcoustics law{};
  real err[2] = {0, 0};
  long zero[2] = {0, 0};
  int i = 0;
  for (const real amp : {1e-3, 1.0}) {
    auto s = make<N>(K, amp);
    solver::Context ctx;
    const auto c = test_march::march_counted(ctx, s, 200, dt, kinsol_defaults());
    STDG_CHECK(c.st.converged);
    const auto e = s.l2_error([&](real x) {
      auto q = law.exact(p0, v0, x, T);
      return svec<2>{amp * q[0], amp * q[1]};
    });
    err[i] = std::hypot(e[0], e[1]) / amp;
    zero[i] = c.zero_iteration_slabs;
    std::printf("    amplitude %.0e: 200 slabs, Newton/slab %.2f, zero-iteration slabs %ld, L2 error / amplitude %.3e\n",
                amp, c.st.newton_per_slab(), c.zero_iteration_slabs, err[i]);
    ++i;
  }
  STDG_CHECK(zero[0] == 0 && zero[1] == 0);
}

int main() { return stdg::test::run_all(); }
