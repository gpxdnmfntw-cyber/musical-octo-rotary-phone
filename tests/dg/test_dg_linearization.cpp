// Shared linearization and preconditioner reuse in the slab system (WP-PERF, issue #154).
// Counts, not values: the scaling's assembly at the predictor is factorized by KINSOL's first
// setup (one assembly per slab instead of two); with ScalingSource::held and a held
// preconditioner a smooth slab needs no assembly at all; every slab still converges by KINSOL's
// own test (D16, D24 §1), and mass is conserved to round-off as without reuse.

#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

#include "stdg/dg/dg.hpp"
#include "stdg/dg/euler_law.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::dg;

namespace {

constexpr real pi = std::numbers::pi;
constexpr std::size_t N = 2;
using Water = EulerLaw<euler::stiffened_gas>;
using Slab = SystemSlab<Water, N>;

/// Periodic water pipe, K elements of 0.5 m, 15.5 MPa, 5 m/s with a smooth wave.
Slab water_pipe(std::size_t K) {
  const euler::stiffened_gas eos{4.4, 6.0e8};
  const real L = 0.5 * static_cast<real>(K);
  std::vector<real> b(K + 1);
  for (std::size_t i = 0; i <= K; ++i) b[i] = L * static_cast<real>(i) / static_cast<real>(K);
  std::vector<Slab::aux_series> f(K);
  for (auto& fe : f) {
    std::array<real, N + 1> va{}, vp{};
    va.fill(1.0);
    fe[0] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(va));
    fe[1] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(vp));
  }
  Slab s(Water{eos}, b, f);
  s.set_initial_project([=](real x) {
    const real w = std::sin(2 * pi * x / L);
    return euler::to_conservative(eos, 720.0 * (1 + 1e-3 * w), 5.0 * (1 + 0.1 * w), 15.5e6 * (1 + 1e-4 * w), 1.0);
  });
  return s;
}

struct Run {
  long slabs = 0, setups = 0, held = 0, newton = 0;
  SlabSystem::LinearizationStats lin;
  bool converged = true;
  real mass_drift = 0;
};

Run run(SlabSystem::Preconditioner prec, SlabSystem::ScalingSource src, bool hold, index_t nslabs) {
  auto s = water_pipe(12);
  s.set_dt(0.1);
  SlabSystem sys;
  sys.add(s);
  solver::KinsolOptions ko;
  ko.reuse.hold = hold;
  ko.reuse.krylov_budget = hold ? 10 : 0;
  solver::Context ctx;
  solver::KinsolSolver kin(ctx, sys.problem({prec, true, src}), ko);
  std::vector<real> U(static_cast<std::size_t>(sys.size())), R(U.size());
  Run r;
  const real m0 = s.mass();
  real dm_res = 0;
  for (index_t k = 0; k < nslabs; ++k) {
    s.initial_guess(U);
    const auto res = kin.solve(U);
    r.converged = r.converged && res.converged();
    if (!res.converged()) break;
    ++r.slabs;
    r.setups += res.stats.preconditioner_setups;
    r.held += res.stats.held_starts;
    r.newton += res.stats.nonlinear_iterations;
    sys.residual(U, R);
    dm_res += s.residual_mass(R);
    s.accept(U);
  }
  // Mass changes only by the residual left at the accepted iterate (round-off identity).
  r.mass_drift = std::abs((s.mass() - m0) - dm_res) / std::abs(m0);
  r.lin = sys.linearization_stats();
  std::printf("  slabs %ld setups %ld held %ld Newton %ld | assemblies %ld shared %ld T recomputed %ld T held %ld | "
              "mass identity %.1e\n",
              r.slabs, r.setups, r.held, r.newton, r.lin.assemblies, r.lin.shared, r.lin.scaling_recomputed,
              r.lin.scaling_held, r.mass_drift);
  return r;
}

}  // namespace

STDG_TEST(scaling_assembly_is_shared_with_the_first_setup) {
  using P = SlabSystem::Preconditioner;
  using S = SlabSystem::ScalingSource;
  for (const P prec : {P::line, P::block_jacobi}) {
    const Run r = run(prec, S::recompute, false, 5);
    STDG_CHECK(r.converged);
    STDG_CHECK(r.slabs == 5);
    STDG_CHECK(r.held == 0);
    STDG_CHECK(r.lin.scaling_recomputed == r.slabs);
    STDG_CHECK(r.lin.scaling_held == 0);
    if (prec == P::line) {
      // Every slab: one assembly at u0 for T, factorized by KINSOL's first setup; further setups
      // (if KINSOL asks for them) assemble at their own iterate.
      STDG_CHECK(r.lin.shared == r.slabs);
      STDG_CHECK(r.lin.assemblies == r.slabs + (r.setups - r.slabs));
    } else {
      // T uses the line Jacobian, the block-Jacobi setup the element blocks: nothing to share.
      STDG_CHECK(r.lin.shared == 0);
      STDG_CHECK(r.lin.assemblies == r.slabs + r.setups);
    }
    STDG_CHECK(r.mass_drift < 1e-12);
  }
}

STDG_TEST(held_preconditioner_and_held_terms) {
  using P = SlabSystem::Preconditioner;
  using S = SlabSystem::ScalingSource;
  // Held factorization, T recomputed: one assembly (T) per slab, set-ups only when a counted rule
  // asks.
  const Run a = run(P::line, S::recompute, true, 6);
  STDG_CHECK(a.converged);
  STDG_CHECK(a.held == a.slabs - 1);
  STDG_CHECK(a.lin.scaling_recomputed == a.slabs);
  STDG_CHECK(a.lin.assemblies == a.slabs + a.setups - a.lin.shared);
  // Held factorization and held T: after the first slab, assemblies only at set-ups.
  const Run b = run(P::line, S::held, true, 6);
  STDG_CHECK(b.converged);
  STDG_CHECK(b.held == b.slabs - 1);
  STDG_CHECK(b.lin.scaling_recomputed == 1);
  STDG_CHECK(b.lin.scaling_held == b.slabs - 1);
  STDG_CHECK(b.lin.assemblies == 1 + b.setups - b.lin.shared);
  STDG_CHECK(b.mass_drift < 1e-12);
  // Element blocks: held T from the unfactorized copy of the last setup is only used by a
  // component without a line Jacobian; the water pipe has one, so T is recomputed.
  const Run c = run(P::block_jacobi, S::held, true, 4);
  STDG_CHECK(c.converged);
  STDG_CHECK(c.lin.scaling_recomputed == c.slabs);
}

int main() { return stdg::test::run_all(); }
