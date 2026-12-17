// First slab of discontinuous data in the systems slab (ADR 0054, ADR 0055; issue #156,
// WP-ROB item 1). Periodic double shock tube, EulerLaw<ideal_gas>, K = 20, N = 2, piecewise
// constant data with the jumps on element faces, canonical predictor, KINSOL defaults (D16),
// exact J v, line preconditioner; CFL on a speed of 2.2 (as in
// docs/decisions/evidence/0054_first_slab_probe.cpp, the source of the ADR 0054 table).
//
// With the residual scale of ADR 0017 taken per element (as merged with PR #67) these slabs
// stalled in the line search (200 Newton iterations, 4 to 8 backtracks each, 0 inadmissible
// residuals). With S_i = T_i max(B_f/T_f, 100 gamma_n/u^(1/3)) per field over the solve
// (ADR 0054) they are asserted to end either accepted, or failed on inadmissible iterates
// (ADR 0055 section 6: the documented exit to the low-order rows), never at the iteration
// limit and never accepted at the initial guess. Newton counts are reported, not asserted
// (D16: no hand-picked number). The all-FV rows of the ADR 0054 table need
// SystemSlab::set_flags (PR #148) and are added there.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "stdg/dg/dg.hpp"
#include "stdg/dg/euler_law.hpp"
#include "stdg/solver/kinsol_solver.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::dg;

namespace {

using Ideal = EulerLaw<euler::ideal_gas>;
const euler::ideal_gas gas{};
constexpr std::size_t N = 2;
constexpr index_t K = 20;
using Slab = SystemSlab<Ideal, N>;

std::vector<real> breaks() {
  std::vector<real> b(static_cast<std::size_t>(K) + 1);
  for (index_t i = 0; i <= K; ++i) b[static_cast<std::size_t>(i)] = static_cast<real>(i) / static_cast<real>(K);
  return b;
}

std::vector<std::array<cheb::typed::coeffs<N>, 2>> flat(const std::vector<real>& b) {
  std::vector<std::array<cheb::typed::coeffs<N>, 2>> r(b.size() - 1);
  for (auto& e : r) {
    std::array<real, N + 1> va{}, vp{};
    va.fill(1.0);
    e[0] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(va));
    e[1] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(vp));
  }
  return r;
}

/// Double shock tube: (rho, p) = (1, 1) on (0.25, 0.75), (lo, plo) outside; lo = plo = 1 is
/// uniform data.
void set_tube(Slab& s, real lo, real plo) {
  s.set_initial_project([=](real x) {
    const real f = (x > 0.25 && x < 0.75) ? 1.0 : 0.0;
    return euler::to_conservative(gas, lo + (1 - lo) * f, 0.0, plo + (1 - plo) * f, 1.0);
  });
}

real dt_of(real cfl) { return cfl / static_cast<real>(K) / 2.2; }

/// First slab of the components in `slabs`, solved together in one SlabSystem.
solver::SolveResult first_slab(const std::vector<Slab*>& slabs, real cfl) {
  solver::Context ctx;
  SlabSystem sys;
  for (Slab* s : slabs) {
    s->set_dt(dt_of(cfl));
    sys.add(*s);
  }
  solver::KinsolSolver kin(ctx, sys.problem({SlabSystem::Preconditioner::line, true}));
  std::vector<real> U(static_cast<std::size_t>(sys.size()));
  for (std::size_t c = 0; c < slabs.size(); ++c)
    slabs[c]->initial_guess(sys.slice(std::span<real>(U), static_cast<index_t>(c)));
  return kin.solve(U);
}

void report(const char* name, real cfl, const solver::SolveResult& r) {
  std::printf("  %-34s CFL %-6g %-18s Newton %3ld backtracks %3ld inadmissible %2ld Krylov %4ld\n",
              name, cfl, solver::to_string(r.status), r.stats.nonlinear_iterations, r.stats.backtracks,
              r.stats.inadmissible_residuals, r.stats.linear_iterations);
}

/// ADR 0054/0055: accepted after at least one Newton iteration, or the documented exit on
/// inadmissible iterates. Never the iteration limit (the stall of the per-element scale).
bool accepted_or_inadmissible_exit(const solver::SolveResult& r) {
  if (r.converged()) return r.stats.nonlinear_iterations >= 1 && r.stats.initial_guess_returns == 0;
  return r.status == solver::SolveStatus::inadmissible_state;
}

}  // namespace

STDG_TEST(first_slab_jump_and_sod_dg) {
  struct Case {
    const char* name;
    real lo, plo, cfl;
    bool must_converge;  // ADR 0054 table, column (C)
  };
  const Case cases[] = {
      {"DG, jump 0.5 | 1", 0.5, 0.5, 0.1, true},
      {"DG, jump 0.5 | 1", 0.5, 0.5, 0.9, true},
      {"DG, Sod", 0.125, 0.1, 0.1, true},
      {"DG, Sod", 0.125, 0.1, 0.1125, true},
      {"DG, Sod", 0.125, 0.1, 0.9, false},  // ADR 0055 section 6: exits inadmissible
  };
  const auto b = breaks();
  for (const Case& c : cases) {
    Slab s(Ideal{}, b, flat(b));
    set_tube(s, c.lo, c.plo);
    const auto r = first_slab({&s}, c.cfl);
    report(c.name, c.cfl, r);
    STDG_CHECK(accepted_or_inadmissible_exit(r));
    if (c.must_converge) STDG_CHECK(r.converged());
  }
}

STDG_TEST(first_slab_two_pipes_uniform_and_jump) {
  // ADR 0054 alternative (A): with B absolute per pipe a uniform pipe next to an active one
  // sits at the round-off floor. With one factor per field over the solve the uniform pipe
  // shares the jump pipe's factor; the coupled solve converges like the jump pipe alone.
  const auto b = breaks();
  for (const real cfl : {0.1, 0.9}) {
    Slab quiet(Ideal{}, b, flat(b)), jump(Ideal{}, b, flat(b)), alone(Ideal{}, b, flat(b));
    set_tube(quiet, 1.0, 1.0);
    set_tube(jump, 0.5, 0.5);
    set_tube(alone, 0.5, 0.5);
    const auto r1 = first_slab({&alone}, cfl);
    const auto r2 = first_slab({&quiet, &jump}, cfl);
    report("jump pipe alone", cfl, r1);
    report("uniform pipe + jump pipe", cfl, r2);
    STDG_CHECK(r1.converged() && r2.converged());
    STDG_CHECK(accepted_or_inadmissible_exit(r2));
  }
}

STDG_TEST(first_slab_at_the_frame_step_reported) {
  // ADR 0055 section 8: the measurements at the frame step (acoustic CFL 1e2). Reported: the
  // outcome is "accepted or the documented exit", which is what ADR 0052 section 6.3 asks.
  const auto b = breaks();
  for (const real cfl : {10.0, 100.0}) {
    Slab j(Ideal{}, b, flat(b)), sod(Ideal{}, b, flat(b));
    set_tube(j, 0.5, 0.5);
    set_tube(sod, 0.125, 0.1);
    const auto rj = first_slab({&j}, cfl);
    const auto rs = first_slab({&sod}, cfl);
    report("DG, jump 0.5 | 1 (frame step)", cfl, rj);
    report("DG, Sod (frame step)", cfl, rs);
  }
}

STDG_TEST(held_terms_age_is_reported) {
  // ADR 0054 section 5: T from the held linearization (production profile only). The default
  // is the current T (age 0 every solve); with TermSource::held the age counts the scaling
  // calls since the last refresh, and refresh_terms() recomputes it.
  const auto b = breaks();
  Slab s(Ideal{}, b, flat(b));
  set_tube(s, 0.5, 0.5);
  s.set_dt(dt_of(0.5));
  SlabSystem sys;
  sys.add(s);
  const auto n = static_cast<std::size_t>(sys.size());
  std::vector<real> U(n), us(n), fs(n), us2(n), fs2(n);
  s.initial_guess(U);
  auto cur = sys.problem({SlabSystem::Preconditioner::line, true});
  cur.scaling(U, us, fs);
  STDG_CHECK(sys.terms_age() == 0);
  cur.scaling(U, us, fs);
  STDG_CHECK(sys.terms_age() == 0);
  SlabSystem::ProblemOptions po{SlabSystem::Preconditioner::line, true};
  po.terms = SlabSystem::TermSource::held;
  auto held = sys.problem(po);
  held.scaling(U, us2, fs2);
  STDG_CHECK(sys.terms_age() == 1);
  STDG_CHECK(us2 == us && fs2 == fs);  // same state: the held T is the current T
  // Advance one slab; the held T is now one solve old, B and U are current.
  solver::Context ctx;
  solver::KinsolSolver kin(ctx, sys.problem({SlabSystem::Preconditioner::line, true}));
  STDG_CHECK(kin.solve(U).converged());
  s.accept(U);
  s.initial_guess(U);
  held.scaling(U, us2, fs2);
  STDG_CHECK(sys.terms_age() == 1);  // the solve above recomputed T (current)
  held.scaling(U, us2, fs2);
  STDG_CHECK(sys.terms_age() == 2);
  sys.refresh_terms();
  held.scaling(U, us2, fs2);
  STDG_CHECK(sys.terms_age() == 0);
  cur.scaling(U, us, fs);
  STDG_CHECK(us2 == us && fs2 == fs);
  std::printf("  held T: age reported per scaling call, refresh recomputes (age 0)\n");
}

int main() { return stdg::test::run_all(); }
