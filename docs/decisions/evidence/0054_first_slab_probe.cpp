// Evidence for ADR 0054 (D17 amendment) and ADR 0055 (start-up of discontinuous data).
// First slab of a periodic double shock tube, EulerLaw<ideal_gas>, K = 20, N = 2, piecewise
// constant data with the jumps on element faces, canonical predictor, KINSOL defaults, exact J v,
// line preconditioner. Prints, for a rising iteration limit, the outcome of the first slab.
//
// Not built by CMake. It needs the head of PR #148 (cecee5d: SystemSlab::set_flags) and was
// built by hand against it and the pinned SUNDIALS:
//   g++ -std=c++23 -O2 -I include -I tests -I tests/dg -I <sundials include dirs> \
//       0054_first_slab_probe.cpp src/dg/*.cpp src/solver/*.cpp src/precond/*.cpp <sundials libs>
// Three scalings were compared by editing two places of the tree (not committed):
//   (0) as on cecee5d: SystemSlab::residual_fields returns e * m + c (B per element and field);
//   (A) residual_fields returns c (B per field over the pipe, absolute);
//   (C) (A) and, in SlabSystem::d17_scaling, B_i = T_i * max_j |F_j| / max_j T_j over the field
//       (the form adopted by ADR 0054).
// Results are quoted in ADR 0054.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include "stdg/dg/dg.hpp"
#include "stdg/dg/euler_law.hpp"
#include "system_march.hpp"
#include "test_util.hpp"
#include "stdg/solver/kinsol_solver.hpp"
using namespace stdg;
using namespace stdg::dg;
namespace {
using Ideal = EulerLaw<euler::ideal_gas>;
const euler::ideal_gas gas{};
template <std::size_t N>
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
template <std::size_t N>
void run(const char* name, index_t K, real cfl, real u0, euler::dissipation kind, bool smooth, int ramp,
         SlabSystem::Preconditioner pc, solver::PtcMode ptc, bool exact = true, solver::Strategy strat = solver::Strategy::line_search, real lo = 0.125, real plo = 0.1, bool fv = false) {
  std::vector<real> b(static_cast<std::size_t>(K) + 1);
  for (index_t i = 0; i <= K; ++i) b[static_cast<std::size_t>(i)] = static_cast<real>(i) / static_cast<real>(K);
  Ideal law{};
  law.options.kind = kind;
  SystemSlab<Ideal, N> s(law, b, flat<N>(b));
  const real w = 2.0 / static_cast<real>(K);  // width of the smoothed jump (two elements)
  s.set_initial_project([&](real x) {
    real f;  // 1 on (0.25, 0.75), 0 outside
    if (smooth) f = 0.5 * (std::tanh((x - 0.25) / w) - std::tanh((x - 0.75) / w));
    else f = (x > 0.25 && x < 0.75) ? 1.0 : 0.0;
    return euler::to_conservative(gas, lo + (1 - lo) * f, u0, plo + (1 - plo) * f, 1.0);
  });
  const real dt = cfl / static_cast<real>(K) / 2.2;  // 2.2: bound of |u| + c of the Sod solution plus u0 <= 0.2... reported only
  std::printf("%s\n", name);
  (void)ramp;
  s.set_dt(dt);
  if (fv) s.set_flags(std::vector<char>(static_cast<std::size_t>(K), 1));
  for (long maxit : {1L, 2L, 3L, 5L, 10L, 50L}) {
    solver::Context ctx;
    SlabSystem sys;
    sys.add(s);
    solver::KinsolOptions ko;
    ko.ptc.mode = ptc;
    ko.max_iterations = maxit;
    ko.strategy = strat;
    solver::KinsolSolver kin(ctx, sys.problem({pc, exact}), ko);
    std::vector<real> U(static_cast<std::size_t>(sys.size()));
    s.initial_guess(U);
    const solver::SolveResult r = kin.solve(U);
    std::printf("   maxit %3ld: conv %d newton %ld krylov %ld linfail %ld backtracks %ld betafail %ld inadmissible %ld fnorm_inf %.3e (tol %.3e)\n", maxit,
                int(r.converged()), r.stats.nonlinear_iterations, r.stats.linear_iterations, r.stats.linear_convergence_failures,
                r.stats.backtracks, r.stats.beta_condition_failures, r.stats.inadmissible_residuals, r.stats.fnorm_inf, std::cbrt(2.220446049250313e-16));
    if (r.converged()) break;
  }
}
}
STDG_TEST(sod) {
  using P = SlabSystem::Preconditioner;
  using D = euler::dissipation;
  using M = solver::PtcMode;
  using S = solver::Strategy;
  run<2>("N: DG, jump 0.5|1, roe, u0=0, CFL 0.9, line search", 20, 0.9, 0.0, D::roe, false, 0, P::line, M::off, true, S::line_search, 0.5, 0.5);
  run<2>("U: DG, jump 0.5|1, roe, u0=0, CFL 0.9, full Newton steps", 20, 0.9, 0.0, D::roe, false, 0, P::line, M::off, true, S::newton, 0.5, 0.5);
  run<2>("V: all-FV, jump 0.5|1, roe, u0=0, CFL 0.9, line search", 20, 0.9, 0.0, D::roe, false, 0, P::line, M::off, true, S::line_search, 0.5, 0.5, true);
  run<2>("Sod DG, roe, CFL 0.9, line search", 20, 0.9, 0.0, D::roe, false, 0, P::line, M::off);
  run<2>("Sod DG, roe, CFL 0.1125, line search", 20, 0.1125, 0.0, D::roe, false, 0, P::line, M::off);
  run<2>("H: Sod all-FV, roe, CFL 0.9, line search", 20, 0.9, 0.0, D::roe, false, 0, P::line, M::off, true, S::line_search, 0.125, 0.1, true);
  run<2>("L: Sod all-FV, rusanov, CFL 0.9, line search", 20, 0.9, 0.0, D::rusanov, false, 0, P::line, M::off, true, S::line_search, 0.125, 0.1, true);
  run<2>("J: Sod all-FV, roe, CFL 0.1125, line search", 20, 0.1125, 0.0, D::roe, false, 0, P::line, M::off, true, S::line_search, 0.125, 0.1, true);
  run<2>("smoothed (tanh), roe, CFL 0.9, line search", 20, 0.9, 0.0, D::roe, true, 0, P::line, M::off);
}
int main() { return stdg::test::run_all(); }
