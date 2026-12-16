// KINSOL slab solves (WP L0-D): preconditioner effectiveness, exact J v, and a slab system
// made of several components in one KINSOL vector.

#include <cstdio>
#include <vector>

#include "dg_cases.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::dg;
using namespace stdg::dg::cases;
using P = SlabSystem::Preconditioner;

namespace {

template <class Law, std::size_t N>
RunResult iters(const Law& law, const Problem& pr, real cfl, P pc, bool exact_jv, index_t ns) {
  solver::Context ctx;
  MarchOptions mo;
  mo.preconditioner = pc;
  mo.exact_jv = exact_jv;
  // Krylov space large enough for the unpreconditioned reference (a resource limit, not
  // a tolerance; at CFL 16 it needs ~700 GMRES iterations per Newton step).
  mo.kinsol.krylov_max_dim = 50;
  mo.kinsol.krylov_max_restarts = 20;
  return run<Law, N>(ctx, law, pr, 64, cfl, {}, mo, Init::project, false, ns);
}

}  // namespace

// Advection N = 3, K = 64 (T1 Rem. 5.4 setting): block-Jacobi cuts Krylov iterations by a
// large factor; the line solve is exact (one Krylov iteration per Newton step); the result
// does not depend on the preconditioner beyond the solver tolerance.
STDG_TEST(preconditioners_advection) {
  for (real cfl : {1.0, 16.0}) {
    const RunResult none = iters<LinearAdvection, 3>(LinearAdvection{1.0}, advection(), cfl, P::none, false, 2);
    const RunResult bj = iters<LinearAdvection, 3>(LinearAdvection{1.0}, advection(), cfl, P::block_jacobi, false, 2);
    const RunResult bjx = iters<LinearAdvection, 3>(LinearAdvection{1.0}, advection(), cfl, P::block_jacobi, true, 2);
    const RunResult line = iters<LinearAdvection, 3>(LinearAdvection{1.0}, advection(), cfl, P::line, false, 2);
    std::printf("  CFL %g: Krylov/Newton none %.1f, block-Jacobi %.1f (exact Jv %.1f), line %.1f\n", cfl,
                none.stats.krylov_per_newton(), bj.stats.krylov_per_newton(),
                bjx.stats.krylov_per_newton(), line.stats.krylov_per_newton());
    STDG_CHECK(none.stats.converged && bj.stats.converged && bjx.stats.converged && line.stats.converged);
    STDG_CHECK(bj.stats.krylov_per_newton() * 5 < none.stats.krylov_per_newton());
    STDG_CHECK(line.stats.krylov_per_newton() <= 1.0 + 1e-12);
    STDG_CHECK(line.stats.krylov < bj.stats.krylov);
    for (const RunResult* r : {&none, &bjx, &line}) STDG_CHECK_CLOSE(r->err, bj.err, 1e-10);
  }
}

// Burgers N = 4, CFL 4, pre-shock: Newton converges in a few iterations with every
// preconditioner; exact J v gives the same iteration counts as difference quotients.
STDG_TEST(preconditioners_burgers) {
  const RunResult bj = iters<Burgers, 4>(Burgers{}, burgers(), 4.0, P::block_jacobi, false, 3);
  const RunResult bjx = iters<Burgers, 4>(Burgers{}, burgers(), 4.0, P::block_jacobi, true, 3);
  const RunResult line = iters<Burgers, 4>(Burgers{}, burgers(), 4.0, P::line, false, 3);
  std::printf("  Burgers N=4 CFL 4: Newton/slab %.2f %.2f %.2f, Krylov/Newton %.1f %.1f %.1f\n",
              bj.stats.newton_per_slab(), bjx.stats.newton_per_slab(), line.stats.newton_per_slab(),
              bj.stats.krylov_per_newton(), bjx.stats.krylov_per_newton(), line.stats.krylov_per_newton());
  STDG_CHECK(bj.stats.converged && bjx.stats.converged && line.stats.converged);
  STDG_CHECK(bj.stats.max_newton <= 6 && line.stats.max_newton <= 6);
  STDG_CHECK(line.stats.krylov < bj.stats.krylov);
  STDG_CHECK_CLOSE(bjx.err, bj.err, 1e-10);
  STDG_CHECK_CLOSE(line.err, bj.err, 1e-10);
}

// Two independent components (an advection pipe and a Burgers pipe of different degree) in
// one KINSOL vector give the same slabs as separate solves.
STDG_TEST(multi_component_system) {
  solver::Context ctx;
  ScalarSlab<LinearAdvection, 3> a(LinearAdvection{1.0}, PeriodicMesh{8, 1.0, 0.0});
  ScalarSlab<Burgers, 2> b(Burgers{}, PeriodicMesh{6, 1.0, 0.0});
  a.set_initial_project(adv_u0);
  b.set_initial_project(burgers_u0);
  const real dt = 0.05;
  a.set_dt(dt);
  b.set_dt(dt);
  for (P pc : {P::block_jacobi, P::line}) {
    SlabSystem sys;
    const index_t ia = sys.add(a);
    const index_t ib = sys.add(b);
    solver::KinsolOptions ko;
    solver::KinsolSolver kin(ctx, sys.problem({pc, true}), ko);
    std::vector<real> U(static_cast<std::size_t>(sys.size()));
    a.initial_guess(sys.slice(std::span<real>(U), ia));
    b.initial_guess(sys.slice(std::span<real>(U), ib));
    const auto r = kin.solve(U);
    STDG_CHECK(r.converged());
    // Reference: separate solves.
    ScalarSlab<LinearAdvection, 3> a2(LinearAdvection{1.0}, PeriodicMesh{8, 1.0, 0.0});
    ScalarSlab<Burgers, 2> b2(Burgers{}, PeriodicMesh{6, 1.0, 0.0});
    a2.set_initial_project(adv_u0);
    b2.set_initial_project(burgers_u0);
    MarchOptions mo;
    mo.preconditioner = pc;
    STDG_CHECK(march(ctx, a2, 1, dt, mo).converged);
    STDG_CHECK(march(ctx, b2, 1, dt, mo).converged);
    ScalarSlab<LinearAdvection, 3> a3 = a;
    ScalarSlab<Burgers, 2> b3 = b;
    a3.accept(sys.slice(std::span<const real>(U), ia));
    b3.accept(sys.slice(std::span<const real>(U), ib));
    real d = 0;
    for (std::size_t k = 0; k < a3.trace().size(); ++k) d = std::max(d, std::abs(a3.trace()[k] - a2.trace()[k]));
    for (std::size_t k = 0; k < b3.trace().size(); ++k) d = std::max(d, std::abs(b3.trace()[k] - b2.trace()[k]));
    std::printf("  system of 2 components (%s): Newton %ld, Krylov %ld, max diff to separate solves %.1e\n",
                pc == P::line ? "line" : "block-Jacobi", r.stats.nonlinear_iterations,
                r.stats.linear_iterations, d);
    STDG_CHECK(d <= 1e-10);
  }
}

int main() { return stdg::test::run_all(); }
