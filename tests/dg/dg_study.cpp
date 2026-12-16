// Verification study for WP L0-D: prints the tables reported in docs/dg.md and PR #31.
// Not a CTest test (runtime of minutes); the CTest tests check the same properties on
// smaller cases. Usage: dg_study {advection|burgers|compare|iterations|p0|all}

#include <cstdio>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <utility>

#include "dg_cases.hpp"

using namespace stdg;
using namespace stdg::dg;
using namespace stdg::dg::cases;

namespace {

template <class F>
void with_N(std::size_t n, F&& f) {
  switch (n) {
    case 1: f.template operator()<1>(); break;
    case 2: f.template operator()<2>(); break;
    case 3: f.template operator()<3>(); break;
    case 4: f.template operator()<4>(); break;
    case 5: f.template operator()<5>(); break;
    case 6: f.template operator()<6>(); break;
    default: break;
  }
}

std::vector<index_t> meshes(std::size_t N, real cfl) {
  if (cfl <= 1) {
    if (N == 1) return {8, 16, 32, 64, 128};
    if (N == 2) return {8, 16, 32, 64};
    if (N <= 4) return {4, 8, 16, 32};
    return {4, 8, 16};
  }
  if (N == 1) return {32, 64, 128, 256, 512};
  if (N == 2) return {32, 64, 128, 256};
  if (N <= 4) return {16, 32, 64, 128, 256};
  return {16, 32, 64, 128};
}


std::vector<index_t> burgers_meshes(std::size_t N, real cfl) {
  if (cfl <= 1) return N == 1 ? std::vector<index_t>{8, 16, 32, 64, 128} : std::vector<index_t>{8, 16, 32, 64};
  return N <= 2 ? std::vector<index_t>{32, 64, 128, 256, 512} : std::vector<index_t>{32, 64, 128, 256};
}

void advection_table() {
  solver::Context ctx;
  std::printf("\n(KINSOL default tolerances, ScalarSlab scaling: PLAN.md D16)\n");
  std::printf("\n### Linear advection, a = 1, T = 1, projection (= interpolation for linear f)\n\n");
  std::printf("| N | CFL | K | slabs | L2(T) | ord | L2 space-time | ord | downwind | ord | means | ord | mass drift |\n");
  std::printf("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
  for (std::size_t N = 1; N <= 6; ++N)
    for (real cfl : {0.5, 10.0}) {
      with_N(N, [&]<std::size_t n>() {
        RunResult prev;
        bool first = true;
        for (index_t K : meshes(N, cfl)) {
          MarchOptions mo;
          const RunResult r =
              run<LinearAdvection, n>(ctx, LinearAdvection{1.0}, advection(), K, cfl, {}, mo,
                                      Init::project, true, 0, meshes(N, cfl).front());
          auto o = [&](real a, real b) { return first ? std::string("") : std::to_string(order(a, b)).substr(0, 5); };
          std::printf("| %zu | %g | %ld | %ld | %.3e | %s | %.3e | %s | %.3e | %s | %.3e | %s | %.1e |%s\n", N, cfl, K,
                      r.nsteps, r.err, o(prev.err, r.err).c_str(), r.err_st,
                      o(prev.err_st, r.err_st).c_str(), r.err_downwind,
                      o(prev.err_downwind, r.err_downwind).c_str(), r.err_mean,
                      o(prev.err_mean, r.err_mean).c_str(), r.mass_drift,
                      r.stats.converged ? "" : " NOT CONVERGED");
          std::fflush(stdout);
          prev = r;
          first = false;
        }
      });
    }
}

void burgers_table(VolumeIntegration vol, FaceSpeed sp, const char* title) {
  solver::Context ctx;
  std::printf("\n### Burgers, T = 0.3 (pre-shock), %s\n\n", title);
  std::printf("| N | CFL | K | slabs | L2(T) | ord | L2 space-time | ord | downwind | ord | mass drift | Newton/slab | Krylov/Newton |\n");
  std::printf("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
  for (std::size_t N = 1; N <= 6; ++N)
    for (real cfl : {0.5, 5.0}) {
      with_N(N, [&]<std::size_t n>() {
        RunResult prev;
        bool first = true;
        for (index_t K : burgers_meshes(N, cfl)) {
          const RunResult r = run<Burgers, n>(ctx, Burgers{}, burgers(), K, cfl,
                                              SlabOptions{vol, NumericalFlux::rusanov, sp}, {},
                                              Init::project, true, 0,
                                              burgers_meshes(N, cfl).front());
          auto o = [&](real a, real b) { return first ? std::string("") : std::to_string(order(a, b)).substr(0, 5); };
          std::printf("| %zu | %g | %ld | %ld | %.3e | %s | %.3e | %s | %.3e | %s | %.1e | %.2f | %.2f |%s\n", N,
                      cfl, K, r.nsteps, r.err, o(prev.err, r.err).c_str(), r.err_st,
                      o(prev.err_st, r.err_st).c_str(), r.err_downwind,
                      o(prev.err_downwind, r.err_downwind).c_str(), r.mass_drift,
                      r.stats.newton_per_slab(), r.stats.krylov_per_newton(),
                      r.stats.converged ? "" : " NOT CONVERGED");
          std::fflush(stdout);
          prev = r;
          first = false;
        }
      });
    }
}

void iterations_table() {
  solver::Context ctx;
  using P = SlabSystem::Preconditioner;
  constexpr index_t K = 64;
  std::printf("\n### Newton / Krylov iterations (K = %ld elements, dt = CFL dx / a_max, 3 slabs (Burgers: as many as fit before t = 0.6), KINSOL defaults (Eisenstat-Walker forcing), Krylov 50 x 21 restarts)\n\n", K);
  std::printf("| problem | N | CFL | slabs | precond | J v | Newton/slab | Krylov/Newton | max Krylov/slab | residual evals/slab | converged |\n");
  std::printf("|---|---|---|---|---|---|---|---|---|---|---|\n");
  for (int prob = 0; prob < 2; ++prob)
    for (std::size_t N : {1u, 3u, 6u})
      for (real cfl : {0.1, 1.0, 4.0, 16.0, 64.0})
        for (P pc : {P::none, P::block_jacobi, P::line})
          for (int ex = 0; ex < 2; ++ex) {
            if (ex == 1 && pc != P::block_jacobi) continue;
            with_N(N, [&]<std::size_t n>() {
              MarchOptions mo;
              mo.preconditioner = pc;
              mo.exact_jv = ex == 1;
              mo.kinsol.krylov_max_dim = 50;  // study: room for unpreconditioned GMRES
              mo.kinsol.krylov_max_restarts = 20;
              const Problem pr = prob == 0 ? advection() : burgers();
              const real dt = cfl / (static_cast<real>(K) * pr.amax);
              index_t ns = 3;
              if (prob == 1) ns = std::min<index_t>(3, static_cast<index_t>(0.6 / dt));
              if (ns < 1) return;  // Burgers: slab would contain the shock formation
              RunResult r;
              if (prob == 0)
                r = run<LinearAdvection, n>(ctx, LinearAdvection{1.0}, pr, K, cfl, {}, mo,
                                            Init::project, false, ns);
              else
                r = run<Burgers, n>(ctx, Burgers{}, pr, K, cfl, {}, mo, Init::project, false, ns);
              const char* pn = pc == P::none ? "none" : (pc == P::line ? "line" : "block-Jacobi");
              std::printf("| %s | %zu | %g | %ld | %s | %s | %.2f | %.1f | %ld | %.1f | %s |\n",
                          prob == 0 ? "advection" : "Burgers", N, cfl, r.nsteps, pn,
                          ex ? "exact" : "DQ", r.stats.newton_per_slab(), r.stats.krylov_per_newton(),
                          r.stats.max_krylov,
                          static_cast<real>(r.stats.residuals) / static_cast<real>(r.stats.slabs),
                          r.stats.converged ? "yes" : r.stats.first_failure.c_str());
              std::fflush(stdout);
            });
          }
}

void compare_table() {
  solver::Context ctx;
  std::printf("\n### Burgers: exact product + Pi_N vs CGL interpolation I_N (T = 0.3, CFL 0.5)\n\n");
  std::printf("| N | K | L2 Pi_N | L2 I_N | ratio I/Pi | drift Pi_N | drift I_N | Newton/slab Pi/I | Krylov/Newton Pi/I | time Pi_N [s] | time I_N [s] |\n");
  std::printf("|---|---|---|---|---|---|---|---|---|---|---|\n");
  for (std::size_t N = 1; N <= 6; ++N)
    with_N(N, [&]<std::size_t n>() {
      for (index_t K : burgers_meshes(N, 0.5)) {
        auto timed = [&](VolumeIntegration v, FaceSpeed sp) {
          const auto t0 = std::chrono::steady_clock::now();
          const RunResult r = run<Burgers, n>(ctx, Burgers{}, burgers(), K, 0.5,
                                              SlabOptions{v, NumericalFlux::rusanov, sp}, {},
                                              Init::project, false, 0, burgers_meshes(N, 0.5).front());
          const real dt = std::chrono::duration<real>(std::chrono::steady_clock::now() - t0).count();
          return std::pair{r, dt};
        };
        const auto [rp, tp] = timed(VolumeIntegration::projection, FaceSpeed::slab_max);
        const auto [ri, ti] = timed(VolumeIntegration::interpolation, FaceSpeed::pointwise);
        std::printf("| %zu | %ld | %.3e | %.3e | %.2f | %.1e | %.1e | %.2f / %.2f | %.2f / %.2f | %.3f | %.3f |\n", N, K,
                    rp.err, ri.err, ri.err / rp.err, rp.mass_drift, ri.mass_drift,
                    rp.stats.newton_per_slab(), ri.stats.newton_per_slab(),
                    rp.stats.krylov_per_newton(), ri.stats.krylov_per_newton(), tp, ti);
        std::fflush(stdout);
      }
    });
}

template <std::size_t N>
std::pair<real, real> kernel_cost(VolumeIntegration v, FaceSpeed sp) {
  constexpr index_t K = 32;
  ScalarSlab<Burgers, N> s(Burgers{}, PeriodicMesh{K, 1.0, 0.0},
                           SlabOptions{v, NumericalFlux::rusanov, sp});
  s.set_initial_project(burgers_u0);
  s.set_dt(0.01);
  std::vector<real> U(static_cast<std::size_t>(s.size())), R(U.size());
  std::vector<real> B((N + 1) * (N + 1) * (N + 1) * (N + 1));
  s.initial_guess(U);
  const int reps = 400;
  auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r) s.residual(U, R);
  const real tr = std::chrono::duration<real>(std::chrono::steady_clock::now() - t0).count();
  t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps / 20; ++r)
    for (index_t e = 0; e < K; ++e) s.element_jacobian(U, e, B);
  const real tj = std::chrono::duration<real>(std::chrono::steady_clock::now() - t0).count();
  return {1e6 * tr / (reps * K), 1e6 * tj / ((reps / 20) * K)};
}

void cost_table() {
  std::printf("\n### Burgers kernel cost per element (K = 32, one core): residual and exact element block\n\n");
  std::printf("| N | residual Pi_N [us] | residual I_N [us] | ratio | block Pi_N [us] | block I_N [us] | ratio |\n|---|---|---|---|---|---|---|\n");
  for (std::size_t N = 1; N <= 6; ++N)
    with_N(N, [&]<std::size_t n>() {
      const auto p = kernel_cost<n>(VolumeIntegration::projection, FaceSpeed::slab_max);
      const auto i = kernel_cost<n>(VolumeIntegration::interpolation, FaceSpeed::pointwise);
      std::printf("| %zu | %.2f | %.2f | %.2f | %.1f | %.1f | %.2f |\n", N, p.first, i.first,
                  p.first / i.first, p.second, i.second, p.second / i.second);
    });
}

void p0_table() {
  // P0 settings: CGL interpolation of u0, I_N volume flux, pointwise Rusanov.
  solver::Context ctx;
  std::printf("\n### P0 settings (I_N, pointwise Rusanov, interpolated u0)\n\n");
  std::printf("| problem | N | K | CFL | slabs | L2(T) C++ |\n|---|---|---|---|---|---|\n");
  const SlabOptions so{VolumeIntegration::interpolation, NumericalFlux::rusanov, FaceSpeed::pointwise};
  for (int prob = 0; prob < 2; ++prob)
    for (std::size_t N = 1; N <= 4; ++N)
      for (index_t K : {8, 16})
        for (real cfl : {0.5, prob == 0 ? 10.0 : 2.0})
          with_N(N, [&]<std::size_t n>() {
            RunResult r;
            if (prob == 0)
              r = run<LinearAdvection, n>(ctx, LinearAdvection{1.0}, advection(), K, cfl, so, {},
                                          Init::interpolate);
            else
              r = run<Burgers, n>(ctx, Burgers{}, burgers(), K, cfl, so, {}, Init::interpolate);
            std::printf("| %s | %zu | %ld | %g | %ld | %.10e |\n", prob == 0 ? "advection" : "burgers",
                        N, K, cfl, r.nsteps, r.err);
            std::fflush(stdout);
          });
}

}  // namespace

int main(int argc, char** argv) {
  const std::string what = argc > 1 ? argv[1] : "all";
  const bool all = what == "all";
  if (all || what == "advection") advection_table();
  if (all || what == "burgers") {
    burgers_table(VolumeIntegration::projection, FaceSpeed::slab_max,
                  "exact product + Pi_N, slab-max Rusanov speed (default)");
    burgers_table(VolumeIntegration::interpolation, FaceSpeed::pointwise,
                  "CGL interpolation I_N, pointwise Rusanov speed (P0)");
  }
  if (all || what == "compare") {
    compare_table();
    cost_table();
  }
  if (all || what == "iterations") iterations_table();
  if (all || what == "p0") p0_table();
  return 0;
}
