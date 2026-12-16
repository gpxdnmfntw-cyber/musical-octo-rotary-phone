// KINSOL integration of the network preconditioner (WP L1-E, #44): prec_setup_shifted /
// prec_solve with the pseudo-transient shift, Jacobian reuse across solves, scaling.
// All KINSOL tolerances are the defaults (D16).
//
// Problem: F(u) = M u + gamma u.^3 - r on a tree network with DG coupling ranks (M random, see
// precond_cases.hpp), exact solution u*; J(u) = M + 3 gamma diag(u.^2), assembled exactly.

#include <cmath>
#include <cstdio>
#include <vector>

#include "precond_cases.hpp"
#include "stdg/precond/network_preconditioner.hpp"
#include "stdg/solver/kinsol_solver.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::precond;
using namespace stdg::precond::testing;
namespace sv = stdg::solver;
using sv::CallbackStatus;

namespace {

constexpr index_t m = 3;

NetworkStructure tree(index_t K, index_t N, index_t globals) {
  const index_t b = m * (N + 1) * (N + 1), r = m * (N + 1);
  NetworkStructure s;
  s.pipes = {{K, b, r, false}, {K + 1, b, r, false}, {K, b, r, false}};
  s.nodes = {{m}, {m + 1}, {m}, {m}};
  s.attachments = {{0, PipeEnd::left, 0}, {0, PipeEnd::right, 1}, {1, PipeEnd::left, 1},
                   {2, PipeEnd::left, 1}, {1, PipeEnd::right, 2}, {2, PipeEnd::right, 3}};
  s.globals = globals;
  return s;
}

/// J += diag(d).
void add_diag(NetworkMatrix& J, std::span<const real> d) {
  const auto& st = J.structure();
  for (index_t p = 0; p < static_cast<index_t>(st.pipes.size()); ++p) {
    BlockLine& L = J.pipe(p);
    const index_t b = L.block_size(), o = J.pipe_offset(p);
    for (index_t e = 0; e < L.elements(); ++e) {
      auto B = L.diag(e);
      for (index_t k = 0; k < b; ++k) B[sz(k * b + k)] += d[sz(o + e * b + k)];
    }
  }
  const index_t nb = J.border_size(), o = J.size() - nb;
  for (index_t k = 0; k < nb; ++k) J.border()[sz(k * nb + k)] += d[sz(o + k)];
}

struct Problem {
  NetworkMatrix M;
  std::vector<real> ustar, rhs;
  real gamma = 0.5;
  explicit Problem(NetworkStructure s, std::uint64_t seed = 1, real d = 2.0, real coupling = 1.0)
      : M(std::move(s)) {
    Lcg g{seed};
    fill_network(M, g, d, coupling);
    const std::size_t n = sz(M.size());
    ustar = random_vector(n, g);
    rhs.assign(n, 0.0);
    set_solution(ustar);
  }
  void set_solution(const std::vector<real>& u) {
    ustar = u;
    M.apply(ustar, rhs);
    for (std::size_t i = 0; i < rhs.size(); ++i) rhs[i] += gamma * ustar[i] * ustar[i] * ustar[i];
  }
  sv::NonlinearProblem nonlinear() {
    sv::NonlinearProblem p;
    p.size = M.size();
    p.residual = [this](std::span<const real> u, std::span<real> f) {
      M.apply(u, f);
      for (std::size_t i = 0; i < f.size(); ++i) f[i] += gamma * u[i] * u[i] * u[i] - rhs[i];
      return CallbackStatus::ok;
    };
    return p;
  }
  NetworkPreconditioner::Assemble assembler() {
    return [this](std::span<const real> u, std::span<const real>, NetworkMatrix& J) {
      J = M;
      std::vector<real> d(u.size());
      for (std::size_t i = 0; i < u.size(); ++i) d[i] = 3.0 * gamma * u[i] * u[i];
      add_diag(J, d);
      return CallbackStatus::ok;
    };
  }
  real error(std::span<const real> u) const {
    real e = 0;
    for (std::size_t i = 0; i < u.size(); ++i) e = std::max(e, std::abs(u[i] - ustar[i]));
    return e;
  }
};

/// Element-block-Jacobi baseline: element blocks of the pipes, one block per node, one per global.
void add_block_jacobi(sv::NonlinearProblem& p, Problem& pr) {
  const auto& st = pr.M.structure();
  for (const auto& pp : st.pipes)
    for (index_t e = 0; e < pp.elements; ++e) p.block_sizes.push_back(pp.block_size);
  for (const auto& nd : st.nodes) p.block_sizes.push_back(nd.size);
  for (index_t k = 0; k < st.globals; ++k) p.block_sizes.push_back(1);
  p.block_jacobian = [&pr](std::span<const real> u, std::span<const real>, sv::BlockJacobi& P) {
    const auto& s = pr.M.structure();
    index_t blk = 0;
    for (index_t q = 0; q < static_cast<index_t>(s.pipes.size()); ++q) {
      const BlockLine& L = pr.M.pipe(q);
      for (index_t e = 0; e < L.elements(); ++e, ++blk) {
        auto B = P.block(blk);
        const auto D = L.diag(e);
        std::copy(D.begin(), D.end(), B.begin());
        const index_t b = L.block_size(), o = P.offset(blk);
        for (index_t k = 0; k < b; ++k) B[sz(k * b + k)] += 3.0 * pr.gamma * u[sz(o + k)] * u[sz(o + k)];
      }
    }
    const index_t nb = pr.M.border_size();
    const auto Bd = pr.M.border();
    for (; blk < P.num_blocks(); ++blk) {
      auto B = P.block(blk);
      const index_t bs = P.block_size(blk), o = P.offset(blk) - (pr.M.size() - nb);
      for (index_t i = 0; i < bs; ++i)
        for (index_t j = 0; j < bs; ++j) {
          B[sz(i * bs + j)] = Bd[sz((o + i) * nb + o + j)];
          if (i == j) B[sz(i * bs + j)] += 3.0 * pr.gamma * u[sz(P.offset(blk) + i)] * u[sz(P.offset(blk) + i)];
        }
    }
    return CallbackStatus::ok;
  };
}

}  // namespace

STDG_TEST(network_preconditioner_vs_block_jacobi) {
  sv::Context ctx;
  // Strong inter-element coupling (coupling norm 2.5 x the diagonal), as for an acoustic CFL >> 1.
  Problem pr(tree(6, 2, 7), 1, 1.0, 2.5);
  const std::size_t n = sz(pr.M.size());

  auto p1 = pr.nonlinear();
  NetworkPreconditioner P(pr.M.structure(), pr.assembler());
  P.install(p1);
  sv::KinsolSolver s1(ctx, p1);
  std::vector<real> u1(n, 0.0);
  const auto r1 = s1.solve(u1);

  auto p2 = pr.nonlinear();
  add_block_jacobi(p2, pr);
  sv::KinsolSolver s2(ctx, p2);
  std::vector<real> u2(n, 0.0);
  const auto r2 = s2.solve(u2);

  std::printf("  n = %zu. network: %s, %ld Newton, %ld Krylov, %ld setups; |u - u*| = %.1e\n", n,
              sv::to_string(r1.status), r1.stats.nonlinear_iterations, r1.stats.linear_iterations,
              r1.stats.preconditioner_setups, pr.error(u1));
  std::printf("  block-Jacobi: %s, %ld Newton, %ld Krylov, %ld setups\n", sv::to_string(r2.status),
              r2.stats.nonlinear_iterations, r2.stats.linear_iterations,
              r2.stats.preconditioner_setups);
  // Diagnostic: with a setup at every Newton iteration (msbset = 1) the preconditioner is the
  // exact inverse of the current Jacobian, so GMRES converges in about one iteration.
  auto p3 = pr.nonlinear();
  NetworkPreconditioner P3(pr.M.structure(), pr.assembler());
  P3.install(p3);
  sv::KinsolOptions o3;
  o3.max_setup_calls = 1;
  sv::KinsolSolver s3(ctx, p3, o3);
  std::vector<real> u3(n, 0.0);
  const auto r3 = s3.solve(u3);
  std::printf("  network, msbset = 1: %s, %ld Newton, %ld Krylov, %ld setups\n",
              sv::to_string(r3.status), r3.stats.nonlinear_iterations, r3.stats.linear_iterations,
              r3.stats.preconditioner_setups);
  STDG_CHECK(r3.converged());
  STDG_CHECK(r3.stats.linear_iterations <= 2 * r3.stats.nonlinear_iterations);
  STDG_CHECK(r1.converged());
  STDG_CHECK(pr.error(u1) < 1e-4);
  STDG_CHECK(r1.stats.linear_iterations < r2.stats.linear_iterations);
  const auto st = P.stats();
  STDG_CHECK(st.reuse.reassemblies == r1.stats.preconditioner_setups);
  STDG_CHECK(st.last.schur_size == 13 + 7);
}

// Pseudo-transient continuation from the start: the setups receive the shift, the factorization
// includes it, so the Krylov iterations per Newton iteration stay small.
STDG_TEST(ptc_shift_in_preconditioner) {
  sv::Context ctx;
  Problem pr(tree(5, 2, 0), 3);
  const std::size_t n = sz(pr.M.size());
  for (const bool use_shift : {true, false}) {
    auto p = pr.nonlinear();
    NetworkPreconditioner P(pr.M.structure(), pr.assembler());
    P.install(p);
    if (!use_shift) {  // deliberately wrong: drop the shift
      p.prec_setup_shifted = [&P](std::span<const real> u, std::span<const real> f,
                                  std::span<const real>) { return P.setup(u, f, {}); };
    }
    sv::KinsolOptions o;
    o.ptc.mode = sv::PtcMode::only;
    sv::KinsolSolver s(ctx, p, o);
    std::vector<real> u(n, 0.0);
    const auto r = s.solve(u);
    std::printf("  PTC, shift %s: %s, %ld Newton, %ld Krylov, %ld setups, %ld PTC steps\n",
                use_shift ? "included" : "dropped ", sv::to_string(r.status),
                r.stats.nonlinear_iterations, r.stats.linear_iterations,
                r.stats.preconditioner_setups, r.stats.ptc_steps);
    STDG_CHECK(r.converged());
    STDG_CHECK(r.used_ptc);
    if (use_shift) STDG_CHECK(r.stats.linear_iterations <= 2 * r.stats.nonlinear_iterations);
  }
}

// Refactor path: same assembled Jacobian, new shift -> factors of J + diag(shift2), exact.
STDG_TEST(refactor_with_new_shift) {
  Problem pr(tree(4, 1, 2), 5);
  const std::size_t n = sz(pr.M.size());
  NetworkPreconditionerOptions opt;
  opt.reuse = ReuseMode::across_solves;
  opt.scaling = ScalingMode::ruiz;
  NetworkPreconditioner P(pr.M.structure(), pr.assembler(), opt);
  Lcg g{17};
  const auto u = random_vector(n, g);
  std::vector<real> f(n, 0.0), s1(n, 0.5), s2(n, 0.25);
  P.begin_solve(0.1);
  STDG_CHECK(P.setup(u, f, s1) == CallbackStatus::ok);
  STDG_CHECK(P.stats().last_action == SetupAction::reassemble);
  P.begin_solve(0.1);
  STDG_CHECK(P.setup(u, f, s2) == CallbackStatus::ok);
  STDG_CHECK(P.stats().last_action == SetupAction::refactor);
  // Check against a dense solve of J(u) + diag(s2).
  NetworkMatrix J(pr.M.structure());
  (void)pr.assembler()(u, f, J);
  auto A = J.to_dense();
  for (std::size_t i = 0; i < n; ++i) A[i * n + i] += s2[i];
  const auto v = random_vector(n, g);
  auto x = v;
  STDG_CHECK(P.solve(x) == CallbackStatus::ok);
  STDG_CHECK(backward_error(A, x, v) <= 1e-15);
  P.begin_solve(0.1);
  STDG_CHECK(P.setup(u, f, s2) == CallbackStatus::ok);
  STDG_CHECK(P.stats().last_action == SetupAction::reuse);
  STDG_CHECK(P.setup(u, f, s2) == CallbackStatus::ok);  // KINSOL asks again in the same solve
  STDG_CHECK(P.stats().last_action == SetupAction::reassemble);
  P.begin_solve(0.2);  // new slab time step
  STDG_CHECK(P.setup(u, f, s2) == CallbackStatus::ok);
  STDG_CHECK(P.stats().last_action == SetupAction::reassemble);
}

// A sequence of "slabs" (slowly varying solution): the Jacobian of the previous slab serves the
// first setup of the next one; KINSOL's own requests (msbset, linear failures) reassemble.
STDG_TEST(reuse_across_slabs) {
  sv::Context ctx;
  Problem pr(tree(5, 2, 7), 9);
  const std::size_t n = sz(pr.M.size());
  for (const ReuseMode mode : {ReuseMode::every_setup, ReuseMode::across_solves}) {
    NetworkPreconditionerOptions opt;
    opt.reuse = mode;
    NetworkPreconditioner P(pr.M.structure(), pr.assembler(), opt);
    auto p = pr.nonlinear();
    P.install(p);
    sv::KinsolSolver s(ctx, p);
    std::vector<real> u(n, 0.0), target = pr.ustar;
    long newton = 0, krylov = 0;
    bool all = true;
    for (int slab = 0; slab < 5; ++slab) {
      for (std::size_t i = 0; i < n; ++i) target[i] *= 1.02;  // drift of the solution
      pr.set_solution(target);
      P.begin_solve(1e-3);
      const auto r = s.solve(u);
      all = all && r.converged() && pr.error(u) < 1e-4;
      newton += r.stats.nonlinear_iterations;
      krylov += r.stats.linear_iterations;
    }
    const auto st = P.stats().reuse;
    std::printf("  %-13s: 5 slabs, %ld Newton, %ld Krylov, %ld setups = %ld reassemble + %ld "
                "refactor + %ld reuse\n",
                mode == ReuseMode::every_setup ? "every_setup" : "across_solves", newton, krylov,
                st.setups, st.reassemblies, st.refactors, st.reuses);
    STDG_CHECK(all);
    if (mode == ReuseMode::across_solves) STDG_CHECK(st.reuses >= 1 && st.reassemblies < st.setups);
  }
}

int main() { return stdg::test::run_all(); }
