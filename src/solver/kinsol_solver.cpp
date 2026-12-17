// KINSOL wrapper. Owner: WP L0-C.
//
// C boundary rule: every callback handed to SUNDIALS is a non-throwing
// trampoline. A C++ exception from user code is stored in Impl::pending, the
// trampoline returns an unrecoverable flag (< 0) so that KINSol unwinds through
// its own C code normally, and KinsolSolver::solve rethrows the exception after
// KINSol has returned.

#include "stdg/solver/kinsol_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <numeric>
#include <string>
#include <utility>

#include <kinsol/kinsol.h>
#include <kinsol/kinsol_ls.h>
#include <sunlinsol/sunlinsol_spfgmr.h>
#include <sunlinsol/sunlinsol_spgmr.h>

#include "stdg/solver/scaling.hpp"
#include "stdg/solver/vector.hpp"

namespace stdg::solver {

struct KinsolSolver::Impl {
  Context* ctx = nullptr;
  NonlinearProblem prob;
  KinsolOptions opt;
  void* kmem = nullptr;
  SUNLinearSolver ls = nullptr;
  Vector tmpl;
  Vector u_scale;
  Vector f_scale;
  Vector constraints;
  Vector shift;  // pseudo-transient diagonal shift M/dt (valid while ptc_active)
  Vector uref;   // pseudo-transient reference point u_k
  BlockJacobi bj;
  bool use_bj = false;
  std::exception_ptr pending;

  // Per-solve diagnostics written by the trampolines.
  long evaluations = 0;          // residual calls in the current solve (incl. DQ J*v)
  long call_evaluations = 0;     // residual calls in the current KINSol call
  long nonfinite_count = 0;      // evaluations rejected for NaN/Inf
  long inadmissible_count = 0;   // evaluations the callback flagged recoverable
  long nonfinite_prec = 0;       // preconditioner solves rejected for NaN/Inf
  bool last_nonfinite = false;   // most recent evaluation was rejected for NaN/Inf
  bool last_inadmissible = false;  // most recent evaluation was flagged recoverable by the user
  bool last_prec_nonfinite = false;  // most recent preconditioner solve was non-finite
  bool first_eval_failed = false;    // the first evaluation of some KINSol call failed
  bool user_unrecoverable = false;   // the residual callback returned unrecoverable
  index_t nonfinite_index = -1;  // first bad component of the last rejected evaluation
  real max_pivot_ratio = 0;      // worst block pivot ratio of this solve
  real min_rcond = -1;           // smallest block rcond estimate of this solve
  bool ptc_active = false;       // residual/J*v/preconditioner include the PTC shift
  std::vector<real> ptc_mass;    // pseudo-transient mass diagonal of the current solve
  // Full-Newton-step detection for KIN_STEP_LT_STPTOL (see classify):
  long backtracks_seen = 0;      // KINSOL's backtrack counter at the latest residual call
  long call_rejected = 0;        // rejected residual evaluations in the current KINSol call
  real max_step_effective = -1;  // KINSOL's effective max Newton step of this call (< 0: unknown)
  bool last_step_full = false;   // the last KINSol call ended after a full Newton step
  bool recompute_failed = false; // the residual recomputed at the returned iterate failed
  bool norms_skipped = false;    // the norms at the returned iterate were not recomputed (NaN)
  // Preconditioner reuse (PreconditionerReuse).
  bool prec_valid = false;       // the factors of the last setup are reusable (ok, no PTC shift)
  bool call_held = false;        // the current KINSol call started on held factors
  long setup_nni = -1;           // Newton iteration of the last setup in the current KINSol call
  long ls_nni = -1;              // Newton iteration of the current linear solve
  long ls_prec_solves = 0;       // preconditioner applications in the current linear solve
  bool budget_stop = false;      // the last preconditioner solve was stopped by krylov_budget
  long budget_count = 0;         // linear solves stopped by krylov_budget in this solve()
  std::vector<real> u_start;     // initial guess of the solve (refresh_on_failure)

  Impl() = default;
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;
  ~Impl() {
    if (kmem != nullptr) KINFree(&kmem);
    if (ls != nullptr) SUNLinSolFree(ls);
  }

  [[nodiscard]] bool newton() const noexcept { return opt.strategy != Strategy::fixed_point; }
  [[nodiscard]] bool has_prec() const noexcept {
    return use_bj || static_cast<bool>(prob.prec_solve);
  }
};

namespace {

using Impl = KinsolSolver::Impl;

/// Run user code at the C boundary: no exception may escape.
template <class F>
int guarded(void* user_data, F&& f) noexcept {
  auto* s = static_cast<Impl*>(user_data);
  if (s->pending) return -1;  // an earlier callback already failed hard
  try {
    return static_cast<int>(std::forward<F>(f)(*s));
  } catch (...) {
    s->pending = std::current_exception();
    return -1;
  }
}

// Residual trampoline. KINSOL's norms use SUNMAX/SUNRsqrt and do not detect NaN
// (a NaN residual can be reported as KIN_INITIAL_GUESS_OK), so every residual
// is scanned here. A non-finite entry is a failed evaluation:
//  - Newton strategies: recoverable (KINSOL halves the step, up to 5 times, or
//    the Krylov solve fails cleanly if it happens inside a DQ J*v), except on
//    the first evaluation of a solve, where there is no step to shorten.
//  - fixed point: unrecoverable; KINSOL 7.9.0's KINFP ignores positive return
//    values and would continue with the NaN iterate. For the same reason a
//    user `recoverable` status is promoted to unrecoverable in that strategy.
int sys_fn(N_Vector u, N_Vector f, void* user_data) {
  return guarded(user_data, [&](Impl& s) {
    ++s.evaluations;
    // kin_nbktrk is updated only at the end of a line search, so the value seen by the last
    // residual call of a KINSol call excludes the backtracks of its final line search.
    if (s.newton()) KINGetNumBacktrackOps(s.kmem, &s.backtracks_seen);
    const bool first = s.call_evaluations++ == 0;
    const bool fp = !s.newton();
    s.last_nonfinite = false;
    s.last_inadmissible = false;
    CallbackStatus st = s.prob.residual(as_const_span(u), as_span(f));
    if (st == CallbackStatus::ok && s.ptc_active) {
      const auto us = as_const_span(u);
      const auto ur = s.uref.span();
      const auto sh = s.shift.span();
      const auto fs = as_span(f);
      for (std::size_t i = 0; i < fs.size(); ++i) fs[i] += sh[i] * (us[i] - ur[i]);
    }
    if (st == CallbackStatus::ok) {
      const auto fs = as_const_span(f);
      for (std::size_t i = 0; i < fs.size(); ++i) {
        if (!std::isfinite(fs[i])) {
          s.last_nonfinite = true;
          s.nonfinite_index = static_cast<index_t>(i);
          ++s.nonfinite_count;
          st = CallbackStatus::recoverable;
          break;
        }
      }
    } else if (st == CallbackStatus::recoverable) {
      s.last_inadmissible = true;
      ++s.inadmissible_count;
    } else if (st == CallbackStatus::unrecoverable) {
      s.user_unrecoverable = true;
    }
    if (st == CallbackStatus::recoverable) ++s.call_rejected;
    if (st == CallbackStatus::recoverable && (first || fp)) st = CallbackStatus::unrecoverable;
    if (st != CallbackStatus::ok && first) s.first_eval_failed = true;
    return st;
  });
}

CallbackStatus prec_setup_body(Impl& s, N_Vector uu, N_Vector fval);

// Records the Newton iteration of the setup (krylov_budget) and whether the factors can be held
// into the next solve (PreconditionerReuse::hold): only those of a successful setup without a
// pseudo-transient shift.
int prec_setup_fn(N_Vector uu, N_Vector /*uscale*/, N_Vector fval, N_Vector /*fscale*/,
                  void* user_data) {
  return guarded(user_data, [&](Impl& s) {
    s.prec_valid = false;
    long nni = 0;
    KINGetNumNonlinSolvIters(s.kmem, &nni);
    s.setup_nni = nni;
    s.ls_prec_solves = 0;
    const CallbackStatus st = prec_setup_body(s, uu, fval);
    s.prec_valid = st == CallbackStatus::ok && !s.ptc_active;
    return st;
  });
}

CallbackStatus prec_setup_body(Impl& s, N_Vector uu, N_Vector fval) {
  {
    s.last_prec_nonfinite = false;
    if (s.use_bj) {
      s.bj.set_zero();
      const auto u = as_const_span(uu);
      const auto f = as_const_span(fval);
      if (s.prob.block_jacobian_element) {
        for (index_t e = 0; e < s.bj.num_blocks(); ++e) {
          const CallbackStatus st = s.prob.block_jacobian_element(e, u, f, s.bj.block(e));
          if (st != CallbackStatus::ok) return st;
        }
      } else {
        const CallbackStatus st = s.prob.block_jacobian(u, f, s.bj);
        if (st != CallbackStatus::ok) return st;
      }
      if (s.ptc_active) {  // add the pseudo-transient shift to the block diagonals
        const auto sh = s.shift.span();
        for (index_t e = 0; e < s.bj.num_blocks(); ++e) {
          const auto b = static_cast<std::size_t>(s.bj.block_size(e));
          const auto o = static_cast<std::size_t>(s.bj.offset(e));
          auto B = s.bj.block(e);
          for (std::size_t i = 0; i < b; ++i) B[i * b + i] += sh[o + i];
        }
      }
      // Any non-zero return ends KINSol with KIN_LSETUP_FAIL (7.9.0 does not
      // retry a failed setup); the block index is reported in SolveResult.
      const bool ok = s.bj.factorize(s.opt.block_lu);
      s.max_pivot_ratio = std::max(s.max_pivot_ratio, s.bj.max_pivot_ratio());
      if (s.bj.min_rcond() >= 0) {
        s.min_rcond = s.min_rcond < 0 ? s.bj.min_rcond() : std::min(s.min_rcond, s.bj.min_rcond());
      }
      return ok ? CallbackStatus::ok : CallbackStatus::unrecoverable;
    }
    if (s.prob.prec_setup_shifted) {
      return s.prob.prec_setup_shifted(as_const_span(uu), as_const_span(fval),
                                       s.ptc_active ? s.shift.span() : std::span<const real>{});
    }
    if (s.prob.prec_setup) return s.prob.prec_setup(as_const_span(uu), as_const_span(fval));
    return CallbackStatus::ok;
  }
}

// A non-finite P^{-1}v is a recoverable failure: SUNDIALS' Krylov solver
// returns SUNLS_PSOLVE_FAIL_REC, kinLsSolve maps it to +1 and KINLinSolDrv
// rebuilds the preconditioner once (if it was not just built) and retries,
// else ends with KIN_LINSOLV_NO_RECOVERY.
int prec_solve_fn(N_Vector uu, N_Vector /*uscale*/, N_Vector fval, N_Vector /*fscale*/,
                  N_Vector vv, void* user_data) {
  return guarded(user_data, [&](Impl& s) {
    // krylov_budget: count the applications of this linear solve; stop one on a stale
    // preconditioner (not set up in this Newton iteration) past the budget. KINSOL then sets the
    // preconditioner up and repeats the linear solve (KINLinSolDrv), see PreconditionerReuse.
    s.budget_stop = false;
    long nni = 0;
    KINGetNumNonlinSolvIters(s.kmem, &nni);
    if (nni != s.ls_nni) {
      s.ls_nni = nni;
      s.ls_prec_solves = 0;
    }
    ++s.ls_prec_solves;
    const long budget = s.opt.reuse.krylov_budget;
    if (budget > 0 && s.setup_nni != nni && s.ls_prec_solves > budget + 1) {
      s.budget_stop = true;
      ++s.budget_count;
      s.last_prec_nonfinite = false;
      return CallbackStatus::recoverable;
    }
    CallbackStatus st = CallbackStatus::ok;
    if (s.use_bj) {
      if (!s.bj.solve_checked(as_span(vv))) st = CallbackStatus::recoverable;
    } else {
      st = s.prob.prec_solve(as_const_span(uu), as_const_span(fval), as_span(vv));
      if (st == CallbackStatus::ok) {
        for (const real x : as_const_span(vv)) {
          if (!std::isfinite(x)) {
            st = CallbackStatus::recoverable;
            break;
          }
        }
      }
    }
    s.last_prec_nonfinite = st == CallbackStatus::recoverable;
    if (s.last_prec_nonfinite) ++s.nonfinite_prec;
    return st;
  });
}

int jtv_fn(N_Vector v, N_Vector jv, N_Vector uu, sunbooleantype* new_uu, void* user_data) {
  return guarded(user_data, [&](Impl& s) {
    const CallbackStatus st = s.prob.jac_times_vec(as_const_span(uu), as_const_span(v),
                                                   as_span(jv), *new_uu != SUNFALSE);
    if (st == CallbackStatus::ok) {
      *new_uu = SUNFALSE;
      if (s.ptc_active) {
        const auto sh = s.shift.span();
        const auto vs = as_const_span(v);
        const auto js = as_span(jv);
        for (std::size_t i = 0; i < js.size(); ++i) js[i] += sh[i] * vs[i];
      }
    }
    return st;
  });
}

std::string flag_name(long flag) {
  char* name = KINGetReturnFlagName(flag);
  std::string s = name != nullptr ? name : "KIN_UNKNOWN";
  std::free(name);  // allocated with malloc by KINSOL
  return s;
}

void check(int flag, const char* call, const Context& ctx) {
  if (flag < 0) {
    std::string msg = std::string("KINSOL setup: ") + call + " returned " + std::to_string(flag);
    if (!ctx.last_error().empty()) msg += " (" + ctx.last_error() + ")";
    throw SolverError(flag, msg);
  }
}

int kin_strategy(Strategy s) {
  switch (s) {
    case Strategy::newton: return KIN_NONE;
    case Strategy::line_search: return KIN_LINESEARCH;
    case Strategy::fixed_point: return KIN_FP;
  }
  return KIN_NONE;
}

void validate_ptc(const PtcOptions& o) {
  expects(o.max_dt > 0, "PtcOptions: max_dt > 0");
  expects(o.max_dt_growth > 1, "PtcOptions: max_dt_growth > 1");
  expects(o.min_dt_ratio > 0 && o.min_dt_ratio <= 1, "PtcOptions: min_dt_ratio in (0,1]");
  expects(o.reject_shrink > 0 && o.reject_shrink < 1, "PtcOptions: reject_shrink in (0,1)");
  expects(o.max_steps > 0 && o.max_rejections >= 0, "PtcOptions: max_steps > 0, max_rejections >= 0");
  expects(o.inner_iterations > 0 && o.polish_iterations > 0,
          "PtcOptions: inner_iterations and polish_iterations > 0");
  expects(o.polish_reduction > 0 && o.polish_reduction < 1,
          "PtcOptions: polish_reduction in (0,1)");
  for (const real x : o.mass) expects(x > 0 && std::isfinite(x), "PtcOptions: mass entries > 0, finite");
}

void validate_scale(std::span<const real> v, std::size_t n, const char* what) {
  expects(v.empty() || v.size() == n, what);
  for (const real x : v) expects(x > 0 && std::isfinite(x), "scaling entries must be positive, finite");
}

void validate(const NonlinearProblem& p, const KinsolOptions& o) {
  const auto n = static_cast<std::size_t>(p.size);
  expects(p.size > 0, "NonlinearProblem: size > 0");
  expects(static_cast<bool>(p.residual), "NonlinearProblem: residual is required");
  expects(!(p.block_jacobian && p.block_jacobian_element),
          "NonlinearProblem: block_jacobian and block_jacobian_element are exclusive");
  const bool bj = static_cast<bool>(p.block_jacobian) || static_cast<bool>(p.block_jacobian_element);
  expects(bj == !p.block_sizes.empty(),
          "NonlinearProblem: block_sizes and block_jacobian[_element] must be given together");
  if (bj) {
    const index_t sum = std::accumulate(p.block_sizes.begin(), p.block_sizes.end(), index_t{0});
    expects(sum == p.size, "NonlinearProblem: sum of block_sizes == size");
    expects(!p.prec_setup && !p.prec_setup_shifted && !p.prec_solve,
            "NonlinearProblem: block_jacobian and prec_setup/prec_solve are exclusive");
  }
  expects((!p.prec_setup && !p.prec_setup_shifted) || p.prec_solve,
          "NonlinearProblem: prec_setup requires prec_solve");
  expects(o.u_scale.empty() || o.u_scale.size() == n, "KinsolOptions: u_scale size");
  expects(o.f_scale.empty() || o.f_scale.size() == n, "KinsolOptions: f_scale size");
  expects(o.constraints.empty() || o.constraints.size() == n, "KinsolOptions: constraints size");
  for (const real c : o.constraints) {
    expects(c == 0.0 || c == 1.0 || c == -1.0 || c == 2.0 || c == -2.0,
            "KinsolOptions: constraint values must be 0, +-1, +-2");
  }
  expects(o.max_iterations > 0, "KinsolOptions: max_iterations > 0");
  validate_ptc(o.ptc);
  expects(o.ptc.mass.empty() || o.ptc.mass.size() == n, "PtcOptions: mass size");
  validate_scale(o.u_scale, n, "KinsolOptions: u_scale size");
  validate_scale(o.f_scale, n, "KinsolOptions: f_scale size");
  if (o.strategy == Strategy::fixed_point) {
    expects(o.constraints.empty(), "KinsolOptions: constraints need a Newton strategy");
    expects(!bj && !p.prec_solve && !p.jac_times_vec,
            "KinsolOptions: fixed_point uses no preconditioner / J*v");
    expects(o.ptc.mode == PtcMode::off, "KinsolOptions: pseudo-transient needs a Newton strategy");
    expects(o.anderson_depth >= 0 && o.anderson_depth < o.max_iterations,
            "KinsolOptions: 0 <= anderson_depth < max_iterations");
    expects(o.anderson_damping > 0.0 && o.anderson_damping <= 1.0,
            "KinsolOptions: anderson_damping in (0,1]");
    expects(o.fixed_point_damping > 0.0 && o.fixed_point_damping <= 1.0,
            "KinsolOptions: fixed_point_damping in (0,1]");
  } else {
    expects(o.krylov_max_dim > 0, "KinsolOptions: krylov_max_dim > 0");
    expects(o.krylov_max_restarts >= 0, "KinsolOptions: krylov_max_restarts >= 0");
    expects(o.max_setup_calls > 0, "KinsolOptions: max_setup_calls > 0");
  }
  expects(o.reuse.krylov_budget >= 0, "PreconditionerReuse: krylov_budget >= 0");
}

}  // namespace

KinsolSolver::KinsolSolver(Context& ctx, NonlinearProblem problem, KinsolOptions options)
    : impl_(std::make_unique<Impl>()) {
  validate(problem, options);
  Impl& s = *impl_;
  s.ctx = &ctx;
  s.prob = std::move(problem);
  s.opt = std::move(options);
  const KinsolOptions& o = s.opt;
  const index_t n = s.prob.size;
  ctx.clear_last_error();

  s.tmpl = Vector(ctx, n);
  s.u_scale = Vector(ctx, n);
  s.f_scale = Vector(ctx, n);
  if (o.u_scale.empty()) s.u_scale.fill(1.0); else s.u_scale.assign(o.u_scale);
  if (o.f_scale.empty()) s.f_scale.fill(1.0); else s.f_scale.assign(o.f_scale);

  s.kmem = KINCreate(ctx.get());
  if (s.kmem == nullptr) throw SolverError(KIN_MEM_FAIL, "KINCreate failed");
  check(KINInit(s.kmem, sys_fn, s.tmpl.get()), "KINInit", ctx);
  check(KINSetUserData(s.kmem, &s), "KINSetUserData", ctx);
  check(KINSetNumMaxIters(s.kmem, o.max_iterations), "KINSetNumMaxIters", ctx);
  if (o.fnorm_tol > 0) check(KINSetFuncNormTol(s.kmem, o.fnorm_tol), "KINSetFuncNormTol", ctx);
  if (o.scaled_step_tol > 0) {
    check(KINSetScaledStepTol(s.kmem, o.scaled_step_tol), "KINSetScaledStepTol", ctx);
  }
  if (!o.constraints.empty()) {
    s.constraints = Vector(ctx, n);
    s.constraints.assign(o.constraints);
    check(KINSetConstraints(s.kmem, s.constraints.get()), "KINSetConstraints", ctx);
  }

  if (!s.newton()) {
    check(KINSetMAA(s.kmem, o.anderson_depth), "KINSetMAA", ctx);
    if (o.anderson_depth > 0) {
      check(KINSetDampingAA(s.kmem, o.anderson_damping), "KINSetDampingAA", ctx);
      check(KINSetDelayAA(s.kmem, o.anderson_delay), "KINSetDelayAA", ctx);
    }
    check(KINSetDamping(s.kmem, o.fixed_point_damping), "KINSetDamping", ctx);
    return;
  }

  check(KINSetMaxSetupCalls(s.kmem, o.max_setup_calls), "KINSetMaxSetupCalls", ctx);
  // KINSetMaxNewtonStep is set per solve (default depends on u0).
  if (o.eta_constant > 0) {
    check(KINSetEtaForm(s.kmem, KIN_ETACONSTANT), "KINSetEtaForm", ctx);
    check(KINSetEtaConstValue(s.kmem, o.eta_constant), "KINSetEtaConstValue", ctx);
  }

  s.use_bj = static_cast<bool>(s.prob.block_jacobian) || static_cast<bool>(s.prob.block_jacobian_element);
  if (s.use_bj) s.bj = BlockJacobi(s.prob.block_sizes);
  s.shift = Vector(ctx, n);
  s.uref = Vector(ctx, n);

  // KINSOL supports right preconditioning only.
  const int pretype = s.has_prec() ? SUN_PREC_RIGHT : SUN_PREC_NONE;
  if (o.krylov == KrylovMethod::spgmr) {
    s.ls = SUNLinSol_SPGMR(s.tmpl.get(), pretype, o.krylov_max_dim, ctx.get());
    if (s.ls == nullptr) throw SolverError(KIN_MEM_FAIL, "SUNLinSol_SPGMR failed");
    if (SUNLinSol_SPGMRSetMaxRestarts(s.ls, o.krylov_max_restarts) != SUN_SUCCESS) {
      throw SolverError(KIN_ILL_INPUT, "SUNLinSol_SPGMRSetMaxRestarts failed");
    }
  } else {
    s.ls = SUNLinSol_SPFGMR(s.tmpl.get(), pretype, o.krylov_max_dim, ctx.get());
    if (s.ls == nullptr) throw SolverError(KIN_MEM_FAIL, "SUNLinSol_SPFGMR failed");
    if (SUNLinSol_SPFGMRSetMaxRestarts(s.ls, o.krylov_max_restarts) != SUN_SUCCESS) {
      throw SolverError(KIN_ILL_INPUT, "SUNLinSol_SPFGMRSetMaxRestarts failed");
    }
  }
  check(KINSetLinearSolver(s.kmem, s.ls, nullptr), "KINSetLinearSolver", ctx);
  if (s.has_prec()) {
    check(KINSetPreconditioner(s.kmem, prec_setup_fn, prec_solve_fn), "KINSetPreconditioner", ctx);
  }
  if (s.prob.jac_times_vec) {
    check(KINSetJacTimesVecFn(s.kmem, jtv_fn), "KINSetJacTimesVecFn", ctx);
  }
}

KinsolSolver::~KinsolSolver() = default;
KinsolSolver::KinsolSolver(KinsolSolver&&) noexcept = default;
KinsolSolver& KinsolSolver::operator=(KinsolSolver&&) noexcept = default;

const NonlinearProblem& KinsolSolver::problem() const noexcept { return impl_->prob; }
const KinsolOptions& KinsolSolver::options() const noexcept { return impl_->opt; }
const BlockJacobi* KinsolSolver::block_preconditioner() const noexcept {
  return impl_->use_bj ? &impl_->bj : nullptr;
}

namespace {

/// Wrapper default for the maximum Newton step, see KinsolOptions.
void apply_max_newton_step(Impl& s, std::span<const real> u) {
  real mx = s.opt.max_newton_step;
  if (mx <= 0) {
    // Wrapper default 1000 * max(||D_u u0||_2, sqrt(n)).
    const auto us = s.u_scale.span();
    real sum = 0;
    for (std::size_t i = 0; i < u.size(); ++i) sum += (us[i] * u[i]) * (us[i] * u[i]);
    mx = 1000.0 * std::max(std::sqrt(sum), std::sqrt(static_cast<real>(u.size())));
    if (!std::isfinite(mx)) mx = 0;  // non-finite u0: leave KINSOL's own default
  }
  check(KINSetMaxNewtonStep(s.kmem, mx), "KINSetMaxNewtonStep", *s.ctx);
  // KINSolInit floors the maximum step at 1 (kinsol.c); 0 selects a default we do not track.
  s.max_step_effective = mx > 0 ? std::max(mx, real{1}) : -1;
}

/// One KINSol call on u; adds the KINSOL counters to `acc`. Rethrows a pending
/// callback exception. Zero copy: KINSOL iterates directly on u's storage
/// through a temporary N_Vector header. KINSOL keeps that header as kin_uu
/// after KINSol returns; in SUNDIALS 7.9.0 kin_uu is only dereferenced inside
/// KINSol (the KINGet* functions below read counters and kin_fnorm only), so
/// the dangling pointer is never used. Re-check this when bumping SUNDIALS.
int run_kinsol(Impl& s, std::span<real> u, int strategy, long max_iterations, SolveStats& acc) {
  s.call_evaluations = 0;
  s.call_rejected = 0;
  s.backtracks_seen = 0;
  s.last_step_full = false;
  s.setup_nni = -1;
  s.ls_nni = -1;
  s.ls_prec_solves = 0;
  s.call_held = false;
  check(KINSetNumMaxIters(s.kmem, max_iterations), "KINSetNumMaxIters", *s.ctx);
  if (s.newton()) apply_max_newton_step(s, u);
  if (s.newton() && s.has_prec()) {
    // PreconditionerReuse::hold: skip KINSOL's set-up at the start of this call when the factors
    // of the last setup are reusable. Never during a pseudo-transient step (the shift changes).
    s.call_held = s.opt.reuse.hold && s.prec_valid && !s.ptc_active;
    check(KINSetNoInitSetup(s.kmem, s.call_held ? SUNTRUE : SUNFALSE), "KINSetNoInitSetup", *s.ctx);
    if (s.call_held) ++acc.held_starts;
  }
  Vector uv = Vector::wrap(*s.ctx, u);
  const int flag = KINSol(s.kmem, uv.get(), strategy, s.u_scale.get(), s.f_scale.get());
  if (s.pending) {
    s.ptc_active = false;
    std::exception_ptr e = std::exchange(s.pending, nullptr);
    std::rethrow_exception(e);
  }
  if (flag == KIN_INITIAL_GUESS_OK) ++acc.initial_guess_returns;
  if (flag == KIN_STEP_LT_STPTOL && s.newton()) {
    // Full Newton step: no backtrack in the final line search (none at all for KIN_NONE), no
    // rejected residual evaluation (step halving), no constraint shortening, and the step was
    // not capped at the maximum Newton step. KINStop returns KIN_STEP_LT_STPTOL only with a
    // current Jacobian/preconditioner (it forces a setup and retries otherwise).
    long bk = 0;
    KINGetNumBacktrackOps(s.kmem, &bk);
    real stepl = 0;
    KINGetStepLength(s.kmem, &stepl);
    s.last_step_full = bk == s.backtracks_seen && s.call_rejected == 0 &&
                       s.opt.constraints.empty() && s.max_step_effective > 0 &&
                       stepl < s.max_step_effective;
  }
  long v = 0;
  auto add = [&](int (*get)(void*, long*), long& dst) {
    v = 0;
    get(s.kmem, &v);
    dst += v;
  };
  add(KINGetNumNonlinSolvIters, acc.nonlinear_iterations);
  add(KINGetNumFuncEvals, acc.residual_evaluations);
  add(KINGetNumBacktrackOps, acc.backtracks);
  add(KINGetNumBetaCondFails, acc.beta_condition_failures);
  KINGetFuncNorm(s.kmem, &acc.fnorm);  // replaced by recompute_norms() where it is stale
  acc.fnorm_inf = -1;                  // KINSOL does not export the max norm of its test
  if (s.newton()) {
    add(KINGetNumLinIters, acc.linear_iterations);
    add(KINGetNumLinFuncEvals, acc.linear_residual_evaluations);
    add(KINGetNumLinConvFails, acc.linear_convergence_failures);
    add(KINGetNumPrecEvals, acc.preconditioner_setups);
    add(KINGetNumPrecSolves, acc.preconditioner_solves);
    add(KINGetNumJtimesEvals, acc.jac_times_vec_evaluations);
  }
  return flag;
}

/// Copy the wrapper-side counters into the result.
void finish_stats(const Impl& s, SolveResult& r) {
  SolveStats& st = r.stats;
  st.nonfinite_residuals = s.nonfinite_count;
  st.inadmissible_residuals = s.inadmissible_count;
  st.nonfinite_prec_solves = s.nonfinite_prec;
  st.max_block_pivot_ratio = s.max_pivot_ratio;
  st.min_block_rcond = s.min_rcond;
  if (s.use_bj) {
    r.failed_block = s.bj.failed_block();
    if (r.failed_block >= 0 && static_cast<std::size_t>(r.failed_block) < s.bj.reports().size()) {
      r.failed_block_health = s.bj.reports()[static_cast<std::size_t>(r.failed_block)].health;
    }
  }
}

/// Evaluate the unshifted residual at u (outside KINSOL). Returns false if the
/// evaluation failed (non-finite, inadmissible or unrecoverable).
bool eval_true(Impl& s, std::span<const real> u, std::span<real> f, SolveStats& acc, real& inf,
               real& l2) {
  ++s.evaluations;
  ++acc.residual_evaluations;
  s.last_nonfinite = false;
  s.last_inadmissible = false;
  const CallbackStatus st = s.prob.residual(u, f);
  if (st == CallbackStatus::recoverable) {
    s.last_inadmissible = true;
    ++s.inadmissible_count;
    return false;
  }
  if (st == CallbackStatus::unrecoverable) {
    s.user_unrecoverable = true;
    return false;
  }
  const auto fs = s.f_scale.span();
  inf = 0;
  real sum = 0;
  for (std::size_t i = 0; i < f.size(); ++i) {
    if (!std::isfinite(f[i])) {
      s.last_nonfinite = true;
      s.nonfinite_index = static_cast<index_t>(i);
      ++s.nonfinite_count;
      return false;
    }
    const real w = std::abs(fs[i] * f[i]);
    inf = std::max(inf, w);
    sum += w * w;
  }
  l2 = std::sqrt(sum);
  return true;
}

/// Plain path, every flag other than KIN_SUCCESS / KIN_INITIAL_GUESS_OK (PLAN.md D24, ADR 0024
/// §1): KINGetFuncNorm can be stale there (constraint path of KIN_STEP_LT_STPTOL, kinsol.c:1338,
/// :692; line search ended with lambda < lambda_min or cut by a constraint, KIN_LINESEARCH_NONCONV,
/// kinsol.c:1504-1508, :1634-1640), so F is evaluated once at the returned iterate and fnorm /
/// fnorm_inf are taken from it. If that evaluation fails, the norms are NaN and classify()
/// reports the status of that failure. Not done when the residual is known not to be evaluable
/// or must not be called again (failed first evaluation, user `unrecoverable`, setup/memory
/// errors): the norms are NaN there. Newton strategies only: in Strategy::fixed_point the
/// callback is the map G, not a residual F, and KINSOL's norm is that of the last update.
void recompute_norms(Impl& s, std::span<const real> u, SolveResult& r) {
  s.recompute_failed = false;
  s.norms_skipped = false;
  if (!s.newton() || r.flag == KIN_SUCCESS || r.flag == KIN_INITIAL_GUESS_OK) return;
  SolveStats& st = r.stats;
  const real nan = std::numeric_limits<real>::quiet_NaN();
  if (s.first_eval_failed || s.user_unrecoverable || r.flag == KIN_ILL_INPUT ||
      r.flag == KIN_MEM_FAIL || r.flag == KIN_NO_MALLOC) {
    st.fnorm = nan;
    st.fnorm_inf = nan;
    s.norms_skipped = true;
    return;
  }
  // The KINSOL-side diagnostics that classify() reads; restored if the evaluation succeeds.
  const bool nonfinite = s.last_nonfinite;
  const bool inadmissible = s.last_inadmissible;
  const index_t bad = s.nonfinite_index;
  std::vector<real> f(u.size());
  real inf = 0, l2 = 0;
  if (eval_true(s, u, f, st, inf, l2)) {
    st.fnorm = l2;
    st.fnorm_inf = inf;
    s.last_nonfinite = nonfinite;
    s.last_inadmissible = inadmissible;
    s.nonfinite_index = bad;
  } else {
    st.fnorm = nan;
    st.fnorm_inf = nan;
    s.recompute_failed = true;
  }
}

/// Classification of a plain KINSol outcome (PLAN.md D24, ADR 0024 §1). A solve is converged
/// iff KINSOL's own test ||f_scale F(u)||_inf <= fnorm_tol holds at the returned iterate and the
/// flag is non-negative. KIN_SUCCESS / KIN_INITIAL_GUESS_OK: KINSOL evaluated that test at the
/// returned iterate. KIN_STEP_LT_STPTOL: the norms were recomputed at the returned iterate
/// (recompute_norms); KINGetFuncNorm is not used, because on the constraint path it is -1 or
/// belongs to the previous iterate (kinsol.c:459, :692, :1338-1342) and it is the L2 norm.
/// A failed test after a full Newton step is `step_tolerance`, after a shortened step `stalled`.
void classify(const Impl& s, SolveResult& r) {
  const SolveStats& st = r.stats;
  // NaN norms that were not recomputed (norms_skipped) say nothing about the residual.
  const bool finite = std::isfinite(st.fnorm) || s.norms_skipped;
  std::string detail;
  if (s.recompute_failed) {
    // The evaluation at the returned iterate failed: report the status of that failure.
    r.status = s.last_nonfinite      ? SolveStatus::nonfinite_residual
               : s.last_inadmissible ? SolveStatus::inadmissible_state
                                     : SolveStatus::failed;
  } else if (r.flag == KIN_SUCCESS || r.flag == KIN_INITIAL_GUESS_OK) {
    r.status = finite ? SolveStatus::converged : SolveStatus::nonfinite_residual;
  } else if (r.flag == KIN_STEP_LT_STPTOL) {
    r.status = st.fnorm_inf <= r.fnorm_tol ? SolveStatus::converged
               : s.last_step_full          ? SolveStatus::step_tolerance
                                           : SolveStatus::stalled;
  } else if (s.last_nonfinite || !finite) {
    r.status = SolveStatus::nonfinite_residual;
  } else if (s.last_inadmissible) {
    r.status = SolveStatus::inadmissible_state;
  } else if (r.flag == KIN_LSETUP_FAIL ||
             (s.last_prec_nonfinite &&
              (r.flag == KIN_LINSOLV_NO_RECOVERY || r.flag == KIN_LSOLVE_FAIL))) {
    r.status = SolveStatus::preconditioner_failed;
  } else {
    r.status = SolveStatus::failed;
  }
  if (r.status == SolveStatus::nonfinite_residual && s.nonfinite_index >= 0) {
    detail = "non-finite residual component " + std::to_string(s.nonfinite_index) + " (" +
             std::to_string(s.nonfinite_count) + " evaluation(s) rejected)";
    r.nonfinite_index = s.nonfinite_index;
  } else if (r.status == SolveStatus::nonfinite_residual) {
    r.nonfinite_index = s.nonfinite_index;
  } else if (r.status == SolveStatus::inadmissible_state) {
    detail = "residual flagged the state inadmissible (" + std::to_string(s.inadmissible_count) +
             " evaluation(s))";
  } else if (r.status == SolveStatus::preconditioner_failed && r.failed_block >= 0) {
    detail = std::string(to_string(r.failed_block_health)) + " element block " +
             std::to_string(r.failed_block);
  } else if (r.status == SolveStatus::preconditioner_failed) {
    detail = "non-finite preconditioner solve (" + std::to_string(s.nonfinite_prec) + " rejected)";
  } else if (r.status == SolveStatus::failed && s.recompute_failed) {
    detail = "residual not evaluable at the returned iterate";
  } else if (r.status == SolveStatus::stalled || r.status == SolveStatus::step_tolerance) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "%.3e > fnorm_tol = %.3e", st.fnorm_inf, r.fnorm_tol);
    detail = std::string(r.status == SolveStatus::stalled ? "shortened" : "full Newton") +
             " step below scaled_step_tol with ||f_scale F||_inf = " + buf;
  } else if (r.status == SolveStatus::converged && r.flag == KIN_STEP_LT_STPTOL) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "%.3e <= fnorm_tol = %.3e", st.fnorm_inf, r.fnorm_tol);
    detail = std::string("residual test passed at the returned iterate, ||f_scale F||_inf = ") + buf;
  }
  r.message = std::string(to_string(r.status)) + " [" + flag_name(r.flag) + "]";
  if (!detail.empty()) r.message += ": " + detail;
  if (r.flag < 0 && !s.ctx->last_error().empty()) r.message += "; " + s.ctx->last_error();
}

bool step_flag_ok(int flag) {
  return flag == KIN_SUCCESS || flag == KIN_INITIAL_GUESS_OK || flag == KIN_MAXITER_REACHED ||
         flag == KIN_STEP_LT_STPTOL;
}

/// Pseudo-transient continuation, see PtcOptions. Fills r (status, message,
/// stats.ptc_*). u holds the starting point and the final iterate.
void run_ptc(Impl& s, std::span<real> u, SolveResult& r, SolveStats& acc) {
  const PtcOptions& po = s.opt.ptc;
  const auto n = u.size();
  const real tol = r.fnorm_tol;
  const auto us = s.u_scale.span();
  std::vector<real> f(n), usave(n), upol(n);
  const std::vector<real>& mass = s.ptc_mass;
  s.first_eval_failed = false;
  s.last_prec_nonfinite = false;
  r.used_ptc = true;

  real finf = 0, f2 = 0;
  const real nan = std::numeric_limits<real>::quiet_NaN();
  auto fail_at_eval = [&] {
    r.status = s.last_nonfinite ? SolveStatus::nonfinite_residual
               : s.last_inadmissible ? SolveStatus::inadmissible_state
                                     : SolveStatus::failed;
    r.nonfinite_index = r.status == SolveStatus::nonfinite_residual ? s.nonfinite_index : -1;
  };
  if (!eval_true(s, u, f, acc, finf, f2)) {
    fail_at_eval();
    acc.fnorm = nan;
    acc.fnorm_inf = nan;
    r.flag = KIN_FIRST_SYSFUNC_ERR;
    r.message = std::string(to_string(r.status)) + ": pseudo-transient continuation cannot start, "
                "the residual is not evaluable at the starting point";
    return;
  }
  acc.fnorm = f2;
  acc.fnorm_inf = finf;
  // ADR 0024 §1: an initial-guess return only for KINSOL's own test (kinsol.c:1186, factor
  // 0.01); between 0.01 tol and tol the start is converged with zero steps, not an IG return.
  if (finf <= kinsol_initial_guess_factor * tol) {
    ++acc.initial_guess_returns;
    r.status = SolveStatus::converged;
    r.flag = KIN_INITIAL_GUESS_OK;
    r.message = "converged [KIN_INITIAL_GUESS_OK]: residual already below 0.01 fnorm_tol";
    return;
  }
  if (finf <= tol) {
    r.status = SolveStatus::converged;
    r.flag = KIN_SUCCESS;
    r.message = "converged [KIN_SUCCESS]: pseudo-transient continuation started below fnorm_tol "
                "(0 steps)";
    return;
  }

  real uinf = 0;
  for (std::size_t i = 0; i < n; ++i) uinf = std::max(uinf, std::abs(us[i] * u[i]));
  real dt = po.initial_dt > 0 ? po.initial_dt : std::max(real{1}, uinf) / std::max(finf, real{1e-300});
  dt = std::min(dt, po.max_dt);

  real polish_ref = f2;
  long rejections = 0;
  int last_flag = KIN_SUCCESS;
  std::string why = "max_steps reached";
  auto summary = [&] {
    char buf[160];
    std::snprintf(buf, sizeof buf, "%ld step(s), %ld rejected, %ld polish attempt(s), dt = %.3e",
                  acc.ptc_steps, acc.ptc_rejected_steps, acc.ptc_polish_attempts, dt);
    return std::string(buf);
  };
  while (acc.ptc_steps < po.max_steps) {
    const real f2_prev = f2;
    const real finf_prev = finf;
    std::copy(u.begin(), u.end(), usave.begin());
    s.uref.assign(usave);
    auto sh = s.shift.span();
    for (std::size_t i = 0; i < n; ++i) sh[i] = mass[i] / dt;
    s.ptc_active = true;
    last_flag = run_kinsol(s, u, KIN_LINESEARCH, po.inner_iterations, acc);
    s.ptc_active = false;
    bool accept = step_flag_ok(last_flag);
    if (accept) accept = eval_true(s, u, f, acc, finf, f2);
    if (!accept) {
      std::copy(usave.begin(), usave.end(), u.begin());
      f2 = f2_prev;
      finf = finf_prev;
      ++acc.ptc_rejected_steps;
      if (++rejections > po.max_rejections) {
        why = "too many consecutive rejected steps";
        break;
      }
      dt *= po.reject_shrink;
      continue;
    }
    rejections = 0;
    ++acc.ptc_steps;
    acc.ptc_final_dt = dt;
    acc.fnorm = f2;
    acc.fnorm_inf = finf;
    if (finf <= tol) {
      r.status = SolveStatus::converged;
      r.flag = KIN_SUCCESS;
      r.message = "converged [KIN_SUCCESS] by pseudo-transient continuation: " + summary();
      return;
    }
    if (f2 <= po.polish_reduction * polish_ref) {
      polish_ref = f2;
      ++acc.ptc_polish_attempts;
      std::copy(u.begin(), u.end(), upol.begin());
      const int pf = run_kinsol(s, u, kin_strategy(s.opt.strategy), po.polish_iterations, acc);
      bool done = false;
      if (pf == KIN_SUCCESS || pf == KIN_INITIAL_GUESS_OK) {
        done = eval_true(s, u, f, acc, finf, f2) && finf <= tol;
      }
      if (done) {
        acc.fnorm = f2;
        acc.fnorm_inf = finf;
        r.status = SolveStatus::converged;
        r.flag = pf;
        r.message = "converged [" + flag_name(pf) + "] by pseudo-transient continuation + Newton polish: " +
                    summary();
        return;
      }
      std::copy(upol.begin(), upol.end(), u.begin());
      if (!eval_true(s, u, f, acc, finf, f2)) {  // restore f2 (cannot fail: upol was just evaluated)
        why = "residual not evaluable after a failed polish";
        break;
      }
    }
    const real ratio = std::clamp(f2_prev / std::max(f2, real{1e-300}), po.min_dt_ratio, po.max_dt_growth);
    dt = std::min(dt * ratio, po.max_dt);
    acc.ptc_final_dt = dt;
  }
  acc.fnorm = f2;
  acc.fnorm_inf = finf;
  r.status = SolveStatus::failed;
  r.flag = why == "max_steps reached" ? KIN_MAXITER_REACHED : last_flag;
  char buf[96];
  std::snprintf(buf, sizeof buf, "||f_scale F||_inf = %.3e > fnorm_tol = %.3e", finf, tol);
  r.message = "failed [" + flag_name(r.flag) + "]: pseudo-transient continuation did not converge (" +
              why + "; " + summary() + "; " + buf + ")";
}

}  // namespace

SolveResult KinsolSolver::solve(std::span<real> u) {
  expects(impl_ != nullptr, "KinsolSolver::solve: moved-from solver");
  Impl& s = *impl_;
  expects(u.size() == static_cast<std::size_t>(s.prob.size), "KinsolSolver::solve: u.size()");
  s.pending = nullptr;
  s.ptc_active = false;
  s.evaluations = 0;
  s.call_evaluations = 0;
  s.nonfinite_count = 0;
  s.inadmissible_count = 0;
  s.nonfinite_prec = 0;
  s.last_nonfinite = false;
  s.last_inadmissible = false;
  s.last_prec_nonfinite = false;
  s.first_eval_failed = false;
  s.user_unrecoverable = false;
  s.recompute_failed = false;
  s.norms_skipped = false;
  s.nonfinite_index = -1;
  s.max_pivot_ratio = 0;
  s.min_rcond = -1;
  s.budget_count = 0;
  s.budget_stop = false;
  s.ctx->clear_last_error();

  if (s.prob.scaling) {
    s.prob.scaling(u, s.u_scale.span(), s.f_scale.span());
    validate_scale(s.u_scale.span(), u.size(), "scaling hook: u_scale size");
    validate_scale(s.f_scale.span(), u.size(), "scaling hook: f_scale size");
  }
  if (s.newton() && s.opt.ptc.mode != PtcMode::off) {
    s.ptc_mass.resize(u.size());
    if (!s.opt.ptc.mass.empty()) {
      std::copy(s.opt.ptc.mass.begin(), s.opt.ptc.mass.end(), s.ptc_mass.begin());
    } else {
      const auto us = s.u_scale.span();
      const auto fs = s.f_scale.span();
      for (std::size_t i = 0; i < u.size(); ++i) s.ptc_mass[i] = us[i] / fs[i];
    }
    if (s.prob.ptc_mass) s.prob.ptc_mass(u, s.ptc_mass);
    validate_scale(s.ptc_mass, u.size(), "ptc mass: size");
  }
  // Settings adaptable between solves (zero selects the KINSOL default).
  check(KINSetFuncNormTol(s.kmem, s.opt.fnorm_tol > 0 ? s.opt.fnorm_tol : 0.0), "KINSetFuncNormTol",
        *s.ctx);
  check(KINSetScaledStepTol(s.kmem, s.opt.scaled_step_tol > 0 ? s.opt.scaled_step_tol : 0.0),
        "KINSetScaledStepTol", *s.ctx);

  SolveResult r;
  r.fnorm_tol = s.opt.fnorm_tol > 0 ? s.opt.fnorm_tol : std::cbrt(SUN_UNIT_ROUNDOFF);  // KINSOL default
  SolveStats acc;

  const PtcOptions& po = s.opt.ptc;
  const bool ptc_on = s.newton() && po.mode != PtcMode::off;
  std::vector<real> u0;
  if (ptc_on && po.mode == PtcMode::fallback && po.restart_from_initial_guess) {
    u0.assign(u.begin(), u.end());
  }

  std::string first_message;
  bool run_plain = !ptc_on || po.mode == PtcMode::fallback;
  if (run_plain) {
    // PreconditionerReuse::refresh_on_failure: keep the initial guess while factors are held.
    const bool may_retry = s.newton() && s.has_prec() && s.opt.reuse.hold &&
                           s.opt.reuse.refresh_on_failure && s.prec_valid;
    if (may_retry) s.u_start.assign(u.begin(), u.end());
    auto attempt = [&] {
      r.flag = run_kinsol(s, u, kin_strategy(s.opt.strategy), s.opt.max_iterations, acc);
      r.stats = acc;
      recompute_norms(s, u, r);
      acc.residual_evaluations = r.stats.residual_evaluations;
      r.stats.budget_refreshes = acc.budget_refreshes = s.budget_count;
      finish_stats(s, r);
      classify(s, r);
    };
    attempt();
    const bool held = s.call_held;
    if (may_retry && held && !r.converged() && !s.user_unrecoverable && !s.first_eval_failed &&
        r.flag != KIN_ILL_INPUT && r.flag != KIN_MEM_FAIL) {
      // Level 1 of ADR 0052 §5: refresh at the initial guess and solve again, once.
      const std::string held_message = r.message;
      std::copy(s.u_start.begin(), s.u_start.end(), u.begin());
      s.prec_valid = false;
      s.last_nonfinite = false;
      s.last_inadmissible = false;
      s.last_prec_nonfinite = false;
      s.nonfinite_index = -1;
      ++acc.failure_refreshes;
      attempt();
      r.message += "; repeated with a fresh preconditioner after: " + held_message;
    }
    first_message = r.message;
  }

  const bool eligible = !run_plain || (!r.converged() && !s.user_unrecoverable &&
                                       !s.first_eval_failed && r.flag != KIN_ILL_INPUT &&
                                       r.flag != KIN_MEM_FAIL);
  if (ptc_on && eligible) {
    if (!u0.empty()) std::copy(u0.begin(), u0.end(), u.begin());
    run_ptc(s, u, r, acc);
    acc.budget_refreshes = s.budget_count;
    r.stats = acc;
    finish_stats(s, r);
    if (!first_message.empty()) r.message += "; line search first: " + first_message;
  }
  if (r.flag < 0 && !s.ctx->last_error().empty() && ptc_on && r.used_ptc) {
    r.message += "; " + s.ctx->last_error();
  }
  return r;
}

void KinsolSolver::set_fnorm_tol(real tol) { impl_->opt.fnorm_tol = tol; }
void KinsolSolver::set_scaled_step_tol(real tol) { impl_->opt.scaled_step_tol = tol; }
void KinsolSolver::set_max_newton_step(real max_step) { impl_->opt.max_newton_step = max_step; }
void KinsolSolver::set_max_iterations(long n) {
  expects(n > 0, "KinsolSolver::set_max_iterations: n > 0");
  impl_->opt.max_iterations = n;
}
void KinsolSolver::set_u_scale(std::span<const real> scale) {
  Impl& s = *impl_;
  validate_scale(scale, static_cast<std::size_t>(s.prob.size), "set_u_scale: size");
  s.opt.u_scale.assign(scale.begin(), scale.end());
  if (scale.empty()) s.u_scale.fill(1.0); else s.u_scale.assign(scale);
}
void KinsolSolver::set_f_scale(std::span<const real> scale) {
  Impl& s = *impl_;
  validate_scale(scale, static_cast<std::size_t>(s.prob.size), "set_f_scale: size");
  s.opt.f_scale.assign(scale.begin(), scale.end());
  if (scale.empty()) s.f_scale.fill(1.0); else s.f_scale.assign(scale);
}
void KinsolSolver::set_ptc(const PtcOptions& ptc) {
  validate_ptc(ptc);
  expects(ptc.mass.empty() || ptc.mass.size() == static_cast<std::size_t>(impl_->prob.size),
          "KinsolSolver::set_ptc: mass size");
  expects(ptc.mode == PtcMode::off || impl_->newton(),
          "KinsolSolver::set_ptc: pseudo-transient needs a Newton strategy");
  impl_->opt.ptc = ptc;
}
void KinsolSolver::set_block_lu(const BlockLuOptions& opt) { impl_->opt.block_lu = opt; }
void KinsolSolver::set_reuse(const PreconditionerReuse& reuse) {
  expects(reuse.krylov_budget >= 0, "KinsolSolver::set_reuse: krylov_budget >= 0");
  impl_->opt.reuse = reuse;
}
void KinsolSolver::invalidate_preconditioner() noexcept {
  if (impl_) impl_->prec_valid = false;
}
bool KinsolSolver::holds_preconditioner() const noexcept {
  const Impl& s = *impl_;
  return s.newton() && s.has_prec() && s.opt.reuse.hold && s.prec_valid;
}

const char* to_string(SolveStatus s) noexcept {
  switch (s) {
    case SolveStatus::converged: return "converged";
    case SolveStatus::step_tolerance: return "step_tolerance";
    case SolveStatus::stalled: return "stalled";
    case SolveStatus::nonfinite_residual: return "nonfinite_residual";
    case SolveStatus::preconditioner_failed: return "preconditioner_failed";
    case SolveStatus::inadmissible_state: return "inadmissible_state";
    case SolveStatus::failed: return "failed";
  }
  return "unknown";
}

void SolveResult::throw_if_failed() const {
  if (!converged()) throw SolverError(flag, "KINSOL did not converge: " + message);
}

}  // namespace stdg::solver
