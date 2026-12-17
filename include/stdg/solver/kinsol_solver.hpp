#pragma once
// Matrix-free Newton-Krylov / Anderson fixed-point solver on top of SUNDIALS
// KINSOL. Owner: WP L0-C.
//
// References:
//  - D.A. Knoll, D.E. Keyes, Jacobian-free Newton-Krylov methods: a survey of
//    approaches and applications, J. Comput. Phys. 193 (2004) 357-397.
//  - H.F. Walker, P. Ni, Anderson acceleration for fixed-point iterations,
//    SIAM J. Numer. Anal. 49 (2011) 1715-1735.
//  - A.C. Hindmarsh et al., SUNDIALS: Suite of nonlinear and
//    differential/algebraic equation solvers, ACM Trans. Math. Softw. 31 (2005)
//    363-396.

#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/solver/block_jacobi.hpp"
#include "stdg/solver/context.hpp"

namespace stdg::solver {

/// Return value of every user callback (maps to the SUNDIALS convention
/// 0 / >0 / <0). `recoverable` lets KINSOL retry, e.g. with a shorter step when
/// the residual is undefined at the trial point. For the residual callback
/// `inadmissible` is the same value under a more telling name: "the state u
/// is outside the physical/model domain" (negative alpha or density, surrogate
/// argument out of range). KINSOL's reaction, verified in the pinned SUNDIALS
/// v7.9.0 (src/kinsol/kinsol.c, KINFullNewton/KINLineSearch):
///  - at the first evaluation of a solve (initial guess): the solve ends
///    (KIN_FIRST_SYSFUNC_ERR; the wrapper reports `inadmissible_state`);
///  - at the *full* Newton step u + p (both strategies): the step is halved and
///    the residual re-evaluated, at most MAX_RECVR = 5 times (steps p, p/2, ...,
///    p/32), then KIN_REPTD_SYSFUNC_ERR;
///  - at the later *trial* points of the line-search backtracking/expansion
///    loops (step length lambda < 1 or > 1, after a feasible full step was
///    found): NOT recoverable; KINSOL returns KIN_SYSFUNC_FAIL. A residual that
///    can be inadmissible only for a part of the segment [u, u+p] must be
///    protected by `KinsolOptions::constraints` or by the pseudo-transient
///    fallback (KinsolOptions::ptc), which shortens the pseudo time step;
///  - inside a finite-difference J*v: the Krylov solve fails recoverably and
///    KINSOL rebuilds the preconditioner once, then gives up
///    (KIN_LINSOLV_NO_RECOVERY).
/// A callback may also throw: the
/// exception is caught at the C boundary, KINSOL is stopped with an
/// unrecoverable flag, and the exception is rethrown from KinsolSolver::solve.
/// In Strategy::fixed_point a `recoverable` residual is treated as
/// unrecoverable (KINSOL's fixed-point loop ignores positive returns).
enum class CallbackStatus : int {
  ok = 0,
  recoverable = 1,
  inadmissible = 1,  ///< alias of `recoverable` for the residual: state outside the model domain
  unrecoverable = -1,
};

/// Description of the nonlinear system F(u) = 0 (Newton strategies) or of the
/// fixed-point map u = G(u) (Strategy::fixed_point). All spans view KINSOL's
/// vectors directly (no copies); they are valid only during the call.
struct NonlinearProblem {
  using Residual = std::function<CallbackStatus(std::span<const real> u, std::span<real> f)>;
  using BlockJacobian = std::function<CallbackStatus(std::span<const real> u,
                                                     std::span<const real> f, BlockJacobi& P)>;
  using PrecSetup = std::function<CallbackStatus(std::span<const real> u, std::span<const real> f)>;
  using PrecSolve = std::function<CallbackStatus(std::span<const real> u, std::span<const real> f,
                                                 std::span<real> v)>;
  /// Element-local alternative to BlockJacobian: called once per block e (in
  /// order) with the zeroed row-major block B (size block_sizes[e]^2). Allows
  /// element-local assembly and, later, colored finite-difference blocks.
  using BlockJacobianElement = std::function<CallbackStatus(
      index_t e, std::span<const real> u, std::span<const real> f, std::span<real> B)>;
  /// Preconditioner setup that is told about the pseudo-transient shift: during
  /// a pseudo-transient step the system matrix is J(u) + diag(shift), and
  /// `shift` holds that diagonal (empty outside pseudo-transient steps).
  using PrecSetupShifted = std::function<CallbackStatus(
      std::span<const real> u, std::span<const real> f, std::span<const real> shift)>;
  /// Called at the start of every solve (before the first residual evaluation)
  /// to (re)compute the scaling vectors from the initial guess; both spans hold
  /// the current scales and may be overwritten (all entries must stay > 0).
  using ScalingHook = std::function<void(std::span<const real> u0, std::span<real> u_scale,
                                         std::span<real> f_scale)>;
  using JacTimesVec = std::function<CallbackStatus(std::span<const real> u, std::span<const real> v,
                                                   std::span<real> jv, bool new_u)>;
  /// Called at the start of every solve, after the scaling hook, to (re)compute the diagonal
  /// pseudo-transient mass matrix M from the initial guess. `mass` is preset to the value
  /// that would be used otherwise (PtcOptions::mass, or u_scale/f_scale); all entries must
  /// stay > 0 and finite. PLAN.md D17: M = diag(T/U) (stdg/solver/scaling.hpp).
  using PtcMassHook = std::function<void(std::span<const real> u0, std::span<real> mass)>;

  /// Number of unknowns.
  index_t size = 0;

  /// Required. Newton: f <- F(u). Fixed point: f <- G(u). The wrapper scans f
  /// after every `ok` return: NaN/Inf entries turn the evaluation into a
  /// `recoverable` failure (KINSOL shortens the step), or `unrecoverable` for
  /// the first evaluation of a solve (nothing to step back to).
  Residual residual;

  /// Optional element-block-Jacobi preconditioner. `block_sizes` partitions the
  /// unknowns into contiguous blocks (sum == size). At each preconditioner
  /// setup the wrapper zeroes all blocks, calls `block_jacobian(u, F(u), P)`,
  /// which must fill P.block(e) with (an approximation of) the diagonal block
  /// dF_e/du_e, and then LU-factorizes every block (own dense LU, partial
  /// pivoting). A singular block makes the setup fail; KINSOL then stops with
  /// KIN_LSETUP_FAIL, reported in SolveResult.
  /// `block_jacobian_element` is the per-block form (exactly one of the two may
  /// be given). Besides the singularity test, every factorized block is checked
  /// for conditioning (KinsolOptions::block_lu), and the result of every
  /// preconditioner solve for NaN/Inf: a non-finite P^{-1}v is returned to
  /// KINSOL as a recoverable failure, so that it rebuilds the preconditioner
  /// once (KINLinSolDrv) before giving up with KIN_LINSOLV_NO_RECOVERY.
  std::vector<index_t> block_sizes;
  BlockJacobian block_jacobian;
  BlockJacobianElement block_jacobian_element;

  /// Optional general right preconditioner (mutually exclusive with the block
  /// hooks): setup at (u, F(u)); solve v <- P^{-1} v in place. This is the hook
  /// for a user-supplied factorization (e.g. the block-tridiagonal line solve).
  /// Give `prec_setup_shifted` instead of (or in addition to) `prec_setup` if
  /// the preconditioner should include the pseudo-transient diagonal; when it
  /// is set it is always used in place of `prec_setup`. A non-finite result of
  /// `prec_solve` is treated like a recoverable failure of the callback.
  PrecSetup prec_setup;
  PrecSetupShifted prec_setup_shifted;
  PrecSolve prec_solve;

  /// Optional scaling hook, see ScalingHook.
  ScalingHook scaling;

  /// Optional pseudo-transient mass hook, see PtcMassHook (used only when PTC runs).
  PtcMassHook ptc_mass;

  /// Optional exact Jacobian-vector product jv <- F'(u) v. If absent, KINSOL's
  /// internal first-order difference quotient is used (JFNK). `new_u` is true
  /// on the first call after u changed (cache Jacobian data then). Supply the
  /// Jacobian of F only: the wrapper adds the pseudo-transient shift itself.
  JacTimesVec jac_times_vec;
};

enum class Strategy {
  newton,       ///< inexact Newton, full steps (KIN_NONE)
  line_search,  ///< inexact Newton with backtracking line search (KIN_LINESEARCH)
  fixed_point,  ///< fixed-point iteration u <- G(u), optionally Anderson-accelerated (KIN_FP)
};

enum class KrylovMethod {
  spgmr,   ///< restarted GMRES
  spfgmr,  ///< flexible GMRES (preconditioner may vary between Krylov iterations)
};

/// Values for KinsolOptions::constraints (KINSetConstraints convention).
namespace constraint {
inline constexpr real none = 0.0;
inline constexpr real nonnegative = 1.0;   ///< u_i >= 0
inline constexpr real nonpositive = -1.0;  ///< u_i <= 0
inline constexpr real positive = 2.0;      ///< u_i > 0
inline constexpr real negative = -2.0;     ///< u_i < 0
}  // namespace constraint

/// Pseudo-transient continuation (PTC), the globalization fallback of
/// PLAN.md: when the line search fails, follow the flow du/dtau = -F(u) with
/// backward-Euler steps of size dt_k,
///     F(u) + M (u - u_k) / dt_k = 0,   M = diag(u_scale_i / f_scale_i) by default,
/// (M makes the pseudo-time derivative consistent with the scaled variables
/// D_u u and scaled residual D_f F; PtcOptions::mass or NonlinearProblem::ptc_mass
/// replace it, e.g. by diag(T/U) of PLAN.md D17), each solved approximately by a few
/// KINSOL line-search Newton iterations, and adapt dt_k by switched evolution
/// relaxation (SER, Kelley & Keyes 1998): dt_{k+1} = dt_k ||F(u_k)|| / ||F(u_{k+1})||
/// within [dt_min_ratio, dt_max_ratio] * dt_k. As dt grows the shift vanishes
/// and the iteration becomes Newton's method. After every decade of residual
/// reduction plain Newton (line search) is tried again from the PTC iterate
/// ("polish"); a failed polish leaves the PTC iterate untouched.
enum class PtcMode {
  off,       ///< no PTC (default)
  fallback,  ///< plain line-search Newton first; PTC from the initial guess if that fails
  only,      ///< PTC from the start
};

struct PtcOptions {
  PtcMode mode = PtcMode::off;
  /// First pseudo time step; <= 0: automatic,
  /// max(1, ||D_u u0||_inf) / max(||D_f F(u0)||_inf, tiny).
  real initial_dt = 0.0;
  real max_dt = 1e12;           ///< dt never exceeds this
  real max_dt_growth = 100.0;   ///< SER growth cap per step (> 1)
  real min_dt_ratio = 0.1;      ///< SER shrink cap per step (in (0, 1])
  real reject_shrink = 0.25;    ///< dt factor after a rejected step (in (0, 1))
  long max_steps = 200;         ///< accepted pseudo-time steps
  long max_rejections = 20;     ///< consecutive rejected steps before giving up
  long inner_iterations = 5;    ///< Newton iterations per pseudo-time step
  long polish_iterations = 10;  ///< Newton iterations per polish attempt
  real polish_reduction = 0.1;  ///< try a polish after the residual dropped by this factor
  /// In `fallback` mode restart the PTC from the initial guess (true) or from
  /// the last iterate of the failed line search.
  bool restart_from_initial_guess = true;
  /// Diagonal mass matrix M (empty: u_scale / f_scale). Size of the problem, entries > 0 and
  /// finite. NonlinearProblem::ptc_mass, if set, overrides it at every solve.
  std::vector<real> mass;
};

/// Reuse of the preconditioner factorization across Newton iterations and across solves
/// (WP-PERF, issues #108, #139, #154; ADR 0052 §4, §5 level 0 and 1). J v is not affected: only
/// the preconditioner is lagged, so a converged solve passes the same KINSOL test (D16, D24 §1).
/// Every member is a path parameter (D24 §2): it changes the work, never which iterate is
/// accepted. Every refresh rule is counted, none is a tolerance. Defaults reproduce the
/// behaviour without reuse. KINSOL's own refresh rules apply in every mode: a setup every
/// `max_setup_calls` iterations, after a scaled step longer than 1.5, after a too-small step or a
/// failed linear solve on a stale preconditioner (kinsol.c KINLinSolDrv, KINStop).
struct PreconditionerReuse {
  /// Start the next solve with the factors of the last setup (KINSetNoInitSetup), when that
  /// setup succeeded without a pseudo-transient shift and KinsolSolver::invalidate_preconditioner()
  /// was not called since. false: KINSOL sets the preconditioner up at the start of every solve.
  bool hold = false;
  /// Counted refresh rule (0 = off). A linear solve on a stale preconditioner (not set up in the
  /// current Newton iteration, e.g. held from an earlier solve) may apply it at most
  /// `krylov_budget + 1` times, that is `krylov_budget` GMRES iterations plus the application
  /// that forms the solution (right preconditioning). The next application returns a recoverable
  /// failure, and KINSOL sets the preconditioner up at the current iterate and repeats the linear
  /// solve (KINLinSolDrv). A linear solve on a preconditioner set up in the same Newton
  /// iteration is not limited.
  long krylov_budget = 0;
  /// A solve that started on held factors and is not converged is repeated once from the same
  /// initial guess with a preconditioner set up at that guess (before any pseudo-transient
  /// fallback). Counted in SolveStats::failure_refreshes.
  bool refresh_on_failure = true;
};

struct KinsolOptions {
  Strategy strategy = Strategy::line_search;

  // --- Krylov (Newton strategies only) ---
  KrylovMethod krylov = KrylovMethod::spgmr;
  int krylov_max_dim = 30;      ///< Krylov subspace dimension before restart (maxl)
  int krylov_max_restarts = 5;  ///< GMRES restarts
  /// Max nonlinear iterations between preconditioner setups (KINSetMaxSetupCalls;
  /// 1 = rebuild every Newton iteration; KINSOL default 10).
  long max_setup_calls = 10;
  /// Constant forcing term eta (KIN_ETACONSTANT); <= 0 selects Eisenstat-Walker
  /// choice 1 (KINSOL default).
  real eta_constant = 0.0;
  /// Max scaled Newton step length ||D_u p||_2 (KINSetMaxNewtonStep).
  /// <= 0 selects the wrapper default, set before every solve:
  ///   1000 * max(||D_u u0||_2, sqrt(size)),
  /// i.e. KINSOL's 1000 ||D_u u0||_2 but never smaller than for a scaled
  /// initial guess of O(1) per component. (KINSOL's own default
  /// max(1000 ||D_u u0||_2, 1) caps every step at length 1 for u0 = 0.)
  real max_newton_step = 0.0;

  // --- Fixed point / Anderson acceleration ---
  long anderson_depth = 0;        ///< m in Anderson(m); 0 = plain fixed point
  real anderson_damping = 1.0;    ///< beta in (0,1] (KINSetDampingAA)
  long anderson_delay = 0;        ///< plain FP iterations before AA starts
  real fixed_point_damping = 1.0; ///< damping of the plain FP update (KINSetDamping)

  // --- Common ---
  long max_iterations = 200;
  /// Stopping test ||f_scale * F(u)||_inf <= fnorm_tol; <= 0: KINSOL default (uround^(1/3)).
  real fnorm_tol = 0.0;
  /// Scaled step tolerance; <= 0: KINSOL default (uround^(2/3)).
  real scaled_step_tol = 0.0;
  /// Diagonal scalings (empty = all ones). u_scale should make D_u u O(1),
  /// f_scale should make D_f F(u) O(1) away from the solution.
  std::vector<real> u_scale;
  std::vector<real> f_scale;
  /// Inequality constraints per unknown (empty = none), see namespace
  /// constraint. Newton strategies only; the initial guess must satisfy them.
  std::vector<real> constraints;

  /// Conditioning safeguards of the element-block LU (block-Jacobi only).
  BlockLuOptions block_lu;

  /// Pseudo-transient continuation fallback (Newton strategies only).
  PtcOptions ptc;

  /// Preconditioner reuse across Newton iterations and solves (Newton strategies with a
  /// preconditioner only; ignored otherwise).
  PreconditionerReuse reuse;
};

/// Counters of one KinsolSolver::solve call.
struct SolveStats {
  long nonlinear_iterations = 0;    ///< KINGetNumNonlinSolvIters
  long residual_evaluations = 0;    ///< KINGetNumFuncEvals (excl. difference-quotient J*v)
  long linear_iterations = 0;       ///< KINGetNumLinIters (Krylov iterations)
  long linear_residual_evaluations = 0;  ///< KINGetNumLinFuncEvals (DQ J*v residuals)
  long linear_convergence_failures = 0;  ///< KINGetNumLinConvFails
  long preconditioner_setups = 0;   ///< KINGetNumPrecEvals
  long preconditioner_solves = 0;   ///< KINGetNumPrecSolves
  long jac_times_vec_evaluations = 0;  ///< KINGetNumJtimesEvals (all J*v, DQ or user)
  long backtracks = 0;              ///< KINGetNumBacktrackOps
  long beta_condition_failures = 0; ///< KINGetNumBetaCondFails
  long nonfinite_residuals = 0;     ///< residual evaluations rejected for NaN/Inf entries
  long inadmissible_residuals = 0;  ///< residual evaluations the callback flagged recoverable/inadmissible
  long nonfinite_prec_solves = 0;   ///< preconditioner solves rejected for NaN/Inf results
  /// KINSOL returns without iterating (KIN_INITIAL_GUESS_OK: ||f_scale F(u0)||_inf <=
  /// 0.01 fnorm_tol, kinsol.c:1186), also counted for a PTC phase that starts with the same
  /// test passed; a PTC phase that starts between 0.01 fnorm_tol and fnorm_tol is `converged`
  /// with KIN_SUCCESS and zero steps and is not counted (ADR 0024 §1). A slab accepted this
  /// way did not move (PLAN.md D17, gate LM-3).
  long initial_guess_returns = 0;
  real max_block_pivot_ratio = 0.0; ///< worst max|U_ii|/min|U_ii| over all block setups (0: none)
  real min_block_rcond = -1.0;      ///< smallest block rcond estimate (-1: not estimated)
  // Pseudo-transient continuation (all 0 if it was not used).
  long ptc_steps = 0;               ///< accepted pseudo-time steps
  long ptc_rejected_steps = 0;      ///< rejected pseudo-time steps
  long ptc_polish_attempts = 0;     ///< plain Newton attempts from PTC iterates
  // Preconditioner reuse (PreconditionerReuse; all 0 without it).
  long held_starts = 0;        ///< KINSol calls that started on factors held from an earlier solve
  long budget_refreshes = 0;   ///< linear solves stopped by krylov_budget (each followed by a setup)
  long failure_refreshes = 0;  ///< solves repeated with a fresh setup after a failure on held factors
  real ptc_final_dt = 0.0;          ///< last pseudo time step size
  /// ||f_scale * F(u)||_2 at the returned iterate u. KIN_SUCCESS / KIN_INITIAL_GUESS_OK of a
  /// plain solve: KINGetFuncNorm (KINSOL evaluated F at u). Every other return, and every PTC
  /// result: recomputed from one evaluation of the unshifted F at the returned u (PLAN.md D24,
  /// ADR 0024 §1). NaN if that evaluation failed.
  real fnorm = 0.0;
  /// ||f_scale * F(u)||_inf at the returned iterate u, the norm of KINSOL's stopping test
  /// (kinsol.c:1849-1855). Recomputed as `fnorm` for every return other than KIN_SUCCESS /
  /// KIN_INITIAL_GUESS_OK; for those two it is the value KINSOL tested, not re-evaluated (-1:
  /// KINSOL does not export it; the test passed by definition). NaN if the evaluation failed.
  real fnorm_inf = -1.0;
  // All counters except `fnorm`, `fnorm_inf`, `max_block_pivot_ratio`, `min_block_rcond`
  // and `ptc_final_dt` are summed over every KINSOL call of the solve (the
  // line-search attempt, every PTC step and polish attempt).
};

/// Outcome of a solve, derived from the KINSOL flag and wrapper checks.
enum class SolveStatus {
  converged,              ///< KINSOL's residual test ||f_scale F(u)||_inf <= fnorm_tol holds at
                          ///< the returned iterate (PLAN.md D24, ADR 0024 §1): KIN_SUCCESS /
                          ///< KIN_INITIAL_GUESS_OK with finite residual, or KIN_STEP_LT_STPTOL
                          ///< whose iterate passes the test when F is evaluated there
  step_tolerance,         ///< KIN_STEP_LT_STPTOL, the iterate fails the residual test, and the
                          ///< last step was a full Newton step (no backtrack, no rejected
                          ///< evaluation, no constraints, not capped by max_newton_step).
                          ///< Not converged: converged() is false. The step test never
                          ///< certifies convergence (ADR 0024 §1).
  stalled,                ///< KIN_STEP_LT_STPTOL, the iterate fails the residual test, after a
                          ///< shortened step (cap, constraint, halving, backtrack)
  nonfinite_residual,     ///< residual had NaN/Inf entries KINSOL could not step around
  preconditioner_failed,  ///< preconditioner setup failed (singular/ill-conditioned element block)
                          ///< or its solve produced NaN/Inf that a rebuild did not cure
  inadmissible_state,     ///< the residual callback flagged the state inadmissible and KINSOL
                          ///< could not step around it (see CallbackStatus)
  failed,                 ///< any other KINSOL failure (max iterations, line search, ...)
};

[[nodiscard]] const char* to_string(SolveStatus s) noexcept;

struct SolveResult {
  SolveStatus status = SolveStatus::failed;
  int flag = 0;               ///< raw KINSol return flag
  std::string message;        ///< status, flag name, and diagnostic details
  real fnorm_tol = 0.0;       ///< effective stopping tolerance used (incl. KINSOL default)
  /// First rejected element block of the last preconditioner setup, or -1.
  index_t failed_block = -1;
  BlockHealth failed_block_health = BlockHealth::ok;  ///< why it was rejected
  /// True if the result comes from (or went through) the pseudo-transient fallback.
  bool used_ptc = false;
  /// First non-finite residual component of the last rejected evaluation, or -1.
  index_t nonfinite_index = -1;
  SolveStats stats;

  [[nodiscard]] bool converged() const noexcept {
    return status == SolveStatus::converged;
  }
  /// Throws SolverError if !converged().
  void throw_if_failed() const;
};

/// Error raised for invalid setup (SUNDIALS refused an option) or by
/// SolveResult::throw_if_failed().
class SolverError : public std::runtime_error {
public:
  SolverError(int flag, const std::string& what) : std::runtime_error(what), flag_(flag) {}
  [[nodiscard]] int flag() const noexcept { return flag_; }

private:
  int flag_;
};

/// KINSOL wrapper. Non-convergence is reported through SolveResult (it is an
/// expected outcome, e.g. to trigger a time-step reduction); invalid input and
/// SUNDIALS setup errors throw; exceptions thrown by callbacks are rethrown
/// unchanged after KINSol has returned. Not thread-safe; one solve at a time.
class KinsolSolver {
public:
  /// `ctx` must outlive the solver.
  KinsolSolver(Context& ctx, NonlinearProblem problem, KinsolOptions options = {});
  ~KinsolSolver();
  KinsolSolver(KinsolSolver&&) noexcept;
  KinsolSolver& operator=(KinsolSolver&&) noexcept;
  KinsolSolver(const KinsolSolver&) = delete;
  KinsolSolver& operator=(const KinsolSolver&) = delete;

  /// Per-solve settings that a time loop may adapt without re-creating the
  /// solver (and re-allocating KINSOL's vectors); they take effect at the next
  /// solve() and are also reflected by options(). Values <= 0 select the
  /// KINSOL/wrapper defaults as in KinsolOptions.
  void set_fnorm_tol(real tol);
  void set_scaled_step_tol(real tol);
  void set_max_newton_step(real max_step);
  void set_max_iterations(long n);
  /// Empty = all ones, else size() entries, all > 0 and finite.
  void set_u_scale(std::span<const real> scale);
  void set_f_scale(std::span<const real> scale);
  void set_ptc(const PtcOptions& ptc);
  void set_block_lu(const BlockLuOptions& opt);
  void set_reuse(const PreconditionerReuse& reuse);
  /// Forget the held preconditioner: the next solve sets it up at its initial guess. Call when
  /// the system changes in a way the caller knows of (time step, topology, boundary type).
  void invalidate_preconditioner() noexcept;
  /// True if the next solve would start on held factors (PreconditionerReuse::hold).
  [[nodiscard]] bool holds_preconditioner() const noexcept;

  /// Solve in place: `u` holds the initial guess on entry and the last iterate
  /// on return. KINSOL works directly on u's storage (zero copy).
  SolveResult solve(std::span<real> u);

  [[nodiscard]] const NonlinearProblem& problem() const noexcept;
  [[nodiscard]] const KinsolOptions& options() const noexcept;
  /// Block-Jacobi storage (nullptr if not used); after a solve it holds the LU
  /// factors of the last setup.
  [[nodiscard]] const BlockJacobi* block_preconditioner() const noexcept;

  struct Impl;

private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace stdg::solver
