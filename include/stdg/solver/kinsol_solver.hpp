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
/// the residual is undefined at the trial point. A callback may also throw: the
/// exception is caught at the C boundary, KINSOL is stopped with an
/// unrecoverable flag, and the exception is rethrown from KinsolSolver::solve.
/// In Strategy::fixed_point a `recoverable` residual is treated as
/// unrecoverable (KINSOL's fixed-point loop ignores positive returns).
enum class CallbackStatus : int { ok = 0, recoverable = 1, unrecoverable = -1 };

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
  using JacTimesVec = std::function<CallbackStatus(std::span<const real> u, std::span<const real> v,
                                                   std::span<real> jv, bool new_u)>;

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
  std::vector<index_t> block_sizes;
  BlockJacobian block_jacobian;

  /// Optional general right preconditioner (mutually exclusive with
  /// block_jacobian): setup at (u, F(u)); solve v <- P^{-1} v in place.
  PrecSetup prec_setup;
  PrecSolve prec_solve;

  /// Optional exact Jacobian-vector product jv <- F'(u) v. If absent, KINSOL's
  /// internal first-order difference quotient is used (JFNK). `new_u` is true
  /// on the first call after u changed (cache Jacobian data then).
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
  real fnorm = 0.0;                 ///< KINGetFuncNorm: ||f_scale * F(u)||_2 at return
};

/// Outcome of a solve, derived from the KINSOL flag and wrapper checks.
enum class SolveStatus {
  converged,              ///< KIN_SUCCESS / KIN_INITIAL_GUESS_OK with finite residual, or
                          ///< KIN_STEP_LT_STPTOL with ||f_scale F||_2 <= fnorm_tol
  stalled,                ///< KIN_STEP_LT_STPTOL with residual above fnorm_tol
  nonfinite_residual,     ///< residual had NaN/Inf entries KINSOL could not step around
  preconditioner_failed,  ///< preconditioner setup failed (e.g. singular element block)
  failed,                 ///< any other KINSOL failure (max iterations, line search, ...)
};

[[nodiscard]] const char* to_string(SolveStatus s) noexcept;

struct SolveResult {
  SolveStatus status = SolveStatus::failed;
  int flag = 0;               ///< raw KINSol return flag
  std::string message;        ///< status, flag name, and diagnostic details
  real fnorm_tol = 0.0;       ///< effective stopping tolerance used (incl. KINSOL default)
  /// First singular element block of the last preconditioner setup, or -1.
  index_t failed_block = -1;
  /// First non-finite residual component of the last rejected evaluation, or -1.
  index_t nonfinite_index = -1;
  SolveStats stats;

  [[nodiscard]] bool converged() const noexcept { return status == SolveStatus::converged; }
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
