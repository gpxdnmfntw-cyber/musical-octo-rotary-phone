#pragma once
// Steady-state driver (WP-SS, issue #88): pseudo-transient continuation to a root of the steady
// residual, the steady-state certificate, staged calibration with the calibrated parameters as
// unknowns, the rank check of the bordered Jacobian. Theory: T8 (PR #123); decisions D16, D17,
// D21, D22, D24, D26, D28 (PLAN.md); user guide docs/steady.md.
//
// Unknowns. x = [w | lambda | theta]: the field unknowns w of the SteadySystem, one multiplier
// per Border (T8 Prop. 3.2: a closed system, whose mass functional c satisfies c^T G = 0, gets
// a source column b with multiplier lambda and a level row c' w = level), and, in stage 2 of
// the calibration only, the class C parameters theta (T8 (8.1)). Rows: G(w; theta) + B lambda,
// the level rows, and the calibration rows c_j(w, theta) - ybar_j.
//
// Scaling (D17, T8 Sect. 1). At the start of every KINSOL solve, at its initial guess x0:
//   U   field: SteadySystem::magnitude; theta_k: the declared magnitude (D28, T8 Rem. 8.10.3);
//       lambda_k: min_i T^w_i / |b_ki| over the rows with b_ki != 0, T^w = |J| U_w the field
//       row magnitudes, so that T^w_i <= T_i <= 2 T^w_i on every field row (D46, ADR 0046:
//       lambda is zero at the root and has no magnitude of its own; no declared magnitude);
//   T   = |Jx| U with Jx the whole bordered Jacobian at x0 (NetworkMatrix::abs_apply);
//   f   one residual field per unknown field of the law over the whole system
//       (SteadySystem::residual_fields); each level row and each calibration row is a field of
//       its own;
//   n   the system's operation count, or the number of terms of a level row if larger.
// u_scale = 1/U, f_scale_i = 1/S_i, S_i = T_i max(B_f/T_f, 100 gamma_n / u^(1/3)) with
// B_f = max |row| at x0 and T_f = max T over field f (ADR 0054, D79), PTC mass diag(T/U).
// For a field of one row S_i = max(|row_i|, 100 gamma_n T_i / u^(1/3)) (ADR 0017). The shifted
// problem of the continuation has rows T (1 + 1/dtau) and the same B_i = T_i B_f / T_f.
// KINSOL tolerances are never set (D16).
//
// "D17-scaled" for the rank check (D26 section 5, D49) means T^-1 J U: the matrix scaled by its
// row magnitudes T and the unknown magnitudes U. f_scale is not used there, because the floor B
// in f_scale belongs to a residual, not to the matrix.
//
// Linear algebra (D26, T8 R10): the bordered Jacobian is assembled exactly as a
// precond::NetworkMatrix (the system's pipes and nodes; lambda and theta are its globals) and
// factorized by precond::NetworkSolver: one BlockLine per pipe and a dense Schur complement on
// the border. It is the preconditioner of KINSOL's GMRES (exact, so GMRES needs one iteration
// while the factors are current) and the matrix of the exact J v.
//
// Path parameters (D24 item 2): the PTC options of the wrapper form, the Krylov options, the
// optional cap on the pseudo steps of Algorithm 4.8, and the sweep cap of jacobi_svd (a resource
// limit, D49). None of them can change which state is accepted: acceptance is the certificate.

#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/solver/context.hpp"
#include "stdg/solver/kinsol_solver.hpp"
#include "stdg/steady/rank_svd.hpp"
#include "stdg/steady/system.hpp"

namespace stdg::steady {

/// Level border of a closed system (T8 Prop. 3.2, Rem. 3.3): column b (size n), row c'
/// (size n) and the prescribed level c' w = level. The pair is constant for the life of a
/// driver (D46): a state-dependent column is evaluated at the declaration state and frozen.
/// `invariant` is the declared invariant l of the system, l^T G(w) = 0 for every w (for the
/// total-mass row, l = c'); size n, required. At a certified state the driver checks
/// |lambda| <= sum_i |l_i| (|H_i| + gamma_n T_i) / |l^T b| (D46); above it the state is not a root
/// of G and the certificate is not_certified.
struct Border {
  std::string id;
  std::vector<real> column;
  std::vector<real> row;
  real level = 0;
  std::vector<real> invariant;
};

/// A class C parameter (D21, D28; T8 Rem. 8.10). `value` is the start value theta_0 and, after
/// a calibration, the calibrated value. The admissible interval is compared exactly.
struct Parameter {
  std::string id;
  real value = 0;
  real magnitude = 0;  ///< declared D17 magnitude (> 0)
  real lower = -std::numeric_limits<real>::infinity();
  real upper = std::numeric_limits<real>::infinity();
  bool lower_closed = true;
  bool upper_closed = true;
  int expected_sign = 0;  ///< declared sign of d(target)/d(parameter); 0: none declared

  /// Finite and inside [lower, upper] with the declared closedness (D28 decision 3).
  [[nodiscard]] bool admissible() const noexcept;
};

/// Calibration target j, paired with parameter j (T8 (8.1)): c_j(w, theta) = target.
struct Target {
  std::string id;
  /// c_j(w, theta).
  std::function<real(std::span<const real> w, std::span<const real> theta)> value;
  /// dw <- dc_j/dw (size n), dtheta <- dc_j/dtheta (size p); both zero on entry.
  std::function<void(std::span<const real> w, std::span<const real> theta, std::span<real> dw,
                     std::span<real> dtheta)>
      gradient;
  real target = 0;
  real scale = 1;  ///< D21 scale s_j of the target, for the scaled sensitivity (T8 Prop. 8.2)
};

/// Outcome (T8 R5; D24 section 6; WP-ACC certificate statuses).
enum class Status {
  certified,      ///< a default KINSOL solve of the steady residual, D17-scaled at the state,
                  ///< returned KIN_INITIAL_GUESS_OK (T8 Def. 5.1)
  not_certified,  ///< more than the r + 2 solves of T8 Prop. 5.2, or a certificate solve failed
  stalled,        ///< Algorithm 4.8: dtau rho < u^(2/3); calibration path: increment < u^(2/3)
  unsolvable,     ///< calibration: the sensitivity matrix is rank deficient (not iterated on)
  failed,         ///< the continuation did not converge (wrapper form, or max_pseudo_steps)
};
[[nodiscard]] const char* to_string(Status s) noexcept;

/// Summed KINSOL counters.
struct SolveCounts {
  long solves = 0;
  long newton = 0;
  long residuals = 0;  ///< residual evaluations (KINSOL's count)
  long krylov = 0;
  long prec_setups = 0;
  long initial_guess_returns = 0;
  void add(const solver::SolveStats& s) noexcept;
  void add(const SolveCounts& c) noexcept;
  /// Krylov iterations per Newton iteration (NaN without Newton iterations).
  [[nodiscard]] real krylov_per_newton() const noexcept;
};

/// D26 section 4 / T8 R10 report of one factorization of the bordered Jacobian by
/// precond::NetworkSolver (D47). The relative smallest pivot of an LU is
/// min|U_kk| / max|U_kk| over the pivots of the same block LU (the inverse of
/// FactorStats::max_pivot_ratio / NetworkStats::schur_pivot_ratio). Reported, not judged, except
/// a zero or non-finite pivot (failed_pipe, schur_failed).
struct PivotReport {
  bool available = false;  ///< false: no factorization of this kind was made
  bool shifted = false;    ///< factorized with a pseudo-time shift
  /// pseudo step of the shifted factorization (shift diag(T/U)/dtau); inf if unshifted
  real dtau = std::numeric_limits<real>::infinity();
  std::vector<real> pipe_min_pivot;  ///< per pipe, worst element block of its line LU
  real schur_min_pivot = 0;          ///< Schur complement LU on the border (NaN if empty)
  index_t schur_size = 0;
  index_t failed_pipe = -1;
  bool schur_failed = false;
};

/// T8 Def. 5.1, Prop. 5.2.
struct Certificate {
  Status status = Status::not_certified;
  long calls = 0;  ///< KINSOL calls made (WP-ACC `repeated_solves`)
  long bound = 0;  ///< r + 2 of T8 Prop. 5.2 at the first call
  /// max_i |H_i| / (gamma_n T_i) at the returned state, scaled there (WP-ACC
  /// `max_scaled_residual`).
  real max_scaled_residual = 0;
  std::string message;
  SolveCounts counts;
  /// Per border at the returned state: lambda and its bound
  /// sum_i |l_i| (|H_i| + gamma_n T_i) / |l^T b| (D46). Above the bound: not_certified.
  std::vector<real> lambda, lambda_bound;
  PivotReport pivots;  ///< last factorization of the certificate solves (unshifted)
};

enum class Continuation {
  /// The wrapper form in conforming form (D26 section 1, T8 R2, D45): the SER step law and
  /// rejection rule of solver::PtcOptions, run by the driver; in every pseudo step the D17
  /// scaling of the shifted problem and the mass diag(T/U) are recomputed at u_k, and the step
  /// is one KINSOL line-search solve of at most `inner_iterations` Newton iterations.
  wrapper,
  /// T8 Alg. 4.8: one default KINSOL solve per pseudo step. The default (D45: the conforming
  /// table meets criterion (a), docs/steady.md section 3).
  algorithm_4_8,
};

struct ContinuationOptions {
  Continuation method = Continuation::algorithm_4_8;
  /// Wrapper form: its path parameters (mode and mass are not used; polish as in the
  /// solver's PTC). Default: PtcOptions defaults (inner_iterations = 5).
  solver::PtcOptions ptc{};
  /// Krylov options (path parameters); tolerances, scaling and PTC fields are ignored.
  solver::KinsolOptions kinsol{};
  /// Algorithm 4.8: cap on accepted plus rejected pseudo steps (0: none, as in T8).
  long max_pseudo_steps = 0;
};

struct ContinuationReport {
  /// failed or stalled if the continuation did not converge; otherwise the certificate's
  /// status (the certificate decides acceptance, D24 section 6)
  Status status = Status::failed;
  long pseudo_steps = 0;           ///< accepted pseudo steps
  long rejected_steps = 0;
  real final_dtau = 0;
  /// Continuation only (the certificate has its own). `residuals` counts every evaluation of
  /// the residual, KINSOL's and the driver's (scaling, step tests), so that the candidates are
  /// compared on equal terms (D45).
  SolveCounts counts;
  /// Last factorization of the continuation (D26 section 4: the last pseudo steps, whose
  /// shift diag(T/U)/dtau is reported with it); available = false if none.
  PivotReport pivots;
  Certificate certificate;         ///< T8 Def. 5.1 at the returned state
  std::string message;
};

/// Sensitivity Sigma = dy/dtheta (T8 Prop. 8.1) at a stage 1 state, and its scaled form
/// Sigma_jk U_theta_k / s_j (T8 Prop. 8.2) with its singular values.
struct Sensitivity {
  index_t p = 0;
  std::vector<real> sigma;   ///< row-major p x p
  std::vector<real> scaled;  ///< row-major p x p
  real sigma_min = 0, sigma_max = 0;  ///< sigma~ (NaN if the method gave no values)
  real delta = 0;            ///< |sigma~ - sigma| <= delta (ADR 0089 §3), NaN if none
  real condition = 0;        ///< sigma_max / sigma_min (inf if sigma_min = 0)
  /// false: "not evaluated" (D49, ADR 0089 §4: the enclosure does not decide); deficient then
  /// rests on the pivot test alone.
  bool evaluated = true;
  bool deficient = false;    ///< zero/non-finite pivot or sigma_min <= gamma_n sigma_max (D26)
  std::vector<int> sign;     ///< sign of Sigma_jj
  std::vector<bool> sign_as_declared;  ///< sign == expected_sign (true if none declared)
};

struct CalibrationReport {
  Status status = Status::failed;
  std::vector<real> theta;        ///< calibrated (or last accepted) parameters
  std::vector<bool> admissible;   ///< per parameter (D28)
  std::vector<real> y0;           ///< targets at the stage 1 state (uncalibrated prediction)
  Sensitivity sensitivity;        ///< at the stage 1 state
  std::vector<real> path;         ///< accepted target-path points s (T8 Alg. 8.7 fallback)
  long failed_solves = 0;
  Certificate certificate;        ///< of the last accepted point (stage 2, bordered system)
  SolveCounts counts;             ///< stage 2 solves; counts.krylov_per_newton() is the D26
                                  ///< section 4 Krylov report
  /// D26 section 4 / T8 R10 (D47): last factorization of stage 2 (the bordered Jacobian with
  /// lambda and theta as globals).
  PivotReport stage2_pivots;
  std::string message;
};

/// Resource choices of the rank check (ADR 0089 §4.2): the refinement can be switched off; that
/// can turn a verdict into "not evaluated" and nothing else.
class SteadyDriver;

struct RankOptions {
  /// ADR 0091 §2.2: rows of the solved system (field rows, indices into w) that are replaced, and
  /// the driver of the unmodified system at the same state (same layout, same multipliers).
  /// Then rank_check solves J^T y_i = j_i^T for each row with the LU factors of the pivot test
  /// (no new factorization) and reports RankReport::replaced. Not used for a verdict here.
  SteadyDriver* unmodified = nullptr;
  std::vector<std::size_t> replaced_rows{};
  /// Run jacobi_svd (with its cap) if the enclosure does not decide (the band), and for the
  /// singular vector if the pivot test failed.
  bool refine = true;
  /// Test oracle: also run jacobi_svd on the same matrix and report its values and delta in
  /// `oracle_*` (NaN if it did not converge). Never changes the outcome.
  bool oracle = false;
};

/// Counted limit of the inverse iteration for the singular vector (a path parameter, ADR 0089
/// §2.3); it ends earlier when rho changes by less than inverse_iteration_tolerance (relative).
/// The vector is a diagnostic and the guard of §3.3 holds for any vector, so the stop only saves
/// solves once rho has settled; it cannot change an outcome except through the guard.
inline constexpr int inverse_iteration_max_steps = 50;
inline constexpr real inverse_iteration_tolerance = 1e-8;

/// ADR 0091 §2.2 for one replaced row i: b_i = 1 + (gamma_n / gamma_n,u) sum_j |y_ij| (1 + s_j),
/// with J^T y_i = j_i^T, J the D17-scaled Jacobian of the solved system, j_i the scaled row i
/// of the unmodified Jacobian (the column magnitudes of the solved system) and s_j the scaled
/// residuals of the solved system.
struct ReplacedRowBound {
  std::size_t row = 0;
  real sum = std::numeric_limits<real>::quiet_NaN();    ///< sum_j |y_ij| (1 + s_j)
  real bound = std::numeric_limits<real>::quiet_NaN();  ///< b_i (NaN: not computed, no LU factors)
  real gamma_u = 0;                                     ///< gamma_n,u of the unmodified system
  /// y_i itself, for the escalation path of ADR 0091 §4: its largest |y_ij| and j, and the
  /// normwise-in-columns backward error max_j |(J^T y - j_i^T)_j| / max_j (sum_k |J_kj||y_k| + |j_ij|) of the
  /// solve (about N eps for a transpose solve of the right system; O(1) for any other).
  real y_max = std::numeric_limits<real>::quiet_NaN();
  std::size_t y_max_index = 0;
  real y_residual = std::numeric_limits<real>::quiet_NaN();
  /// b_i is finite and b_i gamma_n,u < 1 (ADR 0091 §2.5). The rank outcome is judged by the caller.
  bool available = false;
};

/// T8 R9 / D26, ADR 0089: singular values of the D17-scaled bordered steady Jacobian, as the
/// enclosure sigma~ +- delta of the direct method (Householder bidiagonalization and bisection
/// with Sturm counts, rank_svd.hpp), or of the one-sided Jacobi refinement in the band.
struct RankReport {
  /// false: "not evaluated" (D49, ADR 0089 §4): the enclosure does not decide, the refinement
  /// did not run or reached its cap, or the guard of §3.3 failed. Neither regular nor deficient
  /// (deficient then reports the pivot test alone).
  bool evaluated = true;
  bool deficient = false;
  RankOutcome outcome = RankOutcome::not_evaluated;  ///< the table of ADR 0089 §4
  bool pivot_failure = false;  ///< zero or non-finite pivot in the LU of the scaled matrix
  /// sigma~ of the method of record (NaN only if the method gave no values: a non-finite matrix).
  /// Reported also when the outcome is "not evaluated".
  real sigma_min = 0, sigma_max = 0;
  real delta = 0;              ///< |sigma~ - sigma| <= delta (derived, rank_svd.cpp); NaN if none
  real sigma_min_lower = 0;    ///< sigma~_min - delta: the value B of ADR 0082 §3 uses
  real ratio = 0;              ///< sigma_min / sigma_max (reported, not judged)
  real gamma_n = 0;            ///< the rank threshold of D26
  std::string method;          ///< "bidiagonal-bisection" or "jacobi" (the values used)
  /// rho = ||J v|| / ||v|| of the singular vector v (NaN if there is none); an upper bound of
  /// sigma_min up to the rounding of one product. The guard of ADR 0089 §3.3.
  real rho = 0;
  int inverse_iteration_steps = 0;
  bool guard_violated = false;  ///< rho < sigma~_min - delta - rounding: a defect of the routine
  bool refinement_ran = false;
  bool refinement_converged = false;
  int refinement_sweeps = 0;
  real oracle_sigma_min = 0, oracle_sigma_max = 0, oracle_delta = 0;  ///< RankOptions::oracle (NaN: not run)
  double seconds_reduction = 0;  ///< wall time of the bidiagonalization
  double seconds_total = 0;      ///< wall time of the whole rank check, from the dense copy of the assembled Jacobian
  std::vector<real> singular_vector;     ///< right singular vector of sigma_min (scaled unknowns); empty: not available
  std::vector<index_t> largest_components;  ///< indices of its largest |entries|, descending
  std::vector<ReplacedRowBound> replaced;  ///< RankOptions::replaced_rows, in that order (ADR 0091)
  [[nodiscard]] bool regular() const noexcept { return outcome == RankOutcome::regular; }
};

class SteadyDriver {
public:
  /// `sys` must outlive the driver. `params` declares every parameter of the system
  /// (params.size() == sys.parameters()); `targets` is empty or pairs target j with
  /// parameter j.
  SteadyDriver(solver::Context& ctx, const SteadySystem& sys, std::vector<Border> borders = {},
               std::vector<Parameter> params = {}, std::vector<Target> targets = {});
  ~SteadyDriver();
  SteadyDriver(const SteadyDriver&) = delete;
  SteadyDriver& operator=(const SteadyDriver&) = delete;
  SteadyDriver(SteadyDriver&&) noexcept;
  SteadyDriver& operator=(SteadyDriver&&) noexcept;

  /// Stage 1 (parameters frozen): continuation from w to a steady state, then the certificate.
  ContinuationReport continuation(std::span<real> w, const ContinuationOptions& opt = {});
  /// Repeated default solves of the stage 1 system from w until KIN_INITIAL_GUESS_OK, at most
  /// r + 2 calls (T8 Prop. 5.2).
  Certificate certify(std::span<real> w);
  /// One default solve of the stage 1 system on a copy of w: certified iff it returns at the
  /// initial guess. w and the multipliers are not changed.
  Certificate probe(std::span<const real> w);
  /// max_i |H_i| / (gamma_n T_i) of the stage 1 system at w, D17-scaled at w; with
  /// `calibration` of the stage 2 system (parameters() as unknowns, targets at their values).
  real scaled_residual(std::span<const real> w, bool calibration = false);
  /// |H_i| / (gamma_n T_i) of every row of the stage 1 system at w (ADR 0091): the rows whose
  /// maximum is scaled_residual(w). A row with H_i = 0 gives 0; T_i = 0 with H_i != 0 gives inf.
  std::vector<real> scaled_residual_rows(std::span<const real> w);
  /// D17 row magnitudes T = |J| U of the stage 1 system at w (field rows first, then the
  /// level rows), and gamma_n of its operation count: the round-off bound of row i is
  /// gamma_n T_i.
  std::vector<real> row_magnitudes(std::span<const real> w);
  [[nodiscard]] real rounding_bound() const noexcept;
  /// T8 Prop. 8.1 at the stage 1 state w (from the factorized bordered field Jacobian).
  Sensitivity sensitivity(std::span<const real> w);
  /// T8 Alg. 8.7 stage 2 (and the target-path fallback) from a stage 1 state w. On return w,
  /// the multipliers and parameters() hold the last accepted point.
  CalibrationReport calibrate(std::span<real> w);
  /// T8 R9 (D26): rank of the D17-scaled bordered stage 1 Jacobian at w (with `calibration`:
  /// of the stage 2 Jacobian (8.1), regular iff J and Sigma are, T8 Prop. 8.1). Dense: for
  /// checks and small systems.
  RankReport rank_check(std::span<const real> w, bool calibration = false, const RankOptions& opt = {});

  [[nodiscard]] const std::vector<Parameter>& parameters() const noexcept;
  [[nodiscard]] std::vector<real> theta() const;
  /// Border multipliers lambda (zero at a root of a closed system, T8 Prop. 3.2).
  [[nodiscard]] std::span<const real> multipliers() const noexcept;
  void set_multipliers(std::span<const real> lambda);
  /// Calibration rows' current target values ybar.
  [[nodiscard]] const std::vector<Target>& targets() const noexcept;

  struct Impl;

private:
  std::unique_ptr<Impl> impl_;
};

/// Singular values (descending) and right singular vectors of a dense row-major rows x cols
/// matrix by one-sided (Hestenes) Jacobi: column pairs are rotated while
/// |a_i . a_j| > eps sqrt(rows) sqrt(|a_i|^2 |a_j|^2), eps the machine epsilon (the rounding of an inner
/// product of `rows` terms, ADR 0090), until a sweep rotates no
/// pair. Standard algorithm, written from its definition (no source re-read for this file).
/// V is row-major cols x cols, column k the right singular vector of sigma[k]. The sweep cap
/// (jacobi_max_sweeps) is a resource limit (D49): returns false if it was reached, and then the
/// results are not singular values. `sweeps`, if given, receives the number of sweeps run.
inline constexpr int jacobi_max_sweeps = 100;
bool jacobi_svd(std::span<const real> a, index_t rows, index_t cols, std::vector<real>& sigma,
                std::vector<real>& V, int* sweeps = nullptr);

}  // namespace stdg::steady
