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
//       lambda_k: max_i T^w_i / |b_ki| over the rows with b_ki != 0, T^w = |J| U_w the field
//       row magnitudes (decision requested on issue #88: lambda is zero at the root and has no
//       magnitude of its own);
//   T   = |Jx| U with Jx the whole bordered Jacobian at x0 (NetworkMatrix::abs_apply);
//   B   per residual field of the system, per level row and per calibration row, the largest
//       |row| at x0;
//   n   the system's operation count, or the number of terms of a level row if larger.
// u_scale = 1/U, f_scale = 1/max(B, 100 gamma_n T / u^(1/3)), PTC mass diag(T/U). KINSOL
// tolerances are never set (D16).
//
// Linear algebra (D26, T8 R10): the bordered Jacobian is assembled exactly as a
// precond::NetworkMatrix (the system's pipes and nodes; lambda and theta are its globals) and
// factorized by precond::NetworkSolver: one BlockLine per pipe and a dense Schur complement on
// the border. It is the preconditioner of KINSOL's GMRES (exact, so GMRES needs one iteration
// while the factors are current) and the matrix of the exact J v.
//
// Path parameters (D24 item 2): the PTC options of the wrapper form, the Krylov options, and the
// optional cap on the pseudo steps of Algorithm 4.8. None of them can change which state is
// accepted: acceptance is the certificate.

#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/solver/context.hpp"
#include "stdg/solver/kinsol_solver.hpp"
#include "stdg/steady/system.hpp"

namespace stdg::steady {

/// Level border of a closed system (T8 Prop. 3.2, Rem. 3.3): column b (size n), row c'
/// (size n) and the prescribed level c' w = level.
struct Border {
  std::string id;
  std::vector<real> column;
  std::vector<real> row;
  real level = 0;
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
  failed,         ///< the continuation did not converge (wrapper form)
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
};

enum class Continuation {
  wrapper,        ///< stdg::solver PTC (KinsolOptions::ptc, PtcMode::only) with mass diag(T/U)
                  ///< at the start state; the default form of D24 item 4
  algorithm_4_8,  ///< T8 Alg. 4.8: one default KINSOL solve per pseudo step (candidate, D26)
};

struct ContinuationOptions {
  Continuation method = Continuation::wrapper;
  /// Wrapper form: its path parameters (mode is forced to PtcMode::only). Default: the
  /// current form (inner_iterations = 5).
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
  SolveCounts counts;              ///< continuation only (the certificate has its own)
  Certificate certificate;         ///< T8 Def. 5.1 at the returned state
  std::string message;
};

/// Sensitivity Sigma = dy/dtheta (T8 Prop. 8.1) at a stage 1 state, and its scaled form
/// Sigma_jk U_theta_k / s_j (T8 Prop. 8.2) with its singular values.
struct Sensitivity {
  index_t p = 0;
  std::vector<real> sigma;   ///< row-major p x p
  std::vector<real> scaled;  ///< row-major p x p
  real sigma_min = 0, sigma_max = 0;
  real condition = 0;        ///< sigma_max / sigma_min (inf if sigma_min = 0)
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
  SolveCounts counts;
  std::string message;
};

/// T8 R9 / D26: singular values of the D17-scaled bordered steady Jacobian.
struct RankReport {
  bool deficient = false;
  bool pivot_failure = false;  ///< zero or non-finite pivot in the LU of the scaled matrix
  real sigma_min = 0, sigma_max = 0;
  real ratio = 0;              ///< sigma_min / sigma_max (reported, not judged)
  real gamma_n = 0;            ///< the rank threshold of D26
  std::vector<real> singular_vector;     ///< right singular vector of sigma_min (scaled unknowns)
  std::vector<index_t> largest_components;  ///< indices of its largest |entries|, descending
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
  RankReport rank_check(std::span<const real> w, bool calibration = false);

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
/// |a_i . a_j| > eps sqrt(|a_i|^2 |a_j|^2), eps the machine epsilon, until a sweep rotates no
/// pair. Standard algorithm, written from its definition (no source re-read for this file).
/// V is row-major cols x cols, column k the right singular vector of sigma[k].
void jacobi_svd(std::span<const real> a, index_t rows, index_t cols, std::vector<real>& sigma,
                std::vector<real>& V);

}  // namespace stdg::steady
