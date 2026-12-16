#pragma once
// KINSOL integration of the network line/Schur preconditioner. WP L1-E (#44).
//
// install() sets NonlinearProblem::prec_setup_shifted and prec_solve (#40). KINSOL decides when
// a setup happens (default msbset, linear-solver failures); the JacobianReuse rules (no tuned
// thresholds, D16) decide between reuse, refactor and reassemble:
//   reassemble: J.set_zero(); assemble(u, F(u), J); scale J <- D_r J D_c (none / Ruiz / user);
//   refactor:   factorize D_r (J + diag(shift)) D_c = J_scaled + diag(d_r shift d_c);
// so a new pseudo-transient (PTC) shift M/dt_k costs one factorization, not an assembly.
// The solve is v <- D_c (J_scaled + ...)^{-1} D_r v (exact for the frozen Jacobian, up to the
// optional refinement steps). The assembler fills the Jacobian of F only; the shift is added
// here (the wrapper adds it to J*v itself).
//
// Residual admissibility (#43 comment on #40): KINSOL 7.9.0 treats a recoverable residual
// failure inside the line search as fatal. The preconditioner does not change that; the
// residual must stay defined along the Newton step (admissible variables, constraints) and PTC
// is the fallback. A failed factorization is reported as unrecoverable, as for block-Jacobi.

#include <functional>
#include <span>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/precond/network.hpp"
#include "stdg/precond/reuse.hpp"
#include "stdg/solver/kinsol_solver.hpp"

namespace stdg::precond {

enum class ScalingMode {
  none,  ///< factor J itself
  ruiz,  ///< Ruiz max-norm equilibration at every assembly (equilibrate_ruiz)
  user,  ///< row/column scales from the user callback (e.g. low-Mach reference magnitudes)
};

struct NetworkPreconditionerOptions {
  ReuseMode reuse = ReuseMode::every_setup;
  ScalingMode scaling = ScalingMode::none;
  int ruiz_iterations = 4;
  int refine_steps = 0;  ///< see NetworkSolverOptions
};

struct NetworkPreconditionerStats {
  ReuseStats reuse;
  NetworkStats last;     ///< diagnostics of the last factorization
  long solves = 0;
  long failed_setups = 0;
  SetupAction last_action = SetupAction::reassemble;
};

class NetworkPreconditioner {
public:
  using Assemble = std::function<solver::CallbackStatus(std::span<const real> u,
                                                        std::span<const real> f, NetworkMatrix& J)>;
  /// Fill row and col (size of the system, preset to 1) for ScalingMode::user.
  using UserScaling =
      std::function<void(std::span<const real> u, std::span<real> row, std::span<real> col)>;

  NetworkPreconditioner(NetworkStructure s, Assemble assemble,
                        NetworkPreconditionerOptions opt = {}, UserScaling user = {});
  NetworkPreconditioner(const NetworkPreconditioner&) = delete;
  NetworkPreconditioner& operator=(const NetworkPreconditioner&) = delete;

  /// Set prob.prec_setup_shifted and prob.prec_solve (this object must outlive the solver).
  void install(solver::NonlinearProblem& prob);
  /// Call before each KinsolSolver::solve (slab) with the slab time step (ReuseMode::across_solves).
  void begin_solve(real dt) { reuse_.begin_solve(dt); }

  solver::CallbackStatus setup(std::span<const real> u, std::span<const real> f,
                               std::span<const real> shift);
  solver::CallbackStatus solve(std::span<real> v);

  [[nodiscard]] index_t size() const noexcept { return J_.size(); }
  [[nodiscard]] const NetworkMatrix& matrix() const noexcept { return J_; }
  [[nodiscard]] const Scaling& scaling() const noexcept { return scale_; }
  [[nodiscard]] NetworkPreconditionerStats stats() const;
  [[nodiscard]] JacobianReuse& reuse() noexcept { return reuse_; }

private:
  NetworkMatrix J_;
  NetworkSolver solver_;
  Assemble assemble_;
  UserScaling user_;
  NetworkPreconditionerOptions opt_;
  JacobianReuse reuse_;
  Scaling scale_;
  std::vector<real> shift_, scaled_shift_;
  long solves_ = 0, failed_ = 0;
  SetupAction last_ = SetupAction::reassemble;
};

}  // namespace stdg::precond
