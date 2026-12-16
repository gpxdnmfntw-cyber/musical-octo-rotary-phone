#pragma once
// Jacobian reuse across Newton iterations and slabs, driven by KINSOL's own signals. WP L1-E.
//
// Design decision D16 (KINSOL default tolerances, no hand-picked solver gates): the policy has
// no tuned thresholds. KINSOL decides *when* a preconditioner setup happens: at the first
// iteration of every KINSol call, every msbset iterations (KINSOL default 10), and after a
// failed linear solve. This class only decides *what* a requested setup does:
//   reuse       keep the factors;
//   refactor    keep the assembled (scaled) Jacobian, factorize it again with the new
//               pseudo-transient shift (PTC changes dt_k every pseudo step);
//   reassemble  assemble J(u), rescale and factorize.
// Rules:
//   ReuseMode::every_setup (default): every setup KINSOL requests reassembles.
//   ReuseMode::across_solves: the first setup of a new solve (begin_solve(), e.g. the next slab)
//     keeps the Jacobian assembled in the previous solve if the slab time step is exactly the
//     same, refactoring only if the shift differs; any further setup that KINSOL requests in
//     the same solve (msbset reached or linear-solver failure) reassembles. A setup at the first
//     iteration of a solve without a valid Jacobian reassembles.
// Block growth and pivot ratios are reported (NetworkStats), never used to reject.

#include "stdg/core.hpp"

namespace stdg::precond {

enum class SetupAction { reuse, refactor, reassemble };

[[nodiscard]] const char* to_string(SetupAction a) noexcept;

enum class ReuseMode {
  every_setup,    ///< reassemble at every setup KINSOL requests
  across_solves,  ///< carry the Jacobian into the first setup of the next solve (same dt)
};

struct ReuseStats {
  long setups = 0, reuses = 0, refactors = 0, reassemblies = 0, solves = 0;
};

class JacobianReuse {
public:
  explicit JacobianReuse(ReuseMode mode = ReuseMode::every_setup) : mode_(mode) {}

  /// Start a new KINSOL solve (slab) with slab time step dt (> 0; the Jacobian depends on it).
  void begin_solve(real dt);
  /// Action for a setup requested by KINSOL; `shift_changed`: the pseudo-transient shift differs
  /// from the one of the current factors.
  [[nodiscard]] SetupAction decide(bool shift_changed) const;
  /// Record the action taken.
  void record(SetupAction a);
  /// Forget the Jacobian (e.g. after a failed factorization): the next setup reassembles.
  void invalidate() noexcept { have_ = false; }

  [[nodiscard]] ReuseMode mode() const noexcept { return mode_; }
  void set_mode(ReuseMode m) noexcept { mode_ = m; }
  [[nodiscard]] const ReuseStats& stats() const noexcept { return stats_; }

private:
  ReuseMode mode_;
  ReuseStats stats_;
  bool have_ = false, first_setup_ = false, dt_changed_ = false;
  real dt_ = 0.0;
};

}  // namespace stdg::precond
