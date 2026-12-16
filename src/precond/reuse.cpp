// Jacobian reuse policy (no tuned thresholds, D16). WP L1-E (#44).

#include "stdg/precond/reuse.hpp"

namespace stdg::precond {

const char* to_string(SetupAction a) noexcept {
  switch (a) {
    case SetupAction::reuse: return "reuse";
    case SetupAction::refactor: return "refactor";
    case SetupAction::reassemble: return "reassemble";
  }
  return "?";
}

void JacobianReuse::begin_solve(real dt) {
  expects(dt > 0.0, "JacobianReuse::begin_solve: dt > 0");
  ++stats_.solves;
  dt_changed_ = dt_ > 0.0 && dt != dt_;
  dt_ = dt;
  first_setup_ = true;
}

SetupAction JacobianReuse::decide(bool shift_changed) const {
  if (!have_ || mode_ == ReuseMode::every_setup) return SetupAction::reassemble;
  if (!first_setup_ || dt_changed_) return SetupAction::reassemble;
  return shift_changed ? SetupAction::refactor : SetupAction::reuse;
}

void JacobianReuse::record(SetupAction a) {
  ++stats_.setups;
  switch (a) {
    case SetupAction::reassemble:
      ++stats_.reassemblies;
      have_ = true;
      break;
    case SetupAction::refactor: ++stats_.refactors; break;
    case SetupAction::reuse: ++stats_.reuses; break;
  }
  first_setup_ = false;
  dt_changed_ = false;
}

}  // namespace stdg::precond
