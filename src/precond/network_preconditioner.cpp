// KINSOL glue of the network preconditioner. WP L1-E (#44).

#include "stdg/precond/network_preconditioner.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace stdg::precond {

using solver::CallbackStatus;

NetworkPreconditioner::NetworkPreconditioner(NetworkStructure s, Assemble assemble,
                                             NetworkPreconditionerOptions opt, UserScaling user)
    : J_(std::move(s)), assemble_(std::move(assemble)), user_(std::move(user)), opt_(opt),
      reuse_(opt.reuse) {
  expects(static_cast<bool>(assemble_), "NetworkPreconditioner: assembler required");
  expects(opt_.scaling != ScalingMode::user || static_cast<bool>(user_),
          "NetworkPreconditioner: ScalingMode::user needs a scaling callback");
  solver_ = NetworkSolver(J_, NetworkSolverOptions{opt_.refine_steps});
  const auto n = static_cast<std::size_t>(J_.size());
  scale_.row.assign(n, 1.0);
  scale_.col.assign(n, 1.0);
}

void NetworkPreconditioner::install(solver::NonlinearProblem& prob) {
  expects(prob.size == J_.size(), "NetworkPreconditioner::install: size mismatch");
  prob.prec_setup = nullptr;
  prob.prec_setup_shifted = [this](std::span<const real> u, std::span<const real> f,
                                   std::span<const real> shift) { return setup(u, f, shift); };
  prob.prec_solve = [this](std::span<const real>, std::span<const real>, std::span<real> v) {
    return solve(v);
  };
}

CallbackStatus NetworkPreconditioner::setup(std::span<const real> u, std::span<const real> f,
                                            std::span<const real> shift) {
  // The shift differs from the one of the current factors (exact comparison; an empty span is
  // the zero shift).
  const std::size_t n = static_cast<std::size_t>(J_.size());
  bool shift_changed = false;
  for (std::size_t i = 0; i < n && !shift_changed; ++i) {
    const real a = shift.empty() ? 0.0 : shift[i];
    const real b = shift_.empty() ? 0.0 : shift_[i];
    shift_changed = a != b;
  }
  const SetupAction act =
      solver_.factorized() ? reuse_.decide(shift_changed) : SetupAction::reassemble;

  if (act == SetupAction::reassemble) {
    J_.set_zero();
    const CallbackStatus st = assemble_(u, f, J_);
    if (st != CallbackStatus::ok) return st;
    std::fill(scale_.row.begin(), scale_.row.end(), 1.0);
    std::fill(scale_.col.begin(), scale_.col.end(), 1.0);
    if (opt_.scaling == ScalingMode::ruiz) {
      scale_ = equilibrate_ruiz(J_, opt_.ruiz_iterations);
    } else if (opt_.scaling == ScalingMode::user) {
      user_(u, scale_.row, scale_.col);
      J_.scale(scale_.row, scale_.col);
    }
  }
  if (act != SetupAction::reuse) {
    shift_.assign(shift.begin(), shift.end());
    scaled_shift_.clear();
    if (!shift.empty()) {
      scaled_shift_.resize(n);
      for (std::size_t i = 0; i < n; ++i) scaled_shift_[i] = scale_.row[i] * shift[i] * scale_.col[i];
    }
    if (!solver_.factorize(scaled_shift_)) {
      ++failed_;
      reuse_.invalidate();
      return CallbackStatus::unrecoverable;
    }
  }
  reuse_.record(act);
  last_ = act;
  return CallbackStatus::ok;
}

CallbackStatus NetworkPreconditioner::solve(std::span<real> v) {
  expects(v.size() == static_cast<std::size_t>(J_.size()), "NetworkPreconditioner::solve: size");
  if (!solver_.factorized()) return CallbackStatus::unrecoverable;
  for (std::size_t i = 0; i < v.size(); ++i) v[i] *= scale_.row[i];
  solver_.solve_in_place(v);
  for (std::size_t i = 0; i < v.size(); ++i) v[i] *= scale_.col[i];
  ++solves_;
  return CallbackStatus::ok;
}

NetworkPreconditionerStats NetworkPreconditioner::stats() const {
  NetworkPreconditionerStats s;
  s.reuse = reuse_.stats();
  s.last = solver_.stats();
  s.solves = solves_;
  s.failed_setups = failed_;
  s.last_action = last_;
  return s;
}

}  // namespace stdg::precond
