#pragma once
// One KINSOL solve per slab of an EulerNetwork (WP-JCT, issue #87): KINSOL defaults (D16),
// D17 scaling from precond::SlabScaling (U from EulerNetwork::magnitude, T = |J| U from the
// exact assembled Jacobian at the predictor, B from the predictor residual over the groups of
// EulerNetwork::residual_groups), exact J v from
// the assembled Jacobian, and the network line/Schur preconditioner of L1-E
// (precond::NetworkPreconditioner) equilibrated with (T, U). An inadmissible state (D19) is
// returned to KINSOL as CallbackStatus::inadmissible.

#include <algorithm>
#include <memory>
#include <span>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/jct/network.hpp"
#include "stdg/precond/network.hpp"
#include "stdg/precond/network_preconditioner.hpp"
#include "stdg/precond/slab_scaling.hpp"
#include "stdg/solver/context.hpp"
#include "stdg/solver/kinsol_solver.hpp"

namespace stdg::jct {

template <class Net>
class NetworkStepper {
public:
  NetworkStepper(solver::Context& ctx, Net& net, solver::KinsolOptions opt = {})
      : net_(net), J0_(net.structure()), Jv_(net.structure()) {
    groups_ = net.residual_groups(J0_);
    precond::NetworkPreconditionerOptions po;
    po.scaling = precond::ScalingMode::user;
    pre_ = std::make_unique<precond::NetworkPreconditioner>(
        net.structure(),
        [this](std::span<const real> u, std::span<const real>, precond::NetworkMatrix& J) {
          try {
            net_.jacobian(u, J);
          } catch (const dg::InadmissibleState&) {
            return solver::CallbackStatus::recoverable;
          }
          return solver::CallbackStatus::ok;
        },
        po, [this](std::span<const real>, std::span<real> row, std::span<real> col) { sc_.equilibration(row, col); });
    solver::NonlinearProblem p;
    p.size = static_cast<index_t>(net.size());
    p.residual = [this](std::span<const real> u, std::span<real> f) {
      try {
        net_.residual(u, f);
      } catch (const dg::InadmissibleState&) {
        return solver::CallbackStatus::inadmissible;
      }
      return solver::CallbackStatus::ok;
    };
    p.jac_times_vec = [this](std::span<const real> u, std::span<const real> v, std::span<real> jv, bool new_u) {
      try {
        if (new_u || !jv_valid_) {
          net_.jacobian(u, Jv_);
          jv_valid_ = true;
        }
      } catch (const dg::InadmissibleState&) {
        jv_valid_ = false;
        return solver::CallbackStatus::recoverable;
      }
      Jv_.apply(v, jv);
      return solver::CallbackStatus::ok;
    };
    p.scaling = [this](std::span<const real> u0, std::span<real> us, std::span<real> fs) {
      const auto n = u0.size();
      std::vector<real> r0(n), U(n);
      net_.magnitude(U);
      try {
        net_.residual(u0, r0);
        net_.jacobian(u0, J0_);
      } catch (const dg::InadmissibleState&) {
        // D19: an inadmissible predictor is reported by the residual callback that follows
        // (CallbackStatus::inadmissible); no exception leaves the solve. Scales from U alone.
        for (std::size_t i = 0; i < n; ++i) us[i] = 1 / U[i];
        return;
      }
      sc_.compute(J0_, U, r0, groups_, Net::operation_count());
      sc_.apply(us, fs);
    };
    p.ptc_mass = [this](std::span<const real>, std::span<real> mass) {
      std::copy(sc_.ptc_mass().begin(), sc_.ptc_mass().end(), mass.begin());
    };
    pre_->install(p);
    kin_ = std::make_unique<solver::KinsolSolver>(ctx, std::move(p), opt);
  }
  NetworkStepper(const NetworkStepper&) = delete;
  NetworkStepper& operator=(const NetworkStepper&) = delete;

  /// Solve the slab [t, t + dt] from the canonical predictor; U holds the solution. Does not
  /// accept it.
  solver::SolveResult solve(real dt, std::vector<real>& U) {
    net_.set_dt(dt);
    net_.reset_star_statistics();
    U.assign(net_.size(), 0.0);
    net_.initial_guess(U);
    jv_valid_ = false;
    pre_->begin_solve(dt);
    return kin_->solve(U);
  }
  /// Star-solve counters of the last solve() (and step()'s accept), ruling on #87 item 1.
  [[nodiscard]] const StarStatistics& star_statistics() const noexcept { return net_.star_statistics(); }
  /// solve() and, if converged, accept.
  solver::SolveResult step(real dt, std::vector<real>& U) {
    auto r = solve(dt, U);
    if (r.converged()) net_.accept(U);
    return r;
  }
  [[nodiscard]] const precond::SlabScaling& scaling() const noexcept { return sc_; }
  [[nodiscard]] precond::NetworkPreconditioner& preconditioner() noexcept { return *pre_; }

private:
  Net& net_;
  precond::NetworkMatrix J0_, Jv_;
  bool jv_valid_ = false;
  precond::SlabScaling sc_;
  std::vector<index_t> groups_;
  std::unique_ptr<precond::NetworkPreconditioner> pre_;
  std::unique_ptr<solver::KinsolSolver> kin_;
};

}  // namespace stdg::jct
