#pragma once
// One KINSOL solve per slab of an EulerNetwork (WP-JCT, issue #87): KINSOL defaults (D16),
// D17 scaling from precond::SlabScaling (U from EulerNetwork::magnitude, T = |J| U from the
// exact assembled Jacobian at the predictor, B from the predictor residual over the groups of
// EulerNetwork::residual_groups), exact J v from
// the assembled Jacobian, and the network line/Schur preconditioner of L1-E
// (precond::NetworkPreconditioner) equilibrated with (T, U). An inadmissible state (D19) is
// returned to KINSOL as CallbackStatus::inadmissible.
//
// Linearizations (WP-PERF, issue #154): one assembly of J at the predictor u0 is shared by the
// D17 T and KINSOL's first preconditioner setup (at bitwise the same u0). J v is matrix-free by
// default (StepperOptions::jv = tangent: the ports are linearized once per iterate); with
// JvMode::assembled it uses an assembly at the iterate. The factorization may be held across
// slabs with KinsolOptions::reuse (docs/solver.md); invalidate() drops it together with every
// kept linearization, and a change of the slab time step calls it. StepperOptions::scaling_source
// selects where T comes from (dg::SlabSystem::ScalingSource). A held T changes f_scale and so
// KINSOL's stopping test: it is not a path parameter (D24 §2) and is pending the ruling on #91.
// The held preconditioner and the J v mode are path parameters.

#include <algorithm>
#include <cstring>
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

/// Options of NetworkStepper beyond KINSOL's.
enum class JvMode {
  tangent,    ///< matrix-free: EulerNetwork::jacobian_times_vector (pipe tangents + port terms)
  assembled,  ///< product with the Jacobian assembled at the iterate (one assembly per iterate)
};

struct StepperOptions {
  /// Source of T in the D17 scaling (recompute at every predictor: default, PLAN.md D17; held:
  /// the unscaled Jacobian of the last preconditioner setup). Not a path parameter: a held T
  /// changes f_scale and with it the acceptance test; pending the ruling on #91.
  dg::SlabSystem::ScalingSource scaling_source = dg::SlabSystem::ScalingSource::recompute;
  /// How J v is formed. Both are the exact J v of jacobian(); `tangent` needs no assembly.
  JvMode jv = JvMode::tangent;
};

/// Counters of the Jacobian assemblies of a NetworkStepper (cumulative).
struct StepperStats {
  long assemblies = 0;          ///< Jacobian assemblies (scaling, setups, J v)
  long setup_shared = 0;        ///< setups that used the assembly at the same iterate
  long jv_shared = 0;           ///< J v linearizations that used an assembly at the same iterate
  long port_linearizations = 0; ///< EulerNetwork::linearize_ports calls (JvMode::tangent)
  long scaling_recomputed = 0;  ///< slabs with T from an assembly at u0
  long scaling_held = 0;        ///< slabs with T from the held linearization
  long invalidations = 0;       ///< invalidate() calls (explicit or by a change of dt)
};

template <class Net>
class NetworkStepper {
public:
  NetworkStepper(solver::Context& ctx, Net& net, solver::KinsolOptions opt = {}, StepperOptions so = {})
      : net_(net), so_(so), Jlin_(net.structure()), Jv_(net.structure()) {
    groups_ = net.residual_groups(Jlin_);
    const auto n = static_cast<std::size_t>(net.size());
    r0_.resize(n);
    U_.resize(n);
    precond::NetworkPreconditionerOptions po;
    po.scaling = precond::ScalingMode::user;
    pre_ = std::make_unique<precond::NetworkPreconditioner>(
        net.structure(),
        [this](std::span<const real> u, std::span<const real>, precond::NetworkMatrix& J) {
          // Assemble (or reuse the assembly at this u) into Jlin_, then copy: Jlin_ stays the
          // unscaled linearization of the last setup (held T), J is scaled in place.
          if (!lin_at(u) && so_.jv == JvMode::assembled && jv_valid_ && same(u, jv_u_)) {
            Jlin_ = Jv_;  // J v was linearized at this iterate (refresh inside a linear solve)
            lin_u_.assign(u.begin(), u.end());
            lin_valid_ = true;
            ++st_.setup_shared;
          } else if (!lin_at(u)) {
            try {
              assemble(u, Jlin_);
            } catch (const dg::InadmissibleState&) {
              lin_valid_ = false;
              return solver::CallbackStatus::recoverable;
            }
            lin_u_.assign(u.begin(), u.end());
            lin_valid_ = true;
          } else {
            ++st_.setup_shared;
          }
          J = Jlin_;
          held_valid_ = true;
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
      // KINSOL sets new_u at every linear solve; the iterate may be unchanged (a repeated linear
      // solve after a refresh), so the linearization is keyed on u itself.
      if (so_.jv == JvMode::tangent) {
        try {
          if (!(jv_valid_ && same(u, jv_u_))) {
            jv_valid_ = false;
            net_.linearize_ports(u);
            ++st_.port_linearizations;
            jv_u_.assign(u.begin(), u.end());
            jv_valid_ = true;
          }
          net_.jacobian_times_vector(u, v, jv);
        } catch (const dg::InadmissibleState&) {
          return solver::CallbackStatus::recoverable;
        }
        return solver::CallbackStatus::ok;
      }
      if (new_u || jv_mat_ == nullptr) {
        if (lin_at(u)) {
          jv_mat_ = &Jlin_;
          ++st_.jv_shared;
        } else if (jv_valid_ && same(u, jv_u_)) {
          jv_mat_ = &Jv_;
          ++st_.jv_shared;
        } else {
          try {
            assemble(u, Jv_);
          } catch (const dg::InadmissibleState&) {
            jv_valid_ = false;
            jv_mat_ = nullptr;
            return solver::CallbackStatus::recoverable;
          }
          jv_u_.assign(u.begin(), u.end());
          jv_valid_ = true;
          jv_mat_ = &Jv_;
        }
      }
      jv_mat_->apply(v, jv);
      return solver::CallbackStatus::ok;
    };
    p.scaling = [this](std::span<const real> u0, std::span<real> us, std::span<real> fs) {
      net_.magnitude(U_);
      try {
        net_.residual(u0, r0_);
        if (so_.scaling_source == dg::SlabSystem::ScalingSource::held && held_valid_) {
          ++st_.scaling_held;  // Jlin_ is the unscaled Jacobian of the last setup
        } else {
          lin_valid_ = false;
          assemble(u0, Jlin_);
          lin_u_.assign(u0.begin(), u0.end());
          lin_valid_ = true;
          ++st_.scaling_recomputed;
        }
      } catch (const dg::InadmissibleState&) {
        // D19: an inadmissible predictor is reported by the residual callback that follows
        // (CallbackStatus::inadmissible); no exception leaves the solve. Scales from U alone.
        for (std::size_t i = 0; i < us.size(); ++i) us[i] = 1 / U_[i];
        return;
      }
      sc_.compute(Jlin_, U_, r0_, groups_, Net::operation_count());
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
    if (dt != dt_) invalidate();  // J depends on dt
    dt_ = dt;
    net_.set_dt(dt);
    net_.reset_star_statistics();
    predict(U);
    jv_mat_ = nullptr;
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
  /// The system changes between solves (time step, topology, boundary or junction model): drop
  /// the held factorization (KinsolSolver::invalidate_preconditioner) and every kept
  /// linearization, so the next solve assembles J, and a held T, at its own predictor.
  void invalidate() noexcept {
    kin_->invalidate_preconditioner();
    lin_valid_ = held_valid_ = jv_valid_ = false;
    jv_mat_ = nullptr;
    ++st_.invalidations;
  }
  [[nodiscard]] const precond::SlabScaling& scaling() const noexcept { return sc_; }
  [[nodiscard]] precond::NetworkPreconditioner& preconditioner() noexcept { return *pre_; }
  [[nodiscard]] solver::KinsolSolver& kinsol() noexcept { return *kin_; }
  [[nodiscard]] const StepperStats& stats() const noexcept { return st_; }

private:
  // Kept out of line: inlined into solve(), GCC 13 -O3 reports a false -Wstringop-overflow
  // in SystemSlab::initial_guess (std::fill on a span it cannot bound).
  [[gnu::noinline]] void predict(std::vector<real>& U) const {
    U.assign(net_.size(), 0.0);
    net_.initial_guess(U);
  }
  static bool same(std::span<const real> a, const std::vector<real>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(real)) == 0;
  }
  [[nodiscard]] bool lin_at(std::span<const real> u) const { return lin_valid_ && same(u, lin_u_); }
  void assemble(std::span<const real> u, precond::NetworkMatrix& J) {
    ++st_.assemblies;
    net_.jacobian(u, J);
  }

  Net& net_;
  StepperOptions so_;
  precond::NetworkMatrix Jlin_, Jv_;  // last scaling/setup linearization (unscaled); J v elsewhere
  std::vector<real> lin_u_, jv_u_, r0_, U_;
  bool lin_valid_ = false, held_valid_ = false, jv_valid_ = false;
  const precond::NetworkMatrix* jv_mat_ = nullptr;
  real dt_ = 0;
  StepperStats st_;
  precond::SlabScaling sc_;
  std::vector<index_t> groups_;
  std::unique_ptr<precond::NetworkPreconditioner> pre_;
  std::unique_ptr<solver::KinsolSolver> kin_;
};

}  // namespace stdg::jct
