#pragma once
// Standalone driver: slab-by-slab march of the point-kinetics block with KINSOL, optionally
// coupled monolithically to a small system through the T4 border interface. WP L2b-PK (#57).
//
// Per slab the nonlinear system is solved by KINSOL with default tolerances (D16). The solver
// is given:
//   - the exact Jacobian-vector product;
//   - an exact right preconditioner: the inverse of the Jacobian at the iterate KINSOL passes in.
//     It is refreshed whenever that iterate changes, so each Krylov solve gives the exact Newton
//     step. Standalone, it is the structured block solve of KineticsSlab::Factorization; coupled,
//     it is a dense LU of the bordered Jacobian;
//   - the unknown and residual scalings of D17 (ADR 0017), recomputed for every slab at the
//     canonical predictor u0 (slab-start state held constant in time):
//       u_scale = 1/U, U from KineticsSlab::unknown_magnitudes (per variable the largest of
//         |y^-|, its equilibrium at the slab's amplitude scale, and eps times its equilibrium
//         at n = 1) and Coupling::magnitudes;
//       f_scale = 1/S per field (a variable's N+1 Galerkin rows), S = max(B, 100 gamma_n T / u^(1/3)),
//         B = max |R(u0)| over the field's rows, T = max over the rows of (|J(u0)| U),
//         gamma_n = n u/(1 - n u) with n the declared operation count of a residual row and
//         u = SUNDIALS' unit round-off (DBL_EPSILON, the u in KINSOL's fnormtol = u^(1/3)),
//         100 = 1/0.01, KINSOL's initial-guess factor.
//     A transient slab is solved to u^(1/3) of its predictor residual; a slab at an exact steady
//     state is accepted at iteration 0. The preconditioner LUs equilibrate internally with
//     (T, U): they factor diag(1/T) J diag(U).
// No tolerance or acceptance threshold is chosen here.
//
// Step guard (T4 5.3). Before each requested slab the largest real growth rate omega of the
// core linearisation is computed at the upwind state, for the extreme rho_ext over the slab's
// padded nodes, with the feedback reactivity frozen at the upwind observables. If
// h omega > step_guard_limit<N>(), the slab is split into equal sub-slabs that satisfy the bound.
// The coupled system's own modes are not part of this omega; they need the linearisation of the
// coupled system (L3).
//
// Output: the slab-end value u(t_{n+1}^-) (T4 5.4 default). The slab-end recovery (5.3) is not
// implemented, because its selection criterion is not derived.
//
// Positivity (T4 5.6; D39, ADR 0039).
//   - Rule. A slab-end value is sign-tested and enforced if and only if something reads it:
//     another row of the slab residual in the current mode, or a coupled component.
//
//       value at the slab end        solved amplitude   prescribed amplitude
//       n                            enforced           input
//       precursors d_i               enforced           reported (enforced with
//                                                       MarchOptions::enforce_precursors_prescribed)
//       poisons                      enforced           enforced
//       total decay power            enforced           enforced
//       single decay-heat groups,
//       actinides                    reported           reported
//
//   - Slab-end sign test (enforced values). If an enforced slab-end value is negative, the slab
//     is not accepted: it is halved and the two halves are solved in turn, recursively, at most
//     kMaxHalvings = 5 times (h/32); beyond it the march reports a failure that names the
//     variable, its value and the time. The bound is KINSOL's own for the analogous case: after
//     a recoverable residual failure KINSOL halves the Newton step and retries, at most
//     MAX_RECVR = 5 times (src/kinsol/kinsol.c), then gives up. This is an exact test on computed
//     values (negative or not), with no tolerance, which D16 and D19 allow. It is the bisection
//     remedy of T4 5.6 and its 10 item 3 for the slab end. With a prescribed amplitude
//     (T4 Prop. 4.1(3)) n is an input and the precursors are read by no other row (the n row is
//     replaced; poisons and decay heat are fed by n), so by default only the poisons and the
//     total decay power are tested. A default that tests the precursors there would refuse every
//     long cooling slab at odd N: R_N has a real zero on the negative axis (R_1(z) < 0 for
//     z < -3, T4 Prop. 5.10), so a precursor group with lambda h beyond it ends the slab
//     negative, and lambda_6 = 3/s needs h < 1 s. The total decay power is what leaves the module
//     as a heat source (T4 5.6 lists it); if it rejects a slab, the case is reported with its
//     figures and the test is not switched off.
//   - Hand-over to a solved phase. The start state of every solved slab (n, precursors, poisons)
//     is tested for sign at the start of advance(), after set_state and after a prescribed
//     phase. A negative value is an input error (D19): advance() returns false with
//     last_failure_kind() == FailureKind::negative_start_state and a message that names the
//     variable, its value and the time. There is no halving (it cannot repair a start value) and
//     no built-in repair: a negative precursor is not clipped to zero. Two documented ways keep
//     a prescribed phase admissible before a hand-over: MarchOptions::enforce_precursors_prescribed
//     (default off; the slab size must then resolve the fastest group), or an even time degree N
//     for the cooling phase (for N = 2 the Pade numerator 1 + 2z/5 + z^2/20 has no real zero).
//     SlabRecord::precursors_negative and precursor_most_negative report the prescribed-mode
//     precursors that the default leaves unenforced.
//   - MarchOptions::sign_halving = false switches the whole sign enforcement (slab end and start
//     state) off; it exists to show the raw DG slab in tests.
//   - Interior enclosure (report only). The interior polynomials of n, the precursors, the
//     poisons and the total decay power are enclosed with cheb::bernstein_bounds and the
//     smallest relative lower bound is recorded per slab. The interior test of T4 5.6 (reject a
//     slab whose interior minimum is below -tau times its maximum) is not implemented: tau = 1e-3
//     is a chosen tolerance in a library default (D16). The enclosure (cheb::bernstein_bounds) stays a
//     reported indicator; T4 5.6 and 8 item 3 are amended by the theory track (ADR 0039 section 3, which
//     closes the earlier D16 conflict). For N = 2 and 3 at a -15 beta scram the interior of n
//     goes negative by 36-47 % of its maximum while the slab end is positive (review of #115).
//
// Step guard margin. For odd N the guard uses z*_N itself, the value at which the interior
// minimum of the scalar growing mode is exactly zero; the computed z*_N is the lower end of
// the final bisection bracket, so it lies on the non-negative side. No further margin is
// applied: the guard is a statement about the scalar mode u' = omega u (it does not bound the
// interior of the coupled system in any case, and the coupled TH modes are not in omega), a
// margin factor would have no derivation (D16), and the sign test above enforces the slab-end
// sign exactly. For even N T4 binds p_N/2, which already lies well inside the region where the
// interior stays positive.

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "stdg/cheb/bernstein.hpp"
#include "stdg/kinetics/slab.hpp"
#include "stdg/kinetics/step_guard.hpp"
#include "stdg/solver/dense_lu.hpp"
#include "stdg/solver/kinsol_solver.hpp"

namespace stdg::kinetics {

/// The other side of the border (e.g. heat structures and fluid): unknowns X over the slab.
template <std::size_t N>
class Coupling {
public:
  virtual ~Coupling() = default;
  [[nodiscard]] virtual index_t size() const = 0;
  /// Magnitudes U of the unknowns from the slab-start state (D17 u_scale = 1/U).
  [[nodiscard]] virtual std::vector<real> magnitudes() const = 0;
  /// Declared floating-point operation count n of one residual row (D17 round-off bound
  /// gamma_n). X is laid out as fields of N+1 Chebyshev coefficients.
  [[nodiscard]] virtual std::size_t operation_count() const = 0;
  virtual void set_slab(real t0, real h) = 0;
  virtual void initial_guess(std::span<real> X) const = 0;
  /// Called with the converged slab solution before the march moves on.
  virtual void accept(std::span<const real> X) = 0;
  /// Observable coefficients z (num_observables (N+1)) and dz/dX (row-major, z x size()).
  virtual void observables(std::span<const real> X, std::span<real> z, std::span<real> dzdX) const = 0;
  /// Residual of the coupled rows given the fission and decay power series (N+1 each).
  virtual void residual(std::span<const real> X, std::span<const real> p_fis, std::span<const real> p_dh,
                        std::span<real> R) const = 0;
  /// dR/dX (size()^2) and dR/d(p_fis, p_dh) (size() x 2(N+1)), row-major.
  virtual void jacobian(std::span<const real> X, std::span<const real> p_fis, std::span<const real> p_dh,
                        std::span<real> JXX, std::span<real> JXp) const = 0;
};

struct MarchOptions {
  bool step_guard = true;
  /// Sign enforcement (see the file comment): halve a slab whose enforced slab-end value is
  /// negative, and refuse a solved slab whose start state is negative. Off only to show the
  /// unguarded DG solution in tests.
  bool sign_halving = true;
  /// Enforce the slab-end precursors also when the amplitude is prescribed (D39). Default off:
  /// in that mode no row reads them. The slab size must then resolve the fastest group, or the
  /// slab fails after kMaxHalvings halvings.
  bool enforce_precursors_prescribed = false;
  solver::Strategy strategy = solver::Strategy::line_search;
};

struct SlabRecord {
  real t0 = 0, h = 0;
  std::vector<real> Y;      ///< kinetics coefficients
  std::vector<real> X;      ///< coupled unknowns (empty standalone)
  std::vector<real> y_end;  ///< slab-end state
  real power_end = 0;       ///< P/P0 at the slab end
  long newton = 0, krylov = 0;
  real omega = -std::numeric_limits<real>::infinity();  ///< guard growth rate (real)
  real max_real_part = -std::numeric_limits<real>::infinity();
  /// Halvings of the requested (guarded) slab that produced this slab (sign test).
  int halvings = 0;
  /// Smallest lower bound of cheb::bernstein_bounds relative to its max_abs, over n, d_i,
  /// poisons and the total decay power (report only; >= 0 certifies non-negativity of all).
  real bernstein_ratio = 1;
  index_t bernstein_var = -1;  ///< variable attaining it (-1: total decay power)
  /// Prescribed amplitude, precursors not enforced: number of precursor groups with a negative
  /// slab-end value, and the most negative one relative to its D17 magnitude (<= 0; 0 if none).
  /// Always 0 in the other modes (the precursors are enforced there).
  int precursors_negative = 0;
  real precursor_most_negative = 0;
};

/// Why the last advance() failed (D39: a negative start state is an input error, D19).
enum class FailureKind { none, solve, negative_slab_end, negative_start_state };

template <std::size_t N>
class PointKineticsMarch {
public:
  static constexpr std::size_t n1 = N + 1;
  /// Largest number of successive halvings of one slab by the sign test (file comment).
  static constexpr int kMaxHalvings = 5;
  /// Pseudo variable index of the total decay power in the sign test.
  static constexpr index_t kTotalDecayPower = -2;

  PointKineticsMarch(solver::Context& ctx, KineticsSlab<N> slab, MarchOptions opt = {},
                     Coupling<N>* coupling = nullptr)
      : ctx_(&ctx), slab_(std::move(slab)), opt_(opt), cpl_(coupling), facj_(slab_) {
    nk_ = static_cast<std::size_t>(slab_.size());
    nx_ = cpl_ ? static_cast<std::size_t>(cpl_->size()) : 0;
    nz_ = static_cast<std::size_t>(slab_.observable_size());
    expects(nz_ == 0 || cpl_ != nullptr, "PointKineticsMarch: feedback observables need a Coupling");
    y_.assign(static_cast<std::size_t>(slab_.num_vars()), 0.0);
    build_solver();
  }

  // the factorization objects hold a pointer to slab_
  PointKineticsMarch(const PointKineticsMarch&) = delete;
  PointKineticsMarch& operator=(const PointKineticsMarch&) = delete;

  void set_state(real t, std::vector<real> y) {
    expects(y.size() == y_.size(), "PointKineticsMarch::set_state: size");
    t_ = t;
    y_ = std::move(y);
  }
  [[nodiscard]] real time() const noexcept { return t_; }
  [[nodiscard]] const std::vector<real>& state() const noexcept { return y_; }
  [[nodiscard]] const std::vector<SlabRecord>& records() const noexcept { return rec_; }
  [[nodiscard]] KineticsSlab<N>& slab() noexcept { return slab_; }
  [[nodiscard]] const std::string& last_failure() const noexcept { return failure_; }
  [[nodiscard]] FailureKind last_failure_kind() const noexcept { return failure_kind_; }
  void keep_records(bool on) { keep_ = on; }

  /// Advance by h (split by the step guard if needed). Returns false on a failed slab solve.
  bool advance(real h) {
    expects(h > 0, "PointKineticsMarch::advance: h > 0");
    failure_kind_ = FailureKind::none;
    if (opt_.sign_halving && !slab_.prescribed_amplitude() && !start_state_admissible()) return false;
    index_t nsub = 1;
    real om = -std::numeric_limits<real>::infinity(), mr = om;
    if (opt_.step_guard && !slab_.prescribed_amplitude()) {
      const GrowthRate g = growth_at(t_, h);
      om = g.omega_real;
      mr = g.max_real_part;
      if (om > 0) {
        const real lim = step_guard_limit<N>();
        if (h * om > lim) nsub = static_cast<index_t>(std::ceil(h * om / lim));
      }
    }
    const real hs = h / static_cast<real>(nsub);
    for (index_t s = 0; s < nsub; ++s) {
      const real t1 = (s + 1 == nsub) ? t_ + (h - hs * static_cast<real>(s)) : t_ + hs;
      if (!one_slab(t1 - t_, om, mr)) return false;
    }
    return true;
  }

  /// March to t_end in uniform slabs of (at most) h.
  bool run(real t_end, real h) {
    while (t_ < t_end * (1 - 4 * std::numeric_limits<real>::epsilon()) && t_end - t_ > 0) {
      const real step = std::min(h, t_end - t_);
      if (!advance(step)) return false;
    }
    return true;
  }

private:
  /// Name of a core variable (n, d_i with i = 1..G, iota, chi, pi, sigma) for failure messages.
  std::string variable_name(index_t v) const {
    const Layout& L = slab_.layout();
    if (v == L.n()) return "n";
    if (v < L.iota()) return "precursor d_" + std::to_string(v);
    static const char* const pn[4] = {"iota", "chi", "pi", "sigma"};
    return std::string("poison ") + pn[v - L.iota()];
  }

  /// Exact sign test of the start state of a solved slab (n, precursors, poisons): D19 input error.
  bool start_state_admissible() {
    const Layout& L = slab_.layout();
    for (index_t v = 0; v < L.core(); ++v) {
      const real x = y_[static_cast<std::size_t>(v)];
      if (x < 0) {
        failure_kind_ = FailureKind::negative_start_state;
        failure_ = "input error (D19): negative start state of " + variable_name(v) + " = " + std::to_string(x) +
                   " at t = " + std::to_string(t_) + "; the solved slab is not attempted (no halving, no clipping)";
        return false;
      }
    }
    return true;
  }

  GrowthRate growth_at(real t, real h) const {
    // extreme rho_ext over the slab's padded nodes (the largest gives the largest growth rate,
    // the inhour root being increasing in rho), feedback frozen at the upwind observables
    const auto& x = GalerkinOps<N>::nodes();
    real rho = -std::numeric_limits<real>::infinity();
    for (const real xi : x) rho = std::max(rho, rho_ext_at(t + 0.5 * h * (xi + 1)));
    rho += feedback_rho_upwind();
    std::size_t dim = 0;
    const auto A = core_linearisation(slab_.model(), y_, rho, dim);
    return growth_rate(A, dim);
  }
  real rho_ext_at(real t) const { return slab_.rho_ext(t); }
  real feedback_rho_upwind() const { return fb_upwind_; }

  bool one_slab(real h, real om, real mr, int depth = 0) {
    slab_.set_slab(t_, h, y_);
    if (cpl_) cpl_->set_slab(t_, h);
    jac_ok_ = false;  // the slab changed: the cached Jacobian is stale
    std::vector<real> u(nx_ + nk_);
    if (cpl_) cpl_->initial_guess(std::span<real>(u).subspan(0, nx_));
    slab_.initial_guess(std::span<real>(u).subspan(nx_, nk_));
    const solver::SolveResult r = kin_->solve(u);
    if (!r.converged()) {
      failure_ = r.message;
      failure_kind_ = FailureKind::solve;
      return false;
    }
    const auto Y = std::span<const real>(u).subspan(nx_, nk_);
    SlabRecord rec;
    rec.t0 = t_;
    rec.h = h;
    rec.halvings = depth;
    rec.y_end = slab_.end_values(Y);
    std::vector<real> pf(n1), pd(n1);
    slab_.power(Y, pf, pd);
    const Layout& Lc = slab_.layout();
    const bool presc = slab_.prescribed_amplitude();
    const bool precursors_enforced = !presc || opt_.enforce_precursors_prescribed;
    if (opt_.sign_halving) {
      // Exact sign test on the enforced slab-end values (file comment, D39): n (solved only),
      // the precursors (solved, or prescribed with the switch), the poisons, and the total decay
      // power (the Chebyshev series at xi = 1 is the sum of its coefficients).
      index_t neg = -1;
      real neg_value = 0;
      for (index_t v = 0; v < Lc.core() && neg < 0; ++v) {
        const bool is_n = v == Lc.n(), is_prec = v >= 1 && v <= Lc.G;
        if ((is_n && presc) || (is_prec && !precursors_enforced)) continue;
        if (rec.y_end[static_cast<std::size_t>(v)] < 0) {
          neg = v;
          neg_value = rec.y_end[static_cast<std::size_t>(v)];
        }
      }
      if (neg < 0 && slab_.model().decay_heat) {
        real dh = 0;
        for (const real c : pd) dh += c;
        if (dh < 0) {
          neg = kTotalDecayPower;
          neg_value = dh;
        }
      }
      if (neg != -1) {
        if (depth >= kMaxHalvings) {
          failure_kind_ = FailureKind::negative_slab_end;
          failure_ = "negative slab-end value of " + (neg == kTotalDecayPower ? std::string("total decay power") : variable_name(neg)) +
                     " = " + std::to_string(neg_value) + " at t = " + std::to_string(t_) + " after " +
                     std::to_string(kMaxHalvings) + " halvings (h = " + std::to_string(h) + ")";
          return false;
        }
        const real h1 = 0.5 * h;
        if (!one_slab(h1, om, mr, depth + 1)) return false;
        return one_slab(h - h1, om, mr, depth + 1);
      }
    }
    if (presc && !precursors_enforced) {
      const auto mk = slab_.unknown_magnitudes();
      for (index_t v = 1; v <= Lc.G; ++v) {
        const real x = rec.y_end[static_cast<std::size_t>(v)];
        if (!(x < 0)) continue;
        ++rec.precursors_negative;
        const real U = mk[static_cast<std::size_t>(v) * n1];
        rec.precursor_most_negative = std::min(rec.precursor_most_negative, U > 0 ? x / U : x);
      }
    }
    rec.newton = r.stats.nonlinear_iterations;
    rec.krylov = r.stats.linear_iterations;
    rec.omega = om;
    rec.max_real_part = mr;
    for (std::size_t k = 0; k < n1; ++k) rec.power_end += pf[k] + pd[k];
    positivity_report(Y, pd, rec);
    if (cpl_) {
      const auto X = std::span<const real>(u).subspan(0, nx_);
      std::vector<real> z(nz_), dz(nz_ * nx_);
      cpl_->observables(X, z, dz);
      fb_upwind_ = upwind_feedback(z);
      cpl_->accept(X);
      if (keep_) rec.X.assign(X.begin(), X.end());
    }
    if (keep_) rec.Y.assign(Y.begin(), Y.end());
    y_ = rec.y_end;
    t_ += h;
    rec_.push_back(std::move(rec));
    return true;
  }

  real upwind_feedback(std::span<const real> z) const {
    // sum_r R_r(z_r(t_{n+1}^-)): the observables' slab-end values
    real s = 0;
    for (std::size_t r = 0; r * n1 < z.size(); ++r) {
      real zr = 0;
      for (std::size_t k = 0; k < n1; ++k) zr += z[r * n1 + k];
      s += slab_.feedback()[r].value(zr);
    }
    return s;
  }

  void positivity_report(std::span<const real> Y, std::span<const real> pd, SlabRecord& rec) const {
    const Layout& L = slab_.layout();
    auto test = [&](std::span<const real> c, index_t var) {
      const cheb::BernsteinBounds b = cheb::bernstein_bounds(c);
      const real ratio = b.max_abs > 0 ? b.min / b.max_abs : 0.0;
      if (ratio < rec.bernstein_ratio) {
        rec.bernstein_ratio = ratio;
        rec.bernstein_var = var;
      }
    };
    for (index_t v = 0; v < L.core(); ++v) test(Y.subspan(static_cast<std::size_t>(v) * n1, n1), v);
    if (slab_.model().decay_heat) test(pd, -1);
  }

  void build_solver() {
    solver::NonlinearProblem p;
    p.size = static_cast<index_t>(nx_ + nk_);
    p.residual = [this](std::span<const real> u, std::span<real> f) {
      eval_residual(u, f);
      return solver::CallbackStatus::ok;
    };
    // The preconditioner is the exact inverse of the Jacobian at the iterate KINSOL passes in
    // (refreshed whenever that iterate changes), so every Krylov solve gives the exact Newton step.
    p.prec_setup = [this](std::span<const real> u, std::span<const real>) {
      return ensure_jacobian(u) ? solver::CallbackStatus::ok : solver::CallbackStatus::unrecoverable;
    };
    p.prec_solve = [this](std::span<const real> u, std::span<const real>, std::span<real> v) {
      if (!ensure_jacobian(u)) return solver::CallbackStatus::unrecoverable;
      if (cpl_) {
        const bool eq = !eq_r_.empty();
        if (eq)
          for (std::size_t i = 0; i < v.size(); ++i) v[i] *= eq_r_[i];
        solver::lu_solve(dense_lu_, static_cast<index_t>(nx_ + nk_), dense_piv_, v);
        if (eq)
          for (std::size_t i = 0; i < v.size(); ++i) v[i] *= eq_c_[i];
      } else {
        facj_.solve_in_place(v);
      }
      return solver::CallbackStatus::ok;
    };
    p.jac_times_vec = [this](std::span<const real> u, std::span<const real> v, std::span<real> jv, bool) {
      if (!ensure_jacobian(u)) return solver::CallbackStatus::unrecoverable;
      if (cpl_) {
        const std::size_t n = nx_ + nk_;
        for (std::size_t i = 0; i < n; ++i) {
          real s = 0;
          for (std::size_t j = 0; j < n; ++j) s += jv_dense_[i * n + j] * v[j];
          jv[i] = s;
        }
      } else {
        facj_.apply(v, jv);
      }
      return solver::CallbackStatus::ok;
    };
    p.scaling = [this](std::span<const real> u0, std::span<real> us, std::span<real> fs) { scaling(u0, us, fs); };
    solver::KinsolOptions ko;  // KINSOL default tolerances (D16)
    ko.strategy = opt_.strategy;
    kin_ = std::make_unique<solver::KinsolSolver>(*ctx_, std::move(p), ko);
  }

  void eval_residual(std::span<const real> u, std::span<real> f) {
    const auto X = u.subspan(0, nx_);
    const auto Y = u.subspan(nx_, nk_);
    std::vector<real> z(nz_);
    if (cpl_) {
      std::vector<real> dz(nz_ * nx_);
      cpl_->observables(X, z, dz);
      std::vector<real> pf(n1), pd(n1);
      slab_.power(Y, pf, pd);
      cpl_->residual(X, pf, pd, f.subspan(0, nx_));
    }
    slab_.residual(Y, z, f.subspan(nx_, nk_));
  }

  /// Dense bordered Jacobian [[dRX/dX, dRX/dp Jp], [dRK/dz dz/dX, J_KK]].
  void assemble_dense(std::span<const real> u, std::vector<real>& J) const {
    const std::size_t n = nx_ + nk_;
    J.assign(n * n, 0.0);
    const auto X = u.subspan(0, nx_);
    const auto Y = u.subspan(nx_, nk_);
    std::vector<real> z(nz_), dz(nz_ * nx_);
    cpl_->observables(X, z, dz);
    std::vector<real> pf(n1), pd(n1);
    slab_.power(Y, pf, pd);
    std::vector<real> JXX(nx_ * nx_), JXp(nx_ * 2 * n1), Jp(2 * n1 * nk_), Jz(nk_ * nz_), JKK(nk_ * nk_);
    cpl_->jacobian(X, pf, pd, JXX, JXp);
    slab_.power_jacobian(Jp);
    slab_.jacobian_observables(Y, z, Jz);
    slab_.jacobian(Y, z, JKK);
    for (std::size_t i = 0; i < nx_; ++i) {
      for (std::size_t j = 0; j < nx_; ++j) J[i * n + j] = JXX[i * nx_ + j];
      for (std::size_t c = 0; c < nk_; ++c) {
        real s = 0;
        for (std::size_t q = 0; q < 2 * n1; ++q) s += JXp[i * 2 * n1 + q] * Jp[q * nk_ + c];
        J[i * n + nx_ + c] = s;
      }
    }
    for (std::size_t r = 0; r < nk_; ++r) {
      for (std::size_t j = 0; j < nx_; ++j) {
        real s = 0;
        for (std::size_t q = 0; q < nz_; ++q) s += Jz[r * nz_ + q] * dz[q * nx_ + j];
        J[(nx_ + r) * n + j] = s;
      }
      for (std::size_t c = 0; c < nk_; ++c) J[(nx_ + r) * n + nx_ + c] = JKK[r * nk_ + c];
    }
  }

public:
  /// Dense bordered Jacobian at u (coupled mode; for tests and diagnostics).
  [[nodiscard]] std::vector<real> dense_jacobian(std::span<const real> u) const {
    std::vector<real> J;
    assemble_dense(u, J);
    return J;
  }
  /// Residual at u (coupled layout [X | Y]); the slab must have been set.
  void residual(std::span<const real> u, std::span<real> f) { eval_residual(u, f); }
  /// Prepare the current slab without solving (diagnostics).
  void prepare_slab(real h) {
    jac_ok_ = false;
    slab_.set_slab(t_, h, y_);
    if (cpl_) cpl_->set_slab(t_, h);
  }

private:
  /// Assemble (and factorize) the exact Jacobian at u unless it is already the current one.
  bool ensure_jacobian(std::span<const real> u) {
    if (jac_ok_ && std::equal(u.begin(), u.end(), jac_u_.begin(), jac_u_.end())) return jac_info_ == 0;
    jac_u_.assign(u.begin(), u.end());
    jac_ok_ = true;
    if (cpl_) {
      assemble_dense(u, jv_dense_);
      dense_lu_ = jv_dense_;
      if (!eq_r_.empty()) {
        const std::size_t n = nx_ + nk_;
        for (std::size_t r = 0; r < n; ++r)
          for (std::size_t c = 0; c < n; ++c) dense_lu_[r * n + c] *= eq_r_[r] * eq_c_[c];
      }
      dense_piv_.assign(nx_ + nk_, 0);
      jac_info_ = solver::lu_factor(dense_lu_, static_cast<index_t>(nx_ + nk_), dense_piv_);
    } else {
      facj_.assemble(u, {});
      jac_info_ = facj_.info();
    }
    return jac_info_ == 0;
  }

  void scaling(std::span<const real> u0, std::span<real> us, std::span<real> fs) {
    const std::size_t n = nx_ + nk_;
    std::vector<real> mag(n);
    if (cpl_) {
      const auto mx = cpl_->magnitudes();
      std::copy(mx.begin(), mx.end(), mag.begin());
    }
    const auto mk = slab_.unknown_magnitudes();
    std::copy(mk.begin(), mk.end(), mag.begin() + static_cast<std::ptrdiff_t>(nx_));
    for (std::size_t i = 0; i < n; ++i) us[i] = 1.0 / mag[i];
    // T = |J(u0)| U per row (Jacobian assembled without equilibration)
    eq_r_.clear();
    eq_c_.clear();
    facj_.set_equilibration({}, {});
    std::vector<real> T(n);
    if (cpl_) {
      std::vector<real> J;
      assemble_dense(u0, J);
      for (std::size_t i = 0; i < n; ++i) {
        real s = 0;
        for (std::size_t j = 0; j < n; ++j) s += std::abs(J[i * n + j]) * mag[j];
        T[i] = s;
      }
    } else {
      jac_ok_ = false;
      (void)ensure_jacobian(u0);  // a singular block shows up in prec_setup
      facj_.scaled_row_norms(mag, T);
    }
    // B = |R(u0)| per row, u0 being the canonical predictor
    std::vector<real> B(n);
    eval_residual(u0, B);
    constexpr real ur = std::numeric_limits<real>::epsilon();  // SUN_UNIT_ROUNDOFF
    const real cbrt_u = std::cbrt(ur);
    auto field = [&](std::size_t r0, std::size_t len, std::size_t ops) {
      const real nu = static_cast<real>(ops) * ur;
      const real gamma = nu / (1 - nu);
      real b = 0, t = 0;
      for (std::size_t i = r0; i < r0 + len; ++i) {
        b = std::max(b, std::abs(B[i]));
        t = std::max(t, T[i]);
      }
      const real S = std::max(b, 100 * gamma * t / cbrt_u);
      for (std::size_t i = r0; i < r0 + len; ++i) fs[i] = (S > 0 && std::isfinite(S)) ? 1.0 / S : 1.0;
    };
    if (cpl_) {
      const std::size_t len = nx_ % n1 == 0 ? n1 : 1;
      for (std::size_t r = 0; r < nx_; r += len) field(r, len, cpl_->operation_count());
    }
    const std::size_t ops = slab_.residual_operation_count();
    for (std::size_t r = nx_; r < n; r += n1) field(r, n1, ops);
    // the preconditioner equilibrates internally with (T, U) for the rest of the slab
    eq_r_.resize(n);
    eq_c_ = mag;
    for (std::size_t i = 0; i < n; ++i) eq_r_[i] = T[i] > 0 && std::isfinite(T[i]) ? 1.0 / T[i] : 1.0;
    if (!cpl_)
      facj_.set_equilibration(std::span<const real>(eq_r_).subspan(nx_), std::span<const real>(eq_c_).subspan(nx_));
    jac_ok_ = false;
  }

  solver::Context* ctx_;
  KineticsSlab<N> slab_;
  MarchOptions opt_;
  Coupling<N>* cpl_;
  typename KineticsSlab<N>::Factorization facj_;
  std::vector<real> jac_u_;
  bool jac_ok_ = false;
  index_t jac_info_ = 0;
  std::size_t nk_ = 0, nx_ = 0, nz_ = 0;
  std::unique_ptr<solver::KinsolSolver> kin_;
  std::vector<real> dense_lu_, jv_dense_, eq_r_, eq_c_;
  std::vector<index_t> dense_piv_;
  std::vector<real> y_;
  real t_ = 0;
  std::vector<SlabRecord> rec_;
  bool keep_ = true;
  std::string failure_;
  FailureKind failure_kind_ = FailureKind::none;
  real fb_upwind_ = 0;
};

}  // namespace stdg::kinetics
