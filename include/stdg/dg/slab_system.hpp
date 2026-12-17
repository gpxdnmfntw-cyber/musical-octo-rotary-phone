#pragma once
// One KINSOL system per space-time slab, assembled from several components. Owner: WP L0-D.
//
// A slab of the full plant model (PLAN.md D2, D8, D9) contains several kinds of unknowns
// that are solved monolithically: space-time DG coefficients of every pipe, of every
// radial heat structure, point-kinetics coefficients, junction states. Each of them is a
// SlabComponent that owns a contiguous range of the global unknown vector (element-blocked
// inside the range, D11) and contributes
//   * its residual rows, computed from a read-only view of the WHOLE vector (SlabState),
//     so that coupling terms (wall heat flux, reactivity feedback, junction states) can
//     read other components' unknowns;
//   * a partition of its unknowns into preconditioner blocks and the diagonal blocks
//     dF_own/du_own (element-block Jacobi; off-component coupling is left to the Krylov
//     solver);
//   * optionally the directional derivative F'(u) v of its rows (exact J v);
//   * optionally its "line" Jacobian: for a 1D component (pipe) the exact diagonal block
//     dF_own/du_own is (cyclic) block tridiagonal in the element index (T1 Prop. 5.2), and
//     its direct solve is the line preconditioner of T1 Rem. 5.5 / contract C10.
// SlabSystem concatenates the components and produces one solver::NonlinearProblem.
// See docs/dg.md for the design rationale.

#include <algorithm>
#include <span>
#include <stdexcept>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/dg/block_tridiagonal.hpp"
#include "stdg/solver/block_jacobi.hpp"
#include "stdg/solver/kinsol_solver.hpp"

namespace stdg::dg {

/// Thrown by a component's residual, Jacobian or J v when the state is outside the domain of
/// its physics (e.g. an EOS-invalid state). SlabSystem::problem() turns it into
/// solver::CallbackStatus::inadmissible (recoverable: KINSOL backtracks, issue #40); it is
/// never mapped to a silent zero contribution.
class InadmissibleState : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/// Read-only view of a global slab vector, split by component.
class SlabState {
public:
  SlabState(std::span<const real> all, std::span<const index_t> offsets) noexcept
      : all_(all), off_(offsets) {}
  /// Unknowns of component c.
  [[nodiscard]] std::span<const real> of(index_t c) const {
    const auto i = static_cast<std::size_t>(c);
    return all_.subspan(static_cast<std::size_t>(off_[i]),
                        static_cast<std::size_t>(off_[i + 1] - off_[i]));
  }
  [[nodiscard]] std::span<const real> all() const noexcept { return all_; }

private:
  std::span<const real> all_;
  std::span<const index_t> off_;
};

/// A part of the slab system owning a contiguous range of unknowns.
class SlabComponent {
public:
  SlabComponent() = default;
  SlabComponent(const SlabComponent&) = default;
  SlabComponent& operator=(const SlabComponent&) = default;
  SlabComponent(SlabComponent&&) = default;
  SlabComponent& operator=(SlabComponent&&) = default;
  virtual ~SlabComponent() = default;

  /// Number of unknowns owned.
  [[nodiscard]] virtual index_t size() const = 0;
  /// Partition of the own unknowns into contiguous preconditioner blocks (sum == size()).
  [[nodiscard]] virtual std::vector<index_t> block_sizes() const = 0;
  /// r <- own residual rows at the state u (u spans all components; `self` is this
  /// component's index in u).
  virtual void residual(const SlabState& u, index_t self, std::span<real> r) const = 0;
  /// Fill the own diagonal blocks P.block(first_block + k), k = 0..block_sizes().size()-1
  /// (blocks are zero on entry).
  virtual void block_jacobian(const SlabState& u, index_t self, solver::BlockJacobi& P,
                              index_t first_block) const = 0;
  /// Line structure of the own diagonal Jacobian block, if the component provides it.
  struct LineShape {
    bool available = false;
    bool periodic = false;
  };
  [[nodiscard]] virtual LineShape line_shape() const { return {}; }
  /// Fill T (sized block_sizes().size() rows of the common block size; zero on entry) with
  /// the own diagonal Jacobian block. Called only if line_shape().available.
  virtual void line_jacobian(const SlabState& /*u*/, index_t /*self*/,
                             BlockTridiagonal& /*T*/) const {}
  /// Scaling of the own unknowns and residual rows for KINSOL (PLAN.md D16), computed from
  /// the initial guess u0 at the start of every solve. Spans are the own slices, preset
  /// to 1. KINSOL stops when ||f_scale F||_inf <= uround^(1/3) (default fnormtol) or
  /// ||u_scale du|| <= uround^(2/3) (default scsteptol); the component chooses the scales
  /// so that these defaults mean "converged" for its discretization (see ScalarSlab).
  /// Used only by components that do not provide magnitude() (the D17 rule below).
  virtual void scaling(const SlabState& /*u0*/, index_t /*self*/, std::span<real> /*u_scale*/,
                       std::span<real> /*f_scale*/) const {}

  // ---- PLAN.md D17 (ADR 0017, amended by ADR 0054): per-slab scaling by SlabSystem ------
  // A component that returns true from magnitude() is scaled by SlabSystem with
  //   u_scale = 1/U,  f_scale = 1/S,  S_i = T_i max(B_f/T_f, 100 gamma_n / u^(1/3)),
  //   PTC mass = T/U   (stdg/solver/scaling.hpp),
  // where U = magnitude(u0), T = |J(u0)| U with J the own diagonal Jacobian block (the line
  // Jacobian if line_shape().available, else the element blocks; couplings to other
  // components are not included), f the residual field of the row, B_f = max |F_j(u0)| and
  // T_f = max T_j over every row j of field f in the whole system (all elements, every
  // component of the same field family), and n = operation_count() of the row's component.
  // u0 is the initial guess of the solve, which must be the canonical predictor (slab-start
  // state constant in time, with the new slab's boundary data).
  /// U <- magnitude of the own unknowns at u0 (SI; for a fluid phase stdg::euler::magnitude).
  /// Return false (default) to keep the component's own scaling().
  virtual bool magnitude(const SlabState& /*u0*/, index_t /*self*/, std::span<real> /*U*/) const {
    return false;
  }
  /// field[i] <- residual field id (>= 0) of own row i: one id per unknown field of the law
  /// (mass, momentum, energy of phase k, a volume fraction), the same in every element.
  /// Default 0.
  virtual void residual_fields(std::span<index_t> field) const {
    std::fill(field.begin(), field.end(), index_t{0});
  }
  /// Field family: components that return the same non-null key share their fields (field
  /// id k of one is field id k of the other) across the solve, as all pipes of one law do
  /// (ADR 0054). nullptr (default): the fields are the component's own.
  [[nodiscard]] virtual const void* residual_field_family() const { return nullptr; }
  /// Declared operation count n of one own residual entry (rounding bound gamma_n); must be
  /// > 0 for a component that provides magnitude().
  [[nodiscard]] virtual long operation_count() const { return 0; }
  /// Optional: jv <- own rows of F'(u) v. Return false if not provided.
  virtual bool jacobian_times_vector(const SlabState& /*u*/, const SlabState& /*v*/,
                                     index_t /*self*/, std::span<real> /*jv*/) const {
    return false;
  }
};

/// Concatenation of components into one nonlinear system.
class SlabSystem {
public:
  /// Register a component (non-owning; it must outlive the system and every problem made
  /// from it). Returns its index; unknowns are laid out in registration order.
  index_t add(SlabComponent& c);

  [[nodiscard]] index_t size() const noexcept { return off_.back(); }
  [[nodiscard]] index_t num_components() const noexcept {
    return static_cast<index_t>(comp_.size());
  }
  /// Offset of component c in the global vector.
  [[nodiscard]] index_t offset(index_t c) const { return off_.at(static_cast<std::size_t>(c)); }
  [[nodiscard]] std::span<real> slice(std::span<real> all, index_t c) const;
  [[nodiscard]] std::span<const real> slice(std::span<const real> all, index_t c) const;

  /// Whole residual F(u).
  void residual(std::span<const real> u, std::span<real> f) const;

  enum class Preconditioner {
    none,
    block_jacobi,  ///< exact element blocks (solver::BlockJacobi via KINSOL block_jacobian)
    line,          ///< exact (cyclic) block-tridiagonal solve per component (line_jacobian)
  };
  /// Source of the D17 quantity T = |J| U at the start of a solve (WP-PERF, issue #154; the
  /// question whether a held T is allowed is with the ruling on #91, ADR 0052 §6.4).
  enum class ScalingSource {
    recompute,  ///< J assembled at the initial guess u0 of every solve (default, PLAN.md D17)
    held,       ///< J of the last preconditioner setup (unfactorized), with U(u0) and B(u0) of
                ///< this solve; recomputed as above when no setup of the same kind exists.
                ///< The ADR 0054 factor then uses T_i and T_f of the held T, B_f current.
  };
  /// Counters of the linearizations (cumulative over the problems made from this system).
  struct LinearizationStats {
    long assemblies = 0;          ///< component Jacobian assemblies (scaling and setups)
    long shared = 0;              ///< setups that factorized the scaling's assembly at the same u
    long scaling_recomputed = 0;  ///< component scalings with T from an assembly at u0
    long scaling_held = 0;        ///< component scalings with T from a held linearization
    long invalidations = 0;       ///< calls of invalidate_linearization()
  };
  struct ProblemOptions {
    Preconditioner preconditioner = Preconditioner::block_jacobi;
    /// Exact J v from the components (default; else KINSOL's difference quotient). The exact
    /// tangent is linearized at the current iterate with fixed branches (T1 C10); a
    /// difference quotient differentiates max(), |.|, Godunov cases across their kinks.
    bool exact_jv = true;
    /// Source of T in the D17 scaling. NOT a path parameter (D24 §2): T enters f_scale, the
    /// scaling of KINSOL's stopping test, so `held` changes the D17 acceptance scaling and
    /// with it what is accepted. Whether that is allowed is pending the ruling on #91 (R2 of
    /// #154, ADR 0052 §6.4); until then use only the default `recompute` outside benchmarks.
    ScalingSource scaling_source = ScalingSource::recompute;
  };
  /// Nonlinear problem for KINSOL. Captures `this` (the system must outlive the solver).
  /// Shared linearization (WP-PERF): the Jacobian the D17 scaling assembles at the initial guess
  /// u0 is kept, and a preconditioner setup at bitwise the same u factorizes it instead of
  /// assembling again (KINSOL's first setup of a solve is at u0). Results are unchanged.
  [[nodiscard]] solver::NonlinearProblem problem(ProblemOptions opt) const;

  [[nodiscard]] const LinearizationStats& linearization_stats() const noexcept { return lstats_; }
  /// T = |J| U of the last scaling call (size() entries, 0 for rows without D17).
  [[nodiscard]] const std::vector<real>& terms() const noexcept { return T_; }

  /// Drop every kept or held linearization: the scaling assembly shared with the next setup,
  /// the held line factorizations and element blocks used for a held T. Call it, together
  /// with solver::KinsolSolver::invalidate_preconditioner(), whenever the system changes
  /// between solves (time step, troubled flags, degree, boundary type): the next scaling then
  /// recomputes T at its initial guess (ScalingSource::held included).
  void invalidate_linearization() const noexcept;

private:
  /// Scales of the whole system at u0 (ADR 0054) into us, fs and ptc_mass_: one factor
  /// B_f/T_f per residual field over all components (residual_field_family); with `held`, T
  /// (both T_i and T_f) from the held linearization, B and U current (D80).
  void d17_scaling(const SlabState& u0, std::span<real> us, std::span<real> fs,
                   ScalingSource src) const;
  /// T <- |J_c| U from the line or element-block Jacobian of component c (held or at u0).
  void d17_terms(const SlabState& u0, index_t c, std::span<const real> U, std::span<real> T,
                 ScalingSource src) const;
  /// u equals (bitwise) the point of the kept scaling assembly.
  [[nodiscard]] bool at_lin_point(std::span<const real> u) const;

  /// Per component: the assembly of the last scaling (at lin_u_) and, for ScalingSource::held
  /// with element blocks, the unfactorized blocks of the last setup.
  struct Linearization {
    BlockTridiagonal line;       // line Jacobian assembled by the scaling
    solver::BlockJacobi blocks;  // element blocks (scaling assembly, or copy of the last setup)
    bool line_at_u = false;      // `line` was assembled at lin_u_ and not yet used by a setup
    bool blocks_at_u = false;    // `blocks` was assembled at lin_u_ and not yet used by a setup
    bool blocks_held = false;    // `blocks` holds the unfactorized blocks of the last setup
  };

  std::vector<SlabComponent*> comp_;
  mutable std::vector<BlockTridiagonal> lines_;  // line preconditioner storage
  mutable std::vector<char> lines_ok_;           // lines_[c] holds a successful factorization
  mutable std::vector<Linearization> lin_;       // shared / held linearizations
  mutable std::vector<real> lin_u_;              // point of the kept scaling assembly
  mutable std::vector<real> ptc_mass_;           // PTC mass of the last scaling call
  mutable std::vector<real> f0_, U_, T_, B_;     // scaling work space
  mutable std::vector<index_t> field_;
  mutable LinearizationStats lstats_;
  std::vector<index_t> off_{0};
};

}  // namespace stdg::dg
