#pragma once
// Steady residual interface of the steady-state driver (WP-SS, issue #88; theory T8, PR #123).
//
// A SteadySystem is the spatial residual G(w; theta) of a model (T8 (1.1)): the unknown w holds
// the spatial Chebyshev coefficients of every field (no time direction), theta the class C
// parameters of the model (D21, D28). The driver adds the borders of a closed system (T8
// Prop. 3.2) and the calibration rows (T8 (8.1)) around it. It needs from the system only
//
//   residual            G(w; theta)
//   jacobian            the field Jacobian J = dG/dw, exactly, in the block structure of a
//                       pipe network (precond::NetworkMatrix: one BlockLine per pipe, nodes and
//                       attachments); the driver adds its global unknowns (border multipliers
//                       and parameters) as the globals of that matrix
//   parameter_jacobian  the column G_theta_k = dG/dtheta_k, exactly
//   magnitude           the D17 magnitude U of every unknown at w (PLAN.md D17)
//   residual_fields     the residual field id of every row: one per unknown field of the law
//                       over the whole system (ADR 0054, D79)
//   operation_count     the declared operation count n of one residual entry (gamma_n of D17)
//
// The slab implementation (slab_steady.hpp) obtains G from the slab residual of the constant
// predictor (T8 Prop. 2.1(a), R1), so there is no separate steady physics code path.

#include <span>

#include "stdg/core.hpp"
#include "stdg/precond/network.hpp"

namespace stdg::steady {

class SteadySystem {
public:
  SteadySystem() = default;
  SteadySystem(const SteadySystem&) = default;
  SteadySystem& operator=(const SteadySystem&) = default;
  SteadySystem(SteadySystem&&) = default;
  SteadySystem& operator=(SteadySystem&&) = default;
  virtual ~SteadySystem() = default;

  /// Number of field unknowns n.
  [[nodiscard]] virtual index_t size() const = 0;
  /// Number of model parameters p that parameter_jacobian() can differentiate.
  [[nodiscard]] virtual index_t parameters() const { return 0; }
  /// Block structure of J (globals = 0; the driver adds its own).
  [[nodiscard]] virtual precond::NetworkStructure structure() const = 0;
  /// G <- G(w; theta). Throws dg::InadmissibleState for a state outside the model domain.
  virtual void residual(std::span<const real> w, std::span<const real> theta,
                        std::span<real> G) const = 0;
  /// Fill the field part of M (pipes, nodes, attachments, node rows and columns of the
  /// border) with J(w; theta). M is zero on entry and its structure has the pipes and nodes of
  /// structure() plus globals that this function must not touch.
  virtual void jacobian(std::span<const real> w, std::span<const real> theta,
                        precond::NetworkMatrix& M) const = 0;
  /// col <- dG/dtheta_k at (w; theta), k < parameters().
  virtual void parameter_jacobian(std::span<const real> /*w*/, std::span<const real> /*theta*/,
                                  index_t /*k*/, std::span<real> /*col*/) const {
    throw contract_violation("SteadySystem: parameter_jacobian not provided");
  }
  /// U <- D17 magnitude of every field unknown at w (all > 0 and finite where defined).
  virtual void magnitude(std::span<const real> w, std::span<real> U) const = 0;
  /// field[i] <- residual field id (>= 0) of row i: one id per unknown field of the law, the
  /// same in every element and pipe (ADR 0054, D79); rows of one field share B_f / T_f.
  virtual void residual_fields(std::span<index_t> field) const = 0;
  /// Declared operation count of one residual entry (> 0).
  [[nodiscard]] virtual long operation_count() const = 0;
};

}  // namespace stdg::steady
