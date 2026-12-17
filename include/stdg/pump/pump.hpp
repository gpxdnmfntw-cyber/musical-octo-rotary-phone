#pragma once
// Pump model: rated data, homologous head and torque, friction torque, shaft dynamics in
// the time-DG slab, two-phase degradation interface (WP-PUMP, issue #82; T6 §8.4).
//
// Head and hydraulic torque (T6 Definition 8.1):
//     H = H_R r^2 W_H(c, s),   tau_hyd = tau_R (rho/rho_R) r^2 W_B(c, s),
// a = omega/omega_R, v = Q/Q_R, r^2 = a^2 + v^2, (c, s) = (a, v)/r. The torque scales with
// the density of the pumped fluid (homologous similarity at fixed geometry); the head in
// metres does not. With r^2 W = r^2 E(a/r) + r v O(a/r) both are C^1 in (a, v), with value
// and gradient zero at a = v = 0, which is used exactly there (no regularisation).
//
// Friction torque (bearings, seals, windage), a data input: tau_fr = f1 a + f2 a|a|
// (C^1 in a; opposes the rotation in both directions), with f1 = f2 = 0 by default and no
// other library default (ADR 0031 section 7). It acts on the shaft only and is not a heat
// source of the fluid: the fluid energy receives tau_hyd omega (node.hpp). The sign
// convention of every torque: positive tau_hyd and tau_fr decelerate a positive speed.
//
// Shaft (T6 §8.4): I d omega/dt = tau_motor - tau_hyd - tau_fr. In the slab t in
// [t_a, t_b], tau = (2t - t_a - t_b)/dt, the speed is a Chebyshev series of degree Nt and
// satisfies the upwind time-DG form of cheb/lifting.hpp,
//     L_tau omega^ - l^- omega_prev - (dt/2) Pi_Nt [ g ] = 0,   g = (tau_m - tau_hyd - tau_fr)/I,
// with g evaluated at the Mt+1 = 2Nt+2 padded CGL nodes in tau, interpolated (DCT-I) and
// projected (unweighted L2, l2_project). time_dg_rows() below is that row for any
// right-hand side; the pump node uses it for the node mass, energy and shaft rows.
//
// Second-law admissibility (T6 Proposition 8.2(b)): the power dissipated in the pump,
// tau_hyd omega - rho g H Q, is non-negative in all four quadrants iff
//     W_B(theta) cos theta - eta_R W_H(theta) sin theta >= 0,  eta_R = rho_R g H_R Q_R/(tau_R omega_R).
// admissibility() reports the minimum over theta; it does not reject (D16, T6 §8.4: a check
// to run on input data).

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
#include <span>

#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/lifting.hpp"
#include "stdg/cheb/matrix.hpp"
#include "stdg/cheb/projection.hpp"
#include "stdg/core.hpp"
#include "stdg/pump/homologous.hpp"
#include "stdg/pump/scalar.hpp"

namespace stdg::pump {

/// Standard gravity [m/s^2] (CGPM 1901 conventional value).
inline constexpr real standard_gravity = 9.80665;

/// Rated (best-efficiency) data of a pump; SI units.
struct RatedData {
  real head = 0;     ///< H_R [m]
  real flow = 0;     ///< Q_R [m^3/s]
  real speed = 0;    ///< omega_R [rad/s]
  real density = 0;  ///< rho_R [kg/m^3], density at which tau_R was stated
  real torque = 0;   ///< tau_R [N m], hydraulic torque at the rated point
  real inertia = 0;  ///< I [kg m^2], pump + motor + flywheel
  /// Rated efficiency rho_R g H_R Q_R / (tau_R omega_R).
  [[nodiscard]] real efficiency(real g = standard_gravity) const {
    return density * g * head * flow / (torque * speed);
  }
};

/// Friction torque tau_fr = f1 a + f2 a|a| [N m], a = omega/omega_R. Both default to zero;
/// not deposited in the fluid (ADR 0031 section 7).
struct FrictionTorque {
  real linear = 0;     ///< f1
  real quadratic = 0;  ///< f2
};

/// Two-phase degradation (interface only; T6 §8.4: degradation multipliers are data and
/// belong to L7). The form common to system codes (e.g. MELCOR's homologous pump model,
/// SAND2019-13343PE, read 2026-12-16): W = W_1 - M(alpha) (W_1 - W_2), with W_1 the
/// single-phase curve, W_2 the fully degraded curve and M a multiplier in the void fraction.
/// D15: M is a Chebyshev series in alpha, W_2 a HomologousCurve. Not used by the
/// single-phase pump node of this work package.
class Degradation {
public:
  virtual ~Degradation() = default;
  /// Head and torque multipliers M_H(alpha), M_B(alpha) in [0, 1] and their derivatives.
  virtual void multipliers(real alpha, real& m_h, real& dm_h, real& m_b, real& dm_b) const = 0;
  /// Fully degraded curves W_H2, W_B2.
  [[nodiscard]] virtual const HomologousCurve& degraded_head() const = 0;
  [[nodiscard]] virtual const HomologousCurve& degraded_torque() const = 0;
};

/// Result of the admissibility check.
struct Admissibility {
  real min_value = 0;  ///< min over theta of W_B cos - eta_R W_H sin
  real theta_min = 0;
  [[nodiscard]] bool admissible() const { return min_value >= 0; }
};

struct PumpModel {
  RatedData rated;
  HomologousCurve head_curve;    ///< W_H
  HomologousCurve torque_curve;  ///< W_B
  FrictionTorque friction;
  real gravity = standard_gravity;
  std::shared_ptr<const Degradation> degradation;  ///< null: single phase (interface only)

  /// r^2 W(c, s) at (a, v), C^1 with zero value and gradient at the origin.
  template <class T>
  [[nodiscard]] static T suter(const HomologousCurve& w, const T& a, const T& v) {
    const T r2 = a * a + v * v;
    if (val(r2) == 0) return T(0.0) * a;
    const T r = sqrt_t(r2);
    return r2 * w.eval(a / r, v / r);
  }
  /// Head H [m].
  template <class T>
  [[nodiscard]] T head(const T& a, const T& v) const {
    return rated.head * suter(head_curve, a, v);
  }
  /// Hydraulic torque [N m] for fluid density rho.
  template <class T>
  [[nodiscard]] T hydraulic_torque(const T& a, const T& v, const T& rho) const {
    return (rated.torque / rated.density) * rho * suter(torque_curve, a, v);
  }
  /// Friction torque [N m].
  template <class T>
  [[nodiscard]] T friction_torque(const T& a) const {
    return friction.linear * a + friction.quadratic * signed_square(a);
  }
  /// Right-hand side of the shaft ODE, (tau_m - tau_hyd - tau_fr)/I [rad/s^2].
  template <class T>
  [[nodiscard]] T shaft_rhs(const T& omega, const T& Q, const T& rho, real tau_motor) const {
    const T a = omega / rated.speed, v = Q / rated.flow;
    return (tau_motor - hydraulic_torque(a, v, rho) - friction_torque(a)) / rated.inertia;
  }

  /// T6 Prop 8.2(b) on `samples` equally spaced angles.
  [[nodiscard]] Admissibility admissibility(std::size_t samples = 4096) const {
    const real eta = rated.efficiency(gravity);
    Admissibility r{std::numeric_limits<real>::infinity(), 0};
    for (std::size_t k = 0; k < samples; ++k) {
      const real th = -std::numbers::pi + 2 * std::numbers::pi * static_cast<real>(k) / static_cast<real>(samples);
      const real c = std::cos(th), s = std::sin(th);
      const real g = torque_curve.w(c, s) * c - eta * head_curve.w(c, s) * s;
      if (g < r.min_value) r = {g, th};
    }
    return r;
  }
};

/// Padded time degree of a slab of degree Nt: Mt = 2 Nt + 1 (#29 amendment, T6 Def 4.1(ii)).
template <std::size_t Nt>
inline constexpr std::size_t padded_degree = 2 * Nt + 1;

/// Upwind time-DG rows of y' = g on one slab (see the file comment):
///     R = L_tau y^ - l^- y_prev - (dt/2) Pi_Nt I_Mt g,
/// y^ (Nt+1 Chebyshev coefficients), g (Mt+1 values at the padded CGL nodes tau_k = cos(pi k/Mt)).
/// Slab conservation: R = 0 implies y(+1) = y_prev + (dt/2) int I_Mt g (cheb/lifting.hpp).
template <std::size_t Nt>
void time_dg_rows(std::span<const real> y, real y_prev, real dt,
                  std::span<const real> g_nodes, std::span<real> R) {
  constexpr std::size_t Mt = padded_degree<Nt>;
  std::array<real, Mt + 1> gv{};
  for (std::size_t k = 0; k <= Mt; ++k) gv[k] = g_nodes[k];
  const auto gp = cheb::l2_project<Nt>(cheb::values_to_coeffs<Mt>(gv));
  const auto& L = cheb::time_dg_operator<Nt>();
  const auto& lm = cheb::lift_minus<Nt>();
  for (std::size_t i = 0; i <= Nt; ++i) {
    real s = 0;
    for (std::size_t j = 0; j <= Nt; ++j) s += L(i, j) * y[j];
    R[i] = s - lm[i] * y_prev - 0.5 * dt * gp[i];
  }
}

/// The linear map g (Mt+1 nodal values) -> Pi_Nt I_Mt g ((Nt+1) x (Mt+1), row-major).
template <std::size_t Nt>
[[nodiscard]] const cheb::matrix<Nt + 1, padded_degree<Nt> + 1>& nodal_projection() {
  constexpr std::size_t Mt = padded_degree<Nt>;
  static const cheb::matrix<Nt + 1, Mt + 1> P =
      cheb::multiply(cheb::l2_projection_matrix<Nt, Mt + 1>(), cheb::values_to_coeffs_matrix<Mt>());
  return P;
}

/// Times of the padded CGL nodes of the slab [ta, tb] (node k at tau_k = cos(pi k/Mt)).
template <std::size_t Nt>
[[nodiscard]] std::array<real, padded_degree<Nt> + 1> slab_node_times(real ta, real tb) {
  constexpr std::size_t Mt = padded_degree<Nt>;
  const auto& x = cheb::cgl_nodes<Mt>();
  std::array<real, Mt + 1> t{};
  for (std::size_t k = 0; k <= Mt; ++k) t[k] = 0.5 * (ta + tb) + 0.5 * (tb - ta) * x[k];
  return t;
}

}  // namespace stdg::pump
