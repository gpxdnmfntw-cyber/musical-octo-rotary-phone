#pragma once
// Single-phase wall friction and form losses for the quasi-1D Euler kernels.
// Owner: WP-FRIC (issue #85). Theory and decisions: docs/friction.md.
//
// Momentum source per unit length (PLAN.md §2, T2 (2.1): A tau^w), energy source zero:
//
//   F_w = -A tau_w-term = -A f/(2 D_h) rho u|u| = -A mu u phi(Re) / (2 D_h^2),
//   Re = rho |u| D_h / mu,   phi(Re) := f(Re) Re,
//
// so that the laminar limit f = 64/Re gives F_w = -32 A mu u / D_h^2: LINEAR in u, and the
// term is analytic at u = 0 with no regularization. phi = 64 (1 + T)^(1/12) with the Churchill
// interpolation T = (Re/8)^12 (A_t + B)^(-3/2), B = (37530/Re)^16, which is the Churchill
// (1977) formula f = 8 [(8/Re)^12 + (A_t + B)^(-3/2)]^(1/12) multiplied out by Re/64.
// The turbulent term A_t is either Churchill's explicit
//   A_t = [2.457 ln(1/((7/Re)^0.9 + 0.27 r))]^16                   (churchill_1977)
// or the exact Colebrook solution f_C(Re, r) inserted as its own asymptote,
//   A_t = (8/f_C)^8,   1/sqrt(f_C) = -2 log10(r/c + 2.51/(Re sqrt(f_C)))   (churchill_colebrook),
// r = eps/D_h the relative roughness, c = colebrook_c = 3.71. For large Re, f -> 8 A_t^(-1/8), so churchill_colebrook
// IS Colebrook in turbulent flow (up to the B-term: < 1e-3 for Re >= 4000 and r <= 0.01,
// < 5e-5 for Re >= 6000 and r <= 0.05; docs/friction.md) and Churchill's transition
// interpolation between the two limits. Colebrook is solved in v = r/c + 2.51 x/Re by Newton
// on a concave increasing function from v = 1, which converges monotonically (no tolerance:
// it stops when an iterate no longer increases); derivatives by the implicit function theorem.
//
// Small Re: T <= (Re/8)^12 (Re/37530)^24 because A_t >= 0, so phi = 64 to the last bit when
// that bound is below u/2 (u the unit round-off): the turbulent terms are then not evaluated.
// This is an exact floating-point statement, not a threshold (D16), and it covers u = 0.
//
// Form loss (D33, ADR 0033 §2): a loss coefficient K is always given with its reference area
// A_ref, the area of the dynamic head it is referred to. It removes K rho u_ref|u_ref|/2 of
// stagnation pressure, u_ref = (rho u A)/(rho A_ref) the velocity at the reference area, so the
// momentum source of a loss acting on the local area A is
//   F_K = -A K rho u_ref|u_ref|/2 = -(K/2)(A/A_ref)^2 q1|u|
// (T6 Def 3.1 row (M) for A_ref = A, the same convention). It is placed
//   * in an element, with a loss density K s(xi) (s a Chebyshev series, int s dxi = 1), for a
//     loss distributed over a length (core C3, spacer grids smeared);
//   * at a face, with face value F^ = (K/2)(Abar/A_ref)^2 Abar rhobar ubar|ubar| (arithmetic
//     means of the traces) split equally into D^- and D^+ (fluctuation_options::form_loss),
//     for a component at an element boundary inside a pipe (core inlet C2, steam generator
//     tube ends);
//   * in the node row (M) of a junction (T6), as the stagnation-pressure loss
//     dp_K = K mdot|mdot|/(2 rho A_ref^2) (node_form_loss), for C1, C4 and the bypass.
// Every source is linear in K, and its exact derivative with respect to K (an unknown of the
// steady solve when K is calibrated, T8 §8) is exposed: form_loss_dK, face_form_loss_dK,
// node_form_loss_dK, source_kernel::add_loss_derivative, fluctuations_dK and
// element_kernel::face_loss_derivative.
//
// Energy: the wall is at rest, so neither friction nor form losses do work on the total
// energy (T2 §2.1, P9); the mechanical dissipation -u F >= 0 appears as internal energy and
// entropy production (-u F)/T >= 0 (T2 (2.3)). Sign: u F_w = -A mu u^2 phi/(2 D_h^2) <= 0
// because mu, phi > 0; u F_K = -(K/2)(A/A_ref)^2 q0 |u|^3 <= 0 for K >= 0.
//
// Scalars: every function is templated on X in {real, dual<n>, std::complex<real>}; complex
// is for complex-step verification (|u| is continued as u sign(Re u)).
//
// References (docs/friction.md lists what was read):
//   S.W. Churchill, Chem. Eng. 84(24) (1977) 91-92 [original not read; the formula is taken
//     from H.M. Benavides-Munoz, Water 16 (2024) 2328, Eqs. (12)-(14), which was read].
//   C.F. Colebrook, J. ICE 11 (1939) 133-156 [not read; the equation as printed in
//     Benavides-Munoz Eq. (8), including the constant 3.71 (D30, D33; ADR 0033 §5)].

#include <cmath>
#include <complex>
#include <concepts>
#include <limits>
#include <numbers>
#include <type_traits>  // std::type_identity_t

#include "stdg/core.hpp"
#include "stdg/euler/dual.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/euler/state.hpp"

namespace stdg::euler {

enum class friction_correlation : int {
  churchill_colebrook = 0,  ///< Churchill interpolation with the exact Colebrook asymptote (default)
  churchill_1977 = 1,       ///< Churchill (1977) as published
};

struct friction_options {
  friction_correlation correlation = friction_correlation::churchill_colebrook;
};

// ---------------------------------------------------------------------------------------
// Scalar helpers for real, dual and complex arguments.

namespace fdetail {
template <class X>
struct is_complex : std::false_type {};
template <>
struct is_complex<std::complex<real>> : std::true_type {};
template <class X>
inline constexpr bool is_complex_v = is_complex<X>::value;

template <class X>
[[nodiscard]] constexpr real re(const X& x) noexcept {
  if constexpr (is_complex_v<X>) {
    return x.real();
  } else {
    return value(x);
  }
}

/// |x| with derivative sign(x), sign(0) = 0 (complex: x sign(Re x)).
template <class X>
[[nodiscard]] constexpr X abs_x(const X& x) noexcept {
  const real r = re(x);
  if (r > 0) return x;
  if (r < 0) return -x;
  return X(0.0);
}

template <class X>
[[nodiscard]] X pow_x(const X& a, real p) {
  using std::pow;
  return pow(a, p);
}
template <class X>
[[nodiscard]] X log_x(const X& a) {
  using std::log;
  return log(a);
}

/// x^16 by squaring (valid for negative x).
template <class X>
[[nodiscard]] X pow16(const X& x) {
  X s = x * x;
  s = s * s;
  s = s * s;
  return s * s;
}

/// Value v at (a, b) with known partials, carried into X (real: v; dual: chain rule;
/// complex: first-order complex-step continuation).
template <class X>
[[nodiscard]] X lift2(real v, real dv_da, real dv_db, const X& a, const X& b) {
  if constexpr (is_complex_v<X>) {
    return X(v, dv_da * a.imag() + dv_db * b.imag());
  } else {
    return chain2(v, dv_da, dv_db, a, b);
  }
}
}  // namespace fdetail

// ---------------------------------------------------------------------------------------
// Friction factor.

/// Roughness constant c of the Colebrook equation, 1/sqrt(f) = -2 log10(r/c + 2.51/(Re sqrt f)).
/// 3.71 as printed in H.M. Benavides-Munoz, Water 16 (2024) 2328, Eq. (8), the source that was
/// read (D30 §2.3, D33; ADR 0033 §5). Colebrook (1939) was not read; if it is read and prints
/// 3.7, the work package that read it changes this constant without a new decision.
inline constexpr real colebrook_c = 3.71;

/// Colebrook (Darcy): the root x = 1/sqrt(f) of x + 2 log10(r/c + 2.51 x/Re) = 0 for
/// Re > 0, 0 <= r < c (the root exists and is unique exactly in this range; c = colebrook_c).
/// Solved in v = r/c + 2.51 x/Re: h(v) = v - a + b k ln v (a = r/c, b = 2.51/Re, k = 2/ln 10) is
/// increasing and concave with h(a) < 0 < h(1); Newton from v = 1 lands left of the root and
/// then increases monotonically. x = -k ln v avoids the cancellation in (v - a)/b.
[[nodiscard]] inline real colebrook_inverse_sqrt(real Re, real r) {
  expects(Re > 0 && std::isfinite(Re) && r >= 0 && r < colebrook_c, "colebrook: Re > 0, 0 <= r < 3.71");
  const real a = r / colebrook_c, b = 2.51 / Re, k = 2.0 / std::numbers::ln10;
  auto h = [&](real v) { return v - a + b * k * std::log(v); };
  real v = 1.0;
  v -= h(v) / (1.0 + b * k / v);  // from the right: lands at or left of the root (concavity)
  for (int it = 0; it < 200; ++it) {  // monotone increasing; bound never reached (quadratic)
    const real vn = v - h(v) / (1.0 + b * k / v);
    if (!(vn > v)) break;
    v = vn;
  }
  return -k * std::log(v);
}

/// x = 1/sqrt(f_C) for any scalar: the real root, then one Newton correction in X, which
/// carries the exact first derivative (implicit function theorem) to dual or complex parts.
template <class X>
[[nodiscard]] X colebrook_inverse_sqrt(const X& Re, real r) {
  if constexpr (std::is_same_v<X, real>) {
    return colebrook_inverse_sqrt(Re, r);
  } else {
    const real x0 = colebrook_inverse_sqrt(fdetail::re(Re), r);
    const real k = 2.0 / std::numbers::ln10;
    const X v = X(r / colebrook_c) + 2.51 * x0 / Re;
    const X G = X(x0) + k * fdetail::log_x(v);
    const X Gx = X(1.0) + k * (2.51 / Re) / v;
    X x = X(x0) - G / Gx;  // derivative part: -G'/G_x; value kept at the real root
    if constexpr (fdetail::is_complex_v<X>) {
      x = X(x0, x.imag());
    } else {
      x.v = x0;
    }
    return x;
  }
}

/// Colebrook friction factor f_C(Re, r).
template <class X>
[[nodiscard]] X colebrook_friction_factor(const X& Re, real r) {
  const X x = colebrook_inverse_sqrt(Re, r);
  return X(1.0) / (x * x);
}

/// phi(Re) = f(Re, r) Re (Darcy), for Re >= 0, 0 <= r < colebrook_c: 64 in the laminar limit,
/// smooth (at least C^35 at Re = 0, analytic for Re > 0), and phi(0) = 64 exactly.
template <class X>
[[nodiscard]] X friction_phi(const X& Re, real r, const friction_options& opt = {}) {
  expects(r >= 0 && r < colebrook_c, "friction: 0 <= relative roughness < 3.71");
  const real R = fdetail::re(Re);
  expects(R >= 0 && std::isfinite(R), "friction: Re >= 0");
  constexpr real half_u = std::numeric_limits<real>::epsilon() / 4;
  const real bound = std::pow(R / 8.0, 12) * std::pow(R / 37530.0, 24);
  if (!(bound > half_u)) return X(64.0);
  X At;
  if (opt.correlation == friction_correlation::churchill_1977) {
    At = fdetail::pow16(2.457 * fdetail::log_x(fdetail::pow_x(X(7.0) / Re, 0.9) + 0.27 * r));
  } else {
    const X x = colebrook_inverse_sqrt(Re, r);
    At = std::pow(8.0, 8) * fdetail::pow16(x);
  }
  const X B = fdetail::pow16(X(37530.0) / Re);
  const X T = fdetail::pow_x(Re / 8.0, 12) * fdetail::pow_x(At + B, -1.5);
  return 64.0 * fdetail::pow_x(X(1.0) + T, 1.0 / 12.0);
}

/// Darcy friction factor f = phi(Re)/Re for Re > 0.
template <class X>
[[nodiscard]] X friction_factor(const X& Re, real r, const friction_options& opt = {}) {
  return friction_phi(Re, r, opt) / Re;
}

// ---------------------------------------------------------------------------------------
// Viscosity providers.

/// Dynamic viscosity at (rho, e) with partials and status.
struct viscosity_point {
  real mu = 0;
  real mu_rho = 0;  ///< (d mu / d rho)_e
  real mu_e = 0;    ///< (d mu / d e)_rho
  eos_status status = eos_status::in_table;
};

/// A viscosity provider: mu(rho, e) in the EOS variables of the kernels.
template <class V>
concept Viscosity = requires(const V& v, real rho, real e) {
  { v.viscosity(rho, e) } -> std::same_as<viscosity_point>;
};

/// Constant viscosity (verification).
struct constant_viscosity {
  real mu = 1e-3;
  [[nodiscard]] viscosity_point viscosity(real /*rho*/, real /*e*/) const noexcept {
    return {mu, 0, 0, mu > 0 && std::isfinite(mu) ? eos_status::in_table : eos_status::invalid};
  }
};
static_assert(Viscosity<constant_viscosity>);

// ---------------------------------------------------------------------------------------
// Pointwise sources.

/// Local wall data at a point.
struct wall {
  real hydraulic_diameter = 1;  ///< D_h [m] > 0
  real roughness = 0;           ///< absolute roughness eps [m], 0 <= eps < colebrook_c D_h
};

template <class X>
struct source_result {
  X force{};  ///< momentum source per unit length [N/m] (mass and energy sources are zero)
  eos_status status = eos_status::in_table;
};

/// Wall-friction momentum source per unit length F_w = -A mu u phi(Re) / (2 D_h^2).
/// Invalid for A <= 0, A rho <= 0, non-finite q, D_h <= 0, or an invalid viscosity.
template <class X, Viscosity V>
[[nodiscard]] source_result<X> wall_friction(const V& visc, const vec3<X>& q, real area, const wall& w,
                                             const friction_options& opt = {}) {
  source_result<X> s;
  using fdetail::re;
  const bool finite = std::isfinite(re(q[0])) && std::isfinite(re(q[1])) && std::isfinite(re(q[2]));
  if (!(area > 0) || !finite || !(re(q[0]) > 0) || !(w.hydraulic_diameter > 0) || !(w.roughness >= 0) ||
      !(w.roughness < colebrook_c * w.hydraulic_diameter)) {
    s.status = eos_status::invalid;
    return s;
  }
  const X rho = q[0] / area;
  const X u = q[1] / q[0];
  const X e = q[2] / q[0] - 0.5 * u * u;
  const viscosity_point vp = visc.viscosity(re(rho), re(e));
  s.status = vp.status;
  if (vp.status == eos_status::invalid || !(vp.mu > 0) || !std::isfinite(vp.mu)) {
    s.status = eos_status::invalid;
    return s;
  }
  const X mu = fdetail::lift2(vp.mu, vp.mu_rho, vp.mu_e, rho, e);
  const real D = w.hydraulic_diameter;
  const X Re = rho * fdetail::abs_x(u) * D / mu;
  const X phi = friction_phi(Re, w.roughness / D, opt);
  s.force = -(area / (2.0 * D * D)) * mu * u * phi;
  return s;
}

/// Form-loss momentum source of a loss coefficient K with reference area A_ref, acting on the
/// local area A: F_K = -(K/2)(A/A_ref)^2 q1|u| (= -A K rho u_ref|u_ref|/2). For a loss density
/// K s(xi) pass K s(xi): the result is then the source per unit xi. Preconditions: q0 > 0,
/// A > 0, A_ref > 0. K may be of the scalar type X (complex step in K).
template <class X>
[[nodiscard]] X form_loss(const vec3<X>& q, const std::type_identity_t<X>& K, real area, real reference_area) {
  const X u = q[1] / q[0];
  const real g = area / reference_area;
  return -0.5 * g * g * K * q[1] * fdetail::abs_x(u);
}

/// d F_K / d K: the source of a unit coefficient (exact, F_K is linear in K).
template <class X>
[[nodiscard]] X form_loss_dK(const vec3<X>& q, real area, real reference_area) {
  return form_loss(q, X(1.0), area, reference_area);
}

/// Face form-loss value F^ = (K/2)(Abar/A_ref)^2 Abar rhobar ubar|ubar| from the two traces
/// (arithmetic means of A, rho = q0/A, u = q1/q0). It enters D^- + D^+ (momentum) with weight
/// 1 and is split equally. Precondition: admissible traces, A_ref > 0.
template <class X>
[[nodiscard]] X face_form_loss(const vec3<X>& ql, const vec3<X>& qr, real area_l, real area_r,
                               const std::type_identity_t<X>& K, real reference_area) {
  const real Abar = 0.5 * (area_l + area_r);
  const real g = Abar / reference_area;
  const X rho = 0.5 * (ql[0] / area_l + qr[0] / area_r);
  const X u = 0.5 * (ql[1] / ql[0] + qr[1] / qr[0]);
  return 0.5 * g * g * K * Abar * rho * u * fdetail::abs_x(u);
}

/// d F^ / d K (exact, F^ is linear in K).
template <class X>
[[nodiscard]] X face_form_loss_dK(const vec3<X>& ql, const vec3<X>& qr, real area_l, real area_r,
                                  real reference_area) {
  return face_form_loss(ql, qr, area_l, area_r, X(1.0), reference_area);
}

/// Stagnation-pressure loss of a junction port, for the node row (M) of T6:
/// dp_K = K mdot|mdot| / (2 rho A_ref^2), signed with the flow (mdot > 0 loses pressure in the
/// flow direction). rho is the density of the stream that carries the loss. Preconditions:
/// rho > 0, A_ref > 0.
template <class X>
[[nodiscard]] X node_form_loss(const X& mdot, const X& rho, const std::type_identity_t<X>& K, real reference_area) {
  return 0.5 * K * mdot * fdetail::abs_x(mdot) / (rho * (reference_area * reference_area));
}

/// d dp_K / d K (exact, dp_K is linear in K).
template <class X>
[[nodiscard]] X node_form_loss_dK(const X& mdot, const X& rho, real reference_area) {
  return node_form_loss(mdot, rho, X(1.0), reference_area);
}

/// Mechanical dissipation rate -u F >= 0 of a momentum source F at velocity u.
template <class X>
[[nodiscard]] X dissipation_rate(const vec3<X>& q, const X& force) {
  return -(q[1] / q[0]) * force;
}

/// d F_w / d q (3 x 3, only row 1 nonzero) at fixed geometry, exact.
template <Viscosity V>
[[nodiscard]] mat3 wall_friction_jacobian(const V& visc, const vec3<real>& q, real area, const wall& w,
                                          const friction_options& opt = {}) {
  const auto r = wall_friction(visc, detail::seed3<3>(q, 0), area, w, opt);
  mat3 J{};
  for (std::size_t j = 0; j < 3; ++j) J[1][j] = r.force.d[j];
  return J;
}

}  // namespace stdg::euler
