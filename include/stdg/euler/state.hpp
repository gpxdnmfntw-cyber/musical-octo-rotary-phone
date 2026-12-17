#pragma once
// Pointwise quasi-1D Euler kernels on a curved pipe. Owner: WP L1-A (issue #38).
//
// Equations (PLAN.md §2 with one phase, alpha = 1), arc length s along the centerline:
//
//   d_t q + d_s f(q; A) + B(q~) d_s q~ = 0,   q = (A rho, A rho u, A rho E),   d_t A = d_t phi = 0,
//   f = (A rho u, A (rho u^2 + p), A u (rho E + p)),
//   B(q~) d_s q~ = (0, -p d_s A + A rho d_s phi, A rho u d_s phi),
//
// with the extended state q~ = (q, A, phi) and the gravitational potential
// phi(s) = -g . x(s), so that g . t(s) = -d_s phi (t the unit tangent of the centerline,
// stdg::geom). Gravity is thereby a non-conservative product in the stationary variable phi
// rather than a source: this makes the path integral exact (fluctuation.hpp) and the
// hydrostatic state discretely steady (well-balancing). Wall friction and heat sources are
// not part of this WP.
//
// Variables (T1 C7, issue #29 item 2): element unknowns are the conservative q (T1 Prop 3.3);
// paths and dissipation use the primitive set w = (rho, u, p; A, phi), in which the DLM
// path is linear.

#include <array>
#include <cmath>

#include "stdg/core.hpp"
#include "stdg/euler/dual.hpp"
#include "stdg/euler/eos.hpp"

namespace stdg::euler {

template <class T>
using vec3 = std::array<T, 3>;
using mat3 = std::array<std::array<real, 3>, 3>;  ///< row-major, J[i][j] = d out_i / d in_j

/// Stationary geometric data at a point: flow area A(s) and potential phi(s) = -g . x(s).
struct geometry {
  real area = 1;
  real phi = 0;
};

/// Primitive state with thermodynamics (all as T) and the evaluation status.
template <class T>
struct primitive {
  T rho, u, e, p, c2;
  T kappa, eps;  ///< d(rho e)/drho|_p and d(rho e)/dp|_rho
  eos_status status = eos_status::in_table;
  [[nodiscard]] bool valid() const noexcept { return status != eos_status::invalid; }
};

/// Primitive state from conservative q at area A: ONE EOS evaluation. The status is
/// invalid (and the values unspecified) for A <= 0, vacuum or negative density
/// (A rho <= 0), an EOS-invalid (rho, e), c^2 <= 0, or non-finite input.
/// The sign of p is not tested (D19, ADR 0019 Sect. 1; D62): p <= 0 is admissible wherever the
/// EOS is valid; admissibility is the EOS status alone.
template <class T, Eos E>
[[nodiscard]] primitive<T> to_primitive(const E& eos, const vec3<T>& q, real area) {
  primitive<T> w{};
  const bool finite = std::isfinite(value(q[0])) && std::isfinite(value(q[1])) && std::isfinite(value(q[2]));
  if (!(area > 0) || !finite || !(value(q[0]) > 0)) {
    w.status = eos_status::invalid;
    return w;
  }
  w.rho = q[0] / area;
  w.u = q[1] / q[0];
  w.e = q[2] / q[0] - 0.5 * w.u * w.u;
  const thermo_state<T> t = thermo(eos, w.rho, w.e);
  w.status = t.status;
  if (t.status == eos_status::invalid) return w;
  w.p = t.p;
  w.c2 = t.c2;
  w.kappa = t.kappa;
  w.eps = t.eps;
  return w;
}

/// Conservative q = (A rho, A rho u, A rho E) from (rho, u, p) and area (uses e(rho, p)).
template <Eos E>
[[nodiscard]] vec3<real> to_conservative(const E& eos, real rho, real u, real p, real area) {
  const real e = eos.internal_energy(rho, p);
  return {area * rho, area * rho * u, area * rho * (e + 0.5 * u * u)};
}

/// Physical flux f(q; A) from q and its primitive state w (no EOS evaluation).
template <class T>
[[nodiscard]] vec3<T> flux(const vec3<T>& q, const primitive<T>& w, real area) {
  const T Ap = area * w.p;
  return {q[1], q[1] * w.u + Ap, w.u * (q[2] + Ap)};
}

/// Physical flux f(q; A) (convenience: one EOS evaluation; precondition: admissible q).
template <class T, Eos E>
[[nodiscard]] vec3<T> flux(const E& eos, const vec3<T>& q, real area) {
  return flux(q, to_primitive(eos, q, area), area);
}

/// Non-conservative term B(q~) d q~ for given derivatives dA = d A, dphi = d phi (any common
/// coordinate, e.g. s or xi): (0, -p dA + A rho dphi, A rho u dphi). No EOS evaluation.
template <class T>
[[nodiscard]] vec3<T> nonconservative(const vec3<T>& q, const primitive<T>& w, real dA, real dphi) {
  return {T(0.0), -w.p * dA + q[0] * dphi, q[1] * dphi};
}

/// Convenience overload (one EOS evaluation; precondition: admissible q).
template <class T, Eos E>
[[nodiscard]] vec3<T> nonconservative(const E& eos, const vec3<T>& q, real area, real dA, real dphi) {
  return nonconservative(q, to_primitive(eos, q, area), dA, dphi);
}

/// Spectral radius |u| + c of the Euler part (the stationary waves of A and phi have speed 0).
template <class T, Eos E>
[[nodiscard]] T max_speed(const E& eos, const vec3<T>& q, real area) {
  const primitive<T> w = to_primitive(eos, q, area);
  return absolute(w.u) + square_root(w.c2);
}

/// Magnitude U of the conservative unknowns for the solver scaling of PLAN.md D17 (ADR 0017):
/// U = A rho (1, c, c^2) for (A rho, A rho u, A rho E), the magnitudes of the acoustic
/// eigenvector, so that momentum has a nonzero scale at rest. Evaluated at the slab-start
/// state; u_scale = 1/U (stdg/solver/scaling.hpp). Returns zeros for an inadmissible state
/// (d17_scales then uses 1).
template <Eos E>
[[nodiscard]] vec3<real> magnitude(const E& eos, const vec3<real>& q, real area) {
  const primitive<real> w = to_primitive(eos, q, area);
  if (!w.valid()) return {0.0, 0.0, 0.0};
  const real c = std::sqrt(w.c2);
  const real m = std::abs(q[0]);
  return {m, m * c, m * w.c2};
}

/// Declared operation count n of one pointwise residual entry (EOS evaluation, flux,
/// path integral, Roe-type dissipation), for the rounding bound gamma_n of the D17 residual
/// floor (stdg/solver/scaling.hpp). An a priori count, not a tolerance: the measured rounding
/// error of the residual at an exact discrete root is 2e-17 to 5e-17 T, a margin of about 100
/// below gamma_64 T (issue #76, section 4).
inline constexpr long pointwise_operation_count = 64;

/// Admissible state (to_primitive status not invalid).
template <Eos E>
[[nodiscard]] bool admissible(const E& eos, const vec3<real>& q, real area) {
  return to_primitive(eos, q, area).valid();
}

namespace detail {
template <std::size_t n>
[[nodiscard]] vec3<dual<n>> seed3(const vec3<real>& q, std::size_t offset) {
  return {dual<n>::variable(q[0], offset), dual<n>::variable(q[1], offset + 1),
          dual<n>::variable(q[2], offset + 2)};
}
template <std::size_t n>
[[nodiscard]] mat3 block(const vec3<dual<n>>& y, std::size_t offset) {
  mat3 J{};
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j) J[i][j] = y[i].d[offset + j];
  return J;
}
}  // namespace detail

/// Flux Jacobian df/dq at fixed A (precondition: admissible q).
template <Eos E>
[[nodiscard]] mat3 flux_jacobian(const E& eos, const vec3<real>& q, real area) {
  return detail::block(flux(eos, detail::seed3<3>(q, 0), area), 0);
}

/// Jacobian d/dq of nonconservative(q; A, dA, dphi) at fixed geometry.
template <Eos E>
[[nodiscard]] mat3 nonconservative_jacobian(const E& eos, const vec3<real>& q, real area, real dA,
                                            real dphi) {
  return detail::block(nonconservative(eos, detail::seed3<3>(q, 0), area, dA, dphi), 0);
}

}  // namespace stdg::euler
