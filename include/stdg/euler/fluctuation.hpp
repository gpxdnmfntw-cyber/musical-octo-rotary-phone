#pragma once
// Path-conservative fluctuations D^-, D^+ for quasi-1D Euler. Owner: WP L1-A (issue #38).
//
// Face convention (T1 C6): q_L = trace of the left element at xi = +1, q_R = trace of the
// right element at xi = -1; D^- goes to the left element, D^+ to the right one, and
//
//   D^- + D^+ = f(q_R) - f(q_L) + N(q_L, q_R),   N = int_0^1 B(psi) psi' dsigma,     (T1 3.1)
//
//   D^-/+ = 1/2 (f(q_R) - f(q_L) + N) -/+ 1/2 d,      d = numerical dissipation.
//
// Path (T1 C7 / Prop 3.8, issue #29): linear in w = (rho, u, p, A, phi). Then
//   N = (0, -int p dsigma dA + dphi int A rho dsigma, dphi int A rho u dsigma),
// whose integrands are polynomials of degree <= 3 in sigma; Simpson's rule
// (1/6)(beta(0) + 4 beta(1/2) + beta(1)) evaluates N exactly, and no EOS evaluation along the
// path is needed (p is a path variable). The conservative part is the exact flux difference.
//
// Dissipation (documented choice, issue #38): Roe-type upwinding (P.L. Roe, J. Comput.
// Phys. 43 (1981) 357-372) written in primitive variables, linearized at the path midpoint
// (arithmetic means of rho, u, c, kappa, eps; not a Roe matrix of the augmented system),
//   d = A_bar M_c sum_k |lambda_k| a_k r_k,   lambda = (u - c, u, u + c),
//   a_1,3 = (dp* -/+ z rho c du) / (2 c^2),   a_2 = drho - dp*/c^2,
//   r_1,3 = (1, -/+ c/rho, c^2),               r_2 = (1, 0, 0),
// M_c = d(rho, rho u, rho E)/d(rho, u, p) and A_bar = (A_L + A_R)/2, with
//  * hydrostatic correction: dp* = dp + dphi int A rho dsigma / A_bar, i.e. the pressure
//    jump minus the jump that balances gravity on the chosen path;
//  * form-loss correction (WP-FRIC #85, docs/friction.md): a face with loss coefficient
//    K = opt.form_loss referred to the area A_ref = opt.form_loss_area adds
//    F^ = (K/2)(A_bar/A_ref)^2 A_bar rho_bar u_bar|u_bar| to D^- + D^+ (momentum, split
//    equally) and dp* gains F^/A_bar, so the pressure jump that balances the loss is
//    a stationary wave like the hydrostatic jump and is not damped as an acoustic wave
//    (without it the steady loss is off by O(M), the defect of T6 Num 2.4);
//  * Harten's entropy fix on the acoustic |lambda| (delta = harten * c, C^1); the contact
//    |u| is not modified, so a stationary contact (u = 0) produces no dissipation;
//  * z = 1 for dissipation::roe (DEFAULT). dissipation::roe_lm (opt-in, not validated)
//    uses z = min(1, max(M_loc, M_cut)), M_loc = max(|u_L|/c_L, |u_R|/c_R), after F. Rieper,
//    J. Comput. Phys. 230 (2011) 5263-5287. Deviations from Rieper: side-wise maximum instead
//    of the Roe-averaged Mach number, and the optional lower bound M_cut (Rieper has none).
//    The fix removes the O(1/M) momentum dissipation rho c du, but it also leaves velocity
//    jumps at rest nearly undamped (z -> 0), which fails acoustically resolved low-Mach
//    flows such as water hammer (review of PR #41; Bruel, Delmas, Jung, Perrier, J. Comput.
//    Phys. 378 (2019) 723-759). Per D16 no cutoff value is hand-picked; roe_lm is opt-in
//    until the L1-V gate cases (sawtooth, water hammer, Mach 1e-3 accuracy) decide.
//
// Well-balancing (proved in docs/euler.md): at u_L = u_R = 0 with A_bar dp + dphi
// int A rho dsigma = 0 (dp = 0 if dphi = 0), and arbitrary jumps in A and rho,
// D^- = D^+ = 0 exactly: the central part is A_bar dp + dphi int A rho = 0 by the identity
// A_R p_R - A_L p_L - (p_L + p_R)/2 (A_R - A_L) = A_bar dp; the dissipation vanishes since
// du = dp* = 0 and lambda_2 = 0.
//
// Rusanov option (robust, for the low-order fallback basis): d = A_bar s M_c dw*, with
// s = max(|u_L| + c_L, |u_R| + c_R) and dw* = (drho, du, dp*); well-balanced for area and
// potential jumps at rest when rho is continuous, not for stationary density jumps.

#include <array>
#include <cmath>

#include "stdg/core.hpp"
#include "stdg/euler/dual.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/euler/state.hpp"

namespace stdg::euler {

enum class dissipation : int {
  roe,     ///< Roe-type in primitive variables, z = 1 (default)
  roe_lm,  ///< Roe-type with Rieper's low-Mach velocity-jump scaling (opt-in, see header)
  rusanov  ///< local Lax-Friedrichs in primitive variables
};

struct fluctuation_options {
  dissipation kind = dissipation::roe;
  real harten = 0.1;      ///< entropy-fix width delta = harten * c_bar for the acoustic fields
  real mach_cutoff = 0;   ///< lower bound M_cut of z (roe_lm only; no recommended value, D16)
  real form_loss = 0;       ///< loss coefficient K >= 0 of the face (0: none; docs/friction.md)
  real form_loss_area = 0;  ///< reference area A_ref of K [m^2]; required (> 0) when K != 0
};

template <class T>
struct fluctuation_result {
  vec3<T> dm;  ///< D^- (to the left element)
  vec3<T> dp;  ///< D^+ (to the right element)
  eos_status status = eos_status::in_table;  ///< worst of both states; invalid => D = 0, unusable
};

/// int_0^1 A rho dsigma along the path (degree 2: Simpson is exact).
template <class T>
[[nodiscard]] T path_mass(const primitive<T>& wl, const primitive<T>& wr, const geometry& gl,
                          const geometry& gr) {
  const real Am = 0.5 * (gl.area + gr.area);
  return (gl.area * wl.rho + 4.0 * (Am * (0.5 * (wl.rho + wr.rho))) + gr.area * wr.rho) / 6.0;
}

/// Non-conservative path integral N(q_L, q_R) for the path linear in (rho, u, p, A, phi),
/// evaluated exactly by Simpson's rule (integrands are polynomials of degree <= 3).
template <class T>
[[nodiscard]] vec3<T> path_integral(const primitive<T>& wl, const primitive<T>& wr, const geometry& gl,
                                    const geometry& gr) {
  const real dA = gr.area - gl.area;
  const real dphi = gr.phi - gl.phi;
  const real Am = 0.5 * (gl.area + gr.area);
  const T rhom = 0.5 * (wl.rho + wr.rho);
  const T um = 0.5 * (wl.u + wr.u);
  const T pm = 0.5 * (wl.p + wr.p);
  // int A rho dsigma and int A rho u dsigma by Simpson (exact for degree 2 and 3).
  const T Arho = path_mass(wl, wr, gl, gr);
  const T Arhou = (gl.area * wl.rho * wl.u + 4.0 * (Am * rhom * um) + gr.area * wr.rho * wr.u) / 6.0;
  const T pint = (wl.p + 4.0 * pm + wr.p) / 6.0;  // = pm (degree 1)
  return {T(0.0), -pint * dA + dphi * Arho, dphi * Arhou};
}

namespace detail {
/// Fluctuations with the face loss coefficient K as a scalar of type T (the public overloads
/// pass opt.form_loss; fluctuations_dK seeds it). opt.form_loss itself is not used here.
template <class T, Eos E>
[[nodiscard]] fluctuation_result<T> fluctuations_with_loss(const E& eos, const vec3<T>& ql, const vec3<T>& qr,
                                                           const geometry& gl, const geometry& gr,
                                                           const fluctuation_options& opt, const T& K,
                                                           bool has_loss) {
  const primitive<T> wl = to_primitive(eos, ql, gl.area);
  const primitive<T> wr = to_primitive(eos, qr, gr.area);
  fluctuation_result<T> r{};
  r.status = worst(wl.status, wr.status);
  if (r.status == eos_status::invalid) {
    for (std::size_t i = 0; i < 3; ++i) r.dm[i] = r.dp[i] = T(0.0);
    return r;
  }
  const vec3<T> fl = flux(ql, wl, gl.area);
  const vec3<T> fr = flux(qr, wr, gr.area);
  const vec3<T> ncp = path_integral(wl, wr, gl, gr);

  // Path-midpoint averages.
  const real Am = 0.5 * (gl.area + gr.area);
  const T rho = 0.5 * (wl.rho + wr.rho);
  const T u = 0.5 * (wl.u + wr.u);
  const T cl = square_root(wl.c2);
  const T cr = square_root(wr.c2);
  const T c = 0.5 * (cl + cr);
  const T kappa = 0.5 * (wl.kappa + wr.kappa);
  const T eps = 0.5 * (wl.eps + wr.eps);

  // Primitive jumps with the hydrostatic correction of the pressure jump.
  const T drho = wr.rho - wl.rho;
  const T du = wr.u - wl.u;
  // Face form loss F^ = (K/2)(A_bar/A_ref)^2 A_bar rho_bar u_bar |u_bar| (zero for K = 0 or at rest).
  T loss(0.0);
  if (has_loss) {
    const real g = Am / opt.form_loss_area;
    loss = 0.5 * g * g * Am * K * rho * u * absolute(u);
  }
  const T dpstar = (wr.p - wl.p) + (gr.phi - gl.phi) * path_mass(wl, wr, gl, gr) / Am + loss / Am;

  // Primitive dissipation vector (d_rho, d_u, d_p).
  T d_rho{}, d_u{}, d_p{};
  if (opt.kind == dissipation::rusanov) {
    const T s = max_of(absolute(wl.u) + cl, absolute(wr.u) + cr);
    d_rho = s * drho;
    d_u = s * du;
    d_p = s * dpstar;
  } else {
    T z(1.0);
    if (opt.kind == dissipation::roe_lm) {
      const T mloc = max_of(absolute(wl.u) / cl, absolute(wr.u) / cr);
      z = min_of(T(1.0), max_of(mloc, T(opt.mach_cutoff)));
    }
    const T c2 = c * c;
    const T a1 = (dpstar - z * rho * c * du) / (2.0 * c2);
    const T a3 = (dpstar + z * rho * c * du) / (2.0 * c2);
    const T a2 = drho - dpstar / c2;
    const T delta = opt.harten * c;
    auto fix = [&](const T& lam) -> T {
      const T al = absolute(lam);
      if (value(al) >= value(delta) || !(value(delta) > 0)) return al;
      return (lam * lam + delta * delta) / (2.0 * delta);
    };
    const T l1 = fix(u - c);
    const T l2 = absolute(u);
    const T l3 = fix(u + c);
    d_rho = l1 * a1 + l2 * a2 + l3 * a3;
    d_u = (c / rho) * (l3 * a3 - l1 * a1);
    d_p = c2 * (l1 * a1 + l3 * a3);
  }
  // Map to conservative (per unit area), times A_bar.
  const vec3<T> d = {Am * d_rho, Am * (u * d_rho + rho * d_u),
                     Am * ((0.5 * u * u + kappa) * d_rho + rho * u * d_u + eps * d_p)};

  for (std::size_t i = 0; i < 3; ++i) {
    const T central = 0.5 * ((fr[i] - fl[i]) + ncp[i] + (i == 1 ? loss : T(0.0)));
    r.dm[i] = central - 0.5 * d[i];
    r.dp[i] = central + 0.5 * d[i];
  }
  return r;
}

inline void check_form_loss(const fluctuation_options& opt) {
  expects(opt.form_loss == 0 || (opt.form_loss_area > 0 && std::isfinite(opt.form_loss_area)),
          "fluctuation_options: a form loss needs its reference area form_loss_area > 0");
}
}  // namespace detail

/// Fluctuations D^-, D^+ at a face with geometry jump (gl -> gr).
template <class T, Eos E>
[[nodiscard]] fluctuation_result<T> fluctuations(const E& eos, const vec3<T>& ql, const vec3<T>& qr,
                                                 const geometry& gl, const geometry& gr,
                                                 const fluctuation_options& opt = {}) {
  detail::check_form_loss(opt);
  return detail::fluctuations_with_loss(eos, ql, qr, gl, gr, opt, T(opt.form_loss), opt.form_loss != 0);
}

/// Exact derivative of the fluctuations with respect to the face loss coefficient K
/// (opt.form_loss), for a calibrated K that is an unknown of the steady solve (D33, T8 §8).
/// D^-/+ are affine in K at fixed traces; the derivative is taken in dual arithmetic with K
/// seeded, at the given K (it does not depend on K). Requires opt.form_loss_area > 0.
struct fluctuation_dK_result {
  vec3<real> dm{}, dp{};  ///< dD^-/dK, dD^+/dK
  eos_status status = eos_status::in_table;
};

template <Eos E>
[[nodiscard]] fluctuation_dK_result fluctuations_dK(const E& eos, const vec3<real>& ql, const vec3<real>& qr,
                                                    const geometry& gl, const geometry& gr,
                                                    const fluctuation_options& opt) {
  expects(opt.form_loss_area > 0 && std::isfinite(opt.form_loss_area),
          "fluctuations_dK: reference area form_loss_area > 0");
  vec3<dual<1>> l{}, r{};
  for (std::size_t i = 0; i < 3; ++i) {
    l[i] = dual<1>(ql[i]);
    r[i] = dual<1>(qr[i]);
  }
  dual<1> K(opt.form_loss);
  K.d[0] = 1.0;
  const auto f = detail::fluctuations_with_loss(eos, l, r, gl, gr, opt, K, true);
  fluctuation_dK_result out;
  out.status = f.status;
  for (std::size_t i = 0; i < 3; ++i) {
    out.dm[i] = f.dm[i].d[0];
    out.dp[i] = f.dp[i].d[0];
  }
  return out;
}

/// Fluctuations and their exact Jacobians with respect to q_L and q_R (fixed geometry).
struct fluctuation_jacobian_result {
  vec3<real> dm, dp;
  mat3 dm_dql, dm_dqr, dp_dql, dp_dqr;
  eos_status status = eos_status::in_table;
};

template <Eos E>
[[nodiscard]] fluctuation_jacobian_result fluctuation_jacobian(const E& eos, const vec3<real>& ql,
                                                               const vec3<real>& qr, const geometry& gl,
                                                               const geometry& gr,
                                                               const fluctuation_options& opt = {}) {
  const auto r = fluctuations(eos, detail::seed3<6>(ql, 0), detail::seed3<6>(qr, 3), gl, gr, opt);
  fluctuation_jacobian_result j{};
  j.status = r.status;
  for (std::size_t i = 0; i < 3; ++i) {
    j.dm[i] = r.dm[i].v;
    j.dp[i] = r.dp[i].v;
  }
  j.dm_dql = detail::block(r.dm, 0);
  j.dm_dqr = detail::block(r.dm, 3);
  j.dp_dql = detail::block(r.dp, 0);
  j.dp_dqr = detail::block(r.dp, 3);
  return j;
}

}  // namespace stdg::euler
