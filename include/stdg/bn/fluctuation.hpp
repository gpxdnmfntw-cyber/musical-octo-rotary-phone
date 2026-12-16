#pragma once
// Non-conservative products and path-conservative fluctuations of the n-phase
// Baer-Nunziato model. Owner: WP-BN (issue #80). Theory: T2 Sect. 2, 3.5, 9.4, 9.9; T1 C6, C7.
//
// Equations (T2 Def. 1.5, closure C1: u_I = u_0 (liquid), each gas feels its own pressure):
//
//   d_t q + d_s f(q; A) + B(q; A, phi) d_s (q, A, phi) = S(q; A),
//
// B d_s(q, A, phi), per row (G = gas phases 1..n-1):
//   alpha_l :  u_0 d alpha_l
//   U_k0    :  0
//   U_k1    : -A M_k - alpha_k p_k dA + A alpha_k rho_k dphi - A sum_pairs (+-) f_ji
//   U_k2    : -u_0 A M_k           + A alpha_k rho_k u_k dphi - A sum_pairs (+-) u_j f_ji
// with M_k = p_k d alpha_k (k in G), M_0 = -sum_G p_l d alpha_l (T2 Cor. 2.4), the wall term
// alpha_k p_k dA (T2 Prop. 1.2), gravity as a non-conservative product in phi (as in
// stdg::euler), and the pairwise gas-gas Dalton forces of T2 Prop. 3.6 (decision M5) in the
// oriented form b = 1: for every gas pair j < i,
//
//   f_ji = -alpha_i p_i ( d x_j - x_j d x_i / x_i ),   force +f_ji on j, -f_ji on i, work at u_j,
//
// where x_k = m_k R_k / N are the mole fractions. alpha_i p_i = T_i m_i R_i requires gas i
// (always a non-condensable, i >= 2) to be an ideal gas; no steam EOS quantity enters. The
// liquid receives no Dalton force.
//
// Face convention as in stdg::euler (T1 C6): D^-/+ = 1/2 (f_R - f_L + N) -/+ 1/2 d, so that
// D^- + D^+ = f(q_R) - f(q_L) + N(q_L, q_R) exactly.
//
// Path (T1 C7, T2 Sect. 9.9, issue #29): linear in w = (alpha_l, rho_k, u_k, p_k; A, phi).
// The C1, wall and gravity integrands are products of at most five linear functions of the
// path parameter and contain no EOS evaluation. They are integrated exactly on the CGL nodes
// of [0, 1]: 3 nodes (Simpson) up to degree 3 and 5 nodes (Clenshaw-Curtis) up to degree 5.
// For the Dalton term the gas composition is taken linear in the mole fractions x_k (T2
// Sect. 3.5); its integrand is a product of linear functions divided by the linear x_i and is
// integrated in closed form (log_path_integral below).
//
// Dissipation (T2 Prop. 9.5 with Phi(0) = 0; design in docs/bn.md): phase-wise Roe-type
// upwinding with the analytic spectrum of T2 Prop. 5.2, linearized at the path midpoint,
// exactly the stdg::euler dissipation applied to each phase with the "balanced" pressure jump
//
//   dp_k* = [ central momentum part of phase k at u = 0 ] / int A alpha_k dsigma
//         = dp_k + ( dphi int A alpha_k rho_k + c_k ) / int A alpha_k,
//   c_0 = sum_G d alpha_l int A (p_l - p_0),   c_k = 0 (k in G),
//
// plus upwinding of the volume fractions with |u_0| and the contact part |u_0| (dp_0 - dp~_0)
// of the liquid coupling, mapped to conservative variables with d q / d w at the midpoint.
// The area and the potential are never diffused. For n = 1 this is the stdg::euler
// fluctuation. The modification of the gas acoustic speeds by the Dalton forces (T2 Remark
// 5.8) is not included in the dissipation: form (a) of D27 ruling 1, a recorded deviation
// from T2 Remark 5.8(1) for n >= 3 (docs/bn.md). In particular the `rusanov` kind uses
// max_speed, which excludes the Dalton terms: for n >= 3 with Dalton forces its speed is
// below the gas acoustic speed (729 against 598 m/s in T2 Prop. 3.7), so it is not the
// spectral-radius bound a Rusanov flux assumes there.

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>

#include "stdg/bn/scalar.hpp"
#include "stdg/bn/state.hpp"
#include "stdg/core.hpp"
#include "stdg/euler/fluctuation.hpp"

namespace stdg::bn {

using euler::dissipation;
using euler::fluctuation_options;

/// Model switches of the homogeneous part.
struct model_options {
  bool dalton = true;            ///< pairwise gas-gas Dalton forces (M5); no effect for n <= 2
  fluctuation_options face{};    ///< dissipation of the face fluctuations (as in stdg::euler)
};

namespace detail {

/// A quantity that is linear along the path, given by its end values.
template <class T>
struct lin {
  T l, r;
  [[nodiscard]] T at(real t) const { return l + t * (r - l); }
  [[nodiscard]] T jump() const { return r - l; }
};
template <class T>
[[nodiscard]] lin<T> mul(real a, const lin<T>& x) {
  return {a * x.l, a * x.r};
}

/// int_0^1 f(t) dt on the 3 CGL nodes of [0, 1] (Simpson): exact up to degree 3.
template <class F>
[[nodiscard]] auto mean3(F&& f) {
  return (f(0.0) + 4.0 * f(0.5) + f(1.0)) / 6.0;
}
/// int_0^1 f(t) dt on the 5 CGL nodes of [0, 1] (Clenshaw-Curtis): exact up to degree 5.
template <class F>
[[nodiscard]] auto mean5(F&& f) {
  const real h = 0.5 * std::numbers::sqrt2 * 0.5;  // cos(pi/4) / 2
  return (f(0.0) + 8.0 * f(0.5 - h) + 12.0 * f(0.5) + 8.0 * f(0.5 + h) + f(1.0)) / 30.0;
}

}  // namespace detail

/// int_0^1 P(t) x'(t) / x(t) dt in closed form, for P = product of K linear functions (given
/// by their end values) and x(t) = xl + t (xr - xl) > 0.
///
/// The path is oriented from the end with the larger x, so that x = x_max (1 - eps t') with
/// 0 <= eps < 1, and the result is -/+ eps sum_k c_k J_k(eps) with the coefficients c_k of P
/// in t' and J_k = int_0^1 t^k / (1 - eps t) dt. J_k is evaluated by
///  * the series sum_j eps^j / (k + j + 1) (positive terms) truncated after n_series terms
///    for eps <= eps_c, where eps_c^n_series = unit round-off, or
///  * J_0 = log(x_max / x_min)/eps and the recurrence J_k = (J_{k-1} - 1/k)/eps for
///    eps > eps_c, whose error amplification eps_c^-K is bounded. The logarithm is taken of the
///    ratio of the end values, not of 1 - eps formed by subtraction, which would lose all
///    digits of x_min / x_max when that ratio is below the unit round-off (review N1 of #121).
template <class T, std::size_t K>
[[nodiscard]] T log_path_integral(const std::array<detail::lin<T>, K>& factors, const T& xl, const T& xr) {
  constexpr std::size_t n_series = 32;
  const bool flip = val(xr) > val(xl);
  const T eps = flip ? (xr - xl) / xr : (xl - xr) / xl;
  // Coefficients of P in the oriented parameter.
  std::array<T, K + 1> c{};
  c[0] = T(1.0);
  for (std::size_t i = 1; i <= K; ++i) c[i] = T(0.0);
  for (std::size_t f = 0; f < K; ++f) {
    const T a = flip ? factors[f].r : factors[f].l;
    const T b = flip ? factors[f].l - factors[f].r : factors[f].r - factors[f].l;
    for (std::size_t i = f + 1; i > 0; --i) c[i] = c[i] * a + c[i - 1] * b;
    c[0] = c[0] * a;
  }
  std::array<T, K + 1> J{};
  static const real eps_c = std::pow(std::numeric_limits<real>::epsilon(), 1.0 / static_cast<real>(n_series));
  if (val(eps) <= eps_c) {
    for (std::size_t k = 0; k <= K; ++k) {
      T sum(0.0), pw(1.0);
      for (std::size_t j = 0; j < n_series; ++j) {
        sum = sum + pw / static_cast<real>(k + j + 1);
        pw = pw * eps;
      }
      J[k] = sum;
    }
  } else {
    J[0] = (flip ? log_of(xr / xl) : log_of(xl / xr)) / eps;
    for (std::size_t k = 1; k <= K; ++k) J[k] = (J[k - 1] - 1.0 / static_cast<real>(k)) / eps;
  }
  T sum(0.0);
  for (std::size_t k = 0; k <= K; ++k) sum = sum + c[k] * J[k];
  return flip ? eps * sum : -(eps * sum);
}

/// B(q; A, phi) (dq, dA, dphi): the non-conservative product for derivatives in one common
/// coordinate. No EOS evaluation.
template <class T, std::size_t n>
[[nodiscard]] qvec<T, n> nonconservative(const state<T, n>& w, const qvec<T, n>& q, const qvec<T, n>& dq,
                                         real dA, real dphi, bool dalton = true) {
  qvec<T, n> out{};
  const real A = w.area;
  const T& uI = w.ph[0].u;
  T liq(0.0);  // A sum_G p_l d alpha_l
  for (std::size_t l = 1; l < n; ++l) {
    const phase<T>& g = w.ph[l];
    const T& da = dq[index_alpha(l)];
    out[index_alpha(l)] = uI * da;
    const T Apda = A * (g.p * da);
    out[index_u(n, l, 0)] = T(0.0);
    out[index_u(n, l, 1)] = -Apda - g.alpha * g.p * dA + q[index_u(n, l, 0)] * dphi;
    out[index_u(n, l, 2)] = -(uI * Apda) + q[index_u(n, l, 1)] * dphi;
    liq = liq + Apda;
  }
  {
    const phase<T>& f = w.ph[0];
    out[index_u(n, 0, 0)] = T(0.0);
    out[index_u(n, 0, 1)] = liq - f.alpha * f.p * dA + q[index_u(n, 0, 0)] * dphi;
    out[index_u(n, 0, 2)] = uI * liq + q[index_u(n, 0, 1)] * dphi;
  }
  if (dalton && n >= 3) {
    const composition<T, n> c = gas_composition(w);
    // d x_k from d(m_k R_k) = R_k (dU_k0 - m_k dA) / A.
    std::array<T, n> dnk{}, dx{};
    T dN(0.0);
    for (std::size_t k = 1; k < n; ++k) {
      dnk[k] = w.ph[k].R * (dq[index_u(n, k, 0)] - w.ph[k].m() * dA) / A;
      dN = dN + dnk[k];
    }
    for (std::size_t k = 1; k < n; ++k) dx[k] = (dnk[k] - c.x[k] * dN) / c.N;
    for (std::size_t j = 1; j < n; ++j)
      for (std::size_t i = j + 1; i < n; ++i) {
        // A f_ji
        const T F = -(A * w.ph[i].alpha * w.ph[i].p * (dx[j] - c.x[j] * dx[i] / c.x[i]));
        out[index_u(n, j, 1)] = out[index_u(n, j, 1)] - F;
        out[index_u(n, i, 1)] = out[index_u(n, i, 1)] + F;
        out[index_u(n, j, 2)] = out[index_u(n, j, 2)] - w.ph[j].u * F;
        out[index_u(n, i, 2)] = out[index_u(n, i, 2)] + w.ph[j].u * F;
      }
  }
  return out;
}

/// Path integral N(q_L, q_R) = int_0^1 B(psi) psi' dsigma in closed form (see header).
template <class T, std::size_t n>
[[nodiscard]] qvec<T, n> path_integral(const state<T, n>& wl, const state<T, n>& wr, const geometry& gl,
                                       const geometry& gr, bool dalton = true) {
  using detail::lin;
  using detail::mean3;
  using detail::mean5;
  qvec<T, n> N{};
  const real Al = gl.area, Ar = gr.area;
  const real dA = Ar - Al, dphi = gr.phi - gl.phi;
  auto A = [&](real t) { return Al + t * dA; };
  const lin<T> uI{wl.ph[0].u, wr.ph[0].u};
  T liq_m(0.0), liq_e(0.0);
  for (std::size_t k = 0; k < n; ++k) {
    const lin<T> al{wl.ph[k].alpha, wr.ph[k].alpha}, rho{wl.ph[k].rho, wr.ph[k].rho};
    const lin<T> u{wl.ph[k].u, wr.ph[k].u}, p{wl.ph[k].p, wr.ph[k].p};
    // Wall term and gravity.
    const T wall = dA * mean3([&](real t) { return al.at(t) * p.at(t); });
    const T grav_m = dphi * mean3([&](real t) { return A(t) * al.at(t) * rho.at(t); });
    const T grav_e = dphi * mean5([&](real t) { return A(t) * al.at(t) * rho.at(t) * u.at(t); });
    N[index_u(n, k, 0)] = T(0.0);
    N[index_u(n, k, 1)] = grav_m - wall;
    N[index_u(n, k, 2)] = grav_e;
    if (k >= 1) {
      const T da = al.jump();
      N[index_alpha(k)] = da * mean3([&](real t) { return uI.at(t); });
      const T Ap = da * mean3([&](real t) { return A(t) * p.at(t); });
      const T uAp = da * mean3([&](real t) { return uI.at(t) * (A(t) * p.at(t)); });
      N[index_u(n, k, 1)] = N[index_u(n, k, 1)] - Ap;
      N[index_u(n, k, 2)] = N[index_u(n, k, 2)] - uAp;
      liq_m = liq_m + Ap;
      liq_e = liq_e + uAp;
    }
  }
  N[index_u(n, 0, 1)] = N[index_u(n, 0, 1)] + liq_m;
  N[index_u(n, 0, 2)] = N[index_u(n, 0, 2)] + liq_e;
  if (dalton && n >= 3) {
    const composition<T, n> cl = gas_composition(wl), cr = gas_composition(wr);
    const lin<T> Alin{T(Al), T(Ar)};
    for (std::size_t j = 1; j < n; ++j)
      for (std::size_t i = j + 1; i < n; ++i) {
        const lin<T> ai{wl.ph[i].alpha, wr.ph[i].alpha}, pi{wl.ph[i].p, wr.ph[i].p};
        const lin<T> uj{wl.ph[j].u, wr.ph[j].u}, xj{cl.x[j], cr.x[j]};
        const T dxj = xj.jump();
        // -A f_ji = A alpha_i p_i (d x_j - x_j d x_i / x_i) on gas j.
        const T m1 = dxj * mean3([&](real t) { return A(t) * ai.at(t) * pi.at(t); });
        const T e1 = dxj * mean5([&](real t) { return A(t) * ai.at(t) * pi.at(t) * uj.at(t); });
        const T m2 = log_path_integral<T, 4>({Alin, ai, pi, xj}, cl.x[i], cr.x[i]);
        const T e2 = log_path_integral<T, 5>({Alin, ai, pi, xj, uj}, cl.x[i], cr.x[i]);
        const T Fm = m1 - m2, Fe = e1 - e2;
        N[index_u(n, j, 1)] = N[index_u(n, j, 1)] + Fm;
        N[index_u(n, i, 1)] = N[index_u(n, i, 1)] - Fm;
        N[index_u(n, j, 2)] = N[index_u(n, j, 2)] + Fe;
        N[index_u(n, i, 2)] = N[index_u(n, i, 2)] - Fe;
      }
  }
  return N;
}

template <class T, std::size_t n>
struct fluctuation_result {
  qvec<T, n> dm{};  ///< D^- (to the left element)
  qvec<T, n> dp{};  ///< D^+ (to the right element)
  eos_status status = eos_status::in_table;  ///< worst of both states; invalid => D = 0, unusable
};

/// Fluctuations D^-, D^+ at a face from the primitive states of both sides.
template <class T, std::size_t n>
[[nodiscard]] fluctuation_result<T, n> fluctuations(const state<T, n>& wl, const state<T, n>& wr,
                                                    const qvec<T, n>& ql, const qvec<T, n>& qr,
                                                    const geometry& gl, const geometry& gr,
                                                    const model_options& opt = {}) {
  using detail::mean3;
  fluctuation_result<T, n> r{};
  r.status = worst(wl.status, wr.status);
  if (r.status == eos_status::invalid) {
    for (std::size_t i = 0; i < n_dynamic<n>; ++i) r.dm[i] = r.dp[i] = T(0.0);
    return r;
  }
  const qvec<T, n> fl = flux(wl, ql), fr = flux(wr, qr);
  const qvec<T, n> ncp = path_integral(wl, wr, gl, gr, opt.dalton);
  const fluctuation_options& fo = opt.face;

  const real Al = gl.area, Ar = gr.area;
  const real Am = 0.5 * (Al + Ar);
  const real dphi = gr.phi - gl.phi;
  auto A = [&](real t) { return Al + t * (Ar - Al); };
  const T uI = 0.5 * (wl.ph[0].u + wr.ph[0].u);
  const T absuI = abs_of(uI);

  // Rusanov speed: over all phases and both sides.
  T smax(0.0);
  if (fo.kind == dissipation::rusanov) smax = larger(max_speed(wl), max_speed(wr));

  qvec<T, n> d{};
  // Liquid coupling c_0 = sum_G d alpha_l int A (p_l - p_0) dsigma.
  T c0(0.0);
  for (std::size_t l = 1; l < n; ++l) {
    const T da = wr.ph[l].alpha - wl.ph[l].alpha;
    c0 = c0 + da * mean3([&](real t) {
      return A(t) * ((wl.ph[l].p - wl.ph[0].p) + t * ((wr.ph[l].p - wr.ph[0].p) - (wl.ph[l].p - wl.ph[0].p)));
    });
    d[index_alpha(l)] = (fo.kind == dissipation::rusanov ? smax : absuI) * da;
  }
  for (std::size_t k = 0; k < n; ++k) {
    const phase<T>& L = wl.ph[k];
    const phase<T>& R = wr.ph[k];
    const T alpha = 0.5 * (L.alpha + R.alpha);
    const T rho = 0.5 * (L.rho + R.rho);
    const T u = 0.5 * (L.u + R.u);
    const T cl = sqrt_of(L.c2), cr = sqrt_of(R.c2);
    const T c = 0.5 * (cl + cr);
    const T kappa = 0.5 * (L.kappa + R.kappa);
    const T eps = 0.5 * (L.eps + R.eps);
    const T rhoe = 0.5 * (L.rho * L.e + R.rho * R.e);

    const T dalpha = R.alpha - L.alpha;
    const T drho = R.rho - L.rho;
    const T du = R.u - L.u;
    const T vol = mean3([&](real t) { return A(t) * (L.alpha + t * dalpha); });
    const T mass = (Al * L.alpha * L.rho + 4.0 * (Am * alpha * rho) + Ar * R.alpha * R.rho) / 6.0;
    const T coupling = k == 0 ? c0 / vol : T(0.0);
    const T dpstar = (R.p - L.p) + dphi * mass / vol + coupling;

    T d_rho{}, d_u{}, d_p{};
    const T contact = fo.kind == dissipation::rusanov ? smax : absuI;
    if (fo.kind == dissipation::rusanov) {
      d_rho = smax * drho;
      d_u = smax * du;
      d_p = smax * dpstar;
    } else {
      T z(1.0);
      if (fo.kind == dissipation::roe_lm) {
        const T mloc = larger(abs_of(L.u) / cl, abs_of(R.u) / cr);
        z = smaller(T(1.0), larger(mloc, T(fo.mach_cutoff)));
      }
      const T c2 = c * c;
      const T a1 = (dpstar - z * rho * c * du) / (2.0 * c2);
      const T a3 = (dpstar + z * rho * c * du) / (2.0 * c2);
      const T a2 = drho - dpstar / c2;
      const T delta = fo.harten * c;
      auto fix = [&](const T& lam) -> T {
        const T al = abs_of(lam);
        if (val(al) >= val(delta) || !(val(delta) > 0)) return al;
        return (lam * lam + delta * delta) / (2.0 * delta);
      };
      const T l1 = fix(u - c);
      const T l2 = abs_of(u);
      const T l3 = fix(u + c);
      d_rho = l1 * a1 + l2 * a2 + l3 * a3;
      d_u = (c / rho) * (l3 * a3 - l1 * a1);
      d_p = c2 * (l1 * a1 + l3 * a3);
    }
    // Contact part of the liquid coupling: |u_I| (dp - dp~), dp~ = dp + coupling.
    d_p = d_p - contact * coupling;
    // d q / d w at the midpoint: phase block times A alpha, plus the alpha column.
    const T Aa = Am * alpha;
    const T d_alpha = contact * dalpha;  // for k = 0: -sum_G of the gas rows
    const T E = 0.5 * u * u;
    d[index_u(n, k, 0)] = Aa * d_rho + Am * (rho * d_alpha);
    d[index_u(n, k, 1)] = Aa * (u * d_rho + rho * d_u) + Am * (rho * u * d_alpha);
    d[index_u(n, k, 2)] =
        Aa * ((E + kappa) * d_rho + rho * u * d_u + eps * d_p) + Am * ((rho * E + rhoe) * d_alpha);
  }
  for (std::size_t i = 0; i < n_dynamic<n>; ++i) {
    const T central = 0.5 * ((fr[i] - fl[i]) + ncp[i]);
    r.dm[i] = central - 0.5 * d[i];
    r.dp[i] = central + 0.5 * d[i];
  }
  return r;
}

}  // namespace stdg::bn
