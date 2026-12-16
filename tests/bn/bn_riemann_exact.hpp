#pragma once
// Exact solution of the Riemann problem of the two-phase Baer-Nunziato model with
// stiffened-gas phases, for the subsonic configuration (gas subsonic relative to the solid
// contact). Test reference of WP-BN (issue #80); not part of the library.
//
// Model: phase 0 ("solid" in the Baer-Nunziato literature, the liquid here) carries the
// interface velocity, u_I = u_0, and the interface pressure is the gas pressure: closure C1
// of T2 for n = 2. Wave structure (T2 Prop. 5.2, 5.5; [AW04], [SWK06]): each phase has its
// own acoustic waves and contact; the phase-0 contact (speed V = u_0*) is the only wave
// across which alpha jumps. Across it (T2 Prop. 5.5(b)):
//   u_0 continuous,
//   M   = alpha_1 rho_1 (u_1 - V)                         (gas mass flux)
//   s_1                                                    (gas entropy)
//   H   = h_1 + (u_1 - V)^2 / 2                            (gas total enthalpy)
//   P   = alpha_0 p_0 + alpha_1 p_1 + alpha_1 rho_1 (u_1 - V)^2   (mixture momentum)
// are continuous. Everything else is the single-phase Riemann problem of each phase (the
// pressure functions of the shock and rarefaction curves, as for the Euler equations).
//
// Unknowns: x = (p_0L*, p_0R*, p_a, p_b, rho_b), where a is the gas state on the upstream
// side of the phase-0 contact (connected to its initial state by an acoustic wave only) and
// b the gas state on the downstream side (between the phase-0 contact and the gas contact).
// Equations: V from the left = V from the right, and the four invariants. Solved by Newton's
// method with a difference-quotient Jacobian. "Upstream = left" is assumed; the mirrored
// problem covers the other case. The assumption and the subsonic condition are checked.

#include <array>
#include <cmath>
#include <cstddef>
#include <utility>

#include "stdg/core.hpp"

namespace stdg::bn::test::riemann {

struct gas {
  real gamma, pi;  ///< p = (gamma - 1) rho e - gamma pi
};
struct prim {
  real rho, u, p;
};
struct data {
  gas eos0, eos1;
  prim l0, l1, r0, r1;  ///< left / right states of phase 0 and phase 1
  real alpha0_l, alpha0_r;
};
struct point {
  real alpha0;
  prim ph0, ph1;
};

/// u-jump function f(p*; K) of the acoustic wave and the density behind it.
inline std::pair<real, real> wave(const gas& g, const prim& k, real ps) {
  const real P = ps + g.pi, Pk = k.p + g.pi;
  const real gm = (g.gamma - 1) / (g.gamma + 1);
  if (ps > k.p) {
    const real A = 2 / ((g.gamma + 1) * k.rho), B = gm * Pk;
    return {(ps - k.p) * std::sqrt(A / (P + B)), k.rho * (P / Pk + gm) / (gm * P / Pk + 1)};
  }
  const real a = std::sqrt(g.gamma * Pk / k.rho);
  return {2 * a / (g.gamma - 1) * (std::pow(P / Pk, (g.gamma - 1) / (2 * g.gamma)) - 1),
          k.rho * std::pow(P / Pk, 1 / g.gamma)};
}

/// State of a left-going acoustic wave (K -> star state (rho*, u*, p*)) at xi = x/t.
inline prim sample_left(const gas& g, const prim& k, const prim& star, real xi) {
  const real Pk = k.p + g.pi, a = std::sqrt(g.gamma * Pk / k.rho);
  if (star.p > k.p) {
    const real S = k.u - a * std::sqrt((g.gamma + 1) / (2 * g.gamma) * (star.p + g.pi) / Pk + (g.gamma - 1) / (2 * g.gamma));
    return xi < S ? k : star;
  }
  const real as = std::sqrt(g.gamma * (star.p + g.pi) / star.rho);
  if (xi < k.u - a) return k;
  if (xi > star.u - as) return star;
  const real c = 2 / (g.gamma + 1) + (g.gamma - 1) / ((g.gamma + 1) * a) * (k.u - xi);
  const real rho = k.rho * std::pow(c, 2 / (g.gamma - 1));
  return {rho, 2 / (g.gamma + 1) * (a + (g.gamma - 1) / 2 * k.u + xi), Pk * std::pow(c, 2 * g.gamma / (g.gamma - 1)) - g.pi};
}
/// Right-going wave by reflection.
inline prim sample_right(const gas& g, const prim& k, const prim& star, real xi) {
  const prim m = sample_left(g, {k.rho, -k.u, k.p}, {star.rho, -star.u, star.p}, -xi);
  return {m.rho, -m.u, m.p};
}

/// Star pressure of the single-phase Riemann problem (Newton with difference quotient).
inline real euler_star_pressure(const gas& g, const prim& l, const prim& r) {
  real p = 0.5 * (l.p + r.p);
  for (int it = 0; it < 200; ++it) {
    auto F = [&](real x) { return wave(g, l, x).first + wave(g, r, x).first + r.u - l.u; };
    const real h = 1e-7 * (p + g.pi), f = F(p);
    real pn = p - f * 2 * h / (F(p + h) - F(p - h));
    if (pn + g.pi <= 0) pn = 0.5 * (p - g.pi);
    if (std::abs(pn - p) <= 1e-14 * (std::abs(p) + g.pi)) return pn;
    p = pn;
  }
  return p;
}

struct solution {
  data d{};
  bool mirrored = false;
  bool converged = false;
  bool consistent = false;  ///< gas flows left to right through the phase-0 contact, subsonically
  real V = 0;               ///< speed of the phase-0 contact
  prim s0l{}, s0r{};        ///< phase-0 star states
  prim a{}, b{}, c{};       ///< gas: upstream of V, between V and the gas contact, behind the right wave
  real residual = 0;        ///< scaled residual of the five equations

  /// The four invariants on the two sides of the phase-0 contact, for the jump-relation check.
  [[nodiscard]] std::array<std::array<real, 2>, 4> invariants() const {
    const real al = 1 - d.alpha0_l, ar = 1 - d.alpha0_r;
    const gas& g = d.eos1;
    auto side = [&](real a0, real ag, const prim& s0, const prim& s1) {
      const real w = s1.u - V;
      return std::array<real, 4>{ag * s1.rho * w, (s1.p + g.pi) / std::pow(s1.rho, g.gamma),
                                 g.gamma * (s1.p + g.pi) / ((g.gamma - 1) * s1.rho) + 0.5 * w * w,
                                 a0 * s0.p + ag * s1.p + ag * s1.rho * w * w};
    };
    const auto L = side(d.alpha0_l, al, s0l, a), R = side(d.alpha0_r, ar, s0r, b);
    return {{{L[0], R[0]}, {L[1], R[1]}, {L[2], R[2]}, {L[3], R[3]}}};
  }

  [[nodiscard]] point sample_unmirrored(real xi) const {
    point pt{};
    pt.alpha0 = xi < V ? d.alpha0_l : d.alpha0_r;
    pt.ph0 = xi < V ? sample_left(d.eos0, d.l0, s0l, xi) : sample_right(d.eos0, d.r0, s0r, xi);
    if (xi < V) pt.ph1 = sample_left(d.eos1, d.l1, a, xi);
    else if (xi < b.u) pt.ph1 = b;
    else pt.ph1 = sample_right(d.eos1, d.r1, c, xi);
    return pt;
  }
  [[nodiscard]] point sample(real xi) const {
    if (!mirrored) return sample_unmirrored(xi);
    point pt = sample_unmirrored(-xi);
    pt.ph0.u = -pt.ph0.u;
    pt.ph1.u = -pt.ph1.u;
    return pt;
  }
};

inline solution solve_oriented(const data& d) {
  solution s{};
  s.d = d;
  const real ag_l = 1 - d.alpha0_l, ag_r = 1 - d.alpha0_r;
  const gas& g = d.eos1;
  using vec = std::array<real, 5>;
  auto eval = [&](const vec& x, solution* out) {
    const auto [f0l, r0l] = wave(d.eos0, d.l0, x[0]);
    const auto [f0r, r0r] = wave(d.eos0, d.r0, x[1]);
    const real V = d.l0.u - f0l;
    const auto [fa, ra] = wave(g, d.l1, x[2]);
    const real ua = d.l1.u - fa;
    const auto [fc, rc] = wave(g, d.r1, x[3]);
    const real ub = d.r1.u + fc;
    const real wa = ua - V, wb = ub - V, rb = x[4];
    const real Ma = ag_l * ra * wa, Mb = ag_r * rb * wb;
    const real Sa = (x[2] + g.pi) / std::pow(ra, g.gamma), Sb = (x[3] + g.pi) / std::pow(rb, g.gamma);
    const real Ha = g.gamma * (x[2] + g.pi) / ((g.gamma - 1) * ra) + 0.5 * wa * wa;
    const real Hb = g.gamma * (x[3] + g.pi) / ((g.gamma - 1) * rb) + 0.5 * wb * wb;
    const real Pa = d.alpha0_l * x[0] + ag_l * x[2] + ag_l * ra * wa * wa;
    const real Pb = d.alpha0_r * x[1] + ag_r * x[3] + ag_r * rb * wb * wb;
    const real c0 = std::sqrt(d.eos0.gamma * (d.l0.p + d.eos0.pi) / d.l0.rho);
    const real c1 = std::sqrt(g.gamma * (d.l1.p + g.pi) / d.l1.rho);
    if (out != nullptr) {
      out->V = V;
      out->s0l = {r0l, V, x[0]};
      out->s0r = {r0r, V, x[1]};
      out->a = {ra, ua, x[2]};
      out->b = {rb, ub, x[3]};
      out->c = {rc, ub, x[3]};
      const real ca = std::sqrt(g.gamma * (x[2] + g.pi) / ra), cb = std::sqrt(g.gamma * (x[3] + g.pi) / rb);
      out->consistent = wa >= 0 && wb >= 0 && wa < ca && wb < cb;
    }
    return vec{(V - (d.r0.u + f0r)) / c0, (Ma - Mb) / (d.l1.rho * c1), (Sa - Sb) / Sa, (Ha - Hb) / (c1 * c1),
               (Pa - Pb) / (std::abs(d.l0.p) + d.eos0.pi + std::abs(d.l1.p) + g.pi)};
  };
  const real p0 = euler_star_pressure(d.eos0, d.l0, d.r0), p1 = euler_star_pressure(g, d.l1, d.r1);
  vec x{p0, p0, p1, p1, wave(g, d.l1, p1).second};
  const std::array<real, 5> off{d.eos0.pi, d.eos0.pi, g.pi, g.pi, 0.0};
  for (int it = 0; it < 200; ++it) {
    const vec F = eval(x, nullptr);
    std::array<vec, 5> J{};
    for (std::size_t j = 0; j < 5; ++j) {
      vec xp = x, xm = x;
      const real h = 1e-6 * (x[j] + off[j]);
      xp[j] += h;
      xm[j] -= h;
      const vec Fp = eval(xp, nullptr), Fm = eval(xm, nullptr);
      for (std::size_t i = 0; i < 5; ++i) J[i][j] = (Fp[i] - Fm[i]) / (2 * h);
    }
    // Gaussian elimination with partial pivoting
    vec rhs{};
    for (std::size_t i = 0; i < 5; ++i) rhs[i] = -F[i];
    for (std::size_t cidx = 0; cidx < 5; ++cidx) {
      std::size_t piv = cidx;
      for (std::size_t i = cidx + 1; i < 5; ++i)
        if (std::abs(J[i][cidx]) > std::abs(J[piv][cidx])) piv = i;
      std::swap(J[cidx], J[piv]);
      std::swap(rhs[cidx], rhs[piv]);
      for (std::size_t i = cidx + 1; i < 5; ++i) {
        const real f = J[i][cidx] / J[cidx][cidx];
        for (std::size_t j = cidx; j < 5; ++j) J[i][j] -= f * J[cidx][j];
        rhs[i] -= f * rhs[cidx];
      }
    }
    vec dx{};
    for (std::size_t cidx = 5; cidx-- > 0;) {
      real sum = rhs[cidx];
      for (std::size_t j = cidx + 1; j < 5; ++j) sum -= J[cidx][j] * dx[j];
      dx[cidx] = sum / J[cidx][cidx];
    }
    real lam = 1, step = 0;
    for (std::size_t j = 0; j < 5; ++j)
      while (x[j] + off[j] + lam * dx[j] <= 0.1 * (x[j] + off[j])) lam *= 0.5;
    for (std::size_t j = 0; j < 5; ++j) {
      x[j] += lam * dx[j];
      step = std::max(step, std::abs(lam * dx[j]) / (x[j] + off[j]));
    }
    if (step <= 1e-13) {
      s.converged = true;
      break;
    }
  }
  const vec F = eval(x, &s);
  for (real f : F) s.residual = std::max(s.residual, std::abs(f));
  return s;
}

/// Exact solution; tries "gas flows left to right through the phase-0 contact" first, then
/// the mirrored problem. `consistent` tells whether the assumed configuration holds.
inline solution solve(const data& d) {
  solution s = solve_oriented(d);
  if (s.converged && s.consistent) return s;
  data m = d;
  m.l0 = {d.r0.rho, -d.r0.u, d.r0.p};
  m.r0 = {d.l0.rho, -d.l0.u, d.l0.p};
  m.l1 = {d.r1.rho, -d.r1.u, d.r1.p};
  m.r1 = {d.l1.rho, -d.l1.u, d.l1.p};
  m.alpha0_l = d.alpha0_r;
  m.alpha0_r = d.alpha0_l;
  solution t = solve_oriented(m);
  t.mirrored = true;
  return t;
}

}  // namespace stdg::bn::test::riemann
