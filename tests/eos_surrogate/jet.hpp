#pragma once
// Jet of the entropy s(rho,e) from a Helmholtz state f(rho,T) with derivatives up to order 3.
//
// Used (i) by the IF97 reference "surrogate" and the independent truth evaluator of the suite and
// (ii) by candidate (B) as the recipe to expose s(rho,e) derivatives (T3 section 4/5).
//
// Derivation (all by the chain rule; self-checked in test_eos_surrogate_if97.cpp against
// Richardson differences and by the redundant mixed third derivatives):
//   s = -f_T,  e = f - T f_T,  p = rho^2 f_rho,  g = f + rho f_rho,
//   s_e = 1/T,  s_rho = -f_rho / T                 (Gibbs relation de = T ds + p/rho^2 drho).
// Hence every derivative of s(rho,e) of order <= 3 is a derivative of order <= 2 of the functions
// 1/T(rho,e) and G = -f_rho/T, which need f up to order 3. With T(rho,e) the inverse of e(rho,T),
//   T_e = 1/e_T, T_rho = -e_rho/e_T, T_ee = -e_TT/e_T^3, ...
// The mixed third derivatives are computed twice (s_rho rho e = (1/T)_rho rho = G_rho e, s_rho e e)
// and the two values are compared in the self-test.

#include <cmath>

#include "eos_surrogate.hpp"
#include "stdg/eos/if97/if97.hpp"

namespace stdg::eos::verify {

/// Redundancy defect of the jet construction: max |difference| of the doubly computed mixed
/// third derivatives, relative to their size (diagnostic for the self-test).
struct JetDiagnostics {
  double mixed_rho_rho_e = 0.0, mixed_rho_e_e = 0.0;
};

/// Compute the EosPoint (status left at in_table) for a Helmholtz state. `e` is recomputed as
/// f - T f_T. Requires f_TT < 0 (c_v > 0) for a finite result; otherwise values may be non-finite.
[[nodiscard]] inline EosPoint point_from_helmholtz(const HelmholtzState& hs,
                                                   JetDiagnostics* diag = nullptr) {
  const double rho = hs.rho, T = hs.T;
  const Partials& f = hs.f;
  EosPoint o;
  o.status = Status::in_table;
  o.rho = rho;
  o.T = T;
  o.s = -f(0, 1);
  o.e = f(0, 0) - T * f(0, 1);
  o.p = rho * rho * f(1, 0);
  o.g = f(0, 0) + rho * f(1, 0);
  // e jets in (rho,T)
  const double e_r = f(1, 0) - T * f(1, 1);
  const double e_T = -T * f(0, 2);
  const double e_rr = f(2, 0) - T * f(2, 1);
  const double e_rT = -T * f(1, 2);
  const double e_TT = -f(0, 2) - T * f(0, 3);
  // T(rho,e)
  const double T_e = 1.0 / e_T;
  const double T_r = -e_r / e_T;
  const double T_ee = -e_TT / (e_T * e_T * e_T);
  const double T_re = -T_e * (e_rT * e_T - e_r * e_TT) / (e_T * e_T);
  const double T_rr = -((e_rr + e_rT * T_r) * e_T - e_r * (e_rT + e_TT * T_r)) / (e_T * e_T);
  o.T_rho = T_r;
  o.T_e = T_e;
  // p
  const double p_r = 2.0 * rho * f(1, 0) + rho * rho * f(2, 0);
  const double p_T = rho * rho * f(1, 1);
  o.p_rho = p_r + p_T * T_r;
  o.p_e = p_T * T_e;
  // g = f + rho f_rho
  const double g_r = 2.0 * f(1, 0) + rho * f(2, 0);
  const double g_T = f(0, 1) + rho * f(1, 1);
  o.g_rho = g_r + g_T * T_r;
  o.g_e = g_T * T_e;
  // sound speed, route "(dp/drho)_T + T p_T^2 / (rho^2 c_v)" (independent of the s-jet route)
  const double cv = -T * f(0, 2);
  o.c2 = p_r + T * p_T * p_T / (rho * rho * cv);

  // jet of s(rho,e)
  SJet& j = o.sj;
  j.order = 3;
  j(0, 0) = o.s;
  j(0, 1) = 1.0 / T;
  j(1, 0) = -f(1, 0) / T;
  // (1/T)_a, (1/T)_ab
  const double iT_r = -T_r / (T * T), iT_e = -T_e / (T * T);
  const double iT_rr = -T_rr / (T * T) + 2.0 * T_r * T_r / (T * T * T);
  const double iT_re = -T_re / (T * T) + 2.0 * T_r * T_e / (T * T * T);
  const double iT_ee = -T_ee / (T * T) + 2.0 * T_e * T_e / (T * T * T);
  // G = -f_rho/T as a function of (rho,T): jet to order 2
  const double fr = f(1, 0), fr_r = f(2, 0), fr_T = f(1, 1);
  const double fr_rr = f(3, 0), fr_rT = f(2, 1), fr_TT = f(1, 2);
  const double iT = 1.0 / T, iT1 = -1.0 / (T * T), iT2 = 2.0 / (T * T * T);
  const double G = -fr * iT;
  const double G_r = -fr_r * iT;
  const double G_T = -fr_T * iT - fr * iT1;
  const double G_rr = -fr_rr * iT;
  const double G_rT = -fr_rT * iT - fr_r * iT1;
  const double G_TT = -fr_TT * iT - 2.0 * fr_T * iT1 - fr * iT2;
  (void)G;
  // compose with T(rho,e)
  const double Gt_r = G_r + G_T * T_r;
  const double Gt_e = G_T * T_e;
  const double Gt_rr = G_rr + 2.0 * G_rT * T_r + G_TT * T_r * T_r + G_T * T_rr;
  const double Gt_re = G_rT * T_e + G_TT * T_r * T_e + G_T * T_re;
  const double Gt_ee = G_TT * T_e * T_e + G_T * T_ee;
  j(2, 0) = Gt_r;   // s_rho rho
  j(1, 1) = iT_r;   // s_rho e  (also Gt_e)
  j(0, 2) = iT_e;   // s_e e
  j(3, 0) = Gt_rr;  // s_rho rho rho
  j(2, 1) = iT_rr;  // s_rho rho e (also Gt_re)
  j(1, 2) = iT_re;  // s_rho e e   (also Gt_ee)
  j(0, 3) = iT_ee;  // s_e e e
  if (diag) {
    auto rel = [](double a, double b) { return std::abs(a - b) / std::max(std::abs(a), 1e-300); };
    diag->mixed_rho_rho_e = std::max(rel(iT_rr, Gt_re), rel(iT_r, Gt_e));
    diag->mixed_rho_e_e = rel(iT_re, Gt_ee);
  }
  return o;
}

/// EosPoint from a jet of s(rho,e) (D3.1, P3.2 and the Jacobian entries of T3 section 5, candidate (A)).
/// status is in_table when the result is finite with T_e > 0 (c_v > 0) and c^2 > 0, else invalid.
[[nodiscard]] inline EosPoint point_from_sjet(double rho, double e, const SJet& j, bool require_physical = true) {
  EosPoint o;
  o.status = Status::invalid;
  o.rho = rho;
  o.e = e;
  o.sj = j;
  const double s = j(0, 0), se = j(0, 1), sr = j(1, 0), srr = j(2, 0), sre = j(1, 1), see = j(0, 2);
  if (!std::isfinite(s) || !(se > 0.0) || !std::isfinite(see)) return o;
  o.s = s;
  o.T = 1.0 / se;
  o.p = -rho * rho * sr / se;
  o.g = e + o.p / rho - o.T * s;
  o.T_rho = -sre / (se * se);
  o.T_e = -see / (se * se);
  o.p_rho = -2.0 * rho * sr / se - rho * rho * srr / se + rho * rho * sr * sre / (se * se);
  o.p_e = -rho * rho * sre / se + rho * rho * sr * see / (se * se);
  o.g_rho = o.p_rho / rho - s * o.T_rho;
  o.g_e = o.p_e / rho - s * o.T_e;
  o.c2 = o.p_rho + o.p * o.p_e / (rho * rho);
  bool fin = true;
  for (double x : {o.T, o.p, o.g, o.c2, o.T_rho, o.T_e, o.p_rho, o.p_e, o.g_rho, o.g_e}) fin = fin && std::isfinite(x);
  if (fin && (!require_physical || (o.T_e > 0.0 && o.c2 > 0.0))) o.status = Status::in_table;
  return o;
}

}  // namespace stdg::eos::verify
