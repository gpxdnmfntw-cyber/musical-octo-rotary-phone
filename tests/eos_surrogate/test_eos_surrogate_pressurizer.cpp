// D35 pressurizer measurement (ADR 0035 §3, E5): the saturation pair of the shipped surrogate
// tables of L2-A (data/eos/if97_surrogate_{A,B}.txt, table format v1) at 15.513 MPa (2,250 psia),
// evaluated through stdg::eos::table::evaluate(), the conformance oracle of D34, against IF97.
//
// Method. The pair is the Maxwell line of the two phase potentials of one table (T3 D7.4): the
// equilibrium p_l = p_v = P, T_l = T_v, g_l = g_v is solved by Newton with the analytic Jacobian
// built from the 3-jet of the stored potential (s(rho,e) for (A), f(rho,T) for (B)).
// Reported against IF97 region 4 (T_s(P), with rho', h' from region 1 and rho'', h'' from region 2
// at (P, T_s)) and against the Maxwell line of regions 1 and 2 at P.
//
// Gate (derived, not chosen): |T_sat(table) - T_s(P)| <= 0.165 K, half the 0.33 K tolerance of the
// predicted pressurizer temperature at M2 (ADR 0021, ADR 0023 §11 sensitivity rule). ADR 0035 §3:
// if this is exceeded, the band layout is revised before M2 by a recorded decision. Both states
// must be `in_table` (D19). Everything else (rho', rho'', h', h'', the shift against the
// regions-1/2 Maxwell line, the transition-band indicator, a pressure sweep 1-21 MPa) is reported.

#include <array>
#include <cmath>
#include <cstdio>
#include <optional>
#include <string>

#include "stdg/eos/if97/if97.hpp"
#include "stdg/eos/table/table.hpp"
#include "test_util.hpp"

namespace tb = stdg::eos::table;
namespace if97 = stdg::eos::if97;

namespace {

constexpr double P_pressurizer = 15.513e6;  ///< 2,250 psia (DCD), ADR 0035 E5
/// Half of the 0.33 K pressurizer-temperature tolerance at M2 (ADR 0023 §11, ADR 0035 §3).
constexpr double Tsat_gate = 0.5 * 0.33;

/// Thermodynamic state of one phase at (rho, z) from the stored potential, with the partials in
/// (rho, z) needed by Newton. z = e for (A), z = T for (B).
struct Thermo {
  tb::status st = tb::status::invalid;
  double rho = 0, z = 0;
  double T = 0, p = 0, g = 0, h = 0, e = 0, s = 0;
  double T_r = 0, T_z = 0, p_r = 0, p_z = 0, g_r = 0, g_z = 0;
};

Thermo thermo(const tb::table& t, const tb::phase& ph, double rho, double z) {
  const tb::potential_jet j = tb::evaluate(t, ph, rho, z);
  Thermo o;
  o.st = j.st;
  o.rho = rho;
  o.z = z;
  if (j.st == tb::status::invalid) return o;
  const auto& d = j.d;  // psi, psi_r, psi_z, psi_rr, psi_rz, psi_zz, ...
  if (t.cand == tb::candidate::A) {
    const double s = d[0], sr = d[1], se = d[2], srr = d[3], sre = d[4], see = d[5];
    o.e = z;
    o.s = s;
    o.T = 1.0 / se;
    o.p = -rho * rho * sr / se;
    o.T_r = -sre / (se * se);
    o.T_z = -see / (se * se);
    o.p_r = -2.0 * rho * sr / se - rho * rho * srr / se + rho * rho * sr * sre / (se * se);
    o.p_z = -rho * rho * sre / se + rho * rho * sr * see / (se * se);
  } else {
    const double f = d[0], fr = d[1], fT = d[2], frr = d[3], frT = d[4];
    o.T = z;
    o.s = -fT;
    o.e = f + z * o.s;
    o.p = rho * rho * fr;
    o.T_r = 0.0;
    o.T_z = 1.0;
    o.p_r = 2.0 * rho * fr + rho * rho * frr;
    o.p_z = rho * rho * frT;
  }
  o.h = o.e + o.p / rho;
  o.g = o.h - o.T * o.s;
  // dg = v dp - s dT
  o.g_r = o.p_r / rho - o.s * o.T_r;
  o.g_z = o.p_z / rho - o.s * o.T_z;
  return o;
}

/// True if (rho, z) lies inside a transition band of the phase (ADR 0035 §3: the indicator
/// `in_transition_band`, here computed from the band list of format v1, section 4): a blend zone
/// whose two patches sample different IF97 equations. Blends between patches of the same equation
/// are not transition bands.
bool in_band(const tb::phase& ph, double rho, double z) {
  const double zeta = ph.coord == tb::blend_coord::z ? z : std::log(rho);
  for (std::size_t i = 0; i < ph.bands.size(); ++i)
    if (zeta > ph.bands[i].first && zeta < ph.bands[i].second && ph.patches[i].source != ph.patches[i + 1].source)
      return true;
  return false;
}

struct Pair {
  Thermo l, v;
  double residual = 0;
  int iterations = 0;
  bool ok = false;
};

/// 4x4 / 3x3 dense solve by Gaussian elimination with partial pivoting (in place).
template <std::size_t N>
bool solve(std::array<std::array<double, N>, N> A, std::array<double, N>& b) {
  for (std::size_t k = 0; k < N; ++k) {
    std::size_t piv = k;
    for (std::size_t i = k + 1; i < N; ++i)
      if (std::abs(A[i][k]) > std::abs(A[piv][k])) piv = i;
    if (!(std::abs(A[piv][k]) > 0.0)) return false;
    std::swap(A[k], A[piv]);
    std::swap(b[k], b[piv]);
    for (std::size_t i = k + 1; i < N; ++i) {
      const double m = A[i][k] / A[k][k];
      for (std::size_t j = k; j < N; ++j) A[i][j] -= m * A[k][j];
      b[i] -= m * b[k];
    }
  }
  for (std::size_t k = N; k-- > 0;) {
    for (std::size_t j = k + 1; j < N; ++j) b[k] -= A[k][j] * b[j];
    b[k] /= A[k][k];
  }
  return true;
}

/// Maxwell line of the table's liquid and vapour potentials at pressure P. Scaled residuals:
/// (p - P)/P per phase, (T_l - T_v)/T, (g_l - g_v)/(R T). Newton stops when the scaled residual no
/// longer decreases (round-off level) or after 50 iterations.
Pair saturation_pair(const tb::table& t, double P, double rho_l, double z_l, double rho_v, double z_v) {
  const tb::phase& L = *t.find("liquid");
  const tb::phase& V = *t.find("vapour");
  Pair best;
  best.residual = std::numeric_limits<double>::infinity();
  const bool A = t.cand == tb::candidate::A;
  for (int it = 0; it < 50; ++it) {
    const Thermo l = thermo(t, L, rho_l, z_l), v = thermo(t, V, rho_v, z_v);
    if (l.st == tb::status::invalid || v.st == tb::status::invalid) break;
    const double Tn = l.T, gn = t.R * l.T;
    const double r0 = (l.p - P) / P, r1 = (v.p - P) / P, r2 = (l.T - v.T) / Tn, r3 = (l.g - v.g) / gn;
    const double res = A ? std::max({std::abs(r0), std::abs(r1), std::abs(r2), std::abs(r3)})
                         : std::max({std::abs(r0), std::abs(r1), std::abs(r3)});
    if (!(res < best.residual)) break;
    best = Pair{l, v, res, it, true};
    if (A) {
      // unknowns (rho_l, e_l, rho_v, e_v)
      std::array<std::array<double, 4>, 4> J{{{l.p_r / P, l.p_z / P, 0, 0},
                                              {0, 0, v.p_r / P, v.p_z / P},
                                              {l.T_r / Tn, l.T_z / Tn, -v.T_r / Tn, -v.T_z / Tn},
                                              {l.g_r / gn, l.g_z / gn, -v.g_r / gn, -v.g_z / gn}}};
      std::array<double, 4> b{-r0, -r1, -r2, -r3};
      if (!solve(J, b)) break;
      rho_l += b[0];
      z_l += b[1];
      rho_v += b[2];
      z_v += b[3];
    } else {
      // unknowns (rho_l, rho_v, T), z_l = z_v = T
      std::array<std::array<double, 3>, 3> J{{{l.p_r / P, 0, l.p_z / P},
                                              {0, v.p_r / P, v.p_z / P},
                                              {l.g_r / gn, -v.g_r / gn, (l.g_z - v.g_z) / gn}}};
      std::array<double, 3> b{-r0, -r1, -r3};
      if (!solve(J, b)) break;
      rho_l += b[0];
      rho_v += b[1];
      z_l += b[2];
      z_v = z_l;
    }
  }
  return best;
}

struct If97Sat {
  double Ts = 0, rho_l = 0, rho_v = 0, h_l = 0, h_v = 0, u_l = 0, u_v = 0;
};

If97Sat if97_region4(double P) {
  If97Sat r;
  r.Ts = if97::Tsat(P);
  const auto l = if97::evaluate_pT(if97::Equation::region1, P, r.Ts);
  const auto v = if97::evaluate_pT(if97::Equation::region2, P, r.Ts);
  r.rho_l = l.value().props.rho;
  r.rho_v = v.value().props.rho;
  r.h_l = l.value().props.h;
  r.h_v = v.value().props.h;
  r.u_l = l.value().props.u;
  r.u_v = v.value().props.u;
  return r;
}

/// Maxwell line of IF97 regions 1 and 2 at P: g_1(P,T) = g_2(P,T), Newton in T with
/// d(g_1 - g_2)/dT = -(s_1 - s_2).
If97Sat if97_maxwell12(double P) {
  If97Sat r;
  double T = if97::Tsat(P);
  for (int it = 0; it < 30; ++it) {
    const auto l = if97::evaluate_pT(if97::Equation::region1, P, T).value().props;
    const auto v = if97::evaluate_pT(if97::Equation::region2, P, T).value().props;
    const double dT = (l.g - v.g) / (l.s - v.s);
    T += dT;
    if (std::abs(dT) <= 4e-16 * T) break;
  }
  const auto l = if97::evaluate_pT(if97::Equation::region1, P, T).value().props;
  const auto v = if97::evaluate_pT(if97::Equation::region2, P, T).value().props;
  r.Ts = T;
  r.rho_l = l.rho;
  r.rho_v = v.rho;
  r.h_l = l.h;
  r.h_v = v.h;
  return r;
}

std::optional<Pair> table_pair(const tb::table& t, double P) {
  const If97Sat ref = if97_region4(P);
  const bool A = t.cand == tb::candidate::A;
  Pair pr = saturation_pair(t, P, ref.rho_l, A ? ref.u_l : ref.Ts, ref.rho_v, A ? ref.u_v : ref.Ts);
  if (!pr.ok) return std::nullopt;
  return pr;
}

const char* st_name(tb::status s) {
  return s == tb::status::in_table ? "in_table" : (s == tb::status::extended ? "extended" : "invalid");
}

void measure(const char* file, const char* label) {
  const tb::table t = tb::load(std::string(STDG_EOS_TABLE_DIR) + "/" + file);
  const bool A = t.cand == tb::candidate::A;
  STDG_CHECK(t.find("liquid") != nullptr && t.find("vapour") != nullptr);
  const If97Sat r4 = if97_region4(P_pressurizer), mx = if97_maxwell12(P_pressurizer);
  const auto pr = table_pair(t, P_pressurizer);
  STDG_CHECK(pr.has_value());
  if (!pr) return;
  const Thermo& l = pr->l;
  const Thermo& v = pr->v;
  const bool band_l = in_band(*t.find("liquid"), l.rho, A ? l.e : l.T);
  const bool band_v = in_band(*t.find("vapour"), v.rho, A ? v.e : v.T);
  std::printf("D35 pressurizer pair, table %s (%s), P = %.3f MPa, sha256 %s\n", label, file, P_pressurizer / 1e6,
              t.sha256.c_str());
  std::printf("  Newton: %d iterations, scaled residual %.2e; status liquid %s, vapour %s; in_transition_band liquid %d, vapour %d\n",
              pr->iterations, pr->residual, st_name(l.st), st_name(v.st), band_l ? 1 : 0, band_v ? 1 : 0);
  std::printf("  %-34s %12s %10s %10s %12s %12s\n", "", "T_sat [K]", "rho'", "rho''", "h' [kJ/kg]", "h'' [kJ/kg]");
  auto row = [](const char* n, double T, double rl, double rv, double hl, double hv) {
    std::printf("  %-34s %12.5f %10.4f %10.4f %12.3f %12.3f\n", n, T, rl, rv, hl / 1e3, hv / 1e3);
  };
  row("IF97 region 4 (+ regions 1/2)", r4.Ts, r4.rho_l, r4.rho_v, r4.h_l, r4.h_v);
  row("IF97 Maxwell line, regions 1/2", mx.Ts, mx.rho_l, mx.rho_v, mx.h_l, mx.h_v);
  row(label, l.T, l.rho, v.rho, l.h, v.h);
  const double dT4 = l.T - r4.Ts, dTm = l.T - mx.Ts;
  std::printf("  T_sat - T_s(region 4) = %+.2f mK (gate |.| <= %.0f mK, ADR 0035 §3); T_sat - Maxwell(1/2) = %+.2f mK\n",
              dT4 * 1e3, Tsat_gate * 1e3, dTm * 1e3);
  std::printf("  relative deviation from region 4 (+1/2): rho' %+.2e, rho'' %+.2e, h' %+.2e, h'' %+.2e\n",
              l.rho / r4.rho_l - 1, v.rho / r4.rho_v - 1, l.h / r4.h_l - 1, v.h / r4.h_v - 1);
  STDG_CHECK(l.st == tb::status::in_table);
  STDG_CHECK(v.st == tb::status::in_table);
  STDG_CHECK(std::abs(dT4) <= Tsat_gate);
  // pressure sweep, reported (ADR 0035 E5 states the pressurizer point; the sweep shows its context)
  std::printf("  sweep: P [MPa] | T_sat - T_s(region 4) [mK] | band l/v | status l/v\n");
  for (double Pm : {1.0, 5.0, 10.0, 14.0, 15.0, 15.513, 16.0, 16.53, 17.0, 18.0, 19.0, 20.0, 21.0}) {
    const auto q = table_pair(t, Pm * 1e6);
    if (!q) {
      std::printf("    %7.3f  no pair found\n", Pm);
      continue;
    }
    const bool bl = in_band(*t.find("liquid"), q->l.rho, A ? q->l.e : q->l.T);
    const bool bv = in_band(*t.find("vapour"), q->v.rho, A ? q->v.e : q->v.T);
    std::printf("    %7.3f  %+9.3f   %d/%d   %s/%s\n", Pm, (q->l.T - if97::Tsat(Pm * 1e6)) * 1e3, bl ? 1 : 0, bv ? 1 : 0,
                st_name(q->l.st), st_name(q->v.st));
  }
}

}  // namespace

STDG_TEST(pressurizer_saturation_pair_table_A) { measure("if97_surrogate_A.txt", "table A"); }
STDG_TEST(pressurizer_saturation_pair_table_B) { measure("if97_surrogate_B.txt", "table B"); }

int main() { return stdg::test::run_all(); }
