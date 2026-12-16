// IAPWS-IF97 basic equations, region 4 and boundary B23. Owner: WP L2-R.
// Source: IAPWS R7-97(2012); equation and table numbers refer to that release.

#include <cmath>
#include <span>

#include "if97_coefficients.hpp"
#include "stdg/core.hpp"
#include "stdg/eos/if97/if97.hpp"

namespace stdg::eos::if97 {

namespace {

/// x^n for integer n (negative allowed) by binary powering.
double ipow(double x, int n) {
  if (n < 0) return 1.0 / ipow(x, -n);
  double r = 1.0;
  double b = x;
  auto k = static_cast<unsigned>(n);
  while (k != 0U) {
    if ((k & 1U) != 0U) r *= b;
    b *= b;
    k >>= 1U;
  }
  return r;
}

/// Falling factorial n (n-1) ... (n-k+1).
double falling(int n, int k) {
  double r = 1.0;
  for (int i = 0; i < k; ++i) r *= static_cast<double>(n - i);
  return r;
}

/// Adds sum_t n_t x^I_t y^J_t to P, where x and y are affine in the dimensionless
/// variables (pi, tau) with dx/dpi = sx, dy/dtau = 1. All derivatives up to order 3.
void add_terms(Partials& P, std::span<const coef::Term> terms, double x, double y, double sx) {
  for (const auto& t : terms) {
    for (int i = 0; i <= 3; ++i) {
      const double ci = falling(t.I, i);
      if (ci == 0.0) continue;
      const double xi = ci * ipow(x, t.I - i) * ipow(sx, i);
      for (int j = 0; i + j <= 3; ++j) {
        const double cj = falling(t.J, j);
        if (cj == 0.0) continue;
        P(i, j) += t.n * xi * cj * ipow(y, t.J - j);
      }
    }
  }
}

/// Adds sum n0 tau^J0 (no pi dependence).
void add_ideal_tau(Partials& P, std::span<const coef::IdealTerm> terms, double tau) {
  for (const auto& t : terms) {
    for (int j = 0; j <= 3; ++j) {
      const double cj = falling(t.J, j);
      if (cj == 0.0) continue;
      P(0, j) += t.n * cj * ipow(tau, t.J - j);
    }
  }
}

/// Adds c ln(x) as a function of the first variable.
void add_log(Partials& P, double c, double x) {
  P(0, 0) += c * std::log(x);
  P(1, 0) += c / x;
  P(2, 0) -= c / (x * x);
  P(3, 0) += 2.0 * c / (x * x * x);
}

}  // namespace

std::string_view to_string(Equation e) {
  switch (e) {
    case Equation::region1: return "region1";
    case Equation::region2: return "region2";
    case Equation::region3: return "region3";
    case Equation::region5: return "region5";
    case Equation::region2_meta: return "region2_meta";
  }
  return "?";
}

std::string_view to_string(Validity v) {
  switch (v) {
    case Validity::stable: return "stable";
    case Validity::metastable: return "metastable";
    case Validity::extrapolated: return "extrapolated";
    case Validity::unstable: return "unstable";
  }
  return "?";
}

std::string_view to_string(Error e) {
  switch (e) {
    case Error::invalid_input: return "invalid_input";
    case Error::non_finite: return "non_finite";
    case Error::no_solution: return "no_solution";
    case Error::no_convergence: return "no_convergence";
    case Error::out_of_domain: return "out_of_domain";
  }
  return "?";
}

Partials dimensionless(Equation eq, double pi, double tau) {
  Partials P;
  switch (eq) {
    case Equation::region1:  // Eq. (7), Table 2
      add_terms(P, coef::r1, 7.1 - pi, tau - 1.222, -1.0);
      break;
    case Equation::region2:  // Eqs. (15)-(17), Tables 10, 11
      add_log(P, 1.0, pi);
      add_ideal_tau(P, coef::r2_ideal, tau);
      add_terms(P, coef::r2_res, pi, tau - 0.5, 1.0);
      break;
    case Equation::region2_meta: {  // Eqs. (18)-(20), Tables 10 (modified), 16
      auto ideal = coef::r2_ideal;
      ideal[0].n = coef::r2m_n01;
      ideal[1].n = coef::r2m_n02;
      add_log(P, 1.0, pi);
      add_ideal_tau(P, ideal, tau);
      add_terms(P, coef::r2m_res, pi, tau - 0.5, 1.0);
      break;
    }
    case Equation::region3:  // Eq. (28), Table 30; pi plays the role of delta
      add_log(P, coef::r3_n1, pi);
      add_terms(P, coef::r3, pi, tau, 1.0);
      break;
    case Equation::region5:  // Eqs. (32)-(34), Tables 37, 38
      add_log(P, 1.0, pi);
      add_ideal_tau(P, coef::r5_ideal, tau);
      add_terms(P, coef::r5_res, pi, tau, 1.0);
      break;
  }
  return P;
}

namespace {
GibbsState gibbs_scaled(Equation eq, double p, double T, double pstar, double Tstar) {
  GibbsState gs;
  gs.p = p;
  gs.T = T;
  gs.g = dimensional_partials(dimensionless(eq, p / pstar, Tstar / T), R, T, pstar, Tstar);
  return gs;
}
}  // namespace

GibbsState region1_gibbs(double p, double T) {
  return gibbs_scaled(Equation::region1, p, T, coef::r1_pstar, coef::r1_Tstar);
}
GibbsState region2_gibbs(double p, double T) {
  return gibbs_scaled(Equation::region2, p, T, coef::r2_pstar, coef::r2_Tstar);
}
GibbsState region2_meta_gibbs(double p, double T) {
  return gibbs_scaled(Equation::region2_meta, p, T, coef::r2_pstar, coef::r2_Tstar);
}
GibbsState region5_gibbs(double p, double T) {
  return gibbs_scaled(Equation::region5, p, T, coef::r5_pstar, coef::r5_Tstar);
}

HelmholtzState region3_helmholtz(double rho, double T) {
  HelmholtzState hs;
  hs.rho = rho;
  hs.T = T;
  hs.f = dimensional_partials(
      dimensionless(Equation::region3, rho / coef::r3_rhostar, coef::r3_Tstar / T), R, T,
      coef::r3_rhostar, coef::r3_Tstar);
  return hs;
}

GibbsState gibbs(Equation eq, double p, double T) {
  switch (eq) {
    case Equation::region1: return region1_gibbs(p, T);
    case Equation::region2: return region2_gibbs(p, T);
    case Equation::region2_meta: return region2_meta_gibbs(p, T);
    case Equation::region5: return region5_gibbs(p, T);
    case Equation::region3: break;
  }
  expects(false, "if97::gibbs: region 3 has no Gibbs basic equation");
  return {};
}

// ---------------------------------------------------------------- region 4
// Eq. (29): beta^2 theta^2 + n1 beta^2 theta + n2 beta^2 + n3 beta theta^2 + n4 beta theta
//           + n5 beta + n6 theta^2 + n7 theta + n8 = 0,
// beta = (p_s/1 MPa)^(1/4), theta = T/1 K + n9 / (T/1 K - n10).

double psat(double T) {
  const auto& n = coef::r4;
  const double th = T + n[8] / (T - n[9]);
  const double A = th * th + n[0] * th + n[1];
  const double B = n[2] * th * th + n[3] * th + n[4];
  const double C = n[5] * th * th + n[6] * th + n[7];
  const double x = 2.0 * C / (-B + std::sqrt(B * B - 4.0 * A * C));  // Eq. (30)
  const double x2 = x * x;
  return x2 * x2 * 1.0e6;
}

double Tsat(double p) {
  const auto& n = coef::r4;
  const double beta = std::sqrt(std::sqrt(p * 1.0e-6));
  const double E = beta * beta + n[2] * beta + n[5];
  const double F = n[0] * beta * beta + n[3] * beta + n[6];
  const double G = n[1] * beta * beta + n[4] * beta + n[7];
  const double D = 2.0 * G / (-F - std::sqrt(F * F - 4.0 * E * G));
  return 0.5 * (n[9] + D - std::sqrt((n[9] + D) * (n[9] + D) - 4.0 * (n[8] + n[9] * D)));  // Eq. (31)
}

double dpsat_dT(double T) {
  const auto& n = coef::r4;
  const double th = T + n[8] / (T - n[9]);
  const double dth = 1.0 - n[8] / ((T - n[9]) * (T - n[9]));
  const double beta = std::sqrt(std::sqrt(psat(T) * 1.0e-6));
  const double A = th * th + n[0] * th + n[1];
  const double B = n[2] * th * th + n[3] * th + n[4];
  const double dA = 2.0 * th + n[0];
  const double dB = 2.0 * n[2] * th + n[3];
  const double dC = 2.0 * n[5] * th + n[6];
  const double Fb = 2.0 * A * beta + B;
  const double Fth = dA * beta * beta + dB * beta + dC;
  const double dbeta_dT = -Fth / Fb * dth;
  return 4.0 * beta * beta * beta * dbeta_dT * 1.0e6;
}

// ---------------------------------------------------------------- B23, Eqs. (5), (6)
double p_b23(double T) {
  const auto& n = coef::b23;
  return (n[0] + n[1] * T + n[2] * T * T) * 1.0e6;
}

double T_b23(double p) {
  const auto& n = coef::b23;
  return n[3] + std::sqrt((p * 1.0e-6 - n[4]) / n[2]);
}

}  // namespace stdg::eos::if97
