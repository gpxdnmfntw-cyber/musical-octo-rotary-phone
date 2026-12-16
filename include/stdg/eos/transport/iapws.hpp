#pragma once
// Reference transport properties of ordinary water: the IAPWS correlating equations, as
// published, for verification and for fitting the Chebyshev surrogates (surrogate.hpp).
// Owner: WP-FRIC (issue #85); shared with WP-HS (#96): one place for transport properties.
//
// Viscosity: IAPWS R12-08, "Release on the IAPWS Formulation 2008 for the Viscosity of
// Ordinary Water Substance" (Berlin, September 2008), Eqs. (10)-(12), Tables 1-2, with the
// critical enhancement mu_2 = 1 as the release recommends for industrial use (Sect. 3; the
// enhancement exceeds 2 % only for 645.91 K < T < 650.77 K and 245.8 < rho < 405.3 kg/m^3,
// Eq. (13)). Verification: Table 4 of the release (tests/eos/test_transport.cpp).
//
// Thermal conductivity: IAPWS R15-11, "Release on the IAPWS Formulation 2011 for the Thermal
// Conductivity of Ordinary Water Substance" (Plzen, September 2011), Eqs. (15)-(24), Tables
// 1-3, with the industrial evaluation of zeta(T_R, rho) by Eq. (25), Table 6, and the IF97
// clamps of footnote 2 (Sect. 3.1, 3.4). Verification: Tables 4 and 7-9 of the release.
//
// Both releases were read (PDFs from iapws.org); the coefficients were typed from them.
//
// The background terms mu_0 mu_1 and lambda_0 lambda_1 are functions of (T, rho) only and
// are written in log form, ln(mu) = ln(mu_0(x)) + rhobar * P(x - 1, rhobar - 1) with
// x = T*/T: P is a polynomial (degree 5 x 6 for mu, 4 x 5 for lambda), so the log is a
// polynomial of degree 7 (mu) or 6 (lambda) in rhobar and smooth in x. surrogate.hpp
// stores exactly these functions as Chebyshev series (PLAN.md D15).
//
// The critical enhancement lambda_2 needs c_p, c_v and (d rho/d p)_T from the equation of
// state; it is evaluated pointwise from those (no stored data) and is real-valued only.
//
// Templates: the background functions accept any scalar X with exp/log/sqrt found by ADL
// or in std (double, std::complex<double> for complex-step checks, stdg::euler::dual).

#include <array>
#include <cmath>
#include <numbers>

#include "stdg/core.hpp"

namespace stdg::eos::transport::iapws {

inline constexpr real T_star = 647.096;        ///< K (both releases, Eq. 1)
inline constexpr real rho_star = 322.0;        ///< kg/m^3
inline constexpr real p_star = 22.064e6;       ///< Pa
inline constexpr real mu_star = 1.0e-6;        ///< Pa s
inline constexpr real lambda_star = 1.0e-3;    ///< W/(m K)
inline constexpr real R_specific = 461.51805;  ///< J/(kg K), R15-11 Eq. (6)

namespace detail {
struct term {
  int i, j;
  real h;
};
// R12-08 Table 1.
inline constexpr std::array<real, 4> H0 = {1.67752, 2.20462, 0.6366564, -0.241605};
// R12-08 Table 2 (omitted coefficients are zero).
inline constexpr std::array<term, 21> H1 = {{
    {0, 0, 5.20094e-1},  {1, 0, 8.50895e-2},  {2, 0, -1.08374},    {3, 0, -2.89555e-1},
    {0, 1, 2.22531e-1},  {1, 1, 9.99115e-1},  {2, 1, 1.88797},     {3, 1, 1.26613},
    {5, 1, 1.20573e-1},  {0, 2, -2.81378e-1}, {1, 2, -9.06851e-1}, {2, 2, -7.72479e-1},
    {3, 2, -4.89837e-1}, {4, 2, -2.57040e-1}, {0, 3, 1.61913e-1},  {1, 3, 2.57399e-1},
    {0, 4, -3.25372e-2}, {3, 4, 6.98452e-2},  {4, 5, 8.72102e-3},  {3, 6, -4.35673e-3},
    {5, 6, -5.93264e-4}}};
// R15-11 Table 1.
inline constexpr std::array<real, 5> L0 = {2.443221e-3, 1.323095e-2, 6.770357e-3, -3.454586e-3,
                                           4.096266e-4};
// R15-11 Table 2, L[i][j].
inline constexpr real L1[5][6] = {
    {1.60397357, -0.646013523, 0.111443906, 0.102997357, -0.0504123634, 0.00609859258},
    {2.33771842, -2.78843778, 1.53616167, -0.463045512, 0.0832827019, -0.00719201245},
    {2.19650529, -4.54580785, 3.55777244, -1.40944978, 0.275418278, -0.0205938816},
    {-1.21051378, 1.60812989, -0.621178141, 0.0716373224, 0.0, 0.0},
    {-2.7203370, 4.57586331, -3.18369245, 1.1168348, -0.19268305, 0.012913842}};
// R15-11 Table 6, A[i][j] (j = density range of Eq. 26).
inline constexpr real A[6][5] = {
    {6.53786807199516, 6.52717759281799, 5.35500529896124, 1.55225959906681, 1.11999926419994},
    {-5.61149954923348, -6.30816983387575, -3.96415689925446, 0.464621290821181,
     0.595748562571649},
    {3.39624167361325, 8.08379285492595, 8.91990208918795, 8.93237374861479, 9.88952565078920},
    {-2.27492629730878, -9.82240510197603, -12.0338729505790, -11.0321960061126,
     -10.3255051147040},
    {10.2631854662709, 12.1358413791395, 9.19494865194302, 6.16780999933360, 4.66861294457414},
    {1.97815050331519, -5.54349664571295, -2.16866274479712, -0.965458722086812,
     -0.503243546373828}};
}  // namespace detail

// ---------------------------------------------------------------------------------------
// Viscosity (R12-08), in the variables x = T*/T and y = rho/rho*.

/// ln(mu_0) with mu_0 of Eq. (11) (dimensionless, units of mu*), as a function of x = T*/T.
template <class X>
[[nodiscard]] X ln_mu0(const X& x) {
  using std::log;
  // sum_i H_i / Tbar^i = sum_i H_i x^i
  X den(0.0), p(1.0);
  for (const real h : detail::H0) {
    den = den + p * h;
    p = p * x;
  }
  return std::log(100.0) - 0.5 * log(x) - log(den);
}

/// ln(mu_1) of Eq. (12): y * sum_ij H_ij (x - 1)^i (y - 1)^j.
template <class X>
[[nodiscard]] X ln_mu1(const X& x, const X& y) {
  const X a = x - 1.0, b = y - 1.0;
  std::array<X, 6> ap{};
  std::array<X, 7> bp{};
  ap[0] = X(1.0);
  bp[0] = X(1.0);
  for (std::size_t i = 1; i < ap.size(); ++i) ap[i] = ap[i - 1] * a;
  for (std::size_t j = 1; j < bp.size(); ++j) bp[j] = bp[j - 1] * b;
  X s(0.0);
  for (const auto& t : detail::H1)
    s = s + ap[static_cast<std::size_t>(t.i)] * bp[static_cast<std::size_t>(t.j)] * t.h;
  return y * s;
}

/// ln(mu / mu*) with mu_2 = 1, in (x, y) = (T*/T, rho/rho*).
template <class X>
[[nodiscard]] X ln_viscosity_reduced(const X& x, const X& y) {
  return ln_mu0(x) + ln_mu1(x, y);
}

/// Dynamic viscosity mu(rho, T) [Pa s], R12-08 Eq. (10) with mu_2 = 1.
template <class X>
[[nodiscard]] X viscosity(const X& rho, const X& T) {
  using std::exp;
  return exp(ln_viscosity_reduced(X(T_star) / T, rho / rho_star)) * mu_star;
}

// ---------------------------------------------------------------------------------------
// Thermal conductivity (R15-11).

/// ln(lambda_0) of Eq. (16) (units of lambda*), x = T*/T.
template <class X>
[[nodiscard]] X ln_lambda0(const X& x) {
  using std::log;
  X den(0.0), p(1.0);
  for (const real l : detail::L0) {
    den = den + p * l;
    p = p * x;
  }
  return -0.5 * log(x) - log(den);
}

/// ln(lambda_1) of Eq. (17): y * sum_ij L_ij (x - 1)^i (y - 1)^j.
template <class X>
[[nodiscard]] X ln_lambda1(const X& x, const X& y) {
  const X a = x - 1.0, b = y - 1.0;
  X s(0.0), ai(1.0);
  for (int i = 0; i < 5; ++i) {
    X bj(1.0), row(0.0);
    for (int j = 0; j < 6; ++j) {
      row = row + bj * detail::L1[i][j];
      bj = bj * b;
    }
    s = s + ai * row;
    ai = ai * a;
  }
  return y * s;
}

/// ln(lambda_0 lambda_1 / lambda*) in (x, y) = (T*/T, rho/rho*).
template <class X>
[[nodiscard]] X ln_conductivity_background_reduced(const X& x, const X& y) {
  return ln_lambda0(x) + ln_lambda1(x, y);
}

/// Background conductivity lambda_0 lambda_1 [W/(m K)] (no critical enhancement).
template <class X>
[[nodiscard]] X conductivity_background(const X& rho, const X& T) {
  using std::exp;
  return exp(ln_conductivity_background_reduced(X(T_star) / T, rho / rho_star)) * lambda_star;
}

/// zeta(T_R, rho) = (d rhobar / d pbar)_T at T_R, industrial Eq. (25), Table 6. The density
/// range of Eq. (26) is a branch of the release (the ranges join only to the accuracy of the
/// fit); it is differentiated on the active branch by callers that need derivatives.
[[nodiscard]] inline real zeta_reference(real rho) {
  const real d = rho / rho_star;
  const int j = d <= 0.310559006 ? 0 : d <= 0.776397516 ? 1 : d <= 1.242236025 ? 2 : d <= 1.863354037 ? 3 : 4;
  real s = 0, p = 1;
  for (int i = 0; i < 6; ++i) {
    s += p * detail::A[i][j];
    p *= d;
  }
  return 1.0 / s;
}

/// Thermodynamic inputs of the critical enhancement (SI), from the equation of state.
struct thermo_inputs {
  real rho = 0;        ///< kg/m^3
  real T = 0;          ///< K
  real cp = 0;         ///< J/(kg K)
  real cv = 0;         ///< J/(kg K)
  real drho_dp_T = 0;  ///< (d rho/d p)_T [kg/(m^3 Pa)]
  real mu = 0;         ///< viscosity [Pa s] (industrial: R12-08 with mu_2 = 1)
};

/// Intermediate quantities of the critical enhancement (for verification, R15-11 Table 7-9).
struct enhancement_parts {
  real xi = 0;       ///< correlation length [m]
  real Z = 0;        ///< Z(y), Eq. (19)
  real lambda2 = 0;  ///< W/(m K)
};

/// Critical enhancement lambda_2, R15-11 Eqs. (18)-(24), industrial zeta(T_R) by Eq. (25)
/// and the clamps of footnote 2 (zeta and c_p outside (0, 1e13] are set to 1e13).
[[nodiscard]] inline enhancement_parts critical_enhancement(const thermo_inputs& in) {
  constexpr real Lambda = 177.8514, qD = 1.0 / 0.40e-9, nu = 0.630, gamma = 1.239, xi0 = 0.13e-9,
                 Gamma0 = 0.06, TR = 1.5, big = 1e13;
  enhancement_parts out;
  const real Tr = in.T / T_star, Dr = in.rho / rho_star;
  real zeta = in.drho_dp_T * (p_star / rho_star);
  if (!(zeta > 0) || zeta > big) zeta = big;
  real cp = in.cp;
  if (!(cp > 0) || cp > big) cp = big;
  const real dchi = Dr * (zeta - zeta_reference(in.rho) * TR / Tr);
  if (!(dchi > 0)) return out;  // Delta chi < 0 is set to zero (Sect. 2.7): xi = 0, Z = 0
  out.xi = xi0 * std::pow(dchi / Gamma0, nu / gamma);
  const real y = qD * out.xi;
  if (y < 1.2e-7) return out;  // Eq. (21)
  const real kappa_inv = in.cv / cp;
  out.Z = 2.0 / (std::numbers::pi * y) *
          ((1.0 - kappa_inv) * std::atan(y) + kappa_inv * y -
           (1.0 - std::exp(-1.0 / (1.0 / y + y * y / (3.0 * Dr * Dr)))));
  out.lambda2 = Lambda * Dr * (cp / R_specific) * Tr / (in.mu / mu_star) * out.Z * lambda_star;
  return out;
}

/// Thermal conductivity [W/(m K)] = lambda_0 lambda_1 + lambda_2, R15-11 Eq. (15).
[[nodiscard]] inline real conductivity(const thermo_inputs& in) {
  return conductivity_background(in.rho, in.T) + critical_enhancement(in).lambda2;
}

}  // namespace stdg::eos::transport::iapws
