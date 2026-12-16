#pragma once
// Transport properties of water for the wall heat-transfer closures. Owner: WP-HS (#96).
//
// Viscosity: IAPWS R12-08, Release on the IAPWS Formulation 2008 for the Viscosity of
// Ordinary Water Substance (September 2008), Eqs. (10)-(12), Tables 1-2, with mu_2 = 1 as
// recommended for industrial use (Sect. 3; the critical enhancement exceeds 2 % only for
// 645.91 K < T < 650.77 K, 245.8 < rho < 405.3 kg/m^3, Eq. (13)).
// Thermal conductivity: IAPWS R15-11, Release on the IAPWS Formulation 2011 for the Thermal
// Conductivity of Ordinary Water Substance (September 2011), Eqs. (15)-(23), Tables 1-3,
// with the industrial evaluation of zeta(T_R) by Eq. (25), Table 6 (Sect. 3.1). The critical
// enhancement lambda_2 is kept: it is 0.8-1.4 % of lambda for PWR primary liquid
// (15.5 MPa, 560-590 K), comparable to the 1 % target.
// Both releases were read from iapws.org; coefficients typed from the PDFs; the
// verification tables of both releases are reproduced in tests/heat/test_heat_closures.cpp.
//
// Thermodynamic inputs (cp, cv, (d rho/d p)_T) come from the EOS (surrogate A runtime in
// production); all functions are templated on the scalar type for exact derivatives.

#include <array>
#include <cmath>
#include <numbers>

#include "stdg/heat/scalar.hpp"

namespace stdg::heat::water {

inline constexpr real T_star = 647.096;      // K
inline constexpr real rho_star = 322.0;      // kg/m^3
inline constexpr real p_star = 22.064e6;     // Pa
inline constexpr real R_specific = 461.51805;  // J/(kg K)

/// Dilute-gas viscosity factor mu_0 (Eq. 11), dimensionless (units of 1e-6 Pa s).
template <class S>
[[nodiscard]] S mu0(const S& Tr) {
  constexpr std::array<real, 4> H = {1.67752, 2.20462, 0.6366564, -0.241605};
  S den(0.0), p(1.0);
  for (const real h : H) {
    den = den + h / p;  // H_i / Tr^i
    p = p * Tr;
  }
  return s_sqrt(Tr) * 100.0 / den;
}

/// Finite-density factor mu_1 (Eq. 12).
template <class S>
[[nodiscard]] S mu1(const S& Tr, const S& Dr) {
  struct term { int i, j; real h; };
  constexpr std::array<term, 21> H = {{
      {0, 0, 5.20094e-1}, {1, 0, 8.50895e-2}, {2, 0, -1.08374}, {3, 0, -2.89555e-1},
      {0, 1, 2.22531e-1}, {1, 1, 9.99115e-1}, {2, 1, 1.88797}, {3, 1, 1.26613},
      {5, 1, 1.20573e-1}, {0, 2, -2.81378e-1}, {1, 2, -9.06851e-1}, {2, 2, -7.72479e-1},
      {3, 2, -4.89837e-1}, {4, 2, -2.57040e-1}, {0, 3, 1.61913e-1}, {1, 3, 2.57399e-1},
      {0, 4, -3.25372e-2}, {3, 4, 6.98452e-2}, {4, 5, 8.72102e-3}, {3, 6, -4.35673e-3},
      {5, 6, -5.93264e-4}}};
  const S a = S(1.0) / Tr - 1.0, b = Dr - 1.0;
  std::array<S, 6> ap{};
  std::array<S, 7> bp{};
  ap[0] = S(1.0);
  bp[0] = S(1.0);
  for (std::size_t i = 1; i < ap.size(); ++i) ap[i] = ap[i - 1] * a;
  for (std::size_t j = 1; j < bp.size(); ++j) bp[j] = bp[j - 1] * b;
  S sum(0.0);
  for (const term& t : H)
    sum = sum + ap[static_cast<std::size_t>(t.i)] * bp[static_cast<std::size_t>(t.j)] * t.h;
  return s_exp(Dr * sum);
}

/// Dynamic viscosity (Pa s), mu_2 = 1.
template <class S>
[[nodiscard]] S viscosity(const S& rho, const S& T) {
  const S Tr = T / T_star, Dr = rho / rho_star;
  return mu0(Tr) * mu1(Tr, Dr) * 1e-6;
}

/// lambda_0 (Eq. 16), dimensionless (units of 1e-3 W/(m K)).
template <class S>
[[nodiscard]] S lambda0(const S& Tr) {
  constexpr std::array<real, 5> L = {2.443221e-3, 1.323095e-2, 6.770357e-3, -3.454586e-3,
                                     4.096266e-4};
  S den(0.0), p(1.0);
  for (const real l : L) {
    den = den + l / p;
    p = p * Tr;
  }
  return s_sqrt(Tr) / den;
}

/// lambda_1 (Eq. 17).
template <class S>
[[nodiscard]] S lambda1(const S& Tr, const S& Dr) {
  constexpr real L[5][6] = {
      {1.60397357, -0.646013523, 0.111443906, 0.102997357, -0.0504123634, 0.00609859258},
      {2.33771842, -2.78843778, 1.53616167, -0.463045512, 0.0832827019, -0.00719201245},
      {2.19650529, -4.54580785, 3.55777244, -1.40944978, 0.275418278, -0.0205938816},
      {-1.21051378, 1.60812989, -0.621178141, 0.0716373224, 0.0, 0.0},
      {-2.7203370, 4.57586331, -3.18369245, 1.1168348, -0.19268305, 0.012913842}};
  const S a = S(1.0) / Tr - 1.0, b = Dr - 1.0;
  S sum(0.0), ai(1.0);
  for (int i = 0; i < 5; ++i) {
    S bj(1.0), row(0.0);
    for (int j = 0; j < 6; ++j) {
      row = row + bj * L[i][j];
      bj = bj * b;
    }
    sum = sum + ai * row;
    ai = ai * a;
  }
  return s_exp(Dr * sum);
}

/// zeta(T_R, rho) of the industrial formulation (Eq. 25, Table 6), dimensionless.
/// The density-range selection is a frozen branch (the ranges join continuously only to the
/// accuracy of the fit; PWR liquid lies in the last range, rho/rho* > 1.863).
template <class S>
[[nodiscard]] S zeta_reference(const S& Dr) {
  constexpr real A[6][5] = {
      {6.53786807199516, 6.52717759281799, 5.35500529896124, 1.55225959906681, 1.11999926419994},
      {-5.61149954923348, -6.30816983387575, -3.96415689925446, 0.464621290821181,
       0.595748562571649},
      {3.39624167361325, 8.08379285492595, 8.91990208918795, 8.93237374861479, 9.88952565078920},
      {-2.27492629730878, -9.82240510197603, -12.0338729505790, -11.0321960061126,
       -10.3255051147040},
      {10.2631854662709, 12.1358413791395, 9.19494865194302, 6.16780999933360, 4.66861294457414},
      {1.97815050331519, -5.54349664571295, -2.16866274479712, -0.965458722086812,
       -0.503243546373828}};
  const real d = value(Dr);
  const int j = d <= 0.310559006 ? 0 : d <= 0.776397516 ? 1 : d <= 1.242236025 ? 2
              : d <= 1.863354037 ? 3 : 4;
  S sum(0.0), p(1.0);
  for (int i = 0; i < 6; ++i) {
    sum = sum + p * A[i][j];
    p = p * Dr;
  }
  return S(1.0) / sum;
}

/// Thermodynamic inputs of the conductivity (SI).
template <class S>
struct ThermoInputs {
  S rho, T, cp, cv, drho_dp_T;  ///< kg/m^3, K, J/(kg K), J/(kg K), kg/(m^3 Pa)
};

/// Thermal conductivity (W/(m K)) with the critical enhancement lambda_2 (Eqs. 18-23);
/// mu is the viscosity from `viscosity` (industrial mu_2 = 1, Sect. 3.1).
template <class S>
[[nodiscard]] S conductivity(const ThermoInputs<S>& in) {
  const S Tr = in.T / T_star, Dr = in.rho / rho_star;
  const S lam01 = lambda0(Tr) * lambda1(Tr, Dr);
  // critical enhancement
  const S zeta = in.drho_dp_T * (p_star / rho_star);
  const S dchi = Dr * (zeta - zeta_reference(Dr) * 1.5 / Tr);
  S lam2(0.0);
  if (value(dchi) > 0) {
    constexpr real nu = 0.630, gamma = 1.239, xi0 = 0.13, Gamma0 = 0.06, qD_inv = 0.40;
    const S xi = s_pow(dchi / Gamma0, nu / gamma) * xi0;  // nm
    const S y = xi / qD_inv;
    if (value(y) >= 1.2e-7) {
      const S kinv = in.cv / in.cp;
      const S Z = (((S(1.0) - kinv) * s_atan(y) + kinv * y) -
                   (S(1.0) - s_exp(S(-1.0) / (S(1.0) / y + y * y / (Dr * Dr * 3.0))))) *
                  (2.0 / std::numbers::pi) / y;
      const S mubar = viscosity(in.rho, in.T) * 1e6;
      lam2 = Dr * (in.cp / R_specific) * Tr / mubar * Z * 177.8514;
    }
  }
  return (lam01 + lam2) * 1e-3;
}

}  // namespace stdg::heat::water
