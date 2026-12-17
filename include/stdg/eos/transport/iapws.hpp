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
// state; it is evaluated pointwise from those (no stored data). It is templated on the
// scalar like the background terms (D32 §7, ADR 0032: lambda and its exact derivatives come
// from one place; taken over from PR #118), so a caller that carries the EOS outputs as dual
// numbers gets the exact derivative of lambda_2.
//
// The industrial zeta(T_R, rho) of Eq. (25) is piecewise in density (Eq. 26, five ranges).
// lambda_2 is evaluated on the range of the current density and differentiated on that
// range (the range is a frozen branch, like any piecewise formula). The pieces join only to
// the accuracy of the fit: the jumps of lambda and of its derivatives at the four range
// boundaries are measured in tests/eos/test_transport.cpp (zeta_range_boundary_jumps) and
// reported in docs/friction.md §7.1; no smoothing is added (ADR 0032 §7). The jumps are kept
// as IAPWS specifies them (D38, ADR 0038): ranges are half-open intervals, a boundary density
// belongs to the lower range, and the range index j used is returned next to lambda
// (enhancement_parts::range, conductivity_with_range).
//
// Templates: all functions accept any scalar X with exp/log/sqrt/pow/atan found by ADL or in
// std (double, std::complex<double> for complex-step checks, stdg::euler::dual). Branches
// (density range, clamps, Delta chi > 0, y >= 1.2e-7) are taken on the real part.

#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <type_traits>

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

// ---------------------------------------------------------------------------------------
// Critical enhancement (R15-11 Eqs. 18-25), templated.

namespace detail {
/// Real part of a scalar (real, std::complex, or a type with value() found by ADL).
template <class X>
[[nodiscard]] constexpr real re(const X& x) {
  if constexpr (std::is_arithmetic_v<X>) {
    return static_cast<real>(x);
  } else if constexpr (requires { x.real(); }) {
    return x.real();
  } else {
    return value(x);
  }
}
}  // namespace detail

/// Upper bounds of the density ranges j = 0..3 of Eq. (26), in rhobar = rho/rho*
/// (100, 250, 400, 600 kg/m^3 as printed; j = 4 above the last one).
inline constexpr std::array<real, 4> zeta_range_upper = {0.310559006, 0.776397516, 1.242236025, 1.863354037};

/// Density range j of Eq. (26) for rho [kg/m^3]: rhobar <= bound_j, as printed.
[[nodiscard]] inline int zeta_range(real rho) {
  const real d = rho / rho_star;
  int j = 0;
  while (j < 4 && d > zeta_range_upper[static_cast<std::size_t>(j)]) ++j;
  return j;
}

/// zeta(T_R, rho) = (d rhobar / d pbar)_T at T_R by Eq. (25) with the coefficients of range j
/// (Table 6), for any rho: 1 / sum_i A_ij rhobar^i.
template <class X>
[[nodiscard]] X zeta_reference_on_range(const X& rho, int j) {
  expects(j >= 0 && j <= 4, "zeta_reference_on_range: range 0..4");
  const X d = rho / rho_star;
  X s(0.0), p(1.0);
  for (int i = 0; i < 6; ++i) {
    s = s + p * detail::A[i][j];
    p = p * d;
  }
  return X(1.0) / s;
}

/// zeta(T_R, rho), industrial Eq. (25), Table 6, on the density range of rho (Eq. 26).
/// The range is a frozen branch: derivatives are those of the active piece.
template <class X>
[[nodiscard]] X zeta_reference(const X& rho) {
  return zeta_reference_on_range(rho, zeta_range(detail::re(rho)));
}

/// Thermodynamic inputs of the critical enhancement (SI), from the equation of state.
template <class X>
struct basic_thermo_inputs {
  X rho{};        ///< kg/m^3
  X T{};          ///< K
  X cp{};         ///< J/(kg K)
  X cv{};         ///< J/(kg K)
  X drho_dp_T{};  ///< (d rho/d p)_T [kg/(m^3 Pa)]
  X mu{};         ///< viscosity [Pa s] (industrial: R12-08 with mu_2 = 1)
};
using thermo_inputs = basic_thermo_inputs<real>;

/// Intermediate quantities of the critical enhancement (for verification, R15-11 Table 7-9).
template <class X>
struct basic_enhancement_parts {
  X xi{};       ///< correlation length [m]
  X Z{};        ///< Z(y), Eq. (19)
  X lambda2{};  ///< W/(m K)
  int range = 0;  ///< density range j of Eq. (26) of the piece of Eq. (25) that was used (ADR 0038 §2)
};
using enhancement_parts = basic_enhancement_parts<real>;

/// Critical enhancement lambda_2, R15-11 Eqs. (18)-(24), industrial zeta(T_R) by Eq. (25)
/// on density range `range` of Eq. (26) (-1: the range of in.rho, the release), and the
/// clamps of footnote 2 (zeta and c_p outside (0, 1e13] are set to 1e13, with zero
/// derivative). Any scalar X; the branches are taken on the real parts.
template <class X>
[[nodiscard]] basic_enhancement_parts<X> critical_enhancement(const basic_thermo_inputs<X>& in, int range = -1) {
  using std::atan;
  using std::exp;
  using std::pow;
  using detail::re;
  constexpr real Lambda = 177.8514, qD = 1.0 / 0.40e-9, nu = 0.630, gamma = 1.239, xi0 = 0.13e-9,
                 Gamma0 = 0.06, TR = 1.5, big = 1e13;
  basic_enhancement_parts<X> out{X(0.0), X(0.0), X(0.0), 0};
  const X Tr = in.T / T_star, Dr = in.rho / rho_star;
  X zeta = in.drho_dp_T * (p_star / rho_star);
  if (!(re(zeta) > 0) || re(zeta) > big) zeta = X(big);
  X cp = in.cp;
  if (!(re(cp) > 0) || re(cp) > big) cp = X(big);
  const int j = range < 0 ? zeta_range(re(in.rho)) : range;
  out.range = j;
  const X dchi = Dr * (zeta - zeta_reference_on_range(in.rho, j) * TR / Tr);
  if (!(re(dchi) > 0)) return out;  // Delta chi < 0 is set to zero (Sect. 2.7): xi = 0, Z = 0
  out.xi = xi0 * pow(dchi / Gamma0, nu / gamma);
  const X y = qD * out.xi;
  if (re(y) < 1.2e-7) return out;  // Eq. (21)
  const X kappa_inv = in.cv / cp;
  out.Z = 2.0 / (std::numbers::pi * y) *
          ((1.0 - kappa_inv) * atan(y) + kappa_inv * y - (1.0 - exp(-1.0 / (1.0 / y + y * y / (3.0 * Dr * Dr)))));
  out.lambda2 = Lambda * Dr * (cp / R_specific) * Tr / (in.mu / mu_star) * out.Z * lambda_star;
  return out;
}

/// Thermal conductivity [W/(m K)] = lambda_0 lambda_1 + lambda_2, R15-11 Eq. (15).
template <class X>
[[nodiscard]] X conductivity(const basic_thermo_inputs<X>& in) {
  return conductivity_background(in.rho, in.T) + critical_enhancement(in).lambda2;
}

/// lambda together with the density range j (Eq. 26) of the piece of Eq. (25) that was used
/// (ADR 0038 §2: solver failure reports and the M1/M2 gate reports state the range indices).
template <class X>
struct basic_conductivity_result {
  X lambda{};     ///< W/(m K)
  int range = 0;  ///< j = 0..4
};
using conductivity_result = basic_conductivity_result<real>;

template <class X>
[[nodiscard]] basic_conductivity_result<X> conductivity_with_range(const basic_thermo_inputs<X>& in) {
  const auto parts = critical_enhancement(in);
  return {conductivity_background(in.rho, in.T) + parts.lambda2, parts.range};
}

}  // namespace stdg::eos::transport::iapws
