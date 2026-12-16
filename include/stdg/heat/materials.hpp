#pragma once
// Built-in solid materials with provenance. Owner: WP-HS (issue #96).
//
// Every correlation below was read in the cited source (see `Provenance::verified`); the
// coefficients are typed from that reading. Densities are constant (no thermal expansion:
// the radial mesh is fixed, T5 Remark 1.2 / docs/heat.md "Decisions"). Material data are
// physical facts; the sources are US-government reports (public domain), IAEA documents
// (publication permitted with attribution) and, for alloy 690, four fit coefficients
// derived by this project from a manufacturer datasheet (D30 §1.4; the tabulated values are
// not committed). The density of each material is its value at the temperature at which the
// geometry is specified (D32 §6), so the mass per unit length is that of the drawing.

#include <cmath>

#include "stdg/heat/material.hpp"

namespace stdg::heat::materials {

/// Constant properties (tests, user input).
inline Material constant(real k, real rhocp, real T_lo = 200.0, real T_hi = 4000.0) {
  return Material::from_series("constant", T_lo, T_hi, {k}, {rhocp},
                               {"user constant", "-", "exact"});
}

/// Uranium dioxide, fraction `td` of theoretical density (default 0.95).
/// k: Fink (2000) recommended equation for 95% dense UO2,
///   k95 = 100/(7.5408 + 17.692 t + 3.6142 t^2) + 6400/t^(5/2) exp(-16.35/t), t = T/1000 K,
///   other densities by the porosity relation of Brandt and Neuer quoted there,
///   k = k0 (1 - alpha p), alpha = 2.6 - 0.5 t, p = 1 - td (k0 from k95 at p = 0.05).
/// c_p: Fink (2000), solid 298.15 K < T < 3120 K, J/(mol K):
///   C1 theta^2 e^(theta/T) / (T^2 (e^(theta/T) - 1)^2) + 2 C2 T + C3 Ea e^(-Ea/T) / T^2,
///   C1 = 81.613, theta = 548.68, C2 = 2.285e-3, C3 = 2.360e7, Ea = 18531.7;
///   molar mass 0.27003 kg/mol and theoretical density 10963 kg/m^3 at 273 K (Fink & Petri,
///   ANL/RE-97/2).
inline Material uo2(real td = 0.95) {
  expects(td > 0.8 && td <= 1.0, "materials::uo2: density fraction in (0.8, 1]");
  auto k = [td](real T) {
    const real t = T / 1000.0;
    const real k95 = 100.0 / (7.5408 + 17.692 * t + 3.6142 * t * t) +
                     6400.0 / std::pow(t, 2.5) * std::exp(-16.35 / t);
    const real a = 2.6 - 0.5 * t;
    return k95 * (1.0 - a * (1.0 - td)) / (1.0 - a * 0.05);
  };
  auto rc = [td](real T) {
    constexpr real C1 = 81.613, th = 548.68, C2 = 2.285e-3, C3 = 2.360e7, Ea = 18531.7;
    const real e = std::exp(th / T);
    const real cp_mol = C1 * th * th * e / (T * T * (e - 1.0) * (e - 1.0)) + 2.0 * C2 * T +
                        C3 * Ea * std::exp(-Ea / T) / (T * T);
    return td * 10963.0 * cp_mol / 0.27003;
  };
  return Material(
      "UO2", 298.15, 3120.0, k, rc,
      {"J.K. Fink, Thermophysical properties of uranium dioxide, J. Nucl. Mater. 279 (2000) 1-18, "
       "doi:10.1016/S0022-3115(99)00273-1; J.K. Fink, M.C. Petri, ANL/RE-97/2 (1997)",
       "Equations and constants read in IAEA-TECDOC-1496 (2006), sect. 6.1.1 (reproducing Fink "
       "2000 / ANL/RE-97/2); density 10.963 Mg/m^3 at 273 K and M = 270.03 g/mol read in "
       "ANL/RE-97/2 (OSTI 464186). Bibliographic data of Fink (2000) checked against Crossref.",
       "Unirradiated, stoichiometric; no burnup or Gd effects; range 298.15-3120 K"});
}

/// Zircaloy (IAEA-TECDOC-1496 sect. 6.2.1): k = 12.767 - 5.4348e-4 T + 8.9818e-6 T^2
/// (300-1800 K); alpha-phase c_p = 255.66 + 0.1024 T J/(kg K) (273-1100 K); room-temperature
/// density 6501 kg/m^3. Range 300-1100 K (alpha phase); the alpha/beta transition peak is not
/// represented (LOCA work, later).
inline Material zircaloy() {
  return Material(
      "Zircaloy", 300.0, 1100.0,
      [](real T) { return 12.767 - 5.4348e-4 * T + 8.9818e-6 * T * T; },
      [](real T) { return 6501.0 * (255.66 + 0.1024 * T); },
      {"IAEA-TECDOC-1496, Thermophysical properties database of materials for light water "
       "reactors and heavy water reactors, IAEA, Vienna (2006), sect. 6.2.1.1, 6.2.1.4",
       "read in the IAEA PDF (te_1496_web.pdf); Table 1 of 6.2.1.4 reproduced (600 K: 15.67)",
       "alpha phase only; constant density; the c_p is stated in TECDOC for Zircaloy-2 (no "
       "measurements for Zircaloy-4), used here for PWR cladding"});
}

/// Stainless steel type 304/304L (Kim 1975, solid region): k = 8.116 + 0.01618 T W/(m K)
/// (converted from W/(cm K)), c_p = (0.1122 + 3.222e-5 T) cal/(g K), density 7894 kg/m^3
/// at 300 K (Table 7). 1 cal = 4.184 J (thermochemical calorie; the report does not state
/// which calorie, the difference to the IT calorie is 6e-4 relative).
inline Material ss304() {
  return Material(
      "SS304", 300.0, 1700.0, [](real T) { return 8.116 + 0.01618 * T; },
      [](real T) { return 7894.0 * 4184.0 * (0.1122 + 3.222e-5 * T); },
      {"C.S. Kim, Thermophysical properties of stainless steels, ANL-75-55, Argonne National "
       "Laboratory (1975), OSTI 4152287",
       "read in the OSTI scan: Eqs. (5), (28), Table 7, Table 10 (300 K: 0.1297 W/(cm K))",
       "solid region; constant density"});
}

/// Stainless steel type 316/316L (Kim 1975): k = 9.248 + 0.01571 T, c_p = (0.1097 +
/// 3.174e-5 T) cal/(g K), density 7954 kg/m^3 at 300 K.
inline Material ss316() {
  return Material(
      "SS316", 300.0, 1700.0, [](real T) { return 9.248 + 0.01571 * T; },
      [](real T) { return 7954.0 * 4184.0 * (0.1097 + 3.174e-5 * T); },
      {"C.S. Kim, Thermophysical properties of stainless steels, ANL-75-55 (1975), OSTI 4152287",
       "read in the OSTI scan: Eqs. (7), (30), Table 7, Table 10 (300 K: 0.1396 W/(cm K))",
       "solid region; constant density; Kim's 316 conductivity data end at 1200 K, so 1200-1700 K "
       "is a linear extrapolation"});
}

/// Alloy 690 (INCONEL alloy 690, UNS N06690), SG tubes (D30 §1.4, D32 §4; ADR 0030, 0032).
/// Derived data only: the four coefficients of two linear least-squares Chebyshev fits made by
/// this project, in x = (2T - T_lo - T_hi)/(T_hi - T_lo) on [298.15, 1373.15] K, to Table 3 of
/// Special Metals publication SMC-079 (2009): conductivity (10 values, 100-1000 C) and specific
/// heat (12 values, 25-1100 C). The tabulated values themselves are not in the repository
/// (D30 §1.3-1.4). Residuals of the fits against the table: max 0.18 W/(m K) (rms 0.075) for
/// k, max 0.85 J/(kg K) (rms 0.41) for c_p. Below 100 C the conductivity fit is an
/// extrapolation of the table. Density 8190 kg/m^3 (constant, D32 §6). The tube-wall
/// conductivity is assumption U30 of the APR1400 model, range +-5 % (D32 §4).
inline Material alloy690() {
  constexpr real a = 298.15, b = 1373.15, rho = 8190.0;
  constexpr real k0 = 22.152272727272727, k1 = 9.9877272727272795;   // W/(m K)
  constexpr real c0 = 594.28304688370010, c1 = 143.60521919893088;   // J/(kg K)
  return Material::from_series(
      "Alloy690", a, b, {k0, k1}, {rho * c0, rho * c1},
      {"Special Metals Corporation, INCONEL alloy 690, publication SMC-079 (2009), Table 3",
       "read in the PDF from specialmetals.com; linear least-squares Chebyshev fits of k (10 "
       "values) and c_p (12 values) made by this project; residuals max 0.18 W/(m K), 0.85 J/(kg K)",
       "derived data only: four fit coefficients, the tabulated values are not committed (D30 "
       "§1.4); manufacturer datasheet without stated terms; annealed material; k extrapolated "
       "below 100 C; assumption U30 (+-5 %)"});
}

}  // namespace stdg::heat::materials
