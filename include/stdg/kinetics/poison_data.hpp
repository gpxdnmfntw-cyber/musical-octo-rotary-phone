#pragma once
// Public nuclear constants for the I-135/Xe-135 and Pm-149/Sm-149 chains (T4 section 4).
// WP L2b-PK (#57).
//
// Provenance. ENDF/B-VIII.0 (D.A. Brown et al., Nucl. Data Sheets 148 (2018) 1), from the
// official NNDC distribution (https://www.nndc.bnl.gov/endf-b8.0/zips/). These are the same
// SHA-256-verified zips as data/decay_heat (#37). ENDF/B is distributed free of charge, and
// neither the library nor the NNDC pages state a licence restriction. Only numerical values
// are reproduced here. tools/poisons/extract_poisons.py re-derives every number from the
// ENDF files and checks this header against them.
//
//   half-lives      radioactive decay sublibrary, MF8/MT457:
//                   dec-053_I_135.endf, dec-054_Xe_135.endf, dec-061_Pm_149.endf
//   fission yields  nfy-092_U_235.endf (thermal, 0.0253 eV), MF8/MT459 cumulative yields
//   nu-bar          n-092_U_235.endf, MF1/MT452 at 0.0253 eV (total nu-bar)
//   sigma_capture   2200 m/s capture cross sections quoted in MF1/MT451 of n-054_Xe_135.endf
//                   and n-062_Sm_149.endf (the evaluators' calculated values)
//
// Model mapping (T4 (4.1)-(4.2)):
//   gamma_I = cumulative yield of I-135.
//   gamma_X = cumulative yield of Xe-135 (ground state) minus cumulative I-135: the Xe-135
//             produced other than through I-135 decay. Xe-135m (15.3 min, 99.7 % IT) and the
//             16.5 % I-135 branch to Xe-135m are taken as instantaneous feeds of the ground state.
//   gamma_P = cumulative yield of Pm-149 (Sm-149 has no significant direct yield).
// The one-group cross sections that enter Phi_X = sigma_X phi_0 must be spectrum-averaged for the
// reactor. The 2200 m/s values below are reference values only. They are not a substitute for
// a spectrum-averaged sigma (Xe-135 is strongly non-1/v near 0.08 eV).

namespace stdg::kinetics::endfb80 {

inline constexpr double ln2 = 0.69314718055994530942;

inline constexpr double half_life_I135 = 23652.0;   ///< s (6.57 h), +-72 s
inline constexpr double half_life_Xe135 = 32904.0;  ///< s (9.14 h), +-72 s
inline constexpr double half_life_Pm149 = 191088.0; ///< s (53.08 h), +-180 s

inline constexpr double lambda_I135 = ln2 / half_life_I135;
inline constexpr double lambda_Xe135 = ln2 / half_life_Xe135;
inline constexpr double lambda_Pm149 = ln2 / half_life_Pm149;

/// U-235 thermal fission (0.0253 eV) cumulative yields per fission.
inline constexpr double cum_yield_U235_I135 = 0.0628187;
inline constexpr double cum_yield_U235_Xe135 = 0.065385;
inline constexpr double cum_yield_U235_Pm149 = 0.0108163;

inline constexpr double gamma_I_U235 = cum_yield_U235_I135;
inline constexpr double gamma_X_U235 = cum_yield_U235_Xe135 - cum_yield_U235_I135;
inline constexpr double gamma_P_U235 = cum_yield_U235_Pm149;

/// Total nu-bar of U-235 at 0.0253 eV.
inline constexpr double nu_U235_thermal = 2.42985;

/// 2200 m/s capture cross sections [cm^2] (MT451 text: 2647600 b and 4.01387e4 b).
inline constexpr double sigma_c_2200_Xe135 = 2.6476e6 * 1e-24;
inline constexpr double sigma_c_2200_Sm149 = 4.01387e4 * 1e-24;

}  // namespace stdg::kinetics::endfb80
