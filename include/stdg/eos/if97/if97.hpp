#pragma once
// Reference implementation of the IAPWS Industrial Formulation 1997 for the
// thermodynamic properties of water and steam (IAPWS-IF97).
// Owner: WP L2-R. Used offline to build and validate Chebyshev surrogates (L2); it is
// not meant for the solver inner loop.
//
// Primary source: IAPWS, "Revised Release on the IAPWS Industrial Formulation 1997
// for the Thermodynamic Properties of Water and Steam", IAPWS R7-97(2012).
// Also: W. Wagner et al., "The IAPWS Industrial Formulation 1997 for the
// Thermodynamic Properties of Water and Steam", J. Eng. Gas Turbines Power 122
// (2000) 150-182.
//
// Units: SI (Pa, K, kg/m^3, J/kg). The release uses MPa and kJ/kg; conversion is done
// internally.
//
// Contents
//   * Basic equations, evaluated in their natural variables with all derivatives up
//     to third order: region 1 g(p,T), region 2 g(p,T), region-2 metastable-vapour
//     supplementary equation g(p,T), region 3 f(rho,T), region 5 g(p,T).
//   * Region 4 saturation line p_s(T), T_s(p), dp_s/dT; boundary B23.
//   * Region selection for stable states in (p,T).
//   * Phase-wise evaluation of any basic equation at given (p,T) or (rho,T), also
//     outside its stable range, with an explicit Validity flag; hard failures are
//     reported through Expected<T, Error> (expected.hpp).
//
// IMPORTANT for consumers: a successful result (no Error) does not mean the values are
// physical. States flagged Validity::unstable (and far-`extrapolated` ones) contain
// finite but meaningless numbers (e.g. region 1 at 1 kPa, 1500 K gives c_p ~ -9e30).
// Always filter on State::validity, not only on the presence of a value.
//   * Inverse problems: rho(p,T) on a chosen branch of region 3, p(rho,T) for the
//     Gibbs regions (inner Newton), T(rho,e) for any region.

#include "stdg/eos/if97/expected.hpp"
#include <string_view>

#include "stdg/eos/if97/potential.hpp"

namespace stdg::eos::if97 {

// ---------------------------------------------------------------- constants (SI)
inline constexpr double R = 461.526;        ///< specific gas constant [J/(kg K)]
inline constexpr double Tc = 647.096;       ///< critical temperature [K]
inline constexpr double pc = 22.064e6;      ///< critical pressure [Pa]
inline constexpr double rhoc = 322.0;       ///< critical density [kg/m^3]
inline constexpr double T_min = 273.15;     ///< lower temperature bound of IF97 [K]
inline constexpr double T_13 = 623.15;      ///< region 1/3 boundary temperature [K]
inline constexpr double T_23_max = 863.15;  ///< upper end of B23 [K]
inline constexpr double T_25 = 1073.15;     ///< region 2/5 boundary temperature [K]
inline constexpr double T_max = 2273.15;    ///< upper temperature bound (region 5) [K]
inline constexpr double p_max = 100.0e6;    ///< upper pressure bound, regions 1-3 [Pa]
inline constexpr double p_max_5 = 50.0e6;   ///< upper pressure bound, region 5 [Pa]
inline constexpr double p_meta_max = 10.0e6;  ///< upper pressure of the metastable-vapour equation [Pa]

// ---------------------------------------------------------------- enums
/// IF97 equation (basic equation of a region, or the supplementary equation).
enum class Equation : unsigned char {
  region1 = 1,      ///< Gibbs g(p,T), compressed liquid
  region2 = 2,      ///< Gibbs g(p,T), superheated vapour
  region3 = 3,      ///< Helmholtz f(rho,T), near-critical
  region5 = 5,      ///< Gibbs g(p,T), high-temperature vapour
  region2_meta = 6  ///< Gibbs g(p,T), metastable-vapour supplementary equation (Eq. 18)
};

/// How the state relates to the range of the equation that produced it. Ordered by
/// decreasing trustworthiness. Pressure comparisons with boundaries allow 1e-11 relative
/// plus 1e-5 Pa (round-off of inverse iterations).
///   region1      stable: 273.15 <= T <= 623.15 K, p_s(T) <= p <= 100 MPa.
///                metastable: 273.15 <= T <= 623.15 K, p < p_s(T), and
///                  if p >= 611.213 Pa: x_eq(p,h) <= 0.05;
///                  if p <  611.213 Pa (incl. tension): T <= 400 K and p >= -20 MPa.
///                (e.g. 0.1 MPa at 400 K is above the 5 % line -> extrapolated.)
///   region2      stable: IF97 region 2. metastable: metastable-vapour domain below.
///   region2_meta metastable: p <= 10 MPa, p > p_s(T), x_eq(p,h) >= 0.95 (its IF97 range).
///                Never `stable` (it is not an equation for stable states).
///   region3      stable: 623.15 <= T <= 863.15 K, p_B23(T) <= p <= 100 MPa, on the
///                stable side of p_s(T) (liquid side if rho > rhoc); metastable: same
///                range, other side of p_s(T).
///   region5      stable: 1073.15 <= T <= 2273.15 K, 0 < p <= 50 MPa.
/// x_eq(p,h) = (h - h'(p)) / (h''(p) - h'(p)) is the equilibrium quality at the same
/// (p,h), with h', h'' from regions 1 and 2 at T_s(p). The accuracy of metastable
/// states (vs IAPWS-95) degrades with the distance from saturation; see PR #25.
enum class Validity : unsigned char {
  stable,        ///< inside the stable range of validity of this equation (IF97)
  metastable,    ///< metastable state inside the metastable domain listed above
  extrapolated,  ///< outside these ranges, but thermodynamically stable according to
                 ///< this equation (c_v > 0, (dp/drho)_T > 0, w^2 > 0); use with care
  unstable       ///< c_v <= 0, (dp/drho)_T <= 0 or w^2 <= 0: beyond a spinodal of this
                 ///< equation or otherwise unphysical; values for diagnostics only
};

/// Hard failures; no property values are returned.
enum class Error : unsigned char {
  invalid_input,   ///< non-finite or non-positive T, rho; non-finite p
  non_finite,      ///< the equation produced a non-finite value at this state
  no_solution,     ///< inverse problem has no root on the requested branch
  no_convergence,  ///< iteration did not converge
  out_of_domain    ///< (p,T) outside the IF97 domain (region selection only)
};

/// Branch selector for the region-3 inverse rho(p,T).
enum class Branch : unsigned char {
  automatic,  ///< T >= Tc: unique root; T < Tc: liquid if p >= p_s(T), else vapour
  liquid,     ///< largest-density root
  vapour      ///< smallest-density root
};

[[nodiscard]] std::string_view to_string(Equation e);
[[nodiscard]] std::string_view to_string(Validity v);
[[nodiscard]] std::string_view to_string(Error e);

// ---------------------------------------------------------------- basic equations
// Pure formula evaluation; no range checks. Results may be non-finite far outside
// the range (e.g. region 1 has a pole at tau = 1.222, i.e. T = 1134.2 K).

[[nodiscard]] GibbsState region1_gibbs(double p, double T);
[[nodiscard]] GibbsState region2_gibbs(double p, double T);
[[nodiscard]] GibbsState region2_meta_gibbs(double p, double T);
[[nodiscard]] GibbsState region5_gibbs(double p, double T);
[[nodiscard]] HelmholtzState region3_helmholtz(double rho, double T);

/// Gibbs equation of a Gibbs-type region (region1, region2, region2_meta, region5).
[[nodiscard]] GibbsState gibbs(Equation eq, double p, double T);

/// Dimensionless partials (gamma for Gibbs regions in (pi, tau), phi for region 3 in
/// (delta, tau)) as defined in the release; exposed for verification.
[[nodiscard]] Partials dimensionless(Equation eq, double pi, double tau);

// ---------------------------------------------------------------- region 4, B23
/// Saturation pressure p_s(T) [Pa], Eq. (30); valid 273.15 K <= T <= Tc.
[[nodiscard]] double psat(double T);
/// Saturation temperature T_s(p) [K], Eq. (31); valid 611.213 Pa <= p <= pc.
[[nodiscard]] double Tsat(double p);
/// dp_s/dT [Pa/K] by implicit differentiation of Eq. (29).
[[nodiscard]] double dpsat_dT(double T);
/// Boundary between regions 2 and 3, Eq. (5): p_B23(T) [Pa], 623.15 <= T <= 863.15.
[[nodiscard]] double p_b23(double T);
/// Inverse of B23, Eq. (6): T_B23(p) [K], 16.5292 MPa <= p <= 100 MPa.
[[nodiscard]] double T_b23(double p);

// ---------------------------------------------------------------- results
struct State {
  Equation equation = Equation::region1;
  Validity validity = Validity::stable;
  HelmholtzState helmholtz;  ///< f(rho,T) and derivatives (always filled)
  GibbsState gibbs;          ///< g(p,T) and derivatives (Gibbs regions only; zero for region 3)
  Properties props;
  int iterations = 0;        ///< iterations of the inverse problem (0 if none)
};

/// IF97 region of a stable state at (p,T) (1, 2, 3 or 5). Points exactly on the
/// saturation line (T <= 623.15 K) are assigned to region 1; on B23 to region 2.
[[nodiscard]] Expected<Equation, Error> region_pT(double p, double T);

/// Stable-state evaluation at (p,T) using region_pT.
[[nodiscard]] Expected<State, Error> evaluate_pT(double p, double T);

/// Evaluate a given equation at (p,T), anywhere it is finite. For region 3 the
/// density is found on `branch` (see Branch); for Gibbs regions no iteration.
/// Cost: region 3 scans p3(rho,T) on 3000 densities before refining (~10 ms per call);
/// adequate for validation, slow for large fitting grids. Region 3 is natively
/// f(rho,T): build region-3 fitting data with evaluate_rhoT / `if97_eval 3 rhoT`.
[[nodiscard]] Expected<State, Error> evaluate_pT(Equation eq, double p, double T,
                                                      Branch branch = Branch::automatic);

/// Evaluate a given equation at (rho,T). For Gibbs regions p is found from
/// v(p,T) = 1/rho by a bracketed Newton iteration (see if97_solve.cpp for the
/// convergence criteria); the root is the one reached by bracketing from the initial
/// guess p_guess (<= 0: automatic guess) along a mechanically stable branch.
/// Uniqueness: inside the stable/metastable domains the root is unique. For deeply
/// extrapolated states a Gibbs equation can have several stable-looking roots, and the
/// result then depends on the guess (e.g. region 2 at rho = 5 kg/m^3, T = 300 K:
/// 77 kPa vs 692 kPa); such states are flagged `extrapolated` or `unstable`.
[[nodiscard]] Expected<State, Error> evaluate_rhoT(Equation eq, double rho, double T,
                                                        double p_guess = 0.0);

/// Solve e(rho,T) = e for T with a given equation, then evaluate at (rho,T).
/// e(T) at fixed rho is increasing where c_v > 0; the bracket search starts at T_guess
/// (or a per-equation default, then 300/450/600/900/1500 K if the equation cannot be
/// evaluated there), rejects samples that fail or violate c_v > 0 by shrinking the
/// step and retrying from the last good point, then refines by safeguarded Newton.
[[nodiscard]] Expected<State, Error> evaluate_rho_e(Equation eq, double rho, double e,
                                                         double T_guess = 0.0);

/// Validity classification of a state evaluated with `eq` (see Validity).
[[nodiscard]] Validity classify(Equation eq, const Properties& pr);

/// Saturated liquid and vapour at temperature T (273.15 K <= T < Tc): regions 1/2 at
/// p_s(T) for T <= 623.15 K, otherwise the two branches of region 3 at p_s(T).
struct Saturation {
  double T = 0.0, p = 0.0;
  State liquid, vapour;
};
[[nodiscard]] Expected<Saturation, Error> saturation_T(double T);

}  // namespace stdg::eos::if97
