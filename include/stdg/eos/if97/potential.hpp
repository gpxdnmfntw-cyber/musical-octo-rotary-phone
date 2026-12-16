#pragma once
// Thermodynamic potentials and the properties derived from them.
// Owner: WP L2-R (reference IAPWS-IF97).
//
// Units: SI throughout (Pa, K, kg/m^3, J/kg, J/(kg K), m/s).
//
// A potential of two variables is stored with all partial derivatives up to total
// order three. Two potentials are used:
//   * specific Gibbs energy      g(p, T)   (IF97 regions 1, 2, 2-metastable, 5),
//   * specific Helmholtz energy  f(rho, T) (IF97 region 3; any region via Legendre transform of g).
// The relations used here are standard (e.g. Callen, "Thermodynamics and an
// Introduction to Thermostatistics", 2nd ed., 1985, ch. 5 and 7; IAPWS R7-97(2012),
// property relations of each region for the dimensionless forms).

#include <array>

namespace stdg::eos {

/// Partial derivatives of a potential phi(x, y) up to total order 3.
/// d(i, j) = d^{i+j} phi / dx^i dy^j, defined for i + j <= 3.
struct Partials {
  std::array<std::array<double, 4>, 4> a{};
  [[nodiscard]] constexpr double operator()(int i, int j) const {
    return a[static_cast<unsigned>(i)][static_cast<unsigned>(j)];
  }
  constexpr double& operator()(int i, int j) {
    return a[static_cast<unsigned>(i)][static_cast<unsigned>(j)];
  }
};

/// Specific Gibbs energy g(p, T) [J/kg] and its derivatives at (p [Pa], T [K]).
/// g(i, j) = d^{i+j} g / dp^i dT^j.
struct GibbsState {
  double p = 0.0;
  double T = 0.0;
  Partials g;
};

/// Specific Helmholtz energy f(rho, T) [J/kg] and its derivatives at
/// (rho [kg/m^3], T [K]). f(i, j) = d^{i+j} f / drho^i dT^j.
struct HelmholtzState {
  double rho = 0.0;
  double T = 0.0;
  Partials f;
};

/// Thermodynamic properties of a single-phase state.
struct Properties {
  double rho = 0.0;       ///< density [kg/m^3]
  double T = 0.0;         ///< temperature [K]
  double p = 0.0;         ///< pressure [Pa]
  double v = 0.0;         ///< specific volume [m^3/kg]
  double u = 0.0;         ///< specific internal energy [J/kg]
  double s = 0.0;         ///< specific entropy [J/(kg K)]
  double h = 0.0;         ///< specific enthalpy [J/kg]
  double g = 0.0;         ///< specific Gibbs energy [J/kg]
  double f = 0.0;         ///< specific Helmholtz energy [J/kg]
  double cp = 0.0;        ///< isobaric heat capacity [J/(kg K)]
  double cv = 0.0;        ///< isochoric heat capacity [J/(kg K)]
  double w = 0.0;         ///< speed of sound [m/s] (NaN if w^2 <= 0)
  double w2 = 0.0;        ///< squared speed of sound [m^2/s^2] (sign kept)
  double dpdrho_T = 0.0;  ///< (dp/drho)_T [Pa m^3/kg]
  double dpdT_rho = 0.0;  ///< (dp/dT)_rho [Pa/K]
};

/// Derivatives of the specific entropy as a fundamental relation s(rho, e)
/// (candidate (A) of PLAN.md D4), together with the derived Jacobian entries of
/// T(rho, e) and p(rho, e). e is the specific internal energy.
///   s_e = 1/T,  s_rho = -p / (rho^2 T)   (Gibbs relation  de = T ds + p/rho^2 drho).
/// Stability: thermodynamic stability is equivalent to concavity of s in (e, v),
/// v = 1/rho (equivalently of rho s in (rho, rho e)), NOT in (rho, e): the Hessian
/// (s_rr, s_re, s_ee) here is typically indefinite for gas-like states. Check
/// definiteness after transforming: s_vv = rho^4 s_rr + 2 rho^3 s_rho, s_ve = -rho^2 s_re.
struct EntropyRhoE {
  double rho = 0.0, e = 0.0, T = 0.0, p = 0.0;
  double s = 0.0;
  double s_rho = 0.0, s_e = 0.0;
  double s_rr = 0.0, s_re = 0.0, s_ee = 0.0;
  double T_rho = 0.0, T_e = 0.0;  ///< (dT/drho)_e, (dT/de)_rho
  double p_rho = 0.0, p_e = 0.0;  ///< (dp/drho)_e, (dp/de)_rho
};

/// Dimensional derivatives of F(x, T) = R T phi(x / x_star, T_star / T), where
/// `dimless(i, j)` = d^{i+j} phi / d(pi)^i d(tau)^j with pi = x / x_star and
/// tau = T_star / T. Uses T d/dT = -tau d/dtau, which avoids cancellation in the
/// second and third temperature derivatives.
[[nodiscard]] Partials dimensional_partials(const Partials& dimless, double R, double T,
                                            double x_star, double T_star);

/// Legendre transform g(p, T) -> f(rho, T) at rho = 1 / g_p, including all
/// derivatives up to third order. Requires g_pp != 0.
[[nodiscard]] HelmholtzState to_helmholtz(const GibbsState& gs);

/// Properties from Gibbs derivatives (standard formulas in (p, T)).
[[nodiscard]] Properties properties(const GibbsState& gs);

/// Properties from Helmholtz derivatives (standard formulas in (rho, T)).
[[nodiscard]] Properties properties(const HelmholtzState& hs);

/// First and second derivatives of s(rho, e) from Helmholtz derivatives at (rho, T).
[[nodiscard]] EntropyRhoE entropy_rho_e(const HelmholtzState& hs);

}  // namespace stdg::eos
