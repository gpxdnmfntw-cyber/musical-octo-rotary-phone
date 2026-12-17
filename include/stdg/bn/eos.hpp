#pragma once
// Per-phase equation-of-state interface of the n-phase Baer-Nunziato kernels.
// Owner: WP-BN (issue #80).
//
// A phase EOS is a stdg::euler::Eos (p(rho, e) with partials to second order, status, and
// the inverse e(rho, p)) that also supplies the caloric quantities the relaxation terms and
// the entropy need (T2 Sect. 0, 4): temperature T(rho, e) with its first partials and the
// specific entropy s(rho, e). The EOS must be thermodynamically consistent,
//
//   ds = de / T - p drho / (rho^2 T),   i.e.   s_e = 1/T,   s_rho = -p / (rho^2 T),
//
// so the kernels differentiate s through these identities and need no entropy partials.
// Everything else (h = e + p/rho, g = h - T s, c^2, kappa, eps) follows by exact algebra.
//
// Gas phases (2..n) additionally give their specific gas constant R = R_u / W, which
// defines the mole fractions x_j and the mixing entropy (T2 (3.1)). Non-condensable phases
// (3..n) must be ideal gases, p = rho R T: the Dalton force of T2 Prop. 3.6 is implemented
// in the oriented form (b = 1) whose coefficient T_i m_i R_i is written as alpha_i p_i.
//
// An EOS may also provide `generic(rho, e)` for an arbitrary scalar (used by the tests with
// std::complex for complex-step derivatives of the kernels).
//
// Implementations here:
//   stiffened_gas   p = (gamma - 1) rho (e - q) - gamma p_inf,  T = (e - q - p_inf/rho)/c_v,
//                   s = c_v ln((p + p_inf)/rho^gamma) + s_ref. Form of O. Le Metayer,
//                   J. Massoni, R. Saurel, Int. J. Therm. Sci. 43 (2004) 265-276 (as cited
//                   in T2 [LMS04]; the paper itself was not re-read for this WP).
//   ideal_gas(R, gamma)   the case p_inf = q = 0, c_v = R / (gamma - 1).
//   nitrogen()      ideal N2 from public data (see below).
// The water/steam surrogate adapter is in surrogate_adapter.hpp.

#include <cmath>
#include <concepts>

#include "stdg/bn/scalar.hpp"
#include "stdg/core.hpp"
#include "stdg/euler/eos.hpp"

namespace stdg::bn {

using euler::eos_point;
using euler::eos_status;
using euler::worst;

/// Temperature with first partials in (rho, e) and specific entropy, with status.
struct caloric_point {
  real T = 0;
  real T_rho = 0;  ///< (dT/drho)_e
  real T_e = 0;    ///< (dT/de)_rho
  real s = 0;
  eos_status status = eos_status::in_table;
};

/// Thermodynamics at (rho, e) for an arbitrary scalar X (analytic EOS only).
template <class X>
struct generic_point {
  X p, p_rho, p_e, T, s;
};

template <class E>
concept PhaseEos = euler::Eos<E> && requires(const E& eos, real rho, real e) {
  { eos.caloric(rho, e) } -> std::same_as<caloric_point>;
};

/// A phase EOS with a specific gas constant R [J/(kg K)] (phases 2..n).
template <class E>
concept GasEos = PhaseEos<E> && requires(const E& eos) {
  { eos.gas_constant() } -> std::convertible_to<real>;
};

/// A phase EOS that can be evaluated with scalar X (complex step).
template <class E, class X>
concept GenericEos = requires(const E& eos, const X& rho, const X& e) {
  { eos.generic(rho, e) } -> std::same_as<generic_point<X>>;
};

/// Specific gas constant of a phase, 0 if the EOS has none (liquid).
template <class E>
[[nodiscard]] constexpr real gas_constant_of(const E& eos) noexcept {
  if constexpr (requires { eos.gas_constant(); }) {
    return eos.gas_constant();
  } else {
    return 0.0;
  }
}

/// Stiffened gas with caloric data.
struct stiffened_gas {
  real gamma = 1.4;
  real p_inf = 0;
  real cv = 1;      ///< J/(kg K)
  real q = 0;       ///< reference energy, J/kg
  real s_ref = 0;   ///< reference entropy, J/(kg K)

  /// Domain: rho > 0, p + p_inf > 0 (T > 0, c^2 > 0). Negative p is inside the domain for
  /// p_inf > 0 (D19: no condition on the sign of p).
  [[nodiscard]] eos_point pressure(real rho, real e) const noexcept {
    const real g1 = gamma - 1;
    const real p = g1 * rho * (e - q) - gamma * p_inf;
    const bool ok = std::isfinite(rho) && rho > 0 && std::isfinite(e) && std::isfinite(p) && p + p_inf > 0;
    return {p, g1 * (e - q), g1 * rho, 0, g1, 0, ok ? eos_status::in_table : eos_status::invalid};
  }
  [[nodiscard]] real internal_energy(real rho, real p) const noexcept {
    return (p + gamma * p_inf) / ((gamma - 1) * rho) + q;
  }
  [[nodiscard]] caloric_point caloric(real rho, real e) const noexcept {
    const real pp = (gamma - 1) * (rho * (e - q) - p_inf);  // p + p_inf
    const bool ok = std::isfinite(rho) && rho > 0 && std::isfinite(e) && std::isfinite(pp) && pp > 0;
    if (!ok) return {0, 0, 0, 0, eos_status::invalid};
    return {(e - q - p_inf / rho) / cv, p_inf / (rho * rho * cv), 1 / cv,
            cv * (std::log(pp) - gamma * std::log(rho)) + s_ref, eos_status::in_table};
  }
  /// (gamma - 1) c_v: the specific gas constant when p_inf = 0.
  [[nodiscard]] constexpr real gas_constant() const noexcept { return (gamma - 1) * cv; }
  /// e(rho, T).
  [[nodiscard]] real energy_from_temperature(real rho, real T) const noexcept {
    return cv * T + q + p_inf / rho;
  }

  template <class X>
  [[nodiscard]] generic_point<X> generic(const X& rho, const X& e) const {
    const real g1 = gamma - 1;
    generic_point<X> r;
    r.p = g1 * rho * (e - q) - gamma * p_inf;
    r.p_rho = g1 * (e - q);
    r.p_e = g1 * rho;
    r.T = (e - q - p_inf / rho) / cv;
    r.s = cv * (log_of(r.p + p_inf) - gamma * log_of(rho)) + s_ref;
    return r;
  }
};

/// Calorically perfect ideal gas with specific gas constant R and ratio of specific heats gamma.
[[nodiscard]] constexpr stiffened_gas ideal_gas(real R, real gamma, real s_ref = 0) noexcept {
  return stiffened_gas{gamma, 0.0, R / (gamma - 1), 0.0, s_ref};
}

/// Molar gas constant R_u [J/(mol K)]: exact in the SI since 2019 (k N_A).
inline constexpr real molar_gas_constant = 8.31446261815324;

/// Molar mass of N2 [kg/mol]: twice the IUPAC abridged standard atomic weight of nitrogen, 14.007.
inline constexpr real molar_mass_n2 = 2 * 14.007e-3;

/// Nitrogen as a calorically perfect ideal gas. R = R_u / W(N2); gamma = 7/5 is the
/// rigid-rotor value c_v = (5/2) R (three translational and two rotational degrees of
/// freedom, vibration not excited), a derived constant, not a fit: a verification EOS (D4,
/// D27 ruling 3). The neglected vibrational heat capacity grows with temperature; the
/// Chebyshev c_v(T) fit from public data is an L4 deliverable.
[[nodiscard]] constexpr stiffened_gas nitrogen() noexcept {
  return ideal_gas(molar_gas_constant / molar_mass_n2, 1.4);
}

static_assert(PhaseEos<stiffened_gas> && GasEos<stiffened_gas>);

/// Thermodynamic state of one phase at (rho, e) as T.
template <class T>
struct phase_thermo {
  T p, c2;
  T kappa;  ///< d(rho e)/drho at constant p
  T eps;    ///< d(rho e)/dp at constant rho
  T temp;   ///< temperature
  T s;      ///< specific entropy
  eos_status status = eos_status::in_table;
};

/// ONE evaluation of the phase EOS at (rho, e). Real and dual scalars use the analytic
/// partials (pressure through stdg::euler::thermo, so that n = 1 reproduces stdg::euler);
/// other scalars use eos.generic. Status invalid: EOS invalid, c^2 <= 0, T <= 0 or
/// non-finite values.
template <class T, PhaseEos E>
[[nodiscard]] phase_thermo<T> thermo(const E& eos, const T& rho, const T& e) {
  phase_thermo<T> r{};
  if constexpr (std::is_same_v<T, real> || is_dual_v<T>) {
    const euler::thermo_state<T> t = euler::thermo(eos, rho, e);
    r.status = t.status;
    if (t.status == eos_status::invalid) return r;
    const caloric_point c = eos.caloric(val(rho), val(e));
    r.status = worst(r.status, c.status);
    if (c.status == eos_status::invalid || !(c.T > 0) || !std::isfinite(c.T) || !std::isfinite(c.s)) {
      r.status = eos_status::invalid;
      return r;
    }
    r.p = t.p;
    r.c2 = t.c2;
    r.kappa = t.kappa;
    r.eps = t.eps;
    r.temp = chain(c.T, c.T_rho, c.T_e, rho, e);
    const real pv = val(t.p), rv = val(rho);
    r.s = chain(c.s, -pv / (rv * rv * c.T), 1 / c.T, rho, e);
  } else {
    static_assert(GenericEos<E, T>, "this scalar type needs eos.generic(rho, e)");
    const eos_point P = eos.pressure(val(rho), val(e));
    const caloric_point c = eos.caloric(val(rho), val(e));
    r.status = worst(P.status, c.status);
    if (r.status == eos_status::invalid) return r;
    const generic_point<T> g = eos.generic(rho, e);
    r.p = g.p;
    r.c2 = g.p_rho + g.p * g.p_e / (rho * rho);
    r.kappa = e - rho * g.p_rho / g.p_e;
    r.eps = rho / g.p_e;
    r.temp = g.T;
    r.s = g.s;
    if (!(val(r.c2) > 0) || !(val(r.temp) > 0)) r.status = eos_status::invalid;
  }
  return r;
}

}  // namespace stdg::bn
