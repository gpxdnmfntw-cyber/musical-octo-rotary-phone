#pragma once
// Wall heat-transfer closures: the outward heat flux density q''(T_s, fluid state, t) at a
// heat-structure surface. Owner: WP-HS (issue #96). Rulings: D32 (ADR 0032), D30 (ADR 0030).
//
// A closure is evaluated once per (station, surface, padded time node) and the same value
// feeds the wall residual and the fluid energy source (T5 Prop. 9.1, D32 §8). It returns the
// three channels of T9-D1 (WallFlux): liquid sensible `to_liquid`, vapour sensible
// `to_vapour` and wall evaporation `to_evaporation`, with their derivatives with respect to
// T_w and the closure inputs (dual numbers). The conversion of `to_evaporation` into mass and
// energy sources (vapour created at the saturation enthalpy with the two-pressure saturation
// temperature) belongs to T9 Def. 2.2 and 2.3 and to WP-CLOS, not to this header. Only
// single-phase liquid convection is implemented here.
//
// Fluid inputs y (num_inputs() values per time node) are provided by the fluid component
// through a FluidPort (heat/coupling.hpp). For the liquid closure y = (rho, rho u, rho E) of
// the liquid phase per unit volume (kg/m^3, kg/(m^2 s), J/m^3).
//
// Transport properties come from stdg::eos::transport only (D32 §7, D33): the Chebyshev
// surrogates of mu and lambda_0 lambda_1 (D15) through a small adaptor that carries their
// (rho, T) partials into complex and dual scalars, and the templated critical enhancement
// lambda_2 of R15-11.

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <type_traits>

#include "stdg/eos/surrogate_a/surrogate_a.hpp"
#include "stdg/eos/transport/iapws.hpp"
#include "stdg/eos/transport/surrogate.hpp"
#include "stdg/heat/scalar.hpp"

namespace stdg::heat {

/// Number of directions of the dual numbers used for Jacobian columns.
inline constexpr std::size_t jac_chunk = 8;
using dual1 = dual<1>;
using dualc = dual<jac_chunk>;

/// Heat flux density leaving the wall (W/m^2) in the three channels of T9-D1.
template <class S>
struct WallFlux {
  S to_liquid{0.0};       ///< liquid sensible heat
  S to_vapour{0.0};       ///< vapour sensible heat
  S to_evaporation{0.0};  ///< wall evaporation (mass/energy split: T9 Def. 2.2-2.3, WP-CLOS)
  [[nodiscard]] S total() const { return to_liquid + to_vapour + to_evaporation; }
};

/// Abstract closure; evaluate<S> for S in {real, cplx, dual1, dualc}.
class SurfaceClosure {
public:
  SurfaceClosure() = default;
  SurfaceClosure(const SurfaceClosure&) = default;
  SurfaceClosure& operator=(const SurfaceClosure&) = default;
  SurfaceClosure(SurfaceClosure&&) = default;
  SurfaceClosure& operator=(SurfaceClosure&&) = default;
  virtual ~SurfaceClosure() = default;
  /// Fluid trace variables per time node read by the closure (0: no fluid coupling).
  [[nodiscard]] virtual std::size_t num_inputs() const = 0;
  [[nodiscard]] virtual WallFlux<real> eval(real Ts, std::span<const real> y, real t) const = 0;
  [[nodiscard]] virtual WallFlux<cplx> eval(cplx Ts, std::span<const cplx> y, real t) const = 0;
  [[nodiscard]] virtual WallFlux<dual1> eval(dual1 Ts, std::span<const dual1> y, real t) const = 0;
  [[nodiscard]] virtual WallFlux<dualc> eval(dualc Ts, std::span<const dualc> y, real t) const = 0;
};

/// Implements the four overloads from D::template flux<S>(Ts, y, t).
template <class D>
class ClosureT : public SurfaceClosure {
public:
  WallFlux<real> eval(real Ts, std::span<const real> y, real t) const override {
    return self().template flux<real>(Ts, y, t);
  }
  WallFlux<cplx> eval(cplx Ts, std::span<const cplx> y, real t) const override {
    return self().template flux<cplx>(Ts, y, t);
  }
  WallFlux<dual1> eval(dual1 Ts, std::span<const dual1> y, real t) const override {
    return self().template flux<dual1>(Ts, y, t);
  }
  WallFlux<dualc> eval(dualc Ts, std::span<const dualc> y, real t) const override {
    return self().template flux<dualc>(Ts, y, t);
  }

private:
  [[nodiscard]] const D& self() const { return static_cast<const D&>(*this); }
};

/// q'' = 0.
class Adiabatic final : public ClosureT<Adiabatic> {
public:
  [[nodiscard]] std::size_t num_inputs() const override { return 0; }
  template <class S>
  [[nodiscard]] WallFlux<S> flux(const S&, std::span<const S>, real) const {
    return {};
  }
};

/// Prescribed film coefficient and fluid temperature: q'' = h(t) (T_s - T_f(t)).
class Robin final : public ClosureT<Robin> {
public:
  Robin(std::function<real(real)> h, std::function<real(real)> Tf)
      : h_(std::move(h)), Tf_(std::move(Tf)) {}
  Robin(real h, real Tf) : Robin([h](real) { return h; }, [Tf](real) { return Tf; }) {}
  [[nodiscard]] std::size_t num_inputs() const override { return 0; }
  template <class S>
  [[nodiscard]] WallFlux<S> flux(const S& Ts, std::span<const S>, real t) const {
    WallFlux<S> f;
    f.to_liquid = (Ts - Tf_(t)) * h_(t);
    return f;
  }

private:
  std::function<real(real)> h_, Tf_;
};

// ---------------------------------------------------------------------------------------
// Water transport properties: adaptor to stdg::eos::transport (the only place for them).

namespace detail {
/// v(rho, T) with known partials, carried into S (real: v; complex: first-order complex-step
/// continuation; dual: chain rule).
template <class S>
[[nodiscard]] S lift_rho_T(const eos::transport::property_point& p, const S& rho, const S& T) {
  if constexpr (std::is_same_v<S, real>) {
    return p.value;
  } else if constexpr (std::is_same_v<S, cplx>) {
    return cplx(p.value, p.d_rho * rho.imag() + p.d_T * T.imag());
  } else {
    return euler::chain2(p.value, p.d_rho, p.d_T, rho, T);
  }
}
}  // namespace detail

/// Viscosity and thermal conductivity of water for any scalar S in {real, cplx, dual<n>}:
/// the D15 surrogates of stdg::eos::transport for mu and lambda_0 lambda_1, and
/// iapws::critical_enhancement (templated) for lambda_2.
class WaterTransport {
public:
  WaterTransport()
      : mu_(eos::transport::water_viscosity()), lam_(eos::transport::water_conductivity_background()) {}

  /// Dynamic viscosity (Pa s), R12-08 industrial (mu_2 = 1).
  template <class S>
  [[nodiscard]] S viscosity(const S& rho, const S& T) const {
    return detail::lift_rho_T(mu_(value(rho), value(T)), rho, T);
  }
  /// Thermal conductivity (W/(m K)) lambda_0 lambda_1 + lambda_2, R15-11 industrial.
  template <class S>
  [[nodiscard]] S conductivity(const eos::transport::iapws::basic_thermo_inputs<S>& in) const {
    const S bg = detail::lift_rho_T(lam_(value(in.rho), value(in.T)), in.rho, in.T);
    return bg + eos::transport::iapws::critical_enhancement(in).lambda2;
  }

private:
  eos::transport::log_surrogate mu_, lam_;
};

/// The shared instance (the surrogates are fitted once).
[[nodiscard]] inline const WaterTransport& water_transport() {
  static const WaterTransport w;
  return w;
}

/// Liquid state derived from (rho, rho u, rho E) through the EOS surrogate A.
template <class S>
struct LiquidState {
  S rho, u, e, T, cp, cv, drho_dp_T, mu, lambda;
  bool valid = false;
};

template <class S>
[[nodiscard]] LiquidState<S> liquid_state(const eos::surrogate_a::entropy_eos& eos,
                                          std::span<const S> y) {
  LiquidState<S> L;
  L.rho = y[0];
  L.u = y[1] / y[0];
  L.e = y[2] / y[0] - L.u * L.u * 0.5;
  const auto th = eos.state<S>(L.rho, L.e);
  if (th.status == eos::surrogate_a::eval_status::invalid) return L;
  L.T = th.temperature;
  L.cv = S(1.0) / th.T_e;
  const S dpdrho_T = th.p_rho - th.p_e * th.T_rho / th.T_e;
  L.drho_dp_T = S(1.0) / dpdrho_T;
  L.cp = L.cv * th.c2 / dpdrho_T;
  const WaterTransport& w = water_transport();
  L.mu = w.viscosity(L.rho, L.T);
  L.lambda = w.conductivity(
      eos::transport::iapws::basic_thermo_inputs<S>{L.rho, L.T, L.cp, L.cv, L.drho_dp_T, L.mu});
  L.valid = value(L.cv) > 0 && value(dpdrho_T) > 0;
  return L;
}

// ---------------------------------------------------------------------------------------
// Single-phase Nusselt number (D32 §1-§3, ADR 0032).

/// Turbulent correlation of a surface. There is no default: the surface must name it (D32).
///
/// Sources (D30 §2, ADR 0032 §3): both formulas are `not read`. They are the forms printed
/// in heat-transfer texts; the bibliographic data of
///   R.H.S. Winterton, Where did the Dittus and Boelter equation come from?, Int. J. Heat
///   Mass Transfer 41 (1998) 809-810, doi:10.1016/S0017-9310(97)00177-4, and
///   V. Gnielinski, On heat transfer in tubes, Int. J. Heat Mass Transfer 63 (2013) 134-140,
///   doi:10.1016/j.ijheatmasstransfer.2013.04.015
/// were checked against Crossref, which does not make the texts read (D30 §2.4). WP-HS reads a
/// source that prints both before gate M1 (ADR 0032 §3). Nu_lam = 48/11 is the analytic value
/// for fully developed laminar flow in a circular tube with uniform wall heat flux.
enum class TurbulentCorrelation {
  unset,           ///< not named: rejected (no silent default, D32 §1)
  dittus_boelter,  ///< Nu = 0.023 Re^0.8 Pr^n (n per surface: 0.4 rods, 0.3 SG tube side)
  gnielinski,      ///< Nu = (f/8)(Re - 1000) Pr / (1 + 12.7 sqrt(f/8)(Pr^(2/3) - 1)), f = (0.79 ln Re - 1.64)^-2
};

[[nodiscard]] inline const char* to_string(TurbulentCorrelation c) noexcept {
  switch (c) {
    case TurbulentCorrelation::dittus_boelter: return "Dittus-Boelter";
    case TurbulentCorrelation::gnielinski: return "Gnielinski";
    default: return "unset";
  }
}

/// Declared inputs of the Nusselt function (D32 §2): the correlation, its exponent, the
/// laminar value and the transition bounds. Printed by LiquidConvection::report().
struct NusseltOptions {
  TurbulentCorrelation correlation = TurbulentCorrelation::unset;
  real prandtl_exponent = std::numeric_limits<real>::quiet_NaN();  ///< Dittus-Boelter n (required)
  real nu_laminar = 48.0 / 11.0;  ///< Nu_lam > 0 (circular tube, uniform flux)
  real re_laminar = 2300.0;       ///< lower transition bound
  real re_turbulent = 1.0e4;      ///< upper transition bound
};

/// Validates the declared inputs (throws contract_violation on an unnamed correlation, a
/// missing Dittus-Boelter exponent, Nu_lam <= 0 or bounds not increasing).
inline void validate(const NusseltOptions& o) {
  expects(o.correlation != TurbulentCorrelation::unset,
          "heat::NusseltOptions: the turbulent correlation must be named (no default, D32)");
  expects(o.correlation != TurbulentCorrelation::dittus_boelter || std::isfinite(o.prandtl_exponent),
          "heat::NusseltOptions: Dittus-Boelter needs its Prandtl exponent (0.4 rods, 0.3 SG tube side)");
  expects(o.nu_laminar > 0 && std::isfinite(o.nu_laminar), "heat::NusseltOptions: Nu_lam > 0");
  expects(o.re_laminar > 0 && o.re_turbulent > o.re_laminar && std::isfinite(o.re_turbulent),
          "heat::NusseltOptions: 0 < re_laminar < re_turbulent");
  expects(o.correlation != TurbulentCorrelation::gnielinski || o.re_laminar > 1000,
          "heat::NusseltOptions: Gnielinski needs re_laminar > 1000");
}

/// Turbulent Nusselt number Nu_turb(Re, Pr) of the named correlation.
template <class S>
[[nodiscard]] S nusselt_turbulent(const S& Re, const S& Pr, const NusseltOptions& o) {
  if (o.correlation == TurbulentCorrelation::dittus_boelter)
    return s_pow(Re, 0.8) * s_pow(Pr, o.prandtl_exponent) * 0.023;
  const S lf = s_log(Re) * 0.79 - 1.64;
  const S f8 = S(1.0) / (lf * lf * 8.0);
  return f8 * (Re - 1000.0) * Pr / (S(1.0) + s_sqrt(f8) * 12.7 * (s_pow(Pr, 2.0 / 3.0) - 1.0));
}

/// Single-phase Nusselt number for Re >= 0, Pr > 0, any scalar S (exported for the T9
/// closures, T9-D2, which evaluate it at the phase velocities):
///   Nu = (1 - s) Nu_lam + s Nu_turb(Re, Pr),  s = S7(gamma),
///   gamma = clamp((Re - re_laminar) / (re_turbulent - re_laminar), 0, 1),
/// with S7 the septic smoothstep 35g^4 - 84g^5 + 70g^6 - 20g^7, whose first three
/// derivatives vanish at both ends: Nu is C^3 in Re on Re >= 0, and Nu(0) = Nu_lam > 0
/// (T9 needs C^1 and a positive laminar limit). Nu is non-decreasing in Re when
/// Nu_turb(re_laminar, Pr) >= Nu_lam and Nu_turb is non-decreasing on the band; check_nusselt
/// verifies both. Inside the band the turbulent correlation is evaluated below its validity
/// range (Dittus-Boelter below Re = 10^4, Gnielinski below 3000). Blending the constant
/// Nu_lam with Nu_turb at the current Re is a deliberate deviation from Gnielinski (2013),
/// who interpolates linearly between fixed end values (C^0, rejected for Newton; ADR 0032 §2).
template <class S>
[[nodiscard]] S nusselt(const S& Re, const S& Pr, const NusseltOptions& o) {
  const real g = (value(Re) - o.re_laminar) / (o.re_turbulent - o.re_laminar);
  if (g <= 0) return S(o.nu_laminar);
  const S nt = nusselt_turbulent(Re, Pr, o);
  if (g >= 1) return nt;
  const S gs = (Re - o.re_laminar) / (o.re_turbulent - o.re_laminar);
  const S g4 = gs * gs * gs * gs;
  const S s = g4 * (S(35.0) - gs * 84.0 + gs * gs * 70.0 - gs * gs * gs * 20.0);
  return (S(1.0) - s) * o.nu_laminar + s * nt;
}

/// Result of the monotonicity check of the blended Nusselt number (D32 §2).
struct NusseltCheck {
  bool monotone = false;  ///< dNu/dRe >= 0 at every sample and Nu_turb(re_laminar) >= Nu_lam
  real min_margin = 0;    ///< min over Pr of Nu_turb(re_laminar, Pr) - Nu_lam
  real min_slope = 0;     ///< min over the samples of dNu/dRe around and inside the band
  real pr_lo = 0, pr_hi = 0;
};

/// Checks that the blended Nu does not decrease with Re over the Prandtl range [pr_lo, pr_hi]
/// of the fluid: the margin Nu_turb(re_laminar, Pr) - Nu_lam, and dNu/dRe (exact, dual
/// numbers) on a grid of 33 log-spaced Prandtl numbers times 257 Reynolds numbers that covers
/// the band and 1/8 of its width on either side.
[[nodiscard]] inline NusseltCheck check_nusselt(const NusseltOptions& o, real pr_lo, real pr_hi) {
  validate(o);
  expects(pr_lo > 0 && pr_hi >= pr_lo, "heat::check_nusselt: 0 < pr_lo <= pr_hi");
  NusseltCheck c;
  c.pr_lo = pr_lo;
  c.pr_hi = pr_hi;
  c.min_margin = std::numeric_limits<real>::infinity();
  c.min_slope = std::numeric_limits<real>::infinity();
  constexpr int npr = 32, nre = 256;
  for (int i = 0; i <= npr; ++i) {
    const real Pr = pr_lo * std::pow(pr_hi / pr_lo, static_cast<real>(i) / npr);
    c.min_margin = std::min(c.min_margin, nusselt_turbulent(o.re_laminar, Pr, o) - o.nu_laminar);
    for (int j = 0; j <= nre; ++j) {
      dual<1> Re(o.re_laminar + (o.re_turbulent - o.re_laminar) * (static_cast<real>(j) / nre * 1.25 - 0.125));
      Re.d[0] = 1;
      c.min_slope = std::min(c.min_slope, nusselt(Re, dual<1>(Pr), o).d[0]);
    }
  }
  c.monotone = c.min_margin >= 0 && c.min_slope >= 0;
  return c;
}

/// Single-phase forced convection to liquid in a channel of hydraulic diameter D_h:
///   q'' = F h (T_s - T_f),  h = Nu(Re, Pr) lambda / D_h,  Re = rho |u| D_h / mu,
///   Pr = mu c_p / lambda,
/// with Nu the free function `nusselt` and its declared options. F is a user multiplier
/// (rod-bundle factor, default 1). Properties at the bulk liquid state. The APR1400 model uses
/// Dittus-Boelter with n = 0.4 on the fuel rods and 0.3 on the primary side of the steam
/// generator tubes; Gnielinski is the sensitivity case (assumption U31, D32 §1).
///
/// Construction checks the monotonicity of Nu over the Prandtl range of the fluid and throws
/// if it fails; the result is kept in monotonicity() and printed by report().
class LiquidConvection final : public ClosureT<LiquidConvection> {
public:
  struct Options {
    real hydraulic_diameter = 0;
    NusseltOptions nusselt{};
    real multiplier = 1.0;
    /// Prandtl range of the fluid for the monotonicity check. Default: liquid water at
    /// 275-620 K and 0.1-20 MPa has Pr = 0.81-12.6 (IF97 with the IAPWS transport
    /// properties); the default range is that interval widened.
    real prandtl_min = 0.7, prandtl_max = 14.0;
  };

  LiquidConvection(const eos::surrogate_a::entropy_eos& eos, Options o) : eos_(eos), o_(o) {
    expects(o.hydraulic_diameter > 0, "LiquidConvection: hydraulic diameter > 0");
    check_ = check_nusselt(o_.nusselt, o_.prandtl_min, o_.prandtl_max);
    expects(check_.monotone, "LiquidConvection: Nu decreases with Re for these options (D32 §2)");
  }
  [[nodiscard]] std::size_t num_inputs() const override { return 3; }
  [[nodiscard]] const Options& options() const noexcept { return o_; }
  [[nodiscard]] const NusseltCheck& monotonicity() const noexcept { return check_; }

  /// Run-report line: the declared inputs of the closure and the monotonicity check.
  [[nodiscard]] std::string report() const {
    const NusseltOptions& n = o_.nusselt;
    std::string corr = to_string(n.correlation);
    if (n.correlation == TurbulentCorrelation::dittus_boelter) {
      char e[32];
      std::snprintf(e, sizeof e, " (n = %.3g)", n.prandtl_exponent);
      corr += e;
    }
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "LiquidConvection: D_h = %.6g m, correlation %s, Nu_lam = %.6g, transition Re %.6g-%.6g, "
                  "multiplier %.6g; Nu non-decreasing in Re for Pr in [%.3g, %.3g]: %s "
                  "(margin Nu_turb(Re_lam) - Nu_lam = %.4g, min dNu/dRe = %.3g)",
                  o_.hydraulic_diameter, corr.c_str(), n.nu_laminar, n.re_laminar, n.re_turbulent, o_.multiplier,
                  check_.pr_lo, check_.pr_hi, check_.monotone ? "yes" : "NO", check_.min_margin, check_.min_slope);
    return buf;
  }

  /// Heat transfer coefficient h (W/(m^2 K)) of the liquid state y.
  template <class S>
  [[nodiscard]] S htc(std::span<const S> y) const {
    const LiquidState<S> L = liquid_state<S>(eos_, y);
    if (!L.valid) return S(std::numeric_limits<real>::quiet_NaN());
    return nusselt(reynolds(L), L.mu * L.cp / L.lambda, o_.nusselt) * L.lambda / o_.hydraulic_diameter *
           o_.multiplier;
  }
  template <class S>
  [[nodiscard]] S reynolds(const LiquidState<S>& L) const {
    return L.rho * s_abs(L.u) * o_.hydraulic_diameter / L.mu;
  }

  template <class S>
  [[nodiscard]] WallFlux<S> flux(const S& Ts, std::span<const S> y, real) const {
    const LiquidState<S> L = liquid_state<S>(eos_, y);
    WallFlux<S> f;
    if (!L.valid) {
      f.to_liquid = S(std::numeric_limits<real>::quiet_NaN());
      return f;
    }
    const S h = nusselt(reynolds(L), L.mu * L.cp / L.lambda, o_.nusselt) * L.lambda / o_.hydraulic_diameter *
                o_.multiplier;
    f.to_liquid = h * (Ts - L.T);
    return f;
  }

private:
  const eos::surrogate_a::entropy_eos& eos_;
  Options o_;
  NusseltCheck check_;
};

}  // namespace stdg::heat
