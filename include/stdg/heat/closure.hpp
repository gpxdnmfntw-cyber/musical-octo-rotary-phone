#pragma once
// Wall heat-transfer closures: the outward heat flux density q''(T_s, fluid state, t) at a
// heat-structure surface. Owner: WP-HS (issue #96).
//
// A closure is evaluated once per (station, surface, time node) and the same value feeds the
// wall residual and the fluid energy source (T5 Prop. 9.1). It returns the flux split by
// destination (WallFlux), so that boiling closures (subcooled / saturated nucleate boiling,
// CHF, film boiling: L5b) plug into the same interface: the wall sees the total, the fluid
// assigns `to_liquid`, `to_vapour` to the phase energy equations and `to_interface` to the
// evaporation rate Gamma_w = to_interface * P_s / h_lv (fluid side). Only single-phase liquid
// convection is implemented here.
//
// Fluid inputs y (num_inputs() values per time node) are provided by the fluid component
// through a FluidPort (heat/coupling.hpp). For the liquid closure y = (rho, rho u, rho E) of
// the liquid phase per unit volume (kg/m^3, kg/(m^2 s), J/m^3).

#include <cmath>
#include <functional>
#include <limits>
#include <span>

#include "stdg/eos/surrogate_a/surrogate_a.hpp"
#include "stdg/heat/scalar.hpp"
#include "stdg/heat/water_transport.hpp"

namespace stdg::heat {

/// Number of directions of the dual numbers used for Jacobian columns.
inline constexpr std::size_t jac_chunk = 8;
using dual1 = dual<1>;
using dualc = dual<jac_chunk>;

/// Heat flux density leaving the wall (W/m^2), split by destination.
template <class S>
struct WallFlux {
  S to_liquid{0.0}, to_vapour{0.0}, to_interface{0.0};
  [[nodiscard]] S total() const { return to_liquid + to_vapour + to_interface; }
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
  L.mu = water::viscosity(L.rho, L.T);
  L.lambda = water::conductivity(water::ThermoInputs<S>{L.rho, L.T, L.cp, L.cv, L.drho_dp_T});
  L.valid = value(L.cv) > 0 && value(dpdrho_T) > 0;
  return L;
}

/// Turbulent correlation of the liquid closure.
///
/// Provenance (see docs/heat.md, "Sources"): the formulas are the forms commonly reproduced
/// in heat-transfer texts. Bibliographic data checked against Crossref:
///   R.H.S. Winterton, Where did the Dittus and Boelter equation come from?, Int. J. Heat
///   Mass Transfer 41 (1998) 809-810, doi:10.1016/S0017-9310(97)00177-4;
///   V. Gnielinski, On heat transfer in tubes, Int. J. Heat Mass Transfer 63 (2013) 134-140,
///   doi:10.1016/j.ijheatmasstransfer.2013.04.015 (transition interpolation between
///   Re = 2300 and 10^4).
/// The text of these papers was NOT read for this implementation (paywalled); the
/// coefficients below are the standard ones and are flagged for verification in the PR.
/// Nu_lam = 48/11 is the analytic value for fully developed laminar flow in a circular tube
/// with uniform wall heat flux (derivable in closed form; no citation used).
enum class TurbulentCorrelation {
  dittus_boelter,  ///< Nu = 0.023 Re^0.8 Pr^n
  gnielinski,      ///< Nu = (f/8)(Re - 1000) Pr / (1 + 12.7 sqrt(f/8)(Pr^(2/3) - 1)), f = (0.79 ln Re - 1.64)^-2
};

/// Single-phase forced convection to liquid in a channel of hydraulic diameter D_h:
///   q'' = F h (T_s - T_f),  h = Nu lambda / D_h,  Re = rho |u| D_h / mu,  Pr = mu c_p / lambda,
///   Nu = (1 - s) Nu_lam + s Nu_turb(Re, Pr),  s = S7(gamma),
///   gamma = clamp((Re - 2300) / (10^4 - 2300), 0, 1),
/// with Nu_lam = 48/11 and S7 the septic smoothstep 35g^4 - 84g^5 + 70g^6 - 20g^7 (C^3 at both
/// ends, the ramp of the EOS surrogate tables), so that Nu is C^3 in the state; Gnielinski
/// (2013) interpolates linearly in gamma between the same bounds (C^0); the smooth blend is
/// our choice (Newton needs a continuous Jacobian). F is a user multiplier (rod-bundle
/// factor, default 1). Properties at the bulk liquid state.
class LiquidConvection final : public ClosureT<LiquidConvection> {
public:
  struct Options {
    real hydraulic_diameter = 0;
    TurbulentCorrelation correlation = TurbulentCorrelation::dittus_boelter;
    real prandtl_exponent = 0.4;  ///< Dittus-Boelter: 0.4 fluid heated, 0.3 fluid cooled
    real multiplier = 1.0;
  };
  static constexpr real re_laminar = 2300.0, re_turbulent = 1.0e4, nu_laminar = 48.0 / 11.0;

  LiquidConvection(const eos::surrogate_a::entropy_eos& eos, Options o) : eos_(eos), o_(o) {
    expects(o.hydraulic_diameter > 0, "LiquidConvection: hydraulic diameter > 0");
  }
  [[nodiscard]] std::size_t num_inputs() const override { return 3; }
  [[nodiscard]] const Options& options() const noexcept { return o_; }

  /// Heat transfer coefficient h (W/(m^2 K)) of the liquid state y.
  template <class S>
  [[nodiscard]] S htc(std::span<const S> y) const {
    const LiquidState<S> L = liquid_state<S>(eos_, y);
    if (!L.valid) return S(std::numeric_limits<real>::quiet_NaN());
    return nusselt(reynolds(L), L.mu * L.cp / L.lambda) * L.lambda / o_.hydraulic_diameter *
           o_.multiplier;
  }
  template <class S>
  [[nodiscard]] S reynolds(const LiquidState<S>& L) const {
    return L.rho * s_abs(L.u) * o_.hydraulic_diameter / L.mu;
  }
  /// Blended Nusselt number.
  template <class S>
  [[nodiscard]] S nusselt(const S& Re, const S& Pr) const {
    const real g = (value(Re) - re_laminar) / (re_turbulent - re_laminar);
    if (g <= 0) return S(nu_laminar);
    const S nt = turbulent(Re, Pr);
    if (g >= 1) return nt;
    const S gs = (Re - re_laminar) / (re_turbulent - re_laminar);
    const S g4 = gs * gs * gs * gs;
    const S s = g4 * (S(35.0) - gs * 84.0 + gs * gs * 70.0 - gs * gs * gs * 20.0);
    return (S(1.0) - s) * nu_laminar + s * nt;
  }
  template <class S>
  [[nodiscard]] S turbulent(const S& Re, const S& Pr) const {
    if (o_.correlation == TurbulentCorrelation::dittus_boelter)
      return s_pow(Re, 0.8) * s_pow(Pr, o_.prandtl_exponent) * 0.023;
    const S lf = s_log(Re) * 0.79 - 1.64;
    const S f8 = S(1.0) / (lf * lf * 8.0);
    return f8 * (Re - 1000.0) * Pr / (S(1.0) + s_sqrt(f8) * 12.7 * (s_pow(Pr, 2.0 / 3.0) - 1.0));
  }

  template <class S>
  [[nodiscard]] WallFlux<S> flux(const S& Ts, std::span<const S> y, real) const {
    const LiquidState<S> L = liquid_state<S>(eos_, y);
    WallFlux<S> f;
    if (!L.valid) {
      f.to_liquid = S(std::numeric_limits<real>::quiet_NaN());
      return f;
    }
    const S h = nusselt(reynolds(L), L.mu * L.cp / L.lambda) * L.lambda / o_.hydraulic_diameter *
                o_.multiplier;
    f.to_liquid = h * (Ts - L.T);
    return f;
  }

private:
  const eos::surrogate_a::entropy_eos& eos_;
  Options o_;
};

}  // namespace stdg::heat
