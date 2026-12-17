#pragma once
// Water of the M1 model: the trial EOS, the viscosity of the wall friction and the wall-heat slot
// of the steam generator tubes (WP-S1, issue #89; ADR 0068 §4.4, ADR 0069 §3).
//
// EOS. Gate M1 is evaluated only with the EOS of P6 (#125 with the L2 gate: the choice between
// the candidates (A) and (B) on table format v1). Until it exists, trial solves use the runtime
// that is on the integration branch: candidate (B), the Helmholtz potential f(rho, T) of
// data/eos/if97_surrogate_B.txt (table format v1, generated from IAPWS-IF97, MIT) through
// stdg::eos::surrogate_b. WaterEos wraps it as the ThermalEos that jct::GenericThermo and the
// pipe laws need (pressure with second partials, e(rho, p), T(rho, e), s(rho, e)), and gives the
// slot the full state for any scalar (real, dual<n>, complex). A result with this EOS is a
// trial result: the gate report names the table by its file and SHA-256 and says that P6 is
// missing.
//
// Viscosity. mu(rho, T(rho, e)) of heat::water_transport (IAPWS R12-08 industrial surrogate of
// stdg::eos::transport), with partials in (rho, e) through the EOS partials of T.
//
// Tube wall slot. q'_w = -(number of tubes) q_tube(T_f, h_i, H): the series of apr1400::SgTubeWall
// (tube-side film of Dittus-Boelter with n = 0.3 by heat::nusselt, alloy 690 wall by its Kirchhoff
// integral, secondary coefficient H = theta_0 against the saturation temperature at F4). The
// slot's one field is the heated indicator of the element (1 inside the heated length, 0
// outside; the ends of the heated length are element breaks of the pipe). It takes the law's own
// EOS (dg::WallHeat) and is written once for real, dual<3>, dual<1> and std::complex<real>.

#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <cmath>
#include <memory>
#include <string>

#include "stdg/core.hpp"
#include "stdg/dg/euler_source_law.hpp"
#include "stdg/eos/surrogate_b/eos.hpp"
#include "stdg/eos/surrogate_b/euler_adapter.hpp"
#include "stdg/eos/surrogate_b/from_table.hpp"
#include "stdg/eos/table/table.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/euler/friction.hpp"
#include "stdg/heat/closure.hpp"
#include "stdg/jct/generic_thermo.hpp"
#include "walls.hpp"

namespace stdg::apr1400 {

/// Name of the closed-form stand-in (topology evidence only, never gate evidence).
inline constexpr const char* stiffened_gas_name = "stiffened-gas";

/// Parameters of the closed-form stand-in: a stiffened gas with a temperature,
///   p = (gamma-1) rho e - gamma p_inf,  T = (e - p_inf/rho)/c_v,  s = c_v ln(T rho^(1-gamma)),
/// with round numbers chosen so that water at 15.5 MPa and 573 K has about rho 726 kg/m3,
/// c about 1000 m/s and c_v 3.2 kJ/(kg K). It has the structure of the liquid (a smooth,
/// forward-evaluable, positive c_v and c^2) and no claim to its values.
struct StiffenedWater {
  real gamma = 1.392, p_inf = 5.05e8, cv = 3200.0;
};

/// The liquid phase of the trial table, loaded from a file of table format v1 (candidate B), or
/// the closed-form stand-in (path == stiffened_gas_name). Owns the table and the evaluator;
/// WaterEos refers to it, so it must outlive every EOS copy.
class WaterTable {
public:
  explicit WaterTable(const std::string& path) {
    if (path == stiffened_gas_name) return;
    table_ = std::make_unique<eos::table::table>(eos::table::load(path));
    phase_ = std::make_unique<eos::surrogate_b::converted_phase>(eos::surrogate_b::from_table(*table_, "liquid"));
    eos_ = std::make_unique<eos::surrogate_b::helmholtz_eos>(phase_->table);
  }
  WaterTable(const WaterTable&) = delete;
  WaterTable& operator=(const WaterTable&) = delete;
  [[nodiscard]] bool closed_form() const noexcept { return !eos_; }
  [[nodiscard]] const eos::surrogate_b::helmholtz_eos* eos() const noexcept { return eos_.get(); }
  [[nodiscard]] const eos::table::table& file() const noexcept { return *table_; }

private:
  std::unique_ptr<eos::table::table> table_;
  std::unique_ptr<eos::surrogate_b::converted_phase> phase_;
  std::unique_ptr<eos::surrogate_b::helmholtz_eos> eos_;
};

/// ThermalEos over the trial table (copyable: two pointers), or over the closed-form stand-in.
class WaterEos {
public:
  /// D17 count of one evaluation (declared a priori, ADR 0052): the order-3 jet of the tensor
  /// series of one patch (about 300 coefficient pairs, a few operations each, times the jet
  /// entries) and the inner Newton solve of T(rho, e) (at most about 6 order-2 evaluations).
  /// The closed-form stand-in is declared with the same count (conservative: a larger gamma_n).
  static constexpr long operation_count = 20000;

  /// Only so that a pipe law can be default-constructed before its EOS is assigned (the
  /// network's laws are built from a factory); an unassigned instance must not be evaluated.
  WaterEos() noexcept = default;
  explicit WaterEos(const WaterTable& t) noexcept : eos_(t.eos()) {}

  [[nodiscard]] euler::eos_point pressure(real rho, real e) const noexcept {
    if (!eos_) {
      euler::eos_point q{};
      const real g1 = sg_.gamma - 1;
      q.p = g1 * rho * e - sg_.gamma * sg_.p_inf;
      q.p_rho = g1 * e;
      q.p_e = g1 * rho;
      q.p_rhoe = g1;
      q.status = rho > 0 && std::isfinite(e) && q.p + sg_.p_inf > 0 ? euler::eos_status::in_table
                                                                    : euler::eos_status::invalid;
      return q;
    }
    return eos::surrogate_b::detail::to_eos_point(eos_->eval(rho, e));
  }
  [[nodiscard]] real internal_energy(real rho, real p) const {
    if (!eos_) return (p + sg_.gamma * sg_.p_inf) / ((sg_.gamma - 1) * rho);
    return eos_->internal_energy(rho, p);
  }
  [[nodiscard]] real temperature(real rho, real e) const noexcept {
    if (!eos_) return (e - sg_.p_inf / rho) / sg_.cv;
    return eos_->temperature(rho, e).T;
  }
  [[nodiscard]] real entropy(real rho, real e) const noexcept {
    if (!eos_) return sg_.cv * std::log(temperature(rho, e) * std::pow(rho, 1 - sg_.gamma));
    return eos_->eval(rho, e).s;
  }
  /// Full state at (rho, e) for any scalar S (real, dual<n>, std::complex<real>); the closed-form
  /// stand-in fills the fields that the wall slot and the viscosity read.
  template <class S>
  [[nodiscard]] eos::surrogate_b::state<S> state(const S& rho, const S& e) const noexcept {
    if (eos_) return eos_->eval(rho, e);
    eos::surrogate_b::state<S> r;
    const real g1 = sg_.gamma - 1;
    r.rho = rho;
    r.e = e;
    r.p = S(g1) * rho * e - S(sg_.gamma * sg_.p_inf);
    r.p_rho = S(g1) * e;
    r.p_e = S(g1) * rho;
    r.T = (e - S(sg_.p_inf) / rho) / S(sg_.cv);
    r.T_e = S(1.0 / sg_.cv);
    r.T_rho = S(sg_.p_inf / sg_.cv) / (rho * rho);
    r.cv = S(sg_.cv);
    r.c2 = r.p_rho + r.p * r.p_e / (rho * rho);
    const real rv = heat::value(rho), ev = heat::value(e);
    r.st = rv > 0 && heat::value(r.p) + sg_.p_inf > 0 && std::isfinite(ev) ? eos::surrogate_b::status::in_table
                                                                             : eos::surrogate_b::status::invalid;
    return r;
  }
  [[nodiscard]] const eos::surrogate_b::helmholtz_eos& base() const noexcept { return *eos_; }
  [[nodiscard]] bool closed_form() const noexcept { return !eos_; }

private:
  const eos::surrogate_b::helmholtz_eos* eos_ = nullptr;
  StiffenedWater sg_{};
};
static_assert(euler::Eos<WaterEos>);
static_assert(jct::ThermalEos<WaterEos>);

/// Dynamic viscosity of water at (rho, e) with partials, for the wall friction (WP-FRIC).
struct WaterViscosity {
  WaterEos eos{};
  [[nodiscard]] euler::viscosity_point viscosity(real rho, real e) const {
    using D = euler::dual<2>;
    const auto st = eos.state<D>(D::variable(rho, 0), D::variable(e, 1));
    euler::viscosity_point r;
    if (st.st == eos::surrogate_b::status::invalid) {
      r.status = euler::eos_status::invalid;
      return r;
    }
    const D mu = heat::water_transport().viscosity(D::variable(rho, 0), st.T);
    r.mu = mu.v;
    r.mu_rho = mu.d[0];
    r.mu_e = mu.d[1];
    r.status = mu.v > 0 && std::isfinite(mu.v) ? euler::eos_status::in_table : euler::eos_status::invalid;
    return r;
  }
};
static_assert(euler::Viscosity<WaterViscosity>);

/// The wall-heat slot of the steam generator tubes (ADR 0069 §3). Fields: the heated indicator.
/// Parameters: H_SECONDARY [kW/(m^2 K), the unit of the registry; multiplied by 1000 here].
struct TubeWallSlot {
  static constexpr std::size_t n_fields = 1;
  static constexpr std::size_t n_params = 1;
  /// Fluid state and its transport (about 400 with the surrogates), the Nusselt blend (60) and
  /// the closed-form series (50); the EOS evaluation is counted in the law's EOS count.
  static constexpr long operation_count = 600;

  const SgTubeWall* wall = nullptr;
  heat::NusseltOptions nusselt{};
  real hydraulic_diameter = 0;  ///< tube inside diameter D_h (m)

  template <class E, class X>
  [[nodiscard]] X heat(const E& eos, const std::array<X, 3>& q, const dg::PipePoint& g, const dg::svec<1>& f,
                       const std::array<X, 1>& th) const {
    if (f[0] == 0) return X(0.0);
    const X nan = X(std::numeric_limits<real>::quiet_NaN());
    const X rho = q[0] / g.area, u = q[1] / q[0];
    const X e = q[2] / q[0] - u * u * 0.5;
    const auto st = eos.template state<X>(rho, e);
    if (st.st == eos::surrogate_b::status::invalid) return nan;
    const X T = st.T;
    const X cv = X(1.0) / st.T_e;
    const X dpdrho_T = st.p_rho - st.p_e * st.T_rho / st.T_e;
    if (!(value_of(cv) > 0 && value_of(dpdrho_T) > 0)) return nan;
    const X cp = cv * st.c2 / dpdrho_T;
    const heat::WaterTransport& w = heat::water_transport();
    const X mu = w.viscosity(rho, T);
    const X lambda =
        w.conductivity(eos::transport::iapws::basic_thermo_inputs<X>{rho, T, cp, cv, X(1.0) / dpdrho_T, mu});
    const X Re = rho * heat::s_abs(u) * hydraulic_diameter / mu;
    const X Pr = mu * cp / lambda;
    const X h = heat::nusselt(Re, Pr, nusselt) * lambda / hydraulic_diameter;
    const auto s = wall->series(T, h, th[0] * 1000.0);
    return -(s.q_tube * wall->bundle().tubes);
  }

private:
  template <class S>
  static real value_of(const S& s) noexcept {
    return heat::value(s);
  }
};

}  // namespace stdg::apr1400
