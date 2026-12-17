#pragma once
// The homologous pump as the model of a pump node of jct::EulerNetwork (P2, issue #167;
// ADR 0068 §3, ADR 0031 §5 to §8 as amended by ADR 0063; T6 §8.4). WP-PUMP owns this coupling.
//
// The pump node is a volume node of the network (ADR 0065): its mass and energy balances, the
// condensed star states of its two ports and the port fluxes are those of every volume node
// (jct/network.hpp). The pump enters at two places only, both evaluated here:
//   * row (M) of the discharge port receives the pressure rise  rho_J g H(a, v),
//   * the energy balance of the node receives the hydraulic power  tau_hyd omega,
// with a = omega/omega_R, v = Q/Q_R and Q = mdot_d/rho_J, mdot_d the outward mass flow of the
// discharge port from that port's own star state (ADR 0031 §5), so that the power the head row
// delivers is rho_J g H Q exactly; tau_hyd = tau_R (rho_J/rho_R) r^2 W_B (§6). The friction
// torque acts on the shaft only and does not enter the fluid (§7). The speed is prescribed
// (M1, M2). The shaft row (speed as a node unknown, I d omega/dt = tau_m - tau_hyd - tau_fr,
// a field of its own, ADR 0064 §4) follows before RT1; the derivatives in omega are already
// part of the jets.
//
// The functions below are written once, templated on the scalar (real, euler::dual,
// std::complex for the complex-step tests); the jets of jct::PumpWork are their dual<3>
// evaluation. g is PumpModel::gravity (standard gravity by default): the head in metres is
// converted with it whatever the gravity vector of the network (zero in some tests).
//
// Curves (D30, ADR 0031 §1 and §8, ADR 0053 §2): a `pump` statement names its curves by a key
// (`curves=<key>`); the run maps the key to the user's table, fitted at the run's degree M
// (no default M), and passes the fitted series here. Nothing is read or fitted in a residual.
//
// Real time (ADR 0052 §4): every evaluation is explicit, two Chebyshev series of degree M and
// a fixed number of further operations; operation_count() declares it.

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>

#include "stdg/core.hpp"
#include "stdg/euler/dual.hpp"
#include "stdg/jct/pump_work.hpp"
#include "stdg/net/network.hpp"
#include "stdg/net/timeseries.hpp"
#include "stdg/pump/pump.hpp"

namespace stdg::pump {

/// Pressure rise rho g H [Pa] at outward discharge mass flow mdot, node density rho, speed omega.
template <class T>
[[nodiscard]] T pressure_rise(const PumpModel& m, const T& mdot, const T& rho, const T& omega) {
  const T a = omega / m.rated.speed;
  const T v = mdot / (rho * m.rated.flow);
  return m.gravity * rho * m.head(a, v);
}

/// Hydraulic power tau_hyd omega [W] delivered to the fluid.
template <class T>
[[nodiscard]] T hydraulic_power(const PumpModel& m, const T& mdot, const T& rho, const T& omega) {
  const T a = omega / m.rated.speed;
  const T v = mdot / (rho * m.rated.flow);
  return m.hydraulic_torque(a, v, rho) * omega;
}

/// A homologous pump with prescribed speed, as the model of a network pump node.
class NetworkPump final : public jct::PumpWork {
public:
  NetworkPump(PumpModel model, net::TimeSeries speed) : model_(std::move(model)), speed_(std::move(speed)) {
    expects(model_.rated.head > 0 && model_.rated.flow > 0 && model_.rated.speed > 0 && model_.rated.density > 0 &&
                model_.rated.torque > 0,
            "NetworkPump: rated data must be positive");
    expects(model_.head_curve.degree() > 0 && model_.torque_curve.degree() > 0, "NetworkPump: curves required");
  }
  [[nodiscard]] real speed(real t) const override { return speed_.value(t); }
  [[nodiscard]] jct::WorkJet pressure_rise(real mdot, real rho, real omega) const override {
    return jet([this](const D3& x, const D3& r, const D3& w) { return pump::pressure_rise(model_, x, r, w); }, mdot,
               rho, omega);
  }
  [[nodiscard]] jct::WorkJet power(real mdot, real rho, real omega) const override {
    return jet([this](const D3& x, const D3& r, const D3& w) { return hydraulic_power(model_, x, r, w); }, mdot, rho,
               omega);
  }
  /// Two Chebyshev series of degree M (value and the series of O, Clenshaw: 3 operations per
  /// term each) and about 40 operations for r, the Suter point and the scalings.
  [[nodiscard]] long operation_count() const override {
    const auto M = static_cast<long>(std::max(model_.head_curve.degree(), model_.torque_curve.degree()));
    return 6 * (M + 1) + 40;
  }
  [[nodiscard]] const PumpModel& model() const noexcept { return model_; }

private:
  using D3 = euler::dual<3>;
  template <class F>
  static jct::WorkJet jet(F&& f, real mdot, real rho, real omega) {
    const D3 y = f(D3::variable(mdot, 0), D3::variable(rho, 1), D3::variable(omega, 2));
    return {y.v, y.d[0], y.d[1], y.d[2]};
  }
  PumpModel model_;
  net::TimeSeries speed_;
};

/// Head and torque curves of one `curves=` key, fitted by the run from the user's table.
struct PumpCurves {
  HomologousCurve head;    ///< W_H
  HomologousCurve torque;  ///< W_B
};

/// Rated data of a `pump` statement: H_R, Q_R, omega_R, rho_R and tau_R, or eta_R with
/// tau_R = rho_R g H_R Q_R / (eta_R omega_R) (ADR 0031 §6). The inertia is not used with a
/// prescribed speed and is left zero.
[[nodiscard]] inline RatedData rated_from_node(const net::Node& n, real g = standard_gravity) {
  auto get = [&](const char* k) {
    const auto it = n.params.find(k);
    if (it == n.params.end() || !it->second.is_constant())
      throw contract_violation("pump '" + n.name + "': " + k + "=<number> required");
    return it->second.value(0);
  };
  RatedData r;
  r.head = get("H_R");
  r.flow = get("Q_R");
  r.speed = get("omega_R");
  r.density = get("rho_R");
  r.torque = n.params.count("tau_R") ? get("tau_R") : r.density * g * r.head * r.flow / (get("eta_R") * r.speed);
  return r;
}

/// The factory for jct::NetworkOptions::pump_model: the pump statement's key selects its
/// curves; rated data and the speed series come from the statement. An unknown key is an
/// input error naming the pump and the key.
[[nodiscard]] inline std::function<std::shared_ptr<const jct::PumpWork>(const net::Node&)> network_pump_model(
    std::map<std::string, PumpCurves> curves, real gravity = standard_gravity) {
  return [curves = std::move(curves), gravity](const net::Node& n) -> std::shared_ptr<const jct::PumpWork> {
    const auto it = curves.find(n.curves);
    if (it == curves.end())
      throw contract_violation("pump '" + n.name + "': no curves for key '" + n.curves + "' were supplied");
    const auto sp = n.params.find("speed");
    if (sp == n.params.end()) throw contract_violation("pump '" + n.name + "': speed=<series> required");
    PumpModel m;
    m.rated = rated_from_node(n, gravity);
    m.head_curve = it->second.head;
    m.torque_curve = it->second.torque;
    m.gravity = gravity;
    return std::make_shared<NetworkPump>(std::move(m), sp->second);
  };
}

}  // namespace stdg::pump
