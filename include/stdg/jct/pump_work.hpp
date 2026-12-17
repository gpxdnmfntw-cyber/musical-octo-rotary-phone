#pragma once
// The interface through which a pump model acts on a pump node of the network (P2, issue
// #167; ADR 0068 §3, ADR 0031 §5 to §7 as amended by ADR 0063; T6 §8.4).
//
// stdg::jct holds no pump formula (ADR 0068 §3.1). A pump node of EulerNetwork is a volume
// node (ADR 0065) whose discharge port carries a pressure rise in its row (M) and whose energy
// balance receives the hydraulic power. Both are functions of
//     mdot   the outward mass flow of the discharge port, n A rho^ u* (all paths), from that
//            port's own star state, so that Q = mdot/rho_J (ADR 0031 §5),
//     rho    the node density rho_J,
//     omega  the shaft speed (prescribed now; a node unknown with the shaft row later),
// and are returned as first-order jets: the value and its three partial derivatives at the
// point. The network lifts a jet to its own scalar type (real, euler::dual, complex step) with
// lift2 of jct/scalar.hpp (lift_work below; omega is a constant of the slab in speed mode). This is the convention by which non-rational functions, the
// homologous Chebyshev series among them, already enter the kernels (jct/scalar.hpp,
// pump/scalar.hpp): a dual number gets the exact first derivatives and a complex step resolves
// exactly the first order, so the Jacobian of the network stays exact.
//
// The model behind the interface is supplied by stdg::pump (pump/network_pump.hpp), written
// with scalar-templated functions of (mdot, rho, omega); WP-PUMP owns it.
//
// Real time (ADR 0052 §4, ADR 0053 §2): an implementation is an explicit function with a fixed
// operation count (operation_count(), the n of gamma_n for its value), never an iteration.

#include <memory>

#include "stdg/core.hpp"
#include "stdg/jct/scalar.hpp"

namespace stdg::jct {

/// Value and first partial derivatives of a pump quantity at (mdot, rho, omega).
struct WorkJet {
  real value = 0;
  real d_mdot = 0;
  real d_rho = 0;
  real d_omega = 0;
};

class PumpWork {
public:
  virtual ~PumpWork() = default;
  /// Prescribed shaft speed omega(t) [rad/s] (speed mode of M1 and M2).
  [[nodiscard]] virtual real speed(real t) const = 0;
  /// Pressure rise rho_J g H [Pa] in row (M) of the discharge port.
  [[nodiscard]] virtual WorkJet pressure_rise(real mdot, real rho, real omega) const = 0;
  /// Hydraulic power tau_hyd omega [W] delivered to the fluid of the node.
  [[nodiscard]] virtual WorkJet power(real mdot, real rho, real omega) const = 0;
  /// Declared operation count of one evaluation of a value (D17 gamma_n).
  [[nodiscard]] virtual long operation_count() const = 0;
};

/// The jet as a function of scalar arguments mdot and rho at fixed omega (speed mode).
template <class T>
[[nodiscard]] inline T lift_work(const WorkJet& j, const T& mdot, const T& rho) {
  return lift2(j.value, j.d_mdot, j.d_rho, mdot, rho);
}

}  // namespace stdg::jct
