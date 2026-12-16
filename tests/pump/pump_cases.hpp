#pragma once
// Shared pump test data (WP-PUMP, #82).

#include <string>

#include "stdg/pump/node.hpp"

namespace stdg::pump::test_cases {

inline const std::string& data_file() {
  static const std::string f = std::string(STDG_PUMP_DATA) + "/veloso2015_pwr_homologous.txt";
  return f;
}

/// Pump model from the bundled table; rated data of an illustrative large PWR coolant pump
/// (round numbers of the right order, not APR1400 data), rated efficiency eta_R = 0.8.
inline PumpModel model(std::size_t M = 128) {
  const HomologousData d = read_homologous_tables(data_file());
  PumpModel m;
  m.rated.head = 100.0;
  m.rated.flow = 6.0;
  m.rated.speed = 125.0;
  m.rated.density = 750.0;
  m.rated.torque = m.rated.density * standard_gravity * m.rated.head * m.rated.flow / (0.8 * m.rated.speed);
  m.rated.inertia = 3000.0;
  m.friction = {0.01 * m.rated.torque, 0.01 * m.rated.torque};
  m.head_curve = fit_table(d.head, M).curve;
  m.torque_curve = fit_table(d.torque, M).curve;
  return m;
}

/// Liquid-like stiffened gas: the defaults of stdg::euler::stiffened_gas (gamma 4.4, p_inf 6e8 Pa).
inline StiffenedGas water() { return {4.4, 6.0e8, 0.0}; }

}  // namespace stdg::pump::test_cases
