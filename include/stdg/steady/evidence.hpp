#pragma once
// Results file of the steady-state driver in the format of the WP-ACC acceptance checker
// (app/apr1400/validation/acceptance.md, PR #111; D28 decision 5): quantities, calibrated
// parameters, and the section 4.4 evidence (certificate status and figures; null-transient
// duration, reference times, slab size, time degree, largest visible growth rate, slabs,
// initial-guess returns, drift per quantity). Numbers are written with 17 significant digits;
// a non-finite number is written as null (JSON has no infinity).

#include <string>
#include <utility>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/steady/driver.hpp"
#include "stdg/steady/null_transient.hpp"

namespace stdg::steady {

struct CalibratedValue {
  std::string id;
  real value = 0;
  bool admissible = false;
};

struct Evidence {
  std::string gate;  ///< "M1", "M2" or empty (then --gate decides)
  std::vector<std::pair<std::string, real>> quantities;
  std::vector<CalibratedValue> calibrated;
  Certificate certificate;
  NullTransientReport null_transient;
  /// loop_transit, fuel_rod (and sg_secondary_residence at M2), in s.
  std::vector<std::pair<std::string, real>> reference_times;
};

/// The calibrated values of a driver's parameters with their admissibility (D28).
[[nodiscard]] std::vector<CalibratedValue> calibrated_values(const std::vector<Parameter>& params);

[[nodiscard]] std::string to_json(const Evidence& ev);
/// Write to_json(ev) to `path`; throws std::runtime_error if the file cannot be written.
void write_json(const Evidence& ev, const std::string& path);

}  // namespace stdg::steady
