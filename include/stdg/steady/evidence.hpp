#pragma once
// Results file of the steady-state driver in the format of the WP-ACC acceptance checker
// (app/apr1400/validation/acceptance.md, PR #111; D28 decision 5): quantities, calibrated
// parameters, and the section 4.4 evidence (certificate status and figures; null-transient
// duration, reference times, slab size, time degree, largest visible growth rate, slabs,
// initial-guess returns, drift per quantity). Numbers are written with 17 significant digits;
// a non-finite number is written as null, which means "not available" (D48; JSON has no
// infinity).
//
// Certificate status (D48, D28 section 5): only certified, not_certified and stalled are
// written. A certificate with any other status, or none (calls == 0: no certificate solve was
// made, e.g. a failed continuation or an unsolvable calibration), is written not_certified;
// with calls == 0 its max_scaled_residual is null. The driver outcome itself (Status, including
// failed and unsolvable) goes to the top-level member "solver_report", with the D26 section 4
// report (D47): relative smallest pivots per pipe and of the Schur complement, Krylov
// iterations per Newton iteration, and lambda with its bound (D46). The checker reads no
// top-level member other than gate, quantities, calibrated and steady_state.

#include <limits>
#include <optional>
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
  /// Absent: written as null ("not available", D48), e.g. for a run with no certified state.
  std::optional<NullTransientReport> null_transient;
  /// loop_transit, fuel_rod (and sg_secondary_residence at M2), in s.
  std::vector<std::pair<std::string, real>> reference_times;
  /// Driver outcome of the run (any Status); written to solver_report.outcome only.
  std::optional<Status> outcome;
  /// D26 section 4 report of stage 2 (CalibrationReport::stage2_pivots, counts); empty
  /// (available = false, NaN) if there was no stage 2.
  PivotReport stage2_pivots;
  real stage2_krylov_per_newton = std::numeric_limits<real>::quiet_NaN();
};

/// The certificate status the results file carries for `c` (D48).
[[nodiscard]] const char* evidence_status(const Certificate& c) noexcept;

/// The calibrated values of a driver's parameters with their admissibility (D28).
[[nodiscard]] std::vector<CalibratedValue> calibrated_values(const std::vector<Parameter>& params);

[[nodiscard]] std::string to_json(const Evidence& ev);
/// Write to_json(ev) to `path`; throws std::runtime_error if the file cannot be written.
void write_json(const Evidence& ev, const std::string& path);

}  // namespace stdg::steady
