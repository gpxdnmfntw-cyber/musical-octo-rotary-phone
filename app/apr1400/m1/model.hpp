#pragma once
// The M1 flow model as one object (WP-S1, issue #89; ADRs 0068 to 0071): primary.net built as a
// jct::EulerNetwork over dg::EulerSourceLaw (friction of WP-FRIC, the distributed form losses,
// the prescribed core heat rate of ADR 0069 §1 and the tube-wall slot of ADR 0069 §3), the trial
// EOS of water.hpp, the placeholder pump of primary.net (`dp=`, until P2 gets the INAC table,
// P7), and steady::NetworkSteady with the declared stagnant branches SURGE and UHP/UH (ADR 0070)
// on it. The seven class C parameters of the M1 column (targets.json) are the parameters of the
// steady system; the port loss coefficients are set through EulerNetwork::set_port_loss (D83) and
// the pipe-law parameters through the laws' theta storage.
//
// Parameter order of every theta: K_SG_PRIMARY, K_BYPASS, K_VESSEL_C1, K_VESSEL_C2, K_VESSEL_C3,
// K_VESSEL_C4, H_SECONDARY [kW/(m^2 K), the unit of the registry].

#include <memory>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "m1.hpp"
#include "stdg/solver/context.hpp"
#include "stdg/steady/driver.hpp"
#include "stdg/steady/evidence.hpp"
#include "stdg/steady/network_steady.hpp"

namespace stdg::apr1400 {

/// State of the fluid at a station of a pipe (SI), from the steady unknowns.
struct Station {
  real s = 0;    ///< arc length on the pipe (m)
  real rho = 0, u = 0, p = 0, T = 0, e = 0, h = 0;
  real mdot = 0;  ///< rho u A (kg/s) of the pipe (times its multiplicity: not applied)
  real A = 0, z = 0;
  real q_total() const { return p + 0.5 * rho * u * u; }  ///< p + rho u^2/2
};

/// The singular values of the solved system at a state (ADR 0082 certificate (c)), the figures
/// of D84 and its comparison with the system as drawn.
struct RankEvidence {
  std::string what;
  std::size_t dimension = 0;
  steady::RankReport report;
};

class M1Model {
public:
  /// Builds the network at h_max * `h_max_factor` and the steady system. `eos_table` is the file
  /// of table format v1 of the trial EOS (data/eos/if97_surrogate_B.txt).
  M1Model(const M1Options& opt, const PlantData& plant, const std::string& eos_table, real h_max_factor = 1);
  ~M1Model();
  M1Model(const M1Model&) = delete;
  M1Model& operator=(const M1Model&) = delete;

  [[nodiscard]] const net::Network& network() const noexcept;
  [[nodiscard]] std::size_t unknowns() const noexcept;
  [[nodiscard]] static std::vector<std::string> parameter_ids();
  /// theta_0 of ADR 0071 §6.
  [[nodiscard]] std::vector<real> initial_theta() const;
  /// The parameters of the steady driver: ids, values theta, magnitudes, admissible intervals,
  /// expected signs of the registry (targets.json).
  [[nodiscard]] std::vector<steady::Parameter> parameters(const std::vector<real>& theta) const;
  /// Initial guess: DCD temperatures per segment, the DCD mass flows, hydrostatic pressures.
  [[nodiscard]] std::vector<real> initial_state();

  struct Stage1 {
    steady::ContinuationReport report;
    std::vector<real> w;
  };
  /// Continuation to a steady state with the parameters frozen at theta, from w (WP-SS stage 1,
  /// KINSOL defaults, ADR 0054 scaling); report.certificate is the certificate of the solved
  /// system's last solve.
  Stage1 stage1(solver::Context& ctx, std::vector<real> w, const std::vector<real>& theta);
  /// Restartable form: the continuation runs in chunks of `chunk` pseudo steps (accepted plus
  /// rejected), `on_chunk(w, report)` is called after each (to write the state file); the next
  /// chunk restarts Algorithm 4.8 from the state reached (its step size dtau starts again). The
  /// counts of the report are summed over the chunks.
  Stage1 stage1_chunked(solver::Context& ctx, std::vector<real> w, const std::vector<real>& theta, long chunk,
                        const std::function<void(const std::vector<real>&, const steady::ContinuationReport&)>& on_chunk);

  /// The seven calibration targets (class C of M1: A9, A11, C1 to C4, A4, paired with the
  /// parameters in the order of parameter_ids()), values in the units of targets.json and the
  /// D21 scales. The gradient is a central difference over the unknowns of the elements that the
  /// target's stations read (the targets have no explicit dependence on theta).
  [[nodiscard]] std::vector<steady::Target> targets() const;
  /// Stage 2 (T8 Alg. 8.7) from the stage 1 state w; w is updated to the calibrated state.
  [[nodiscard]] steady::CalibrationReport calibrate(solver::Context& ctx, std::vector<real>& w,
                                                    const std::vector<real>& theta);

  /// ADR 0082 (a) to (d) at w, the figures of the stagnation bound, the rank of the solved
  /// system.
  [[nodiscard]] steady::NetworkCertificate certify(solver::Context& ctx, std::vector<real>& w,
                                                   const std::vector<real>& theta);
  /// D84: singular values of the D17-scaled Jacobian of (i) the solved system and (ii) the
  /// system as drawn (no declared branch), at w.
  [[nodiscard]] std::vector<RankEvidence> rank(solver::Context& ctx, const std::vector<real>& w,
                                               const std::vector<real>& theta, bool as_drawn);

  /// The fluid at s on pipe `name`.
  [[nodiscard]] Station station(const std::vector<real>& w, const std::string& pipe, real s) const;
  [[nodiscard]] Station station_end(const std::vector<real>& w, const std::string& pipe, bool at_end) const;
  /// The quantities of targets.json that the M1 model computes (ids of steady-state.md s2), SI.
  [[nodiscard]] std::vector<std::pair<std::string, real>> quantities(const std::vector<real>& w,
                                                                     const std::vector<real>& theta) const;
  /// Free-text report of the state: largest pipe velocities, stagnant branches, port states.
  /// Per pipe: start, mid and end station (z, p, rho, u, T, p + rho u^2/2), for pressure budgets.
  [[nodiscard]] std::string budget_report(const std::vector<real>& w) const;
  [[nodiscard]] std::string state_report(const std::vector<real>& w) const;
  /// Pipes (by name) in the order of the steady unknown vector, with offsets and sizes.
  [[nodiscard]] std::string layout_report() const;
  /// Largest |u| over each pipe, at its CGL nodes, for the report of ADR 0082 s7 (pipes not
  /// declared stagnant): the smallest of these is the velocity the bound must separate from.
  [[nodiscard]] std::vector<std::pair<std::string, real>> pipe_max_velocity(const std::vector<real>& w) const;
  [[nodiscard]] const std::vector<std::string>& stagnant_pipe_names() const noexcept;
  [[nodiscard]] long operation_count() const noexcept;
  /// Wall time (s) of one steady residual evaluation at w (development aid).
  /// Star-solve and inverse-map counters of one residual evaluation at w (development aid).
  [[nodiscard]] std::string counter_report(const std::vector<real>& w, const std::vector<real>& theta) const;
  /// Times (s) of one Jacobian assembly, one factorization, one Jv product and one preconditioner
  /// solve at w, each averaged over `reps` (development aid, ADR 0091 s8).
  [[nodiscard]] std::string cost_report(const std::vector<real>& w, const std::vector<real>& theta, int reps = 3) const;
  /// Runs `reps` Jacobian assemblies (for sampling profilers).
  void assemble_loop(const std::vector<real>& w, const std::vector<real>& theta, int reps) const;
  [[nodiscard]] double time_residual(const std::vector<real>& w, const std::vector<real>& theta, int reps = 3) const;
  [[nodiscard]] std::string eos_description() const;

  struct Impl;

private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace stdg::apr1400
