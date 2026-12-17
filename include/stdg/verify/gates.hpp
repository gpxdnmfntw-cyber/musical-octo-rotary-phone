#pragma once
// L1 gate definitions as plain C++ data (WP L1-V; PLAN.md L1 row: MMS; well-balanced
// nozzle; shock tube; Mach 1e-3; D16: KINSOL default tolerances, no hand-picked gates).
//
// A gate is one of
//   convergence  the observed order of an error norm against an exact/manufactured
//                solution matches the theoretical order  order_offset + order_slope * N
//                (N = Chebyshev degree, h = element size, time slab refined with h),
//                judged by norms.hpp order_verdict (derived extrapolation interval, no free
//                tolerance); `one_sided` = only a lower bound is theoretical;
//   identity     a round-off identity of the discrete scheme holds to the bound
//                roundoff_bound(n_ops, scale) (norms.hpp), n_ops and scale counted by the
//                test from the operations it performs; the identity is formulated in terms
//                of the solver's own nonlinear residual, so it is independent of the
//                KINSOL stopping tolerance (default settings are used);
//   robustness   the solver converges under default KINSOL settings and the state stays
//                admissible (rho > 0, p + p_inf > 0); a pass/fail fact, no threshold.
// The solver tests (L1-B, L1-E, ...) select a case by id and run the study described in
// docs/verification/L1.md.
//
// status::required   criterion is a hard gate for L1.
// status::provisional the expected behaviour is theory-based but needs a first solver run
//                    to confirm that the theory applies to the scheme as built.

#include <array>
#include <cstddef>
#include <string_view>

#include "stdg/core.hpp"

namespace stdg::verify::l1 {

enum class Status { required, provisional };
enum class Kind { convergence, identity, robustness };

struct Gate {
  std::string_view id;
  std::string_view title;
  Kind kind;
  Status status;
  /// Theoretical order = order_offset + order_slope * N (convergence kind).
  real order_offset;
  real order_slope;
  bool one_sided;  ///< theory gives only a lower bound on the order
  std::string_view reference;
};

[[nodiscard]] constexpr real expected_order(const Gate& g, std::size_t N) noexcept {
  return g.order_offset + g.order_slope * static_cast<real>(N);
}

inline constexpr std::array<Gate, 18> gates{{
    {"MMS-1", "MMS ideal gas, curved inclined pipe with gravity", Kind::convergence,
     Status::required, 1, 1, false, "mms::ideal_gas_case"},
    {"MMS-2", "MMS ideal gas without gravity (isolates the area source)", Kind::convergence,
     Status::required, 1, 1, false, "mms::ideal_gas_no_gravity_case"},
    {"MMS-3", "MMS stiffened gas (water)", Kind::convergence, Status::required, 1, 1, false,
     "mms::stiffened_water_case"},
    {"MMS-4", "MMS with sources projected by padded CGL + Pi_N", Kind::convergence,
     Status::required, 1, 1, false, "mms::project_source"},
    {"WB-1", "Polynomial hydrostatic rest state: residual is a round-off identity",
     Kind::identity, Status::required, 0, 0, false, "PolynomialRest"},
    {"WB-2", "Analytic atmospheres (isothermal, isentropic): steady-state convergence",
     Kind::convergence, Status::required, 1, 1, false,
     "IsothermalAtmosphere/IsentropicAtmosphere"},
    {"WB-3", "Subsonic isentropic nozzle: steady-state convergence", Kind::convergence,
     Status::required, 1, 1, false, "NozzleFlow::subsonic"},
    {"WB-4", "Choked (transonic, sonic point) nozzle: steady-state convergence",
     Kind::convergence, Status::provisional, 1, 1, false, "NozzleFlow::choked"},
    {"WB-5", "Nozzle with standing shock: shock position converges, conservation identity",
     Kind::convergence, Status::provisional, 1, 0, true, "NozzleFlow::choked_with_shock"},
    {"ST-1", "Shock tubes (Sod, 123, blasts, collision; ideal gas): L1 convergence",
     Kind::convergence, Status::required, 0.5, 0, true, "ExactRiemann"},
    {"ST-2", "Stiffened-gas (water) shock tube: L1 convergence", Kind::convergence,
     Status::required, 0.5, 0, true, "ExactRiemann"},
    {"ST-3", "Vacuum generation (strong 123): solver converges, state admissible",
     Kind::robustness, Status::required, 0, 0, false, "ExactRiemann"},
    {"ST-4", "Standard 123 problem (near-vacuum, p* = 0.00189): positivity of the fallback",
     Kind::robustness, Status::required, 0, 0, false, "ExactRiemann"},
    {"LM-1", "Mach 1e-3: MMS and nozzle convergence in Mach-scaled norms",
     Kind::convergence, Status::required, 1, 1, false, "mms::low_mach_case/NozzleFlow::subsonic"},
    {"LM-2", "Velocity sawtooth at rest: energy never exceeds the exact (conserved) energy",
     Kind::identity, Status::required, 0, 0, false, "AcousticStandingMode"},
    {"WH-1", "Water hammer at M = 6e-4: front and plateau vs exact solution",
     Kind::convergence, Status::provisional, 1, 0, true, "WaterHammer"},
    {"AC-1", "Acoustics: area step and cone, linear-limit convergence", Kind::convergence,
     Status::required, 1, 1, false, "AcousticAreaStep/AcousticCone"},
    {"LM-3", "Slow ramp at M = 1e-4: no slab accepted at iteration 0 unless exactly steady (D17)",
     Kind::robustness, Status::required, 0, 0, false, "D17 scaling, KinsolSolver"},
}};

[[nodiscard]] constexpr const Gate* find_gate(std::string_view id) noexcept {
  for (const auto& g : gates)
    if (g.id == id) return &g;
  return nullptr;
}

}  // namespace stdg::verify::l1
