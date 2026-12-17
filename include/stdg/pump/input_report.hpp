#pragma once
// Input report of a homologous data set (WP-PUMP; ADR 0031 sections 2, 8 and 9).
//
// The degree M of the homologous series is an input without a library default and a multiple
// of 4 (HomologousCurve::fit). At input the code fits the tables at M and at 2M and reports,
// for both:
//   - the rated-point residuals W_H(pi/4) - 1/2 and W_B(pi/4) - 1/2 (zero up to round-off,
//     since pi/4 is a sample angle of the fit and the table holds h = beta = 1 there);
//   - the largest deviation |W_fit - W_table| at the table points, head and torque;
//   - the head ratio h = H/H_R and the torque ratio beta = tau/tau_R at the operating point
//     (a, v), with their slopes dh/dv and dbeta/dv at fixed speed (rated units).
// The difference between the M and 2M lines is the user's measure of the fit error. It also
// reports the second-law admissibility of T6 Prop. 8.2(b) at M (its minimum and the angle
// where it occurs) for the rated efficiency of the given rated data. No threshold is applied
// to any of these numbers (D16, D19).

#include <array>
#include <cstddef>
#include <string>

#include "stdg/core.hpp"
#include "stdg/pump/homologous.hpp"
#include "stdg/pump/pump.hpp"

namespace stdg::pump {

/// Diagnostics of the fit at one degree M.
struct FitDiagnostics {
  std::size_t M = 0;
  real head_rated_residual = 0;    ///< W_H(pi/4) - 1/2
  real torque_rated_residual = 0;  ///< W_B(pi/4) - 1/2
  real head_max_error = 0;         ///< max |W_H,fit - W_H,table| over the table points
  real torque_max_error = 0;       ///< same for W_B
  real head_ratio = 0;             ///< h = r^2 W_H at the operating point
  real head_slope = 0;             ///< dh/dv at the operating point (fixed a)
  real torque_ratio = 0;           ///< beta = r^2 W_B at the operating point
  real torque_slope = 0;           ///< dbeta/dv at the operating point (fixed a)
};

struct InputReport {
  std::string provenance;            ///< provenance line(s) of the data file
  real a = 1, v = 1;                 ///< operating point (speed and flow ratio)
  real efficiency = 0;               ///< rated efficiency eta_R of the rated data
  std::array<FitDiagnostics, 2> fits{};  ///< at M and at 2M
  Admissibility admissibility{};     ///< T6 Prop. 8.2(b) of the curves at M
  /// Human-readable report, one line per item, for the input log.
  [[nodiscard]] std::string format() const;
};

/// Fits the head and torque tables at M and 2M and evaluates the diagnostics above at the
/// operating point (a_op, v_op). M must be a positive multiple of 4.
[[nodiscard]] InputReport input_report(const HomologousData& data, std::size_t M,
                                       const RatedData& rated, real a_op, real v_op,
                                       real gravity = standard_gravity);

}  // namespace stdg::pump
