#pragma once
// Minimal internal view of a phase table for candidate (A). Owner: WP L2-B (issue #55).
//
// The L2-A table format (docs/eos/table-format.md, include/stdg/eos/table/) was not yet
// available when this was written; this is the interface the evaluator needs, following
// T3 section 12.2. An adapter from the L2-A reader fills these views (non-owning spans over
// the stored Chebyshev coefficients; nothing is copied, nothing allocated at evaluation).
//
// Geometry of a patch (T3 section 8.2). q = ln(rho), e = specific internal energy.
//   shear = in_log_rho:  primary coordinate P = e,  secondary S = q   (liquid band)
//   shear = in_energy:   primary coordinate P = q,  secondary S = e   (vapour)
//   t = (P - u0)/hu,                      band centre a(t) and half width w(t): Chebyshev series
//   r = (S - a(t))/w(t)
//   in_log_rho: (x, y) = (r, t);   in_energy: (x, y) = (t, r)
// The patch function is sigma(x, y) = sum_ij c[i*(ny+1)+j] T_i(x) T_j(y) and
//   s(rho, e) = sigma - ideal_R * ln(rho)        (ideal_R = 0: plain entropy fit).
// A point is *in the patch* iff |t| <= 1 and |r| <= 1.

#include <array>
#include <cstddef>
#include <span>

#include "stdg/core.hpp"

namespace stdg::eos::surrogate_a {

enum class shear_kind : unsigned char { in_log_rho, in_energy };

/// Highest supported Chebyshev degree of any series in a table (stack buffers).
inline constexpr std::size_t max_degree = 63;
/// Highest number of patches that may contain one point (blend overlap).
inline constexpr std::size_t max_overlap = 8;

struct patch_view {
  shear_kind shear = shear_kind::in_log_rho;
  real u0 = 0, hu = 1;                  ///< t = (P - u0)/hu
  std::span<const real> a, w;           ///< Chebyshev coefficients of centre and half width in t
  real ideal_R = 0;                     ///< J/(kg K); s = sigma - ideal_R ln(rho)
  std::size_t nx = 0, ny = 0;           ///< degrees
  std::span<const real> c;              ///< (nx+1)*(ny+1), row-major, c[i*(ny+1)+j] <-> T_i(x) T_j(y)
  /// Blend ramp widths in reference units on the edges x=-1, x=+1, y=-1, y=+1
  /// (0: hard edge, weight stays 1 up to the edge).
  std::array<real, 4> ramp{0, 0, 0, 0};
};

/// Errors of the stored table against the reference equation, recorded by the fitting tool
/// (maximum over the validation set of the table); used by consumers as tolerances.
struct error_header {
  real dT_abs = 0;          ///< |delta T| [K]
  real dp_rel_rhoc2 = 0;    ///< |delta p| / (rho c^2)
  real dc2_rel = 0;         ///< |delta c^2| / c^2
  real dcv_rel = 0;         ///< |delta c_v| / c_v
  real dg_abs = 0;          ///< |delta g| [J/kg]
};

struct table_view {
  std::span<const patch_view> patches;
  /// Chebyshev coefficients (in 2u-1, u in [0,1]) of the blend ramp: 0 at u=0, 1 at u=1, with
  /// vanishing derivatives of orders 1..3 at both ends (septic smoothstep).
  std::span<const real> ramp;
  error_header errors{};
};

}  // namespace stdg::eos::surrogate_a
