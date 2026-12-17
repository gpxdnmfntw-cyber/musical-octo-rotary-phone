#pragma once
// Solver scaling of PLAN.md D17 (ADR 0017, issue #76): the shared, header-only part used by
// every slab (stdg::dg SlabSystem, stdg::precond SlabScaling, L1-B SystemSlab). Owner: WP L0-C.
//
// SI units everywhere, including the solver unknowns. The scaling is two diagonal vectors at
// the solver boundary, recomputed for every slab from that slab:
//
//   u_scale_i = 1 / U_i,
//   f_scale_i = 1 / S_i,   S_i = T_i max(B_f / T_f, 100 gamma_n / u^(1/3))   (ADR 0054, D54)
//
// U_i  magnitude of unknown i at the slab-start state (phase k of a fluid: A alpha_k rho_k
//      (1, c_k, c_k^2) for mass, momentum, energy, stdg::euler::magnitude; other unknowns:
//      their own magnitude);
// T_i  = (|J| U)_i, the size of the terms that make up residual row i (J at the slab start);
// f    the residual field of row i: one unknown field of a law (mass, momentum, energy of
//      phase k, a volume fraction), over every row of that field in every element of every
//      component of the solve that carries the law; other unknown types are fields of their own;
// B_f  = max_{j in f} |F_j(u0)|, the largest absolute residual of the canonical predictor u0
//      (slab-start state held constant in time, with the new slab's boundary data) on f;
// T_f  = max_{j in f} T_j. The factor B_f / T_f is the ratio of the two maxima, not the
//      maximum of the ratios (ADR 0054 section 2). A row with T_i = 0 enters neither maximum
//      and keeps the scale 1;
// gamma_n = n u_r / (1 - n u_r), u_r = eps/2, the a priori bound of the rounding error of one
//      residual entry computed with n operations (N.J. Higham, Accuracy and Stability of
//      Numerical Algorithms, 2nd ed., SIAM 2002, Sect. 3.1); n is declared by the kernel;
// u^(1/3) KINSOL's default fnormtol (uround = eps, SUN_UNIT_ROUNDOFF), and 100 = 1/0.01 the
//      inverse of KINSOL's initial-guess factor (kinsol.c, KINSolInit: ||f_scale F(u0)||_inf
//      <= 0.01 fnormtol returns KIN_INITIAL_GUESS_OK without iterating). So a residual at
//      round-off level passes the initial-guess test, and the test holds exactly when
//      |F_i| <= gamma_n T_i for every row.
//
// field_predictor_scale writes B'_i = T_i B_f / T_f; d17_scales then forms
// S_i = max(B'_i, 100 gamma_n T_i / u^(1/3)), which is the formula above. ADR 0017 took B_i
// = B_f directly (residual_group_max); ADR 0054 replaced that for slabs and ADR 0079 for the
// steady driver, because rows without residual next to rows that carry it sat at the round-off
// floor, about 1e6 times the weight of the rows at a jump, and the line search stalled.
//
// The pseudo-transient mass matrix is diag(T / U) (dimensionless, of the order of the CFL
// number), not diag(u_scale / f_scale), which would inherit B.
//
// KINSOL tolerances stay at their defaults (D16). No reference Mach number, velocity,
// pressure or length enters.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

#include "stdg/core.hpp"

namespace stdg::solver {

/// Unit round-off u_r = eps / 2 of double precision (Higham's u).
inline constexpr real unit_roundoff = std::numeric_limits<real>::epsilon() / 2;

/// gamma_n = n u_r / (1 - n u_r): bound of the relative rounding error of n operations.
[[nodiscard]] constexpr real rounding_bound(long n) noexcept {
  const real nu = static_cast<real>(n) * unit_roundoff;
  return nu / (1 - nu);
}

/// KINSOL's default fnormtol uround^(1/3), uround = eps (SUN_UNIT_ROUNDOFF).
[[nodiscard]] inline real kinsol_default_fnormtol() noexcept {
  return std::cbrt(std::numeric_limits<real>::epsilon());
}

/// KINSOL's initial-guess factor (kinsol.c, KINSolInit): F(u0) is accepted without iterating
/// when ||f_scale F(u0)||_inf <= kinsol_initial_guess_factor * fnormtol.
inline constexpr real kinsol_initial_guess_factor = 0.01;

/// Round-off floor of S for a row with term size T computed with n operations:
/// 100 gamma_n T / u^(1/3) (= gamma_n T / (0.01 fnormtol)).
[[nodiscard]] inline real d17_floor(real T, long n) noexcept {
  return rounding_bound(n) * T / (kinsol_initial_guess_factor * kinsol_default_fnormtol());
}

/// B_i = max |r_j| over all rows j with group[j] == group[i] (any non-negative ids). ADR 0017's
/// absolute B per group; slabs use field_predictor_scale (ADR 0054). Kept for the steady
/// driver (D26), which groups its own rows.
inline void residual_group_max(std::span<const real> r, std::span<const index_t> group,
                               std::span<real> B) {
  expects(r.size() == group.size() && B.size() == r.size(), "residual_group_max: sizes");
  index_t ng = 0;
  for (const index_t g : group) {
    expects(g >= 0, "residual_group_max: group ids >= 0");
    ng = std::max(ng, g + 1);
  }
  std::vector<real> m(static_cast<std::size_t>(ng), 0.0);
  for (std::size_t i = 0; i < r.size(); ++i) {
    auto& x = m[static_cast<std::size_t>(group[i])];
    x = std::max(x, std::abs(r[i]));
  }
  for (std::size_t i = 0; i < r.size(); ++i) B[i] = m[static_cast<std::size_t>(group[i])];
}

/// ADR 0054 (D54): Bp_i <- T_i B_f / T_f with B_f = max |r_j| and T_f = max T_j over the rows
/// j with group[j] == group[i] and T_j > 0 (group = residual field over the whole solve, any
/// non-negative ids). r is the residual of the canonical predictor, T = |J| U. Rows with
/// T_i = 0 get Bp_i = 0 (d17_scales then gives them the scale 1). Passing Bp to d17_scales
/// yields S_i = T_i max(B_f / T_f, 100 gamma_n / u^(1/3)).
inline void field_predictor_scale(std::span<const real> r, std::span<const real> T,
                                  std::span<const index_t> group, std::span<real> Bp) {
  expects(r.size() == group.size() && T.size() == r.size() && Bp.size() == r.size(),
          "field_predictor_scale: sizes");
  index_t ng = 0;
  for (const index_t g : group) {
    expects(g >= 0, "field_predictor_scale: group ids >= 0");
    ng = std::max(ng, g + 1);
  }
  std::vector<real> bf(static_cast<std::size_t>(ng), 0.0), tf(bf.size(), 0.0);
  for (std::size_t i = 0; i < r.size(); ++i) {
    expects(std::isfinite(T[i]) && T[i] >= 0, "field_predictor_scale: T finite and >= 0");
    if (!(T[i] > 0)) continue;
    const auto g = static_cast<std::size_t>(group[i]);
    bf[g] = std::max(bf[g], std::abs(r[i]));
    tf[g] = std::max(tf[g], T[i]);
  }
  for (std::size_t i = 0; i < r.size(); ++i) {
    const auto g = static_cast<std::size_t>(group[i]);
    Bp[i] = T[i] > 0 ? T[i] * (bf[g] / tf[g]) : 0.0;
  }
}

/// D17 scale vectors from (U, T, B) per unknown/row and the kernel's operation count n.
///   u_scale_i = 1/U_i                      (U_i <= 0 or not finite: 1),
///   f_scale_i = 1/max(B_i, d17_floor(T_i, n)) (S_i = 0, i.e. T_i = B_i = 0: 1),
///   ptc_mass_i = T_i / U_i                 (optional; T_i = 0: u_scale_i / f_scale_i = 1/U_i).
/// Spans u_scale, f_scale (and ptc_mass if not empty) have the size of U.
inline void d17_scales(std::span<const real> U, std::span<const real> T, std::span<const real> B,
                       long n_ops, std::span<real> u_scale, std::span<real> f_scale,
                       std::span<real> ptc_mass = {}) {
  const std::size_t n = U.size();
  expects(T.size() == n && B.size() == n && u_scale.size() == n && f_scale.size() == n,
          "d17_scales: sizes");
  expects(ptc_mass.empty() || ptc_mass.size() == n, "d17_scales: ptc_mass size");
  expects(n_ops > 0, "d17_scales: operation count > 0");
  for (std::size_t i = 0; i < n; ++i) {
    expects(std::isfinite(T[i]) && T[i] >= 0 && std::isfinite(B[i]) && B[i] >= 0,
            "d17_scales: T and B finite and >= 0");
    const real Ui = (std::isfinite(U[i]) && U[i] > 0) ? U[i] : 1.0;
    const real S = std::max(B[i], d17_floor(T[i], n_ops));
    u_scale[i] = 1 / Ui;
    f_scale[i] = S > 0 ? 1 / S : 1.0;
    if (!ptc_mass.empty()) ptc_mass[i] = T[i] > 0 ? T[i] / Ui : u_scale[i] / f_scale[i];
  }
}

}  // namespace stdg::solver
