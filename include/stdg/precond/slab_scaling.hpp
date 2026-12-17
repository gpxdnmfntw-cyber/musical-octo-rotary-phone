#pragma once
// Per-slab solver scaling of PLAN.md D17 (ADR 0017, issue #76) for network slabs. WP L1-E.
//
// Computed once per slab from the slab-start state u0 (the canonical predictor: slab-start
// state held constant in time, with the new slab's boundary data):
//   U  magnitude of every unknown (stdg::euler::magnitude / element_magnitude per element and
//      field; other unknowns: their own magnitude), supplied by the caller;
//   T  = |J(u0)| U, from the assembled (unscaled) network Jacobian (NetworkMatrix::abs_apply);
//   B  = T_i B_f / T_f, B_f = max |F(u0)| and T_f = max T over the rows of one residual
//        field of the whole solve (ADR 0054; stdg::solver::field_predictor_scale);
// and turned into the KINSOL vectors by stdg::solver::d17_scales:
//   u_scale = 1/U,  f_scale = 1/S,  S_i = T_i max(B_f/T_f, 100 gamma_n / u^(1/3)),
//   PTC mass = T/U.
// The preconditioner equilibrates with the same (T, U): rows by 1/T, columns by U
// (equilibration(), for NetworkPreconditioner's ScalingMode::user), rounded to powers of two
// so that the scaling adds no rounding error. KINSOL tolerances stay at their defaults (D16).
//
// Typical use in a slab loop (see tests/verify/test_verify_lowmach.cpp):
//   prob.scaling = [&](auto u0, auto us, auto fs) {
//     assemble(u0, J); residual(u0, r0); magnitude(u0, U);
//     sc.compute(J, U, r0, groups, n_ops); sc.apply(us, fs); };
//   prob.ptc_mass = [&](auto, auto m) { std::ranges::copy(sc.ptc_mass(), m.begin()); };
//   NetworkPreconditioner pre(s, assemble, {.scaling = ScalingMode::user},
//                             [&](auto, auto row, auto col) { sc.equilibration(row, col); });

#include <span>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/precond/network.hpp"

namespace stdg::precond {

class SlabScaling {
public:
  /// Compute U, T, B, the KINSOL scales and the PTC mass. J: Jacobian at u0, unscaled;
  /// U: magnitudes (size J.size()); r0 = F(u0); group: residual field id >= 0 per row
  /// (network_residual_groups);
  /// n_ops: the residual kernel's declared operation count (> 0).
  void compute(const NetworkMatrix& J, std::span<const real> U, std::span<const real> r0,
               std::span<const index_t> group, long n_ops);

  [[nodiscard]] const std::vector<real>& magnitude() const noexcept { return U_; }
  [[nodiscard]] const std::vector<real>& terms() const noexcept { return T_; }       ///< T
  /// T_i B_f / T_f: the predictor part of S (ADR 0054).
  [[nodiscard]] const std::vector<real>& predictor() const noexcept { return B_; }
  [[nodiscard]] const std::vector<real>& u_scale() const noexcept { return us_; }
  [[nodiscard]] const std::vector<real>& f_scale() const noexcept { return fs_; }
  [[nodiscard]] const std::vector<real>& ptc_mass() const noexcept { return mass_; }
  /// Number of rows whose S is the round-off floor (B below it).
  [[nodiscard]] index_t floor_rows() const noexcept { return floor_rows_; }

  /// Copy the KINSOL scales into the scaling-hook spans.
  void apply(std::span<real> u_scale, std::span<real> f_scale) const;
  /// Preconditioner equilibration with (T, U): row_i = 1/T_i (1 if T_i = 0), col_j = U_j,
  /// both rounded to the nearest power of two.
  void equilibration(std::span<real> row, std::span<real> col) const;

private:
  std::vector<real> U_, T_, B_, us_, fs_, mass_;
  index_t floor_rows_ = 0;
};

/// Residual fields of a network layout (ADR 0054): pipe rows with `fields` fields stored
/// field-major in each element block (b = fields * per-field size, as in the DG layout
/// U[c][b][a]) are in group k for field k, in every element of every pipe; every node and
/// global unknown is its own group (ids fields, fields + 1, ...). A caller that knows its node
/// rows puts them into the law's fields (D64: node mass and energy balances join the mass and
/// energy fields; see jct::EulerNetwork::residual_groups); border rows of other kinds stay
/// fields of their own.
[[nodiscard]] std::vector<index_t> network_residual_groups(const NetworkMatrix& J, index_t fields);

}  // namespace stdg::precond
