#pragma once
// Pointwise physics interface of the space-time DG slab for systems (WP L1-B, issue #46).
//
// A SystemLaw describes a hyperbolic system with non-conservative products and sources,
//
//   d_t q + d_s f(q; a) + B(q; a) d_s (q, a) = S(q; a),     q(s, t) in R^m,
//
// where a(s) in R^{n_aux} are stationary fields (for quasi-1D Euler: area A and potential
// phi = -g.x, T1 Sect. 1.1 with d_t a = 0). The slab (system_slab.hpp) consumes only the
// pointwise kernels below; everything polynomial (padding, DCT, Pi_N, lifting, L_tau) is
// done by the slab with stdg::cheb.
//
//   flux(q, a)                         f
//   nonconservative(q, dq, a, da)      B(q; a) (dq, da): the non-conservative product for the
//                                      derivatives dq of q and da of a in one common
//                                      coordinate (the slab passes d/dxi)
//   fluctuations(qL, qR, aL, aR)       D^-, D^+ with D^- + D^+ = f(qR) - f(qL) + N(qL, qR)
//                                      (T1 (3.1)), the conservative part the exact flux
//                                      difference (T1 C6); D^- goes to the left element
//   source(q, a)                       S (only if has_source)
//   max_speed(q, a)                    spectral-radius bound (diagnostics, CFL)
//   status(q, a)                       the status of q, the shared type stdg::eos_status of
//                                      PLAN.md D19 (ADR 0019 §2; ADR 0027 §7, ADR 0062): in_table,
//                                      extended (admissible, counted and reported) or invalid
//                                      (outside the domain of the law: the slab turns it into a
//                                      recoverable residual failure, CallbackStatus::inadmissible).
//                                      Faces keep the `valid` flag of FluctuationPair /
//                                      FluctuationJacobian (ADR 0027 §7, ADR 0062)
//   magnitude(q, a)                    magnitude U of each unknown at q (PLAN.md D17: the
//                                      solver's u_scale = 1/U; Euler: A rho (1, c, c^2))
//   L::pointwise_operation_count       optional static: declared operation count of the
//                                      pointwise kernels for the D17 rounding bound (default 64)
//
// and their exact Jacobians (J[i][j] = d out_i / d in_j) for the tangent, the element
// blocks and the neighbour coupling blocks (T1 Prop 5.2, C10). Non-smooth branches are
// differentiated on the active branch ("frozen", T1 C10).
//
// Two compile-time flags let the slab skip work: ncp_uses_dq (the non-conservative product
// depends on dq, as for Baer-Nunziato's P_kl d_s alpha_l; false for single-phase Euler, whose
// B acts only on the stationary fields) and has_source.

#include <array>
#include <concepts>
#include <cstddef>

#include "stdg/core.hpp"

namespace stdg::dg {

template <std::size_t m>
using svec = std::array<real, m>;
/// Row-major m x m matrix, J[i][j] = d out_i / d in_j.
template <std::size_t m>
using smat = std::array<std::array<real, m>, m>;

/// Jacobians of B(q; a)(dq, da) with respect to q and to dq (at fixed a, da).
template <std::size_t m>
struct NcpJacobian {
  smat<m> dq{};   ///< d/dq
  smat<m> ddq{};  ///< d/d(dq): the matrix B restricted to the dynamic components
};

/// valid = false: a face state is inadmissible and the values are unusable (status channel;
/// Euler: L1-A's eos_status::invalid).
template <std::size_t m>
struct FluctuationPair {
  svec<m> dm{};  ///< D^- (to the element left of the face)
  svec<m> dp{};  ///< D^+ (to the element right of the face)
  bool valid = true;
};

template <std::size_t m>
struct FluctuationJacobian {
  svec<m> dm{}, dp{};
  smat<m> dm_dql{}, dm_dqr{}, dp_dql{}, dp_dqr{};
  bool valid = true;
};

template <class L>
concept SystemLawBase = requires(const L& law, const svec<L::m>& q, const svec<L::m>& dq,
                                 const svec<L::n_aux>& a, const svec<L::n_aux>& da) {
  { L::m } -> std::convertible_to<std::size_t>;
  { L::n_aux } -> std::convertible_to<std::size_t>;
  { L::ncp_uses_dq } -> std::convertible_to<bool>;
  { L::has_source } -> std::convertible_to<bool>;
  { law.flux(q, a) } -> std::same_as<svec<L::m>>;
  { law.flux_jacobian(q, a) } -> std::same_as<smat<L::m>>;
  { law.nonconservative(q, dq, a, da) } -> std::same_as<svec<L::m>>;
  { law.nonconservative_jacobian(q, dq, a, da) } -> std::same_as<NcpJacobian<L::m>>;
  { law.fluctuations(q, q, a, a) } -> std::same_as<FluctuationPair<L::m>>;
  { law.fluctuation_jacobian(q, q, a, a) } -> std::same_as<FluctuationJacobian<L::m>>;
  { law.max_speed(q, a) } -> std::convertible_to<real>;
  { law.status(q, a) } -> std::same_as<eos_status>;
  { law.magnitude(q, a) } -> std::same_as<svec<L::m>>;
};

template <class L>
concept SystemLawSource = requires(const L& law, const svec<L::m>& q, const svec<L::n_aux>& a) {
  { law.source(q, a) } -> std::same_as<svec<L::m>>;
  { law.source_jacobian(q, a) } -> std::same_as<smat<L::m>>;
};

template <class L>
concept SystemLaw = SystemLawBase<L> && (!L::has_source || SystemLawSource<L>);

/// Ghost state at an open pipe end (SystemSlab with Ends::open). The face fluctuation at the
/// end is the law's, between the ghost and the interior trace (D^+ into the first element at
/// the pipe start, D^- into the last element at the pipe end), with the stationary fields
/// of the interior trace on both sides. The ghost is evaluated pointwise at the padded
/// tau-nodes of the end face, the same nodes the fluctuations use; `node`, `tau` and the
/// physical time `t` identify the point, so time-dependent boundary data are sampled there.
/// Junctions and other conditions with node unknowns are not BoundaryConditions: they attach
/// through stdg::net::NodeCondition and the L1-E network solver (follow-up issue).
struct BoundaryPoint {
  int side = -1;          ///< -1: pipe start (xi = -1 of element 0); +1: pipe end
  /// Ordinal of the caller: the tau-node on the padded CGL grid of the face (0..Mt) for DG
  /// rows, the time subcell b for subcell rows. Not a coordinate: a boundary condition must
  /// not index data with it and depends on the point through `side` and `t` only (ADR 0058).
  std::size_t node = 0;
  real tau = 0;           ///< tau of the point (subcell rows: upper edge of time subcell b)
  real t = 0;             ///< physical time t^n + (dt/2)(1 + tau)
};

template <std::size_t m, std::size_t n_aux>
class BoundaryCondition {
public:
  BoundaryCondition() = default;
  BoundaryCondition(const BoundaryCondition&) = default;
  BoundaryCondition& operator=(const BoundaryCondition&) = default;
  BoundaryCondition(BoundaryCondition&&) = default;
  BoundaryCondition& operator=(BoundaryCondition&&) = default;
  virtual ~BoundaryCondition() = default;
  /// Ghost state outside the end from the interior trace q_in and the fields a at the end.
  [[nodiscard]] virtual svec<m> ghost(const BoundaryPoint& p, const svec<m>& q_in, const svec<n_aux>& a) const = 0;
  /// Exact d ghost / d q_in (branches frozen, T1 C10).
  [[nodiscard]] virtual smat<m> ghost_jacobian(const BoundaryPoint& p, const svec<m>& q_in,
                                               const svec<n_aux>& a) const = 0;
};

}  // namespace stdg::dg
