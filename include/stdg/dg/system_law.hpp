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

template <std::size_t m>
struct FluctuationPair {
  svec<m> dm{};  ///< D^- (to the element left of the face)
  svec<m> dp{};  ///< D^+ (to the element right of the face)
};

template <std::size_t m>
struct FluctuationJacobian {
  svec<m> dm{}, dp{};
  smat<m> dm_dql{}, dm_dqr{}, dp_dql{}, dp_dqr{};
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
};

template <class L>
concept SystemLawSource = requires(const L& law, const svec<L::m>& q, const svec<L::n_aux>& a) {
  { law.source(q, a) } -> std::same_as<svec<L::m>>;
  { law.source_jacobian(q, a) } -> std::same_as<smat<L::m>>;
};

template <class L>
concept SystemLaw = SystemLawBase<L> && (!L::has_source || SystemLawSource<L>);

/// Replacement of the law's DLM fluctuations at selected faces (SystemSlab::set_face_condition):
/// e.g. a true area jump routed through a junction / volume-node condition (T6, stdg::net
/// NodeCondition) instead of the face path integral. Evaluated pointwise at the tau-nodes of
/// the face exactly like the law (single-valued; for conservation of a component the
/// condition must satisfy D^- + D^+ = f(q_R) - f(q_L) in that component).
template <std::size_t m, std::size_t n_aux>
class FaceCondition {
public:
  FaceCondition() = default;
  FaceCondition(const FaceCondition&) = default;
  FaceCondition& operator=(const FaceCondition&) = default;
  FaceCondition(FaceCondition&&) = default;
  FaceCondition& operator=(FaceCondition&&) = default;
  virtual ~FaceCondition() = default;
  [[nodiscard]] virtual FluctuationPair<m> fluctuations(const svec<m>& ql, const svec<m>& qr,
                                                        const svec<n_aux>& al, const svec<n_aux>& ar) const = 0;
  [[nodiscard]] virtual FluctuationJacobian<m> fluctuation_jacobian(const svec<m>& ql, const svec<m>& qr,
                                                                    const svec<n_aux>& al,
                                                                    const svec<n_aux>& ar) const = 0;
};

}  // namespace stdg::dg
