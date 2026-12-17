#pragma once
// Quasi-1D Euler on a curved pipe as a SystemLaw for the space-time slab. Owner: WP L1-B
// (issue #46).
//
// This file adds no physics: every function forwards to the L1-A kernels in
// include/stdg/euler/ (issue #38, docs/euler.md). Conservative unknowns
// q = (A rho, A rho u, A rho E); stationary fields a = (A, phi) with the gravitational
// potential phi = -g.x(s), so that gravity is the non-conservative product A rho d_s phi
// (and A rho u d_s phi in the energy) instead of a source: the DLM path integral is exact
// (Simpson, path linear in (rho, u, p; A, phi)) and hydrostatic states are discretely
// steady. The pointwise Jacobians are the exact dual-number derivatives of L1-A.
//
// pipe_fields() builds the per-element stationary fields from the centerline mesh of
// stdg::geom (L0-B): A(s) and phi = -g.x at the CGL nodes of every element, interpolated
// (D15). CGL contains the element endpoints, so A and phi are continuous across faces when
// A(s) is; piecewise-constant areas give genuine area jumps, handled by the fluctuations.

#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

#include "stdg/cheb/cheb.hpp"
#include "stdg/cheb/typed.hpp"
#include "stdg/core.hpp"
#include "stdg/dg/system_law.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/euler/fluctuation.hpp"
#include "stdg/euler/state.hpp"
#include "stdg/geom/centerline.hpp"

namespace stdg::dg {

template <euler::Eos E>
struct EulerLaw {
  static constexpr std::size_t m = 3;
  static constexpr std::size_t n_aux = 2;  ///< (A, phi)
  static constexpr bool ncp_uses_dq = false;
  static constexpr bool has_source = false;

  E eos{};
  /// Face dissipation: L1-A default `roe` (#41); `roe_lm` is opt-in.
  euler::fluctuation_options options{};

  [[nodiscard]] static euler::geometry geo(const svec<2>& a) noexcept { return {a[0], a[1]}; }

  [[nodiscard]] svec<3> flux(const svec<3>& q, const svec<2>& a) const { return euler::flux(eos, q, a[0]); }
  [[nodiscard]] smat<3> flux_jacobian(const svec<3>& q, const svec<2>& a) const {
    return euler::flux_jacobian(eos, q, a[0]);
  }
  [[nodiscard]] svec<3> nonconservative(const svec<3>& q, const svec<3>& /*dq*/, const svec<2>& a,
                                        const svec<2>& da) const {
    return euler::nonconservative(eos, q, a[0], da[0], da[1]);
  }
  [[nodiscard]] NcpJacobian<3> nonconservative_jacobian(const svec<3>& q, const svec<3>& /*dq*/,
                                                        const svec<2>& a, const svec<2>& da) const {
    return {euler::nonconservative_jacobian(eos, q, a[0], da[0], da[1]), {}};
  }
  [[nodiscard]] FluctuationPair<3> fluctuations(const svec<3>& ql, const svec<3>& qr, const svec<2>& al,
                                                const svec<2>& ar) const {
    const auto r = euler::fluctuations(eos, ql, qr, geo(al), geo(ar), options);
    return {r.dm, r.dp, r.status != euler::eos_status::invalid};
  }
  [[nodiscard]] FluctuationJacobian<3> fluctuation_jacobian(const svec<3>& ql, const svec<3>& qr,
                                                            const svec<2>& al, const svec<2>& ar) const {
    const auto j = euler::fluctuation_jacobian(eos, ql, qr, geo(al), geo(ar), options);
    return {j.dm, j.dp, j.dm_dql, j.dm_dqr, j.dp_dql, j.dp_dqr, j.status != euler::eos_status::invalid};
  }
  [[nodiscard]] real max_speed(const svec<3>& q, const svec<2>& a) const {
    return euler::max_speed(eos, q, a[0]);
  }
  /// Status of q (the shared type of PLAN.md D19; the exact conditions are L1-A's).
  [[nodiscard]] eos_status status(const svec<3>& q, const svec<2>& a) const {
    return euler::to_primitive(eos, q, a[0]).status;
  }
  /// The hard condition of D19 that is linear in q: A rho > 0 (PAD certificate of the
  /// subcell fallback, system_subcell.hpp).
  static constexpr std::size_t n_positive = 1;
  [[nodiscard]] static std::pair<svec<3>, real> positive_functional(std::size_t) { return {{1.0, 0.0, 0.0}, 0.0}; }
  /// L1-A status: false for eos_status::invalid (in_table and extended are usable).
  [[nodiscard]] bool admissible(const svec<3>& q, const svec<2>& a) const {
    return status(q, a) != eos_status::invalid;
  }
  /// D17 magnitude A rho (1, c, c^2) (stdg::euler::magnitude).
  [[nodiscard]] svec<3> magnitude(const svec<3>& q, const svec<2>& a) const { return euler::magnitude(eos, q, a[0]); }
  /// D17 operation count of the pointwise kernels (stdg::euler).
  static constexpr long pointwise_operation_count = euler::pointwise_operation_count;
};

static_assert(SystemLaw<EulerLaw<euler::ideal_gas>>);
static_assert(SystemLaw<EulerLaw<euler::stiffened_gas>>);

/// Element breaks and stationary fields (A, phi = -g.x) of a pipe from its centerline mesh.
template <std::size_t N>
struct PipeFields {
  std::vector<real> breaks;
  std::vector<std::array<cheb::typed::coeffs<N>, 2>> fields;
};

/// `mesh` from geom::map_to_mesh(cl, breaks, N, gravity) (nodes ascending in s);
/// `area(e, s)` the flow area in element e (e lets piecewise data jump at breaks).
template <std::size_t N>
[[nodiscard]] PipeFields<N> pipe_fields(const geom::MeshGeometry& mesh,
                                        const std::function<real(std::size_t, real)>& area,
                                        const geom::Vec3& gravity) {
  expects(mesh.nodes == N + 1, "pipe_fields: mesh degree must equal N");
  PipeFields<N> p;
  p.breaks = mesh.breaks;
  p.fields.resize(mesh.num_elements);
  for (std::size_t e = 0; e < mesh.num_elements; ++e) {
    // mesh node j ascends in s, i.e. xi = -cos(pi j / N) = x_{N-j} of the descending CGL nodes.
    std::array<real, N + 1> A{}, phi{};
    for (std::size_t j = 0; j <= N; ++j) {
      const std::size_t i = mesh.index(e, j);
      A[N - j] = area(e, mesh.s[i]);
      phi[N - j] = -geom::dot(gravity, mesh.x[i]);
    }
    p.fields[e][0] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(A));
    p.fields[e][1] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(phi));
  }
  return p;
}

}  // namespace stdg::dg
