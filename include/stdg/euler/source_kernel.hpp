#pragma once
// Element and face kernels of the wall-friction and form-loss sources. Owner: WP-FRIC (#85).
//
// With the element map s(xi) of arc-length derivative ds/dxi (half the element length for an
// affine element), the source F (per unit length) enters the xi-form of the element residual
// with the opposite sign of the flux terms, so the volume term of element_kernel gets
//
//   V_src = Pi_N [ I_M ( -(ds/dxi) F_w(q; A, D_h, eps) - F_K ) ],   F_K = -k(xi) q1 |u| / 2,
//
// in the momentum row; the mass and energy rows are zero (T2: the wall does no work). F_w and
// F_K are evaluated pointwise on the same padded tensor CGL grid (Mx+1) x (Mt+1) as the flux
// (one viscosity evaluation per node, no EOS evaluation: rho, u, e come from q directly),
// returned by DCT-I and projected with Pi_N, exactly like the rational terms of
// element_kernel (T1 C5/C8). The loss density k(xi) is a Chebyshev series with
// int_{-1}^{1} k dxi = K, the element's loss coefficient: a uniform loss is k = K/2
// (uniform_loss). D_h(xi) is a Chebyshev series (geometry), eps a constant.
//
// Face losses are part of the fluctuations (fluctuation_options::form_loss, fluctuation.hpp):
// F^ = (K/2) Abar rhobar ubar|ubar| (face_form_loss in friction.hpp) is added to D^- + D^+
// (momentum, split equally; the loss is the non-conservative product of a Dirac source) and
// to the corrected pressure jump dp* of the dissipation, so element_kernel::face_fluctuations
// handles it at the CGL tau-nodes. Mechanical dissipation of the face: (u_L + u_R)/2 F^ =
// (K/2) Abar rhobar ubar^2|ubar| >= 0.
//
// At rest (u = 0 at every node) both sources vanish identically, so the well-balanced
// property of element_kernel (docs/euler.md) is untouched; their Jacobians are finite there
// (the friction term is linear in u for Re -> 0).
//
// Status: the worst status of the viscosity evaluations; on invalid nothing is added.

#include <array>
#include <cstddef>
#include <span>

#include "stdg/cheb/cheb.hpp"
#include "stdg/cheb/typed.hpp"
#include "stdg/core.hpp"
#include "stdg/euler/dual.hpp"
#include "stdg/euler/element.hpp"
#include "stdg/euler/friction.hpp"

namespace stdg::euler {

/// Friction and loss data of one element (xi-series of degree N).
template <std::size_t N>
struct friction_geometry {
  real ds_dxi = 0;                          ///< arc length per unit xi (> 0)
  typed::coeffs<N> hydraulic_diameter{};    ///< D_h(xi) [m]
  real roughness = 0;                       ///< absolute roughness [m]
  typed::coeffs<N> loss{};                  ///< form-loss density k(xi), int k dxi = K
  bool wall_friction = true;                ///< include wall friction
};

/// Loss density of a loss coefficient K spread uniformly over the element (k = K/2).
template <std::size_t N>
[[nodiscard]] typed::coeffs<N> uniform_loss(real K) {
  typed::coeffs<N> k{};
  k[0] = 0.5 * K;
  return k;
}

/// Constant xi-series.
template <std::size_t N>
[[nodiscard]] typed::coeffs<N> constant_series(real v) {
  typed::coeffs<N> c{};
  c[0] = v;
  return c;
}

template <std::size_t N, std::size_t Mx = 2 * N + 1, std::size_t Mt = 2 * N + 1>
struct source_kernel {
  static_assert(N >= 1 && Mx >= N && Mt >= N);
  static constexpr std::size_t nc = (N + 1) * (N + 1);
  using grid = typed::nodal2<Mx, Mt>;
  using local = typed::coeffs2<N, N>;

  /// out += V_src(U). Returns the worst status (nothing added on invalid).
  template <Viscosity Vs>
  static eos_status add_volume_source(const Vs& visc, std::span<const real> U, const element_geometry<N>& geo,
                                      const friction_geometry<N>& fg, std::span<real> out,
                                      const friction_options& opt = {}) {
    expects(U.size() == element_size<N> && out.size() == element_size<N>, "add_volume_source: element size");
    return pipeline(visc, U, {}, geo, fg, out, opt);
  }

  /// out += V_src'(U)[dU] (exact directional derivative).
  template <Viscosity Vs>
  static eos_status add_volume_source_tangent(const Vs& visc, std::span<const real> U, std::span<const real> dU,
                                              const element_geometry<N>& geo, const friction_geometry<N>& fg,
                                              std::span<real> out, const friction_options& opt = {}) {
    expects(U.size() == element_size<N> && dU.size() == element_size<N> && out.size() == element_size<N>,
            "add_volume_source_tangent: element size");
    return pipeline(visc, U, dU, geo, fg, out, opt);
  }

private:
  template <Viscosity Vs>
  static eos_status pipeline(const Vs& visc, std::span<const real> U, std::span<const real> dU,
                             const element_geometry<N>& geo, const friction_geometry<N>& fg, std::span<real> out,
                             const friction_options& opt) {
    const bool tangent = !dU.empty();
    expects(!fg.wall_friction || fg.ds_dxi > 0, "friction_geometry: ds_dxi > 0");
    std::array<grid, 3> Q{}, dQ{};
    for (std::size_t c = 0; c < 3; ++c) {
      Q[c] = typed::to_nodes<Mx, Mt>(local::from_view(std::span<const real, nc>(U.data() + c * nc, nc)));
      if (tangent)
        dQ[c] = typed::to_nodes<Mx, Mt>(local::from_view(std::span<const real, nc>(dU.data() + c * nc, nc)));
    }
    const auto A = typed::to_nodes<Mx>(geo.area);
    const auto Dh = typed::to_nodes<Mx>(fg.hydraulic_diameter);
    const auto k = typed::to_nodes<Mx>(fg.loss);
    grid S{};
    eos_status st = eos_status::in_table;
    for (std::size_t j = 0; j <= Mt; ++j)
      for (std::size_t i = 0; i <= Mx; ++i) {
        auto node = [&](const auto& q) {
          using X = std::remove_cvref_t<decltype(q[0])>;
          X v(0.0);
          if (fg.wall_friction) {
            const auto r = wall_friction(visc, q, A[i], wall{Dh[i], fg.roughness}, opt);
            st = worst(st, r.status);
            if (r.status == eos_status::invalid) return v;
            v = v - fg.ds_dxi * r.force;
          } else if (!(A[i] > 0 && fdetail::re(q[0]) > 0)) {
            st = eos_status::invalid;
            return v;
          }
          return v - form_loss(q, k[i]);
        };
        if (tangent) {
          vec3<dual<1>> q{};
          for (std::size_t c = 0; c < 3; ++c) {
            q[c] = dual<1>(Q[c](i, j));
            q[c].d[0] = dQ[c](i, j);
          }
          S(i, j) = node(q).d[0];
        } else {
          S(i, j) = node(vec3<real>{Q[0](i, j), Q[1](i, j), Q[2](i, j)});
        }
        if (st == eos_status::invalid) return st;
      }
    const local P = typed::project<N, N>(typed::from_nodes(S));
    std::array<real, nc> buf{};
    P.store(std::span<real, nc>(buf.data(), nc));
    for (std::size_t m = 0; m < nc; ++m) out[nc + m] += buf[m];
    return st;
  }
};

}  // namespace stdg::euler
