#pragma once
// Element and face kernels of the wall-friction and form-loss sources. Owner: WP-FRIC (#85).
//
// With the element map s(xi) of arc-length derivative ds/dxi (half the element length for an
// affine element), the source F (per unit length) enters the xi-form of the element residual
// with the opposite sign of the flux terms, so the volume term of element_kernel gets
//
//   V_src = Pi_N [ I_M ( -(ds/dxi) F_w(q; A, D_h, eps) - F_K ) ],
//   F_K = -(K s(xi)/2) (A/A_ref)^2 q1 |u|,
//
// in the momentum row; the mass and energy rows are zero (T2: the wall does no work). F_w and
// F_K are evaluated pointwise on the same padded tensor CGL grid (Mx+1) x (Mt+1) as the flux
// (one viscosity evaluation per node, no EOS evaluation: rho, u, e come from q directly),
// returned by DCT-I and projected with Pi_N, exactly like the rational terms of
// element_kernel (T1 C5/C8). The loss density is K s(xi): K the element's loss coefficient,
// A_ref its reference area (D33: every K comes with the area of its dynamic head), and the
// shape s(xi) a Chebyshev series with int_{-1}^{1} s dxi = 1 (uniform: s = 1/2,
// uniform_shape). D_h(xi) is a Chebyshev series (geometry), eps a constant.
//
// d V_src / d K (add_loss_derivative) is exact: V_src is linear in K, and the derivative is
// Pi_N I_M of -d F_K/dK = (s(xi)/2)(A/A_ref)^2 q1|u| on the same grid. It is the column of a
// calibrated loss coefficient in the bordered steady system (T8 §8).
//
// Face losses are part of the fluctuations (fluctuation_options::form_loss, fluctuation.hpp):
// F^ = (K/2)(Abar/A_ref)^2 Abar rhobar ubar|ubar| (face_form_loss in friction.hpp) is added to D^- + D^+
// (momentum, split equally; the loss is the non-conservative product of a Dirac source) and
// to the corrected pressure jump dp* of the dissipation, so element_kernel::face_fluctuations
// handles it at the CGL tau-nodes. Mechanical dissipation of the face: (u_L + u_R)/2 F^ =
// (K/2)(Abar/A_ref)^2 Abar rhobar ubar^2|ubar| >= 0. Its derivative with respect to K:
// element_kernel::face_loss_derivative.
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

/// Uniform loss shape s(xi) = 1/2 (int s dxi = 1).
template <std::size_t N>
inline const typed::coeffs<N> uniform_shape_v = [] {
  typed::coeffs<N> c{};
  c[0] = 0.5;
  return c;
}();

/// Uniform loss shape s(xi) = 1/2.
template <std::size_t N>
[[nodiscard]] typed::coeffs<N> uniform_shape() {
  return uniform_shape_v<N>;
}

/// Friction and loss data of one element (xi-series of degree N).
template <std::size_t N>
struct friction_geometry {
  real ds_dxi = 0;                          ///< arc length per unit xi (> 0)
  typed::coeffs<N> hydraulic_diameter{};    ///< D_h(xi) [m]
  real roughness = 0;                       ///< absolute roughness [m]
  real loss_coefficient = 0;                ///< element form-loss coefficient K (0: none)
  real loss_area = 0;                       ///< reference area A_ref of K [m^2]; > 0 when K != 0
  typed::coeffs<N> loss_shape = uniform_shape_v<N>;  ///< s(xi), int s dxi = 1 (default uniform)
  bool wall_friction = true;                ///< include wall friction
};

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

  /// out += d V_src / d K, the exact derivative with respect to the element loss coefficient
  /// (momentum row; independent of K and of the viscosity). Returns invalid (nothing added)
  /// for an inadmissible state.
  static eos_status add_loss_derivative(std::span<const real> U, const element_geometry<N>& geo,
                                        const friction_geometry<N>& fg, std::span<real> out) {
    expects(U.size() == element_size<N> && out.size() == element_size<N>, "add_loss_derivative: element size");
    expects(fg.loss_area > 0, "friction_geometry: loss_area > 0");
    std::array<grid, 2> Q{};
    for (std::size_t c = 0; c < 2; ++c)
      Q[c] = typed::to_nodes<Mx, Mt>(local::from_view(std::span<const real, nc>(U.data() + c * nc, nc)));
    const auto A = typed::to_nodes<Mx>(geo.area);
    const auto sh = typed::to_nodes<Mx>(fg.loss_shape);
    grid S{};
    for (std::size_t j = 0; j <= Mt; ++j)
      for (std::size_t i = 0; i <= Mx; ++i) {
        if (!(A[i] > 0 && Q[0](i, j) > 0)) return eos_status::invalid;
        const vec3<real> q{Q[0](i, j), Q[1](i, j), 0.0};
        S(i, j) = -sh[i] * form_loss_dK(q, A[i], fg.loss_area);
      }
    const local P = typed::project<N, N>(typed::from_nodes(S));
    std::array<real, nc> buf{};
    P.store(std::span<real, nc>(buf.data(), nc));
    for (std::size_t m = 0; m < nc; ++m) out[nc + m] += buf[m];
    return eos_status::in_table;
  }

private:
  template <Viscosity Vs>
  static eos_status pipeline(const Vs& visc, std::span<const real> U, std::span<const real> dU,
                             const element_geometry<N>& geo, const friction_geometry<N>& fg, std::span<real> out,
                             const friction_options& opt) {
    const bool tangent = !dU.empty();
    expects(!fg.wall_friction || fg.ds_dxi > 0, "friction_geometry: ds_dxi > 0");
    const bool has_loss = fg.loss_coefficient != 0;
    expects(!has_loss || fg.loss_area > 0, "friction_geometry: a form loss needs its reference area loss_area > 0");
    std::array<grid, 3> Q{}, dQ{};
    for (std::size_t c = 0; c < 3; ++c) {
      Q[c] = typed::to_nodes<Mx, Mt>(local::from_view(std::span<const real, nc>(U.data() + c * nc, nc)));
      if (tangent)
        dQ[c] = typed::to_nodes<Mx, Mt>(local::from_view(std::span<const real, nc>(dU.data() + c * nc, nc)));
    }
    const auto A = typed::to_nodes<Mx>(geo.area);
    const auto Dh = typed::to_nodes<Mx>(fg.hydraulic_diameter);
    const auto sh = typed::to_nodes<Mx>(fg.loss_shape);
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
          if (has_loss) v = v - form_loss(q, fg.loss_coefficient * sh[i], A[i], fg.loss_area);
          return v;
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
