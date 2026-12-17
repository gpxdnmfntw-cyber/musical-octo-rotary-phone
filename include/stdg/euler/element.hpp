#pragma once
// Chebyshev space-time element kernels for quasi-1D Euler. Owner: WP L1-A (issue #38).
//
// Layout (T1 C2): an element holds the Chebyshev coefficients of the three conservative
// components q_c(xi, tau) = sum_{a,b} U[c][b][a] T_a(xi) T_b(tau), flattened as
// U[c (N+1)^2 + b (N+1) + a] (component, tau-degree, xi-degree; xi fastest). Geometry
// (A, phi) is time independent and given per element as xi-series of degree N.
//
// Volume term (T1 C5/C8, issue #29 and its amendment; T1 review finding B1):
//
//   V = Pi_N [ d_xi I_M f(q) + I_M ( B(q~) d_xi q~ ) ],   M = (Mx, Mt) >= 2N + 1 by default,
//
// f and B d_xi q~ are evaluated pointwise on the padded tensor CGL grid (Mx+1) x (Mt+1),
// returned to coefficients by the DCT-I of sizes Mx, Mt, the xi-derivative is applied to the
// UNPROJECTED degree-Mx interpolant, and the unweighted L^2 projection Pi_N is applied last
// in both directions. For integrands that are polynomials of degree <= M (e.g. the gravity
// terms A rho d_xi phi, A rho u d_xi phi, which are products of the unknowns with a
// geometry derivative), I_M is exact, so these are "exact product, then Pi_N" (#29 item 3);
// the rational terms (u = q1/q0, p(rho, e)) are padded interpolation then Pi_N (#29 item 4).
// The element residual is nu [V + lifted face terms] in the slab (T1 C5); the slab driver
// is a later WP.
//
// Face term: fluctuations at the Mt+1 CGL tau-nodes of the face traces, then DCT-I and
// Pi_N in tau. Because xi = +-1 are CGL lines of the padded grid, the xi-trace of the volume
// interpolant I_M f equals I_Mt of the pointwise flux trace, so the flux parts of D^-/+ use
// the same representation as the volume flux (T1 hypothesis (H), C6) and the element
// balance (T1 3.4) holds.
//
// The padding (Mx, Mt) is a parameter of the struct element_kernel, so the volume term
// and the face fluctuations of one discretization always use the same tau-grid
// (hypothesis (H) cannot be broken by mismatched arguments).
//
// Element well-balancing (docs/euler.md): exact for hydrostatic states at rest whose
// unknowns are in P_N, which for constant density on a curved/inclined pipe requires
// deg A + deg phi <= N (always met for constant A per element); otherwise the balance holds
// only up to the projection error (test volume_term_balance_beyond_degree_condition).
// The geometry must provide C^0 potential traces (phi interpolated, not projected, at the
// element ends) for total energy A rho (E + phi) to be conserved across faces.
//
// Status: every kernel returns the worst eos_status over all evaluated states; on invalid
// the outputs are zero and must not be used (slab: CallbackStatus::inadmissible, #40).
//
// Only stdg::cheb (typed coefficient/nodal API, #39) is used for polynomial operations
// (PLAN.md D15).

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>

#include "stdg/cheb/cheb.hpp"
#include "stdg/cheb/typed.hpp"
#include "stdg/core.hpp"
#include "stdg/euler/dual.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/euler/fluctuation.hpp"
#include "stdg/euler/state.hpp"

namespace stdg::euler {

namespace typed = stdg::cheb::typed;

/// Number of reals in one element (3 components, (N+1)^2 coefficients each).
template <std::size_t N>
inline constexpr std::size_t element_size = 3 * (N + 1) * (N + 1);

/// Geometry of one element as xi-series (reference coordinate; derivatives are in xi).
template <std::size_t N>
struct element_geometry {
  typed::coeffs<N> area{};
  typed::coeffs<N> phi{};
};

/// A tau-series per conservative component (face quantities).
template <std::size_t N>
using face_series = std::array<typed::coeffs<N>, 3>;

/// D^-, D^+ as tau-series, and the worst evaluation status at the face.
template <std::size_t N>
struct face_fluctuation_series {
  face_series<N> dm{};  ///< lifted into the left element with l^+(xi)
  face_series<N> dp{};  ///< lifted into the right element with l^-(xi)
  eos_status status = eos_status::in_table;
};

/// xi-trace of one element at xi = +1 (side > 0) or -1 (side < 0): tau-series per component.
template <std::size_t N>
[[nodiscard]] face_series<N> xi_trace(std::span<const real> U, int side) {
  constexpr std::size_t nc = (N + 1) * (N + 1);
  expects(U.size() == element_size<N>, "xi_trace: element size");
  const auto e = cheb::trace_functional<N>(side > 0 ? cheb::endpoint::plus : cheb::endpoint::minus);
  face_series<N> t{};
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t b = 0; b <= N; ++b) {
      real v = 0;
      for (std::size_t a = 0; a <= N; ++a) v += e[a] * U[c * nc + b * (N + 1) + a];
      t[c][b] = v;
    }
  return t;
}

/// Face geometry: values of A and phi at xi = +1 (side > 0) or -1 of an element.
template <std::size_t N>
[[nodiscard]] geometry face_geometry(const element_geometry<N>& g, int side) {
  const real x = side > 0 ? 1.0 : -1.0;
  return geometry{typed::eval(g.area, x), typed::eval(g.phi, x)};
}

/// out += l^+(xi) (x) D^-(tau): right-face contribution of the element left of the face.
template <std::size_t N>
void lift_right_face(const face_series<N>& dm, std::span<real> out) {
  constexpr std::size_t nc = (N + 1) * (N + 1);
  const auto& l = cheb::lift_plus<N>();
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t b = 0; b <= N; ++b)
      for (std::size_t a = 0; a <= N; ++a) out[c * nc + b * (N + 1) + a] += l[a] * dm[c][b];
}

/// out += l^-(xi) (x) D^+(tau): left-face contribution of the element right of the face.
template <std::size_t N>
void lift_left_face(const face_series<N>& dp, std::span<real> out) {
  constexpr std::size_t nc = (N + 1) * (N + 1);
  const auto& l = cheb::lift_minus<N>();
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t b = 0; b <= N; ++b)
      for (std::size_t a = 0; a <= N; ++a) out[c * nc + b * (N + 1) + a] += l[a] * dp[c][b];
}

/// D17 magnitude of the element unknowns (PLAN.md D17): for each conservative component c
/// the maximum over the (N+1) x (N+1) CGL nodes of magnitude(q; A), written to every
/// coefficient of component c (out has element_size<N> entries). The coefficients are scaled
/// per element and field, so a Chebyshev coefficient of a component has the scale of the
/// component. Inadmissible nodes are skipped; an element without admissible node gets zeros
/// (d17_scales then uses 1).
template <std::size_t N, Eos E>
void element_magnitude(const E& eos, std::span<const real> U, const element_geometry<N>& geo,
                       std::span<real> out) {
  constexpr std::size_t nc = (N + 1) * (N + 1);
  expects(U.size() == element_size<N> && out.size() == element_size<N>,
          "element_magnitude: element size");
  using local = typed::coeffs2<N, N>;
  std::array<typed::nodal2<N, N>, 3> Q{};
  for (std::size_t c = 0; c < 3; ++c)
    Q[c] = typed::to_nodes<N, N>(local::from_view(std::span<const real, nc>(U.data() + c * nc, nc)));
  const auto A = typed::to_nodes<N>(geo.area);
  vec3<real> m{0.0, 0.0, 0.0};
  for (std::size_t j = 0; j <= N; ++j)
    for (std::size_t k = 0; k <= N; ++k) {
      const auto u = magnitude(eos, vec3<real>{Q[0](k, j), Q[1](k, j), Q[2](k, j)}, A[k]);
      for (std::size_t c = 0; c < 3; ++c) m[c] = std::max(m[c], u[c]);
    }
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t i = 0; i < nc; ++i) out[c * nc + i] = m[c];
}

/// Element and face kernels of degree N with padded CGL grids (Mx, Mt), Mx, Mt >= N.
/// Default Mx = Mt = 2N+1 (#29 amendment). One instance = one consistent discretization.
template <std::size_t N, std::size_t Mx = 2 * N + 1, std::size_t Mt = 2 * N + 1>
struct element_kernel {
  static_assert(N >= 1 && Mx >= N && Mt >= N);
  static constexpr std::size_t nc = (N + 1) * (N + 1);
  using grid = typed::nodal2<Mx, Mt>;     // (xi-node, tau-node), xi fastest
  using wide = typed::coeffs2<Mx, Mt>;    // unprojected interpolant
  using local = typed::coeffs2<N, N>;     // element coefficients of one component

  /// Declared operation count n of one element residual entry, for the D17 rounding bound
  /// gamma_n (stdg/solver/scaling.hpp): the pointwise kernel, then the longest accumulation
  /// chain of the polynomial operations applied to it: DCT-I in xi and tau (Mx+1, Mt+1 terms),
  /// the xi-derivative recursion (Mx), Pi_N in both directions (Mx+1, Mt+1), and the lifted face
  /// and time terms (2 (N+1)). An a priori count, not a tolerance.
  static constexpr long operation_count = pointwise_operation_count +
                                          static_cast<long>(3 * Mx + 2 * Mt + 2 * N + 6);

  /// Volume term V = Pi_N[d_xi I_M f + I_M(B d_xi q~)] (see header). Returns the worst status.
  template <Eos E>
  static eos_status volume_term(const E& eos, std::span<const real> U, const element_geometry<N>& geo,
                                std::span<real> out) {
    expects(U.size() == element_size<N> && out.size() == element_size<N>, "volume_term: element size");
    return pipeline(eos, U, {}, geo, out);
  }

  /// Directional derivative dV = V'(U)[dU] (exact; for KINSOL Jv and block assembly).
  template <Eos E>
  static eos_status volume_tangent(const E& eos, std::span<const real> U, std::span<const real> dU,
                                   const element_geometry<N>& geo, std::span<real> out) {
    expects(U.size() == element_size<N> && dU.size() == element_size<N> && out.size() == element_size<N>,
            "volume_tangent: element size");
    return pipeline(eos, U, dU, geo, out);
  }

  /// D^-/+ at the Mt+1 CGL tau-nodes of the face traces, then DCT-I and Pi_N in tau.
  template <Eos E>
  [[nodiscard]] static face_fluctuation_series<N> face_fluctuations(const E& eos, const face_series<N>& tl,
                                                                    const face_series<N>& tr,
                                                                    const geometry& gl, const geometry& gr,
                                                                    const fluctuation_options& opt = {}) {
    std::array<typed::nodal<Mt>, 3> vl{}, vr{}, vm{}, vp{};
    for (std::size_t c = 0; c < 3; ++c) {
      vl[c] = typed::to_nodes<Mt>(tl[c]);
      vr[c] = typed::to_nodes<Mt>(tr[c]);
    }
    face_fluctuation_series<N> s{};
    for (std::size_t j = 0; j <= Mt; ++j) {
      const vec3<real> ql{vl[0][j], vl[1][j], vl[2][j]}, qr{vr[0][j], vr[1][j], vr[2][j]};
      const auto r = fluctuations(eos, ql, qr, gl, gr, opt);
      s.status = worst(s.status, r.status);
      if (r.status == eos_status::invalid) return face_fluctuation_series<N>{{}, {}, eos_status::invalid};
      for (std::size_t c = 0; c < 3; ++c) {
        vm[c][j] = r.dm[c];
        vp[c][j] = r.dp[c];
      }
    }
    for (std::size_t c = 0; c < 3; ++c) {
      s.dm[c] = typed::project<N>(typed::from_nodes(vm[c]));
      s.dp[c] = typed::project<N>(typed::from_nodes(vp[c]));
    }
    return s;
  }

  /// Exact derivative of face_fluctuations with respect to the face loss coefficient K
  /// (opt.form_loss, reference area opt.form_loss_area): fluctuations_dK at the Mt+1 CGL
  /// tau-nodes, DCT-I and Pi_N in tau (D33; the column of a calibrated K, T8 §8).
  template <Eos E>
  [[nodiscard]] static face_fluctuation_series<N> face_loss_derivative(const E& eos, const face_series<N>& tl,
                                                                       const face_series<N>& tr,
                                                                       const geometry& gl, const geometry& gr,
                                                                       const fluctuation_options& opt) {
    std::array<typed::nodal<Mt>, 3> vl{}, vr{}, vm{}, vp{};
    for (std::size_t c = 0; c < 3; ++c) {
      vl[c] = typed::to_nodes<Mt>(tl[c]);
      vr[c] = typed::to_nodes<Mt>(tr[c]);
    }
    face_fluctuation_series<N> s{};
    for (std::size_t j = 0; j <= Mt; ++j) {
      const vec3<real> ql{vl[0][j], vl[1][j], vl[2][j]}, qr{vr[0][j], vr[1][j], vr[2][j]};
      const auto r = fluctuations_dK(eos, ql, qr, gl, gr, opt);
      s.status = worst(s.status, r.status);
      if (r.status == eos_status::invalid) return face_fluctuation_series<N>{{}, {}, eos_status::invalid};
      for (std::size_t c = 0; c < 3; ++c) {
        vm[c][j] = r.dm[c];
        vp[c][j] = r.dp[c];
      }
    }
    for (std::size_t c = 0; c < 3; ++c) {
      s.dm[c] = typed::project<N>(typed::from_nodes(vm[c]));
      s.dp[c] = typed::project<N>(typed::from_nodes(vp[c]));
    }
    return s;
  }

private:
  template <Eos E>
  static eos_status pipeline(const E& eos, std::span<const real> U, std::span<const real> dU,
                             const element_geometry<N>& geo, std::span<real> out) {
    const bool tangent = !dU.empty();
    std::array<grid, 3> Q{}, dQ{}, F{}, G{};
    for (std::size_t c = 0; c < 3; ++c) {
      Q[c] = typed::to_nodes<Mx, Mt>(local::from_view(std::span<const real, nc>(U.data() + c * nc, nc)));
      if (tangent) dQ[c] = typed::to_nodes<Mx, Mt>(local::from_view(std::span<const real, nc>(dU.data() + c * nc, nc)));
    }
    const auto A = typed::to_nodes<Mx>(geo.area);
    const auto dA = typed::to_nodes<Mx>(typed::derivative(geo.area));
    const auto dphi = typed::to_nodes<Mx>(typed::derivative(geo.phi));
    eos_status st = eos_status::in_table;
    for (std::size_t j = 0; j <= Mt; ++j)
      for (std::size_t k = 0; k <= Mx; ++k) {
        if (tangent) {
          vec3<dual<1>> q{};
          for (std::size_t c = 0; c < 3; ++c) {
            q[c] = dual<1>(Q[c](k, j));
            q[c].d[0] = dQ[c](k, j);
          }
          const auto w = to_primitive(eos, q, A[k]);  // one EOS evaluation per node
          st = worst(st, w.status);
          if (!w.valid()) break;
          const auto f = flux(q, w, A[k]);
          const auto g = nonconservative(q, w, dA[k], dphi[k]);
          for (std::size_t c = 0; c < 3; ++c) {
            F[c](k, j) = f[c].d[0];
            G[c](k, j) = g[c].d[0];
          }
        } else {
          const vec3<real> q{Q[0](k, j), Q[1](k, j), Q[2](k, j)};
          const auto w = to_primitive(eos, q, A[k]);  // one EOS evaluation per node
          st = worst(st, w.status);
          if (!w.valid()) break;
          const auto f = flux(q, w, A[k]);
          const auto g = nonconservative(q, w, dA[k], dphi[k]);
          for (std::size_t c = 0; c < 3; ++c) {
            F[c](k, j) = f[c];
            G[c](k, j) = g[c];
          }
        }
      }
    if (st == eos_status::invalid) {
      for (real& x : out) x = 0;
      return st;
    }
    for (std::size_t c = 0; c < 3; ++c) {
      wide Cf = typed::from_nodes(F[c]);
      for (std::size_t m = 0; m <= Mt; ++m) {  // d_xi of the UNPROJECTED interpolant
        typed::coeffs<Mx> row{};
        for (std::size_t l = 0; l <= Mx; ++l) row[l] = Cf(l, m);
        row = typed::derivative(row);
        for (std::size_t l = 0; l <= Mx; ++l) Cf(l, m) = row[l];
      }
      Cf += typed::from_nodes(G[c]);
      typed::project<N, N>(Cf).store(std::span<real, nc>(out.data() + c * nc, nc));  // Pi_N last
    }
    return st;
  }
};

}  // namespace stdg::euler
