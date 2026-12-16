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
// Only stdg::cheb is used for polynomial operations (PLAN.md D15).

#include <array>
#include <cstddef>
#include <span>

#include "stdg/cheb/cheb.hpp"
#include "stdg/core.hpp"
#include "stdg/euler/dual.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/euler/fluctuation.hpp"
#include "stdg/euler/state.hpp"

namespace stdg::euler {

/// Number of reals in one element (3 components, (N+1)^2 coefficients each).
template <std::size_t N>
inline constexpr std::size_t element_size = 3 * (N + 1) * (N + 1);

/// Geometry of one element as xi-series (reference coordinate; derivatives are in xi).
template <std::size_t N>
struct element_geometry {
  cheb::coeffs<N> area{};
  cheb::coeffs<N> phi{};
};

/// A tau-series per conservative component (face quantities).
template <std::size_t N>
using face_series = std::array<cheb::coeffs<N>, 3>;

namespace detail {

/// E(k, n) = T_n(x_k), x_k the CGL nodes of degree M: values on the padded grid of a
/// degree-N series.
template <std::size_t N, std::size_t M>
[[nodiscard]] const cheb::matrix<M + 1, N + 1>& padded_values_matrix() {
  static const cheb::matrix<M + 1, N + 1> E = [] {
    cheb::matrix<M + 1, N + 1> m{};
    const auto& x = cheb::cgl_nodes<M>();
    for (std::size_t k = 0; k <= M; ++k) {
      const auto b = cheb::basis_values<N>(x[k]);
      for (std::size_t n = 0; n <= N; ++n) m(k, n) = b[n];
    }
    return m;
  }();
  return E;
}

/// Grid values G[j][k] (tau-node j, xi-node k) of one component of U.
template <std::size_t N, std::size_t Mx, std::size_t Mt>
[[nodiscard]] std::array<real, (Mt + 1) * (Mx + 1)> to_grid(std::span<const real> Uc) {
  const auto& Ex = padded_values_matrix<N, Mx>();
  const auto& Et = padded_values_matrix<N, Mt>();
  std::array<real, (N + 1) * (Mx + 1)> tmp{};  // [b][k]
  for (std::size_t b = 0; b <= N; ++b)
    for (std::size_t k = 0; k <= Mx; ++k) {
      real s = 0;
      for (std::size_t a = 0; a <= N; ++a) s += Ex(k, a) * Uc[b * (N + 1) + a];
      tmp[b * (Mx + 1) + k] = s;
    }
  std::array<real, (Mt + 1) * (Mx + 1)> G{};
  for (std::size_t j = 0; j <= Mt; ++j)
    for (std::size_t k = 0; k <= Mx; ++k) {
      real s = 0;
      for (std::size_t b = 0; b <= N; ++b) s += Et(j, b) * tmp[b * (Mx + 1) + k];
      G[j * (Mx + 1) + k] = s;
    }
  return G;
}

/// Coefficients C[m][l] (tau-degree m, xi-degree l) of the tensor CGL interpolant of G.
template <std::size_t Mx, std::size_t Mt>
[[nodiscard]] std::array<real, (Mt + 1) * (Mx + 1)> to_coeffs(const std::array<real, (Mt + 1) * (Mx + 1)>& G) {
  const auto& Wx = cheb::values_to_coeffs_matrix<Mx>();
  const auto& Wt = cheb::values_to_coeffs_matrix<Mt>();
  std::array<real, (Mt + 1) * (Mx + 1)> tmp{};
  for (std::size_t j = 0; j <= Mt; ++j)
    for (std::size_t l = 0; l <= Mx; ++l) {
      real s = 0;
      for (std::size_t k = 0; k <= Mx; ++k) s += Wx(l, k) * G[j * (Mx + 1) + k];
      tmp[j * (Mx + 1) + l] = s;
    }
  std::array<real, (Mt + 1) * (Mx + 1)> C{};
  for (std::size_t m = 0; m <= Mt; ++m)
    for (std::size_t l = 0; l <= Mx; ++l) {
      real s = 0;
      for (std::size_t j = 0; j <= Mt; ++j) s += Wt(m, j) * tmp[j * (Mx + 1) + l];
      C[m * (Mx + 1) + l] = s;
    }
  return C;
}

/// xi-derivative of each tau-row of C (exact on P_Mx).
template <std::size_t Mx, std::size_t Mt>
void differentiate_xi(std::array<real, (Mt + 1) * (Mx + 1)>& C) {
  for (std::size_t m = 0; m <= Mt; ++m) {
    std::array<real, Mx + 1> row{};
    for (std::size_t l = 0; l <= Mx; ++l) row[l] = C[m * (Mx + 1) + l];
    row = cheb::derivative(row);
    for (std::size_t l = 0; l <= Mx; ++l) C[m * (Mx + 1) + l] = row[l];
  }
}

/// out[b][a] = (Pi_N^tau Pi_N^xi C)[b][a].
template <std::size_t N, std::size_t Mx, std::size_t Mt>
void project(const std::array<real, (Mt + 1) * (Mx + 1)>& C, std::span<real> out) {
  const auto& Px = cheb::l2_projection_matrix<N, Mx + 1>();
  const auto& Pt = cheb::l2_projection_matrix<N, Mt + 1>();
  std::array<real, (Mt + 1) * (N + 1)> tmp{};
  for (std::size_t m = 0; m <= Mt; ++m)
    for (std::size_t a = 0; a <= N; ++a) {
      real s = 0;
      for (std::size_t l = 0; l <= Mx; ++l) s += Px(a, l) * C[m * (Mx + 1) + l];
      tmp[m * (N + 1) + a] = s;
    }
  for (std::size_t b = 0; b <= N; ++b)
    for (std::size_t a = 0; a <= N; ++a) {
      real s = 0;
      for (std::size_t m = 0; m <= Mt; ++m) s += Pt(b, m) * tmp[m * (N + 1) + a];
      out[b * (N + 1) + a] = s;
    }
}

/// Shared volume pipeline. `point(q, dq, area, dA, dphi, f, g)` writes the pointwise flux
/// part f and non-conservative part g (values or directional derivatives).
template <std::size_t N, std::size_t Mx, std::size_t Mt, class Point>
void volume_pipeline(std::span<const real> U, std::span<const real> dU, const element_geometry<N>& geo,
                     std::span<real> out, Point&& point) {
  constexpr std::size_t nc = (N + 1) * (N + 1);
  constexpr std::size_t ng = (Mt + 1) * (Mx + 1);
  std::array<std::array<real, ng>, 3> Q{}, dQ{}, F{}, G{};
  for (std::size_t c = 0; c < 3; ++c) {
    Q[c] = to_grid<N, Mx, Mt>(U.subspan(c * nc, nc));
    if (!dU.empty()) dQ[c] = to_grid<N, Mx, Mt>(dU.subspan(c * nc, nc));
  }
  const auto& x = cheb::cgl_nodes<Mx>();
  const auto dA = cheb::derivative(geo.area);
  const auto dphi = cheb::derivative(geo.phi);
  for (std::size_t k = 0; k <= Mx; ++k) {
    const real Ak = cheb::eval(geo.area, x[k]);
    const real dAk = cheb::eval(dA, x[k]);
    const real dphik = cheb::eval(dphi, x[k]);
    for (std::size_t j = 0; j <= Mt; ++j) {
      const std::size_t i = j * (Mx + 1) + k;
      const vec3<real> q{Q[0][i], Q[1][i], Q[2][i]};
      const vec3<real> dq{dQ[0][i], dQ[1][i], dQ[2][i]};
      vec3<real> f{}, g{};
      point(q, dq, Ak, dAk, dphik, f, g);
      for (std::size_t c = 0; c < 3; ++c) {
        F[c][i] = f[c];
        G[c][i] = g[c];
      }
    }
  }
  for (std::size_t c = 0; c < 3; ++c) {
    auto Cf = to_coeffs<Mx, Mt>(F[c]);
    differentiate_xi<Mx, Mt>(Cf);  // derivative of the unprojected interpolant
    const auto Cg = to_coeffs<Mx, Mt>(G[c]);
    for (std::size_t i = 0; i < ng; ++i) Cf[i] += Cg[i];
    project<N, Mx, Mt>(Cf, out.subspan(c * nc, nc));  // Pi_N last
  }
}

}  // namespace detail

/// Volume term V = Pi_N[d_xi I_M f + I_M(B d_xi q~)] of one element (see header).
template <std::size_t N, std::size_t Mx = 2 * N + 1, std::size_t Mt = 2 * N + 1, Eos E>
void volume_term(const E& eos, std::span<const real> U, const element_geometry<N>& geo, std::span<real> out) {
  expects(U.size() == element_size<N> && out.size() == element_size<N>, "volume_term: element size");
  detail::volume_pipeline<N, Mx, Mt>(
      U, {}, geo, out,
      [&](const vec3<real>& q, const vec3<real>&, real A, real dA, real dphi, vec3<real>& f, vec3<real>& g) {
        f = flux(eos, q, A);
        g = nonconservative(eos, q, A, dA, dphi);
      });
}

/// Directional derivative dV = V'(U)[dU] (exact; for KINSOL Jv and block assembly).
template <std::size_t N, std::size_t Mx = 2 * N + 1, std::size_t Mt = 2 * N + 1, Eos E>
void volume_tangent(const E& eos, std::span<const real> U, std::span<const real> dU,
                    const element_geometry<N>& geo, std::span<real> out) {
  expects(U.size() == element_size<N> && dU.size() == element_size<N> && out.size() == element_size<N>,
          "volume_tangent: element size");
  detail::volume_pipeline<N, Mx, Mt>(
      U, dU, geo, out,
      [&](const vec3<real>& q, const vec3<real>& dq, real A, real dA, real dphi, vec3<real>& f,
          vec3<real>& g) {
        vec3<dual<1>> qd{};
        for (std::size_t c = 0; c < 3; ++c) {
          qd[c] = dual<1>(q[c]);
          qd[c].d[0] = dq[c];
        }
        const auto fd = flux(eos, qd, A);
        const auto gd = nonconservative(eos, qd, A, dA, dphi);
        for (std::size_t c = 0; c < 3; ++c) {
          f[c] = fd[c].d[0];
          g[c] = gd[c].d[0];
        }
      });
}

/// xi-trace of one element at xi = +1 (side > 0) or -1 (side < 0): tau-series per component.
template <std::size_t N>
[[nodiscard]] face_series<N> xi_trace(std::span<const real> U, int side) {
  constexpr std::size_t nc = (N + 1) * (N + 1);
  const auto e = cheb::trace_functional<N>(side > 0 ? cheb::endpoint::plus : cheb::endpoint::minus);
  face_series<N> t{};
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t b = 0; b <= N; ++b) {
      real s = 0;
      for (std::size_t a = 0; a <= N; ++a) s += e[a] * U[c * nc + b * (N + 1) + a];
      t[c][b] = s;
    }
  return t;
}

/// Face geometry: values of A and phi at xi = +1 (side > 0) or -1 of an element.
template <std::size_t N>
[[nodiscard]] geometry face_geometry(const element_geometry<N>& g, int side) {
  return side > 0 ? geometry{cheb::trace_plus(g.area), cheb::trace_plus(g.phi)}
                  : geometry{cheb::trace_minus(g.area), cheb::trace_minus(g.phi)};
}

/// D^-, D^+ as tau-series: pointwise at the Mt+1 CGL tau-nodes, then DCT-I and Pi_N.
template <std::size_t N>
struct face_fluctuation_series {
  face_series<N> dm{};  ///< lifted into the left element with l^+(xi)
  face_series<N> dp{};  ///< lifted into the right element with l^-(xi)
};

template <std::size_t N, std::size_t Mt = 2 * N + 1, Eos E>
[[nodiscard]] face_fluctuation_series<N> face_fluctuations(const E& eos, const face_series<N>& tl,
                                                           const face_series<N>& tr, const geometry& gl,
                                                           const geometry& gr,
                                                           const fluctuation_options& opt = {}) {
  const auto& Et = detail::padded_values_matrix<N, Mt>();
  std::array<std::array<real, Mt + 1>, 3> vm{}, vp{};
  for (std::size_t j = 0; j <= Mt; ++j) {
    vec3<real> ql{}, qr{};
    for (std::size_t c = 0; c < 3; ++c)
      for (std::size_t b = 0; b <= N; ++b) {
        ql[c] += Et(j, b) * tl[c][b];
        qr[c] += Et(j, b) * tr[c][b];
      }
    const auto r = fluctuations(eos, ql, qr, gl, gr, opt);
    for (std::size_t c = 0; c < 3; ++c) {
      vm[c][j] = r.dm[c];
      vp[c][j] = r.dp[c];
    }
  }
  face_fluctuation_series<N> s{};
  for (std::size_t c = 0; c < 3; ++c) {
    s.dm[c] = cheb::l2_project<N>(cheb::values_to_coeffs<Mt>(vm[c]));
    s.dp[c] = cheb::l2_project<N>(cheb::values_to_coeffs<Mt>(vp[c]));
  }
  return s;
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

}  // namespace stdg::euler
