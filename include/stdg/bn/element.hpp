#pragma once
// Chebyshev space-time element kernels of the n-phase Baer-Nunziato model.
// Owner: WP-BN (issue #80). Same discretization as stdg::euler::element_kernel (T1 C2, C5,
// C6, C8; issue #29 and its amendment), for m = 4n - 1 components and with the
// non-conservative product acting on d_xi q.
//
// Layout (T1 C2): U[c (N+1)^2 + b (N+1) + a] is the coefficient of T_a(xi) T_b(tau) of
// component c (xi fastest). Geometry (A, phi) per element as xi-series of degree N.
//
// Volume term:
//
//   V = Pi_N [ d_xi I_M f(q) + I_M ( B(q~) d_xi q~ - (ds/2) S(q) ) ],   M = (Mx, Mt),
//
// evaluated pointwise on the padded tensor CGL grid; d_xi q is the exact derivative of the
// degree-N unknowns, the xi-derivative of the flux acts on the UNPROJECTED interpolant and
// Pi_N is applied last. Face term: fluctuations at the Mt+1 CGL tau-nodes of the traces,
// then DCT-I and Pi_N in tau.
//
// Status: every kernel returns the worst eos_status over the evaluated states; on invalid
// the outputs are zero and must not be used. Only stdg::cheb is used for polynomial
// operations (PLAN.md D15).

#include <array>
#include <cstddef>
#include <span>

#include "stdg/bn/law.hpp"
#include "stdg/cheb/cheb.hpp"
#include "stdg/cheb/typed.hpp"
#include "stdg/core.hpp"
#include "stdg/euler/element.hpp"

namespace stdg::bn {

namespace typed = stdg::cheb::typed;
using euler::element_geometry;
using euler::face_geometry;

/// tau-series of all components at a face, [c][b].
template <std::size_t m, std::size_t N>
using face_series = std::array<typed::coeffs<N>, m>;

template <std::size_t m, std::size_t N>
struct face_fluctuation_series {
  face_series<m, N> dm{};  ///< lifted into the left element with l^+(xi)
  face_series<m, N> dp{};  ///< lifted into the right element with l^-(xi)
  eos_status status = eos_status::in_table;
};

/// Element and face kernels of degree N with padded CGL grids (Mx, Mt).
template <std::size_t N, std::size_t Mx = 2 * N + 1, std::size_t Mt = 2 * N + 1>
struct element_kernel {
  static_assert(N >= 1 && Mx >= N && Mt >= N);
  static constexpr std::size_t nc = (N + 1) * (N + 1);  ///< coefficients per component
  using grid = typed::nodal2<Mx, Mt>;
  using wide = typed::coeffs2<Mx, Mt>;
  using local = typed::coeffs2<N, N>;

  /// Number of reals of one element of an m-component law.
  template <std::size_t m>
  static constexpr std::size_t element_size = m * nc;

  /// xi-trace at xi = +1 (side > 0) or -1: tau-series per component.
  template <std::size_t m>
  [[nodiscard]] static face_series<m, N> xi_trace(std::span<const real> U, int side) {
    expects(U.size() == m * nc, "bn::xi_trace: element size");
    const auto e = cheb::trace_functional<N>(side > 0 ? cheb::endpoint::plus : cheb::endpoint::minus);
    face_series<m, N> t{};
    for (std::size_t c = 0; c < m; ++c)
      for (std::size_t b = 0; b <= N; ++b) {
        real v = 0;
        for (std::size_t a = 0; a <= N; ++a) v += e[a] * U[c * nc + b * (N + 1) + a];
        t[c][b] = v;
      }
    return t;
  }

  /// out += l^+(xi) (x) D^-(tau) (side > 0: right face of the element left of the face), or
  /// out += l^-(xi) (x) D^+(tau) (side < 0).
  template <std::size_t m>
  static void lift_face(const face_series<m, N>& d, int side, std::span<real> out) {
    expects(out.size() == m * nc, "bn::lift_face: element size");
    const auto& l = side > 0 ? cheb::lift_plus<N>() : cheb::lift_minus<N>();
    for (std::size_t c = 0; c < m; ++c)
      for (std::size_t b = 0; b <= N; ++b)
        for (std::size_t a = 0; a <= N; ++a) out[c * nc + b * (N + 1) + a] += l[a] * d[c][b];
  }

  /// Volume term (see header); half_ds = ds/2 scales the source. Returns the worst status.
  template <PhaseEos... E>
  static eos_status volume_term(const law<E...>& L, std::span<const real> U, const element_geometry<N>& geo,
                                real half_ds, std::span<real> out) {
    return pipeline(L, U, {}, geo, half_ds, out);
  }

  /// Exact directional derivative dV = V'(U)[dU].
  template <PhaseEos... E>
  static eos_status volume_tangent(const law<E...>& L, std::span<const real> U, std::span<const real> dU,
                                   const element_geometry<N>& geo, real half_ds, std::span<real> out) {
    expects(dU.size() == U.size(), "bn::volume_tangent: element size");
    return pipeline(L, U, dU, geo, half_ds, out);
  }

  /// D^-/+ at the Mt+1 CGL tau-nodes of the face traces, then DCT-I and Pi_N in tau.
  template <PhaseEos... E>
  [[nodiscard]] static face_fluctuation_series<law<E...>::m, N> face_fluctuations(
      const law<E...>& L, const face_series<law<E...>::m, N>& tl, const face_series<law<E...>::m, N>& tr,
      const geometry& gl, const geometry& gr) {
    constexpr std::size_t m = law<E...>::m;
    std::array<typed::nodal<Mt>, m> vl{}, vr{}, vm{}, vp{};
    for (std::size_t c = 0; c < m; ++c) {
      vl[c] = typed::to_nodes<Mt>(tl[c]);
      vr[c] = typed::to_nodes<Mt>(tr[c]);
    }
    face_fluctuation_series<m, N> s{};
    for (std::size_t j = 0; j <= Mt; ++j) {
      std::array<real, m> ql{}, qr{};
      for (std::size_t c = 0; c < m; ++c) {
        ql[c] = vl[c][j];
        qr[c] = vr[c][j];
      }
      const auto r = L.template fluctuations_t<real>(ql, qr, {gl.area, gl.phi}, {gr.area, gr.phi});
      s.status = worst(s.status, r.status);
      if (r.status == eos_status::invalid) return face_fluctuation_series<m, N>{{}, {}, eos_status::invalid};
      for (std::size_t c = 0; c < m; ++c) {
        vm[c][j] = r.dm[c];
        vp[c][j] = r.dp[c];
      }
    }
    for (std::size_t c = 0; c < m; ++c) {
      s.dm[c] = typed::project<N>(typed::from_nodes(vm[c]));
      s.dp[c] = typed::project<N>(typed::from_nodes(vp[c]));
    }
    return s;
  }

private:
  /// Nodal values of a component and of its xi-derivative on the padded grid.
  static void to_grid(const real* Uc, grid& Q, grid& dQ) {
    const local c = local::from_view(std::span<const real, nc>(Uc, nc));
    Q = typed::to_nodes<Mx, Mt>(c);
    local d{};
    for (std::size_t b = 0; b <= N; ++b) {
      typed::coeffs<N> row{};
      for (std::size_t a = 0; a <= N; ++a) row[a] = c(a, b);
      row = typed::derivative(row);
      for (std::size_t a = 0; a <= N; ++a) d(a, b) = row[a];
    }
    dQ = typed::to_nodes<Mx, Mt>(d);
  }

  template <PhaseEos... E>
  static eos_status pipeline(const law<E...>& L, std::span<const real> U, std::span<const real> dU,
                             const element_geometry<N>& geo, real half_ds, std::span<real> out) {
    constexpr std::size_t n = law<E...>::n;
    constexpr std::size_t m = law<E...>::m;
    expects(U.size() == m * nc && out.size() == m * nc, "bn::volume_term: element size");
    const bool tangent = !dU.empty();
    std::array<grid, m> Q{}, Qx{}, dQ{}, dQx{}, F{}, G{};
    for (std::size_t c = 0; c < m; ++c) {
      to_grid(U.data() + c * nc, Q[c], Qx[c]);
      if (tangent) to_grid(dU.data() + c * nc, dQ[c], dQx[c]);
    }
    const auto A = typed::to_nodes<Mx>(geo.area);
    const auto dA = typed::to_nodes<Mx>(typed::derivative(geo.area));
    const auto dphi = typed::to_nodes<Mx>(typed::derivative(geo.phi));
    eos_status st = eos_status::in_table;
    // One node: f and g = B d_xi q~ - (ds/2) S from one primitive state.
    auto node = [&]<class T>(const qvec<T, n>& q, const qvec<T, n>& qx, std::size_t k, qvec<T, n>& f,
                             qvec<T, n>& g) {
      const state<T, n> w = to_primitive(L.eos, q, A[k]);
      st = worst(st, w.status);
      if (!w.valid()) return false;
      f = flux(w, q);
      g = nonconservative(w, q, qx, dA[k], dphi[k], L.options.dalton);
      if (n >= 2) {
        const qvec<T, n> s = relaxation_source(w, L.relax).s;
        for (std::size_t c = 0; c < m; ++c) g[c] = g[c] - half_ds * s[c];
      }
      return true;
    };
    bool ok = true;
    for (std::size_t j = 0; j <= Mt && ok; ++j)
      for (std::size_t k = 0; k <= Mx && ok; ++k) {
        if (tangent) {
          qvec<dual<1>, n> q{}, qx{}, f{}, g{};
          for (std::size_t c = 0; c < m; ++c) {
            q[c] = dual<1>(Q[c](k, j));
            q[c].d[0] = dQ[c](k, j);
            qx[c] = dual<1>(Qx[c](k, j));
            qx[c].d[0] = dQx[c](k, j);
          }
          ok = node(q, qx, k, f, g);
          if (ok)
            for (std::size_t c = 0; c < m; ++c) {
              F[c](k, j) = f[c].d[0];
              G[c](k, j) = g[c].d[0];
            }
        } else {
          qvec<real, n> q{}, qx{}, f{}, g{};
          for (std::size_t c = 0; c < m; ++c) {
            q[c] = Q[c](k, j);
            qx[c] = Qx[c](k, j);
          }
          ok = node(q, qx, k, f, g);
          if (ok)
            for (std::size_t c = 0; c < m; ++c) {
              F[c](k, j) = f[c];
              G[c](k, j) = g[c];
            }
        }
      }
    if (st == eos_status::invalid) {
      for (real& x : out) x = 0;
      return st;
    }
    for (std::size_t c = 0; c < m; ++c) {
      wide Cf = typed::from_nodes(F[c]);
      for (std::size_t b = 0; b <= Mt; ++b) {  // d_xi of the UNPROJECTED interpolant
        typed::coeffs<Mx> row{};
        for (std::size_t l = 0; l <= Mx; ++l) row[l] = Cf(l, b);
        row = typed::derivative(row);
        for (std::size_t l = 0; l <= Mx; ++l) Cf(l, b) = row[l];
      }
      Cf += typed::from_nodes(G[c]);
      typed::project<N, N>(Cf).store(std::span<real, nc>(out.data() + c * nc, nc));  // Pi_N last
    }
    return st;
  }
};

}  // namespace stdg::bn
