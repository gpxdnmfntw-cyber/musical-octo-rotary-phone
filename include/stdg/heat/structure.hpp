#pragma once
// Radial model of a heat structure: layers, gaps, elements and the spatial DG operator of
// T5 (docs/theory/T5-radial-conduction.md) in the enthalpy form. Owner: WP-HS (issue #96).
//
// Element kernel (T5 Defn. 2.1): on x in [x_a, x_b], x = x_m + h xi, the unknown is the
// Chebyshev series of the volumetric enthalpy H (J/m^3) and the Galerkin form of
//   C dH/dt = d/dx (a dT/dx) + f,   T = Theta(H),
// is used with the unweighted measure dx; the geometry enters only through (C, a, f):
//   r-form  (off axis)     x = r,     C = r,   a = r k,     f = r q''';
//   s-form  (axis element) x = s = r^2, C = 1/2, a = 2 s k, f = q'''/2.
// In both forms the flux a dT/dx is the heat flux per radian Phi = r k dT/dr, so faces and
// surfaces are written once in terms of Phi. The axis element has no face at r = 0
// (T5 Prop. 2.3); the s-form is T5's recommendation (E).
//
// Spatial residual at one time level (per radian; test function T_i on each element):
//   S_e[i] = (1/h) int a_h T_h' T_i' dxi                          volume, exact
//          - face terms (SIP between elements in contact; physical flux on gap faces)
//          + r_s q''_s T_i(xi_s)                                    wetted / Robin surfaces
//          - (M_e Vinv q'''_nodes)[i]                               source, f = C q'''
// with T_h = I_N[Theta(H(xi_j))], k_h = I_N[k(T_j)] (CGL interpolants, T5 Defn. 7.1), the
// safeguard of T5 §5.2 applied to k_h, a_h = geo * k_h (exact product) and the SIP penalty
// sigma = mu_L + mu_R, mu = a_f^2 e^T G^{-1} e / h with G the Gram matrix of T_0..T_{N-1}
// in the weight a_h (T5 Prop. 5.1). Every integral is of a polynomial and is evaluated
// exactly with the closed-form triple-product integrals of Chebyshev polynomials (no
// quadrature rule). Wall enthalpy per radian: E = sum_e (M_e Hc_e)[0] (T5 Prop. 7.2).
//
// The kernel is templated on the scalar type (heat/scalar.hpp): real values, complex step,
// forward-mode duals for the exact Jacobian blocks.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "stdg/cheb/runtime.hpp"
#include "stdg/core.hpp"
#include "stdg/heat/closure.hpp"
#include "stdg/heat/material.hpp"
#include "stdg/heat/scalar.hpp"

namespace stdg::heat {

/// Stefan-Boltzmann constant (W m^-2 K^-4), exact in the 2019 SI (2 pi^5 k^4 / (15 h^3 c^2)).
inline constexpr real stefan_boltzmann = 5.670374419e-8;

/// Interface between two layers that is not in perfect contact (fuel-clad gap). The gap is a
/// zero-thickness interface (T5 §9 (i)): heat capacity of the gas is neglected and the heat
/// flow per radian is Q = H_g (T_- - T_+) with
///   H_g = r_- h_contact + k_gas(T_m) / ln(r_+/r_-) + r_- sigma eps_eff (T_-^2 + T_+^2)(T_- + T_+),
/// T_m = (T_- + T_+)/2, eps_eff = 1 / (1/eps_- + (r_-/r_+)(1/eps_+ - 1)) (grey concentric
/// cylinders). The gas term needs width > 0; radiation is off when either emissivity is 0.
struct Gap {
  real width = 0;           ///< r_+ - r_- (m)
  real h_contact = 0;       ///< conductance referenced to r_- (W/(m^2 K)): contact + fixed gas
  std::optional<Material> gas;  ///< gas conductivity k(T) (only k is used)
  real emissivity_inner = 0, emissivity_outer = 0;
};

/// One material layer of the wall.
struct Layer {
  Material material;
  real r_outer = 0;          ///< outer radius (m)
  std::size_t elements = 1;  ///< elements of equal radial width
  std::size_t degree = 6;    ///< Chebyshev degree N >= 1 of each element
};

/// Radial description: layers from r_inner outwards; gaps[l] is the interface between layers
/// l and l+1 (nullopt: perfect contact, SIP face).
struct Geometry {
  real r_inner = 0;
  std::vector<Layer> layers;
  std::vector<std::optional<Gap>> gaps;
};

enum class Side { inner, outer };

namespace detail {

/// int_{-1}^{1} T_k dxi.
[[nodiscard]] inline real cheb_integral(std::size_t k) noexcept {
  return (k % 2 == 1) ? 0.0 : 2.0 / (1.0 - static_cast<real>(k) * static_cast<real>(k));
}
/// int_{-1}^{1} T_a T_b T_c dxi, from T_a T_b = (T_{a+b} + T_{|a-b|})/2.
[[nodiscard]] inline real triple_integral(std::size_t a, std::size_t b, std::size_t c) noexcept {
  const std::size_t s = a + b, d = a > b ? a - b : b - a;
  return 0.25 * (cheb_integral(s + c) + cheb_integral(s > c ? s - c : c - s) +
                 cheb_integral(d + c) + cheb_integral(d > c ? d - c : c - d));
}

/// Solve G y = b for a symmetric positive definite G (n x n, row-major) by LDL^T without
/// pivoting; generic scalar. G and b are overwritten.
template <class S>
void ldlt_solve(std::span<S> G, std::span<S> b, std::size_t n) {
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t k = 0; k < j; ++k) G[j * n + j] -= G[j * n + k] * G[j * n + k] * G[k * n + k];
    for (std::size_t i = j + 1; i < n; ++i) {
      for (std::size_t k = 0; k < j; ++k) G[i * n + j] -= G[i * n + k] * G[j * n + k] * G[k * n + k];
      G[i * n + j] = G[i * n + j] / G[j * n + j];
    }
  }
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t k = 0; k < i; ++k) b[i] -= G[i * n + k] * b[k];
  for (std::size_t i = 0; i < n; ++i) b[i] = b[i] / G[i * n + i];
  for (std::size_t i = n; i-- > 0;)
    for (std::size_t k = i + 1; k < n; ++k) b[i] -= G[k * n + i] * b[k];
}

/// Decide min_{xi in [-1,1]} p(xi) >= thr for the Chebyshev series c (degree N >= 1) by
/// subdivision: on [lo, hi] the series is re-expanded from its CGL values (exact for a
/// polynomial up to rounding); some value below thr refutes, c_0 - sum_{j>=1} |c_j| >= thr
/// proves; otherwise bisect. An interval at rounding width is accepted (the minimum is then
/// thr to rounding).
[[nodiscard]] inline bool series_min_at_least(std::span<const real> c, real thr) {
  const std::size_t N = c.size() - 1;
  std::vector<real> x(N + 1), v(N + 1), cc(N + 1);
  cheb::cgl_nodes(N, x);
  struct Iv {
    real lo, hi;
  };
  std::vector<Iv> stack{{-1.0, 1.0}};
  const real eps = std::numeric_limits<real>::epsilon();
  while (!stack.empty()) {
    const Iv I = stack.back();
    stack.pop_back();
    for (std::size_t k = 0; k <= N; ++k) {
      v[k] = cheb::eval(c, 0.5 * (I.lo + I.hi) + 0.5 * (I.hi - I.lo) * x[k]);
      if (!(v[k] >= thr)) return false;  // also false for NaN (D19: no bisection on NaN)
    }
    cheb::values_to_coeffs(v, cc);
    real lb = cc[0];
    for (std::size_t j = 1; j <= N; ++j) lb -= std::abs(cc[j]);
    if (lb >= thr || I.hi - I.lo <= 4 * eps) continue;
    const real mid = 0.5 * (I.lo + I.hi);
    stack.push_back({I.lo, mid});
    stack.push_back({mid, I.hi});
  }
  return true;
}

}  // namespace detail

/// Operators that depend only on the degree N.
struct DegreeOps {
  std::size_t N = 0;
  std::vector<real> nodes;  ///< CGL nodes cos(pi j/N), descending
  std::vector<real> V;      ///< V[j*(N+1)+m] = T_m(xi_j)
  std::vector<real> Vinv;   ///< nodal values -> coefficients
  std::vector<real> Wt;     ///< Wt[(l*(N+1)+m)*(N+1)+i] = int T_l T_m' T_i', l <= N+1
  std::vector<real> Gt;     ///< Gt[(l*N+p)*N+q] = int T_l T_p T_q, l <= N+1, p,q < N
  std::vector<real> dplus, dminus;  ///< T_m'(+1) = m^2, T_m'(-1) = (-1)^(m+1) m^2

  explicit DegreeOps(std::size_t n) : N(n) {
    expects(n >= 1, "heat::DegreeOps: degree >= 1");
    const std::size_t n1 = N + 1;
    nodes.resize(n1);
    cheb::cgl_nodes(N, nodes);
    V.resize(n1 * n1);
    Vinv.resize(n1 * n1);
    std::vector<real> e(n1), c(n1);
    for (std::size_t j = 0; j < n1; ++j)
      for (std::size_t m = 0; m < n1; ++m) {
        e.assign(n1, 0.0);
        e[m] = 1;
        V[j * n1 + m] = cheb::eval(e, nodes[j]);
      }
    for (std::size_t j = 0; j < n1; ++j) {
      e.assign(n1, 0.0);
      e[j] = 1;
      cheb::values_to_coeffs(e, c);
      for (std::size_t m = 0; m < n1; ++m) Vinv[m * n1 + j] = c[m];
    }
    std::vector<real> dc(n1 * n1);  // dc[m*n1+p]: coefficients of T_m'
    for (std::size_t m = 0; m < n1; ++m) {
      e.assign(n1, 0.0);
      e[m] = 1;
      cheb::derivative(e, std::span<real>(dc).subspan(m * n1, n1));
    }
    Wt.assign((N + 2) * n1 * n1, 0.0);
    for (std::size_t l = 0; l <= N + 1; ++l)
      for (std::size_t m = 0; m < n1; ++m)
        for (std::size_t i = 0; i < n1; ++i) {
          real s = 0;
          for (std::size_t p = 0; p < N; ++p)
            for (std::size_t q = 0; q < N; ++q)
              if (dc[m * n1 + p] != 0 && dc[i * n1 + q] != 0)
                s += dc[m * n1 + p] * dc[i * n1 + q] * detail::triple_integral(l, p, q);
          Wt[(l * n1 + m) * n1 + i] = s;
        }
    Gt.assign((N + 2) * N * N, 0.0);
    for (std::size_t l = 0; l <= N + 1; ++l)
      for (std::size_t p = 0; p < N; ++p)
        for (std::size_t q = 0; q < N; ++q) Gt[(l * N + p) * N + q] = detail::triple_integral(l, p, q);
    dplus.resize(n1);
    dminus.resize(n1);
    for (std::size_t m = 0; m < n1; ++m) {
      const real m2 = static_cast<real>(m * m);
      dplus[m] = m2;
      dminus[m] = (m % 2 == 0) ? -m2 : m2;
    }
  }
};

/// One radial element.
struct Element {
  enum class Form { axis_s, radial };
  Form form = Form::radial;
  std::size_t layer = 0, N = 0, offset = 0;  ///< offset: first coefficient in the station vector
  real xa = 0, xb = 0, xm = 0, h = 0;        ///< in x (r or s)
  real ra = 0, rb = 0;                       ///< physical radii of the ends
  real cg = 1;                               ///< a = cg x k
  real C0 = 0, C1 = 0;                       ///< C = C0 + C1 xi (mass weight)
  std::vector<real> M;                       ///< M[i*(N+1)+j] = h int C T_i T_j
  std::vector<real> r_nodes;                 ///< physical radius at the CGL nodes
  const DegreeOps* ops = nullptr;
  [[nodiscard]] std::size_t n1() const noexcept { return N + 1; }
};

/// Fluid-side inputs and outputs of the two surfaces at one time node.
template <class S>
struct SurfaceIO {
  std::span<const S> y[2];  ///< closure inputs (inner, outer)
  WallFlux<S> flux[2];      ///< computed q'' (W/m^2), outward from the wall
  S Ts[2]{S(0.0), S(0.0)};  ///< surface temperatures
};

/// Radial model: mesh, materials and the templated spatial residual.
class RadialModel {
public:
  RadialModel() = default;
  explicit RadialModel(Geometry g) : geo_(std::move(g)) {
    expects(!geo_.layers.empty(), "heat::RadialModel: at least one layer");
    expects(geo_.r_inner >= 0, "heat::RadialModel: r_inner >= 0");
    if (geo_.gaps.empty()) geo_.gaps.resize(geo_.layers.size() - 1);
    expects(geo_.gaps.size() + 1 == geo_.layers.size(), "heat::RadialModel: one gap entry per interface");
    real r0 = geo_.r_inner;
    std::size_t off = 0;
    for (std::size_t l = 0; l < geo_.layers.size(); ++l) {
      const Layer& L = geo_.layers[l];
      expects(L.r_outer > r0 && L.elements >= 1 && L.degree >= 1,
              "heat::RadialModel: layer radii increasing, elements >= 1, degree >= 1");
      const DegreeOps& ops = degree_ops(L.degree);
      layer_first_.push_back(elems_.size());
      const real dr = (L.r_outer - r0) / static_cast<real>(L.elements);
      for (std::size_t k = 0; k < L.elements; ++k) {
        Element e;
        e.layer = l;
        e.N = L.degree;
        e.offset = off;
        e.ops = &ops;
        e.ra = r0 + static_cast<real>(k) * dr;
        e.rb = (k + 1 == L.elements) ? L.r_outer : r0 + static_cast<real>(k + 1) * dr;
        if (e.ra == 0) {
          e.form = Element::Form::axis_s;
          e.xa = 0;
          e.xb = e.rb * e.rb;
          e.cg = 2;
        } else {
          e.form = Element::Form::radial;
          e.xa = e.ra;
          e.xb = e.rb;
          e.cg = 1;
        }
        e.xm = 0.5 * (e.xa + e.xb);
        e.h = 0.5 * (e.xb - e.xa);
        if (e.form == Element::Form::axis_s) {
          e.C0 = 0.5;
          e.C1 = 0;
        } else {
          e.C0 = e.xm;
          e.C1 = e.h;
        }
        const std::size_t n1 = e.n1();
        e.M.resize(n1 * n1);
        for (std::size_t i = 0; i < n1; ++i)
          for (std::size_t j = 0; j < n1; ++j)
            e.M[i * n1 + j] = e.h * (e.C0 * detail::triple_integral(0, i, j) +
                                     e.C1 * detail::triple_integral(1, i, j));
        e.r_nodes.resize(n1);
        for (std::size_t j = 0; j < n1; ++j) {
          const real x = e.xm + e.h * ops.nodes[j];
          e.r_nodes[j] = e.form == Element::Form::axis_s ? std::sqrt(std::max(x, 0.0)) : x;
        }
        off += n1;
        elems_.push_back(std::move(e));
      }
      r0 = L.r_outer + (l + 1 < geo_.layers.size() && geo_.gaps[l] ? geo_.gaps[l]->width : 0.0);
      if (l + 1 < geo_.layers.size() && geo_.gaps[l]) {
        expects(geo_.gaps[l]->width >= 0, "heat::RadialModel: gap width >= 0");
        expects(!geo_.gaps[l]->gas || geo_.gaps[l]->width > 0,
                "heat::RadialModel: gas conduction needs a gap width > 0");
      }
    }
    ndof_ = off;
  }

  [[nodiscard]] const Geometry& geometry() const noexcept { return geo_; }
  [[nodiscard]] std::size_t dofs() const noexcept { return ndof_; }
  [[nodiscard]] std::span<const Element> elements() const noexcept { return elems_; }
  [[nodiscard]] const Material& material(std::size_t layer) const { return geo_.layers.at(layer).material; }
  [[nodiscard]] real r_inner() const noexcept { return geo_.r_inner; }
  [[nodiscard]] real r_outer() const noexcept { return geo_.layers.back().r_outer; }
  [[nodiscard]] real surface_radius(Side s) const noexcept {
    return s == Side::inner ? r_inner() : r_outer();
  }
  /// Whether the inner boundary is a surface (false for a solid rod).
  [[nodiscard]] bool has_inner_surface() const noexcept { return r_inner() > 0; }

  /// Wall enthalpy per radian of the coefficient vector H (J/m per radian).
  [[nodiscard]] real energy(std::span<const real> H) const {
    real E = 0;
    for (const Element& e : elems_)
      for (std::size_t j = 0; j < e.n1(); ++j) E += e.M[j] * H[e.offset + j];
    return E;
  }

  /// Coefficients of the interpolant of nodal values f(element, node) into out (dofs()).
  void interpolate(const std::function<real(const Element&, std::size_t)>& f,
                   std::span<real> out) const {
    for (const Element& e : elems_) {
      const std::size_t n1 = e.n1();
      for (std::size_t m = 0; m < n1; ++m) {
        real s = 0;
        for (std::size_t j = 0; j < n1; ++j) s += e.ops->Vinv[m * n1 + j] * f(e, j);
        out[e.offset + m] = s;
      }
    }
  }

  /// Mass-weighted L^2 projection (weight C, the wall's own inner product) of f(element, r)
  /// onto each element: H = M_e^{-1} h int C I_64[f] T_i dxi, with I_64 the CGL interpolant of
  /// degree 64 (spectrally close to the projection of f for smooth f). Consistent initial
  /// data for transients whose profile is not a low-degree polynomial.
  void project(const std::function<real(const Element&, real)>& f, std::span<real> out) const {
    constexpr std::size_t Mi = 64;
    std::vector<real> x(Mi + 1), v(Mi + 1), c(Mi + 1);
    cheb::cgl_nodes(Mi, x);
    for (const Element& e : elems_) {
      const std::size_t n1 = e.n1();
      for (std::size_t k = 0; k <= Mi; ++k) {
        const real xx = e.xm + e.h * x[k];
        v[k] = f(e, e.form == Element::Form::axis_s ? std::sqrt(std::max(xx, 0.0)) : xx);
      }
      cheb::values_to_coeffs(v, c);
      std::vector<real> rhs(n1, 0.0), M(e.M);
      for (std::size_t i = 0; i < n1; ++i)
        for (std::size_t k = 0; k <= Mi; ++k)
          rhs[i] += e.h * c[k] * (e.C0 * detail::triple_integral(0, k, i) + e.C1 * detail::triple_integral(1, k, i));
      detail::ldlt_solve<real>(M, rhs, n1);
      std::copy(rhs.begin(), rhs.end(), out.begin() + static_cast<std::ptrdiff_t>(e.offset));
    }
  }

  /// Load vector of a nodal volumetric source q'''(element, node): f_e = M_e Vinv q (per
  /// radian; row 0 is int q''' r dr over the element). Added with factor `scale` into out.
  void add_load(const std::function<real(const Element&, std::size_t)>& q, real scale,
                std::span<real> out) const {
    std::vector<real> qc(ndof_);
    interpolate(q, qc);
    for (const Element& e : elems_) {
      const std::size_t n1 = e.n1();
      for (std::size_t i = 0; i < n1; ++i) {
        real s = 0;
        for (std::size_t j = 0; j < n1; ++j) s += e.M[i * n1 + j] * qc[e.offset + j];
        out[e.offset + i] += scale * s;
      }
    }
  }

  /// Element containing radius r (nullptr in a gap or outside). The ends of an element are
  /// matched to rounding: r within 4 u max(r, r_end) of e.ra or e.rb counts as that end, so
  /// a radius computed differently from the mesh (e.g. the clad inner radius r_- + width
  /// typed as one number) is found (review of PR #118, N6).
  [[nodiscard]] const Element* element_at(real r) const noexcept {
    constexpr real u4 = 2 * std::numeric_limits<real>::epsilon();
    for (const Element& e : elems_)
      if (r >= e.ra && r <= e.rb) return &e;
    for (const Element& e : elems_)
      if (std::abs(r - e.ra) <= u4 * std::max(std::abs(r), std::abs(e.ra)) ||
          std::abs(r - e.rb) <= u4 * std::max(std::abs(r), std::abs(e.rb)))
        return &e;
    return nullptr;
  }
  /// Reference coordinate of radius r in element e.
  [[nodiscard]] static real xi_of(const Element& e, real r) noexcept {
    const real x = e.form == Element::Form::axis_s ? r * r : r;
    return std::clamp((x - e.xm) / e.h, -1.0, 1.0);
  }

  // ------------------------------------------------------------------ element evaluation
  /// Nodal temperatures, interpolated temperature/conductivity series of one element.
  template <class S>
  struct ElemState {
    std::vector<S> Tn, Tc, kc, ac;  // nodal T; coefficients of T_h, k_h (safeguarded), a_h
    S Tp{0.0}, Tm{0.0}, ap{0.0}, am{0.0}, Phip{0.0}, Phim{0.0}, mup{0.0}, mum{0.0};
    real damp = 1;  ///< safeguard factor s (frozen, real)
  };

  /// Evaluate element e at the coefficient vector H (the element's slice).
  template <class S>
  void eval_element(const Element& e, std::span<const S> H, ElemState<S>& st) const {
    const DegreeOps& op = *e.ops;
    const std::size_t n1 = e.n1(), N = e.N;
    const Material& mat = geo_.layers[e.layer].material;
    st.Tn.assign(n1, S(0.0));
    std::vector<S> kn(n1, S(0.0));
    real kmin = std::numeric_limits<real>::infinity();
    for (std::size_t j = 0; j < n1; ++j) {
      S Hj(0.0);
      for (std::size_t m = 0; m < n1; ++m) Hj += H[m] * op.V[j * n1 + m];
      st.Tn[j] = mat.temperature(Hj);
      kn[j] = mat.k(st.Tn[j]);
      kmin = std::min(kmin, value(kn[j]));
    }
    st.Tc.assign(n1, S(0.0));
    st.kc.assign(n1, S(0.0));
    for (std::size_t m = 0; m < n1; ++m)
      for (std::size_t j = 0; j < n1; ++j) {
        st.Tc[m] += st.Tn[j] * op.Vinv[m * n1 + j];
        st.kc[m] += kn[j] * op.Vinv[m * n1 + j];
      }
    // safeguard (T5 §5.2): kc_j -> s kc_j, j >= 1, largest s with min k_s >= kmin / 2
    std::vector<real> kr(n1);
    for (std::size_t m = 0; m < n1; ++m) kr[m] = value(st.kc[m]);
    st.damp = safeguard_factor(kr, 0.5 * kmin);
    if (st.damp < 1)
      for (std::size_t m = 1; m < n1; ++m) st.kc[m] *= st.damp;
    // a_h = cg (x_m + h xi) k_h
    st.ac.assign(N + 2, S(0.0));
    const real g0 = e.cg * e.xm, g1 = e.cg * e.h;
    for (std::size_t j = 0; j < n1; ++j) {
      st.ac[j] += st.kc[j] * g0;
      st.ac[j + 1] += st.kc[j] * (0.5 * g1);
      st.ac[j == 0 ? 1 : j - 1] += st.kc[j] * (0.5 * g1);
    }
    st.Tp = st.Tm = st.ap = st.am = S(0.0);
    S dTp(0.0), dTm(0.0);
    for (std::size_t m = 0; m < n1; ++m) {
      st.Tp += st.Tc[m];
      st.Tm += (m % 2 == 0) ? st.Tc[m] : -st.Tc[m];
      dTp += st.Tc[m] * op.dplus[m];
      dTm += st.Tc[m] * op.dminus[m];
    }
    for (std::size_t l = 0; l <= N + 1; ++l) {
      st.ap += st.ac[l];
      st.am += (l % 2 == 0) ? st.ac[l] : -st.ac[l];
    }
    st.Phip = st.ap * dTp / e.h;
    st.Phim = st.am * dTm / e.h;
    // trace constants mu_+- = a_f^2 e^T G^{-1} e / h, G = int a T_p T_q (p, q < N)
    std::vector<S> G(N * N, S(0.0)), G2(N * N), bp(N, S(1.0)), bm(N);
    for (std::size_t l = 0; l <= N + 1; ++l)
      for (std::size_t pq = 0; pq < N * N; ++pq) G[pq] += st.ac[l] * op.Gt[l * N * N + pq];
    G2 = G;
    for (std::size_t p = 0; p < N; ++p) bm[p] = S((p % 2 == 0) ? 1.0 : -1.0);
    std::vector<S> yp = bp, ym = bm;
    detail::ldlt_solve<S>(G, yp, N);
    detail::ldlt_solve<S>(G2, ym, N);
    S qp(0.0), qm(0.0);
    for (std::size_t p = 0; p < N; ++p) {
      qp += yp[p] * bp[p];
      qm += ym[p] * bm[p];
    }
    st.mup = st.ap * st.ap * qp / e.h;
    st.mum = st.am * st.am * qm / e.h;
  }

  /// Safeguard factor of T5 §5.2 for the conductivity series kc and threshold thr.
  [[nodiscard]] static real safeguard_factor(std::span<const real> kc, real thr) {
    // A non-finite series comes from a non-finite enthalpy (D19): the residual is non-finite
    // whatever the factor, so the search is skipped.
    for (const real c : kc)
      if (!std::isfinite(c)) return 1.0;
    if (!std::isfinite(thr)) return 1.0;
    if (detail::series_min_at_least(kc, thr)) return 1.0;
    std::vector<real> ks(kc.begin(), kc.end());
    auto admissible = [&](real s) {
      for (std::size_t m = 1; m < ks.size(); ++m) ks[m] = s * kc[m];
      return detail::series_min_at_least(ks, thr);
    };
    real lo = 0, hi = 1;  // invariant: lo admissible (T5 Prop. 5.3), hi not
    while (hi - lo > std::numeric_limits<real>::epsilon()) {
      const real mid = 0.5 * (lo + hi);
      if (mid <= lo || mid >= hi) break;
      if (admissible(mid)) lo = mid; else hi = mid;
    }
    return lo;
  }

  /// Gap conductance per radian H_g(T_-, T_+) of interface l (between layers l, l+1).
  template <class S>
  [[nodiscard]] S gap_conductance(std::size_t l, const S& Tm, const S& Tp) const {
    const Gap& g = *geo_.gaps[l];
    const real rm = geo_.layers[l].r_outer;
    const real rp = rm + g.width;
    S H(rm * g.h_contact);
    if (g.gas) H += g.gas->k((Tm + Tp) * 0.5) / std::log(rp / rm);
    if (g.emissivity_inner > 0 && g.emissivity_outer > 0) {
      const real eps =
          1.0 / (1.0 / g.emissivity_inner + (rm / rp) * (1.0 / g.emissivity_outer - 1.0));
      H += (Tm * Tm + Tp * Tp) * (Tm + Tp) * (rm * stefan_boltzmann * eps);
    }
    return H;
  }

  /// Spatial residual S(H) of one station at one time level, added into out (dofs()).
  /// `load` is the (real) load vector of the volumetric source at this time level (may be
  /// empty); `io` carries the closure inputs and receives the surface fluxes.
  template <class S>
  void spatial_residual(std::span<const S> H, std::span<const real> load,
                        const SurfaceClosure* const closures[2], SurfaceIO<S>& io, real t,
                        std::span<S> out, std::vector<ElemState<S>>& es) const {
    const std::size_t ne = elems_.size();
    es.resize(ne);
    for (std::size_t k = 0; k < ne; ++k) {
      const Element& e = elems_[k];
      eval_element<S>(e, H.subspan(e.offset, e.n1()), es[k]);
    }
    // volume
    for (std::size_t k = 0; k < ne; ++k) {
      const Element& e = elems_[k];
      const DegreeOps& op = *e.ops;
      const std::size_t n1 = e.n1();
      const ElemState<S>& s = es[k];
      for (std::size_t l = 0; l <= e.N + 1; ++l) {
        for (std::size_t m = 0; m < n1; ++m) {
          const S am = s.ac[l] * s.Tc[m] / e.h;
          const real* w = &op.Wt[(l * n1 + m) * n1];
          for (std::size_t i = 0; i < n1; ++i)
            if (w[i] != 0) out[e.offset + i] += am * w[i];
        }
      }
    }
    // faces between consecutive elements
    for (std::size_t k = 0; k + 1 < ne; ++k) {
      const Element& L = elems_[k];
      const Element& R = elems_[k + 1];
      const ElemState<S>& sL = es[k];
      const ElemState<S>& sR = es[k + 1];
      const S jump = sL.Tp - sR.Tm;
      const bool gap = L.layer != R.layer && geo_.gaps[L.layer].has_value();
      if (gap) {
        const S Q = gap_conductance<S>(L.layer, sL.Tp, sR.Tm) * jump;
        for (std::size_t i = 0; i < L.n1(); ++i) out[L.offset + i] += Q;
        for (std::size_t i = 0; i < R.n1(); ++i) out[R.offset + i] += (i % 2 == 0) ? -Q : Q;
      } else {
        const S avg = (sL.Phip + sR.Phim) * 0.5;
        const S sigma = sL.mup + sR.mum;
        const S sj = sigma * jump;
        const S cL = sL.ap * jump * (0.5 / L.h), cR = sR.am * jump * (0.5 / R.h);
        for (std::size_t i = 0; i < L.n1(); ++i)
          out[L.offset + i] += sj - avg - cL * L.ops->dplus[i];
        for (std::size_t i = 0; i < R.n1(); ++i) {
          const real sgn = (i % 2 == 0) ? 1.0 : -1.0;
          out[R.offset + i] += (avg - sj) * sgn - cR * R.ops->dminus[i];
        }
      }
    }
    // surfaces: + r_s q''_s T_i(xi_s)
    for (std::size_t sd = 0; sd < 2; ++sd) {
      if (sd == 0 && !has_inner_surface()) continue;
      const SurfaceClosure* c = closures[sd];
      const Element& e = sd == 0 ? elems_.front() : elems_.back();
      const ElemState<S>& s = sd == 0 ? es.front() : es.back();
      io.Ts[sd] = sd == 0 ? s.Tm : s.Tp;
      if (c == nullptr) {
        io.flux[sd] = WallFlux<S>{};
        continue;
      }
      io.flux[sd] = c->eval(io.Ts[sd], io.y[sd], t);
      const S q = io.flux[sd].total() * (sd == 0 ? r_inner() : r_outer());
      for (std::size_t i = 0; i < e.n1(); ++i)
        out[e.offset + i] += (sd == 1 || i % 2 == 0) ? q : -q;
    }
    // source
    if (!load.empty())
      for (std::size_t i = 0; i < ndof_; ++i) out[i] -= load[i];
  }

private:
  const DegreeOps& degree_ops(std::size_t N) {
    auto it = ops_.find(N);
    if (it == ops_.end()) it = ops_.emplace(N, std::make_shared<DegreeOps>(N)).first;
    return *it->second;
  }

  Geometry geo_;
  std::vector<Element> elems_;
  std::vector<std::size_t> layer_first_;
  std::map<std::size_t, std::shared_ptr<DegreeOps>> ops_;
  std::size_t ndof_ = 0;
};

}  // namespace stdg::heat
