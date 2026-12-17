#pragma once
// Helmholtz phase table of candidate (B): data layout and evaluation of f(rho, T) with all
// partial derivatives up to third order. WP L2-C (issue #54).
//
// Layout and definitions follow the T3 chapter (Sect. 8.2, 9, 10, 12.2):
//
//   * A patch stores the tensor Chebyshev series S(X, u) = sum_ij c_ij T_i(X) T_j(u) on
//     [-1, 1]^2. u is affine in the primary coordinate; X = (xi - a(u)) / w(u) is the
//     sheared coordinate with band centre a and half-width w, both Chebyshev series in u.
//     shear in_density:      primary = T, xi = density coordinate (liquid bands, rectangles);
//     shear in_temperature:  primary = density coordinate, xi = T (vapour).
//     The density coordinate is ln(rho) or rho. The physical potential is
//       f(rho, T) = S(X, u) + carried * T * ln(rho)
//     (carried = R for the ideal part of the vapour, n_1 R for region 3, 0 otherwise).
//
//   * Outside [-1, 1] (T3 D10.1) a coordinate may exceed the interval by at most the
//     declared length dmax; there the band curves and the potential are continued by their
//     order-3 expansion at the clamped point, in each coordinate separately. This header
//     evaluates the continuation from the derivatives of the stored series at the clamped
//     point, so every Chebyshev series is evaluated inside [-1, 1] only; the result is the
//     same C^3 function as the Chebyshev edge/corner pieces of D10.1 (which are linear
//     images of the same coefficients). Beyond a declared length nothing is evaluated and
//     the status is invalid.
//
//   * A phase table is a chain of patches along one blend coordinate zeta (T or ln rho),
//     with declared bands [lo, hi] between consecutive patches (T3 D9.4):
//       f = f_i                         in pure zone i,
//       f = (1 - W(t)) f_i + W(t) f_{i+1}   in band i,  t = (2 zeta - lo - hi) / (hi - lo),
//     W a Chebyshev series on [-1, 1] with W(-1) = 0, W(1) = 1 (default: the C^3 weight W_7).
//
// The storage format of the fitting pipeline (L2-A) is mapped onto these structs by its
// loader; nothing here reads files. All evaluation routines are allocation-free and
// generic in the scalar type (real, dual numbers, std::complex).

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include "stdg/cheb/jets.hpp"
#include "stdg/core.hpp"
#include "stdg/eos/surrogate_b/jet.hpp"
#include "stdg/eos/surrogate_b/scalar.hpp"

namespace stdg::eos::surrogate_b {

enum class density_coordinate : unsigned char { log_rho, lin_rho };
enum class shear_axis : unsigned char { in_density, in_temperature };
enum class blend_coordinate : unsigned char { temperature, log_rho };

/// Largest number of Chebyshev terms per direction (degree + 1) the kernels accept.
inline constexpr std::size_t max_terms = 64;

struct patch {
  density_coordinate dens = density_coordinate::log_rho;
  shear_axis shear = shear_axis::in_density;
  real u0 = 0, hu = 1;     ///< u = (primary - u0) / hu
  std::vector<real> a, w;  ///< Chebyshev coefficients of band centre / half-width in u
  real carried = 0;        ///< coefficient of the analytically carried T ln(rho) term
  std::size_t nx = 0, ny = 0;  ///< number of terms in X and in u
  std::vector<real> c;     ///< c[i * ny + j] multiplies T_i(X) T_j(u)
  real dmax_x = 0, dmax_u = 0;  ///< declared extension lengths (reference units)
};

struct band {
  real lo = 0, hi = 0;
};

/// Approximation targets the table was built to (T3 Sect. 7, decision D-1), carried in the
/// table header. They are properties of the table, not solver settings.
struct tolerances {
  real T_abs = 0;       ///< |dT| [K] at given (rho, e)
  real p_rel_rc2 = 0;   ///< |dp| / (rho c^2)
  real c2_rel = 0;      ///< |dc^2| / c^2
  real cv_rel = 0;      ///< |dc_v| / c_v
};

/// Chebyshev coefficients of the C^3 blend weight W_7 (T3 Sect. 12.2).
inline constexpr std::array<real, 8> weight_w7{0.5,           1225.0 / 2048.0, 0.0, -245.0 / 2048.0,
                                               0.0,           49.0 / 2048.0,   0.0, -5.0 / 2048.0};

struct phase_table {
  std::vector<patch> patches;  ///< ordered along the blend coordinate
  blend_coordinate blend = blend_coordinate::temperature;
  std::vector<band> bands;     ///< patches.size() - 1 bands, increasing, non-intersecting
  std::array<real, 8> weight = weight_w7;
  tolerances tol;
};

/// Structural checks of a table (sizes, positive scales, ordered bands). Throws
/// contract_violation; call once after loading.
inline void validate(const phase_table& t) {
  expects(!t.patches.empty(), "surrogate_b: table without patches");
  expects(t.bands.size() + 1 == t.patches.size(), "surrogate_b: need one band per patch pair");
  for (const patch& p : t.patches) {
    expects(p.nx >= 1 && p.ny >= 1 && p.nx <= max_terms && p.ny <= max_terms,
            "surrogate_b: patch degree out of range");
    expects(p.c.size() == p.nx * p.ny, "surrogate_b: coefficient array size");
    expects(!p.a.empty() && !p.w.empty() && p.a.size() <= max_terms && p.w.size() <= max_terms,
            "surrogate_b: band curve size");
    expects(p.hu > 0 && p.dmax_x >= 0 && p.dmax_u >= 0, "surrogate_b: patch scales");
  }
  for (std::size_t i = 0; i < t.bands.size(); ++i) {
    expects(t.bands[i].lo < t.bands[i].hi, "surrogate_b: empty blend band");
    if (i > 0) expects(t.bands[i - 1].hi <= t.bands[i].lo, "surrogate_b: bands intersect");
  }
}

namespace detail {

/// Pascal triangle C(k, m), k, m <= 3.
inline constexpr std::array<std::array<real, 4>, 4> binom{
    {{1, 0, 0, 0}, {1, 1, 0, 0}, {1, 2, 1, 0}, {1, 3, 3, 1}}};
inline constexpr std::array<real, 4> inv_fact{1.0, 1.0, 0.5, 1.0 / 6.0};

/// Series coefficients g[m] = G^(m) / m! at the point u_c + du of the order-3 continuation
/// of the Chebyshev series `coef`, from its basis rows at u_c (rows[k * n + i] = T_i^(k)).
template <class S>
constexpr void curve_series(const std::vector<real>& coef, const S* rows, std::size_t n, const S& du,
                            bool extended, std::array<S, 4>& g) noexcept {
  std::array<S, 4> t{};
  const std::size_t m = coef.size();
  for (std::size_t k = 0; k < 4; ++k) {
    S s(real{0});
    for (std::size_t i = 0; i < m; ++i) s = s + coef[i] * rows[k * n + i];
    t[k] = inv_fact[k] * s;
  }
  if (!extended) {
    g = t;
    return;
  }
  const std::array<S, 4> pw{S(real{1}), du, du * du, du * du * du};
  for (std::size_t j = 0; j < 4; ++j) {
    S s(real{0});
    for (std::size_t k = j; k < 4; ++k) s = s + binom[k][j] * (t[k] * pw[k - j]);
    g[j] = s;
  }
}

/// Clamp a reference coordinate: returns false if it lies beyond the declared length.
/// On success xc is the clamped point (as S, equal to x inside), dx = x - xc, ext says
/// whether the coordinate is in the extension interval.
template <class S>
[[nodiscard]] constexpr bool clamp_coordinate(const S& x, real dmax, S& xc, S& dx, bool& ext) noexcept {
  const real v = value_of(x);
  if (!(v >= -(real{1} + dmax) && v <= real{1} + dmax)) return false;  // also rejects NaN
  if (v > real{1}) {
    xc = S(real{1});
    dx = x - real{1};
    ext = true;
  } else if (v < real{-1}) {
    xc = S(real{-1});
    dx = x + real{1};
    ext = true;
  } else {
    xc = x;
    dx = S(real{0});
    ext = false;
  }
  return true;
}

}  // namespace detail

/// f(rho, T) of one patch as a jet of order K (K = 2: derivatives up to second order only,
/// cheaper; K = 3: all third derivatives). Returns in_table, extended or invalid; on
/// invalid `f` is unspecified.
template <class S, int K>
[[nodiscard]] status eval_patch(const patch& P, const S& rho, const S& T, jet<S, K>& f) noexcept {
  using J = jet<S, K>;
  const J jr = J::variable_x(rho);
  const J jT = J::variable_y(T);
  if (!(value_of(rho) > 0)) return status::invalid;
  const J lr = log(jr);
  const J& q = P.dens == density_coordinate::log_rho ? lr : jr;
  const bool sd = P.shear == shear_axis::in_density;
  const J& prim = sd ? jT : q;
  const J& xi = sd ? q : jT;
  const J u = scaled(shifted(prim, -P.u0), real{1} / P.hu);

  S uc, du;
  bool ext_u = false;
  if (!detail::clamp_coordinate(u.value(), P.dmax_u, uc, du, ext_u)) return status::invalid;

  // Basis rows in u at the clamped point, long enough for the potential and the curves.
  std::size_t nu = P.ny;
  if (P.a.size() > nu) nu = P.a.size();
  if (P.w.size() > nu) nu = P.w.size();
  std::array<S, 4 * max_terms> bu;
  cheb::detail::basis_jets_kernel(uc, nu, 3, bu.data());

  std::array<S, 4> ga, gw;
  detail::curve_series(P.a, bu.data(), nu, du, ext_u, ga);
  detail::curve_series(P.w, bu.data(), nu, du, ext_u, gw);
  if (!(value_of(gw[0]) > 0)) return status::invalid;  // no reference map without a band width
  const J X = (xi - compose1(ga.data(), u)) * reciprocal(compose1(gw.data(), u));

  S xc, dx;
  bool ext_x = false;
  if (!detail::clamp_coordinate(X.value(), P.dmax_x, xc, dx, ext_x)) return status::invalid;
  const bool ext = ext_u || ext_x;

  // Series coefficients M[k][l] = S^(k,l)(xc, uc) / (k! l!). Inside the patch only
  // k + l <= K is needed; in the extension all k, l <= 3 enter (T3 D10.1).
  const std::size_t nd = ext ? 4 : static_cast<std::size_t>(K) + 1;
  std::array<S, 4 * max_terms> bx;
  cheb::detail::basis_jets_kernel(xc, P.nx, nd - 1, bx.data());
  std::array<std::array<S, 4>, 4> M{};
  std::array<S, 4 * max_terms> tmp;
  const real* c = P.c.data();
  for (std::size_t l = 0; l < nd; ++l) {
    const S* row = bu.data() + l * nu;
    for (std::size_t i = 0; i < P.nx; ++i) {
      S s(real{0});
      const real* ci = c + i * P.ny;
      for (std::size_t j = 0; j < P.ny; ++j) s = s + ci[j] * row[j];
      tmp[l * max_terms + i] = s;
    }
  }
  for (std::size_t k = 0; k < nd; ++k) {
    const S* row = bx.data() + k * P.nx;
    for (std::size_t l = 0; l < nd; ++l) {
      if (!ext && k + l > static_cast<std::size_t>(K)) continue;
      S s(real{0});
      for (std::size_t i = 0; i < P.nx; ++i) s = s + row[i] * tmp[l * max_terms + i];
      M[k][l] = (detail::inv_fact[k] * detail::inv_fact[l]) * s;
    }
  }
  if (ext) {
    // Re-expand the continuation at the actual point (xc + dx, uc + du).
    const std::array<S, 4> px{S(real{1}), dx, dx * dx, dx * dx * dx};
    const std::array<S, 4> pu{S(real{1}), du, du * du, du * du * du};
    std::array<std::array<S, 4>, 4> F{};
    for (std::size_t i = 0; i < 4; ++i)
      for (std::size_t j = 0; i + j <= static_cast<std::size_t>(K); ++j) {
        S s(real{0});
        for (std::size_t k = i; k < 4; ++k)
          for (std::size_t l = j; l < 4; ++l)
            s = s + (detail::binom[k][i] * detail::binom[l][j]) * (M[k][l] * (px[k - i] * pu[l - j]));
        F[i][j] = s;
      }
    M = F;
  }
  f = compose2(M, X, u);
  if (P.carried != 0) f = f + scaled(jT * lr, P.carried);
  return ext ? status::extended : status::in_table;
}

/// f(rho, T) of the phase table (pure zone or blend of two patches) as a jet of order K.
template <class S, int K>
[[nodiscard]] status eval_table(const phase_table& t, const S& rho, const S& T, jet<S, K>& f) noexcept {
  using J = jet<S, K>;
  const real rv = value_of(rho);
  const real Tv = value_of(T);
  if (!(rv > 0) || !(Tv > 0)) return status::invalid;  // also rejects NaN
  const bool in_T = t.blend == blend_coordinate::temperature;
  const real zeta = in_T ? Tv : std::log(rv);
  std::size_t i = 0;
  while (i < t.bands.size() && zeta >= t.bands[i].hi) ++i;
  if (i == t.bands.size() || zeta <= t.bands[i].lo) return eval_patch(t.patches[i], rho, T, f);

  J f0, f1;
  const status s0 = eval_patch(t.patches[i], rho, T, f0);
  if (s0 == status::invalid) return s0;
  const status s1 = eval_patch(t.patches[i + 1], rho, T, f1);
  if (s1 == status::invalid) return s1;
  const band& b = t.bands[i];
  const J jz = in_T ? J::variable_y(T) : log(J::variable_x(rho));
  const J jt = scaled(shifted(scaled(jz, real{2}), -(b.lo + b.hi)), real{1} / (b.hi - b.lo));
  std::array<S, 4 * 8> bw;
  cheb::detail::basis_jets_kernel(jt.value(), 8, 3, bw.data());
  std::array<S, 4> gw;
  for (std::size_t k = 0; k < 4; ++k) {
    S s(real{0});
    for (std::size_t n = 0; n < 8; ++n) s = s + t.weight[n] * bw[k * 8 + n];
    gw[k] = detail::inv_fact[k] * s;
  }
  const J W = compose1(gw.data(), jt);
  f = f0 + W * (f1 - f0);
  return euler::worst(s0, s1);
}

}  // namespace stdg::eos::surrogate_b
