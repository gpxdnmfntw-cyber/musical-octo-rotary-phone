#pragma once
// Reader, validation and reference evaluator for the IF97 Chebyshev surrogate tables
// (format version 1, docs/eos/table-format.md; producer tools/eos_fit). Owner: WP L2-A (#56).
//
// Header-only. `load()` parses and validates a table file and returns owning storage; it throws
// stdg::eos::table::format_error (with the line number) on any violation of section 8 of the
// format document. `evaluate()` is the *reference* evaluator of the stored potential psi (s for
// candidate A, f for candidate B) and its partial derivatives up to total order 3 in the natural
// variables (rho, z), z = e (A) or T (B), with the geometric status of the format. It is written
// for clarity and conformance testing (it is what `load()` uses to replay the check vectors),
// not for speed; the runtime evaluators of L2-B / L2-C compute the thermodynamic outputs and the
// sign conditions of T3 D10.4 on top of the same data.
//
// Every stored function is a Chebyshev series (PLAN.md D15) and no series is evaluated outside
// [-1, 1] (lead ruling 1 on #20): the extension is made of stored pieces on declared intervals.
//
// Shared data type: `table` / `phase` / `patch` below are the proposed common in-memory type
// for both candidates; all evaluation entry points take them by const reference and allocate
// nothing (stack buffers, degree <= max_degree).

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/eos/table/sha256.hpp"

namespace stdg::eos::table {

inline constexpr int format_version = 1;
inline constexpr std::string_view magic = "STDG-EOS-TABLE 1";
inline constexpr std::size_t max_degree = 64;  ///< largest supported series degree
inline constexpr int order = 3;                ///< jet / extension order r (m_F = 2)

enum class status : unsigned char { in_table = 0, extended = 1, invalid = 2 };
enum class candidate : unsigned char { A, B };            ///< A: s(rho,e); B: f(rho,T)
enum class dens_coord : unsigned char { log_rho, lin_rho };
enum class shear_kind : unsigned char { density, second };  ///< "d": X from density; "z": X from z
enum class blend_coord : unsigned char { z, log_rho };

[[nodiscard]] inline status worse(status a, status b) noexcept { return a > b ? a : b; }

struct format_error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// Tensor Chebyshev series sum g[i*(n2+1)+j] T_i(.) T_j(.) on [-1,1]^2.
struct series2 {
  std::size_t n1 = 0, n2 = 0;
  std::vector<real> g;
};

struct patch {
  std::string name;
  int source = 0;  ///< IF97 equation sampled (1, 2, 3)
  dens_coord dens = dens_coord::log_rho;
  shear_kind shear = shear_kind::density;
  real u0 = 0, hu = 1, carried = 0, dX = 1, du = 1;
  std::vector<real> a, w;                  ///< band centre / half width on u in [-1,1]
  std::array<std::vector<real>, 2> a_ext;  ///< [0]: side u < -1, [1]: side u > 1; in tau_u
  std::array<std::vector<real>, 2> w_ext;
  std::array<real, 2> w_gate{};            ///< beta_0 - sum |beta_m| per side (T3 P10.3)
  std::array<series2, 9> piece;            ///< index 3 (sx+1) + (su+1); piece[4] = interior c
  std::map<std::string, real> errors;      ///< accuracy record (format section 7)
  [[nodiscard]] const series2& at(int sx, int su) const {
    return piece[static_cast<std::size_t>(3 * (sx + 1) + (su + 1))];
  }
};

struct check_vector {
  real rho = 0, z = 0;
  status st = status::invalid;
  std::array<real, 10> jet{};  ///< psi, psi_r, psi_z, psi_rr, psi_rz, psi_zz, psi_rrr, psi_rrz, psi_rzz, psi_zzz
};

struct phase {
  std::string name;
  blend_coord coord = blend_coord::z;
  std::vector<std::pair<real, real>> bands;
  std::vector<patch> patches;
  std::vector<check_vector> checks;
  /// Recorded by load(), not gated (D16): per jet component, max |evaluate - stored| over the
  /// non-invalid check vectors, relative to the largest stored magnitude of that component.
  std::array<real, 10> replay_deviation{};
};

struct table {
  candidate cand = candidate::A;
  std::string sha256;
  std::map<std::string, std::string> meta;
  real R = 461.526;
  int r = order;
  std::vector<real> weight;  ///< W(t), Chebyshev coefficients
  std::vector<phase> phases;
  [[nodiscard]] const phase* find(std::string_view name) const {
    for (const auto& p : phases)
      if (p.name == name) return &p;
    return nullptr;
  }
};

/// Potential and partials in (rho, z): d[k] in the order of check_vector::jet.
struct potential_jet {
  status st = status::invalid;
  std::array<real, 10> d{};
};

// ============================================================================ jets
namespace detail {

/// Index of the Taylor coefficient (i, j), i + j <= 3, in a 10-vector.
constexpr std::size_t ix(int i, int j) noexcept {
  constexpr std::array<std::array<int, 4>, 4> m = {{{0, 2, 5, 9}, {1, 4, 8, -1}, {3, 7, -1, -1}, {6, -1, -1, -1}}};
  return static_cast<std::size_t>(m[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]);
}
constexpr std::array<real, 4> fact = {1, 1, 2, 6};

/// Truncated bivariate Taylor polynomial of total order 3: c[ix(i,j)] = d^{i+j}F/dx^i dy^j / (i! j!).
struct jet {
  std::array<real, 10> c{};
  [[nodiscard]] static jet constant(real v) {
    jet r;
    r.c[0] = v;
    return r;
  }
  [[nodiscard]] static jet variable(real v, int which) {
    jet r;
    r.c[0] = v;
    r.c[which == 0 ? ix(1, 0) : ix(0, 1)] = 1;
    return r;
  }
  [[nodiscard]] real val() const { return c[0]; }
  [[nodiscard]] real d(int i, int j) const { return c[ix(i, j)] * fact[static_cast<std::size_t>(i)] * fact[static_cast<std::size_t>(j)]; }
};

inline jet operator+(jet a, const jet& b) {
  for (std::size_t k = 0; k < 10; ++k) a.c[k] += b.c[k];
  return a;
}
inline jet operator-(jet a, const jet& b) {
  for (std::size_t k = 0; k < 10; ++k) a.c[k] -= b.c[k];
  return a;
}
inline jet operator*(jet a, real s) {
  for (auto& v : a.c) v *= s;
  return a;
}
inline jet operator+(jet a, real s) {
  a.c[0] += s;
  return a;
}
inline jet operator*(const jet& a, const jet& b) {
  jet r;
  for (int i1 = 0; i1 <= 3; ++i1)
    for (int j1 = 0; i1 + j1 <= 3; ++j1)
      for (int i2 = 0; i1 + j1 + i2 <= 3; ++i2)
        for (int j2 = 0; i1 + j1 + i2 + j2 <= 3; ++j2)
          r.c[ix(i1 + i2, j1 + j2)] += a.c[ix(i1, j1)] * b.c[ix(i2, j2)];
  return r;
}
/// g(a) for univariate g given by g^{(k)}(a0), k = 0..3.
inline jet apply_fn(const jet& a, const std::array<real, 4>& g) {
  jet h = a;
  h.c[0] = 0;
  jet r = jet::constant(g[0]);
  jet hk = jet::constant(1);
  for (std::size_t k = 1; k <= 3; ++k) {
    hk = hk * h;
    r = r + hk * (g[k] / fact[k]);
  }
  return r;
}
inline jet recip(const jet& a) {
  const real v = a.c[0];
  return apply_fn(a, {1 / v, -1 / (v * v), 2 / (v * v * v), -6 / (v * v * v * v)});
}
inline jet log(const jet& a) {
  const real v = a.c[0];
  return apply_fn(a, {std::log(v), 1 / v, -1 / (v * v), 2 / (v * v * v)});
}
/// F(X, Y) where F is given by its partials D[ix(i,j)] = d^i_x d^j_y F at (X0, Y0).
inline jet compose(const std::array<real, 10>& D, const jet& X, const jet& Y) {
  jet hx = X, hy = Y;
  hx.c[0] = 0;
  hy.c[0] = 0;
  std::array<jet, 4> px{jet::constant(1), hx, hx * hx, jet{}};
  std::array<jet, 4> py{jet::constant(1), hy, hy * hy, jet{}};
  px[3] = px[2] * hx;
  py[3] = py[2] * hy;
  jet r;
  for (int i = 0; i <= 3; ++i)
    for (int j = 0; i + j <= 3; ++j)
      r = r + (px[static_cast<std::size_t>(i)] * py[static_cast<std::size_t>(j)]) *
                  (D[ix(i, j)] / (fact[static_cast<std::size_t>(i)] * fact[static_cast<std::size_t>(j)]));
  return r;
}

// ============================================================================ Chebyshev values
/// T_k^{(m)}(x), k = 0..n, m = 0..3, by the differentiated three-term recurrences (T3 12.3).
inline void cheb_derivs(real x, std::size_t n, std::array<std::array<real, max_degree + 1>, 4>& T) {
  for (auto& row : T) row.fill(0);
  T[0][0] = 1;
  if (n >= 1) {
    T[0][1] = x;
    T[1][1] = 1;
  }
  for (std::size_t k = 1; k < n; ++k) {
    T[0][k + 1] = 2 * x * T[0][k] - T[0][k - 1];
    T[1][k + 1] = 2 * T[0][k] + 2 * x * T[1][k] - T[1][k - 1];
    T[2][k + 1] = 4 * T[1][k] + 2 * x * T[2][k] - T[2][k - 1];
    T[3][k + 1] = 6 * T[2][k] + 2 * x * T[3][k] - T[3][k - 1];
  }
}

/// Value and derivatives up to order 3 of a 1D series at x in [-1,1], times scale^m.
inline std::array<real, 4> series1_derivs(const std::vector<real>& c, real x, real scale) {
  std::array<std::array<real, max_degree + 1>, 4> T;
  cheb_derivs(x, c.size() - 1, T);
  std::array<real, 4> out{};
  real s = 1;
  for (std::size_t m = 0; m < 4; ++m) {
    real acc = 0;
    for (std::size_t k = 0; k < c.size(); ++k) acc += c[k] * T[m][k];
    out[m] = acc * s;
    s *= scale;
  }
  return out;
}

/// D[ix(i,j)] = d^i_x d^j_y of a 2D series at (x, y), times fx^i fy^j.
inline std::array<real, 10> series2_derivs(const series2& s, real x, real y, real fx, real fy) {
  std::array<std::array<real, max_degree + 1>, 4> Tx, Ty;
  cheb_derivs(x, s.n1, Tx);
  cheb_derivs(y, s.n2, Ty);
  std::array<real, 10> D{};
  for (std::size_t j = 0; j < 4; ++j) {
    // contract over the second index first: v_i = sum_b g_ib T_b^{(j)}(y)
    std::array<real, max_degree + 1> v{};
    for (std::size_t i = 0; i <= s.n1; ++i) {
      real acc = 0;
      for (std::size_t b = 0; b <= s.n2; ++b) acc += s.g[i * (s.n2 + 1) + b] * Ty[j][b];
      v[i] = acc;
    }
    for (std::size_t i = 0; i + j <= 3; ++i) {
      real acc = 0;
      for (std::size_t a = 0; a <= s.n1; ++a) acc += v[a] * Tx[i][a];
      D[ix(static_cast<int>(i), static_cast<int>(j))] =
          acc * std::pow(fx, static_cast<real>(i)) * std::pow(fy, static_cast<real>(j));
    }
  }
  return D;
}

}  // namespace detail

// ============================================================================ reference evaluator
namespace detail {

/// Local coordinate tau = 2 d / dmax - 1 of an extension piece for 0 < d <= dmax, clamped to [-1, 1].
inline real ext_coord(real d, real dmax) { return std::clamp(2 * d / dmax - 1, real(-1), real(1)); }

/// 3-jet of the physical potential of one patch in (rho, z), and its geometric status.
inline std::pair<jet, status> patch_jet(const patch& P, candidate cand, real R, real rho, real z) {
  const jet rj = jet::variable(rho, 0), zj = jet::variable(z, 1);
  const jet lnr = log(rj);
  const jet tj = P.dens == dens_coord::log_rho ? lnr : rj;
  const jet& sh = P.shear == shear_kind::density ? tj : zj;
  const jet& pr = P.shear == shear_kind::density ? zj : tj;
  const jet uj = (pr + (-P.u0)) * (1 / P.hu);
  const real u = uj.val();
  // Interval guard by construction (review of #72 N6): the outward distance d = |x| - 1 is
  // compared with the declared length and the local coordinate is clamped to [-1, 1], so no
  // stored series is evaluated outside its interval whatever the value of d_max.
  if (!std::isfinite(u)) return {jet{}, status::invalid};
  const real du_out = std::abs(u) - 1;
  if (du_out > P.du) return {jet{}, status::invalid};
  std::array<real, 4> A{}, W{};
  const int su = du_out > 0 ? (u > 0 ? 1 : -1) : 0;
  const real lu = su == 0 ? u : ext_coord(du_out, P.du);
  const real fu = su == 0 ? 1 : 2 * su / P.du;
  if (su == 0) {
    A = series1_derivs(P.a, u, 1);
    W = series1_derivs(P.w, u, 1);
  } else {
    const std::size_t side = su > 0 ? 1 : 0;
    A = series1_derivs(P.a_ext[side], lu, fu);
    W = series1_derivs(P.w_ext[side], lu, fu);
  }
  const jet Xj = (sh - apply_fn(uj, A)) * recip(apply_fn(uj, W));
  const real X = Xj.val();
  if (!std::isfinite(X)) return {jet{}, status::invalid};
  const real dX_out = std::abs(X) - 1;
  if (dX_out > P.dX) return {jet{}, status::invalid};
  const int sx = dX_out > 0 ? (X > 0 ? 1 : -1) : 0;
  const real lx = sx == 0 ? X : ext_coord(dX_out, P.dX);
  const real fx = sx == 0 ? 1 : 2 * sx / P.dX;
  const auto D = series2_derivs(P.at(sx, su), lx, lu, fx, fu);
  jet S = compose(D, Xj, uj);
  if (P.carried != 0) {
    if (cand == candidate::A)
      S = S - lnr * (P.carried * R);
    else
      S = S + (lnr * zj) * (P.carried * R);
  }
  return {S, (sx == 0 && su == 0) ? status::in_table : status::extended};
}

inline potential_jet to_result(const jet& J, status st) {
  potential_jet r;
  r.st = st;
  if (st == status::invalid) {
    r.d.fill(std::numeric_limits<real>::quiet_NaN());
    return r;
  }
  constexpr std::array<std::pair<int, int>, 10> order10 = {
      {{0, 0}, {1, 0}, {0, 1}, {2, 0}, {1, 1}, {0, 2}, {3, 0}, {2, 1}, {1, 2}, {0, 3}}};
  for (std::size_t k = 0; k < 10; ++k) r.d[k] = J.d(order10[k].first, order10[k].second);
  return r;
}

}  // namespace detail

/// Reference evaluation of the stored potential of `ph` at (rho, z) (format sections 2-4).
[[nodiscard]] inline potential_jet evaluate(const table& t, const phase& ph, real rho, real z) {
  using namespace detail;
  if (!(std::isfinite(rho) && std::isfinite(z) && rho > 0)) return to_result(jet{}, status::invalid);
  const real zeta = ph.coord == blend_coord::z ? z : std::log(rho);
  std::size_t zone = 0;  // 2k: pure zone of patch k; 2i+1: blend band i
  for (std::size_t i = 0; i < ph.bands.size(); ++i) {
    if (zeta > ph.bands[i].first) zone = 2 * i + 1;
    if (zeta >= ph.bands[i].second) zone = 2 * i + 2;
  }
  if (zone % 2 == 0) {
    const auto [J, st] = patch_jet(ph.patches[zone / 2], t.cand, t.R, rho, z);
    return to_result(J, st);
  }
  const std::size_t i = zone / 2;
  const auto [J1, s1] = patch_jet(ph.patches[i], t.cand, t.R, rho, z);
  const auto [J2, s2] = patch_jet(ph.patches[i + 1], t.cand, t.R, rho, z);
  const status st = worse(s1, s2);
  if (st == status::invalid) return to_result(jet{}, st);
  const auto [lo, hi] = ph.bands[i];
  const jet cj = ph.coord == blend_coord::z ? jet::variable(z, 1) : log(jet::variable(rho, 0));
  const jet tau = cj * (2 / (hi - lo)) + (-2 * lo / (hi - lo) - 1);
  const auto up = series1_derivs(t.weight, std::clamp(tau.val(), real(-1), real(1)), 1);
  const jet om = jet::constant(1) - apply_fn(tau, up);
  return to_result(J2 + om * (J1 - J2), st);
}

// ============================================================================ stability indicator
/// Thermodynamic stability of an evaluated state (PLAN.md D19, T3 P3.3): c_v > 0 and
/// (dp/drho)_T > 0. Reported next to the status, never folded into it: an `extended` state that
/// fails either condition stays `extended` (admissible and reported); `invalid` states fail both.
struct stability_indicator {
  bool cv_positive = false;
  bool dpdrho_T_positive = false;
  [[nodiscard]] bool stable() const noexcept { return cv_positive && dpdrho_T_positive; }
};

/// Stability indicator of a reference evaluation `j` of `t` at (rho, z).
[[nodiscard]] inline stability_indicator stability(const table& t, real rho, real /*z*/, const potential_jet& j) {
  stability_indicator out;
  if (j.st == status::invalid) return out;
  const auto& d = j.d;  // psi, psi_r, psi_z, psi_rr, psi_rz, psi_zz, ...
  if (t.cand == candidate::B) {
    // f(rho, T): c_v = -T f_TT, (dp/drho)_T = 2 rho f_r + rho^2 f_rr
    out.cv_positive = d[5] < 0;
    out.dpdrho_T_positive = 2 * rho * d[1] + rho * rho * d[3] > 0;
    return out;
  }
  // s(rho, e): T = 1/s_e, c_v = -s_e^2 / s_ee, p = -rho^2 s_r / s_e, (dp/drho)_T = p_r - p_e s_re / s_ee
  const real se = d[2], sr = d[1], srr = d[3], sre = d[4], see = d[5];
  out.cv_positive = see < 0 && se > 0;
  const real pr = -(2 * rho * sr + rho * rho * srr) / se + rho * rho * sr * sre / (se * se);
  const real pe = -rho * rho * sre / se + rho * rho * sr * see / (se * se);
  out.dpdrho_T_positive = see != 0 && pr - pe * sre / see > 0;
  return out;
}

// ============================================================================ loader
namespace detail {

[[noreturn]] inline void fail(std::size_t line, const std::string& msg) {
  throw format_error("EOS table, line " + std::to_string(line) + ": " + msg);
}

/// Unit roundoff and the classical rounding constant gamma_k = k u / (1 - k u) (Higham, ch. 3).
inline constexpr real unit_roundoff = std::numeric_limits<real>::epsilon() / 2;
inline real gamma_k(std::size_t k) {
  const real ku = static_cast<real>(k) * unit_roundoff;
  return ku / (1 - ku);
}

inline real to_real(const std::string& s, std::size_t line) {
  char* end = nullptr;
  const real v = std::strtod(s.c_str(), &end);
  if (end == s.c_str() || *end != '\0') fail(line, "not a number: '" + s + "'");
  return v;
}

/// Integer field in [lo, hi]: decimal digits with an optional sign, nothing else.
inline long long to_int(const std::string& s, std::size_t line, long long lo, long long hi) {
  long long v = 0;
  const char* b = s.data();
  const char* e = s.data() + s.size();
  const auto [ptr, ec] = std::from_chars(b, e, v);
  if (ec != std::errc{} || ptr != e) fail(line, "not an integer: '" + s + "'");
  if (v < lo || v > hi)
    fail(line, "integer " + s + " out of range [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  return v;
}

inline std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  std::istringstream in(s);
  std::string w;
  while (in >> w) out.push_back(w);
  return out;
}

/// M[m*(r+1)+i]: Chebyshev coefficient m (tau = 2d/dmax - 1) of d^i / i!, d = (dmax/2)(tau + 1).
/// The coefficients of (tau + 1)^i are built exactly (dyadic) by repeated multiplication with
/// T_0 + T_1 (tau T_k = (T_{k+1} + T_{|k-1|})/2), as in tools/eos_fit/cheb.py; the scale
/// (dmax/2)^i / i! is formed by i multiplications and i divisions (2r roundings at most).
inline std::vector<real> taylor_to_cheb(real dmax, int r) {
  const auto n = static_cast<std::size_t>(r);
  std::vector<real> M((n + 1) * (n + 1), 0);
  std::vector<real> p(n + 1, 0);
  p[0] = 1;
  real scale = 1;
  for (std::size_t i = 0; i <= n; ++i) {
    if (i > 0) scale = scale * (0.5 * dmax) / static_cast<real>(i);
    for (std::size_t m = 0; m <= n; ++m) M[m * (n + 1) + i] = p[m] * scale;
    std::vector<real> q = p;
    for (std::size_t k = 0; k < n; ++k) {
      if (p[k] == 0) continue;
      q[k + 1] += 0.5 * p[k];
      q[k == 0 ? 1 : k - 1] += 0.5 * p[k];
    }
    p = std::move(q);
  }
  return M;
}

/// (r+1) x (n+1) map: Chebyshev coefficients on [-1,1] -> Chebyshev coefficients in tau of the
/// order-r Taylor polynomial at x = side on d in [0, dmax] (format section 3). With `absolute`,
/// the entries are sum_i |M_mi| |E_ik| instead (the magnitude used by the rounding bound).
inline std::vector<real> extension_map(std::size_t n, int side, real dmax, int r, bool absolute = false) {
  const auto rr = static_cast<std::size_t>(r);
  std::vector<real> E((rr + 1) * (n + 1));
  for (std::size_t i = 0; i <= rr; ++i)
    for (std::size_t k = 0; k <= n; ++k) {
      real v = 1;
      for (std::size_t j = 0; j < i; ++j)
        v *= (static_cast<real>(k * k) - static_cast<real>(j * j)) / static_cast<real>(2 * j + 1);
      if (side < 0 && (k + 2 * i) % 2 == 1) v = -v;
      E[i * (n + 1) + k] = v;
    }
  const auto M = taylor_to_cheb(dmax, r);
  std::vector<real> L((rr + 1) * (n + 1), 0);
  for (std::size_t m = 0; m <= rr; ++m)
    for (std::size_t k = 0; k <= n; ++k) {
      real acc = 0;
      for (std::size_t i = 0; i <= rr; ++i) {
        const real t = M[m * (rr + 1) + i] * E[i * (n + 1) + k];
        acc += absolute ? std::abs(t) : t;
      }
      L[m * (n + 1) + k] = acc;
    }
  return L;
}

/// Identity (side 0) or extension map, as a dense (rows x (n+1)) matrix.
inline std::vector<real> direction_map(std::size_t n, int side, real dmax, int r, std::size_t& rows,
                                       bool absolute = false) {
  if (side == 0) {
    rows = n + 1;
    std::vector<real> I((n + 1) * (n + 1), 0);
    for (std::size_t k = 0; k <= n; ++k) I[k * (n + 1) + k] = 1;
    return I;
  }
  rows = static_cast<std::size_t>(r) + 1;
  return extension_map(n, side, dmax, r, absolute);
}

/// Number of roundings in one entry of an extension map L = M E (format section 8): E_ik has
/// 2i <= 2r (one division and one multiplication per factor), M_mi has 2r + 1 (scale and the
/// product with the exact dyadic), the product M E one and the sum over i <= r another r.
constexpr std::size_t map_roundings(int r) { return 5 * static_cast<std::size_t>(r) + 2; }

/// Rounding bound of the piece identity g = L_X c L_u^T for an n-term entry (format section 8):
/// both the reader's and the producer's value lie within gamma_K B of the exact image, with
/// K = n + 1 + 2 K_L and B = sum |L_X|abs |c| |L_u|abs (exact maps); the computed B~ satisfies
/// B <= B~ / (1 - gamma_K). Underflow: one smallest normal per term.
inline real piece_bound(std::size_t nterms, int r, real B) {
  const std::size_t K = nterms + 1 + 2 * map_roundings(r);
  const real gK = gamma_k(K);
  return 2 * gK * B / (1 - gK) + static_cast<real>(2 * nterms) * std::numeric_limits<real>::min();
}

inline void check_pieces(const patch& P, int r, std::size_t line) {
  const series2& c = P.at(0, 0);
  for (int sx = -1; sx <= 1; ++sx)
    for (int su = -1; su <= 1; ++su) {
      std::size_t r1 = 0, r2 = 0, q1 = 0, q2 = 0;
      const auto LX = direction_map(c.n1, sx, P.dX, r, r1);
      const auto LU = direction_map(c.n2, su, P.du, r, r2);
      const auto AX = direction_map(c.n1, sx, P.dX, r, q1, true);
      const auto AU = direction_map(c.n2, su, P.du, r, q2, true);
      const series2& g = P.at(sx, su);
      if (g.n1 + 1 != r1 || g.n2 + 1 != r2) fail(line, "patch " + P.name + ": piece has wrong degrees");
      const std::size_t nterms = (c.n1 + 1) * (c.n2 + 1);
      for (std::size_t a = 0; a < r1; ++a)
        for (std::size_t b = 0; b < r2; ++b) {
          real val = 0, B = 0;
          for (std::size_t i = 0; i <= c.n1; ++i)
            for (std::size_t j = 0; j <= c.n2; ++j) {
              const real cij = c.g[i * (c.n2 + 1) + j];
              val += LX[a * (c.n1 + 1) + i] * cij * LU[b * (c.n2 + 1) + j];
              B += AX[a * (c.n1 + 1) + i] * std::abs(cij) * AU[b * (c.n2 + 1) + j];
            }
          if (!(std::abs(val - g.g[a * r2 + b]) <= piece_bound(nterms, r, B)))
            fail(line, "patch " + P.name + ": extension piece is not the linear image of c");
        }
    }
}

/// Value of sum c_k T_k(x) by the three-term recurrence, with a rigorous bound on its rounding
/// error (running error analysis of the recurrence and of the sum).
inline std::pair<real, real> series1_with_error(const std::vector<real>& c, real x) {
  const std::size_t n = c.size() - 1;
  real t0 = 1, t1 = x, e0 = 0, e1 = 0;  // T_0, T_1 exact
  real sum = c[0], abs_sum = std::abs(c[0]), prop = 0;
  if (n >= 1) {
    sum += c[1] * t1;
    abs_sum += std::abs(c[1] * t1);
  }
  for (std::size_t k = 2; k <= n; ++k) {
    const real prod = 2 * x * t1;  // 2x exact
    const real t2 = prod - t0;
    // local error u (|2x t_{k-1}| + |t_k| / (1 - u)), propagated through the recurrence
    const real e2 = 2 * std::abs(x) * e1 + e0 + unit_roundoff * (std::abs(prod) + std::abs(t2) / (1 - unit_roundoff));
    sum += c[k] * t2;
    abs_sum += std::abs(c[k] * t2);
    prop += std::abs(c[k]) * e2;
    t0 = t1;
    t1 = t2;
    e0 = e1;
    e1 = e2;
  }
  // the bound itself is computed with O(4n) roundings: inflate it accordingly
  const real err = (prop + gamma_k(n + 2) * abs_sum) * (1 + gamma_k(4 * n + 8));
  return {sum, err};
}

/// Certifies w(x) = sum c_k T_k(x) > 0 on [-1, 1] (review of #72 B2; no sampling). On a dyadic
/// subinterval [m - h, m + h], w >= w(m) - h max|w'| and max|w'| <= sum k^2 |c_k| (|T_k'| <= k^2
/// on [-1, 1]); intervals where this lower bound is not positive are bisected. Returns false if
/// w(m) <= its rounding bound at some point (w not certifiably positive) or if the certificate
/// needs more than `max_intervals` subintervals.
inline bool certify_positive(const std::vector<real>& c, std::size_t max_intervals = std::size_t{1} << 16) {
  const std::size_t n = c.size() - 1;
  real M1 = 0;
  for (std::size_t k = 1; k <= n; ++k) M1 += static_cast<real>(k * k) * std::abs(c[k]);
  M1 *= 1 + gamma_k(n + 2);
  std::vector<std::pair<real, real>> stack{{real(0), real(1)}};  // (centre, half width), dyadic
  std::size_t used = 0;
  while (!stack.empty()) {
    const auto [m, h] = stack.back();
    stack.pop_back();
    if (++used > max_intervals) return false;
    const auto [w, err] = series1_with_error(c, m);
    if (!(w > err)) return false;
    if (w > (err + h * M1) * (1 + gamma_k(3))) continue;
    stack.emplace_back(m - h / 2, h / 2);
    stack.emplace_back(m + h / 2, h / 2);
  }
  return true;
}

/// beta_0 - sum_{m>=1} |beta_m| (T3 P10.3), recomputed, and whether it is certifiably positive.
inline std::pair<real, bool> width_gate(const std::vector<real>& b) {
  real tail = 0, mag = std::abs(b[0]);
  for (std::size_t m = 1; m < b.size(); ++m) {
    tail += std::abs(b[m]);
    mag += std::abs(b[m]);
  }
  const real g = b[0] - tail;
  return {g, g > gamma_k(b.size() + 1) * mag};
}

struct line_rec {
  std::size_t no;
  std::string text;
  std::vector<std::string> f;
};

}  // namespace detail

/// Parse and validate a table (format version 1) held in memory.
[[nodiscard]] inline table parse(const std::string& text) {
  using namespace detail;
  const auto nl1 = text.find('\n');
  if (nl1 == std::string::npos || text.substr(0, nl1) != magic) fail(1, "bad magic or unsupported version");
  const auto nl2 = text.find('\n', nl1 + 1);
  if (nl2 == std::string::npos) fail(2, "missing checksum line");
  const auto hdr = split(text.substr(nl1 + 1, nl2 - nl1 - 1));
  if (hdr.size() != 2 || hdr[0] != "sha256" || hdr[1].size() != 64) fail(2, "bad checksum line");
  const std::string body = text.substr(nl2 + 1);
  const std::string digest = sha256_hex(body);
  if (digest != hdr[1]) fail(2, "SHA-256 mismatch (file " + hdr[1] + ", computed " + digest + ")");

  table t;
  t.sha256 = digest;
  std::vector<line_rec> lines;
  {
    std::size_t pos = 0, ln = 3;
    while (pos < body.size()) {
      const auto e = body.find('\n', pos);
      if (e == std::string::npos) fail(ln, "missing final line feed");
      std::string s = body.substr(pos, e - pos);
      // comments and blank lines (empty or white space only) carry no data
      if (!s.empty() && s[0] != '#') {
        auto f = split(s);
        if (!f.empty()) lines.push_back({ln, std::move(s), std::move(f)});
      }
      pos = e + 1;
      ++ln;
    }
  }
  const std::size_t last_line = lines.empty() ? 3 : lines.back().no;
  std::size_t k = 0;
  auto peek = [&]() -> std::string_view { return k < lines.size() ? std::string_view(lines[k].f[0]) : std::string_view{}; };
  auto next = [&](std::string_view key, std::size_t min_fields) -> const std::vector<std::string>& {
    if (k >= lines.size()) fail(last_line, "unexpected end of file, expected " + std::string(key));
    const auto& L = lines[k];
    if (!key.empty() && L.f[0] != key)
      fail(L.no, "expected record '" + std::string(key) + "', got '" + L.text.substr(0, 40) + "'");
    if (L.f.size() < min_fields) fail(L.no, "too few fields in '" + std::string(key) + "'");
    ++k;
    return L.f;
  };
  auto cur = [&]() { return k > 0 ? lines[k - 1].no : std::size_t{3}; };
  auto finite = [&](real v) {
    if (!std::isfinite(v)) fail(cur(), "non-finite number");
    return v;
  };
  auto num = [&](const std::string& s) { return finite(to_real(s, cur())); };
  auto integer = [&](const std::string& s, long long lo, long long hi) { return to_int(s, cur(), lo, hi); };
  auto read_vec = [&](const std::vector<std::string>& f, std::size_t start) {
    const auto n = static_cast<std::size_t>(integer(f[start], 1, static_cast<long long>(max_degree) + 1));
    if (f.size() != start + 1 + n) fail(cur(), "bad coefficient count");
    std::vector<real> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = num(f[start + 1 + i]);
    return v;
  };

  while (peek() == "meta") {
    const auto& f = next("meta", 2);
    const std::string& s = lines[k - 1].text;
    const auto p = s.find(' ', 5);
    t.meta[f[1]] = p == std::string::npos ? std::string{} : s.substr(p + 1);
  }
  for (const char* key : {"format_version", "if97_release", "if97_implementation", "generator", "command", "created",
                          "python", "numpy", "scipy", "sympy", "license", "spec", "sources", "domain_liquid",
                          "domain_vapour", "derivative_orders", "tolerances", "degrees", "geometry"})
    if (!t.meta.contains(key)) fail(cur(), std::string("missing meta key ") + key);
  if (t.meta["format_version"] != std::to_string(format_version)) fail(cur(), "meta format_version mismatch");

  auto f = next("candidate", 2);
  if (f[1] == "A")
    t.cand = candidate::A;
  else if (f[1] == "B")
    t.cand = candidate::B;
  else
    fail(cur(), "candidate must be A or B");
  f = next("potential", 2);
  if (f[1] != (t.cand == candidate::A ? "s_rho_e" : "f_rho_T")) fail(cur(), "potential does not match candidate");
  f = next("R", 2);
  t.R = num(f[1]);
  if (t.R != 461.526) fail(cur(), "R must be the IF97 gas constant 461.526");
  f = next("order", 2);
  t.r = static_cast<int>(integer(f[1], order, order));
  f = next("weight", 3);
  t.weight = read_vec(f, 1);
  {
    // exact septic smoothstep (review of #20 B2.2); all values are dyadic, hence exact in binary
    const std::array<real, 8> W7 = {0.5, 1225.0 / 2048, 0, -245.0 / 2048, 0, 49.0 / 2048, 0, -5.0 / 2048};
    if (t.weight.size() != 8 || !std::equal(W7.begin(), W7.end(), t.weight.begin()))
      fail(cur(), "weight is not the septic smoothstep in Chebyshev form");
  }
  f = next("nphase", 2);
  (void)integer(f[1], 2, 2);  // exactly the phases liquid and vapour
  for (std::size_t ip = 0; ip < 2; ++ip) {
    phase ph;
    f = next("phase", 4);
    ph.name = f[1];
    if (ph.name != "liquid" && ph.name != "vapour") fail(cur(), "phase name must be liquid or vapour");
    if (t.find(ph.name) != nullptr) fail(cur(), "duplicate phase " + ph.name);
    if (f[2] == "z")
      ph.coord = blend_coord::z;
    else if (f[2] == "lnrho")
      ph.coord = blend_coord::log_rho;
    else
      fail(cur(), "bad blend coordinate");
    // every patch block has more than one record: the remaining record count bounds npatch
    const auto npatch = static_cast<std::size_t>(integer(f[3], 1, static_cast<long long>(lines.size() - k)));
    for (std::size_t b = 0; b + 1 < npatch; ++b) {
      f = next("band", 3);
      const real lo = num(f[1]), hi = num(f[2]);
      if (!(lo < hi) || (!ph.bands.empty() && lo < ph.bands.back().second)) fail(cur(), "bands not increasing/disjoint");
      ph.bands.emplace_back(lo, hi);
    }
    for (std::size_t ipa = 0; ipa < npatch; ++ipa) {
      patch P;
      f = next("patch", 5);
      P.name = f[1];
      for (const auto& Q : ph.patches)
        if (Q.name == P.name) fail(cur(), "duplicate patch " + P.name);
      P.source = static_cast<int>(integer(f[2], 1, 3));
      if (f[3] == "log")
        P.dens = dens_coord::log_rho;
      else if (f[3] == "lin")
        P.dens = dens_coord::lin_rho;
      else
        fail(cur(), "bad density coordinate");
      if (f[4] == "d")
        P.shear = shear_kind::density;
      else if (f[4] == "z")
        P.shear = shear_kind::second;
      else
        fail(cur(), "bad shear");
      f = next("u_affine", 3);
      P.u0 = num(f[1]);
      P.hu = num(f[2]);
      if (P.hu == 0) fail(cur(), "hu = 0");
      f = next("carried", 2);
      P.carried = num(f[1]);
      f = next("dmax", 3);
      P.dX = num(f[1]);
      P.du = num(f[2]);
      if (!(P.dX > 0 && P.du > 0)) fail(cur(), "extension lengths must be positive");
      f = next("curve", 4);
      if (f[1] != "a") fail(cur(), "expected curve a");
      P.a = read_vec(f, 2);
      f = next("curve", 4);
      if (f[1] != "w") fail(cur(), "expected curve w");
      P.w = read_vec(f, 2);
      if (!certify_positive(P.w)) fail(cur(), "patch " + P.name + ": w not certifiably positive on [-1,1]");
      for (const char* nm : {"a", "w"})
        for (int s : {-1, 1}) {
          f = next("curve_ext", 5);
          if (f[1] != nm || integer(f[2], -1, 1) != s) fail(cur(), "curve_ext out of order");
          auto v = read_vec(f, 3);
          if (v.size() != static_cast<std::size_t>(t.r) + 1) fail(cur(), "curve_ext must have r+1 coefficients");
          (std::string(nm) == "a" ? P.a_ext : P.w_ext)[s > 0 ? 1 : 0] = std::move(v);
        }
      f = next("w_gate", 3);
      for (std::size_t s = 0; s < 2; ++s) {
        (void)num(f[1 + s]);  // recorded value: informational, recomputed below
        const auto [g, positive] = width_gate(P.w_ext[s]);
        if (!positive) fail(cur(), "patch " + P.name + ": band-width gate (T3 P10.3) not certifiably positive");
        P.w_gate[s] = g;
      }
      for (int sx = -1; sx <= 1; ++sx)
        for (int su = -1; su <= 1; ++su) {
          f = next("piece", 5);
          if (integer(f[1], -1, 1) != sx || integer(f[2], -1, 1) != su) fail(cur(), "pieces out of order");
          series2 s;
          s.n1 = static_cast<std::size_t>(integer(f[3], 0, static_cast<long long>(max_degree)));
          s.n2 = static_cast<std::size_t>(integer(f[4], 0, static_cast<long long>(max_degree)));
          if (k >= lines.size()) fail(cur(), "missing coefficient line");
          const auto& cf = lines[k++].f;
          if (cf.size() != (s.n1 + 1) * (s.n2 + 1)) fail(cur(), "wrong number of coefficients");
          s.g.reserve(cf.size());
          for (const auto& v : cf) s.g.push_back(num(v));
          P.piece[static_cast<std::size_t>(3 * (sx + 1) + (su + 1))] = std::move(s);
        }
      check_pieces(P, t.r, cur());
      if (peek() == "errors") {
        f = next("errors", 3);
        if (f.size() % 2 != 1) fail(cur(), "errors record must be key/value pairs");
        for (std::size_t i = 1; i + 1 < f.size(); i += 2) P.errors[f[i]] = to_real(f[i + 1], cur());
      }
      f = next("end", 2);
      if (f[1] != "patch") fail(cur(), "expected 'end patch'");
      ph.patches.push_back(std::move(P));
    }
    while (peek() == "check") {
      f = next("check", 14);
      if (f.size() != 14) fail(cur(), "check vector must have 13 fields");
      check_vector cv;
      cv.rho = num(f[1]);
      cv.z = num(f[2]);
      cv.st = static_cast<status>(integer(f[3], 0, 2));
      for (std::size_t i = 0; i < 10; ++i) {
        cv.jet[i] = to_real(f[4 + i], cur());
        // non-invalid vectors carry finite jets; invalid ones carry nan (format section 6)
        if (cv.st == status::invalid ? !std::isnan(cv.jet[i]) : !std::isfinite(cv.jet[i]))
          fail(cur(), cv.st == status::invalid ? "invalid check vector must carry nan" : "non-finite check vector");
      }
      ph.checks.push_back(cv);
    }
    f = next("end", 2);
    if (f[1] != "phase") fail(cur(), "expected 'end phase'");
    if (ph.checks.empty()) fail(cur(), "phase " + ph.name + " has no check vectors");
    t.phases.push_back(std::move(ph));
  }
  f = next("end", 1);
  if (f.size() != 1) fail(cur(), "expected final 'end'");
  if (k != lines.size()) fail(lines[k].no, "trailing records");

  // conformance replay of the check vectors by the reference evaluator: the status must be
  // reproduced and non-invalid results must be finite; the deviation of the values is recorded
  // (phase::replay_deviation), not gated (D16: two evaluators of the same function differ by
  // rounding amplified by the conditioning of the jet composition).
  for (auto& ph : t.phases) {
    std::array<real, 10> scale{};
    for (const auto& cv : ph.checks)
      if (cv.st != status::invalid)
        for (std::size_t i = 0; i < 10; ++i) scale[i] = std::max(scale[i], std::abs(cv.jet[i]));
    ph.replay_deviation.fill(0);
    for (const auto& cv : ph.checks) {
      const auto r = evaluate(t, ph, cv.rho, cv.z);
      if (r.st != cv.st) fail(last_line, "phase " + ph.name + ": check vector status not reproduced");
      if (cv.st == status::invalid) continue;
      for (std::size_t i = 0; i < 10; ++i) {
        if (!std::isfinite(r.d[i])) fail(last_line, "phase " + ph.name + ": check vector evaluates to non-finite");
        const real dev = std::abs(r.d[i] - cv.jet[i]) / (scale[i] > 0 ? scale[i] : real(1));
        ph.replay_deviation[i] = std::max(ph.replay_deviation[i], dev);
      }
    }
  }
  return t;
}

/// Read, parse and validate a table file.
[[nodiscard]] inline table load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw format_error("EOS table: cannot open " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return parse(ss.str());
}

}  // namespace stdg::eos::table
