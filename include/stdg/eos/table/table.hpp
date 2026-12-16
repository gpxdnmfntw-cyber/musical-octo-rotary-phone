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

/// 3-jet of the physical potential of one patch in (rho, z), and its geometric status.
inline std::pair<jet, status> patch_jet(const patch& P, candidate cand, real R, real rho, real z) {
  const jet rj = jet::variable(rho, 0), zj = jet::variable(z, 1);
  const jet lnr = log(rj);
  const jet tj = P.dens == dens_coord::log_rho ? lnr : rj;
  const jet& sh = P.shear == shear_kind::density ? tj : zj;
  const jet& pr = P.shear == shear_kind::density ? zj : tj;
  const jet uj = (pr + (-P.u0)) * (1 / P.hu);
  const real u = uj.val();
  if (!std::isfinite(u) || std::abs(u) > 1 + P.du) return {jet{}, status::invalid};
  std::array<real, 4> A{}, W{};
  int su = 0;
  if (std::abs(u) <= 1) {
    A = series1_derivs(P.a, u, 1);
    W = series1_derivs(P.w, u, 1);
  } else {
    su = u > 1 ? 1 : -1;
    const std::size_t side = su > 0 ? 1 : 0;
    const real tau = 2 * su * (u - su) / P.du - 1;
    A = series1_derivs(P.a_ext[side], tau, 2 * su / P.du);
    W = series1_derivs(P.w_ext[side], tau, 2 * su / P.du);
  }
  const jet Xj = (sh - apply_fn(uj, A)) * recip(apply_fn(uj, W));
  const real X = Xj.val();
  if (!std::isfinite(X) || std::abs(X) > 1 + P.dX) return {jet{}, status::invalid};
  const int sx = X > 1 ? 1 : (X < -1 ? -1 : 0);
  const real lx = sx == 0 ? X : 2 * sx * (X - sx) / P.dX - 1;
  const real fx = sx == 0 ? 1 : 2 * sx / P.dX;
  const real lu = su == 0 ? u : 2 * su * (u - su) / P.du - 1;
  const real fu = su == 0 ? 1 : 2 * su / P.du;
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

// ============================================================================ loader
namespace detail {

[[noreturn]] inline void fail(std::size_t line, const std::string& msg) {
  throw format_error("EOS table, line " + std::to_string(line) + ": " + msg);
}

inline real to_real(const std::string& s, std::size_t line) {
  char* end = nullptr;
  const real v = std::strtod(s.c_str(), &end);
  if (end == s.c_str() || *end != '\0') fail(line, "not a number: '" + s + "'");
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
/// T_0 + T_1 (tau T_k = (T_{k+1} + T_{|k-1|})/2), identical to tools/eos_fit/cheb.py.
inline std::vector<real> taylor_to_cheb(real dmax, int r) {
  const auto n = static_cast<std::size_t>(r);
  std::vector<real> M((n + 1) * (n + 1), 0);
  std::vector<real> p(n + 1, 0);
  p[0] = 1;
  real fct = 1;
  for (std::size_t i = 0; i <= n; ++i) {
    if (i > 0) fct *= static_cast<real>(i);
    const real scale = std::pow(0.5 * dmax, static_cast<real>(i)) / fct;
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
/// order-r Taylor polynomial at x = side on d in [0, dmax] (format section 3).
inline std::vector<real> extension_map(std::size_t n, int side, real dmax, int r) {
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
      for (std::size_t i = 0; i <= rr; ++i) acc += M[m * (rr + 1) + i] * E[i * (n + 1) + k];
      L[m * (n + 1) + k] = acc;
    }
  return L;
}

/// Identity (side 0) or extension map, as a dense (rows x (n+1)) matrix.
inline std::vector<real> direction_map(std::size_t n, int side, real dmax, int r, std::size_t& rows) {
  if (side == 0) {
    rows = n + 1;
    std::vector<real> I((n + 1) * (n + 1), 0);
    for (std::size_t k = 0; k <= n; ++k) I[k * (n + 1) + k] = 1;
    return I;
  }
  rows = static_cast<std::size_t>(r) + 1;
  return extension_map(n, side, dmax, r);
}

inline void check_pieces(const patch& P, int r, std::size_t line) {
  const series2& c = P.at(0, 0);
  const real eps = std::numeric_limits<real>::epsilon();
  for (int sx = -1; sx <= 1; ++sx)
    for (int su = -1; su <= 1; ++su) {
      std::size_t r1 = 0, r2 = 0;
      const auto LX = direction_map(c.n1, sx, P.dX, r, r1);
      const auto LU = direction_map(c.n2, su, P.du, r, r2);
      const series2& g = P.at(sx, su);
      if (g.n1 + 1 != r1 || g.n2 + 1 != r2) fail(line, "patch " + P.name + ": piece has wrong degrees");
      for (std::size_t a = 0; a < r1; ++a)
        for (std::size_t b = 0; b < r2; ++b) {
          real val = 0, bound = 0;
          for (std::size_t i = 0; i <= c.n1; ++i)
            for (std::size_t j = 0; j <= c.n2; ++j) {
              const real t = LX[a * (c.n1 + 1) + i] * c.g[i * (c.n2 + 1) + j] * LU[b * (c.n2 + 1) + j];
              val += t;
              bound += std::abs(t);
            }
          // rounding-level identity: both sides are sums of the same products in different order
          if (std::abs(val - g.g[a * r2 + b]) > 1e3 * eps * bound + std::numeric_limits<real>::min())
            fail(line, "patch " + P.name + ": extension piece is not the linear image of c");
        }
    }
}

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
  std::vector<std::pair<std::size_t, std::string>> lines;
  {
    std::size_t pos = 0, ln = 3;
    while (pos < body.size()) {
      const auto e = body.find('\n', pos);
      if (e == std::string::npos) fail(ln, "missing final line feed");
      std::string s = body.substr(pos, e - pos);
      if (!s.empty() && s[0] != '#') lines.emplace_back(ln, std::move(s));
      pos = e + 1;
      ++ln;
    }
  }
  std::size_t k = 0;
  auto next = [&](std::string_view key, std::size_t min_fields) -> std::vector<std::string> {
    if (k >= lines.size()) fail(lines.empty() ? 3 : lines.back().first, "unexpected end of file, expected " + std::string(key));
    auto f = split(lines[k].second);
    if (f.empty() || (!key.empty() && f[0] != key))
      fail(lines[k].first, "expected record '" + std::string(key) + "', got '" + lines[k].second.substr(0, 40) + "'");
    if (f.size() < min_fields) fail(lines[k].first, "too few fields in '" + std::string(key) + "'");
    ++k;
    return f;
  };
  auto cur = [&]() { return k > 0 ? lines[k - 1].first : std::size_t{3}; };
  auto finite = [&](real v) {
    if (!std::isfinite(v)) fail(cur(), "non-finite number");
    return v;
  };
  auto read_vec = [&](const std::vector<std::string>& f, std::size_t start) {
    const auto n = static_cast<std::size_t>(to_real(f[start], cur()));
    if (f.size() != start + 1 + n || n == 0 || n > max_degree + 1) fail(cur(), "bad coefficient count");
    std::vector<real> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = finite(to_real(f[start + 1 + i], cur()));
    return v;
  };

  while (k < lines.size() && split(lines[k].second)[0] == "meta") {
    const auto f = next("meta", 2);
    const std::string& s = lines[k - 1].second;
    const auto p = s.find(' ', 5);
    t.meta[f[1]] = p == std::string::npos ? std::string{} : s.substr(p + 1);
  }
  for (const char* key : {"format_version", "if97_release", "if97_implementation", "generator", "command", "created",
                          "python", "numpy", "scipy", "license", "spec", "sources", "domain_liquid", "domain_vapour",
                          "derivative_orders", "tolerances", "degrees"})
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
  t.R = finite(to_real(f[1], cur()));
  if (t.R != 461.526) fail(cur(), "R must be the IF97 gas constant 461.526");
  f = next("order", 2);
  t.r = static_cast<int>(to_real(f[1], cur()));
  if (t.r != order) fail(cur(), "order must be 3 (m_F = 2)");
  f = next("weight", 3);
  t.weight = read_vec(f, 1);
  {
    // exact septic smoothstep (review of #20 B2.2); all values are dyadic, hence exact in binary
    const std::array<real, 8> W7 = {0.5, 1225.0 / 2048, 0, -245.0 / 2048, 0, 49.0 / 2048, 0, -5.0 / 2048};
    if (t.weight.size() != 8 || !std::equal(W7.begin(), W7.end(), t.weight.begin()))
      fail(cur(), "weight is not the septic smoothstep in Chebyshev form");
  }
  f = next("nphase", 2);
  const auto nphase = static_cast<std::size_t>(to_real(f[1], cur()));
  for (std::size_t ip = 0; ip < nphase; ++ip) {
    phase ph;
    f = next("phase", 4);
    ph.name = f[1];
    if (ph.name != "liquid" && ph.name != "vapour") fail(cur(), "phase name must be liquid or vapour");
    if (f[2] == "z")
      ph.coord = blend_coord::z;
    else if (f[2] == "lnrho")
      ph.coord = blend_coord::log_rho;
    else
      fail(cur(), "bad blend coordinate");
    const auto npatch = static_cast<std::size_t>(to_real(f[3], cur()));
    if (npatch == 0) fail(cur(), "phase without patches");
    for (std::size_t b = 0; b + 1 < npatch; ++b) {
      f = next("band", 3);
      const real lo = finite(to_real(f[1], cur())), hi = finite(to_real(f[2], cur()));
      if (!(lo < hi) || (!ph.bands.empty() && lo < ph.bands.back().second)) fail(cur(), "bands not increasing/disjoint");
      ph.bands.emplace_back(lo, hi);
    }
    for (std::size_t ipa = 0; ipa < npatch; ++ipa) {
      patch P;
      f = next("patch", 5);
      P.name = f[1];
      P.source = static_cast<int>(to_real(f[2], cur()));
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
      P.u0 = finite(to_real(f[1], cur()));
      P.hu = finite(to_real(f[2], cur()));
      if (P.hu == 0) fail(cur(), "hu = 0");
      f = next("carried", 2);
      P.carried = finite(to_real(f[1], cur()));
      f = next("dmax", 3);
      P.dX = finite(to_real(f[1], cur()));
      P.du = finite(to_real(f[2], cur()));
      if (!(P.dX > 0 && P.du > 0)) fail(cur(), "extension lengths must be positive");
      f = next("curve", 4);
      if (f[1] != "a") fail(cur(), "expected curve a");
      P.a = read_vec(f, 2);
      f = next("curve", 4);
      if (f[1] != "w") fail(cur(), "expected curve w");
      P.w = read_vec(f, 2);
      for (std::size_t i = 0; i <= 2000; ++i) {
        const real u = -1 + static_cast<real>(i) / 1000;
        if (!(series1_derivs(P.w, u, 1)[0] > 0)) fail(cur(), "patch " + P.name + ": w not positive on [-1,1]");
      }
      for (const char* nm : {"a", "w"})
        for (int s : {-1, 1}) {
          f = next("curve_ext", 5);
          if (f[1] != nm || static_cast<int>(to_real(f[2], cur())) != s) fail(cur(), "curve_ext out of order");
          auto v = read_vec(f, 3);
          if (v.size() != static_cast<std::size_t>(t.r) + 1) fail(cur(), "curve_ext must have r+1 coefficients");
          (std::string(nm) == "a" ? P.a_ext : P.w_ext)[s > 0 ? 1 : 0] = std::move(v);
        }
      f = next("w_gate", 3);
      for (std::size_t s = 0; s < 2; ++s) {
        P.w_gate[s] = finite(to_real(f[1 + s], cur()));
        const auto& b = P.w_ext[s];
        real g = b[0];
        for (std::size_t m = 1; m < b.size(); ++m) g -= std::abs(b[m]);
        if (!(P.w_gate[s] > 0) || std::abs(g - P.w_gate[s]) > 1e-12 * std::abs(b[0]))
          fail(cur(), "patch " + P.name + ": band-width gate (T3 P10.3) not positive or inconsistent");
      }
      for (int sx = -1; sx <= 1; ++sx)
        for (int su = -1; su <= 1; ++su) {
          f = next("piece", 5);
          if (static_cast<int>(to_real(f[1], cur())) != sx || static_cast<int>(to_real(f[2], cur())) != su)
            fail(cur(), "pieces out of order");
          series2 s;
          s.n1 = static_cast<std::size_t>(to_real(f[3], cur()));
          s.n2 = static_cast<std::size_t>(to_real(f[4], cur()));
          if (s.n1 > max_degree || s.n2 > max_degree) fail(cur(), "degree too large");
          if (k >= lines.size()) fail(cur(), "missing coefficient line");
          const auto cf = split(lines[k++].second);
          if (cf.size() != (s.n1 + 1) * (s.n2 + 1)) fail(cur(), "wrong number of coefficients");
          s.g.reserve(cf.size());
          for (const auto& v : cf) s.g.push_back(finite(to_real(v, cur())));
          P.piece[static_cast<std::size_t>(3 * (sx + 1) + (su + 1))] = std::move(s);
        }
      check_pieces(P, t.r, cur());
      if (k < lines.size() && split(lines[k].second)[0] == "errors") {
        f = next("errors", 3);
        if (f.size() % 2 != 1) fail(cur(), "errors record must be key/value pairs");
        for (std::size_t i = 1; i + 1 < f.size(); i += 2) P.errors[f[i]] = to_real(f[i + 1], cur());
      }
      f = next("end", 2);
      if (f[1] != "patch") fail(cur(), "expected 'end patch'");
      ph.patches.push_back(std::move(P));
    }
    while (k < lines.size() && split(lines[k].second)[0] == "check") {
      f = next("check", 14);
      if (f.size() != 14) fail(cur(), "check vector must have 13 fields");
      check_vector cv;
      cv.rho = to_real(f[1], cur());
      cv.z = to_real(f[2], cur());
      const int st = static_cast<int>(to_real(f[3], cur()));
      if (st < 0 || st > 2) fail(cur(), "bad status");
      cv.st = static_cast<status>(st);
      for (std::size_t i = 0; i < 10; ++i) cv.jet[i] = to_real(f[4 + i], cur());
      ph.checks.push_back(cv);
    }
    f = next("end", 2);
    if (f[1] != "phase") fail(cur(), "expected 'end phase'");
    t.phases.push_back(std::move(ph));
  }
  f = next("end", 1);
  if (f.size() != 1) fail(cur(), "expected final 'end'");
  if (k != lines.size()) fail(lines[k].first, "trailing records");

  // conformance: the check vectors are reproduced by the reference evaluator
  for (const auto& ph : t.phases) {
    if (ph.checks.empty()) fail(cur(), "phase " + ph.name + " has no check vectors");
    std::array<real, 10> scale{};
    for (const auto& cv : ph.checks)
      if (cv.st != status::invalid)
        for (std::size_t i = 0; i < 10; ++i) scale[i] = std::max(scale[i], std::abs(cv.jet[i]));
    for (const auto& cv : ph.checks) {
      const auto r = evaluate(t, ph, cv.rho, cv.z);
      if (r.st != cv.st) fail(cur(), "phase " + ph.name + ": check vector status not reproduced");
      if (cv.st == status::invalid) continue;
      for (std::size_t i = 0; i < 10; ++i)
        if (!(std::abs(r.d[i] - cv.jet[i]) <= 1e-10 * scale[i]))
          fail(cur(), "phase " + ph.name + ": check vector not reproduced (component " + std::to_string(i) + ")");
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
