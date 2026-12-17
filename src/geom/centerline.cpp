// Centerline fitting, arc length and queries (WP L0-B, issue #3).

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <string>

#include "stdg/geom/centerline.hpp"
#include "stdg/geom/detail.hpp"
#include "stdg/la/dense.hpp"

namespace stdg::geom {

namespace {

using detail::clenshaw;

constexpr real kEps = std::numeric_limits<real>::epsilon();
constexpr real kInf = std::numeric_limits<real>::infinity();

struct LeftBC {
  bool value = false;
  Vec3 v{};
  bool deriv = false;
  Vec3 d{};  // dX/dsigma at the left end
};

struct Trial {
  std::vector<real> c;  // 3 * (degree+1), [comp][n]
  int degree = 0;
  real max_res = kInf;
  bool ok = false;
};

/// T_0..T_d at xi.
void cheb_row(real xi, std::size_t d, real* row) {
  row[0] = 1.0;
  if (d >= 1) row[1] = xi;
  for (std::size_t n = 2; n <= d; ++n) row[n] = 2.0 * xi * row[n - 1] - row[n - 2];
}

Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3 cross(const Vec3& u, const Vec3& w) {
  return {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
}

/// Menger curvature of three points (any spacing): 2 |u x w| / (|u| |w| |u + w|).
real menger_curvature(const Vec3& a, const Vec3& b, const Vec3& c) {
  const Vec3 u = sub(b, a), w = sub(c, b);
  const real den = norm(u) * norm(w) * norm(sub(c, a));
  return den > 0.0 ? 2.0 * norm(cross(u, w)) / den : 0.0;
}

struct Problem {
  const std::vector<real>& sig;
  const std::vector<Vec3>& P;
  const std::vector<bool>& virt;  ///< virtual points (forced-break markers) carry no data
  std::size_t i, j;
  std::size_t jx;  ///< last data point used (>= j): look-ahead beyond the patch end
  LeftBC left;
  bool right_pin;    ///< value of P_j pinned at the right end (only when jx == j)
  bool right_deriv;  ///< slope `rd` pinned at the right end (closed loops)
  Vec3 rd;
  bool interpolate;
  const FitOptions& opt;
};

/// Max distance at the data points i..jx; `best` (if given) receives the per-point minimum
/// for the points the patch owns (i..j). The coefficients are in the variable of [i, j].
real patch_residual(const Problem& pr, const std::vector<real>& c, std::size_t d,
                    std::vector<real>* best = nullptr) {
  const real h = pr.sig[pr.j] - pr.sig[pr.i];
  real mx = 0.0;
  for (std::size_t r = pr.i; r <= pr.jx; ++r) {
    if (pr.virt[r]) continue;
    const real xi = 2.0 * (pr.sig[r] - pr.sig[pr.i]) / h - 1.0;
    real e2 = 0.0;
    for (std::size_t q = 0; q < 3; ++q) {
      const real dx = clenshaw(&c[q * (d + 1)], d + 1, xi) - pr.P[r][q];
      e2 += dx * dx;
    }
    const real e = std::sqrt(e2);
    mx = std::max(mx, e);
    if (best != nullptr && r <= pr.j) (*best)[r] = std::min((*best)[r], e);
  }
  return mx;
}

/// Number of data rows of the least-squares problem and of constraints.
struct Counts {
  std::size_t rows = 0, k = 0;
};
Counts count_rows(const Problem& pr) {
  Counts n;
  for (std::size_t r = pr.i; r <= pr.jx; ++r) {
    if (pr.virt[r]) continue;
    if (r == pr.i && pr.left.value) continue;
    if (r == pr.j && pr.right_pin) continue;
    ++n.rows;
  }
  n.k = std::size_t{pr.left.value} + std::size_t{pr.left.deriv} + std::size_t{pr.right_pin} +
        std::size_t{pr.right_deriv};
  return n;
}

/// Constrained LS fit of degree d on points i..jx (data rows: all non-virtual points not
/// pinned; in interpolation mode every data point is a constraint instead).
Trial fit_degree(const Problem& pr, std::size_t d) {
  const std::size_t i = pr.i, j = pr.j, jx = pr.jx;
  // The fit lives on the extended interval [sig_i, sig_jx] (look-ahead data make the end
  // value and slope handed to the next patch interior-quality, which keeps C1 chains
  // stable); the result is re-expanded onto [sig_i, sig_j] afterwards.
  const real h = pr.sig[jx] - pr.sig[i];
  const std::size_t n = d + 1;
  std::vector<std::vector<real>> crow, arow;
  std::vector<Vec3> crhs, arhs;
  std::vector<real> row(n);
  if (pr.left.value) {
    cheb_row(-1.0, d, row.data());
    crow.push_back(row);
    crhs.push_back(pr.left.v);
  }
  for (std::size_t r = i; r <= jx; ++r) {
    if (pr.virt[r]) continue;
    if (r == i && pr.left.value) continue;
    const real xi = 2.0 * (pr.sig[r] - pr.sig[i]) / h - 1.0;
    cheb_row(xi, d, row.data());
    if (pr.interpolate || (r == j && pr.right_pin)) {
      crow.push_back(row);
      crhs.push_back(pr.P[r]);
    } else {
      arow.push_back(row);
      arhs.push_back(pr.P[r]);
    }
  }
  if (pr.left.deriv) {
    for (std::size_t k = 0; k < n; ++k) {
      const real kk = static_cast<real>(k);
      row[k] = (2.0 / h) * ((k % 2 == 0) ? -1.0 : 1.0) * kk * kk;  // dT_k/dsigma at xi=-1
    }
    crow.push_back(row);
    crhs.push_back(pr.left.d);
  }
  if (pr.right_deriv) {
    for (std::size_t k = 0; k < n; ++k) {
      const real kk = static_cast<real>(k);
      row[k] = (2.0 / h) * kk * kk;  // dT_k/dsigma at xi=+1
    }
    crow.push_back(row);
    crhs.push_back(pr.rd);
  }
  Trial t;
  t.degree = static_cast<int>(d);
  t.c.assign(3 * n, 0.0);
  if (crow.size() > n || arow.size() + crow.size() < n) return t;  // not admissible
  la::Dense A(arow.size(), n), C(crow.size(), n);
  for (std::size_t r = 0; r < arow.size(); ++r)
    for (std::size_t k = 0; k < n; ++k) A(r, k) = arow[r][k];
  for (std::size_t r = 0; r < crow.size(); ++r)
    for (std::size_t k = 0; k < n; ++k) C(r, k) = crow[r][k];
  std::vector<std::vector<real>> b(3, std::vector<real>(arow.size())),
      e(3, std::vector<real>(crow.size()));
  for (std::size_t q = 0; q < 3; ++q) {
    for (std::size_t r = 0; r < arow.size(); ++r) b[q][r] = arhs[r][q];
    for (std::size_t r = 0; r < crow.size(); ++r) e[q][r] = crhs[r][q];
  }
  const auto sol = la::constrained_lsq(A, C, b, e);
  if (sol.singular) return t;  // rank-deficient: rejected (max_res stays infinite)
  for (std::size_t q = 0; q < 3; ++q)
    std::copy(sol.c[q].begin(), sol.c[q].end(), t.c.begin() + static_cast<std::ptrdiff_t>(q * n));
  if (jx != j) {  // re-expand onto the patch interval: exact (degree-d polynomial, d+1 nodes)
    const real hp = pr.sig[j] - pr.sig[i];
    const auto nodes = detail::cgl_nodes(d);
    std::vector<real> f(n), cnew(3 * n);
    for (std::size_t q = 0; q < 3; ++q) {
      for (std::size_t k = 0; k < n; ++k) {
        const real sg = 0.5 * (nodes[k] + 1.0) * hp;  // offset from sig_i
        f[k] = clenshaw(&t.c[q * n], n, 2.0 * sg / h - 1.0);
      }
      const auto cq = detail::values_to_coeffs(f);
      std::copy(cq.begin(), cq.end(), cnew.begin() + static_cast<std::ptrdiff_t>(q * n));
    }
    t.c = std::move(cnew);
  }
  t.max_res = patch_residual(pr, t.c, d);
  return t;
}

/// Smallest degree meeting the tolerance (least squares mode).
Trial fit_ls(const Problem& pr) {
  const Counts cn = count_rows(pr);
  const std::size_t k = cn.k, rows = cn.rows;
  // n = d+1 coefficients, n-k free after the constraints. Overdetermination: the free
  // parameters may use at most rows/oversampling of the data rows, otherwise a high-degree
  // patch interpolates noisy/non-uniform points and oscillates between them. When even the
  // constraints cannot be met (too few points) the lowest admissible degree is used.
  const std::size_t dneed = std::max<std::size_t>(k, 2) - 1;
  const auto nfree_max = static_cast<std::size_t>(static_cast<real>(rows) / pr.opt.oversampling);
  const std::size_t dcap = k + nfree_max >= 1 ? k + nfree_max - 1 : 0;
  const std::size_t dmax =
      std::max(std::min(static_cast<std::size_t>(pr.opt.max_degree), dcap), dneed);
  const std::size_t dlo =
      std::min(std::max(static_cast<std::size_t>(pr.opt.min_degree), dneed), dmax);
  Trial best;  // lowest-residual admissible trial (rank-deficient ones are skipped)
  for (std::size_t d = dlo; d <= dmax; ++d) {
    Trial t = fit_degree(pr, d);
    t.ok = t.max_res <= pr.opt.tol;
    if (t.ok) return t;
    if (t.max_res < best.max_res || best.c.empty()) best = std::move(t);
  }
  return best;
}

/// Exact interpolation of all data points of the patch (+ derivative continuity).
Trial fit_interp(const Problem& pr) {
  std::size_t npts = 0;
  for (std::size_t r = pr.i; r <= pr.j; ++r)
    if (!pr.virt[r] && !(r == pr.i && pr.left.value)) ++npts;
  const std::size_t k = npts + std::size_t{pr.left.value} + std::size_t{pr.left.deriv} +
                        std::size_t{pr.right_deriv};
  Trial t = fit_degree(pr, std::max<std::size_t>(k, 2) - 1);
  t.ok = std::isfinite(t.max_res);
  return t;
}

}  // namespace

struct CenterlineBuilder {
  static Centerline build(std::span<const Vec3> points, const FitOptions& opt);
};

namespace {

/// Arc-length series of one patch; returns false if the tail criterion was not met.
/// `speed_ratio` receives min|X'|/max|X'| sampled at the CGL nodes.
bool build_arclength(Centerline::Patch& p, real& speed_ratio) {
  const real h = p.sigma1 - p.sigma0;
  const std::size_t nd = p.n_c() - 1;  // coefficients of d1 per component
  constexpr real tail_tol = 5e-15;
  std::vector<real> coef;
  bool converged = false;
  speed_ratio = 1.0;
  for (std::size_t N = 8; N <= 512; N *= 2) {
    const auto xi = detail::cgl_nodes(N);
    std::vector<real> f(N + 1);
    real fmin = kInf, fmax = 0.0;
    for (std::size_t k = 0; k <= N; ++k) {
      real s2 = 0.0;
      for (std::size_t q = 0; q < 3; ++q) {
        const real v = clenshaw(&p.d1[q * nd], nd, xi[k]);
        s2 += v * v;
      }
      f[k] = std::sqrt(s2);
      fmin = std::min(fmin, f[k]);
      fmax = std::max(fmax, f[k]);
    }
    expects(fmax > 0.0, "centerline patch has zero speed");
    speed_ratio = fmin / fmax;
    coef = detail::values_to_coeffs(f);
    real amax = 0.0;
    for (real v : coef) amax = std::max(amax, std::abs(v));
    real tail = 0.0;
    for (std::size_t k = 3 * N / 4; k <= N; ++k) tail = std::max(tail, std::abs(coef[k]));
    if (tail <= tail_tol * amax) {
      converged = true;
      while (coef.size() > 1 && std::abs(coef.back()) <= 1e-15 * amax) coef.pop_back();
      break;
    }
  }
  p.sc = detail::antiderivative_coeffs(coef);
  for (real& v : p.sc) v *= 0.5 * h;
  return converged;
}

/// Corner detection with significance against the tolerance (see FitOptions::corner_angle).
std::vector<bool> detect_corners(const std::vector<Vec3>& P, const std::vector<real>& pl,
                                 const FitOptions& opt) {
  const std::size_t n = P.size();
  std::vector<bool> corner(n, false);
  if (opt.corner_angle <= 0.0 || n < 3) return corner;
  const real lw = opt.interpolate ? 0.0 : 10.0 * opt.tol / opt.corner_angle;
  std::vector<real> angle(n, 0.0);
  std::size_t a = 0, b = 0;
  for (std::size_t i = 1; i + 1 < n; ++i) {
    // left window end: largest index < i with pl[i] - pl[a] >= lw (else the first point)
    while (a + 1 < i && pl[i] - pl[a + 1] >= lw) ++a;
    if (b < i + 1) b = i + 1;
    while (b + 1 < n && pl[b] - pl[i] < lw) ++b;
    const Vec3 u = sub(P[i], P[a]), w = sub(P[b], P[i]);
    const real cs = std::clamp(dot(u, w) / (norm(u) * norm(w)), -1.0, 1.0);
    angle[i] = std::acos(cs);
    // A window truncated by the ends of the data is noise-dominated (direction error up to
    // ~ 2 tol / length): demand a correspondingly larger turn there.
    const real dmin = std::min(norm(u), norm(w));
    if (!opt.interpolate && dmin < lw) angle[i] -= 4.0 * opt.tol / dmin;
  }
  // non-maximum suppression within one window length
  std::vector<std::size_t> cand;
  for (std::size_t i = 1; i + 1 < n; ++i)
    if (angle[i] > opt.corner_angle) cand.push_back(i);
  std::sort(cand.begin(), cand.end(), [&](std::size_t x, std::size_t y) {
    return angle[x] > angle[y] || (angle[x] == angle[y] && x < y);
  });
  std::vector<std::size_t> kept;
  for (std::size_t c : cand) {
    bool near = false;
    for (std::size_t k : kept)
      if (std::abs(pl[c] - pl[k]) < lw) {
        near = true;
        break;
      }
    if (!near) {
      kept.push_back(c);
      corner[c] = true;
    }
  }
  return corner;
}

}  // namespace

Centerline CenterlineBuilder::build(std::span<const Vec3> points, const FitOptions& opt) {
  expects(points.size() >= 2, "centerline needs at least two points");
  expects(opt.max_degree >= 3 || opt.interpolate, "max_degree must be >= 3");
  expects(opt.min_degree >= 1, "min_degree must be >= 1");
  expects(opt.interp_points >= 2, "interp_points must be >= 2");
  const std::size_t n0 = points.size();
  std::vector<Vec3> P0(points.begin(), points.end());
  std::vector<real> chord0(n0, 0.0), pl0(n0, 0.0);  // chord lengths, cumulative polyline length
  for (std::size_t i = 1; i < n0; ++i) {
    chord0[i] = norm(sub(P0[i], P0[i - 1]));
    expects(chord0[i] > 0.0, "consecutive centerline points must be distinct");
    pl0[i] = pl0[i - 1] + chord0[i];
  }
  const bool closed = opt.closed;
  if (closed) {
    expects(n0 >= 4, "closed loop needs at least 4 points");
    expects(norm(sub(P0.front(), P0.back())) <= 1e-9 * pl0.back(),
            "closed loop: last point must coincide with the first");
  }

  // ---- corners (original point indices)
  std::vector<bool> corner0 = detect_corners(P0, pl0, opt);
  for (std::size_t c : opt.corners) {
    expects(c > 0 && c + 1 < n0, "explicit corner must be an interior point index");
    corner0[c] = true;
  }
  corner0.front() = corner0.back() = true;
  std::vector<bool> break0(n0, false);
  for (std::size_t c : opt.breaks) {
    expects(c > 0 && c + 1 < n0, "explicit break must be an interior point index");
    break0[c] = true;
  }

  // ---- parameter: chord length corrected to circular-arc length. For a chord c of a
  // circle of curvature k the arc is (2/k) asin(k c/2) = c (1 + (kc)^2/24 + ...). Plain
  // chord lengths differ from arc length by this term, which is not a smooth function of
  // the point positions when the spacing is non-uniform and would limit the achievable
  // accuracy to about k^2 h^3/24. k is the Menger curvature of consecutive point triples
  // (averaged over the chord's end points; one-sided next to corners/breaks, where the
  // curvature may jump). If k c/2 exceeds 0.35 the estimate is deemed unreliable (noise,
  // near-duplicate points) and the chord is used uncorrected.
  std::vector<real> menger(n0, -1.0);  // -1: undefined
  if (opt.arc_correction) {
    for (std::size_t i = 1; i + 1 < n0; ++i)
      if (!corner0[i] && !break0[i])
        menger[i] = menger_curvature(P0[i - 1], P0[i], P0[i + 1]);
    if (closed && !corner0[1] && !break0[1]) {
      // the seam point: neighbours across the seam
      const real k = menger_curvature(P0[n0 - 2], P0[0], P0[1]);
      menger[0] = menger[n0 - 1] = k;
    }
  }
  std::vector<real> sig0(n0, 0.0);
  for (std::size_t i = 1; i < n0; ++i) {
    real k = 0.0;
    const real k0 = menger[i - 1], k1 = menger[i];
    if (k0 >= 0.0 && k1 >= 0.0) k = 0.5 * (k0 + k1);
    else if (k0 >= 0.0) k = k0;
    else if (k1 >= 0.0) k = k1;
    const real x = 0.5 * k * chord0[i];
    real arc = chord0[i];
    if (x > 0.0 && x <= 0.35) arc = chord0[i] * std::asin(x) / x;
    sig0[i] = sig0[i - 1] + arc;
  }

  // ---- closed loop: slope dX/dsigma at the seam from a local cubic LS fit across it
  Vec3 d0{};
  if (closed) {
    const std::size_t w = std::min<std::size_t>(6, (n0 - 1) / 4);
    const real tot = sig0.back();
    std::vector<real> ts;
    std::vector<Vec3> ps;
    for (std::size_t k = w; k >= 1; --k) {
      ts.push_back(sig0[n0 - 1 - k] - tot);
      ps.push_back(P0[n0 - 1 - k]);
    }
    ts.push_back(0.0);
    ps.push_back(P0[0]);
    for (std::size_t k = 1; k <= w; ++k) {
      ts.push_back(sig0[k]);
      ps.push_back(P0[k]);
    }
    if (w >= 2) {
      const real sc = std::max(-ts.front(), ts.back());
      const std::size_t deg = std::min<std::size_t>(3, ts.size() - 2);
      la::Dense A(ts.size(), deg + 1);
      for (std::size_t r = 0; r < ts.size(); ++r) {
        real pw = 1.0;
        for (std::size_t c = 0; c <= deg; ++c, pw *= ts[r] / sc) A(r, c) = pw;
      }
      la::Dense C(1, deg + 1);  // pass through the seam point exactly
      C(0, 0) = 1.0;
      std::vector<std::vector<real>> b(3, std::vector<real>(ts.size())), e(3, std::vector<real>(1));
      for (std::size_t q = 0; q < 3; ++q) {
        for (std::size_t r = 0; r < ts.size(); ++r) b[q][r] = ps[r][q];
        e[q][0] = P0[0][q];
      }
      const auto sol = la::constrained_lsq(A, C, b, e);
      expects(!sol.singular, "closed loop: seam slope estimate is rank deficient");
      for (std::size_t q = 0; q < 3; ++q) d0[q] = sol.c[q][1] / sc;
    } else {
      const Vec3 dd = sub(P0[1], P0[n0 - 2]);
      const real dt = sig0[1] + (tot - sig0[n0 - 2]);
      for (std::size_t q = 0; q < 3; ++q) d0[q] = dd[q] / dt;
    }
  }

  // ---- merged point arrays with virtual points at break_positions
  std::vector<real> bpos = opt.break_positions;
  std::sort(bpos.begin(), bpos.end());
  std::vector<Vec3> P;
  std::vector<real> sig, pl;
  std::vector<bool> virt, is_corner, is_break;
  std::size_t nb = 0;
  const real tolpos = 1e-12 * sig0.back();
  for (std::size_t i = 0; i < n0; ++i) {
    if (i > 0) {
      while (nb < bpos.size() && bpos[nb] < sig0[i] - tolpos) {
        const real pos = bpos[nb++];
        expects(pos > sig0[i - 1] + tolpos, "break_positions must be interior positions along the curve");
        const real f = (pos - sig0[i - 1]) / (sig0[i] - sig0[i - 1]);
        Vec3 v{};
        for (std::size_t q = 0; q < 3; ++q) v[q] = P0[i - 1][q] + f * (P0[i][q] - P0[i - 1][q]);
        P.push_back(v);
        sig.push_back(pos);
        pl.push_back(pl0[i - 1] + f * chord0[i]);
        virt.push_back(true);
        is_corner.push_back(false);
        is_break.push_back(true);
      }
      // a position coinciding with a data point is a break at that point
      while (nb < bpos.size() && std::abs(bpos[nb] - sig0[i]) <= tolpos) {
        expects(i + 1 < n0, "break_positions must be interior positions along the curve");
        break0[i] = true;
        ++nb;
      }
    }
    P.push_back(P0[i]);
    sig.push_back(sig0[i]);
    pl.push_back(pl0[i]);
    virt.push_back(false);
    is_corner.push_back(corner0[i]);
    is_break.push_back(break0[i] || corner0[i]);
  }
  expects(nb == bpos.size(), "break_positions must be interior positions along the curve");
  const std::size_t n = P.size();

  Centerline cl;
  cl.closed_ = closed;
  FitReport& rep = cl.report_;
  std::vector<std::size_t> corner_patch, forced_patch;  // patches starting at corners / forced breaks
  std::vector<real> best(n, kInf);                       // per-point residual
  std::size_t a = 0;
  while (a + 1 < n) {
    std::size_t b = a + 1;
    while (!is_corner[b]) ++b;
    if (a > 0) corner_patch.push_back(cl.patches_.size());
    std::size_t npts = 0;
    for (std::size_t r = a; r <= b; ++r) npts += virt[r] ? 0U : 1U;
    const bool seg_interp = opt.interpolate || npts < opt.min_ls_points;
    if (seg_interp && !opt.interpolate) ++rep.sparse_segments;
    const bool seg_pin_start = a > 0 || opt.pin_endpoints || closed;
    const bool seg_pin_end = b + 1 < n || opt.pin_endpoints || closed;
    const bool seam_start = closed && a == 0, seam_end = closed && b + 1 == n;
    // ---- fit the segment [a, b]
    std::size_t i = a;
    LeftBC left;
    if (seg_pin_start) {
      left.value = true;
      left.v = P[a];
    }
    if (seam_start) {
      left.deriv = true;
      left.d = d0;
    }
    while (i < b) {
      std::size_t be = i + 1;  // effective end: next forced break or segment end
      while (be < b && !is_break[be]) ++be;
      auto make = [&](std::size_t j) {
        const bool rp = (j == b) && seg_pin_end;
        // look-ahead: a quarter of the patch beyond its end, up to the next forced break
        const std::size_t jx = (!seg_interp && j < be) ? std::min(j + (j - i) / 4, be) : j;
        const bool at_end = rp && jx == j;
        return Problem{sig, P, virt, i, j, jx, left, at_end, at_end && seam_end, d0, seg_interp, opt};
      };
      std::size_t j;
      Trial trial;
      if (seg_interp) {
        const std::size_t m = static_cast<std::size_t>(opt.interp_points);
        j = std::min(i + m - 1, be);
        trial = fit_interp(make(j));
      } else {
        Trial full = fit_ls(make(be));
        if (full.ok) {
          j = be;
          trial = std::move(full);
        } else {
          // Success is not monotone in the patch size (small patches may have too few
          // points for a useful degree under the oversampling rule), so first shrink
          // geometrically until the tolerance is met, then bisect between that size and
          // the previous (failed) one. Patches are never shrunk below `min_pts` points:
          // if the tolerance is unreachable (e.g. below the parametrization noise floor)
          // the best-residual trial is kept instead of degenerating into 2-point patches.
          const std::size_t min_pts = static_cast<std::size_t>(2 * (opt.max_degree + 1));
          std::size_t hi = be - i;  // failed size
          std::size_t lo = 0;       // accepted size (0: none yet)
          Trial lo_trial;
          Trial fallback = std::move(full);
          std::size_t best_m = hi;
          std::vector<std::size_t> sizes;
          for (std::size_t m = hi / 2; m >= 3; m /= 2) sizes.push_back(m);
          if (min_pts < hi) sizes.push_back(min_pts);
          std::sort(sizes.begin(), sizes.end(), std::greater<>());  // keep `hi` decreasing
          sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
          for (const std::size_t m : sizes) {
            Trial t = fit_ls(make(i + m));
            if (t.ok) {
              lo = m;
              lo_trial = std::move(t);
              break;
            }
            hi = m;
            if (m >= min_pts && t.max_res < fallback.max_res) {
              fallback = std::move(t);
              best_m = m;
            }
          }
          if (lo == 0) {
            lo = best_m;
            lo_trial = std::move(fallback);
            hi = lo + 1;  // no refinement
          }
          while (hi - lo > 1) {
            const std::size_t mid = lo + (hi - lo) / 2;
            Trial t = fit_ls(make(i + mid));
            if (t.ok) {
              lo = mid;
              lo_trial = std::move(t);
            } else {
              hi = mid;
            }
          }
          lo += i;
          j = lo;
          trial = std::move(lo_trial);
          // Do not leave a short remainder: it would be fitted with both ends pinned and
          // little freedom. Shorten this patch so that at least min_pts points remain.
          if (j < be && be - j < min_pts && be >= i + min_pts + 3) {
            Trial t = fit_ls(make(be - min_pts));
            if (t.ok) {
              j = be - min_pts;
              trial = std::move(t);
            }
          }
        }
      }
      expects(!trial.c.empty() && std::isfinite(trial.max_res),
              "centerline fit failed (rank-deficient least-squares problem)");
      const Problem pr = make(j);
      patch_residual(pr, trial.c, static_cast<std::size_t>(trial.degree), &best);
      if (!seg_interp && !trial.ok) ++rep.patches_over_tol;

      Centerline::Patch p;
      p.sigma0 = sig[i];
      p.sigma1 = sig[j];
      p.degree = trial.degree;
      p.c = std::move(trial.c);
      const std::size_t nc = p.n_c();
      const real h = p.sigma1 - p.sigma0;
      for (std::size_t q = 0; q < 3; ++q) {
        const std::span<const real> cq(&p.c[q * nc], nc);
        auto d1 = detail::derivative_coeffs(cq);
        for (real& v : d1) v *= 2.0 / h;
        auto d2 = detail::derivative_coeffs(d1);
        for (real& v : d2) v *= 2.0 / h;
        p.d1.insert(p.d1.end(), d1.begin(), d1.end());
        p.d2.insert(p.d2.end(), d2.begin(), d2.end());
      }
      rep.max_degree_used = std::max(rep.max_degree_used, p.degree);
      // continuation data for the next patch of this segment
      left = LeftBC{};
      left.value = true;
      for (std::size_t q = 0; q < 3; ++q) {
        left.v[q] = clenshaw(&p.c[q * nc], nc, 1.0);
        left.d[q] = clenshaw(&p.d1[q * (nc - 1)], nc - 1, 1.0);
      }
      left.deriv = opt.c1;
      if (is_break[j] && !is_corner[j] && j < b) forced_patch.push_back(cl.patches_.size() + 1);
      cl.patches_.push_back(std::move(p));
      i = j;
    }
    // next segment starts at a corner: no tangent continuity there
    left = LeftBC{};
    a = b;
  }

  // ---- arc length
  real s = 0.0;
  cl.s_edge_.push_back(0.0);
  cl.sigma_edge_.push_back(0.0);
  bool conv = true;
  for (auto& p : cl.patches_) {
    real sr = 1.0;
    conv = build_arclength(p, sr) && conv;
    rep.min_speed_ratio = std::min(rep.min_speed_ratio, sr);
    p.s0 = s;
    s += clenshaw(p.sc.data(), p.sc.size(), 1.0);
    p.s1 = s;
    cl.s_edge_.push_back(s);
    cl.sigma_edge_.push_back(p.sigma1);
  }
  cl.length_ = s;
  for (std::size_t k : corner_patch) cl.corner_s_.push_back(cl.s_edge_[k]);
  for (std::size_t k : corner_patch) cl.forced_s_.push_back(cl.s_edge_[k]);
  for (std::size_t k : forced_patch) cl.forced_s_.push_back(cl.s_edge_[k]);
  std::sort(cl.forced_s_.begin(), cl.forced_s_.end());

  // ---- report
  rep.num_points = n0;
  rep.num_patches = cl.patches_.size();
  rep.arclength_converged = conv;
  real sum2 = 0.0;
  std::size_t nreal = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (virt[i]) continue;
    ++nreal;
    rep.max_residual = std::max(rep.max_residual, best[i]);
    sum2 += best[i] * best[i];
  }
  for (std::size_t i = 0; i < n; ++i)
    if (!virt[i] && i > 0 && i + 1 < n && is_corner[i]) {
      // map merged index back to the original point index
      std::size_t orig = 0;
      for (std::size_t r = 0; r < i; ++r) orig += virt[r] ? 0U : 1U;
      rep.corner_indices.push_back(orig);
    }
  rep.rms_residual = std::sqrt(sum2 / static_cast<real>(std::max<std::size_t>(nreal, 1)));
  rep.suspicious_corners = rep.corner_indices.size() > std::max<std::size_t>(3, n0 / 10);

  if (closed) {
    const Sample l = cl.sample_in_patch(cl.patches_.size() - 1, 1.0);
    const Sample r = cl.sample_in_patch(0, -1.0);
    rep.seam_tangent_jump = norm(sub(l.t, r.t));
    rep.seam_curvature_jump = std::abs(l.kappa - r.kappa);
  }

  // ---- curvature plausibility (see FitReport::curvature_misfit)
  {
    real kscale = 0.0;
    std::vector<real> kfit(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      if (virt[i]) continue;
      const std::size_t ip = cl.patch_of_sigma(sig[i]);
      const Centerline::Patch& pp = cl.patches_[ip];
      const real xi = std::clamp(2.0 * (sig[i] - pp.sigma0) / (pp.sigma1 - pp.sigma0) - 1.0, -1.0, 1.0);
      kfit[i] = cl.sample_in_patch(ip, xi).kappa;
      kscale = std::max(kscale, kfit[i]);
    }
    const real nu = std::max(rep.rms_residual, 1e-14 * pl.back());
    const real dreq = std::sqrt(3.0 * nu / (0.05 * std::max(kscale, 1e-300)));
    if (kscale > 1e-9 / pl.back() && dreq < 0.2 * pl.back()) {
      real mis = 0.0;
      bool any = false;
      for (std::size_t i = 1; i + 1 < n; ++i) {
        if (virt[i] || is_corner[i]) continue;
        std::size_t lo = i, hi = i;
        while (lo > 0 && pl[i] - pl[lo] < dreq) --lo;
        while (hi + 1 < n && pl[hi] - pl[i] < dreq) ++hi;
        if (pl[i] - pl[lo] < dreq || pl[hi] - pl[i] < dreq) continue;  // window outside the data
        bool clean = true;
        for (std::size_t r = lo; r <= hi && clean; ++r)
          if (is_break[r]) clean = false;
        if (!clean || is_break[i]) continue;
        const real km = menger_curvature(P[lo], P[i], P[hi]);
        mis = std::max(mis, std::abs(kfit[i] - km));
        any = true;
      }
      if (any) {
        rep.curvature_misfit = mis / kscale;
        rep.curvature_suspect = rep.curvature_misfit > 0.1;
      }
    }
  }
  return cl;
}

Centerline Centerline::fit(std::span<const Vec3> points, const FitOptions& opt) {
  return CenterlineBuilder::build(points, opt);
}

// ------------------------------------------------------------------ queries

std::size_t Centerline::patch_of_sigma(real sigma) const {
  const auto it = std::upper_bound(sigma_edge_.begin(), sigma_edge_.end(), sigma);
  const auto k = static_cast<std::size_t>(it - sigma_edge_.begin());
  return std::clamp<std::size_t>(k == 0 ? 0 : k - 1, 0, patches_.size() - 1);
}

std::size_t Centerline::patch_of_s(real s, Side side) const {
  std::size_t k;
  if (side == Side::right) {
    k = static_cast<std::size_t>(std::upper_bound(s_edge_.begin(), s_edge_.end(), s) -
                                 s_edge_.begin());
  } else {
    k = static_cast<std::size_t>(std::lower_bound(s_edge_.begin(), s_edge_.end(), s) -
                                 s_edge_.begin());
  }
  return std::clamp<std::size_t>(k == 0 ? 0 : k - 1, 0, patches_.size() - 1);
}

Vec3 Centerline::position_sigma(real sigma) const {
  const Patch& p = patches_[patch_of_sigma(sigma)];
  const real xi = std::clamp(2.0 * (sigma - p.sigma0) / (p.sigma1 - p.sigma0) - 1.0, -1.0, 1.0);
  const std::size_t nc = p.n_c();
  return {clenshaw(&p.c[0], nc, xi), clenshaw(&p.c[nc], nc, xi), clenshaw(&p.c[2 * nc], nc, xi)};
}

Vec3 Centerline::velocity_sigma(real sigma) const {
  const Patch& p = patches_[patch_of_sigma(sigma)];
  const real xi = std::clamp(2.0 * (sigma - p.sigma0) / (p.sigma1 - p.sigma0) - 1.0, -1.0, 1.0);
  const std::size_t n = p.n_c() - 1;
  return {clenshaw(&p.d1[0], n, xi), clenshaw(&p.d1[n], n, xi), clenshaw(&p.d1[2 * n], n, xi)};
}

Vec3 Centerline::acceleration_sigma(real sigma) const {
  const Patch& p = patches_[patch_of_sigma(sigma)];
  const real xi = std::clamp(2.0 * (sigma - p.sigma0) / (p.sigma1 - p.sigma0) - 1.0, -1.0, 1.0);
  const std::size_t n = p.n_c() >= 2 ? p.n_c() - 2 : 0;
  return {clenshaw(&p.d2[0], n, xi), clenshaw(&p.d2[n], n, xi), clenshaw(&p.d2[2 * n], n, xi)};
}

real Centerline::xi_of_s(const Patch& p, real s) const {
  const real total = p.s1 - p.s0;
  const real u = std::clamp(s - p.s0, 0.0, total);
  const real h = p.sigma1 - p.sigma0;
  const std::size_t n = p.n_c() - 1;
  real lo = -1.0, hi = 1.0;
  real xi = -1.0 + 2.0 * u / total;
  const real ftol = 4.0 * kEps * std::max(total, 1e-300);
  for (int it = 0; it < 100; ++it) {
    const real F = clenshaw(p.sc.data(), p.sc.size(), xi) - u;
    if (std::abs(F) <= ftol) break;
    if (F > 0.0) hi = xi; else lo = xi;
    real sp2 = 0.0;
    for (std::size_t q = 0; q < 3; ++q) {
      const real v = clenshaw(&p.d1[q * n], n, xi);
      sp2 += v * v;
    }
    const real dS = 0.5 * h * std::sqrt(sp2);
    real xn = dS > 0.0 ? xi - F / dS : 0.5 * (lo + hi);
    if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);  // safeguard: bisection step
    if (std::abs(xn - xi) <= 2.0 * kEps) {
      xi = xn;
      break;
    }
    xi = xn;
  }
  return xi;
}

Sample Centerline::sample_in_patch(std::size_t ip, real xi) const {
  const Patch& p = patches_[ip];
  const std::size_t nc = p.n_c();
  const std::size_t n1 = nc - 1;
  const std::size_t n2 = nc >= 2 ? nc - 2 : 0;
  Sample out;
  Vec3 v, a;
  for (std::size_t q = 0; q < 3; ++q) {
    // data() + offset, not &vec[offset]: d2 (and d1) are empty for a degree-0/1 patch, and
    // operator[] on an empty vector is undefined (found by the sanitizer leg).
    out.x[q] = clenshaw(p.c.data() + q * nc, nc, xi);
    v[q] = clenshaw(p.d1.data() + q * n1, n1, xi);
    a[q] = clenshaw(p.d2.data() + q * n2, n2, xi);
  }
  const real sp = norm(v);
  if (!(sp > 1e-300)) {  // stationary point of the parametrization: no tangent defined
    out.degenerate = true;
    return out;
  }
  for (std::size_t q = 0; q < 3; ++q) out.t[q] = v[q] / sp;
  const real k = norm(cross(v, a)) / (sp * sp * sp);
  out.kappa = std::isfinite(k) ? k : 0.0;
  return out;
}

Sample Centerline::sample(real s, Side side) const {
  expects(s >= -1e-9 * length_ && s <= length_ * (1.0 + 1e-9), "s outside [0, length]");
  const std::size_t ip = patch_of_s(s, side);
  const real xi = xi_of_s(patches_[ip], s);
  Sample out = sample_in_patch(ip, xi);
  out.s = std::clamp(s, 0.0, length_);
  return out;
}

real Centerline::s_of_sigma(real sigma) const {
  const std::size_t ip = patch_of_sigma(sigma);
  const Patch& p = patches_[ip];
  const real xi = std::clamp(2.0 * (sigma - p.sigma0) / (p.sigma1 - p.sigma0) - 1.0, -1.0, 1.0);
  return p.s0 + clenshaw(p.sc.data(), p.sc.size(), xi);
}

real Centerline::sigma_of_s(real s, Side side) const {
  const std::size_t ip = patch_of_s(s, side);
  const Patch& p = patches_[ip];
  return p.sigma0 + 0.5 * (xi_of_s(p, s) + 1.0) * (p.sigma1 - p.sigma0);
}

}  // namespace stdg::geom
