// Centerline fitting, arc length and queries (WP L0-B, issue #3).

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <string>

#include "stdg/geom/centerline.hpp"
#include "stdg/geom/detail.hpp"

namespace stdg::geom {

namespace {

using detail::clenshaw;

constexpr real kEps = std::numeric_limits<real>::epsilon();

struct LeftBC {
  bool value = false;
  Vec3 v{};
  bool deriv = false;
  Vec3 d{};  // dX/dsigma at the left end
};

struct Trial {
  std::vector<real> c;  // 3 * (degree+1), [comp][n]
  int degree = 0;
  real max_res = 0.0;
  bool ok = false;
};

/// T_0..T_d at xi.
void cheb_row(real xi, std::size_t d, real* row) {
  row[0] = 1.0;
  if (d >= 1) row[1] = xi;
  for (std::size_t n = 2; n <= d; ++n) row[n] = 2.0 * xi * row[n - 1] - row[n - 2];
}

struct Problem {
  const std::vector<real>& sig;
  const std::vector<Vec3>& P;
  std::size_t i, j;
  std::size_t jx;  ///< last data point used (>= j): look-ahead beyond the patch end
  LeftBC left;
  bool right_pin;
  const FitOptions& opt;
};

/// Max distance at the data points i..jx; `best` (if given) receives the per-point minimum
/// for the points the patch owns (i..j). The coefficients are in the variable of [i, j].
real patch_residual(const Problem& pr, const std::vector<real>& c, std::size_t d,
                    std::vector<real>* best = nullptr) {
  const real h = pr.sig[pr.j] - pr.sig[pr.i];
  real mx = 0.0;
  for (std::size_t r = pr.i; r <= pr.jx; ++r) {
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

/// Constrained LS fit of degree d on points i..j.
Trial fit_degree(const Problem& pr, std::size_t d, bool interpolate) {
  const std::size_t i = pr.i, j = pr.j, jx = pr.jx;
  // The fit lives on the extended interval [sig_i, sig_jx] (look-ahead data make the end
  // value and slope handed to the next patch interior-quality, which keeps C1 chains
  // stable); the result is re-expanded onto [sig_i, sig_j] afterwards.
  const real h = pr.sig[jx] - pr.sig[i];
  const std::size_t n = d + 1;
  std::vector<std::vector<real>> crow;  // constraint rows
  std::vector<Vec3> crhs;
  std::vector<std::vector<real>> arow;  // data rows
  std::vector<Vec3> arhs;
  std::vector<real> row(n);
  for (std::size_t r = i; r <= jx; ++r) {
    const real xi = 2.0 * (pr.sig[r] - pr.sig[i]) / h - 1.0;
    cheb_row(xi, d, row.data());
    const bool pinned = (r == i && pr.left.value) || (r == j && pr.right_pin);
    if (interpolate || pinned) {
      crow.push_back(row);
      crhs.push_back(r == i && pr.left.value ? pr.left.v : pr.P[r]);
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
  detail::Dense A(arow.size(), n), C(crow.size(), n);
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
  const auto sol = detail::constrained_lsq(A, C, b, e);
  Trial t;
  t.degree = static_cast<int>(d);
  t.c.resize(3 * n);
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
  const std::size_t k =
      std::size_t{pr.left.value} + std::size_t{pr.left.deriv} + std::size_t{pr.right_pin};
  std::size_t rows = pr.jx - pr.i + 1;
  if (pr.left.value) --rows;
  if (pr.right_pin) --rows;
  // n = d+1 coefficients, n-k free after the constraints. Overdetermination: the free
  // parameters may use at most rows/oversampling of the data rows, otherwise a high-degree
  // patch interpolates noisy/non-uniform points and oscillates between them. When even the
  // constraints cannot be met (too few points) the lowest admissible degree is used.
  const std::size_t dneed = std::max<std::size_t>(k, 2) - 1;
  const auto nfree_max = static_cast<std::size_t>(static_cast<real>(rows) / pr.opt.oversampling);
  const std::size_t dcap = k + nfree_max >= 1 ? k + nfree_max - 1 : 0;
  const std::size_t dmax = std::max(std::min(static_cast<std::size_t>(pr.opt.max_degree), dcap), dneed);
  const std::size_t dlo =
      std::min(std::max(static_cast<std::size_t>(pr.opt.min_degree), dneed), dmax);
  Trial last;
  for (std::size_t d = dlo; d <= dmax; ++d) {
    last = fit_degree(pr, d, false);
    last.ok = last.max_res <= pr.opt.tol;
    if (last.ok) return last;
  }
  return last;
}

/// Exact interpolation of all points of the patch (+ derivative continuity).
Trial fit_interp(const Problem& pr) {
  const std::size_t npts = pr.j - pr.i + 1;  // (jx == j in interpolation mode)
  const std::size_t k = npts + (pr.left.deriv ? 1 : 0);
  Trial t = fit_degree(pr, k - 1, true);
  t.ok = true;
  return t;
}

}  // namespace

struct CenterlineBuilder {
  static Centerline build(std::span<const Vec3> points, const FitOptions& opt);
};

namespace {

/// Arc-length series of one patch; returns false if the tail criterion was not met.
bool build_arclength(Centerline::Patch& p) {
  const real h = p.sigma1 - p.sigma0;
  const std::size_t nd = p.n_c() - 1;  // coefficients of d1 per component
  constexpr real tail_tol = 5e-15;
  std::vector<real> coef;
  bool converged = false;
  for (std::size_t N = 8; N <= 512; N *= 2) {
    const auto xi = detail::cgl_nodes(N);
    std::vector<real> f(N + 1);
    for (std::size_t k = 0; k <= N; ++k) {
      real s2 = 0.0;
      for (std::size_t q = 0; q < 3; ++q) {
        const real v = clenshaw(&p.d1[q * nd], nd, xi[k]);
        s2 += v * v;
      }
      f[k] = std::sqrt(s2);
    }
    coef = detail::values_to_coeffs(f);
    real amax = 0.0;
    for (real v : coef) amax = std::max(amax, std::abs(v));
    expects(amax > 0.0, "centerline patch has zero speed");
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

}  // namespace

Centerline CenterlineBuilder::build(std::span<const Vec3> points, const FitOptions& opt) {
  expects(points.size() >= 2, "centerline needs at least two points");
  expects(opt.max_degree >= 3 || opt.interpolate, "max_degree must be >= 3");
  expects(opt.min_degree >= 1, "min_degree must be >= 1");
  expects(opt.interp_points >= 2, "interp_points must be >= 2");
  const std::size_t n = points.size();
  std::vector<Vec3> P(points.begin(), points.end());
  std::vector<real> chord(n, 0.0);  // chord[i] = |P_i - P_{i-1}|
  for (std::size_t i = 1; i < n; ++i) {
    const Vec3 d{P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1], P[i][2] - P[i - 1][2]};
    chord[i] = norm(d);
    expects(chord[i] > 0.0, "consecutive centerline points must be distinct");
  }

  // corners
  std::vector<bool> is_break(n, false);  // forced patch breaks (corners and soft breaks)
  std::vector<bool> is_corner(n, false);
  is_corner.front() = is_corner.back() = true;
  for (std::size_t c : opt.corners) {
    expects(c > 0 && c + 1 < n, "explicit corner must be an interior point index");
    is_corner[c] = true;
  }
  for (std::size_t c : opt.breaks) {
    expects(c > 0 && c + 1 < n, "explicit break must be an interior point index");
    is_break[c] = true;
  }
  if (opt.corner_angle > 0.0) {
    for (std::size_t i = 1; i + 1 < n; ++i) {
      const Vec3 a{P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1], P[i][2] - P[i - 1][2]};
      const Vec3 b{P[i + 1][0] - P[i][0], P[i + 1][1] - P[i][1], P[i + 1][2] - P[i][2]};
      const real cs = std::clamp(dot(a, b) / (norm(a) * norm(b)), -1.0, 1.0);
      if (std::acos(cs) > opt.corner_angle) is_corner[i] = true;
    }
  }

  // Parameter: chord length, corrected to circular-arc length. For a chord c of a circle
  // of curvature k the arc is (2/k) asin(k c/2) = c (1 + (kc)^2/24 + ...). Plain chord
  // lengths differ from arc length by this term, which is not a smooth function of the
  // point positions when the spacing is non-uniform, and would limit the achievable fit
  // accuracy to about k^2 h^3/24. k is the Menger curvature of consecutive point triples
  // (averaged over the chord's end points; one-sided next to corners).
  std::vector<real> menger(n, -1.0);  // -1: undefined (ends, corners)
  if (opt.arc_correction) {
    for (std::size_t i = 1; i + 1 < n; ++i) {
      if (is_corner[i] || is_break[i]) continue;  // curvature may jump there
      const Vec3 u{P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1], P[i][2] - P[i - 1][2]};
      const Vec3 w{P[i + 1][0] - P[i][0], P[i + 1][1] - P[i][1], P[i + 1][2] - P[i][2]};
      const Vec3 cr{u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
      const real cc = norm({P[i + 1][0] - P[i - 1][0], P[i + 1][1] - P[i - 1][1],
                            P[i + 1][2] - P[i - 1][2]});
      menger[i] = 2.0 * norm(cr) / (chord[i] * chord[i + 1] * cc);
    }
  }
  std::vector<real> sig(n, 0.0);
  for (std::size_t i = 1; i < n; ++i) {
    real k = 0.0;
    const real k0 = menger[i - 1], k1 = menger[i];
    if (k0 >= 0.0 && k1 >= 0.0) k = 0.5 * (k0 + k1);
    else if (k0 >= 0.0) k = k0;
    else if (k1 >= 0.0) k = k1;
    // kc/2 is capped at 0.35 (correction <= 2%): for noisy points the Menger curvature is
    // dominated by noise (~ noise/h^2) and must not distort the parameter.
    const real x = std::min(0.5 * k * chord[i], 0.35);
    real arc = chord[i];
    if (x > 0.0) arc = chord[i] * std::asin(x) / x;
    sig[i] = sig[i - 1] + arc;
  }

  Centerline cl;
  std::vector<std::size_t> corner_patch;  // index of the patch starting at each corner
  std::vector<real> best(n, std::numeric_limits<real>::infinity());  // per-point residual
  std::size_t a = 0;
  while (a + 1 < n) {
    std::size_t b = a + 1;
    while (!is_corner[b]) ++b;
    if (a > 0) corner_patch.push_back(cl.patches_.size());
    // ---- fit the segment [a, b]
    std::size_t i = a;
    LeftBC left;
    if (a > 0 || opt.pin_endpoints) {
      left.value = true;
      left.v = P[a];
    }
    while (i < b) {
      std::size_t be = i + 1;  // effective end: next forced break or segment end
      while (be < b && !is_break[be]) ++be;
      auto make = [&](std::size_t j) {
        const bool rp = (j == b) && (b + 1 < n || opt.pin_endpoints);
        // look-ahead: a quarter of the patch beyond its end, up to the next forced break
        const std::size_t jx = (!opt.interpolate && j < be) ? std::min(j + (j - i) / 4, be) : j;
        return Problem{sig, P, i, j, jx, left, rp && jx == j, opt};
      };
      std::size_t j;
      Trial trial;
      if (opt.interpolate) {
        const std::size_t m = static_cast<std::size_t>(opt.interp_points);
        j = std::min(i + m - 1, be);
        // avoid a trailing patch holding a single extra point: merge it into this one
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
          std::size_t lo = 0;      // accepted size (0: none yet)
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
      const Problem pr = make(j);
      patch_residual(pr, trial.c, static_cast<std::size_t>(trial.degree), &best);
      if (!opt.interpolate && !trial.ok) ++cl.report_.patches_over_tol;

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
      // exact lengths of d1/d2 per component
      cl.report_.max_degree_used = std::max(cl.report_.max_degree_used, p.degree);
      // continuation data for the next patch of this segment
      left = LeftBC{};
      left.value = true;
      for (std::size_t q = 0; q < 3; ++q) {
        left.v[q] = clenshaw(&p.c[q * nc], nc, 1.0);
        left.d[q] = clenshaw(&p.d1[q * (nc - 1)], nc - 1, 1.0);
      }
      left.deriv = opt.c1;
      cl.patches_.push_back(std::move(p));
      i = j;
    }
    // next segment starts at a corner: no tangent continuity there
    left = LeftBC{};
    a = b;
  }

  // arc length
  real s = 0.0;
  cl.s_edge_.push_back(0.0);
  cl.sigma_edge_.push_back(0.0);
  bool conv = true;
  for (auto& p : cl.patches_) {
    conv = build_arclength(p) && conv;
    p.s0 = s;
    s += clenshaw(p.sc.data(), p.sc.size(), 1.0);
    p.s1 = s;
    cl.s_edge_.push_back(s);
    cl.sigma_edge_.push_back(p.sigma1);
  }
  cl.length_ = s;
  for (std::size_t k : corner_patch) cl.corner_s_.push_back(cl.s_edge_[k]);

  FitReport& r = cl.report_;
  r.num_points = n;
  r.num_patches = cl.patches_.size();
  r.arclength_converged = conv;
  real sum2 = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    r.max_residual = std::max(r.max_residual, best[i]);
    sum2 += best[i] * best[i];
    if (i > 0 && i + 1 < n && is_corner[i]) r.corner_indices.push_back(i);
  }
  r.rms_residual = std::sqrt(sum2 / static_cast<real>(n));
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
    out.x[q] = clenshaw(&p.c[q * nc], nc, xi);
    v[q] = clenshaw(&p.d1[q * n1], n1, xi);
    a[q] = clenshaw(&p.d2[q * n2], n2, xi);
  }
  const real sp = norm(v);
  for (std::size_t q = 0; q < 3; ++q) out.t[q] = v[q] / sp;
  const Vec3 cr{v[1] * a[2] - v[2] * a[1], v[2] * a[0] - v[0] * a[2], v[0] * a[1] - v[1] * a[0]};
  out.kappa = norm(cr) / (sp * sp * sp);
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
