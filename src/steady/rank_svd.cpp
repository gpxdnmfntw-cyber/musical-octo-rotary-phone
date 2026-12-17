// Direct two-sided enclosure of sigma_min and sigma_max (WP-SS, SS-RANK, issue #189, ADR 0089).
// See include/stdg/steady/rank_svd.hpp. Standard algorithms (Golub-Kahan bidiagonalization,
// Sturm-count bisection), written from their definitions.
//
// ======================================================================================
// Error bound (D16: derived, not chosen)
// ======================================================================================
// Notation. u = eps/2 = 2^-53 (round to nearest), gamma_k = k u / (1 - k u) (k u < 1). A is the
// stored m x n matrix, m >= n (a wide matrix is transposed first: same singular values),
// ||.||_F the Frobenius norm. Summation of k terms in any order has relative error <= gamma_k
// for each term (Higham, Lemma 3.1/3.4). The code never uses fused or reassociated arithmetic
// that the bound does not cover (any summation order is covered; contraction only helps).
//
// Part 1. Householder bidiagonalization. B = Qt (A + E) P with Q, P exactly orthogonal (the
// products of the exact reflectors I - 2 v v^T / (v^T v) of the computed vectors v), B the
// computed bidiagonal, and  ||E||_F <= delta_red.
//
// One reflector of order p (vector x in R^p, alpha = x_0): the code computes
//   nrm = sqrt(alpha^2 + sum_{i>=1} x_i^2),  beta = -sign(alpha) nrm,  nu = alpha - beta,
//   tau = (beta - alpha) / beta,  v_0 = 1,  v_i = x_i / nu,
// (alpha and beta have opposite signs: no cancellation in nu). Rounding:
//   nrm = ||x|| (1 + eta),  |eta| <= gamma_p / 2 + u + O(u^2) <= gamma_{p+2};
//   v = vbar o (1 + th), tau = taubar (1 + th'),  |th|, |th'| <= gamma_2,
// with vbar, taubar the exact-arithmetic values for the computed beta. Exact algebra gives
//   taubar |vbar|^2 - 2 = beta (1 - (1+eta)^-2) / (alpha - beta),  |beta/(alpha-beta)| <= 1,
// so  | tau |v|^2 - 2 | <= 2 gamma_{p+2} + 14 u  (the 14 u from the gamma_2 factors, three of
// them, on the number 2). Let P = I - 2 v v^T/(v^T v) (exactly orthogonal).
//  (a) Applying the reflector to a vector y: the computed result differs from P y by at most
//        | tau |v|^2 - 2 | ||y||   (tau v v^T versus 2 v v^T/(v^T v), ||v v^T|| = |v|^2)
//        + tau |v|^2 gamma_p ||y||  (the dot product w = v^T y, error <= gamma_p |v| ||y||)
//        + about 5 u tau |v| |w| + u ||y||  (t = tau w, t v_i, y_i - t v_i: three roundings)
//      <= (2 gamma_{p+2} + 14 u + 2.01 gamma_p + 5 u ... ) ||y||  <= 4 gamma_{p+8} ||y||.
//  (b) The column that is not applied but set to (beta, 0, ..., 0): P x - beta e_1 has norm
//      beta |(1+eta)^-2 - 1| sqrt(1 + ||xi||^2/nu^2) (xi = x_{1:}, exact algebra, sqrt <= sqrt 2)
//      plus the differences P versus I - taubar vbar vbar^T (<= 2 gamma_{p+2} + 20 u):
//      <= 5 gamma_{p+2} + 25 u ||x||  <= 6 gamma_{p+8} ||x||.
// I take for every reflector  eps_p = 6 gamma_{p+8}  (a stated, honest, not tight, constant;
// the sharp first-order constant is about 3 p u). A reflector of order p = 1 is the identity
// (tau = 0, no error); a vector with xi = 0 is left alone (tau = 0, exact).
// A row reflector (right side) is the same computation on the transposed vector.
//
// Composition. The matrices A_k that the 2n-1 reflectors act on satisfy
// ||A_{k+1}||_F <= (1 + eps_k) ||A_k||_F (orthogonal invariance plus the error of step k), and
// step k adds an error F_k with ||F_k||_F <= eps_k ||A_k||_F (all columns it touches, plus the
// zeroed column). Back-transformation by exactly orthogonal factors keeps the norm, so
//   ||E||_F <= sum_k eps_k prod_{j<k} (1 + eps_j) = prod (1 + eps_k) - 1 <= S e^S,
// S = sum_k eps_k, as long as S <= 1/2 (checked; else no enclosure). With the Frobenius norm
// bound F of ||A||_F:
//   delta_red = S e^S F (1 + 16 u) + 1e-150.
// The last term covers an underflow of the sum of squares of a reflector (a vector with
// |x_i| < 1e-162 treated as zero). By Weyl's inequality for singular values
//   |sigma_i(A + E) - sigma_i(A)| <= ||E||_2 <= ||E||_F <= delta_red,
// and sigma_i(B) = sigma_i(A + E).
// Size: S = 6 u (about n^2 + 16 n) = 3.7e-9 at n = 2351. A D17-scaled matrix has unit absolute
// row sums, so ||A||_F <= sqrt(n) (T8 Prop. 4.1(a)) and delta_red <= 1.8e-7 in the worst case;
// the bound uses the measured F (1.25 for a dense random matrix of that size: delta_red =
// 4.6e-9, measured, SS-RANK benchmark). ADR 0089 §3.2 estimated 1e-8 to 1e-7 "from memory":
// the worst case 1.8e-7 is a factor 1.8 above the top of that range (the factor 6 of eps_p;
// the sharp first-order constant 3 p u would give 9e-8); the figure that matters, with the
// measured F, is one to two orders below the range. The order of magnitude and the
// n^2 growth of the ADR are confirmed; its range is a little low for the worst-case F.
//
// Part 2. Sturm counts on the Golub-Kahan tridiagonal T (size 2n, zero diagonal, off-diagonal
// b = (d_1, e_1, d_2, ..., d_n), eigenvalues +-sigma_i(B)). The recurrence for T - x I is
//   q_1 = -x,  q_i = -x - b_{i-1}^2 / q_{i-1};  #{q_i < 0} = #{eigenvalues < x}.
// The code uses bb_i = fl(b_i^2) once, and replaces q = 0 by -pivmin with
// pivmin = safmin max(1, max bb) (safmin the smallest normal number), as LAPACK xSTEBZ.
// With q_i computed as q^_i = (-x - bb (1+e2) / q^_{i-1}) (1+e3), bb = b^2 (1+e1), |e| <= u,
// the signs of q^_i are those of the exact recurrence for T~ with
//   b~_i^2 = b_i^2 (1+e1)(1+e2)/(1+e3_{i}),   |b~_i - b_i| <= 2 u |b_i|
// (the factor (1+e3) of the previous q is absorbed into the next b~). A zero replaced by
// -pivmin is a diagonal perturbation of at most pivmin (a tiny non-zero pivot needs no
// replacement: the argument above holds for every non-zero q, however small, and a division
// that overflows gives an infinity of the right sign); an underflowing bb is an absolute
// perturbation of b of at most sqrt(denorm_min). So the computed count at x is the exact
// count of T~_x with ||T~_x - T||_2 <= xi,
//   xi = 4 u (1 + 4u) max|b_i| + 4 sqrt(denorm_min) + pivmin       (tridiagonal with zero
//   diagonal has ||.||_2 <= 2 max|entry|); hence  #{lambda_i(T) < x - xi} <= count(x) <=
//   #{lambda_i(T) < x + xi}  (Weyl). Bisection keeps lo with "not (count >= target)" and hi
// with "count >= target" and stops when lo, hi are neighbouring floating-point numbers
// (number of halvings bounded by the exponent range, no tolerance); then
//   sigma in [lo - xi, hi + xi]  and the midpoint has error <= (hi - lo)/2 + xi.
// The start hi is M (1 + 8u), M = max over rows and columns of the absolute sums of B, which
// bounds ||B||_2 (sqrt(||B||_1 ||B||_inf) <= M). For D17-scaled matrices xi is about 4 u sigma_max.
//
// Total: delta = delta_red + delta_bisection (both values, one number). The enclosure is of the
// matrix as stored; the rounding of the D17 scaling that produced it (a_ij = fl(J_ij fl(U_j/T_i)),
// at most 3u relative per entry, 3u ||A||_F in norm) is added by the caller (rank_check).
//
// Part 3. delta of one-sided Jacobi (jacobi_delta). Every rotation is applied to two columns
// with computed c, s (c^2 + s^2 = 1 + O(u)): the result differs from the exact orthogonal
// rotation of the two columns by at most 16 u ||pair||_F (c, s: about 4 sqrt2 u; products and
// the difference: about 3 sqrt2 u; the angle itself is irrelevant to the backward error).
// Over R = s n (n-1)/2 rotations (s sweeps), Cauchy-Schwarz and Sum_r ||pair_r||^2 <=
// s (n-1) ||C||_F^2, ||C||_F <= 2 F (validity, checked), give
//   ||E||_F <= 32 u s (n-1) sqrt(n/2) F.
// At the stop the columns satisfy |c_i . c_j| <= (eps sqrt(m) + 2 gamma_{m+2}) ||c_i|| ||c_j|| (the
// criterion on the computed dot products, threshold eps sqrt(m) as D90 / ADR 0090), so C^T C = D (I + G) D with |G_ij| <= eps sqrt(m) +
// 2 gamma_{m+2} and, by Ostrowski, sigma_i(C) = ||c_(i)|| sqrt(theta_i), |theta_i - 1| <=
// (n-1)(eps sqrt(m) + 2 gamma_{m+2}) (the sharp value is half of it); the column norms have relative error <= gamma_{m+2}. With
// sigma_max(C) <= 2 sigma~_max (validity):
//   delta_J = 32 u s (n-1) sqrt(n/2) F + 2 sigma~_max ((n-1)(eps sqrt(m) + 2 gamma_{m+2}) + gamma_{m+2}).
// ======================================================================================

#include "stdg/steady/rank_svd.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>

namespace stdg::steady {
namespace {

using sz = std::size_t;
constexpr real eps = std::numeric_limits<real>::epsilon();
constexpr real u = eps / 2;
constexpr real inf = std::numeric_limits<real>::infinity();

constexpr real gam(real k) noexcept {
  return k * u < 1 ? k * u / (1 - k * u) : inf;
}

/// eps_p of the derivation: bound of one reflector of order p.
constexpr real reflector_bound(real p) noexcept { return p > 1 ? 6 * gam(p + 8) : 0; }

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/// sum of x[i] y[i], four independent partial sums (any order is covered by gamma_k).
real dot(const real* x, const real* y, sz k) noexcept {
  real s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  sz i = 0;
  for (; i + 4 <= k; i += 4) {
    s0 += x[i] * y[i];
    s1 += x[i + 1] * y[i + 1];
    s2 += x[i + 2] * y[i + 2];
    s3 += x[i + 3] * y[i + 3];
  }
  for (; i < k; ++i) s0 += x[i] * y[i];
  return (s0 + s1) + (s2 + s3);
}

struct Reflector {
  real beta = 0, tau = 0;
};

/// Householder reflector of x (order p): on return x[1..p-1] = v_1.., v_0 = 1 implicit,
/// H x = beta e_1, H = I - tau v v^T. tau = 0 (H = I) if p = 1 or x[1..] is zero.
Reflector make_reflector(real* x, sz p) noexcept {
  if (p <= 1) return {x[0], 0};
  const real s = dot(x + 1, x + 1, p - 1);
  if (s == 0) return {x[0], 0};
  const real alpha = x[0];
  const real nrm = std::sqrt(alpha * alpha + s);
  const real beta = alpha >= 0 ? -nrm : nrm;
  const real nu = alpha - beta;
  for (sz i = 1; i < p; ++i) x[i] /= nu;
  return {beta, (beta - alpha) / beta};
}

}  // namespace

const char* to_string(RankOutcome o) noexcept {
  switch (o) {
    case RankOutcome::regular: return "regular";
    case RankOutcome::deficient: return "deficient";
    case RankOutcome::not_evaluated: return "not evaluated";
  }
  return "?";
}

RankOutcome classify_rank(real sigma_min, real sigma_max, real delta, real gamma_n, bool pivot_failure) noexcept {
  if (pivot_failure) return RankOutcome::deficient;
  if (!std::isfinite(sigma_min) || !std::isfinite(sigma_max)) return RankOutcome::not_evaluated;
  if (!(sigma_min > gamma_n * sigma_max)) return RankOutcome::deficient;
  if (std::isfinite(delta) && sigma_min - delta > gamma_n * (sigma_max + delta)) return RankOutcome::regular;
  return RankOutcome::not_evaluated;
}

real frobenius_upper_bound(std::span<const real> a) noexcept {
  real s = 0;
  for (const real x : a) s += x * x;
  return std::sqrt(s) * (1 + gam(static_cast<real>(a.size()) + 2));
}

real jacobi_delta(index_t rows, index_t cols, int sweeps, real frobenius, real sigma_max) noexcept {
  const real m = static_cast<real>(rows), n = static_cast<real>(cols), s = static_cast<real>(sweeps);
  const real rot = 32 * u * s * (n - 1) * std::sqrt(n / 2) * frobenius;
  if (!(rot <= frobenius) || !std::isfinite(rot)) return inf;  // validity: ||C||_F <= 2 F
  const real stop = (n - 1) * (eps * std::sqrt(m) + 2 * gam(m + 2)) + gam(m + 2);
  if (!(stop <= 0.25)) return inf;
  return rot + 2 * sigma_max * stop;
}

BidiagonalExtremes bidiagonal_extremes(std::span<const real> d, std::span<const real> e) {
  const sz n = d.size();
  expects(n >= 1 && e.size() == n - 1, "bidiagonal_extremes: sizes");
  BidiagonalExtremes r;
  const sz len = 2 * n - 1;
  std::vector<real> bb(len);
  real maxb = 0;
  for (sz i = 0; i < n; ++i) {
    if (!std::isfinite(d[i]) || std::abs(d[i]) > 1e150) return r;
    bb[2 * i] = d[i] * d[i];
    maxb = std::max(maxb, std::abs(d[i]));
    if (i + 1 < n) {
      if (!std::isfinite(e[i]) || std::abs(e[i]) > 1e150) return r;
      bb[2 * i + 1] = e[i] * e[i];
      maxb = std::max(maxb, std::abs(e[i]));
    }
  }
  real bbmax = 1;
  for (const real x : bb) bbmax = std::max(bbmax, x);
  const real pivmin = std::numeric_limits<real>::min() * bbmax;
  // hi0 >= ||B||_2: max over columns |d_j| + |e_{j-1}| and rows |d_i| + |e_i|.
  real M = 0;
  for (sz i = 0; i < n; ++i) {
    const real row = std::abs(d[i]) + (i + 1 < n ? std::abs(e[i]) : 0);
    const real col = std::abs(d[i]) + (i > 0 ? std::abs(e[i - 1]) : 0);
    M = std::max({M, row, col});
  }
  const real hi0 = M * (1 + 8 * u);
  const real xi = 4 * u * (1 + 4 * u) * maxb + 4 * std::sqrt(std::numeric_limits<real>::denorm_min()) + pivmin;

  // Number of eigenvalues of T below x.
  auto count = [&](real x) {
    long c = 0;
    real q = -x;
    if (q < 0) ++c;
    for (sz i = 0; i < len; ++i) {
      if (q == 0) q = -pivmin;
      q = -x - bb[i] / q;
      if (q == 0) q = -pivmin;  // so that the next division is defined; a replaced zero
      if (q < 0) ++c;
    }
    return c;
  };
  const long nl = static_cast<long>(n);
  auto bisect = [&](long target, long& halvings, real& err) {
    real lo = 0, hi = hi0;
    long h = 0;
    for (;;) {
      const real mid = lo + (hi - lo) / 2;
      if (!(mid > lo && mid < hi)) break;
      if (count(mid) >= target) hi = mid; else lo = mid;
      ++h;
    }
    halvings = h;
    err = (hi - lo) / 2 + xi;
    return lo + (hi - lo) / 2;
  };
  real e1 = 0, e2 = 0;
  r.sigma_min = bisect(nl + 1, r.halvings_min, e1);
  r.sigma_max = bisect(2 * nl, r.halvings_max, e2);
  r.abs_error = std::max(e1, e2);
  r.ok = true;
  return r;
}

SvdEnclosure svd_enclosure(std::span<const real> a, index_t rows, index_t cols) {
  expects(rows >= 1 && cols >= 1, "svd_enclosure: empty matrix");
  const sz m0 = static_cast<sz>(rows), n0 = static_cast<sz>(cols);
  expects(a.size() == m0 * n0, "svd_enclosure: size");
  SvdEnclosure R;
  const bool wide = m0 < n0;
  const sz M = std::max(m0, n0), N = std::min(m0, n0);
  // Column-major M x N copy of A (or of A^T, which is the row-major copy as it stands).
  std::vector<real> cm(M * N);
  real amax = 0;
  for (const real x : a) {
    if (!std::isfinite(x)) return R;
    amax = std::max(amax, std::abs(x));
  }
  if (amax > 1e150) return R;
  if (wide) {
    std::copy(a.begin(), a.end(), cm.begin());
  } else {
    for (sz i = 0; i < M; ++i)
      for (sz j = 0; j < N; ++j) cm[j * M + i] = a[i * N + j];
  }
  R.frobenius = frobenius_upper_bound(a);
  real S = 0;
  for (sz k = 0; k < N; ++k) {
    S += reflector_bound(static_cast<real>(M - k));
    if (k + 1 < N) S += reflector_bound(static_cast<real>(N - 1 - k));
  }
  R.reflector_sum = S;
  if (!(S <= 0.5)) return R;
  R.delta_reduction = S * std::exp(S) * R.frobenius * (1 + 16 * u) + 1e-150;

  const auto t0 = std::chrono::steady_clock::now();
  R.d.assign(N, 0);
  R.e.assign(N - 1, 0);
  std::vector<real> row(N), w(M);
  for (sz k = 0; k < N; ++k) {
    // Left reflector on rows k..M-1 of column k.
    real* x = &cm[k * M + k];
    const sz p = M - k;
    const Reflector H = make_reflector(x, p);
    R.d[k] = H.beta;
    if (H.tau != 0) {
      for (sz j = k + 1; j < N; ++j) {
        real* c = &cm[j * M + k];
        const real t = H.tau * (c[0] + dot(x + 1, c + 1, p - 1));
        c[0] -= t;
        for (sz i = 1; i < p; ++i) c[i] -= t * x[i];
      }
    }
    if (k + 1 >= N) break;
    // Right reflector on columns k+1..N-1 of row k.
    const sz q = N - k - 1;
    for (sz c = 0; c < q; ++c) row[c] = cm[(k + 1 + c) * M + k];
    const Reflector G = make_reflector(row.data(), q);
    R.e[k] = G.beta;
    if (G.tau != 0 && M > k + 1) {
      const sz l = M - k - 1;
      const real* c0 = &cm[(k + 1) * M + k + 1];
      std::copy(c0, c0 + l, w.begin());
      for (sz c = 1; c < q; ++c) {
        const real* col = &cm[(k + 1 + c) * M + k + 1];
        const real v = row[c];
        for (sz i = 0; i < l; ++i) w[i] += v * col[i];
      }
      for (sz c = 0; c < q; ++c) {
        real* col = &cm[(k + 1 + c) * M + k + 1];
        const real tv = c == 0 ? G.tau : G.tau * row[c];
        for (sz i = 0; i < l; ++i) col[i] -= tv * w[i];
      }
    }
  }
  R.seconds_reduction = seconds_since(t0);

  const auto t1 = std::chrono::steady_clock::now();
  const BidiagonalExtremes bx = bidiagonal_extremes(R.d, R.e);
  R.seconds_bisection = seconds_since(t1);
  if (!bx.ok) return R;
  R.sigma_min = bx.sigma_min;
  R.sigma_max = bx.sigma_max;
  R.halvings_min = bx.halvings_min;
  R.halvings_max = bx.halvings_max;
  R.delta_bisection = bx.abs_error;
  R.delta = R.delta_reduction + R.delta_bisection;
  R.ok = std::isfinite(R.delta);
  return R;
}

}  // namespace stdg::steady
