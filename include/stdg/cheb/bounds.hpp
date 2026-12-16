#pragma once
// Range certificates for Chebyshev series on [-1,1] and [-1,1]^2. Owner: WP L1-D.
//
// For p = sum_{k,j} c[k][j] T_j(xi) T_k(tau) and any box B, |T_n| <= 1 on the reference
// interval gives the enclosure (exact in real arithmetic)
//     c00 - S <= p <= c00 + S   on [-1,1]^2,   S = sum_{(k,j) != (0,0)} |c[k][j]|,
// which is attained for series of degree 1 in each variable without a mixed term. Applied
// to the Chebyshev coefficients of p restricted to a sub-box (the restriction of a
// polynomial is a polynomial, so the re-expansion is exact in real arithmetic), it
// converges quadratically in the box size. RangeCertifier bisects adaptively (depth first,
// allocation-free after construction) and either
//   * certifies  min p > threshold  (every leaf has lower bound > threshold),
//   * refutes it (a sampled value <= threshold is found: corners and centre of a box), or
//   * encloses the minimum, lo <= min p <= hi, with hi an attained value.
// Cost of a certificate: O(1) boxes when the margin min p - threshold is comparable with the
// variation of p; O(log(variation/margin)) levels for an isolated minimiser; if p comes
// within a margin of the threshold along a curve (2D), O(sqrt(variation/margin)) boxes.
// The data stay Chebyshev throughout (D15): a box is represented by the Chebyshev
// coefficients of the restriction, obtained with the half-interval restriction matrices
// (values at the CGL nodes of the half interval, then the DCT-I).
//
// Floating point: the bounds are computed in double precision without directed rounding,
// and the restriction matrices are themselves rounded. Every lower bound is reduced by the
// first-order round-off estimate
//     rnd = 8 eps (depth + 1) n0 n1 sum |c_root|
// (each restriction is a matrix product with entries of size O(1)). This is an estimate,
// not interval arithmetic: "certified" below means certified up to this estimate.
//
// Resource limits (PLAN.md D25, ADR 0025 decision 3): `max_depth` = 48 and `max_boxes` =
// 4096. They are resource limits with a safe resolution, not path parameters in the sense
// of D24 section 2: an undecided certificate can change the flag pattern and with it the
// discrete problem, but it can never let an inadmissible state be accepted. A box that is
// not decided when either limit is reached ends the search with `undecided` (enclosure:
// `resolved = false`, lo stays a lower bound). Callers must count `undecided` separately
// from `refuted` and resolve it to the safe side; dg::SubcellScalarSlab switches such an
// element to the subcell fallback, where admissibility is checked exactly at every subcell
// value, and reports the count. The three conditions of D24 section 2 apply (listed with
// their values, every use reported, no test asserts a tuned value), and two more:
//   * a gate that measures an order or an identity reports the number of undecided
//     certificates, and its evidence is valid only if that number is zero;
//   * a test that exercises the cap sets `max_boxes` explicitly and does not rely on the
//     default.
// A cap derived from the rounding level bounds nothing useful: by Prop. 3.2 of the note a
// minimum attained along a curve within a margin of the order of rnd needs
// O(sqrt(variation / rnd)) ~ 1e7 boxes (note section 3).
//
// Layout: c[k * n0 + j], j = xi-degree (fastest, extent n0), k = tau-degree (extent n1),
// as for the space-time element arrays of stdg::dg. n1 = 1 gives the 1D case.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

#include "stdg/cheb/runtime.hpp"
#include "stdg/core.hpp"

namespace stdg::cheb {

enum class Certificate {
  certified,  ///< min over the box is > threshold (up to the round-off estimate)
  refuted,    ///< a point with value <= threshold was found (non-finite data: refuted)
  undecided,  ///< max_depth or max_boxes reached before a decision
};

/// Enclosure lo <= min p <= hi of the minimum of a series (hi is an attained value).
struct MinEnclosure {
  real lo = 0;
  real hi = 0;
  long boxes = 0;        ///< boxes visited
  bool resolved = true;  ///< false if the depth limit was hit before hi - lo <= round-off
};

/// Chebyshev coefficients on [-1,1] -> Chebyshev coefficients of the restriction to the
/// lower half [-1,0] (upper = false) or the upper half [0,1] (upper = true), in the local
/// variable of the half interval. Row-major n x n, n = degree + 1.
inline std::vector<real> half_restriction_matrix(std::size_t n, bool upper) {
  expects(n >= 1, "half_restriction_matrix: n >= 1");
  std::vector<real> R(n * n, 0.0);
  if (n == 1) {
    R[0] = 1;
    return R;
  }
  const std::size_t N = n - 1;
  std::vector<real> x(n), v(n), c(n), e(n);
  cgl_nodes(N, x);
  for (std::size_t j = 0; j < n; ++j) {
    std::fill(e.begin(), e.end(), 0.0);
    e[j] = 1;
    for (std::size_t k = 0; k < n; ++k) v[k] = eval(e, 0.5 * (x[k] + (upper ? 1.0 : -1.0)));
    values_to_coeffs(v, c);
    for (std::size_t i = 0; i < n; ++i) R[i * n + j] = c[i];
  }
  return R;
}

/// Adaptive range certificates for tensor Chebyshev series with extents (n0, n1).
/// Not thread-safe (owns the bisection workspace); construct one per thread.
class RangeCertifier {
public:
  static constexpr int max_depth = 48;
  /// Cost cap (resource limit with a safe resolution, D25 / ADR 0025; not a path
  /// parameter): after this many boxes no box is split any more, so a certificate that was
  /// not reached reads `undecided` and an enclosure is returned unresolved (lo stays a lower
  /// bound). Callers count `undecided` separately and resolve it to the safe side. A test
  /// that exercises the cap sets it explicitly.
  long max_boxes = 4096;

  RangeCertifier(std::size_t n0, std::size_t n1 = 1)
      : n0_(n0), n1_(n1), nn_(n0 * n1), dim_((n0 > 1 ? 1 : 0) + (n1 > 1 ? 1 : 0)) {
    expects(n0 >= 1 && n1 >= 1, "RangeCertifier: extents >= 1");
    L0_ = half_restriction_matrix(n0, false);
    U0_ = half_restriction_matrix(n0, true);
    L1_ = half_restriction_matrix(n1, false);
    U1_ = half_restriction_matrix(n1, true);
    const std::size_t children = std::size_t{1} << dim_;
    const std::size_t cap = (children - 1) * static_cast<std::size_t>(max_depth) + children + 1;
    stack_.resize(cap * nn_);
    depth_.resize(cap);
    box_.resize(nn_);
    tmp_.resize(nn_);
    mid0_.resize(n0);
    mid1_.resize(n1);
    for (std::size_t j = 0; j < n0; ++j) mid0_[j] = mid_value(j);
    for (std::size_t k = 0; k < n1; ++k) mid1_[k] = mid_value(k);
  }

  [[nodiscard]] std::size_t extent0() const noexcept { return n0_; }
  [[nodiscard]] std::size_t extent1() const noexcept { return n1_; }

  /// Unrefined bound c00 - sum |rest| <= p (and p <= c00 + sum |rest|): one pass, no bisection.
  [[nodiscard]] static real l1_lower(std::span<const real> c) noexcept {
    real s = 0;
    for (std::size_t i = 1; i < c.size(); ++i) s += std::abs(c[i]);
    return c[0] - s;
  }

  /// Is min p > threshold?  (max p < threshold: call with the negated series, see below.)
  [[nodiscard]] Certificate certify_above(std::span<const real> c, real threshold) {
    return run(c, 1.0, threshold, true).cert;
  }
  /// Is max p < threshold?
  [[nodiscard]] Certificate certify_below(std::span<const real> c, real threshold) {
    return run(c, -1.0, -threshold, true).cert;
  }
  /// Enclosure of min p, refined until hi - lo <= tol + round-off estimate (tol = 0: to
  /// round-off). The width decreases by a factor 4 per bisection level, so the cost is
  /// O(log(1/tol)) levels with O(1) boxes each for an isolated minimiser; a minimum attained
  /// along a curve in 2D costs O(1/sqrt(tol)) boxes (bounded by max_boxes).
  [[nodiscard]] MinEnclosure min(std::span<const real> c, real tol = 0) {
    return run(c, 1.0, 0.0, false, tol).enc;
  }
  /// Enclosure of max p: lo <= max p <= hi with lo an attained value.
  [[nodiscard]] MinEnclosure max(std::span<const real> c, real tol = 0) {
    MinEnclosure e = run(c, -1.0, 0.0, false, tol).enc;
    const real lo = -e.hi, hi = -e.lo;
    e.lo = lo;
    e.hi = hi;
    return e;
  }

private:
  struct Result {
    Certificate cert = Certificate::undecided;
    MinEnclosure enc;
  };

  [[nodiscard]] static real mid_value(std::size_t n) noexcept {  // T_n(0)
    switch (n % 4) {
      case 0: return 1;
      case 2: return -1;
      default: return 0;
    }
  }

  /// out = A (along xi) applied to in.
  void apply0(const std::vector<real>& A, const real* in, real* out) const noexcept {
    for (std::size_t k = 0; k < n1_; ++k)
      for (std::size_t i = 0; i < n0_; ++i) {
        real s = 0;
        for (std::size_t j = 0; j < n0_; ++j) s += A[i * n0_ + j] * in[k * n0_ + j];
        out[k * n0_ + i] = s;
      }
  }
  /// out = A (along tau) applied to in.
  void apply1(const std::vector<real>& A, const real* in, real* out) const noexcept {
    for (std::size_t i = 0; i < n1_; ++i)
      for (std::size_t j = 0; j < n0_; ++j) {
        real s = 0;
        for (std::size_t k = 0; k < n1_; ++k) s += A[i * n1_ + k] * in[k * n0_ + j];
        out[i * n0_ + j] = s;
      }
  }

  /// Minimum of the corner and centre values of the box with coefficients b.
  [[nodiscard]] real sample_min(const real* b) const noexcept {
    real pp = 0, pm = 0, mp = 0, mm = 0, cc = 0;
    for (std::size_t k = 0; k < n1_; ++k) {
      real rp = 0, rm = 0, rc = 0;  // xi = +1, -1, 0
      for (std::size_t j = 0; j < n0_; ++j) {
        const real v = b[k * n0_ + j];
        rp += v;
        rm += (j % 2 == 1) ? -v : v;
        rc += mid0_[j] * v;
      }
      const real sk = (k % 2 == 1) ? -1.0 : 1.0;
      pp += rp;
      mp += rm;
      pm += sk * rp;
      mm += sk * rm;
      cc += mid1_[k] * rc;
    }
    return std::min({pp, pm, mp, mm, cc});
  }

  Result run(std::span<const real> c, real sign, real threshold, bool decide, real tol = 0) {
    expects(c.size() == nn_, "RangeCertifier: series size");
    real asum = 0;
    for (std::size_t i = 0; i < nn_; ++i) {
      stack_[i] = sign * c[i];
      asum += std::abs(c[i]);
    }
    if (!std::isfinite(asum)) {  // non-finite data: nothing can be certified
      Result bad;
      bad.cert = Certificate::refuted;
      bad.enc.lo = bad.enc.hi = -std::numeric_limits<real>::infinity();
      bad.enc.resolved = false;
      return bad;
    }
    const real unit = 8 * std::numeric_limits<real>::epsilon() * static_cast<real>(nn_) * asum;
    depth_[0] = 0;
    std::size_t top = 1;
    Result r;
    real hi = std::numeric_limits<real>::infinity();
    real lo = std::numeric_limits<real>::infinity();
    while (top > 0) {
      --top;
      const int d = depth_[top];
      std::copy_n(stack_.begin() + static_cast<std::ptrdiff_t>(top * nn_), nn_, box_.begin());
      ++r.enc.boxes;
      const real rnd = unit * static_cast<real>(d + 1);
      hi = std::min(hi, sample_min(box_.data()));
      const real lb = l1_lower(box_) - rnd;
      if (decide && hi <= threshold) {
        r.cert = Certificate::refuted;
        r.enc.lo = std::min(lo, lb);
        r.enc.hi = hi;
        return r;
      }
      bool accept = decide ? lb > threshold : lb >= hi - 2 * rnd - tol;
      if (!accept && (d >= max_depth || dim_ == 0 || r.enc.boxes >= max_boxes)) {
        accept = true;
        r.enc.resolved = false;
      }
      if (accept) {
        lo = std::min(lo, lb);
        continue;
      }
      // bisect in every non-trivial direction
      const real* src = box_.data();
      auto push = [&](const real* b) {
        std::copy_n(b, nn_, stack_.begin() + static_cast<std::ptrdiff_t>(top * nn_));
        depth_[top] = d + 1;
        ++top;
      };
      if (n0_ > 1 && n1_ > 1) {
        for (const auto* A1 : {&L1_, &U1_}) {
          apply1(*A1, src, tmp_.data());
          real* dst = stack_.data() + top * nn_;
          apply0(L0_, tmp_.data(), dst);
          depth_[top++] = d + 1;
          dst = stack_.data() + top * nn_;
          apply0(U0_, tmp_.data(), dst);
          depth_[top++] = d + 1;
        }
      } else if (n0_ > 1) {
        apply0(L0_, src, tmp_.data());
        push(tmp_.data());
        apply0(U0_, src, tmp_.data());
        push(tmp_.data());
      } else {
        apply1(L1_, src, tmp_.data());
        push(tmp_.data());
        apply1(U1_, src, tmp_.data());
        push(tmp_.data());
      }
    }
    r.enc.lo = std::min(lo, hi);
    r.enc.hi = hi;
    if (decide) r.cert = r.enc.resolved ? Certificate::certified : Certificate::undecided;
    return r;
  }

  std::size_t n0_, n1_, nn_;
  int dim_;
  std::vector<real> L0_, U0_, L1_, U1_;
  std::vector<real> stack_, box_, tmp_, mid0_, mid1_;
  std::vector<int> depth_;
};

}  // namespace stdg::cheb
