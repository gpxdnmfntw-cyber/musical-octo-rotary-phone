#pragma once
// Troubled-cell indicators and the mean-preserving scaling limiter. Owner: WP L1-D.
// Design note: docs/theory/L1D-robustness.md (sections 3 and 4).
//
// None of the tests below contains a tuned constant (PLAN.md D16):
//   * positivity / admissible range: range certificates of stdg::cheb::RangeCertifier;
//   * relaxed discrete maximum principle: the certified range of the candidate against the
//     range of the slab-start data over the physical domain of dependence, widened by the
//     algebraic error of the slab solve (residual max-norm, which is in units of the
//     unknown) and the round-off estimate of the certificate;
//   * smoothness: Chebyshev coefficient decay against the rate n^-2 of a continuous
//     function with a derivative of bounded variation (decay_rough).
//
// Layout of tensor series: c[k * n0 + j], j = xi-degree (extent n0), k = tau-degree (n1).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

#include "stdg/cheb/bounds.hpp"
#include "stdg/core.hpp"

namespace stdg::dg {

/// Result of the coefficient-decay test.
struct DecayResult {
  bool rough = true;  ///< true: decay not faster than the C^0 rate (or not testable)
  real worst = std::numeric_limits<real>::infinity();  ///< max of fraction * n^4 (rough iff >= 1)
};

/// Chebyshev coefficient-decay test of a tensor series with extents (n0, n1) (n1 = 1: 1D).
///
/// If f is continuous on [-1,1] with a derivative of bounded variation V, its Chebyshev
/// coefficients satisfy |a_n| <= 2V / (pi n (n-1)) = O(n^-2); with a jump only O(n^-1)
/// (L.N. Trefethen, Approximation Theory and Approximation Practice, SIAM 2013, Thm 7.1).
/// The energy fraction of the degree-n modes of a direction, relative to all non-constant
/// modes up to n of that direction, is therefore compared with (n^-2)^2 = n^-4 for n = N
/// and n = N-1 (one parity class can vanish by symmetry). Directions of degree < 2 cannot
/// be tested; if no direction can, the element counts as rough. Variation at round-off
/// level (relative to the whole series) is not data and is ignored.
[[nodiscard]] inline DecayResult decay_rough(std::span<const real> c, std::size_t n0,
                                             std::size_t n1 = 1) {
  expects(c.size() == n0 * n1 && n0 >= 1 && n1 >= 1, "decay_rough: extents");
  real total = 0;
  for (const real v : c) total += v * v;
  const real eps8 = 8 * std::numeric_limits<real>::epsilon();
  const real floor = eps8 * eps8 * total;
  DecayResult r;
  real worst = 0;
  bool tested = false;
  for (int ax = 0; ax < 2; ++ax) {
    const std::size_t n = ax == 0 ? n0 : n1;  // extent of the tested direction
    if (n < 3) continue;                      // degree < 2
    auto energy = [&](std::size_t deg) {
      real s = 0;
      if (ax == 0)
        for (std::size_t k = 0; k < n1; ++k) s += c[k * n0 + deg] * c[k * n0 + deg];
      else
        for (std::size_t j = 0; j < n0; ++j) s += c[deg * n0 + j] * c[deg * n0 + j];
      return s;
    };
    for (const std::size_t deg : {n - 1, n - 2}) {
      if (deg < 2) continue;
      tested = true;
      real tot = 0;
      for (std::size_t m = 1; m <= deg; ++m) tot += energy(m);
      if (tot > floor) {
        const real d = static_cast<real>(deg);
        worst = std::max(worst, energy(deg) / tot * d * d * d * d);
      }
    }
  }
  if (!tested) return r;
  r.worst = worst;
  r.rough = !(worst < 1.0);
  return r;
}

/// Mean-preserving scaling of a 1D Chebyshev series into [lo, hi] (limiter of Zhang & Shu,
/// J. Comput. Phys. 229 (2010) 3091, with certified bounds instead of point values):
///   p <- mean + theta (p - mean),  theta = min(1, (mean-lo)/(mean-m), (hi-mean)/(M-mean)),
/// with m <= min p and M >= max p the rigorous enclosure ends from `cert`, so that the
/// result satisfies lo <= p <= hi on the whole interval, not only at sample points.
/// Requires lo <= mean <= hi (returns theta = 0, the constant mean, otherwise clipped).
/// Returns theta. The integral of p is unchanged to round-off.
inline real scale_to_range(std::span<real> c, real lo, real hi, cheb::RangeCertifier& cert) {
  expects(cert.extent0() == c.size() && cert.extent1() == 1, "scale_to_range: certifier extent");
  auto mean_of = [&] {
    real s = 0;
    for (std::size_t n = 0; n < c.size(); n += 2) {
      const real nr = static_cast<real>(n);
      s += c[n] / (1 - nr * nr);
    }
    return s;  // (1/2) int p
  };
  const real mean = mean_of();
  const real m = cert.min(c).lo;
  const real M = cert.max(c).hi;
  real theta = 1;
  if (m < lo) theta = std::min(theta, (mean - lo) / (mean - m));
  if (M > hi) theta = std::min(theta, (hi - mean) / (M - mean));
  theta = std::clamp(theta, real{0}, real{1});
  if (theta < 1) {
    for (real& v : c) v *= theta;
    c[0] += mean - mean_of();  // restore the mean exactly (the mean is not c[0])
  }
  return theta;
}

}  // namespace stdg::dg
