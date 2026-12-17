#pragma once
// Admissibility indicators and the mean-preserving scaling limiter. Owner: WP L1-D.
// Design note: docs/theory/L1D-robustness.md (sections 3 and 4).
//
// Detection (PLAN.md D16, D19; note section 4): an element is troubled only on an exact
// condition, the failure of the admissibility certificate of stdg::cheb::RangeCertifier
// (refuted: an attained inadmissible point; undecided: the certificate's cost cap was hit,
// counted separately and resolved to the safe side). The discrete maximum principle is a
// reported indicator. There is no coefficient-decay (roughness) trigger: no criterion with
// a derived constant exists for a single polynomial (note section 4.3).
//
// Layout of tensor series: c[k * n0 + j], j = xi-degree (extent n0), k = tau-degree (n1).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>

#include "stdg/cheb/bounds.hpp"
#include "stdg/core.hpp"

namespace stdg::dg {

/// Outcome of scale_to_range.
enum class ScaleStatus {
  unchanged,     ///< the enclosure is inside [lo, hi]: series untouched
  scaled,        ///< scaled towards its mean; the result is inside [lo, hi]
  mean_outside,  ///< mean not in [lo, hi]: no admissible scaling exists; series untouched
                 ///< (the caller must use another remedy)
  nonfinite,     ///< a coefficient is not finite; series untouched
};

struct ScaleResult {
  ScaleStatus status = ScaleStatus::unchanged;
  real theta = 1;  ///< scaling factor applied (1 if unchanged or mean_outside)
};

/// Mean-preserving scaling of a 1D Chebyshev series into [lo, hi] (limiter of Zhang & Shu,
/// J. Comput. Phys. 229 (2010) 3091, with enclosure ends instead of point values):
///   p <- mean + theta (p - mean),  theta = min(1, (mean-lo)/(mean-m), (hi-mean)/(M-mean)),
/// with m <= min p and M >= max p the enclosure ends from `cert` (round-off estimated, see
/// cheb/bounds.hpp), so that lo <= p <= hi holds on the whole interval, not only at sample
/// points. Exists iff lo <= mean <= hi; otherwise the status is mean_outside and the series
/// is left unchanged (never a NaN theta: a constant series below lo is mean_outside). The integral of p is unchanged to round-off.
inline ScaleResult scale_to_range(std::span<real> c, real lo, real hi,
                                  cheb::RangeCertifier& cert) {
  expects(cert.extent0() == c.size() && cert.extent1() == 1, "scale_to_range: certifier extent");
  expects(lo <= hi, "scale_to_range: lo <= hi");
  auto mean_of = [&] {
    real s = 0;
    for (std::size_t n = 0; n < c.size(); n += 2) {
      const real nr = static_cast<real>(n);
      s += c[n] / (1 - nr * nr);
    }
    return s;  // (1/2) int p
  };
  ScaleResult res;
  if (!std::all_of(c.begin(), c.end(), [](real v) { return std::isfinite(v); })) {
    res.status = ScaleStatus::nonfinite;
    return res;
  }
  const real mean = mean_of();
  if (mean < lo || mean > hi) {
    res.status = ScaleStatus::mean_outside;
    return res;
  }
  const real m = cert.min(c).lo;
  const real M = cert.max(c).hi;
  real theta = 1;
  // m < lo <= mean, so mean - m > 0; likewise M - mean > 0 below.
  if (m < lo) theta = std::min(theta, (mean - lo) / (mean - m));
  if (M > hi) theta = std::min(theta, (hi - mean) / (M - mean));
  theta = std::clamp(theta, real{0}, real{1});
  if (theta < 1) {
    for (real& v : c) v *= theta;
    c[0] += mean - mean_of();  // restore the mean exactly (the mean is not c[0])
    res.status = ScaleStatus::scaled;
    res.theta = theta;
  }
  return res;
}

}  // namespace stdg::dg
