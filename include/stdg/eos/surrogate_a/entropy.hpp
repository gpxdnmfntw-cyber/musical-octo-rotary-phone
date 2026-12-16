#pragma once
// Entropy s(rho, e) from a phase table: patch evaluation through the coordinate maps,
// partition-of-unity blend, extension outside the table, evaluation status.
// Owner: WP L2-B (issue #55).
//
// The result is the third-order jet of s in (rho, e) (variable 0 = rho, 1 = e), exact for
// the stored series. Everything is templated on the scalar X; branching uses real parts only.
//
// Blend (T3 P9.2 / B2 ruling). Each patch k has the weight
//   W_k(x,y) = prod over edges with ramp width L > 0 of R((distance of the point from the edge)/L)
// with R the stored septic ramp (Chebyshev series, vanishing derivatives of order 1..3 at
// both ends), so that W_k vanishes with three derivatives at an edge shared with a
// neighbour. At a point contained in several patches
//   s = sum_k W_k s_k / sum_k W_k,
// a potential (so the Gibbs relation holds exactly) that equals s_k wherever the other
// weights vanish and is C^3 where every weight is. The weights depend on the reference
// coordinates (x, y) of the patch; derivatives come through the same jets.

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

#include "stdg/eos/surrogate_a/series.hpp"

namespace stdg::eos::surrogate_a {

/// Evaluation status (D16: from table geometry and the thermodynamic validity of the state,
/// never from tuned thresholds).
enum class eval_status : unsigned char {
  in_table,  ///< contained in at least one patch (|t| <= 1 and |r| <= 1)
  extended,  ///< outside every patch: clamped, cubic continuation of the nearest patch
  invalid    ///< not a valid thermodynamic state: rho <= 0, non-finite, T <= 0 (s_e <= 0), c^2 <= 0
};

template <class X>
struct entropy_jet_result {
  jet<X> s;                       ///< s(rho, e) as a jet in (rho, e)
  eval_status status = eval_status::invalid;
  std::size_t n_patches = 0;      ///< number of patches containing the point (in_table)
  std::size_t patch = 0;          ///< index of the (first / nearest) patch used
};

namespace detail {

template <class X>
struct patch_eval {
  jet<X> sigma_s;       ///< s_k = sigma - ideal_R q, jet in (rho, e)
  jet<X> x, y;          ///< unclamped reference-coordinate jets
  real overshoot = std::numeric_limits<real>::infinity();  ///< max(|t|-1, |r|-1, 0)
  bool inside = false;
  bool degenerate = true;  ///< band width w(t) <= 0
};

/// q = ln(rho) and e as jets in (rho, e).
template <class X>
[[nodiscard]] std::array<jet<X>, 2> coordinate_jets(const X& rho, const X& e) {
  jet<X> q;
  const X inv = X(1.0) / rho;
  q.c[0] = ln(rho);
  q.c[static_cast<std::size_t>(jet_index(1, 0))] = inv;
  q.c[static_cast<std::size_t>(jet_index(2, 0))] = X(-0.5) * inv * inv;
  q.c[static_cast<std::size_t>(jet_index(3, 0))] = inv * inv * inv * X(1.0 / 3.0);
  return {q, jet<X>::variable(e, 1)};
}

template <class X>
[[nodiscard]] patch_eval<X> evaluate_patch(const patch_view& pt, const jet<X>& qj, const jet<X>& ej) {
  patch_eval<X> r;
  const bool log_shear = pt.shear == shear_kind::in_log_rho;
  const jet<X>& prim = log_shear ? ej : qj;
  const jet<X>& sec = log_shear ? qj : ej;
  jet<X> t = scaled(shifted(prim, X(-pt.u0)), X(1.0 / pt.hu));
  X tc;
  const jet<X> aj = series_jet(pt.a, t, tc);
  const jet<X> wj = series_jet(pt.w, t);
  r.degenerate = !(re(wj.c[0]) > 0.0);
  if (r.degenerate) {
    return r;
  }
  const jet<X> rr = (sec - aj) / wj;
  r.x = log_shear ? rr : t;
  r.y = log_shear ? t : rr;
  const real tx = std::abs(re(t.c[0])), rx = std::abs(re(rr.c[0]));
  r.overshoot = std::fmax(std::fmax(tx - 1.0, rx - 1.0), 0.0);
  r.inside = tx <= 1.0 && rx <= 1.0;
  jet<X> sigma = tensor_jet(pt.c, pt.nx, pt.ny, r.x, r.y);
  r.sigma_s = sigma - scaled(qj, X(pt.ideal_R));
  return r;
}

template <class X>
[[nodiscard]] jet<X> patch_weight(const table_view& tb, const patch_view& pt, const patch_eval<X>& pe) {
  jet<X> wgt(X(1.0));
  // edges: x=-1, x=+1, y=-1, y=+1; u = distance / width, ramp argument 2u - 1
  for (std::size_t k = 0; k < 4; ++k) {
    const real L = pt.ramp[k];
    if (!(L > 0.0)) continue;
    const jet<X>& coord = k < 2 ? pe.x : pe.y;
    const bool low = (k % 2) == 0;
    jet<X> dist = low ? shifted(coord, X(1.0)) : shifted(-coord, X(1.0));
    jet<X> arg = shifted(scaled(dist, X(2.0 / L)), X(-1.0));
    wgt = wgt * series_jet(tb.ramp, arg);
  }
  return wgt;
}

}  // namespace detail

/// Third-order jet of s(rho, e). Status in_table / extended / invalid(geometry part only:
/// rho <= 0, non-finite, no usable patch); thermodynamic validity is added by `thermo`.
template <class X>
[[nodiscard]] entropy_jet_result<X> entropy_jet(const table_view& tb, const X& rho, const X& e) {
  using detail::re;
  entropy_jet_result<X> out;
  out.status = eval_status::invalid;
  const real r0 = re(rho), e0 = re(e);
  if (!(r0 > 0.0) || !std::isfinite(r0) || !std::isfinite(e0)) return out;
  const auto [qj, ej] = detail::coordinate_jets(rho, e);

  std::array<detail::patch_eval<X>, max_overlap> hit;
  std::array<std::size_t, max_overlap> hit_idx{};
  std::size_t nhit = 0;
  std::size_t best = tb.patches.size();
  real best_over = std::numeric_limits<real>::infinity();
  for (std::size_t k = 0; k < tb.patches.size(); ++k) {
    detail::patch_eval<X> pe = detail::evaluate_patch(tb.patches[k], qj, ej);
    if (pe.degenerate) continue;
    if (pe.inside && nhit < max_overlap) {
      hit[nhit] = pe;
      hit_idx[nhit] = k;
      ++nhit;
    }
    if (pe.overshoot < best_over) {
      best_over = pe.overshoot;
      best = k;
      if (!pe.inside && nhit == 0) hit[max_overlap - 1] = pe;  // keep nearest outside candidate
    }
  }
  if (nhit == 1) {
    out.s = hit[0].sigma_s;
    out.status = eval_status::in_table;
    out.n_patches = 1;
    out.patch = hit_idx[0];
  } else if (nhit > 1) {
    jet<X> num, den;
    for (std::size_t k = 0; k < nhit; ++k) {
      const jet<X> wk = detail::patch_weight(tb, tb.patches[hit_idx[k]], hit[k]);
      num = num + wk * hit[k].sigma_s;
      den = den + wk;
    }
    if (re(den.c[0]) > 0.0) {
      out.s = num / den;
    } else {
      out.s = hit[0].sigma_s;  // all weights vanish: patch edges without a ramped neighbour
    }
    out.status = eval_status::in_table;
    out.n_patches = nhit;
    out.patch = hit_idx[0];
  } else if (best < tb.patches.size()) {
    out.s = hit[max_overlap - 1].sigma_s;
    out.status = eval_status::extended;
    out.n_patches = 0;
    out.patch = best;
  }
  return out;
}

}  // namespace stdg::eos::surrogate_a
