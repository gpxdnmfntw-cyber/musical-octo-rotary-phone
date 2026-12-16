#pragma once
// Test-only miniature fitting tool: builds candidate-(A) tables from the IF97 reference
// (stdg_if97) so that the runtime evaluator can be tested end to end before the L2-A
// pipeline lands. Not production code; the recorded error header is measured on a
// deterministic validation grid of the finished table (the same procedure the production
// tool follows), never chosen by hand.

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

#include "stdg/cheb/cheb.hpp"
#include "stdg/eos/if97/if97.hpp"
#include "stdg/eos/surrogate_a/surrogate_a.hpp"

namespace stdg::eos::surrogate_a::testing {

namespace i97 = stdg::eos::if97;

inline constexpr std::size_t fit_n = 16;  // degree of every patch series in x and y
inline constexpr std::size_t geo_n = 12;  // degree of the band centre / half-width series

/// Owns coefficient storage; `view()` is valid while the object lives (not copyable).
struct owned_table {
  std::vector<std::vector<real>> a, w, c;
  std::vector<real> ramp;
  std::vector<patch_view> patches;
  error_header errors{};
  owned_table() = default;
  owned_table(const owned_table&) = delete;
  owned_table& operator=(const owned_table&) = delete;
  [[nodiscard]] table_view view() const { return {patches, ramp, errors}; }
  /// Table consisting of the patches listed in `idx` only (sharing the storage).
  [[nodiscard]] std::vector<patch_view> subset(std::initializer_list<std::size_t> idx) const {
    std::vector<patch_view> v;
    for (auto i : idx) v.push_back(patches[i]);
    return v;
  }
};

/// Septic smoothstep S(u) = 35u^4 - 84u^5 + 70u^6 - 20u^7 as Chebyshev coefficients in 2u-1.
inline std::vector<real> septic_ramp() {
  const auto& xi = cheb::cgl_nodes<8>();
  std::array<real, 9> f{};
  for (std::size_t k = 0; k <= 8; ++k) {
    const real u = 0.5 * (xi[k] + 1.0);
    const real u4 = u * u * u * u;
    f[k] = u4 * (35.0 - 84.0 * u + 70.0 * u * u - 20.0 * u * u * u);
  }
  const auto c = cheb::values_to_coeffs<8>(f);
  return {c.begin(), c.end()};
}

/// Reference state from IF97 at (rho, e) with the given equation.
struct ref_state {
  real s = 0, T = 0, p = 0, c2 = 0, cv = 0, g = 0;
  bool ok = false;
};
inline ref_state reference(i97::Equation eq, real rho, real e) {
  ref_state r;
  const auto st = i97::evaluate_rho_e(eq, rho, e);
  if (!st) return r;
  const auto& p = st->props;
  r = {p.s, p.T, p.p, p.w2, p.cv, p.g, true};
  return r;
}

/// Bisection for T with u(p, T) = e at fixed p (region 1), returning ln(rho).
inline real q_on_isobar(i97::Equation eq, real p, real e, real Tlo, real Thi) {
  real lo = Tlo, hi = Thi;
  for (int it = 0; it < 80; ++it) {
    const real mid = 0.5 * (lo + hi);
    const auto st = i97::evaluate_pT(eq, p, mid);
    if (st->props.u < e) lo = mid; else hi = mid;
  }
  const auto st = i97::evaluate_pT(eq, p, 0.5 * (lo + hi));
  return std::log(st->props.rho);
}

template <std::size_t N>
std::vector<real> fit1d(auto&& fn) {
  const auto& xi = cheb::cgl_nodes<N>();
  std::array<real, N + 1> f{};
  for (std::size_t k = 0; k <= N; ++k) f[k] = fn(xi[k]);
  const auto c = cheb::values_to_coeffs<N>(f);
  return {c.begin(), c.end()};
}

/// Fit sigma on one patch: `sigma_of(rho, e)` gives the quantity to interpolate.
template <class Sigma>
std::vector<real> fit_patch(shear_kind shear, real u0, real hu, const std::vector<real>& a,
                            const std::vector<real>& w, Sigma&& sigma_of) {
  const auto& xi = cheb::cgl_nodes<fit_n>();
  std::array<std::array<real, fit_n + 1>, fit_n + 1> val{};
  for (std::size_t i = 0; i <= fit_n; ++i)
    for (std::size_t j = 0; j <= fit_n; ++j) {
      const real x = xi[i], y = xi[j];
      const real t = shear == shear_kind::in_log_rho ? y : x;
      const real r = shear == shear_kind::in_log_rho ? x : y;
      const real at = clenshaw(a, t), wt = clenshaw(w, t);
      real q, e;
      if (shear == shear_kind::in_log_rho) {
        e = u0 + hu * t;
        q = at + r * wt;
      } else {
        q = u0 + hu * t;
        e = at + r * wt;
      }
      val[i][j] = sigma_of(std::exp(q), e);
    }
  // 2D DCT-I via the 1D transform along each axis
  std::array<std::array<real, fit_n + 1>, fit_n + 1> tmp{};
  for (std::size_t j = 0; j <= fit_n; ++j) {
    std::array<real, fit_n + 1> col{};
    for (std::size_t i = 0; i <= fit_n; ++i) col[i] = val[i][j];
    const auto cc = cheb::values_to_coeffs<fit_n>(col);
    for (std::size_t i = 0; i <= fit_n; ++i) tmp[i][j] = cc[i];
  }
  std::vector<real> c((fit_n + 1) * (fit_n + 1));
  for (std::size_t i = 0; i <= fit_n; ++i) {
    const auto cc = cheb::values_to_coeffs<fit_n>(tmp[i]);
    for (std::size_t j = 0; j <= fit_n; ++j) c[i * (fit_n + 1) + j] = cc[j];
  }
  return c;
}

/// Liquid band of region 1 between the isobars p1 < p2 (Pa) for T in [Tlo, Thi], cut into
/// `npatch` energy slices that overlap by `overlap_frac` of a slice; ramps on shared edges.
inline std::unique_ptr<owned_table> make_liquid(int npatch, real p1 = 10e6, real p2 = 20e6,
                                                real Tlo = 370, real Thi = 520,
                                                real overlap_frac = 0.4) {
  auto tb = std::make_unique<owned_table>();
  tb->ramp = septic_ramp();
  const auto eq = i97::Equation::region1;
  const real e_lo = std::max(i97::evaluate_pT(eq, p1, Tlo)->props.u, i97::evaluate_pT(eq, p2, Tlo)->props.u);
  const real e_hi = std::min(i97::evaluate_pT(eq, p1, Thi)->props.u, i97::evaluate_pT(eq, p2, Thi)->props.u);
  const real slice = (e_hi - e_lo) / npatch;
  for (int k = 0; k < npatch; ++k) {
    const real a0 = e_lo + slice * k - (k > 0 ? 0.5 * overlap_frac * slice : 0.0);
    const real b0 = e_lo + slice * (k + 1) + (k < npatch - 1 ? 0.5 * overlap_frac * slice : 0.0);
    const real u0 = 0.5 * (a0 + b0), hu = 0.5 * (b0 - a0);
    auto geo = [&](bool upper) {
      return fit1d<geo_n>([&](real t) {
        const real e = u0 + hu * t;
        const real q1 = q_on_isobar(eq, p1, e, 273.16, 623.0);
        const real q2 = q_on_isobar(eq, p2, e, 273.16, 623.0);
        return upper ? 0.5 * (q2 - q1) : 0.5 * (q1 + q2);
      });
    };
    tb->a.push_back(geo(false));
    tb->w.push_back(geo(true));
    tb->c.push_back(fit_patch(shear_kind::in_log_rho, u0, hu, tb->a.back(), tb->w.back(),
                              [&](real rho, real e) { return reference(eq, rho, e).s; }));
    patch_view pv;
    pv.shear = shear_kind::in_log_rho;
    pv.u0 = u0;
    pv.hu = hu;
    pv.nx = pv.ny = fit_n;
    // ramp widths (reference units of this patch): overlap / hu on the facing edges
    const real L = overlap_frac * slice / hu;
    if (k > 0) pv.ramp[2] = L;
    if (k < npatch - 1) pv.ramp[3] = L;
    tb->patches.push_back(pv);
  }
  for (std::size_t k = 0; k < tb->patches.size(); ++k) {
    tb->patches[k].a = tb->a[k];
    tb->patches[k].w = tb->w[k];
    tb->patches[k].c = tb->c[k];
  }
  return tb;
}

/// Superheated vapour patch (region 2), rho in [rlo, rhi], T in [Tlo, Thi]; sigma = s + R ln rho.
inline std::unique_ptr<owned_table> make_vapour(real rlo = 0.5, real rhi = 5.0, real Tlo = 500,
                                                real Thi = 700) {
  auto tb = std::make_unique<owned_table>();
  tb->ramp = septic_ramp();
  const auto eq = i97::Equation::region2;
  const real q0 = 0.5 * (std::log(rlo) + std::log(rhi)), hq = 0.5 * (std::log(rhi) - std::log(rlo));
  auto e_at = [&](real q, real T) { return i97::evaluate_rhoT(eq, std::exp(q), T)->props.u; };
  auto geo = [&](bool half) {
    return fit1d<geo_n>([&](real t) {
      const real q = q0 + hq * t;
      const real e1 = e_at(q, Tlo), e2 = e_at(q, Thi);
      return half ? 0.5 * (e2 - e1) : 0.5 * (e1 + e2);
    });
  };
  tb->a.push_back(geo(false));
  tb->w.push_back(geo(true));
  tb->c.push_back(fit_patch(shear_kind::in_energy, q0, hq, tb->a.back(), tb->w.back(),
                            [&](real rho, real e) { return reference(eq, rho, e).s + i97::R * std::log(rho); }));
  patch_view pv;
  pv.shear = shear_kind::in_energy;
  pv.u0 = q0;
  pv.hu = hq;
  pv.ideal_R = i97::R;
  pv.nx = pv.ny = fit_n;
  pv.a = tb->a[0];
  pv.w = tb->w[0];
  pv.c = tb->c[0];
  tb->patches.push_back(pv);
  return tb;
}

/// (rho, e) of the reference point (x, y) of a patch.
inline std::array<real, 2> patch_point(const patch_view& pt, real x, real y) {
  const bool ls = pt.shear == shear_kind::in_log_rho;
  const real t = ls ? y : x, r = ls ? x : y;
  const real at = clenshaw(pt.a, t), wt = clenshaw(pt.w, t);
  if (ls) return {std::exp(at + r * wt), pt.u0 + pt.hu * t};
  return {std::exp(pt.u0 + pt.hu * t), at + r * wt};
}

/// Worst relative deviations of the table from IF97 at one state.
struct deviation {
  real dT = 0, dp = 0, dc2 = 0, dcv = 0, dg = 0;
  bool ok = false;
};
inline deviation compare(const entropy_eos& eos, i97::Equation eq, real rho, real e) {
  deviation d;
  const ref_state ref = reference(eq, rho, e);
  const auto st = eos.state<real>(rho, e);
  if (!ref.ok || st.status == eval_status::invalid) return d;
  d.ok = true;
  d.dT = std::abs(st.temperature - ref.T);
  d.dp = std::abs(st.p - ref.p) / (rho * ref.c2);
  d.dc2 = std::abs(st.c2 - ref.c2) / ref.c2;
  d.dcv = std::abs(st.cv - ref.cv) / ref.cv;
  d.dg = std::abs(st.g - ref.g);
  return d;
}

/// Record the error header of a finished table: maximum over a deterministic validation grid
/// (Chebyshev-spaced, edges included) of every patch.
inline void record_errors(owned_table& tb, i97::Equation eq, std::size_t ngrid = 25) {
  const entropy_eos eos(tb.view());
  error_header h{};
  for (const patch_view& pt : tb.patches)
    for (std::size_t i = 0; i < ngrid; ++i)
      for (std::size_t j = 0; j < ngrid; ++j) {
        const real x = -std::cos(M_PI * (static_cast<real>(i) + 0.5) / static_cast<real>(ngrid));
        const real y = -std::cos(M_PI * (static_cast<real>(j) + 0.5) / static_cast<real>(ngrid));
        const auto [rho, e] = patch_point(pt, x, y);
        const deviation d = compare(eos, eq, rho, e);
        if (!d.ok) continue;
        h.dT_abs = std::max(h.dT_abs, d.dT);
        h.dp_rel_rhoc2 = std::max(h.dp_rel_rhoc2, d.dp);
        h.dc2_rel = std::max(h.dc2_rel, d.dc2);
        h.dcv_rel = std::max(h.dcv_rel, d.dcv);
        h.dg_abs = std::max(h.dg_abs, d.dg);
      }
  tb.errors = h;
}

}  // namespace stdg::eos::surrogate_a::testing
