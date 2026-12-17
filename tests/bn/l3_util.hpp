#pragma once
// Shared helpers of the WP-L3 gate tests (issue #91): the n-phase Baer-Nunziato law in the
// space-time DG slab with relaxation, the subcell fallback and the status channel.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <vector>

#include "bn_test_util.hpp"
#include "stdg/bn/slab_report.hpp"
#include "stdg/dg/dg.hpp"
#include "stdg/dg/system_subcell.hpp"
#include "stdg/verify/norms.hpp"

namespace stdg::bn::test::l3 {

/// Uniform breaks of [x0, x1] with K elements.
inline std::vector<real> breaks(std::size_t K, real x0 = 0, real x1 = 1) {
  std::vector<real> b(K + 1);
  for (std::size_t i = 0; i <= K; ++i) b[i] = x0 + (x1 - x0) * static_cast<real>(i) / static_cast<real>(K);
  return b;
}

/// Stationary fields (A, phi) of every element from f(e, s) -> {A, phi}, interpolated at the
/// CGL nodes of degree N (exact for polynomial data of degree <= N).
template <class Slab>
std::vector<typename Slab::aux_series> fields(const std::vector<real>& b,
                                              const std::function<std::array<real, 2>(std::size_t, real)>& f) {
  constexpr std::size_t N = Slab::n1 - 1;
  const auto& x = cheb::cgl_nodes<N>();
  std::vector<typename Slab::aux_series> out(b.size() - 1);
  for (std::size_t e = 0; e + 1 < b.size(); ++e) {
    std::array<real, N + 1> va{}, vp{};
    for (std::size_t k = 0; k <= N; ++k) {
      const real s = b[e] + 0.5 * (b[e + 1] - b[e]) * (1 + x[k]);
      const auto v = f(e, s);
      va[k] = v[0];
      vp[k] = v[1];
    }
    out[e][0] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(va));
    out[e][1] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(vp));
  }
  return out;
}

/// Transmissive end: ghost = interior state.
template <std::size_t m>
class transmissive final : public dg::BoundaryCondition<m, 2> {
public:
  [[nodiscard]] dg::svec<m> ghost(const dg::BoundaryPoint&, const dg::svec<m>& q, const dg::svec<2>&) const override {
    return q;
  }
  [[nodiscard]] dg::smat<m> ghost_jacobian(const dg::BoundaryPoint&, const dg::svec<m>&,
                                           const dg::svec<2>&) const override {
    dg::smat<m> I{};
    for (std::size_t i = 0; i < m; ++i) I[i][i] = 1;
    return I;
  }
};


/// max_i |R_i| / (gamma_n T_i) over the entries with T_i > 0: the residual against its
/// rounding bound.
template <class Slab>
real rounding_ratio(const Slab& s, std::span<const real> U, std::span<const real> R) {
  const auto T = dg::term_magnitudes(s, U);  // T = |J| U (D17)
  const real g = solver::rounding_bound(s.operation_count());  // gamma_n of the D17 floor
  real worst = 0;
  for (std::size_t i = 0; i < U.size(); ++i)
    if (T[i] > 0) worst = std::max(worst, std::abs(R[i]) / (g * T[i]));
  return worst;
}

/// Total entropy int A sum_k m_k (s_k + sigma_k) ds of the slab-start data, Clenshaw-Curtis
/// on 33 CGL points per element (DG-encoded) or the subcell averages (FV-encoded: the
/// entropy of the averages, a reported quantity).
template <class Slab>
real total_entropy(const Slab& s) {
  constexpr std::size_t Q = 32;
  const auto& x = cheb::cgl_nodes<Q>();
  const auto& W = cheb::values_to_coeffs_matrix<Q>();
  constexpr auto I = cheb::integral_weights<Q + 1>();
  std::array<real, Q + 1> w{};
  for (std::size_t k = 0; k <= Q; ++k)
    for (std::size_t n = 0; n <= Q; ++n) w[k] += W(n, k) * I[n];
  const auto& L = s.law();
  real S = 0;
  for (index_t e = 0; e < s.elements(); ++e) {
    if (s.start_encoding()[static_cast<std::size_t>(e)] != 0) {
      const auto& h = cheb::subcell_sizes<Slab::n1 - 1>();
      const auto q = s.start_subcells(e);
      for (std::size_t a = 0; a < Slab::n1; ++a)
        S += 0.5 * s.ds(e) * h[a] * entropy(to_primitive(L.eos, q[a], s.subcell_fields(e)[a][0]));
      continue;
    }
    for (std::size_t k = 0; k <= Q; ++k)
      S += 0.5 * s.ds(e) * w[k] * entropy(to_primitive(L.eos, s.value(e, x[k]), s.fields_at(e, x[k])[0]));
  }
  return S;
}

/// Time integral over the slab of the entropy flux A sum_k m_k (s_k + sigma_k) u_k of the end
/// trace of U at side -1 (xi = -1 of element 0) or +1 (xi = +1 of the last element):
/// Clenshaw-Curtis on 17 CGL tau-points (DG end element) or the time subcells (FV end
/// element). For a transmissive end the ghost is the trace, so this is the entropy that
/// leaves or enters through the end with the trace flux (reported, ADR 0057 decision 3).
template <class Slab>
real end_entropy_flux(const Slab& s, std::span<const real> U, int side) {
  constexpr std::size_t n1 = Slab::n1, nc = Slab::nc, m = Slab::m;
  const index_t e = side < 0 ? 0 : s.elements() - 1;
  const auto& L = s.law();
  const real half_dt = 0.5 * s.dt();
  if (s.flags()[static_cast<std::size_t>(e)] != 0) {
    const auto W = s.subcell_values(U, e);
    const auto& h = cheb::subcell_sizes<n1 - 1>();
    const std::size_t a = side < 0 ? 0 : n1 - 1;
    real F = 0;
    for (std::size_t b = 0; b < n1; ++b)
      F += h[b] * entropy_flux(to_primitive(L.eos, W[b * n1 + a], s.subcell_fields(e)[a][0]));
    return half_dt * F;
  }
  constexpr std::size_t Q = 16;
  const auto& x = cheb::cgl_nodes<Q>();
  const auto& Wm = cheb::values_to_coeffs_matrix<Q>();
  constexpr auto I = cheb::integral_weights<Q + 1>();
  const real A = s.fields_at(e, static_cast<real>(side))[0];
  const std::size_t off = static_cast<std::size_t>(e) * Slab::nb;
  real F = 0;
  for (std::size_t k = 0; k <= Q; ++k) {
    real w = 0;
    for (std::size_t n = 0; n <= Q; ++n) w += Wm(n, k) * I[n];
    typename Slab::state q{};
    for (std::size_t c = 0; c < m; ++c)
      for (std::size_t b = 0; b < n1; ++b) {
        const real tb = std::cos(static_cast<real>(b) * std::acos(x[k]));
        for (std::size_t a = 0; a < n1; ++a)
          q[c] += U[off + c * nc + b * n1 + a] * tb * (side < 0 && (a % 2) == 1 ? -1.0 : 1.0);
      }
    F += w * entropy_flux(to_primitive(L.eos, q, A));
  }
  return half_dt * F;
}

}  // namespace stdg::bn::test::l3
