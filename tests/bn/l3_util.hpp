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

/// Term magnitudes of every residual entry, T = |J| U with J the line Jacobian (element and
/// coupling blocks) and U the D17 magnitudes of the slab (ADR 0017): the first-order size of
/// the terms summed in R_i, whose rounding bound is gamma_n T_i.
template <class Slab>
std::vector<real> term_magnitudes(const Slab& s, std::span<const real> U) {
  constexpr std::size_t nb = Slab::nb;
  const auto K = static_cast<std::size_t>(s.elements());
  std::vector<real> mag(U.size());
  const std::array<index_t, 2> off{0, static_cast<index_t>(U.size())};
  (void)s.magnitude(dg::SlabState(U, off), 0, mag);
  std::vector<real> T(U.size(), 0.0), B(nb * nb);
  for (std::size_t e = 0; e < K; ++e)
    for (int side : {0, -1, +1}) {
      if (side == 0)
        s.element_jacobian(U, static_cast<index_t>(e), B);
      else
        s.element_coupling(U, static_cast<index_t>(e), side, B);
      const std::size_t col = (e + K + static_cast<std::size_t>(side + 1) - 1) % K;
      if (side != 0 && !s.periodic() && ((side < 0 && e == 0) || (side > 0 && e + 1 == K))) continue;
      for (std::size_t r = 0; r < nb; ++r)
        for (std::size_t c = 0; c < nb; ++c) T[e * nb + r] += std::abs(B[r * nb + c]) * mag[col * nb + c];
    }
  return T;
}

/// max_i |R_i| / (gamma_n T_i) over the entries with T_i > 0: the residual against its
/// rounding bound.
template <class Slab>
real rounding_ratio(const Slab& s, std::span<const real> U, std::span<const real> R) {
  const auto T = term_magnitudes(s, U);
  const real g = gamma_n(Slab::slab_operation_count);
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

}  // namespace stdg::bn::test::l3
