#pragma once
// The n-phase Baer-Nunziato model as a SystemLaw of the space-time DG slab.
// Owner: WP-BN (issue #80).
//
//   d_t q + d_s f(q; a) + B(q; a) d_s (q, a) = S(q; a),   a = (A, phi),   m = 4n - 1.
//
// `law<E...>` has the members of the stdg::dg::SystemLaw concept of WP L1-B (PR #67:
// flux, nonconservative(q, dq, a, da), fluctuations, source, max_speed, status,
// magnitude and their exact Jacobians, J[i][j] = d out_i / d in_j; the optional static
// pointwise_operation_count). When stdg/dg/system_law.hpp is present the result types are
// the ones of stdg::dg and the concept is asserted; until then structurally identical types
// are defined here.
//
// Status channel: every kernel of stdg::bn reports an evaluation status (in_table /
// extended / invalid) as in stdg::euler; the law exposes it through status(q, a), and the
// face members set FluctuationPair::valid / FluctuationJacobian::valid = (status of both
// face states != invalid), with zero values for an invalid state. status(q, a) is what the
// concept gets in WP-L3 (ADR 0027 §7, ADR 0062, ADR 0019 §2).
//
// Jacobians are exact: the kernels are evaluated with stdg::euler::dual numbers and the EOS
// contributes its analytic partials (T1 C10: branches frozen on the active branch).

#include <array>
#include <cstddef>
#include <string>
#include <tuple>
#include <utility>

#include "stdg/bn/eos.hpp"
#include "stdg/bn/fluctuation.hpp"
#include "stdg/bn/source.hpp"
#include "stdg/bn/state.hpp"
#include "stdg/core.hpp"

#if __has_include("stdg/dg/system_law.hpp")
#include "stdg/dg/system_law.hpp"
#define STDG_BN_HAS_SYSTEM_LAW 1
#endif

namespace stdg::bn {

#ifdef STDG_BN_HAS_SYSTEM_LAW
template <std::size_t m>
using ncp_jacobian = dg::NcpJacobian<m>;
template <std::size_t m>
using fluctuation_pair = dg::FluctuationPair<m>;
template <std::size_t m>
using fluctuation_jacobians = dg::FluctuationJacobian<m>;
#else
template <std::size_t m>
struct ncp_jacobian {
  std::array<std::array<real, m>, m> dq{};   ///< d/dq
  std::array<std::array<real, m>, m> ddq{};  ///< d/d(dq)
};
template <std::size_t m>
struct fluctuation_pair {
  std::array<real, m> dm{}, dp{};
  bool valid = true;
};
template <std::size_t m>
struct fluctuation_jacobians {
  std::array<real, m> dm{}, dp{};
  std::array<std::array<real, m>, m> dm_dql{}, dm_dqr{}, dp_dql{}, dp_dqr{};
  bool valid = true;
};
#endif

namespace detail {
template <class First, class... Rest>
inline constexpr bool gas_phases_ok = (GasEos<Rest> && ...);
}  // namespace detail

template <PhaseEos... E>
class law {
public:
  static constexpr std::size_t n = sizeof...(E);  ///< number of phases
  static_assert(n >= 1);
  static_assert(detail::gas_phases_ok<E...>, "phases 1..n-1 need a gas constant (GasEos)");
  static constexpr std::size_t m = n_dynamic<n>;
  static constexpr std::size_t n_aux = 2;  ///< (A, phi)
  static constexpr bool ncp_uses_dq = n >= 2;
  static constexpr bool has_source = n >= 2;
  /// Declared operation count of one pointwise kernel entry for the round-off bound gamma_n
  /// of PLAN.md D17 (the SystemLaw member read by SystemSlab, which adds its pipeline count):
  /// an upper bound by inspection of the longest chain, a library function counting as one
  /// operation (D27 ruling 10): conservative -> primitive with one EOS evaluation: 48 per
  /// phase; flux, interface, wall and gravity terms: 32; relaxation: 24 per phase pair;
  /// Dalton force with the closed-form face integral: 96 per gas pair. n = 3: 344. Checked
  /// against the measured rounding error of the kernel entries (test_bn_rounding).
  static constexpr long pointwise_operation_count = static_cast<long>(
      32 + 48 * n + 24 * (n * (n - 1) / 2) + 96 * (n >= 3 ? (n - 1) * (n - 2) / 2 : 0));

  using vec = std::array<real, m>;
  using mat = std::array<std::array<real, m>, m>;
  using aux = std::array<real, n_aux>;

  eos_set<E...> eos{};
  model_options options{};
  relaxation<n> relax{};

  constexpr law() = default;
  /// The relaxation input is checked where it is used: every source evaluation throws
  /// stdg::contract_violation for an input error (relaxation::validate; e.g. n >= 3 without a
  /// declared tau_star or an explicit lock_off, or alpha_min <= 0).
  explicit constexpr law(eos_set<E...> e, model_options o = {}, relaxation<n> r = {})
      : eos(std::move(e)), options(o), relax(r) {}

  // ------------------------------------------------------------------ status
  /// Status of q, the shared type of PLAN.md D19 (ADR 0019 §2): the SystemLaw member of the
  /// status channel (ADR 0027 §7, ADR 0062).
  [[nodiscard]] eos_status status(const vec& q, const aux& a) const { return to_primitive(eos, q, a[0]).status; }
  /// The hard conditions of D19 that are linear in q, l_i(q) = w . q + c > 0 (used by the
  /// PAD certificates of the subcell fallback, stdg/dg/system_subcell.hpp): i < n: alpha_i
  /// (alpha_0 = 1 - sum_l alpha_l); i >= n: the partial mass A alpha_k rho_k of phase i - n.
  static constexpr std::size_t n_positive = 2 * n;
  [[nodiscard]] static std::pair<vec, real> positive_functional(std::size_t i) {
    vec w{};
    real c = 0;
    if (i == 0) {
      c = 1;
      for (std::size_t l = 1; l < n; ++l) w[index_alpha(l)] = -1;
    } else if (i < n) {
      w[index_alpha(i)] = 1;
    } else {
      w[index_u(n, i - n, 0)] = 1;
    }
    return {w, c};
  }
  /// Defined as status != invalid and nothing else (ADR 0062 decision 2); not in the concept.
  [[nodiscard]] bool admissible(const vec& q, const aux& a) const {
    return status(q, a) != eos_status::invalid;
  }

  /// Fields of the reported discrete maximum principle (ADR 0025 decision 1, ADR 0057
  /// decision 3; L1-D note section 4.2): field j = (num . q + num0) / ((den . q + den0) A^area).
  /// j < n: the volume fraction alpha_j (alpha_0 = 1 - sum_l alpha_l); j >= n: the density
  /// rho_k = A alpha_k rho_k / (A alpha_k) of phase k = j - n. The denominators are positive
  /// on admissible states.
  struct dmp_field {
    vec num{};
    real num0 = 0;
    vec den{};
    real den0 = 1;
    bool area = false;
    std::string name;
  };
  static constexpr std::size_t n_dmp = 2 * n;
  [[nodiscard]] static dmp_field dmp(std::size_t j) {
    dmp_field f;
    const std::size_t k = j < n ? j : j - n;
    const auto [w, c] = positive_functional(k);  // alpha_k = w . q + c
    if (j < n) {
      f.num = w;
      f.num0 = c;
      f.name = "alpha_" + std::to_string(k);
    } else {
      f.num[index_u(n, k, 0)] = 1;
      f.den = w;
      f.den0 = c;
      f.area = true;
      f.name = "rho_" + std::to_string(k);
    }
    return f;
  }

  // ------------------------------------------------------------------ generic kernels
  template <class T>
  [[nodiscard]] qvec<T, n> flux_t(const qvec<T, n>& q, const aux& a, eos_status& st) const {
    const state<T, n> w = to_primitive(eos, q, a[0]);
    st = worst(st, w.status);
    if (!w.valid()) return zero<T>();
    return bn::flux(w, q);
  }
  template <class T>
  [[nodiscard]] qvec<T, n> nonconservative_t(const qvec<T, n>& q, const qvec<T, n>& dq, const aux& a,
                                             const aux& da, eos_status& st) const {
    const state<T, n> w = to_primitive(eos, q, a[0]);
    st = worst(st, w.status);
    if (!w.valid()) return zero<T>();
    return bn::nonconservative(w, q, dq, da[0], da[1], options.dalton);
  }
  template <class T>
  [[nodiscard]] qvec<T, n> source_t(const qvec<T, n>& q, const aux& a, eos_status& st) const {
    const state<T, n> w = to_primitive(eos, q, a[0]);
    st = worst(st, w.status);
    if (!w.valid()) return zero<T>();
    return relaxation_source(w, relax).s;
  }
  template <class T>
  [[nodiscard]] fluctuation_result<T, n> fluctuations_t(const qvec<T, n>& ql, const qvec<T, n>& qr,
                                                        const aux& al, const aux& ar) const {
    const state<T, n> wl = to_primitive(eos, ql, al[0]);
    const state<T, n> wr = to_primitive(eos, qr, ar[0]);
    return bn::fluctuations(wl, wr, ql, qr, geometry{al[0], al[1]}, geometry{ar[0], ar[1]}, options);
  }

  // ------------------------------------------------------------------ SystemLaw members
  [[nodiscard]] vec flux(const vec& q, const aux& a) const {
    eos_status st = eos_status::in_table;
    return flux_t<real>(q, a, st);
  }
  [[nodiscard]] mat flux_jacobian(const vec& q, const aux& a) const {
    eos_status st = eos_status::in_table;
    return block(flux_t(seed<m>(q, 0), a, st), 0);
  }
  [[nodiscard]] vec nonconservative(const vec& q, const vec& dq, const aux& a, const aux& da) const {
    eos_status st = eos_status::in_table;
    return nonconservative_t<real>(q, dq, a, da, st);
  }
  [[nodiscard]] ncp_jacobian<m> nonconservative_jacobian(const vec& q, const vec& dq, const aux& a,
                                                          const aux& da) const {
    eos_status st = eos_status::in_table;
    const auto y = nonconservative_t(seed<2 * m>(q, 0), seed<2 * m>(dq, m), a, da, st);
    ncp_jacobian<m> j{};
    j.dq = block(y, 0);
    j.ddq = block(y, m);
    return j;
  }
  [[nodiscard]] vec source(const vec& q, const aux& a) const {
    eos_status st = eos_status::in_table;
    return source_t<real>(q, a, st);
  }
  [[nodiscard]] mat source_jacobian(const vec& q, const aux& a) const {
    eos_status st = eos_status::in_table;
    return block(source_t(seed<m>(q, 0), a, st), 0);
  }
  [[nodiscard]] fluctuation_pair<m> fluctuations(const vec& ql, const vec& qr, const aux& al,
                                                 const aux& ar) const {
    const auto r = fluctuations_t<real>(ql, qr, al, ar);
    return {r.dm, r.dp, r.status != eos_status::invalid};
  }
  [[nodiscard]] fluctuation_jacobians<m> fluctuation_jacobian(const vec& ql, const vec& qr, const aux& al,
                                                              const aux& ar) const {
    const auto r = fluctuations_t(seed<2 * m>(ql, 0), seed<2 * m>(qr, m), al, ar);
    fluctuation_jacobians<m> j{};
    j.valid = r.status != eos_status::invalid;
    for (std::size_t i = 0; i < m; ++i) {
      j.dm[i] = r.dm[i].v;
      j.dp[i] = r.dp[i].v;
    }
    j.dm_dql = block(r.dm, 0);
    j.dm_dqr = block(r.dm, m);
    j.dp_dql = block(r.dp, 0);
    j.dp_dqr = block(r.dp, m);
    return j;
  }
  /// Bound max_k |u_k| + c_k of the spectral radius WITHOUT the Dalton terms (T2 Prop. 5.2).
  /// For n >= 3 with Dalton forces the true spectral radius can exceed it: the gas acoustic
  /// speed with Dalton forces is above c_k (729 against 598 m/s in T2 Prop. 3.7). So this is
  /// not an upper bound there, and neither the `rusanov` dissipation nor any consumer that
  /// needs an upper bound (CFL estimates) is covered for n >= 3 with Dalton forces (D27).
  [[nodiscard]] real max_speed(const vec& q, const aux& a) const {
    const state<real, n> w = to_primitive(eos, q, a[0]);
    return w.valid() ? bn::max_speed(w) : 0.0;
  }

  // ------------------------------------------------------------------ with status
  /// Worst status of the two face states (invalid: the fluctuations are zero and unusable).
  [[nodiscard]] eos_status face_status(const vec& ql, const vec& qr, const aux& al, const aux& ar) const {
    return worst(status(ql, al), status(qr, ar));
  }
  /// Magnitudes of the unknowns for the D17 solver scaling (zeros for an invalid state):
  /// A alpha_k rho_k (1, c_k, c_k^2) per phase, alpha_l for the volume fractions (D27 ruling 9).
  [[nodiscard]] vec unknown_magnitude(const vec& q, const aux& a) const {
    const state<real, n> w = to_primitive(eos, q, a[0]);
    return w.valid() ? bn::unknown_magnitude(w) : vec{};
  }
  /// The SystemLaw member for the D17 scaling (same as unknown_magnitude).
  [[nodiscard]] vec magnitude(const vec& q, const aux& a) const { return unknown_magnitude(q, a); }

  template <std::size_t nd>
  [[nodiscard]] static qvec<dual<nd>, n> seed(const vec& q, std::size_t offset) {
    qvec<dual<nd>, n> x{};
    for (std::size_t i = 0; i < m; ++i) x[i] = dual<nd>::variable(q[i], offset + i);
    return x;
  }
  template <std::size_t nd>
  [[nodiscard]] static mat block(const qvec<dual<nd>, n>& y, std::size_t offset) {
    mat J{};
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t j = 0; j < m; ++j) J[i][j] = y[i].d[offset + j];
    return J;
  }

private:
  template <class T>
  [[nodiscard]] static qvec<T, n> zero() {
    qvec<T, n> z{};
    for (auto& x : z) x = T(0.0);
    return z;
  }
};

template <PhaseEos... E>
law(eos_set<E...>) -> law<E...>;

#ifdef STDG_BN_HAS_SYSTEM_LAW
static_assert(dg::SystemLaw<law<stiffened_gas>>);
static_assert(dg::SystemLaw<law<stiffened_gas, stiffened_gas>>);
static_assert(dg::SystemLaw<law<stiffened_gas, stiffened_gas, stiffened_gas>>);
#endif

}  // namespace stdg::bn
