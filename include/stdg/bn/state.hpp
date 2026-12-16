#pragma once
// State of the area-averaged n-phase Baer-Nunziato model. Owner: WP-BN (issue #80).
//
// Model (T2 Def. 1.5 with closure C1; PLAN.md D1, L4): phase 0 is liquid water, phase 1
// steam, phases 2..n-1 non-condensable gases (T2 numbers them 1..n; the code is zero-based).
// Dynamic unknowns, m = 4n - 1 (T2 Sect. 9.1 without the stationary area):
//
//   q = ( alpha_1, ..., alpha_{n-1} | U_0 | ... | U_{n-1} ),
//   U_k = (A alpha_k rho_k, A alpha_k rho_k u_k, A alpha_k rho_k E_k),   alpha_0 = 1 - sum alpha_l.
//
// Index of alpha_l: l - 1; index of U_kj: (n - 1) + 3k + j. The stationary fields are the
// flow area A(s) and the potential phi(s) = -g . x(s) (stdg::euler::geometry), exactly as in
// stdg::euler; for n = 1 the state is the Euler state (A rho, A rho u, A rho E).
//
// Every state is converted to primitives ONCE (one EOS evaluation per phase) by
// to_primitive; all kernels reuse that state.

#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>

#include "stdg/bn/eos.hpp"
#include "stdg/bn/scalar.hpp"
#include "stdg/core.hpp"
#include "stdg/euler/state.hpp"

namespace stdg::bn {

using euler::geometry;

/// Number of dynamic unknowns for n phases.
template <std::size_t n>
inline constexpr std::size_t n_dynamic = 4 * n - 1;

template <class T, std::size_t n>
using qvec = std::array<T, n_dynamic<n>>;

/// Index of alpha_l (gas phase l = 1..n-1) in q.
[[nodiscard]] constexpr std::size_t index_alpha(std::size_t l) noexcept { return l - 1; }
/// Index of U_kj (phase k = 0..n-1, j = 0 mass, 1 momentum, 2 energy) in q.
[[nodiscard]] constexpr std::size_t index_u(std::size_t n, std::size_t k, std::size_t j) noexcept {
  return (n - 1) + 3 * k + j;
}

/// The EOS of all phases.
template <PhaseEos... E>
using eos_set = std::tuple<E...>;

/// One phase at a point: primitives and thermodynamics, all as T.
template <class T>
struct phase {
  T alpha, rho, u, e;
  T p, c2;
  T kappa, eps;  ///< d(rho e)/drho|_p and d(rho e)/dp|_rho
  T temp, s;     ///< temperature and specific entropy
  real R = 0;    ///< specific gas constant (0 for the liquid)

  [[nodiscard]] T m() const { return alpha * rho; }        ///< partial density
  [[nodiscard]] T h() const { return e + p / rho; }        ///< specific enthalpy
  [[nodiscard]] T g() const { return h() - temp * s; }     ///< specific Gibbs energy
};

template <class T, std::size_t n>
struct state {
  std::array<phase<T>, n> ph{};
  real area = 1;
  eos_status status = eos_status::in_table;
  [[nodiscard]] bool valid() const noexcept { return status != eos_status::invalid; }
};

/// Primitive data used to build states: volume fractions (alpha[0] is ignored and set to
/// 1 - sum of the others), densities, velocities and pressures of all phases.
template <std::size_t n>
struct primitive_data {
  std::array<real, n> alpha{}, rho{}, u{}, p{};
};

namespace detail {
template <class F, class... E>
void for_each_eos(const std::tuple<E...>& eos, F&& f) {
  std::size_t k = 0;
  std::apply([&](const E&... e) { (f(k++, e), ...); }, eos);
}
}  // namespace detail

/// Primitive state from q at area A: one EOS evaluation per phase. The status is invalid
/// (values unspecified) for A <= 0, non-finite input, a volume fraction alpha_k <= 0, a
/// partial mass A alpha_k rho_k <= 0, an EOS-invalid (rho, e), c^2 <= 0 or T <= 0. There is
/// no condition on the sign of p_k (PLAN.md D19, ADR 0019 §1; D27 ruling 4): a negative
/// pressure is admissible wherever the EOS is valid, e.g. for the stiffened gas down to
/// p > -p_inf, which its EOS status enforces.
template <class T, PhaseEos... E>
[[nodiscard]] state<T, sizeof...(E)> to_primitive(const eos_set<E...>& eos, const qvec<T, sizeof...(E)>& q,
                                                  real area) {
  constexpr std::size_t n = sizeof...(E);
  state<T, n> w{};
  w.area = area;
  bool ok = area > 0 && std::isfinite(area);
  for (const T& x : q) ok = ok && std::isfinite(val(x));
  if (!ok) {
    w.status = eos_status::invalid;
    return w;
  }
  T a0(1.0);
  for (std::size_t l = 1; l < n; ++l) {
    w.ph[l].alpha = q[index_alpha(l)];
    a0 = a0 - w.ph[l].alpha;
  }
  w.ph[0].alpha = a0;
  detail::for_each_eos(eos, [&](std::size_t k, const auto& ek) {
    if (w.status == eos_status::invalid) return;
    phase<T>& f = w.ph[k];
    const T& m0 = q[index_u(n, k, 0)];
    if (!(val(f.alpha) > 0) || !(val(m0) > 0)) {
      w.status = eos_status::invalid;
      return;
    }
    f.rho = m0 / (area * f.alpha);
    f.u = q[index_u(n, k, 1)] / m0;
    f.e = q[index_u(n, k, 2)] / m0 - 0.5 * f.u * f.u;
    const phase_thermo<T> t = thermo(ek, f.rho, f.e);
    w.status = worst(w.status, t.status);
    if (t.status == eos_status::invalid) return;
    f.p = t.p;
    f.c2 = t.c2;
    f.kappa = t.kappa;
    f.eps = t.eps;
    f.temp = t.temp;
    f.s = t.s;
    f.R = gas_constant_of(ek);
  });
  return w;
}

/// q from primitive data and the area (uses e(rho, p) of every phase).
template <PhaseEos... E>
[[nodiscard]] qvec<real, sizeof...(E)> to_conservative(const eos_set<E...>& eos,
                                                       const primitive_data<sizeof...(E)>& w, real area) {
  constexpr std::size_t n = sizeof...(E);
  qvec<real, n> q{};
  real a0 = 1;
  for (std::size_t l = 1; l < n; ++l) {
    q[index_alpha(l)] = w.alpha[l];
    a0 -= w.alpha[l];
  }
  detail::for_each_eos(eos, [&](std::size_t k, const auto& ek) {
    const real alpha = k == 0 ? a0 : w.alpha[k];
    const real e = ek.internal_energy(w.rho[k], w.p[k]);
    const real mass = area * alpha * w.rho[k];
    q[index_u(n, k, 0)] = mass;
    q[index_u(n, k, 1)] = mass * w.u[k];
    q[index_u(n, k, 2)] = mass * (e + 0.5 * w.u[k] * w.u[k]);
  });
  return q;
}

/// Physical flux (T2 Sect. 9.3): 0 in the alpha rows; per phase
/// (U_k1, U_k1 u_k + A alpha_k p_k, u_k (U_k2 + A alpha_k p_k)). No EOS evaluation.
template <class T, std::size_t n>
[[nodiscard]] qvec<T, n> flux(const state<T, n>& w, const qvec<T, n>& q) {
  qvec<T, n> f{};
  for (std::size_t l = 1; l < n; ++l) f[index_alpha(l)] = T(0.0);
  for (std::size_t k = 0; k < n; ++k) {
    const phase<T>& ph = w.ph[k];
    const T Ap = w.area * ph.alpha * ph.p;
    f[index_u(n, k, 0)] = q[index_u(n, k, 1)];
    f[index_u(n, k, 1)] = q[index_u(n, k, 1)] * ph.u + Ap;
    f[index_u(n, k, 2)] = ph.u * (q[index_u(n, k, 2)] + Ap);
  }
  return f;
}

/// Bound of the spectral radius without Dalton forces (T2 Prop. 5.2): max_k |u_k| + c_k.
/// It excludes the Dalton terms: for n >= 3 with Dalton forces the gas acoustic speed is
/// above c_k (729 against 598 m/s in T2 Prop. 3.7), so this is then below the spectral
/// radius and not an upper bound (D27 ruling 4 of "what this PR must change").
template <class T, std::size_t n>
[[nodiscard]] T max_speed(const state<T, n>& w) {
  T s(0.0);
  for (std::size_t k = 0; k < n; ++k) s = larger(s, abs_of(w.ph[k].u) + sqrt_of(w.ph[k].c2));
  return s;
}

/// Gas composition (T2 (3.1)): N = sum over gas phases of m_k R_k and x_k = m_k R_k / N.
/// x[0] is unused (0). For n <= 1 there is no gas phase.
template <class T, std::size_t n>
struct composition {
  T N{};
  std::array<T, n> x{};
};

template <class T, std::size_t n>
[[nodiscard]] composition<T, n> gas_composition(const state<T, n>& w) {
  composition<T, n> c{};
  c.N = T(0.0);
  for (std::size_t k = 1; k < n; ++k) c.N = c.N + w.ph[k].m() * w.ph[k].R;
  c.x[0] = T(0.0);
  for (std::size_t k = 1; k < n; ++k) c.x[k] = w.ph[k].m() * w.ph[k].R / c.N;
  return c;
}

/// Magnitudes U of the unknowns for the solver scaling of PLAN.md D17 (u_scale = 1/U):
/// phase k: A alpha_k rho_k (1, c_k, c_k^2) for mass, momentum and energy; volume fractions:
/// their own magnitude.
template <std::size_t n>
[[nodiscard]] qvec<real, n> unknown_magnitude(const state<real, n>& w) {
  qvec<real, n> U{};
  for (std::size_t l = 1; l < n; ++l) U[index_alpha(l)] = w.ph[l].alpha;
  for (std::size_t k = 0; k < n; ++k) {
    const real mass = w.area * w.ph[k].alpha * w.ph[k].rho;
    U[index_u(n, k, 0)] = mass;
    U[index_u(n, k, 1)] = mass * std::sqrt(w.ph[k].c2);
    U[index_u(n, k, 2)] = mass * w.ph[k].c2;
  }
  return U;
}

}  // namespace stdg::bn
