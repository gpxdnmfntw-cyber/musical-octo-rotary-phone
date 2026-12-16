#pragma once
// Entropy and relaxation sources of the n-phase Baer-Nunziato model. Owner: WP-BN (issue #80).
// Theory: T2 Sect. 3.2 (mixing entropy), Def. 4.1, Props. 4.2-4.5, Def. 2.9 (trace-liquid
// lock), Sect. 9.5, 9.7.
//
// Entropy per unit length (T2 Sect. 4.1):
//   S(q) = A sum_k m_k s_k - A sum_{j in G} m_j R_j ln x_j,      m_k = alpha_k rho_k,
// entropy flux A sum_k m_k s_k u_k + A sum_G sigma_j m_j u_j with sigma_j = -R_j ln x_j.
//
// Relaxation S(q) (T2 Sect. 9.5): for every phase pair k < l the elementary processes
//   pressure   xi = K^P (p_k - p_l)       alpha_k += xi,  (mE)_k -= pi xi
//   velocity   f  = K^U (u_l - u_k)       (mu)_k += f,    (mE)_k += V f
//   heat       Q  = K^T (T_l - T_k)       (mE)_k += Q
// and, for water/steam only (k = 0 liquid, l = 1 steam; D5: no non-condensable mass transfer),
//   mass       Gamma = K^G X^G            m_0 += Gamma, (mu)_0 += U Gamma,
//                                         (mE)_0 += (e_I + U^2/2) Gamma,
// with phase l receiving the opposite, the temperature-weighted interface values
// phi_kl = (T_l phi_k + T_k phi_l)/(T_k + T_l) for pi (p), V and U (u), e_I (h), and the
// affinity (T2 (4.4)) with the mixing term sigma_1 = -R_1 ln x_1 (partial-pressure
// saturation, T2 Prop. 3.3). Every rate is its coefficient times its own affinity up to a
// positive weight, so the entropy production is a sum of non-negative terms (T2 Prop. 4.3).
//
// Rate coefficients (T2 Prop. 4.5): K = kappa alpha_k alpha_l with constant kappa (the
// verification closure of PLAN.md D5; correlations are L5b). For gas pairs:
//  * Maxwell-Stefan drag K^U += (sum_G alpha_k p_k) x_j x_j' / D_jj' when a binary
//    diffusivity D_jj' > 0 is given (velocity part of (M1));
//  * the trace-liquid lock (T2 Def. 2.9, part of the model for n >= 3; mandatory unless
//    switched off explicitly, D27):
//      K^P += alpha_j alpha_j' omega / (tau_star Z),  Z = alpha_j' rho_j c_j^2 + alpha_j rho_j' c_j'^2,
//      K^U += omega m_j m_j' / (tau_star (m_j + m_j')),
//      omega = (alpha_star / abar) exp(-abar / alpha_star),
//      abar  = alpha_min + ((alpha_0 - alpha_min) + sqrt((alpha_0 - alpha_min)^2 + alpha_min^2))/2.
// The alpha rows are per unit volume; the U rows are multiplied by A.

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

#include "stdg/bn/scalar.hpp"
#include "stdg/bn/state.hpp"
#include "stdg/core.hpp"

namespace stdg::bn {

/// Relaxation closure with constant alpha-scaled coefficients. Only entries [k][l] with
/// k < l are read.
template <std::size_t n>
struct relaxation {
  using table = std::array<std::array<real, n>, n>;
  table kappa_p{};      ///< pressure, 1/(Pa s)
  table kappa_u{};      ///< velocity (drag), kg/(m^3 s)
  table kappa_t{};      ///< heat, W/(m^3 K)
  real kappa_g = 0;     ///< water/steam mass transfer, kg^2 K/(J m^3 s)
  table diffusivity{};  ///< gas-gas binary diffusivity D_jj', m^2/s; 0: no Maxwell-Stefan drag
  /// Trace-liquid lock (T2 Def. 2.9), part of the model for n >= 3 (D27, ADR 0027 ruling 5).
  /// alpha_star: liquid fraction below which the liquid no longer separates the gases (T2
  /// default 1e-2). tau_star: lock time, a declared model input, ONE value per case (not per
  /// slab), set by the case setup from the design rule (M4) with equality, e.g. with
  /// trace_liquid_frequency. For n >= 3, tau_star <= 0 is an input error unless the lock is
  /// switched off explicitly with lock_off, which is then written to the result
  /// (source_result::lock_off, monitor::lock_off). lock_off together with tau_star > 0 is an
  /// input error as well (ambiguous). No effect for n <= 2.
  real alpha_star = 1e-2;
  real tau_star = 0;
  bool lock_off = false;
  /// alpha_min: residual volume fraction, a declared model input (PLAN.md D19, ADR 0019 §4)
  /// with default u^(1/3) = cbrt(machine epsilon) ~ 6.06e-6; used by the smooth floor of the
  /// lock weight and reported by monitors(w, rel). alpha_min <= 0 is an input error.
  real alpha_min = std::cbrt(std::numeric_limits<real>::epsilon());

  /// True iff the lock acts: n >= 3 and not switched off.
  [[nodiscard]] constexpr bool lock_active() const noexcept { return n >= 3 && !lock_off; }

  /// Throws stdg::contract_violation for an input error (D27 rulings 5 and 2 of "what this PR
  /// must change"): alpha_min <= 0 or not finite, alpha_star <= 0, and for n >= 3 a lock
  /// that is neither declared (tau_star > 0) nor explicitly switched off (lock_off), or both.
  void validate() const {
    expects(std::isfinite(alpha_min) && alpha_min > 0, "bn::relaxation: alpha_min must be > 0 (D19)");
    expects(std::isfinite(alpha_star) && alpha_star > 0, "bn::relaxation: alpha_star must be > 0");
    if constexpr (n >= 3) {
      expects(lock_off || (std::isfinite(tau_star) && tau_star > 0),
              "bn::relaxation: n >= 3 needs tau_star > 0 (one value per case, rule (M4)) or lock_off");
      expects(!(lock_off && tau_star > 0), "bn::relaxation: lock_off and tau_star > 0 both set");
    }
  }

  /// The same coefficient for every pair.
  static constexpr table uniform(real v) {
    table t{};
    for (auto& row : t)
      for (auto& x : row) x = v;
    return t;
  }
};

/// omega(alpha_0) of the lock (T2 Def. 2.9); positive for every real alpha_0 if alpha_min > 0,
/// and bounded by about alpha_star / alpha_min (alpha_0 -> -inf: abar -> alpha_min).
template <class T>
[[nodiscard]] T lock_weight(const T& alpha0, real alpha_star, real alpha_min) {
  const T d = alpha0 - alpha_min;
  const T abar = alpha_min + 0.5 * (d + sqrt_of(d * d + alpha_min * alpha_min));
  return (alpha_star / abar) * exp_of(-(abar / alpha_star));
}

/// Frequency of the trace-liquid mode at alpha_0 = alpha_star for the composition gradient
/// g_max (T2 Prop. 2.8(b)); the design rule (M4) asks tau_star <= min(D_h / c_g, 1 / this).
/// For the case setup: tau_star is one value per case (D27), not recomputed per slab.
template <std::size_t n>
[[nodiscard]] real trace_liquid_frequency(const state<real, n>& w, real g_max, real alpha_star) {
  real sum = 0;
  for (std::size_t k = 1; k < n; ++k) sum += w.ph[k].rho * w.ph[k].c2 / w.ph[k].alpha;
  return g_max * std::sqrt(sum / (alpha_star * w.ph[0].rho));
}

/// Mixing potentials sigma_k = -R_k ln x_k of the gas phases (sigma_0 = 0).
template <class T, std::size_t n>
[[nodiscard]] std::array<T, n> mixing_potential(const state<T, n>& w) {
  std::array<T, n> sigma{};
  sigma[0] = T(0.0);
  if (n >= 2) {
    const composition<T, n> c = gas_composition(w);
    for (std::size_t k = 1; k < n; ++k) sigma[k] = -(w.ph[k].R * log_of(c.x[k]));
  }
  return sigma;
}

/// Total entropy per unit length, including the mixing entropy of the gas phases.
template <class T, std::size_t n>
[[nodiscard]] T entropy(const state<T, n>& w) {
  const std::array<T, n> sigma = mixing_potential(w);
  T S(0.0);
  for (std::size_t k = 0; k < n; ++k) S = S + w.ph[k].m() * (w.ph[k].s + sigma[k]);
  return w.area * S;
}

/// Entropy flux A sum_k m_k (s_k + sigma_k) u_k.
template <class T, std::size_t n>
[[nodiscard]] T entropy_flux(const state<T, n>& w) {
  const std::array<T, n> sigma = mixing_potential(w);
  T F(0.0);
  for (std::size_t k = 0; k < n; ++k) F = F + w.ph[k].m() * (w.ph[k].s + sigma[k]) * w.ph[k].u;
  return w.area * F;
}

/// dS/dq (T2 Lemma 9.1 plus sigma_j on the gas mass components).
template <class T, std::size_t n>
[[nodiscard]] qvec<T, n> entropy_gradient(const state<T, n>& w) {
  const std::array<T, n> sigma = mixing_potential(w);
  qvec<T, n> v{};
  const phase<T>& f = w.ph[0];
  for (std::size_t l = 1; l < n; ++l)
    v[index_alpha(l)] = w.area * (w.ph[l].p / w.ph[l].temp - f.p / f.temp);
  for (std::size_t k = 0; k < n; ++k) {
    const phase<T>& ph = w.ph[k];
    v[index_u(n, k, 0)] = (0.5 * ph.u * ph.u - ph.g()) / ph.temp + sigma[k];
    v[index_u(n, k, 1)] = -(ph.u / ph.temp);
    v[index_u(n, k, 2)] = 1.0 / ph.temp;
  }
  return v;
}

template <class T, std::size_t n>
struct source_result {
  qvec<T, n> s{};   ///< S(q)
  T production{};   ///< entropy production per unit length, sum of rate x affinity (>= 0)
  bool lock_off = false;  ///< n >= 3 and the trace-liquid lock switched off by the input option
};

/// Relaxation source and its entropy production. No EOS evaluation. Throws for an invalid
/// relaxation input (relaxation::validate).
template <class T, std::size_t n>
[[nodiscard]] source_result<T, n> relaxation_source(const state<T, n>& w, const relaxation<n>& rel) {
  rel.validate();
  source_result<T, n> out{};
  out.lock_off = n >= 3 && rel.lock_off;
  for (auto& x : out.s) x = T(0.0);
  out.production = T(0.0);
  if (n < 2) return out;
  const real A = w.area;
  std::array<T, n> dalpha{}, dmass{}, dmom{}, den{};
  for (std::size_t k = 0; k < n; ++k) dalpha[k] = dmass[k] = dmom[k] = den[k] = T(0.0);
  T prod(0.0);

  const bool lock = rel.lock_active();
  T omega(0.0);
  if (lock) omega = lock_weight(w.ph[0].alpha, rel.alpha_star, rel.alpha_min);
  const composition<T, n> comp = gas_composition(w);
  T pg(0.0);  // sum_G alpha_k p_k
  for (std::size_t k = 1; k < n; ++k) pg = pg + w.ph[k].alpha * w.ph[k].p;

  for (std::size_t k = 0; k < n; ++k)
    for (std::size_t l = k + 1; l < n; ++l) {
      const phase<T>& a = w.ph[k];
      const phase<T>& b = w.ph[l];
      const T aa = a.alpha * b.alpha;
      T KP = rel.kappa_p[k][l] * aa;
      T KU = rel.kappa_u[k][l] * aa;
      const T KT = rel.kappa_t[k][l] * aa;
      if (k >= 1) {
        if (lock) {
          const T Z = b.alpha * a.rho * a.c2 + a.alpha * b.rho * b.c2;
          KP = KP + aa * omega / (rel.tau_star * Z);
          const T mk = a.m(), ml = b.m();
          KU = KU + omega * mk * ml / (rel.tau_star * (mk + ml));
        }
        if (rel.diffusivity[k][l] > 0) KU = KU + pg * comp.x[k] * comp.x[l] / rel.diffusivity[k][l];
      }
      const T Ts = a.temp + b.temp;
      const T xi = KP * (a.p - b.p);
      const T pi = (b.temp * a.p + a.temp * b.p) / Ts;
      const T f = KU * (b.u - a.u);
      const T V = (b.temp * a.u + a.temp * b.u) / Ts;
      const T Q = KT * (b.temp - a.temp);
      dalpha[k] = dalpha[k] + xi;
      dalpha[l] = dalpha[l] - xi;
      dmom[k] = dmom[k] + f;
      dmom[l] = dmom[l] - f;
      const T de = V * f - pi * xi + Q;
      den[k] = den[k] + de;
      den[l] = den[l] - de;
      prod = prod + xi * ((a.p - pi) / a.temp - (b.p - pi) / b.temp) +
             f * ((V - a.u) / a.temp - (V - b.u) / b.temp) + Q * (1.0 / a.temp - 1.0 / b.temp);
    }
  if (rel.kappa_g > 0) {
    const phase<T>& a = w.ph[0];
    const phase<T>& b = w.ph[1];
    const T Ts = a.temp + b.temp;
    const T eI = (b.temp * a.h() + a.temp * b.h()) / Ts;
    const T U = (b.temp * a.u + a.temp * b.u) / Ts;
    const T sigma1 = -(b.R * log_of(comp.x[1]));
    const T X = (eI + 0.5 * (U - a.u) * (U - a.u) - a.g()) / a.temp -
                (eI + 0.5 * (U - b.u) * (U - b.u) - b.g()) / b.temp - sigma1;
    const T G = rel.kappa_g * a.alpha * b.alpha * X;
    dmass[0] = dmass[0] + G;
    dmass[1] = dmass[1] - G;
    dmom[0] = dmom[0] + U * G;
    dmom[1] = dmom[1] - U * G;
    const T de = (eI + 0.5 * U * U) * G;
    den[0] = den[0] + de;
    den[1] = den[1] - de;
    prod = prod + G * X;
  }
  for (std::size_t l = 1; l < n; ++l) out.s[index_alpha(l)] = dalpha[l];
  for (std::size_t k = 0; k < n; ++k) {
    out.s[index_u(n, k, 0)] = A * dmass[k];
    out.s[index_u(n, k, 1)] = A * dmom[k];
    out.s[index_u(n, k, 2)] = A * den[k];
  }
  out.production = A * prod;
  return out;
}

}  // namespace stdg::bn
