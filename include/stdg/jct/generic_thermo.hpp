#pragma once
// Port thermodynamics for an EOS without closed forms (P1, issue #166; ADR 0068 §4.2, T6 §9
// item 8). A model of jct::PortThermo (thermo.hpp) over a forward EOS of the euler::Eos family
// that also gives a temperature and an entropy (ThermalEos):
//
//   pressure(rho, rho e)        forward: p(rho, e) of the EOS
//   rho_e, enthalpy(rho, p)     e(rho, p): Newton in e on p(rho, e) = p
//   density_ph(p, h)            Newton in rho on p(rho, h - p/rho) = p (derivative c^2 > 0)
//   isentrope(rho, p)           s(rho, e(rho, p)): the label of the isentrope is the entropy
//   density_pk(p, s)            Newton in (rho, e) on p(rho, e) = p, s(rho, e) = s (det c^2/T)
//   sound_speed2(rho, p)        c^2 = p_rho + p p_e / rho^2 at (rho, e(rho, p))
//   stagnation_pressure(p,h,H)  p(H, s(p, h)): Newton in (rho, e) on s(rho, e) = s,
//                               e + p(rho, e)/rho = H, started at the static state
//
// Derivatives (exact first derivatives, D2): the value is computed in real arithmetic and lifted
// to the scalar type (dual, complex) with partials from the thermodynamic identities, so no
// derivative of a Newton iteration is taken:
//   T ds = de - p/rho^2 drho,  dh = T ds + dp/rho,  (dp/drho)_s = c^2,  (dp/ds)_rho = p_e T,
//   (dp0/dH)_s = rho0,  (dp0/ds)_H = -rho0 T0.
// c^2 needs the second partials of p, which eos_point carries. The temperature and the entropy
// enter only through their values (the identity gives their partials in (rho, e)).
//
// Real time (ADR 0052 §4, ADR 0053 §2, ADR 0063 §4): every inverse map is a counted loop.
// Limits (InverseLimits, path parameters listed in docs/solver.md, D24 §2): at most `newton`
// Newton steps, each with at most `halvings` step halvings; a step is taken only if it lowers
// the (scaled) residual and keeps the EOS status valid, and the iteration stops when no step
// does. Acceptance is the round-off test of the rows (|row| <= gamma_n times the sum of the
// magnitudes of its terms, n = eos_operation_count), so the limits cannot change what is
// accepted. At the bound, or when no admissible start exists, the map returns NaN: the port
// that uses it is `inadmissible` (port_point sets valid = false; a recoverable failure of the
// residual, D19), never an exception out of the map. Iteration counts are reported (stats()).
//
// Start values (review of #178, B1): every map starts from a point valid for its own
// arguments, built from the EOS's internal_energy(rho, p) (euler::Eos):
//   e(rho, p)       e0 = internal_energy(rho, p);
//   rho(p, h)       rho0 from a counted Newton in v = 1/rho on internal_energy(rho, p) + p v = h,
//                   started at the reference density;
//   (rho, e)(p, s)  rho0 from a counted Newton in ln rho on s(rho, internal_energy(rho, p)) = s,
//                   started at the reference density, e0 = internal_energy(rho0, p);
//   stagnation      its own static state.
// The fixed reference state (rho_ref, e_ref) is only the start of these start stages and the
// fallback when internal_energy gives no admissible point. The start stages only choose where the
// Newton iteration on the forward EOS begins; acceptance is the round-off test of the rows of
// the forward EOS. No warm start: every map is a function of its arguments only, so a residual
// does not depend on which trial states were evaluated before, and a restart reproduces a run
// bit for bit (ADR 0053 §4.5, ADR 0063 §5).
//
// Admissibility (D19): rho > 0 and finite values; an EOS status `invalid` anywhere in a map
// gives NaN, which the port and node kernels treat as inadmissible. No condition on the sign of p.
//
// Not here: rho(p, T) for the temperatures of reservoir, outflow and massflow statements. Its
// derivatives need the partials of T, which ThermalEos does not ask for; the density callbacks
// of NetworkOptions stay until then (ADR 0067 §2, issue #166).

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "stdg/core.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/jct/scalar.hpp"
#include "stdg/jct/thermo.hpp"
#include "stdg/solver/scaling.hpp"

namespace stdg::jct {

/// A forward EOS with a temperature and an entropy: T(rho, e) > 0 [K], s(rho, e) [J/(kg K)],
/// consistent with p through T ds = de - p/rho^2 drho.
template <class E>
concept ThermalEos = euler::Eos<E> && requires(const E& eos, real rho, real e) {
  { eos.temperature(rho, e) } -> std::convertible_to<real>;
  { eos.entropy(rho, e) } -> std::convertible_to<real>;
};

/// Limits of the inverse maps (path parameters, D24 §2; docs/solver.md).
struct InverseLimits {
  int newton = 50;    ///< Newton steps per map evaluation
  int halvings = 30;  ///< step halvings per Newton step
};

/// Iteration counts of the inverse maps since the last reset (diagnostics, ADR 0063 §4).
struct InverseStats {
  std::uint64_t calls = 0;       ///< map evaluations that iterated
  std::uint64_t iterations = 0;  ///< Newton steps in total
  int max_iterations = 0;        ///< largest count in one evaluation
  std::uint64_t failures = 0;    ///< evaluations that returned NaN
  [[nodiscard]] real mean() const noexcept {
    return calls > 0 ? static_cast<real>(iterations) / static_cast<real>(calls) : 0.0;
  }
};

template <ThermalEos E>
class GenericThermo {
public:
  /// `rho_ref`, `p_ref`: the reference state the start stages begin at, and the fallback start
  /// (inside the domain of the EOS; any state, e.g. the design point: the starts of the maps do
  /// not depend on it being close).
  GenericThermo(E eos, real rho_ref, real p_ref, InverseLimits limits = {}) : eos_(std::move(eos)), lim_(limits) {
    expects(rho_ref > 0 && std::isfinite(p_ref), "GenericThermo: reference state rho > 0, finite p");
    expects(lim_.newton >= 1 && lim_.halvings >= 0, "GenericThermo: limits");
    rho_ref_ = rho_ref;
    e_ref_ = eos_.internal_energy(rho_ref, p_ref);  // once, at construction (not in a frame)
    const auto P = eos_.pressure(rho_ref_, e_ref_);
    expects(P.status != euler::eos_status::invalid && std::isfinite(e_ref_),
            "GenericThermo: the reference state is outside the domain of the EOS");
  }

  [[nodiscard]] const E& eos() const noexcept { return eos_; }
  [[nodiscard]] const InverseLimits& limits() const noexcept { return lim_; }
  [[nodiscard]] const InverseStats& stats() const noexcept { return stats_; }
  void reset_stats() const noexcept { stats_ = {}; }
  /// Put back counters saved from stats() (EulerNetwork::set_slab_start, ADR 0083 §1).
  void restore_stats(const InverseStats& s) const noexcept { stats_ = s; }
  /// D17 operation count of one EOS evaluation (the round-off level of an accepted inverse).
  static constexpr long eos_operation_count = [] {
    if constexpr (requires { E::operation_count; }) {
      return static_cast<long>(E::operation_count);
    } else {
      return 64L;
    }
  }();
  /// D17 count of the node rows with these maps: the port kernel (120, network.hpp) plus about
  /// six maps of one EOS evaluation and its lift each.
  static constexpr long node_operation_count = 120 + 6 * (eos_operation_count + 16);

  // ---------------------------------------------------------------- the concept
  template <class T>
  [[nodiscard]] T pressure(const T& rho, const T& rho_e) const {
    const real r = val(rho), e = val(rho_e) / r;
    const auto P = point(r, e);
    if (!P.ok) return nan<T>();
    // p(rho, rho e): dp/drho = p_rho - p_e e/rho, dp/d(rho e) = p_e/rho.
    return lift2(P.p, P.p_rho - P.p_e * e / r, P.p_e / r, rho, rho_e);
  }
  template <class T>
  [[nodiscard]] T rho_e(const T& rho, const T& p) const {
    const real r = val(rho);
    const auto S = energy(r, val(p));
    if (!S.ok) return nan<T>();
    // rho e(rho, p): d/drho = e + rho de/drho = e - rho p_rho/p_e, d/dp = rho/p_e.
    return lift2(r * S.e, S.e - r * S.P.p_rho / S.P.p_e, r / S.P.p_e, rho, p);
  }
  template <class T>
  [[nodiscard]] T enthalpy(const T& rho, const T& p) const {
    const real r = val(rho), pv = val(p);
    const auto S = energy(r, pv);
    if (!S.ok) return nan<T>();
    // h = e + p/rho: dh/drho = -p_rho/p_e - p/rho^2, dh/dp = 1/p_e + 1/rho.
    return lift2(S.e + pv / r, -S.P.p_rho / S.P.p_e - pv / (r * r), 1 / S.P.p_e + 1 / r, rho, p);
  }
  template <class T>
  [[nodiscard]] T density_ph(const T& p, const T& h) const {
    const auto S = state_ph(val(p), val(h));
    if (!S.ok) return nan<T>();
    // G(rho; p, h) = p(rho, h - p/rho) - p: G_rho = c^2, G_h = p_e, G_p = -p_e/rho - 1.
    return lift2(S.rho, (1 + S.P.p_e / S.rho) / S.c2, -S.P.p_e / S.c2, p, h);
  }
  /// The label of the isentrope through (rho, p): the entropy s(rho, e(rho, p)).
  template <class T>
  [[nodiscard]] T isentrope(const T& rho, const T& p) const {
    const real r = val(rho);
    const auto S = energy(r, val(p));
    if (!S.ok) return nan<T>();
    const real Tk = eos_.temperature(r, S.e), s = eos_.entropy(r, S.e);
    if (!(Tk > 0) || !std::isfinite(s)) return nan<T>();
    const real c2 = sound2(r, S.P);
    // ds/dp|_rho = 1/(T p_e), ds/drho|_p = -c^2/(T p_e).
    return lift2(s, -c2 / (Tk * S.P.p_e), 1 / (Tk * S.P.p_e), rho, p);
  }
  template <class T>
  [[nodiscard]] T density_pk(const T& p, const T& s) const {
    const auto S = state_ps(val(p), val(s));
    if (!S.ok) return nan<T>();
    // (dp/drho)_s = c^2, (dp/ds)_rho = p_e T: drho/dp = 1/c^2, drho/ds = -p_e T/c^2.
    return lift2(S.rho, 1 / S.c2, -S.P.p_e * S.T / S.c2, p, s);
  }
  template <class T>
  [[nodiscard]] T sound_speed2(const T& rho, const T& p) const {
    const real r = val(rho);
    const auto S = energy(r, val(p));
    if (!S.ok) return nan<T>();
    const auto& P = S.P;
    const real c2 = sound2(r, P);
    if (!(c2 > 0) || !std::isfinite(c2)) return nan<T>();
    // c^2(rho, e) = p_rho + p p_e/rho^2 and its partials in (rho, e), then in (rho, p).
    const real r2 = r * r;
    const real c2_r = P.p_rhorho + (P.p_rho * P.p_e + P.p * P.p_rhoe) / r2 - 2 * P.p * P.p_e / (r2 * r);
    const real c2_e = P.p_rhoe + (P.p_e * P.p_e + P.p * P.p_ee) / r2;
    return lift2(c2, c2_r - c2_e * P.p_rho / P.p_e, c2_e / P.p_e, rho, p);
  }
  template <class T>
  [[nodiscard]] T stagnation_pressure(const T& p, const T& h, const T& H) const {
    const auto S0 = stagnation(val(p), val(h), val(H));
    if (!S0.ok) return nan<T>();
    // dp0 = rho0 dH - rho0 T0 ds, ds = dh/T - dp/(rho T).
    const real a = S0.rho0 * S0.T0;
    return lift3(S0.p0, a / (S0.rho * S0.T), -a / S0.T, S0.rho0, p, h, H);
  }
  template <class T>
  [[nodiscard]] bool admissible(const T& rho, const T& p) const {
    return finite_t(rho) && finite_t(p) && val(rho) > 0;
  }
  template <class T>
  [[nodiscard]] bool pressure_admissible(const T& p) const {
    return finite_t(p);
  }
  template <class T>
  [[nodiscard]] bool enthalpy_admissible(const T& h) const {
    return finite_t(h);
  }

  // ---------------------------------------------------------------- real kernels (public for tests)
  struct Point {
    real p = 0, p_rho = 0, p_e = 0, p_rhorho = 0, p_rhoe = 0, p_ee = 0;
    bool ok = false;
  };
  struct EnergyState {
    real e = 0;
    Point P;
    bool ok = false;
  };
  struct DensityState {
    real rho = 0, e = 0, c2 = 0, T = 0;
    Point P;
    bool ok = false;
  };
  struct StagnationState {
    real p0 = 0, rho0 = 0, T0 = 0, rho = 0, T = 0;
    bool ok = false;
  };

  /// The EOS at (rho, e), ok = status not invalid and finite.
  [[nodiscard]] Point point(real rho, real e) const {
    Point r;
    if (!(rho > 0) || !std::isfinite(e)) return r;
    const euler::eos_point P = eos_.pressure(rho, e);
    r = {P.p, P.p_rho, P.p_e, P.p_rhorho, P.p_rhoe, P.p_ee, false};
    r.ok = P.status != euler::eos_status::invalid && std::isfinite(P.p) && std::isfinite(P.p_rho) &&
           std::isfinite(P.p_e) && P.p_e != 0;
    return r;
  }

  /// e(rho, p): Newton in e from internal_energy(rho, p) (fallback e_ref).
  [[nodiscard]] EnergyState energy(real rho, real p) const {
    EnergyState S;
    if (!(rho > 0) || !std::isfinite(p)) return fail(S);
    real e = eos_.internal_energy(rho, p);
    Point P = point(rho, e);
    if (!P.ok) {
      e = e_ref_;
      P = point(rho, e);
    }
    if (!P.ok) return fail(S);
    auto F = [&](const Point& q) { return q.p - p; };
    real best = std::abs(F(P));
    int it = 0;
    for (; it < lim_.newton && best > 0; ++it) {
      const real de = F(P) / P.p_e;
      bool improved = false;
      real lam = 1;
      for (int k = 0; k <= lim_.halvings; ++k, lam *= 0.5) {
        const real en = e - lam * de;
        if (en == e) break;
        const Point Pn = point(rho, en);
        if (Pn.ok && std::abs(F(Pn)) < best) {
          e = en;
          P = Pn;
          best = std::abs(F(Pn));
          improved = true;
          break;
        }
      }
      if (!improved) break;
    }
    const real level = gam() * (std::abs(P.p) + std::abs(p) + std::abs(rho * P.p_rho) + std::abs(e * P.p_e));
    count(it);
    if (!(best <= level)) return fail(S);
    S = {e, P, true};
    return S;
  }

  /// (rho, e) at (p, h): Newton in rho on p(rho, h - p/rho) = p from the start stage.
  [[nodiscard]] DensityState state_ph(real p, real h) const {
    DensityState S;
    if (!std::isfinite(p) || !std::isfinite(h)) return fail(S);
    // Start: the density of the start stage (internal_energy(rho, p) + p/rho = h); else
    // rho_ref, else the density with the reference energy, p/(h - e_ref).
    int it0 = 0;
    real rho = start_ph(p, h, it0);
    Point P = point(rho, h - p / rho);
    if (!P.ok) {
      rho = rho_ref_;
      P = point(rho, h - p / rho);
    }
    if (!P.ok && (h - e_ref_) != 0 && p / (h - e_ref_) > 0) {
      rho = p / (h - e_ref_);
      P = point(rho, h - p / rho);
    }
    if (!P.ok) return fail(S);
    real best = std::abs(P.p - p);
    int it = 0;
    for (; it < lim_.newton && best > 0; ++it) {
      const real c2 = sound2(rho, P);
      if (!(c2 > 0) || !std::isfinite(c2)) break;
      const real dr = (P.p - p) / c2;
      bool improved = false;
      real lam = 1;
      for (int k = 0; k <= lim_.halvings; ++k, lam *= 0.5) {
        const real rn = rho - lam * dr;
        if (rn == rho) break;
        if (!(rn > 0)) continue;
        const Point Pn = point(rn, h - p / rn);
        if (Pn.ok && std::abs(Pn.p - p) < best) {
          rho = rn;
          P = Pn;
          best = std::abs(Pn.p - p);
          improved = true;
          break;
        }
      }
      if (!improved) break;
    }
    const real e = h - p / rho;
    const real level = gam() * (std::abs(P.p) + std::abs(p) + std::abs(rho * P.p_rho) +
                                std::abs(P.p_e) * (std::abs(h) + std::abs(p / rho)));
    count(it0 + it);
    const real c2 = sound2(rho, P);
    if (!(best <= level) || !(c2 > 0) || !std::isfinite(c2)) return fail(S);
    S.rho = rho;
    S.e = e;
    S.c2 = c2;
    S.P = P;
    S.T = eos_.temperature(rho, e);
    S.ok = true;
    return S;
  }

  /// (rho, e) at (p, s): Newton in (rho, e) on p(rho, e) = p, s(rho, e) = s from the reference.
  [[nodiscard]] DensityState state_ps(real p, real s) const {
    DensityState S;
    if (!std::isfinite(p) || !std::isfinite(s)) return fail(S);
    auto rows = [&](real rho, real e, const Point& P, real Tk, std::array<real, 2>& f, std::array<real, 2>& lev) {
      const real sv = eos_.entropy(rho, e);
      f = {P.p - p, sv - s};
      lev = {std::abs(P.p) + std::abs(p) + std::abs(rho * P.p_rho) + std::abs(e * P.p_e),
             std::abs(sv) + std::abs(s) + (std::abs(e) + std::abs(P.p / rho)) / Tk};
      return std::isfinite(sv);
    };
    auto merit = [](const std::array<real, 2>& f, const std::array<real, 2>& lev) {
      return std::abs(f[0]) / lev[0] + std::abs(f[1]) / lev[1];
    };
    // Start: the density of the start stage (s(rho, internal_energy(rho, p)) = s) with
    // e = internal_energy(rho, p); else the reference state.
    int it0 = 0;
    real rho = start_ps(p, s, it0), e = eos_.internal_energy(rho, p);
    Point P = point(rho, e);
    real Tk = eos_.temperature(rho, e);
    std::array<real, 2> f{}, lev{};
    if (!P.ok || !(Tk > 0) || !rows(rho, e, P, Tk, f, lev)) {
      rho = rho_ref_;
      e = e_ref_;
      P = point(rho, e);
      Tk = eos_.temperature(rho, e);
      if (!P.ok || !(Tk > 0) || !rows(rho, e, P, Tk, f, lev)) return fail(S);
    }
    real best = merit(f, lev);
    int it = 0;
    for (; it < lim_.newton && best > 0; ++it) {
      // J = [[p_rho, p_e], [-p/(rho^2 T), 1/T]], det = c^2/T.
      const real a = P.p_rho, b = P.p_e, c = -P.p / (rho * rho * Tk), d = 1 / Tk;
      const real det = a * d - b * c;
      if (!(std::abs(det) > 0) || !std::isfinite(det)) break;
      const real dr = (f[0] * d - b * f[1]) / det, de = (a * f[1] - c * f[0]) / det;
      bool improved = false;
      real lam = 1;
      for (int k = 0; k <= lim_.halvings; ++k, lam *= 0.5) {
        const real rn = rho - lam * dr, en = e - lam * de;
        if (rn == rho && en == e) break;
        if (!(rn > 0)) continue;
        const Point Pn = point(rn, en);
        if (!Pn.ok) continue;
        const real Tn = eos_.temperature(rn, en);
        std::array<real, 2> fn{}, ln{};
        if (!(Tn > 0) || !rows(rn, en, Pn, Tn, fn, ln)) continue;
        const real mn = merit(fn, ln);
        if (mn < best) {
          rho = rn;
          e = en;
          P = Pn;
          Tk = Tn;
          f = fn;
          lev = ln;
          best = mn;
          improved = true;
          break;
        }
      }
      if (!improved) break;
    }
    count(it0 + it);
    const real g = gam();
    const real c2 = sound2(rho, P);
    if (!(std::abs(f[0]) <= g * lev[0]) || !(std::abs(f[1]) <= g * lev[1]) || !(c2 > 0) || !std::isfinite(c2))
      return fail(S);
    S.rho = rho;
    S.e = e;
    S.c2 = c2;
    S.T = Tk;
    S.P = P;
    S.ok = true;
    return S;
  }

  /// p0 = p(H, s(p, h)): the static state by state_ph, then Newton in (rho, e) on
  /// s(rho, e) = s, e + p(rho, e)/rho = H from the static state.
  [[nodiscard]] StagnationState stagnation(real p, real h, real H) const {
    StagnationState R;
    const auto st = state_ph(p, h);
    if (!st.ok || !(st.T > 0) || !std::isfinite(H)) return fail(R);
    const real s = eos_.entropy(st.rho, st.e);
    if (!std::isfinite(s)) return fail(R);
    auto rows = [&](real rho, real e, const Point& P, real Tk, std::array<real, 2>& f, std::array<real, 2>& lev) {
      const real sv = eos_.entropy(rho, e);
      f = {sv - s, e + P.p / rho - H};
      lev = {std::abs(sv) + std::abs(s) + (std::abs(e) + std::abs(P.p / rho)) / Tk,
             std::abs(e) + std::abs(P.p / rho) + std::abs(H) + std::abs(P.p_rho) + std::abs(e * P.p_e / rho)};
      return std::isfinite(sv);
    };
    auto merit = [](const std::array<real, 2>& f, const std::array<real, 2>& lev) {
      return std::abs(f[0]) / lev[0] + std::abs(f[1]) / lev[1];
    };
    real rho = st.rho, e = st.e, Tk = st.T;
    Point P = st.P;
    std::array<real, 2> f{}, lev{};
    if (!rows(rho, e, P, Tk, f, lev)) return fail(R);
    real best = merit(f, lev);
    int it = 0;
    for (; it < lim_.newton && best > 0; ++it) {
      // J = [[-p/(rho^2 T), 1/T], [p_rho/rho - p/rho^2, 1 + p_e/rho]].
      const real a = -P.p / (rho * rho * Tk), b = 1 / Tk, c = P.p_rho / rho - P.p / (rho * rho), d = 1 + P.p_e / rho;
      const real det = a * d - b * c;
      if (!(std::abs(det) > 0) || !std::isfinite(det)) break;
      const real dr = (f[0] * d - b * f[1]) / det, de = (a * f[1] - c * f[0]) / det;
      bool improved = false;
      real lam = 1;
      for (int k = 0; k <= lim_.halvings; ++k, lam *= 0.5) {
        const real rn = rho - lam * dr, en = e - lam * de;
        if (rn == rho && en == e) break;
        if (!(rn > 0)) continue;
        const Point Pn = point(rn, en);
        if (!Pn.ok) continue;
        const real Tn = eos_.temperature(rn, en);
        std::array<real, 2> fn{}, ln{};
        if (!(Tn > 0) || !rows(rn, en, Pn, Tn, fn, ln)) continue;
        const real mn = merit(fn, ln);
        if (mn < best) {
          rho = rn;
          e = en;
          P = Pn;
          Tk = Tn;
          f = fn;
          lev = ln;
          best = mn;
          improved = true;
          break;
        }
      }
      if (!improved) break;
    }
    count(it);
    const real g = gam();
    if (!(std::abs(f[0]) <= g * lev[0]) || !(std::abs(f[1]) <= g * lev[1])) return fail(R);
    R = {P.p, rho, Tk, st.rho, st.T, true};
    return R;
  }

private:
  /// A counted Newton iteration with step halving on a scalar x for g(x) = 0, g returning
  /// {value, derivative, ok}; a step is taken only if it lowers |g| at an ok point. Returns the
  /// best x (the start if no step was taken); `it` counts the steps.
  template <class G>
  [[nodiscard]] real newton1(real x, G&& g, int& it) const {
    auto v = g(x);
    if (!(v[2] > 0)) return x;
    real best = std::abs(v[0]);
    for (it = 0; it < lim_.newton && best > 0; ++it) {
      if (!(std::abs(v[1]) > 0) || !std::isfinite(v[1])) break;
      const real dx = v[0] / v[1];
      bool improved = false;
      real lam = 1;
      for (int k = 0; k <= lim_.halvings; ++k, lam *= 0.5) {
        const real xn = x - lam * dx;
        if (xn == x) break;
        const auto vn = g(xn);
        if (vn[2] > 0 && std::abs(vn[0]) < best) {
          x = xn;
          v = vn;
          best = std::abs(vn[0]);
          improved = true;
          break;
        }
      }
      if (!improved) break;
    }
    return x;
  }
  /// Start density of rho(p, h): Newton in v = 1/rho on internal_energy(rho, p) + p v - h
  /// (exact in one step for the stiffened gas), from 1/rho_ref.
  [[nodiscard]] real start_ph(real p, real h, int& it) const {
    const real v = newton1(
        1 / rho_ref_,
        [&](real x) {
          if (!(x > 0)) return std::array<real, 3>{0, 0, 0};
          const real r = 1 / x, e = eos_.internal_energy(r, p);
          const Point P = point(r, e);
          if (!P.ok) return std::array<real, 3>{0, 0, 0};
          // dh/dv at fixed p = rho^2 p_rho/p_e + p.
          return std::array<real, 3>{e + p * x - h, r * r * P.p_rho / P.p_e + p, 1};
        },
        it);
    return 1 / v;
  }
  /// Start density of (rho, e)(p, s): Newton in x = ln rho on s(rho, internal_energy(rho, p)) - s
  /// (exact in one step for the stiffened gas), from ln rho_ref.
  [[nodiscard]] real start_ps(real p, real s, int& it) const {
    const real x = newton1(
        std::log(rho_ref_),
        [&](real y) {
          const real r = std::exp(y), e = eos_.internal_energy(r, p);
          const Point P = point(r, e);
          if (!P.ok) return std::array<real, 3>{0, 0, 0};
          const real Tk = eos_.temperature(r, e), sv = eos_.entropy(r, e), c2 = sound2(r, P);
          if (!(Tk > 0) || !std::isfinite(sv) || !(c2 > 0)) return std::array<real, 3>{0, 0, 0};
          // ds/d(ln rho) at fixed p = -rho c^2/(T p_e).
          return std::array<real, 3>{sv - s, -r * c2 / (Tk * P.p_e), 1};
        },
        it);
    return std::exp(x);
  }
  [[nodiscard]] static real gam() noexcept { return solver::rounding_bound(eos_operation_count); }
  [[nodiscard]] static real sound2(real rho, const Point& P) noexcept { return P.p_rho + P.p * P.p_e / (rho * rho); }
  template <class T>
  [[nodiscard]] static T nan() {
    return T(std::numeric_limits<real>::quiet_NaN());
  }
  template <class S>
  S& fail(S& s) const {
    s.ok = false;
    ++stats_.failures;
    return s;
  }
  void count(int it) const noexcept {
    if (it == 0) return;
    ++stats_.calls;
    stats_.iterations += static_cast<std::uint64_t>(it);
    stats_.max_iterations = std::max(stats_.max_iterations, it);
  }
  /// F(x, y, z) from its value and partials at (val(x), val(y), val(z)).
  template <class T>
  [[nodiscard]] static T lift3(real f, real fx, real fy, real fz, const T& x, const T& y, const T& z) {
    if constexpr (std::is_same_v<T, real>) {
      (void)fx, (void)fy, (void)fz, (void)x, (void)y, (void)z;
      return f;
    } else {
      return T(f) + fx * (x - T(val(x))) + fy * (y - T(val(y))) + fz * (z - T(val(z)));
    }
  }

  E eos_;
  InverseLimits lim_;
  real rho_ref_ = 1, e_ref_ = 0;
  mutable InverseStats stats_{};
};

}  // namespace stdg::jct
