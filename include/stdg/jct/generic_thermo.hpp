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
// the (scaled) residual and keeps the EOS status valid. Acceptance is the round-off test of the
// rows (|row| <= gamma_n times the sum of the magnitudes of its terms, n = eos_operation_count),
// tested at every iterate: a loop ends at the first iterate that passes (ADR 0088 §2.1, J1) or
// when no step lowers the residual, so no evaluation is made on an accepted iterate and the limits
// cannot change what is accepted. At the bound, or when no admissible start exists, the map returns
// NaN: the port that uses it is `inadmissible` (port_point sets valid = false; a recoverable
// failure of the residual, D19), never an exception out of the map. Iteration counts are reported
// (stats(): iterations, forward EOS points, evaluations by kind, line-search failures). The start
// stages (newton1) had no test before J1; theirs (the round-off of their row or of the step in x) is
// new and acts on a start only, the map's own test decides.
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
// the forward EOS.
//
// Inside one residual evaluation (ADR 0088 §2.2, §2.3, §3; J1, #186) the port kernel asks for each
// state once: trace() gives p, c^2 (and e) at the pipe trace, static_ph() / static_pk() the static
// state of the star (rho, e, c^2, T, s), from which h, c^2 and the stagnation pressure follow
// without a second solve; and the maps may start from a point the residual holds (the node density
// for rho(p, h), the trace state for rho(p, s)). The start stages are the fallback when that start
// is not admissible or its iteration is not accepted. Every map is a function of its arguments
// only: nothing is carried from one evaluation to the next, so a residual does not depend on which
// trial states were evaluated before, and a restart reproduces a run bit for bit (ADR 0053 §4.5,
// ADR 0063 §5).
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
enum class MapKind : std::size_t { energy = 0, density_ph = 1, density_ps = 2, stagnation = 3 };

struct InverseStats {
  std::uint64_t calls = 0;       ///< map evaluations that iterated
  std::uint64_t iterations = 0;  ///< Newton steps in total
  int max_iterations = 0;        ///< largest count in one evaluation
  std::uint64_t failures = 0;    ///< evaluations that returned NaN
  std::uint64_t eos_points = 0;  ///< forward EOS points evaluated (pressure and its partials)
  std::uint64_t line_search_failures = 0;  ///< loops that ended because no step lowered the residual
  /// Map evaluations by kind (ADR 0088 §2.4): e(rho, p), rho(p, h), (rho, e)(p, s), stagnation.
  std::array<std::uint64_t, 4> by_kind{};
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
    const real c2 = sound2(r, S.P);
    if (!(c2 > 0) || !std::isfinite(c2)) return nan<T>();
    return sound_speed2_lift(r, S.P, rho, p);
  }
  template <class T>
  [[nodiscard]] T stagnation_pressure(const T& p, const T& h, const T& H) const {
    const auto S0 = stagnation(val(p), val(h), val(H));
    if (!S0.ok) return nan<T>();
    // dp0 = rho0 dH - rho0 T0 ds, ds = dh/T - dp/(rho T).
    const real a = S0.rho0 * S0.T0;
    return lift3(S0.p0, a / (S0.rho * S0.T), -a / S0.T, S0.rho0, p, h, H);
  }
  // ---------------------------------------------------------------- types of the real kernels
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
    real s = std::numeric_limits<real>::quiet_NaN();  ///< entropy, if the map computed it (state_ps)
    Point P;
    bool ok = false;
  };
  struct StagnationState {
    real p0 = 0, rho0 = 0, T0 = 0, rho = 0, T = 0;
    bool ok = false;
  };

  /// The EOS at the pipe trace (rho, rho e): p, c^2 and the point (no iteration).
  template <class T>
  struct Trace {
    T p, c2;
    real e = 0;
    Point P;
    bool ok = false;
  };
  /// The static state at (p, h) or (p, s) with its lifted density.
  template <class T>
  struct Static {
    T rho;
    DensityState S;
    real s = std::numeric_limits<real>::quiet_NaN();  ///< entropy of the state, NaN if not known (static_ph)
  };

  // ---------------------------------------------------------------- one static state per port point
  // The port kernel (port.hpp) asks for the same thermodynamic state several times: the pipe trace
  // (p, c^2, s), and the static state of the star (rho_hat, e, c^2, T, s) for rho(p, h) or rho(p, s),
  // h, c^2 and the stagnation pressure. Here each is computed once and handed on (reuse inside one
  // residual evaluation, ADR 0088 §2.2); every function is of its arguments only. The starts are
  // the points the residual holds (the pipe trace, the node density, ADR 0088 §2.3), with the start
  // stages as the fallback; acceptance is the round-off test of the rows, as everywhere.
  template <class T>
  [[nodiscard]] Trace<T> trace(const T& rho, const T& rho_e, bool with_c2 = true) const {
    Trace<T> t;
    const real r = val(rho), e = val(rho_e) / r;
    const Point P = point(r, e);
    if (!P.ok) {
      t.p = t.c2 = nan<T>();
      return t;
    }
    t.e = e;
    t.P = P;
    t.p = lift2(P.p, P.p_rho - P.p_e * e / r, P.p_e / r, rho, rho_e);
    t.c2 = with_c2 ? sound_speed2_lift(r, P, rho, t.p) : T(sound2(r, P));  // c^2 of a node trace is unused
    t.ok = true;
    return t;
  }
  /// The entropy label of the isentrope through the trace state (as isentrope(rho, p)).
  template <class T>
  [[nodiscard]] T isentrope(const T& rho, const Trace<T>& t) const {
    if (!t.ok) return nan<T>();
    const real r = val(rho), Tk = eos_.temperature(r, t.e), s = eos_.entropy(r, t.e);
    if (!(Tk > 0) || !std::isfinite(s)) return nan<T>();
    const real c2 = sound2(r, t.P);
    return lift2(s, -c2 / (Tk * t.P.p_e), 1 / (Tk * t.P.p_e), rho, t.p);
  }
  /// h(rho, p) at the trace state (the energy is known: no solve for e(rho, p)).
  template <class T>
  [[nodiscard]] T enthalpy(const T& rho, const Trace<T>& t) const {
    if (!t.ok) return nan<T>();
    const real r = val(rho), pv = val(t.p);
    return lift2(t.e + pv / r, -t.P.p_rho / t.P.p_e - pv / (r * r), 1 / t.P.p_e + 1 / r, rho, t.p);
  }
  /// rho(p, h) with its static state; `rho_hint` > 0: the density the Newton iteration starts at.
  template <class T>
  [[nodiscard]] Static<T> static_ph(const T& p, const T& h, real rho_hint = 0) const {
    Static<T> r;
    r.S = state_ph(val(p), val(h), rho_hint);
    if (!r.S.ok) {
      r.rho = nan<T>();
      return r;
    }
    const auto& S = r.S;
    r.rho = lift2(S.rho, (1 + S.P.p_e / S.rho) / S.c2, -S.P.p_e / S.c2, p, h);
    return r;
  }
  /// rho(p, s) with its static state; `rho_hint`, `e_hint`: the point the iteration starts at.
  template <class T>
  [[nodiscard]] Static<T> static_pk(const T& p, const T& s, real rho_hint = 0, real e_hint = 0) const {
    Static<T> r;
    r.S = state_ps(val(p), val(s), rho_hint, e_hint);
    if (!r.S.ok) {
      r.rho = nan<T>();
      return r;
    }
    const auto& S = r.S;
    r.s = S.s;
    r.rho = lift2(S.rho, 1 / S.c2, -S.P.p_e * S.T / S.c2, p, s);
    return r;
  }
  /// h(rho, p) at the static state (rho = st.rho, p the pressure of the state).
  template <class T>
  [[nodiscard]] T enthalpy(const Static<T>& st, const T& p) const {
    if (!st.S.ok) return nan<T>();
    const real r = st.S.rho, pv = val(p);
    return lift2(st.S.e + pv / r, -st.S.P.p_rho / st.S.P.p_e - pv / (r * r), 1 / st.S.P.p_e + 1 / r, st.rho, p);
  }
  /// c^2(rho, p) at the static state.
  template <class T>
  [[nodiscard]] T sound_speed2(const Static<T>& st, const T& p) const {
    if (!st.S.ok) return nan<T>();
    const real c2 = sound2(st.S.rho, st.S.P);
    if (!(c2 > 0) || !std::isfinite(c2)) return nan<T>();
    return sound_speed2_lift(st.S.rho, st.S.P, st.rho, p);
  }
  /// p0 = p(H, s) of the static state at (p, h) (as stagnation_pressure(p, h, H), which solves
  /// that state again).
  template <class T>
  [[nodiscard]] T stagnation_pressure(const Static<T>& st, const T& p, const T& h, const T& H) const {
    const auto S0 = stagnation(st.S, st.s, val(H));
    if (!S0.ok) return nan<T>();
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
  /// The EOS at (rho, e), ok = status not invalid and finite.
  [[nodiscard]] Point point(real rho, real e) const {
    Point r;
    if (!(rho > 0) || !std::isfinite(e)) return r;
    ++stats_.eos_points;
    const euler::eos_point P = eos_.pressure(rho, e);
    r = {P.p, P.p_rho, P.p_e, P.p_rhorho, P.p_rhoe, P.p_ee, false};
    r.ok = P.status != euler::eos_status::invalid && std::isfinite(P.p) && std::isfinite(P.p_rho) &&
           std::isfinite(P.p_e) && P.p_e != 0;
    return r;
  }

  /// e(rho, p): Newton in e from internal_energy(rho, p) (fallback e_ref). Stops at the first
  /// iterate that passes the round-off test of the row p(rho, e) = p.
  [[nodiscard]] EnergyState energy(real rho, real p) const {
    EnergyState S;
    ++stats_.by_kind[static_cast<std::size_t>(MapKind::energy)];
    if (!(rho > 0) || !std::isfinite(p)) return fail(S);
    real e = eos_.internal_energy(rho, p);
    Point P = point(rho, e);
    if (!P.ok) {
      e = e_ref_;
      P = point(rho, e);
    }
    if (!P.ok) return fail(S);
    const real g = gam();
    auto F = [&](const Point& q) { return q.p - p; };
    auto level = [&](const Point& q, real ev) {
      return g * (std::abs(q.p) + std::abs(p) + std::abs(rho * q.p_rho) + std::abs(ev * q.p_e));
    };
    real best = std::abs(F(P));
    bool acc = best <= level(P, e);
    int it = 0;
    for (; it < lim_.newton && !acc && best > 0; ++it) {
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
          acc = best <= level(P, e);
          improved = true;
          break;
        }
      }
      if (!improved) {
        ++stats_.line_search_failures;
        break;
      }
    }
    count(it);
    if (!acc) return fail(S);
    S = {e, P, true};
    return S;
  }

  /// (rho, e) at (p, h): Newton in rho on p(rho, h - p/rho) = p. Start: `rho_hint` > 0 (a density
  /// the residual holds) if the EOS is valid there and the iteration from it is accepted; else the
  /// start stage (rho_ref, then p/(h - e_ref)).
  [[nodiscard]] DensityState state_ph(real p, real h, real rho_hint = 0) const {
    DensityState S;
    ++stats_.by_kind[static_cast<std::size_t>(MapKind::density_ph)];
    if (!std::isfinite(p) || !std::isfinite(h)) return fail(S);
    if (rho_hint > 0 && std::isfinite(rho_hint)) {
      const Point P = point(rho_hint, h - p / rho_hint);
      if (P.ok) {
        S = newton_ph(p, h, rho_hint, P, 0);
        if (S.ok) return S;
        S = {};
      }
    }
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
    S = newton_ph(p, h, rho, P, it0);
    if (!S.ok) return fail(S);
    return S;
  }

  /// (rho, e) at (p, s): Newton in (rho, e) on p(rho, e) = p, s(rho, e) = s. Start: the point
  /// (rho_hint, e_hint) (rho_hint > 0, a valid EOS point the residual holds) if the iteration from
  /// it is accepted; else the start stage (s(rho, internal_energy(rho, p)) = s), else the reference.
  [[nodiscard]] DensityState state_ps(real p, real s, real rho_hint = 0, real e_hint = 0) const {
    DensityState S;
    ++stats_.by_kind[static_cast<std::size_t>(MapKind::density_ps)];
    if (!std::isfinite(p) || !std::isfinite(s)) return fail(S);
    if (rho_hint > 0 && std::isfinite(rho_hint) && std::isfinite(e_hint)) {
      bool started = false;
      S = newton_ps(p, s, rho_hint, e_hint, 0, started);
      if (S.ok) return S;
      S = {};
    }
    int it0 = 0;
    real rho = start_ps(p, s, it0), e = eos_.internal_energy(rho, p);
    bool started = false;
    S = newton_ps(p, s, rho, e, it0, started);
    if (!started) {
      S = newton_ps(p, s, rho_ref_, e_ref_, it0, started);
      if (!started) return fail(S);
    }
    if (!S.ok) return fail(S);
    return S;
  }

  /// p0 = p(H, s(p, h)): the static state by state_ph, then Newton in (rho, e) on
  /// s(rho, e) = s, e + p(rho, e)/rho = H from the static state.
  [[nodiscard]] StagnationState stagnation(real p, real h, real H) const {
    StagnationState R;
    const auto st = state_ph(p, h);
    if (!st.ok || !(st.T > 0) || !std::isfinite(H)) return fail(R);
    return stagnation(st, eos_.entropy(st.rho, st.e), H);
  }

  /// The same from a static state `st` at (p, h) (state_ph or state_ps) with its entropy `s`
  /// (NaN: computed here): no second solve for the static state.
  [[nodiscard]] StagnationState stagnation(const DensityState& st, real s, real H) const {
    StagnationState R;
    ++stats_.by_kind[static_cast<std::size_t>(MapKind::stagnation)];
    if (!st.ok || !(st.T > 0) || !std::isfinite(H)) return fail(R);
    if (!std::isfinite(s)) s = eos_.entropy(st.rho, st.e);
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
    const real g = gam();
    auto passes = [&](const std::array<real, 2>& f, const std::array<real, 2>& lev) {
      return std::abs(f[0]) <= g * lev[0] && std::abs(f[1]) <= g * lev[1];
    };
    real rho = st.rho, e = st.e, Tk = st.T;
    Point P = st.P;
    std::array<real, 2> f{}, lev{};
    if (!rows(rho, e, P, Tk, f, lev)) return fail(R);
    real best = merit(f, lev);
    bool acc = passes(f, lev);
    int it = 0;
    for (; it < lim_.newton && !acc && best > 0; ++it) {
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
          acc = passes(f, lev);
          improved = true;
          break;
        }
      }
      if (!improved) {
        ++stats_.line_search_failures;
        break;
      }
    }
    count(it);
    if (!acc) return fail(R);
    R = {P.p, rho, Tk, st.rho, st.T, true};
    return R;
  }

private:
  /// The Newton iteration of state_ph from (rho, P): stops at the first iterate that passes the
  /// round-off test; `it0` counts the steps of the start stage. ok = false: the test is not passed.
  [[nodiscard]] DensityState newton_ph(real p, real h, real rho, Point P, int it0) const {
    DensityState S;
    const real g = gam();
    auto level = [&](real r, const Point& q) {
      return g * (std::abs(q.p) + std::abs(p) + std::abs(r * q.p_rho) +
                  std::abs(q.p_e) * (std::abs(h) + std::abs(p / r)));
    };
    real best = std::abs(P.p - p);
    bool acc = best <= level(rho, P);
    int it = 0;
    for (; it < lim_.newton && !acc && best > 0; ++it) {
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
          acc = best <= level(rho, P);
          improved = true;
          break;
        }
      }
      if (!improved) {
        ++stats_.line_search_failures;
        break;
      }
    }
    count(it0 + it);
    const real c2 = sound2(rho, P);
    if (!acc || !(c2 > 0) || !std::isfinite(c2)) return S;
    S.rho = rho;
    S.e = h - p / rho;
    S.c2 = c2;
    S.P = P;
    S.T = eos_.temperature(rho, S.e);
    S.ok = true;
    return S;
  }

  /// The Newton iteration of state_ps from (rho, e). `started` = false if the EOS is not
  /// admissible at the start (nothing was iterated); ok = false if the test is not passed.
  [[nodiscard]] DensityState newton_ps(real p, real s, real rho, real e, int it0, bool& started) const {
    DensityState S;
    started = false;
    real sv = 0;
    auto rows = [&](real r, real ev, const Point& P, real Tk, std::array<real, 2>& f, std::array<real, 2>& lev) {
      sv = eos_.entropy(r, ev);
      f = {P.p - p, sv - s};
      lev = {std::abs(P.p) + std::abs(p) + std::abs(r * P.p_rho) + std::abs(ev * P.p_e),
             std::abs(sv) + std::abs(s) + (std::abs(ev) + std::abs(P.p / r)) / Tk};
      return std::isfinite(sv);
    };
    auto merit = [](const std::array<real, 2>& f, const std::array<real, 2>& lev) {
      return std::abs(f[0]) / lev[0] + std::abs(f[1]) / lev[1];
    };
    const real g = gam();
    auto passes = [&](const std::array<real, 2>& f, const std::array<real, 2>& lev) {
      return std::abs(f[0]) <= g * lev[0] && std::abs(f[1]) <= g * lev[1];
    };
    Point P = point(rho, e);
    real Tk = P.ok ? eos_.temperature(rho, e) : 0.0;
    std::array<real, 2> f{}, lev{};
    if (!P.ok || !(Tk > 0) || !rows(rho, e, P, Tk, f, lev)) return S;
    started = true;
    real best = merit(f, lev), s_it = sv;
    bool acc = passes(f, lev);
    int it = 0;
    for (; it < lim_.newton && !acc && best > 0; ++it) {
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
          s_it = sv;
          acc = passes(f, lev);
          improved = true;
          break;
        }
      }
      if (!improved) {
        ++stats_.line_search_failures;
        break;
      }
    }
    count(it0 + it);
    const real c2 = sound2(rho, P);
    if (!acc || !(c2 > 0) || !std::isfinite(c2)) return S;
    S.rho = rho;
    S.e = e;
    S.c2 = c2;
    S.T = Tk;
    S.s = s_it;
    S.P = P;
    S.ok = true;
    return S;
  }

  /// A counted Newton iteration with step halving on a scalar x for g(x) = 0, g returning
  /// {value, derivative, ok, level}; a step is taken only if it lowers |g| at an ok point. It
  /// stops at the first iterate with |g| <= gamma_n level (round-off of the row) or a step at
  /// round-off of x (relative to |x|, or absolute if `relative` is false: x = ln rho). This test is new in J1
  /// (the loop had none) and acts on a start only. Returns the best x (the start if no step was taken); `it` counts the steps.
  template <class G>
  [[nodiscard]] real newton1(real x, G&& g, int& it, bool relative = true) const {
    auto v = g(x);
    it = 0;
    if (!(v[2] > 0)) return x;
    const real gm = gam();
    real best = std::abs(v[0]);
    for (; it < lim_.newton && best > gm * v[3]; ++it) {
      if (!(std::abs(v[1]) > 0) || !std::isfinite(v[1])) break;
      const real dx = v[0] / v[1];
      if (std::abs(dx) <= gm * (relative ? std::abs(x) : 1.0)) break;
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
      if (!improved) {
        ++stats_.line_search_failures;
        break;
      }
    }
    return x;
  }
  /// Start density of rho(p, h): Newton in v = 1/rho on internal_energy(rho, p) + p v - h
  /// (exact in one step for the stiffened gas), from 1/rho_ref.
  [[nodiscard]] real start_ph(real p, real h, int& it) const {
    const real v = newton1(
        1 / rho_ref_,
        [&](real x) {
          if (!(x > 0)) return std::array<real, 4>{0, 0, 0, 0};
          const real r = 1 / x, e = eos_.internal_energy(r, p);
          const Point P = point(r, e);
          if (!P.ok) return std::array<real, 4>{0, 0, 0, 0};
          // dh/dv at fixed p = rho^2 p_rho/p_e + p.
          return std::array<real, 4>{e + p * x - h, r * r * P.p_rho / P.p_e + p, 1,
                                     std::abs(e) + std::abs(p * x) + std::abs(h)};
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
          if (!P.ok) return std::array<real, 4>{0, 0, 0, 0};
          const real Tk = eos_.temperature(r, e), sv = eos_.entropy(r, e), c2 = sound2(r, P);
          if (!(Tk > 0) || !std::isfinite(sv) || !(c2 > 0)) return std::array<real, 4>{0, 0, 0, 0};
          // ds/d(ln rho) at fixed p = -rho c^2/(T p_e).
          return std::array<real, 4>{sv - s, -r * c2 / (Tk * P.p_e), 1, std::abs(sv) + std::abs(s)};
        },
        it, false);
    return std::exp(x);
  }
  /// c^2(rho, p) lifted at the EOS point P of (rho, e(rho, p)): partials in (rho, e), then (rho, p).
  template <class T>
  [[nodiscard]] static T sound_speed2_lift(real r, const Point& P, const T& rho, const T& p) {
    const real c2 = sound2(r, P);
    // c^2(rho, e) = p_rho + p p_e/rho^2 and its partials in (rho, e), then in (rho, p).
    const real r2 = r * r;
    const real c2_r = P.p_rhorho + (P.p_rho * P.p_e + P.p * P.p_rhoe) / r2 - 2 * P.p * P.p_e / (r2 * r);
    const real c2_e = P.p_rhoe + (P.p_e * P.p_e + P.p * P.p_ee) / r2;
    return lift2(c2, c2_r - c2_e * P.p_rho / P.p_e, c2_e / P.p_e, rho, p);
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
