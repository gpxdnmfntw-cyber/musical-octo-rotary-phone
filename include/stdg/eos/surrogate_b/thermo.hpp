#pragma once
// Thermodynamic relations of a Helmholtz potential f(rho, T) (T3 D4.1) and their
// transformation to the variables (rho, e) by the implicit function theorem (T3 P4.2).
// WP L2-C (issue #54).
//
//   p = rho^2 f_rho,  s = -f_T,  e = f - T f_T,  g = f + rho f_rho,  c_v = e_T = -T f_TT,
//   c^2 = p_rho|_T + T p_T^2 / (rho^2 c_v).
//
// With T(rho, e) defined by e_B(rho, T) = e and c_v != 0, for any X(rho, T):
//   (dX/de)_rho = X_T / c_v,     (dX/drho)_e = X_rho - (e_rho / c_v) X_T,
// where e_rho = (de_B/drho)_T = (p - T p_T) / rho^2. Both operators are applied to jets, so
// second derivatives in (rho, e) are exact as well. Nothing is obtained by differentiating
// an iteration or by differencing.

#include <cmath>

#include "stdg/eos/surrogate_b/jet.hpp"
#include "stdg/eos/surrogate_b/scalar.hpp"

namespace stdg::eos::surrogate_b {

/// State in the natural variables (rho, T) of the potential. Partial derivatives are in
/// (rho, T): X_rho = (dX/drho)_T, X_T = (dX/dT)_rho.
template <class S>
struct natural_state {
  status st = status::invalid;
  S rho{}, T{};
  S f{}, p{}, e{}, s{}, g{}, cv{}, c2{};
  S p_rho{}, p_T{}, e_rho{};  ///< e_T is cv
  S s_rho{}, s_T{}, g_rho{}, g_T{};
  S p_rhorho{}, p_rhoT{}, p_TT{};
  S e_rhorho{}, e_rhoT{}, e_TT{};
  S c2_rho{}, c2_T{};
  /// ADR 0019 reported indicator: loss of thermodynamic stability, c_v <= 0 or
  /// (dp/drho)_T <= 0 (a non-concave f in T, or the region-3 loop). It does not change the
  /// status: a non-concave in_table or extended state is returned with its geometric status.
  bool stability_lost = false;
};

/// State in the solver variables (rho, e). Partial derivatives are in (rho, e):
/// X_rho = (dX/drho)_e, X_e = (dX/de)_rho.
template <class S>
struct state {
  status st = status::invalid;
  S rho{}, e{}, T{};
  S p{}, s{}, g{}, cv{}, c2{};
  S T_rho{}, T_e{}, p_rho{}, p_e{}, s_rho{}, s_e{}, g_rho{}, g_e{}, c2_rho{}, c2_e{};
  S T_rhorho{}, T_rhoe{}, T_ee{};
  S p_rhorho{}, p_rhoe{}, p_ee{};
  S e_defect{};           ///< e_B(rho, T) - e at the returned T (round-off of the inner solve)
  int inner_evaluations = 0;  ///< potential evaluations spent on finding T (0 for option (ii))
  /// ADR 0019 reported indicator: (dp/drho)_T <= 0 at the solution, or (with status invalid)
  /// T(rho, e) is not unique because e_B(rho, .) is not increasing (c_v <= 0, a non-concave
  /// f) between the solutions. c_v > 0 at the solution is required for any non-invalid
  /// state: without it there is no local inverse T(rho, e) (T3 R4.4(3)).
  bool stability_lost = false;
};

namespace detail {

template <class S>
void fill_nan(natural_state<S>& n) noexcept {
  const S x(nan_v);
  n.f = n.p = n.e = n.s = n.g = n.cv = n.c2 = x;
  n.p_rho = n.p_T = n.e_rho = n.s_rho = n.s_T = n.g_rho = n.g_T = x;
  n.p_rhorho = n.p_rhoT = n.p_TT = n.e_rhorho = n.e_rhoT = n.e_TT = n.c2_rho = n.c2_T = x;
}

template <class S>
void fill_nan(state<S>& n) noexcept {
  const S x(nan_v);
  n.T = n.p = n.s = n.g = n.cv = n.c2 = x;
  n.T_rho = n.T_e = n.p_rho = n.p_e = n.s_rho = n.s_e = n.g_rho = n.g_e = n.c2_rho = n.c2_e = x;
  n.T_rhorho = n.T_rhoe = n.T_ee = n.p_rhorho = n.p_rhoe = n.p_ee = n.e_defect = x;
}

/// Jets of the thermodynamic functions in (rho, T) from the order-3 jet of f.
template <class S>
struct thermo_jets {
  jet<S, 3> P, E, Sm, G, CV, Er, C2;
};

template <class S>
[[nodiscard]] thermo_jets<S> make_thermo_jets(const jet<S, 3>& F, const S& rho, const S& T) noexcept {
  using J = jet<S, 3>;
  const J R = J::variable_x(rho);
  const J Tj = J::variable_y(T);
  const J fr = F.dx();
  const J fT = F.dy();
  thermo_jets<S> t;
  t.P = R * R * fr;       // valid to order 2
  t.E = F - Tj * fT;      // order 2
  t.Sm = -fT;             // order 2
  t.G = F + R * fr;       // order 2
  t.CV = t.E.dy();        // order 1
  t.Er = t.E.dx();        // order 1
  const J PT = t.P.dy();
  t.C2 = t.P.dx() + Tj * PT * PT * reciprocal(R * R * t.CV);  // order 1
  return t;
}

/// Hard conditions of T3 D10.4 / ADR 0019 Sect. 1 at a state of the potential: T > 0,
/// c^2 > 0, finite. c_v = 0 gives a non-finite c^2 and fails here.
[[nodiscard]] inline bool admissible(real T, real cv, real c2) noexcept {
  return T > 0 && c2 > 0 && std::isfinite(T) && std::isfinite(cv) && std::isfinite(c2);
}

}  // namespace detail

/// Natural-variable state from the order-3 jet of f at (rho, T); `geometric` is the status
/// returned by the table evaluation. Invalid only by the hard conditions (T > 0, c^2 > 0,
/// finite values); c_v <= 0 and (dp/drho)_T <= 0 are reported in `stability_lost`
/// (ADR 0019: loss of stability is an indicator, not a status).
template <class S>
[[nodiscard]] natural_state<S> make_natural_state(status geometric, const jet<S, 3>& F, const S& rho,
                                                  const S& T) noexcept {
  natural_state<S> n;
  n.rho = rho;
  n.T = T;
  n.st = geometric;
  if (geometric != status::invalid) {
    const detail::thermo_jets<S> t = detail::make_thermo_jets(F, rho, T);
    if (detail::admissible(value_of(T), value_of(t.CV.value()), value_of(t.C2.value())) &&
        std::isfinite(value_of(t.P.value())) && std::isfinite(value_of(t.E.value()))) {
      n.f = F.value();
      n.p = t.P.value();
      n.e = t.E.value();
      n.s = t.Sm.value();
      n.g = t.G.value();
      n.cv = t.CV.value();
      n.c2 = t.C2.value();
      n.p_rho = t.P.d(1, 0);
      n.p_T = t.P.d(0, 1);
      n.e_rho = t.Er.value();
      n.s_rho = t.Sm.d(1, 0);
      n.s_T = t.Sm.d(0, 1);
      n.g_rho = t.G.d(1, 0);
      n.g_T = t.G.d(0, 1);
      n.p_rhorho = t.P.d(2, 0);
      n.p_rhoT = t.P.d(1, 1);
      n.p_TT = t.P.d(0, 2);
      n.e_rhorho = t.E.d(2, 0);
      n.e_rhoT = t.E.d(1, 1);
      n.e_TT = t.E.d(0, 2);
      n.c2_rho = t.C2.d(1, 0);
      n.c2_T = t.C2.d(0, 1);
      n.stability_lost = !(value_of(n.cv) > 0) || !(value_of(n.p_rho) > 0);
      return n;
    }
  }
  n.st = status::invalid;
  detail::fill_nan(n);
  return n;
}

/// (rho, e) state from the order-3 jet of f at (rho, T), T being the solution of
/// e_B(rho, T) = e; `e` is the requested energy. Invalid also for c_v <= 0: the derivatives
/// in (rho, e) divide by c_v and T(rho, e) has no local inverse there.
template <class S>
[[nodiscard]] state<S> make_state(status geometric, const jet<S, 3>& F, const S& rho, const S& T,
                                  const S& e) noexcept {
  using J = jet<S, 3>;
  state<S> n;
  n.rho = rho;
  n.e = e;
  n.st = geometric;
  if (geometric != status::invalid) {
    const detail::thermo_jets<S> t = detail::make_thermo_jets(F, rho, T);
    if (detail::admissible(value_of(T), value_of(t.CV.value()), value_of(t.C2.value())) &&
        value_of(t.CV.value()) > 0 && std::isfinite(value_of(t.P.value())) &&
        std::isfinite(value_of(t.E.value()))) {
      const J iCV = reciprocal(t.CV);  // order 1
      const J shear = t.Er * iCV;      // e_rho / c_v, order 1
      const auto De = [&](const J& X) { return X.dy() * iCV; };
      const auto Dr = [&](const J& X) { return X.dx() - shear * X.dy(); };
      const J Trho = -shear;
      const J Prho = Dr(t.P);  // order 1
      const J Pe = De(t.P);    // order 1
      n.T = T;
      n.p = t.P.value();
      n.s = t.Sm.value();
      n.g = t.G.value();
      n.cv = t.CV.value();
      n.c2 = t.C2.value();
      n.T_rho = Trho.value();
      n.T_e = iCV.value();
      n.p_rho = Prho.value();
      n.p_e = Pe.value();
      n.s_rho = Dr(t.Sm).value();
      n.s_e = De(t.Sm).value();
      n.g_rho = Dr(t.G).value();
      n.g_e = De(t.G).value();
      n.c2_rho = Dr(t.C2).value();
      n.c2_e = De(t.C2).value();
      n.T_rhorho = Dr(Trho).value();
      n.T_rhoe = De(Trho).value();
      n.T_ee = De(iCV).value();
      n.p_rhorho = Dr(Prho).value();
      n.p_rhoe = De(Prho).value();
      n.p_ee = De(Pe).value();
      n.e_defect = t.E.value() - e;
      n.stability_lost = !(value_of(t.P.d(1, 0)) > 0);
      return n;
    }
  }
  n.st = status::invalid;
  detail::fill_nan(n);
  return n;
}

}  // namespace stdg::eos::surrogate_b
