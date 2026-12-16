// IAPWS-IF97: region selection, validity classification and inverse problems.
// Owner: WP L2-R.
//
// Inverse problems (all one-dimensional, monotone on a mechanically/thermally stable
// branch) are solved by a bracketed, safeguarded Newton iteration:
//   1. bracketing: starting from an initial guess, step in the direction indicated by
//      the residual with geometrically growing steps until the residual changes sign.
//      Every sample must lie on a stable branch (derivative of the residual with the
//      sign required by stability); otherwise the branch through the initial guess has
//      no root and Error::no_solution is returned;
//   2. refinement: Newton steps, replaced by bisection whenever the Newton iterate
//      leaves the current bracket or does not halve the step (rtsafe-type safeguard,
//      cf. Press et al., Numerical Recipes, 3rd ed., 2007, Sec. 9.4). The bracket
//      shrinks monotonically, so the iteration always terminates; once in the basin
//      of the simple root, convergence is quadratic.
//   Stopping: |Newton/bisection step| <= 4 eps |x| (eps = machine epsilon; 4 eps for
//   the logarithmic unknown ln p), or an exact zero of the residual, or bracket width
//   below the same tolerance. At most 200 steps.
// The returned derivatives are those of the equation at the converged (p,T) or
// (rho,T); the residual |v(p,T) rho - 1| is then at the evaluation-noise level of the
// basic equation (measured: <= 1.2e-13 for region 1 near 623 K, where its high-order
// terms cancel; ~1e-16 for the gas-type regions). Plain double summation is kept: this
// noise is orders of magnitude below any surrogate fitting tolerance.

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "stdg/eos/if97/if97.hpp"

namespace stdg::eos::if97 {

namespace {

constexpr double eps = std::numeric_limits<double>::epsilon();
/// Tolerance for pressure comparisons with the saturation line and region boundaries
/// in the validity classification: states computed by an inverse iteration land on a
/// line only up to round-off, which for a liquid is K eps ~ 1e-6 Pa (K = rho dp/drho
/// <= ~3e9 Pa), i.e. up to 1e-9 relative at low pressure.
constexpr double boundary_rtol = 1.0e-11;
constexpr double boundary_atol = 1.0e-5;  // Pa
/// Lower end of Eq. (31), p_s(273.15 K) [Pa].
constexpr double p_triple_sat = 611.213;

bool le(double a, double b) { return a <= b + boundary_rtol * std::abs(b) + boundary_atol; }
bool lt(double a, double b) { return a < b - boundary_rtol * std::abs(b) - boundary_atol; }

bool all_finite(const Partials& P) {
  for (int i = 0; i <= 3; ++i)
    for (int j = 0; i + j <= 3; ++j)
      if (!std::isfinite(P(i, j))) return false;
  return true;
}

struct Eval {
  double F = 0.0;
  double dF = 0.0;
  bool ok = false;
};

struct Root {
  double x = 0.0;
  int iterations = 0;
};

/// Safeguarded Newton on [a, b] with F(a) F(b) <= 0. Step tolerance 4 eps |x|; for a
/// logarithmic variable x = ln(p/p_ref), 4 eps max(|x|, 1) (relative precision of p;
/// p_ref is the initial guess, so |x| is small and the bound is ~4 eps).
template <class Fn>
Expected<Root, Error> refine(Fn&& fn, double a, double b, double Fa, double Fb,
                             bool log_variable = false) {
  if (Fa == 0.0) return Root{a, 0};
  if (Fb == 0.0) return Root{b, 0};
  // Orient so that F(xl) < 0 < F(xh).
  double xl = Fa < 0.0 ? a : b;
  double xh = Fa < 0.0 ? b : a;
  double x = 0.5 * (a + b);
  double dxold = std::abs(b - a);
  double dx = dxold;
  bool last_failed = false;
  for (int it = 1; it <= 200; ++it) {
    const Eval e = fn(x);
    if (!e.ok) {
      // An interior point could not be evaluated: retry once at the bracket midpoint.
      const double mid = 0.5 * (xl + xh);
      if (last_failed || mid == x) return unexpected(Error::non_finite);
      last_failed = true;
      x = mid;
      continue;
    }
    last_failed = false;
    if (e.F == 0.0) return Root{x, it};
    if (e.F < 0.0)
      xl = x;
    else
      xh = x;
    const double xn = x - e.F / e.dF;
    const double lo = std::min(xl, xh), hi = std::max(xl, xh);
    const bool newton_ok = e.dF != 0.0 && std::isfinite(xn) && xn > lo && xn < hi &&
                           std::abs(2.0 * e.F) <= std::abs(dxold * e.dF);
    dxold = dx;
    const double xold = x;
    if (newton_ok) {
      dx = x - xn;
      x = xn;
    } else {
      dx = 0.5 * (xh - xl);
      x = xl + dx;
    }
    const double tol =
        4.0 * eps *
        std::max(std::abs(x), log_variable ? 1.0 : std::numeric_limits<double>::min());
    if (std::abs(dx) <= tol || (hi - lo) <= tol || x == xold) return Root{x, it};
  }
  return unexpected(Error::no_convergence);
}

/// Bracketing from x0 in the direction of decreasing |F| (F is increasing on stable
/// branches), starting with step `step` and doubling it after each accepted sample.
/// A sample that cannot be evaluated or violates `stable` is rejected: the step is
/// divided by 4 and the search continues from the last accepted point, so a root
/// lying between accepted samples and an unstable/undefined zone is still found.
/// The search fails (no_solution) when the step falls below `min_step` (the branch
/// ends before the residual changes sign) or the interval [xmin, xmax] is exhausted.
/// x0 itself must be evaluable and stable. Returns (a, b, Fa, Fb, evaluations).
struct Bracket {
  double a, b, Fa, Fb;
  int evals;
};
template <class Fn, class Stable>
Expected<Bracket, Error> bracket_from(Fn&& fn, Stable&& stable, double x0, double step,
                                      double min_step, double xmin, double xmax) {
  const Eval e0 = fn(x0);
  if (!e0.ok) return unexpected(Error::non_finite);
  if (!stable(e0)) return unexpected(Error::no_solution);
  if (e0.F == 0.0) return Bracket{x0, x0, 0.0, 0.0, 1};
  const double dir = e0.F > 0.0 ? -1.0 : 1.0;
  double x1 = x0, F1 = e0.F;
  int evals = 1;
  while (evals < 400) {
    if (step < min_step) return unexpected(Error::no_solution);
    const double x2 = std::clamp(x1 + dir * step, xmin, xmax);
    if (x2 == x1) return unexpected(Error::no_solution);
    const Eval e2 = fn(x2);
    ++evals;
    if (!e2.ok || !stable(e2)) {
      step *= 0.25;
      continue;
    }
    if ((e2.F > 0.0) != (F1 > 0.0) || e2.F == 0.0) return Bracket{x1, x2, F1, e2.F, evals};
    x1 = x2;
    F1 = e2.F;
    step *= 2.0;
  }
  return unexpected(Error::no_solution);
}

bool is_gibbs(Equation eq) { return eq != Equation::region3; }

/// Equilibrium vapour quality of the state (p, h) (enthalpy-based), using the
/// saturated liquid (region 1) and vapour (region 2) at T_s(p). Requires p <= p(623.15 K).
double equilibrium_quality(double p, double h) {
  const double Ts = Tsat(p);
  const double h1 = properties(region1_gibbs(p, Ts)).h;
  const double h2 = properties(region2_gibbs(p, Ts)).h;
  return (h - h1) / (h2 - h1);
}

/// Metastable-vapour domain of the supplementary equation (release, supplementary equation for the metastable-vapour region): p <= 10 MPa,
/// between the saturated-vapour line and the 5 % equilibrium-moisture line.
bool in_metastable_vapour_domain(const Properties& pr) {
  if (!(pr.T >= T_min && pr.T <= T_13 && pr.p > 0.0 && pr.p <= p_meta_max)) return false;
  if (le(pr.p, psat(pr.T))) return false;  // stable side (or on the line)
  return equilibrium_quality(pr.p, pr.h) >= 0.95;
}

/// Metastable-liquid domain used for region 1 (no IAPWS definition exists; chosen as the
/// mirror image of the vapour domain and checked against IAPWS-95, see PR #25):
/// below the saturation pressure and above the 5 % equilibrium-vapour line,
/// x_eq(p,h) <= 0.05, for p >= p_s(273.16 K); and liquid at low or negative pressure
/// (-20 MPa <= p < 611.213 Pa) for T <= 400 K.
bool in_metastable_liquid_domain(const Properties& pr) {
  if (!(pr.T >= T_min && pr.T <= T_13)) return false;
  if (!lt(pr.p, psat(pr.T))) return false;
  if (pr.p >= p_triple_sat) return equilibrium_quality(pr.p, pr.h) <= 0.05;
  return pr.T <= 400.0 && pr.p >= -20.0e6;
}

bool stable_region2(double p, double T) {
  if (!(p > 0.0)) return false;
  if (T >= T_min && T <= T_13) return le(p, psat(T));
  if (T > T_13 && T <= T_23_max) return le(p, p_b23(T));
  if (T > T_23_max && T <= T_25) return le(p, p_max);
  return false;
}

Expected<State, Error> finish(Equation eq, const GibbsState& gs, int iterations) {
  if (!all_finite(gs.g)) return unexpected(Error::non_finite);
  State st;
  st.equation = eq;
  st.gibbs = gs;
  st.helmholtz = to_helmholtz(gs);
  if (!all_finite(st.helmholtz.f)) return unexpected(Error::non_finite);
  st.props = properties(gs);
  st.validity = classify(eq, st.props);
  st.iterations = iterations;
  return st;
}

Expected<State, Error> finish(const HelmholtzState& hs, int iterations) {
  if (!all_finite(hs.f)) return unexpected(Error::non_finite);
  State st;
  st.equation = Equation::region3;
  st.helmholtz = hs;
  st.props = properties(hs);
  st.validity = classify(Equation::region3, st.props);
  st.iterations = iterations;
  return st;
}

/// Region 3: rho(p,T) on a branch. The density axis [0.5, 1400] kg/m^3 is scanned on
/// 3000 logarithmically spaced points; candidate roots are the sign changes of
/// p3(rho,T) - p with p increasing in rho (stable or metastable branch). The liquid
/// branch takes the largest, the vapour branch the smallest candidate.
Expected<Root, Error> region3_rho(double p, double T, Branch branch) {
  if (branch == Branch::automatic) {
    const bool liquid = (T < Tc && T >= T_min) ? p >= psat(T) : p >= pc;
    branch = liquid ? Branch::liquid : Branch::vapour;
  }
  constexpr int N = 3000;
  const double l0 = std::log(0.5), l1 = std::log(1400.0);
  auto pres = [&](double rho) {
    const HelmholtzState hs = region3_helmholtz(rho, T);
    return Eval{rho * rho * hs.f(1, 0) - p,
                2.0 * rho * hs.f(1, 0) + rho * rho * hs.f(2, 0),
                std::isfinite(hs.f(1, 0)) && std::isfinite(hs.f(2, 0))};
  };
  double best_a = 0.0, best_b = 0.0, best_Fa = 0.0, best_Fb = 0.0;
  bool found = false;
  double ra = std::exp(l0);
  Eval ea = pres(ra);
  for (int k = 1; k < N; ++k) {
    const double rb = std::exp(l0 + (l1 - l0) * static_cast<double>(k) / (N - 1));
    const Eval eb = pres(rb);
    if (ea.ok && eb.ok && ea.F <= 0.0 && eb.F > 0.0) {
      if (!found || branch == Branch::liquid) {
        best_a = ra, best_b = rb, best_Fa = ea.F, best_Fb = eb.F;
      }
      found = true;
      if (branch == Branch::vapour) break;
    }
    ra = rb;
    ea = eb;
  }
  if (!found) return unexpected(Error::no_solution);
  auto r = refine(pres, best_a, best_b, best_Fa, best_Fb);
  if (!r) return r;
  r->iterations += N;
  // Below Tc the branches are separated by the critical density: if the requested branch
  // has no root (e.g. beyond its spinodal pressure), the root found belongs to the other.
  if (T < Tc && ((branch == Branch::liquid) != (r->x > rhoc)))
    return unexpected(Error::no_solution);
  return r;
}

/// Gibbs regions: p(rho,T) from v(p,T) = 1/rho. Unknown z = p (region 1) or
/// ln(p/p0) with p0 the initial guess (gas-type regions).
/// Residual F = 1 - rho v(p,T) is increasing in z on a stable branch (g_pp < 0).
Expected<std::pair<GibbsState, int>, Error> gibbs_p_from_rho(Equation eq, double rho,
                                                                  double T, double p_guess) {
  const bool logp = eq != Equation::region1;
  double p0 = p_guess;
  if (!(p0 > 0.0)) {
    if (eq == Equation::region1)
      p0 = (T >= T_min && T <= T_13) ? std::max(psat(T), 1.0e5) : 10.0e6;
    else
      p0 = rho * R * T;
  }
  auto to_p = [&](double z) { return logp ? p0 * std::exp(z) : z; };
  auto fn = [&](double z) {
    const double p = to_p(z);
    const GibbsState gs = gibbs(eq, p, T);
    Eval e;
    e.F = 1.0 - rho * gs.g(1, 0);
    e.dF = -rho * gs.g(2, 0) * (logp ? p : 1.0);
    e.ok = std::isfinite(e.F) && std::isfinite(e.dF);
    return e;
  };
  auto stable = [](const Eval& e) { return e.dF > 0.0; };
  if (logp && p_guess <= 0.0) {
    // The ideal-gas guess can lie beyond the vapour spinodal of the equation at high
    // density; lower it until it is on the (low-pressure) stable branch.
    for (int k = 0; k < 60; ++k) {
      const Eval e = fn(0.0);
      if (e.ok && stable(e)) break;
      p0 *= 0.5;
    }
  }
  const double z0 = logp ? 0.0 : p0;
  const double step = logp ? 0.25 : 1.0e6;
  // Search interval: region 1 down to -1 GPa (liquid under tension) and up to 10 GPa;
  // gas-type regions between 1e-6 Pa and 10 GPa.
  const double zmin = logp ? std::log(1.0e-6 / p0) : -1.0e9;
  const double zmax = logp ? std::log(1.0e10 / p0) : 1.0e10;
  auto br = bracket_from(fn, stable, z0, step, logp ? 1.0e-7 : 1.0e2, zmin, zmax);
  if (!br) return unexpected(br.error());
  auto root = refine(fn, br->a, br->b, br->Fa, br->Fb, logp);
  if (!root) return unexpected(root.error());
  return std::pair{gibbs(eq, to_p(root->x), T), br->evals + root->iterations};
}

}  // namespace

Validity classify(Equation eq, const Properties& pr) {
  if (!(pr.cv > 0.0) || !(pr.dpdrho_T > 0.0) || !(pr.w2 > 0.0)) return Validity::unstable;
  const double p = pr.p, T = pr.T;
  switch (eq) {
    case Equation::region1: {
      if (T >= T_min && T <= T_13 && le(p, p_max) && !lt(p, psat(T))) return Validity::stable;
      if (in_metastable_liquid_domain(pr)) return Validity::metastable;
      return Validity::extrapolated;
    }
    case Equation::region2: {
      if (stable_region2(p, T)) return Validity::stable;
      if (in_metastable_vapour_domain(pr)) return Validity::metastable;
      return Validity::extrapolated;
    }
    case Equation::region2_meta: {
      if (in_metastable_vapour_domain(pr)) return Validity::metastable;
      return Validity::extrapolated;
    }
    case Equation::region3: {
      if (T >= T_13 && T <= T_23_max && le(p, p_max) && !lt(p, p_b23(T))) {
        if (T >= Tc) return Validity::stable;
        const double ps = psat(T);
        if (pr.rho > rhoc) return lt(p, ps) ? Validity::metastable : Validity::stable;
        return le(p, ps) ? Validity::stable : Validity::metastable;
      }
      return Validity::extrapolated;
    }
    case Equation::region5: {
      if (T >= T_25 && T <= T_max && p > 0.0 && le(p, p_max_5)) return Validity::stable;
      return Validity::extrapolated;
    }
  }
  return Validity::extrapolated;
}

Expected<Equation, Error> region_pT(double p, double T) {
  if (!std::isfinite(p) || !std::isfinite(T) || !(T > 0.0))
    return unexpected(Error::invalid_input);
  if (!(p > 0.0) || T < T_min || T > T_max) return unexpected(Error::out_of_domain);
  if (T <= T_25) {
    if (p > p_max) return unexpected(Error::out_of_domain);
    if (T <= T_13) return p >= psat(T) ? Equation::region1 : Equation::region2;
    if (T <= T_23_max) return p > p_b23(T) ? Equation::region3 : Equation::region2;
    return Equation::region2;
  }
  if (p > p_max_5) return unexpected(Error::out_of_domain);
  return Equation::region5;
}

Expected<State, Error> evaluate_pT(double p, double T) {
  const auto r = region_pT(p, T);
  if (!r) return unexpected(r.error());
  return evaluate_pT(*r, p, T);
}

Expected<State, Error> evaluate_pT(Equation eq, double p, double T, Branch branch) {
  if (!std::isfinite(p) || !std::isfinite(T) || !(T > 0.0))
    return unexpected(Error::invalid_input);
  if (eq != Equation::region1 && !(p > 0.0)) return unexpected(Error::invalid_input);
  if (is_gibbs(eq)) return finish(eq, gibbs(eq, p, T), 0);
  const auto rho = region3_rho(p, T, branch);
  if (!rho) return unexpected(rho.error());
  return finish(region3_helmholtz(rho->x, T), rho->iterations);
}

Expected<State, Error> evaluate_rhoT(Equation eq, double rho, double T, double p_guess) {
  if (!std::isfinite(rho) || !std::isfinite(T) || !(rho > 0.0) || !(T > 0.0))
    return unexpected(Error::invalid_input);
  if (!is_gibbs(eq)) return finish(region3_helmholtz(rho, T), 0);
  const auto r = gibbs_p_from_rho(eq, rho, T, p_guess);
  if (!r) return unexpected(r.error());
  return finish(eq, r->first, r->second);
}

Expected<State, Error> evaluate_rho_e(Equation eq, double rho, double e, double T_guess) {
  if (!std::isfinite(rho) || !std::isfinite(e) || !(rho > 0.0))
    return unexpected(Error::invalid_input);
  double T0 = T_guess;
  if (!(T0 > 0.0)) {
    switch (eq) {
      case Equation::region1: T0 = 450.0; break;
      case Equation::region2: T0 = 600.0; break;
      case Equation::region2_meta: T0 = 450.0; break;
      case Equation::region3: T0 = 700.0; break;
      case Equation::region5: T0 = 1500.0; break;
    }
  }
  double p_last = 0.0;
  int inner = 0;
  auto fn = [&](double T) {
    Eval ev;
    auto st = evaluate_rhoT(eq, rho, T, p_last);
    // The previous pressure is only a warm start; if it lies on another branch of the
    // Gibbs equation, fall back to the automatic initial guess.
    if (!st && p_last > 0.0) st = evaluate_rhoT(eq, rho, T, 0.0);
    if (!st) return ev;  // ok = false
    if (is_gibbs(eq)) p_last = st->props.p;
    inner += st->iterations;
    ev.F = st->props.u - e;
    ev.dF = st->props.cv;
    ev.ok = std::isfinite(ev.F) && std::isfinite(ev.dF);
    return ev;
  };
  auto stable = [](const Eval& ev) { return ev.dF > 0.0; };
  // Start from the guess; if the equation cannot be evaluated there at this density
  // (e.g. no liquid root of p(rho,T) at high T), retry from other temperatures.
  Expected<Bracket, Error> br = unexpected(Error::no_solution);
  const double starts[] = {T0, 300.0, 450.0, 600.0, 900.0, 1500.0};
  for (double Ts : starts) {
    br = bracket_from(fn, stable, Ts, 20.0, 1.0e-3, 1.0, 1.0e4);
    if (br || br.error() == Error::no_convergence) break;
  }
  if (!br) return unexpected(br.error() == Error::non_finite ? Error::no_solution
                                                             : br.error());
  auto root = refine(fn, br->a, br->b, br->Fa, br->Fb);
  if (!root) return unexpected(root.error());
  auto st = evaluate_rhoT(eq, rho, root->x, p_last);
  if (!st) st = evaluate_rhoT(eq, rho, root->x, 0.0);
  if (st) st->iterations = br->evals + root->iterations;
  return st;
}

Expected<Saturation, Error> saturation_T(double T) {
  if (!std::isfinite(T)) return unexpected(Error::invalid_input);
  if (!(T >= T_min && T < Tc)) return unexpected(Error::out_of_domain);
  Saturation sat;
  sat.T = T;
  sat.p = psat(T);
  const bool low = T <= T_13;
  const auto l = low ? evaluate_pT(Equation::region1, sat.p, T)
                     : evaluate_pT(Equation::region3, sat.p, T, Branch::liquid);
  const auto v = low ? evaluate_pT(Equation::region2, sat.p, T)
                     : evaluate_pT(Equation::region3, sat.p, T, Branch::vapour);
  if (!l) return unexpected(l.error());
  if (!v) return unexpected(v.error());
  if (!(l->props.rho > v->props.rho)) return unexpected(Error::no_solution);
  sat.liquid = *l;
  sat.vapour = *v;
  return sat;
}

}  // namespace stdg::eos::if97
