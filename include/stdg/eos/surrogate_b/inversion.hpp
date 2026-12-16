#pragma once
// Scalar root solve used for T(rho, e) (and T(rho, p)) of candidate (B). WP L2-C (issue #54).
//
// solve_increasing finds a root of a function r(T) that is increasing where its derivative
// is positive (r = e_B(rho, T) - e has r' = c_v > 0, T3 P4.3). It is a Newton iteration
// safeguarded by the monotone bracket that the signs of r provide. Every stopping
// condition is an exact event in floating-point arithmetic (PLAN.md D16; no tolerance):
//
//   (a) r == 0;
//   (b) the Newton iterate equals the current one: the step |r / r'| is below the spacing
//       of the floating-point numbers at T;
//   (c) stagnation with enclosure: a full Newton step T -> T_n on one side of the root does
//       not strictly decrease |r| (impossible for an increasing function in exact
//       arithmetic, so this is the round-off floor of r), and the function takes the
//       opposite sign at one of the points T + 2^k (T_n - T), k = 1, 2, ..., probed in this
//       order until the sign changes or the declared set ends. A sign change then encloses
//       a root between evaluated points; without one the function is not increasing there
//       and the stagnation is not accepted;
//   (d) the bracket has collapsed: no floating-point number lies strictly between the
//       largest T with r < 0 and the smallest T with r > 0.
//
// The value returned is the evaluated T with the smallest |r|. An iterate at which the
// function cannot be evaluated (outside the declared table: status invalid) is not
// clipped: the step is halved towards the last valid iterate until it can be evaluated or
// until the halved step vanishes in floating point; then there is no root on the declared
// set in that direction and the solve fails. A non-positive derivative or a rejected
// stagnation without a bracket also fails: the implicit function T(rho, e) does not exist
// there (T3 R4.4(3)). A failed solve returns no number.
//
// Termination: without a bracket every accepted step strictly decreases |r|; with a
// bracket every evaluation strictly shrinks it. Both sequences are finite in floating
// point. Measured evaluation counts: tests/surrogate_b/bench_surrogate_b.cpp and
// docs/eos/surrogate-b.md.

#include <cmath>
#include <limits>

#include "stdg/core.hpp"

namespace stdg::eos::surrogate_b {

/// One sample of the function: valid = it could be evaluated (finite r and dr).
struct root_sample {
  bool valid = false;
  real r = 0;   ///< residual
  real dr = 0;  ///< derivative with respect to T
};

/// How a Newton step that does not strictly decrease |r| is treated.
///   enclosed  (default) accepted only with a sign change that encloses the root, condition
///             (c) above; an opposite-side step is followed until the bracket collapses (d).
///             A value reported as found is then always enclosed by evaluated points of
///             opposite sign, or r == 0, or the Newton step vanished.
///   plain     the first full Newton step (r' > 0 at its origin) that does not strictly
///             decrease |r|, on either side, ends the solve. Fewer evaluations at the
///             round-off floor; where r is not increasing between the two points (c_v <= 0
///             in between) it can end at a point that is not a root.
enum class stagnation_rule : unsigned char { enclosed, plain };

/// Which stopping condition ended a successful solve (see the header comment).
enum class root_stop : unsigned char {
  none,
  zero_residual,
  step_vanished,
  stagnation,  ///< enclosed (rule enclosed) or plain (rule plain)
  bracket_collapsed
};

struct root_result {
  bool found = false;
  root_stop stop = root_stop::none;
  real T = std::numeric_limits<real>::quiet_NaN();
  real r = std::numeric_limits<real>::quiet_NaN();  ///< residual at T
  int evaluations = 0;  ///< function evaluations made by this call (the start sample excluded)
};

/// Solve r(T) = 0 starting from T0, where `s0 = fn(T0)` has already been evaluated and is
/// valid. `lo` / `hi` may carry a known bracket (r(lo) < 0 < r(hi)); pass -inf / +inf if
/// none. `fn(T)` returns a root_sample.
template <class Fn>
[[nodiscard]] root_result solve_increasing(Fn&& fn, real T0, root_sample s0,
                                           real lo = -std::numeric_limits<real>::infinity(),
                                           real hi = std::numeric_limits<real>::infinity(),
                                           stagnation_rule rule = stagnation_rule::enclosed) {
  root_result out;
  real T = T0;
  root_sample s = s0;
  real best_T = T, best_r = s.r;
  bool bisect = false;
  const auto done = [&](root_stop why) {
    out.found = true;
    out.stop = why;
    out.T = best_T;
    out.r = best_r;
    return out;
  };
  const auto record = [&](real Tk, const root_sample& sk) {
    if (std::abs(sk.r) < std::abs(best_r)) {
      best_T = Tk;
      best_r = sk.r;
    }
    if (sk.r < 0) {
      if (Tk > lo) lo = Tk;
    } else if (sk.r > 0) {
      if (Tk < hi) hi = Tk;
    }
  };
  for (;;) {
    if (s.r == 0) return done(root_stop::zero_residual);  // (a)
    record(T, s);
    const bool bracketed = std::isfinite(lo) && std::isfinite(hi);
    real Tn;
    bool newton = false;
    if (s.dr > 0 && !bisect) {
      Tn = T - s.r / s.dr;
      newton = true;
      if (Tn == T) return done(root_stop::step_vanished);  // (b)
    } else if (bracketed) {
      Tn = lo + (hi - lo) / 2;
    } else {
      return out;  // not increasing and no bracket
    }
    bisect = false;
    if (bracketed && !(Tn > lo && Tn < hi)) {
      Tn = lo + (hi - lo) / 2;
      newton = false;
      if (!(Tn > lo && Tn < hi)) return done(root_stop::bracket_collapsed);  // (d)
    }
    root_sample sn;
    for (;;) {
      sn = fn(Tn);
      ++out.evaluations;
      if (sn.valid) break;
      newton = false;
      const real Th = T + (Tn - T) / 2;
      if (Th == T || Th == Tn) return out;  // nothing valid between T and the edge
      Tn = Th;
    }
    if (sn.r == 0) {
      best_T = Tn;
      best_r = 0;
      return done(root_stop::zero_residual);  // (a)
    }
    const bool same_side = (sn.r < 0) == (s.r < 0);
    const bool decreased = std::abs(sn.r) < std::abs(s.r);
    if (rule == stagnation_rule::plain && newton && !decreased) {
      record(Tn, sn);
      return done(root_stop::stagnation);
    }
    if (!same_side || decreased) {
      T = Tn;
      s = sn;
      continue;
    }
    // Same side, |r| not decreased.
    record(Tn, sn);
    if (newton) {
      // Look for the sign change at T + 2^k (T_n - T), k = 1, 2, ...
      real step = Tn - T;
      for (;;) {
        step = step + step;
        const real Tc = T + step;
        if (s.r < 0 ? hi <= Tc : lo >= Tc) return done(root_stop::stagnation);  // (c), enclosure already known
        if (!std::isfinite(Tc)) break;
        const root_sample sc = fn(Tc);
        ++out.evaluations;
        if (!sc.valid) break;
        const bool encloses = sc.r == 0 || (sc.r < 0) != (s.r < 0);
        record(Tc, sc);
        if (encloses) return done(root_stop::stagnation);  // (c)
      }
    }
    if (!(std::isfinite(lo) && std::isfinite(hi))) return out;  // not increasing here
    bisect = true;  // stay at T and shrink the bracket
  }
}

}  // namespace stdg::eos::surrogate_b
