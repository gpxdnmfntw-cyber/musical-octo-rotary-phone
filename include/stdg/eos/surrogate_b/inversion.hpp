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
//   (c) the bracket has collapsed: no floating-point number lies strictly between the
//       largest T with r < 0 and the smallest T with r > 0, so a root lies between two
//       neighbouring floating-point numbers.
//
// A Newton step that does not strictly decrease |r| never ends the solve. Far from the root
// an overshoot to the opposite side does that; it is followed, since it shrinks the bracket.
// A step on the same side that does not decrease |r| is impossible for an increasing
// function in exact arithmetic; it happens at the round-off floor of r, and also where r is
// not increasing between the two points (c_v <= 0 on an extension), where the start point
// is no root at all. In both cases the solve looks for a bracket (the opposite sign at
// T + 2^k (T_n - T), k = 1, 2, ..., probed in this order until the sign changes or, by
// bisection towards the first point that cannot be evaluated, the declared set ends) and
// then shrinks it until (a), (b) or (c). An accepted iterate with
// r' <= 0 and no bracket yet is treated the same way, probing from it in the direction
// where an increasing function has its root, with the length of the last step. At the round-off floor the
// bracket found is a few spacings wide and this costs one or two evaluations; elsewhere
// it is what makes the result a root. (An earlier version stopped at the first such step
// once a sign change was found anywhere; on a non-monotone r that returned non-roots.)
//
// The value returned is the evaluated T with the smallest |r|. An iterate at which the
// function cannot be evaluated (outside the declared table: status invalid) is not
// clipped: the step is halved towards the last valid iterate until it can be evaluated or
// until the halved step vanishes in floating point; then there is no root on the declared
// set in that direction and the solve fails. A non-positive derivative or a same-side
// stagnation without any sign change also fails: the implicit function T(rho, e) does not
// exist there (T3 R4.4(3)). A failed solve returns no number. Whether the root found is
// the only one is not decided here (the callers check, eos.hpp and line.hpp).
//
// Termination: without a bracket every accepted step strictly decreases |r|; with a
// bracket every evaluation strictly shrinks it (a probe either finds the bracket or ends at
// the edge of the declared set or of the floating-point range). Both sequences are finite in floating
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
  int tag = 0;  ///< caller-defined label of the sample, returned with the best sample
};

/// Which stopping condition ended a successful solve (see the header comment).
enum class root_stop : unsigned char {
  none,
  zero_residual,
  step_vanished,
  bracket_collapsed
};

struct root_result {
  bool found = false;
  root_stop stop = root_stop::none;
  real T = std::numeric_limits<real>::quiet_NaN();
  real r = std::numeric_limits<real>::quiet_NaN();  ///< residual at T
  int tag = 0;  ///< tag of the sample at T
  int evaluations = 0;  ///< function evaluations made by this call (the start sample excluded)
};

/// Solve r(T) = 0 starting from T0, where `s0 = fn(T0)` has already been evaluated and is
/// valid. `lo` / `hi` may carry a known bracket (r(lo) < 0 < r(hi)); pass -inf / +inf if
/// none. `fn(T)` returns a root_sample.
template <class Fn>
[[nodiscard]] root_result solve_increasing(Fn&& fn, real T0, root_sample s0,
                                           real lo = -std::numeric_limits<real>::infinity(),
                                           real hi = std::numeric_limits<real>::infinity()) {
  root_result out;
  real T = T0;
  root_sample s = s0;
  real best_T = T, best_r = s.r;
  int best_tag = s.tag;
  bool bisect = false;
  const auto done = [&](root_stop why) {
    out.found = true;
    out.stop = why;
    out.T = best_T;
    out.r = best_r;
    out.tag = best_tag;
    return out;
  };
  const auto record = [&](real Tk, const root_sample& sk) {
    if (std::abs(sk.r) < std::abs(best_r)) {
      best_T = Tk;
      best_r = sk.r;
      best_tag = sk.tag;
    }
    if (sk.r < 0) {
      if (Tk > lo) lo = Tk;
    } else if (sk.r > 0) {
      if (Tk < hi) hi = Tk;
    }
  };
  // Probe T + 2^k step, k = 1, 2, ..., for the sign opposite to s.r, until it is found or
  // the known bracket is reached. A probe point that cannot be evaluated is replaced by
  // bisection between it and the last valid probe point, so the probe ends at the edge of
  // the declared set (neighbouring floating-point numbers) if no sign change lies before
  // it. Returns true if r == 0 was hit (best_* then hold it).
  const auto probe = [&](real step) {
    real Tv = T, Ti = 0;
    bool edge = false;
    for (;;) {
      real Tc;
      if (edge) {
        Tc = Tv + (Ti - Tv) / 2;
        if (Tc == Tv || Tc == Ti) return false;
      } else {
        step = step + step;
        Tc = T + step;
        if (!std::isfinite(Tc)) return false;
      }
      if (s.r < 0 ? hi <= Tc : lo >= Tc) return false;  // a bracket on that side is already known
      const root_sample sc = fn(Tc);
      ++out.evaluations;
      if (!sc.valid) {
        edge = true;
        Ti = Tc;
        continue;
      }
      if (sc.r == 0) {
        best_T = Tc;
        best_r = 0;
        best_tag = sc.tag;
        return true;
      }
      record(Tc, sc);
      if ((sc.r < 0) != (s.r < 0)) return false;  // bracket found
      Tv = Tc;
    }
  };
  real last_step = 0;  // length of the last accepted step
  for (;;) {
    if (s.r == 0) return done(root_stop::zero_residual);  // (a)
    record(T, s);
    bool bracketed = std::isfinite(lo) && std::isfinite(hi);
    if (!(s.dr > 0) && !bracketed && last_step != 0) {
      // Not increasing here (an iterate inside a region with c_v <= 0) and no bracket yet:
      // look for one in the direction an increasing function has its root, with the
      // length of the last step.
      if (probe(s.r > 0 ? -std::abs(last_step) : std::abs(last_step))) return done(root_stop::zero_residual);  // (a)
      bracketed = std::isfinite(lo) && std::isfinite(hi);
      bisect = true;
    }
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
      if (!(Tn > lo && Tn < hi)) return done(root_stop::bracket_collapsed);  // (c)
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
      best_tag = sn.tag;
      return done(root_stop::zero_residual);  // (a)
    }
    const bool same_side = (sn.r < 0) == (s.r < 0);
    const bool decreased = std::abs(sn.r) < std::abs(s.r);
    if (!same_side || decreased) {
      last_step = Tn - T;
      T = Tn;
      s = sn;
      continue;
    }
    // Same side, |r| not decreased.
    record(Tn, sn);
    if (newton && probe(Tn - T)) return done(root_stop::zero_residual);  // (a)
    if (!(std::isfinite(lo) && std::isfinite(hi))) return out;  // no sign change: not increasing here
    bisect = true;  // stay at T and shrink the bracket
  }
}

}  // namespace stdg::eos::surrogate_b
