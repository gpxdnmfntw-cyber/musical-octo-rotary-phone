#pragma once
// Number of solutions of g(T) = target along a line of constant density (candidate (B), WP
// L2-C, issue #54; review items B2 and B3 of PR #83). Used where an inverse of the
// potential can be multi-valued:
//
//   * T(rho, e), g = e_B(rho, .): not unique where c_v <= 0 (non-concave f) between
//     solutions, which the blend of two patches can produce in a temperature band;
//   * T(rho, p), g = p_B(rho, .): not unique near the density maximum of liquid water,
//     where (dp/dT)_rho changes sign.
//
// Method. g is sampled with g' and g'' (order-3 jet of f) at given nodes in increasing T.
// Between two consecutive valid nodes:
//   (1) g' has opposite signs at the nodes: its zero (an extremum of g) is located by the
//       exact-event root solve of inversion.hpp on g' (derivative g'');
//   (2) g' has the same sign but g'' shows an interior extremum of g' that turns towards
//       zero (for g' > 0: g'' < 0 at the left node and > 0 at the right one): that extremum
//       is located by the same solve on g'' (secant slope), and if g' takes the other sign
//       at any point evaluated on the way, its two zeros are located as in (1).
// g is monotone between the points of the resulting sequence (nodes and extrema), so the
// solutions of g = target are counted exactly from the signs of g - target along it: a sign
// change is one solution, a zero at a node one, a zero at an extremum two (tangency). Where
// a node cannot be evaluated (outside the declared table set), the edge of the valid set is
// located by bisection to neighbouring floating-point numbers and the line is split there.
//
// Every decision is an exact sign or event (PLAN.md D16). What is assumed is resolution:
// at most one zero of g' or one extremum of g' between consecutive nodes. The callers take
// the nodes from the table (CGL nodes (Chebyshev extreme points), as many as the largest number
// of terms of the series involved), and the tests check the count against a dense scan.

#include <array>
#include <cmath>
#include <cstddef>

#include "stdg/eos/surrogate_b/inversion.hpp"
#include "stdg/eos/surrogate_b/scalar.hpp"

namespace stdg::eos::surrogate_b::detail {

/// g(T), g'(T), g''(T) at one point of the line; valid = the potential could be evaluated.
struct line_sample {
  bool valid = false;
  real g = 0, d = 0, dd = 0;
};

/// Two evaluated points of a monotone piece enclosing one solution (g - target of opposite
/// signs), or lo == hi at an exact solution.
struct enclosure {
  real lo = nan_v, hi = nan_v;
  real g_lo = nan_v, g_hi = nan_v;
};

/// Result of a walk along the line.
struct line_census {
  static constexpr std::size_t max_kept = 8;
  int roots = 0;          ///< solutions of g = target; a tangency counts twice
  bool monotone = true;   ///< g' kept its sign (no extremum of g found)
  std::array<enclosure, max_kept> found{};  ///< enclosures of the first solutions, in increasing T
  std::size_t kept = 0;   ///< entries of `found` filled (a tangency is kept once)
  int evaluations = 0;
};

/// Feed the nodes in increasing order with node(T); read the result with census().
template <class Fn>
class line_walk {
public:
  line_walk(Fn& fn, real target) noexcept : fn_(fn), target_(target) {}

  void node(real T) noexcept {
    const line_sample s = sample(T);
    if (!s.valid) {
      if (have_prev_) {
        real Te = T_prev_;
        line_sample se = s_prev_;
        edge(T, Te, se);
        if (Te != T_prev_) {
          between(T_prev_, s_prev_, Te, se);
          push(Te, se.g, se.d == 0);
        }
        seq_empty_ = true;  // the line is split here
      }
      have_prev_ = false;
      have_invalid_ = true;
      T_invalid_ = T;
      return;
    }
    if (!have_prev_) {
      if (have_invalid_) {
        real Te = T;
        line_sample se = s;
        edge(T_invalid_, Te, se);
        push(Te, se.g, se.d == 0);
        if (Te != T) {
          between(Te, se, T, s);
          push(T, s.g, s.d == 0);
        }
      } else {
        push(T, s.g, s.d == 0);
      }
    } else {
      between(T_prev_, s_prev_, T, s);
      push(T, s.g, s.d == 0);
    }
    have_prev_ = true;
    T_prev_ = T;
    s_prev_ = s;
  }

  [[nodiscard]] const line_census& census() const noexcept { return c_; }

private:
  line_sample sample(real T) noexcept {
    ++c_.evaluations;
    return fn_(T);
  }

  /// Last valid point between the valid point Tv (sample sv, updated) and the invalid point
  /// Ti, by bisection until no floating-point number lies between them.
  void edge(real Ti, real& Tv, line_sample& sv) noexcept {
    for (;;) {
      const real m = Tv + (Ti - Tv) / 2;
      if (m == Tv || m == Ti) return;
      const line_sample s = sample(m);
      if (s.valid) {
        Tv = m;
        sv = s;
      } else {
        Ti = m;
      }
    }
  }

  /// Zero of g' in (Ta, Tb), where g' has opposite non-zero signs at the two points.
  real zero_of_slope(real Ta, const line_sample& a, real Tb, line_sample& out) noexcept {
    const real sg = a.d < 0 ? real{1} : real{-1};  // r = sg g' increases from Ta to Tb
    auto fn = [&](real T) {
      const line_sample s = sample(T);
      return root_sample{s.valid, sg * s.d, sg * s.dd};
    };
    const root_result r = solve_increasing(fn, Ta, root_sample{true, sg * a.d, sg * a.dd}, Ta, Tb);
    const real Tz = r.found ? r.T : Ta + (Tb - Ta) / 2;
    out = sample(Tz);
    return Tz;
  }

  /// Extrema of g between two consecutive valid samples (cases (1) and (2) of the header).
  void between(real Ta, const line_sample& a, real Tb, const line_sample& b) noexcept {
    if (a.d == 0 || b.d == 0) return;  // a zero of g' at a node is pushed with the node
    if ((a.d > 0) != (b.d > 0)) {
      line_sample z;
      const real Tz = zero_of_slope(Ta, a, Tb, z);
      if (z.valid) push(Tz, z.g, true);
      c_.monotone = false;
      return;
    }
    const bool up = a.d > 0;
    if (!(up ? (a.dd < 0 && b.dd > 0) : (a.dd > 0 && b.dd < 0))) return;
    // Extremum of g' inside, turned towards zero: locate it and watch the sign of g'.
    const real sg = up ? real{1} : real{-1};  // r = sg g'' increases from Ta to Tb
    bool flip = false;
    real Tm = 0, T_last = Tb, r_last = sg * b.dd;
    line_sample sm;
    auto fn = [&](real T) {
      if (flip) return root_sample{};  // found: the solve ends by halving without evaluations
      const line_sample s = sample(T);
      if (!s.valid) return root_sample{};
      if (up ? !(s.d > 0) : !(s.d < 0)) {
        flip = true;
        Tm = T;
        sm = s;
        return root_sample{};
      }
      const real r = sg * s.dd;
      const real dr = T != T_last ? (r - r_last) / (T - T_last) : real{0};  // secant slope
      T_last = T;
      r_last = r;
      return root_sample{true, r, dr};
    };
    const real slope = sg * (b.dd - a.dd) / (Tb - Ta);
    (void)solve_increasing(fn, Ta, root_sample{true, sg * a.dd, slope}, Ta, Tb);
    if (!flip) return;
    c_.monotone = false;
    if (sm.d == 0) return;  // g' touches zero: no change of monotonicity
    line_sample z1, z2;
    const real T1 = zero_of_slope(Ta, a, Tm, z1);
    const real T2 = zero_of_slope(Tm, sm, Tb, z2);
    if (z1.valid) push(T1, z1.g, true);
    if (z2.valid) push(T2, z2.g, true);
  }

  void push(real T, real g, bool extremum) noexcept {
    const int s = g > target_ ? 1 : (g < target_ ? -1 : 0);
    if (seq_empty_) {
      if (s == 0) exact(T, g, extremum);
      seq_empty_ = false;
    } else if (seq_s_ * s < 0) {
      ++c_.roots;
      keep({seq_T_, T, seq_g_, g});
    } else if (s == 0 && seq_s_ != 0) {
      exact(T, g, extremum);
    }
    seq_T_ = T;
    seq_g_ = g;
    seq_s_ = s;
  }

  void exact(real T, real g, bool extremum) noexcept {
    c_.roots += extremum ? 2 : 1;
    keep({T, T, g, g});
  }

  void keep(const enclosure& x) noexcept {
    if (c_.kept < c_.found.size()) c_.found[c_.kept++] = x;
  }

  Fn& fn_;
  real target_;
  line_census c_;
  bool have_prev_ = false, have_invalid_ = false;
  real T_prev_ = 0, T_invalid_ = 0;
  line_sample s_prev_;
  bool seq_empty_ = true;
  real seq_T_ = 0, seq_g_ = 0;
  int seq_s_ = 0;
};

}  // namespace stdg::eos::surrogate_b::detail
