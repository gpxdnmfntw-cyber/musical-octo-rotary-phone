#pragma once
// Shared pump test data (WP-PUMP, #82).
//
// The tests use curves generated in the repository only (D30, ADR 0031 section 1). The INAC
// 2015 tables are not in the repository; the tests that characterize them are in
// test_pump_inac.cpp and run only when a path is given (CMake cache variable
// STDG_PUMP_INAC_FILE).
//
// Synthetic characteristic. W_H and W_B are trigonometric polynomials of degree 4 in the
// Suter angle,
//     W(theta) = e_0 + sum_{n=1}^{4} e_n cos(n theta) + o_n sin(n theta),
// with the coefficients below. They are the project's low-order least-squares fit of the
// INAC set (tools/pump/homologous_data.py fit, D30 section 1.4), rounded to three decimals,
// with e_0 recomputed so that W(pi/4) = 1/2 (the rated point h = beta = 1). They do not
// reproduce the table: the residual at its 88 points is 0.165 (head) and 0.218 (torque) at
// most, against values of order 1. They give a head that falls with flow at the rated point
// and are admissible (T6 Prop. 8.2(b)) for eta_R from below 0.5 to above 0.9.
//
// Synthetic table. synthetic_tables() samples that characteristic at the abscissae of the
// classical eight-octant tables (11 points per octant, step 0.1), so that the table
// interpolant has a derivative jump at every table point, as tabulated data do.

#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "stdg/pump/homologous.hpp"
#include "stdg/pump/node.hpp"

namespace stdg::pump::test_cases {

/// Trigonometric polynomial of degree 4 with W(pi/4) = 1/2 (see the file comment).
inline HomologousCurve trigonometric_curve(const std::array<real, 4>& e, const std::array<real, 4>& o) {
  real e0 = 0.5;
  for (std::size_t n = 1; n <= 4; ++n) {
    const real t = static_cast<real>(n) * std::atan(1.0);
    e0 -= e[n - 1] * std::cos(t) + o[n - 1] * std::sin(t);
  }
  // from_trigonometric: cosine e_0..e_5 (e_5 = 0), sine o_1..o_4.
  return HomologousCurve::from_trigonometric({e0, e[0], e[1], e[2], e[3], 0.0},
                                             {o[0], o[1], o[2], o[3]});
}

inline const HomologousCurve& synthetic_head() {
  static const HomologousCurve w =
      trigonometric_curve({0.687, 0.410, -0.113, 0.011}, {-0.987, -0.017, 0.176, -0.060});
  return w;
}

inline const HomologousCurve& synthetic_torque() {
  static const HomologousCurve w =
      trigonometric_curve({1.092, -0.018, -0.186, 0.039}, {-1.067, 0.308, 0.028, -0.088});
  return w;
}

/// The synthetic characteristic sampled as eight-octant tables (see the file comment).
inline HomologousData synthetic_tables() {
  HomologousData d;
  d.head.provenance = d.torque.provenance =
      " synthetic: degree-4 trigonometric characteristic of tests/pump/pump_cases.hpp";
  constexpr std::array<Mode, 4> modes{Mode::N, Mode::D, Mode::T, Mode::R};
  constexpr std::array<int, 4> sa{1, 1, -1, -1}, sv{1, -1, -1, 1};
  for (std::size_t mi = 0; mi < 4; ++mi)
    for (Form f : {Form::A, Form::V}) {
      Octant oh, ob;
      for (int i = 0; i <= 10; ++i) {
        // Abscissa x = v/a (A) or a/v (V), sign sa*sv, ascending.
        const int k = sa[mi] * sv[mi] > 0 ? i : i - 10;
        const real x = static_cast<real>(k) / 10;
        const real a = f == Form::A ? static_cast<real>(sa[mi]) : x * static_cast<real>(sv[mi]);
        const real v = f == Form::A ? x * static_cast<real>(sa[mi]) : static_cast<real>(sv[mi]);
        const real r = std::hypot(a, v);
        const bool rated = modes[mi] == Mode::N && k == 10;  // a = v = 1: h = beta = 1
        oh.x.push_back(x);
        ob.x.push_back(x);
        oh.y.push_back(rated ? 1.0 : (1 + x * x) * synthetic_head().w(a / r, v / r));
        ob.y.push_back(rated ? 1.0 : (1 + x * x) * synthetic_torque().w(a / r, v / r));
      }
      d.head.at(modes[mi], f) = oh;
      d.torque.at(modes[mi], f) = ob;
    }
  d.head.validate();
  d.torque.validate();
  return d;
}

/// Rated data of an illustrative large PWR coolant pump (round numbers of the right order,
/// not APR1400 data), rated efficiency eta_R = 0.8.
inline RatedData rated() {
  RatedData r;
  r.head = 100.0;
  r.flow = 6.0;
  r.speed = 125.0;
  r.density = 750.0;
  r.torque = r.density * standard_gravity * r.head * r.flow / (0.8 * r.speed);
  r.inertia = 3000.0;
  return r;
}

/// Pump model from the synthetic table at degree M (a multiple of 4). The friction torque is
/// a test input here (1 % of the rated torque per term), so that its Jacobian is exercised;
/// the library default is zero (ADR 0031 section 7).
inline PumpModel model(std::size_t M = 128) {
  static const HomologousData d = synthetic_tables();
  PumpModel m;
  m.rated = rated();
  m.friction = {0.01 * m.rated.torque, 0.01 * m.rated.torque};
  m.head_curve = fit_table(d.head, M).curve;
  m.torque_curve = fit_table(d.torque, M).curve;
  return m;
}

/// Liquid-like stiffened gas: the defaults of stdg::euler::stiffened_gas (gamma 4.4, p_inf 6e8 Pa).
inline StiffenedGas water() { return {4.4, 6.0e8, 0.0}; }

}  // namespace stdg::pump::test_cases
