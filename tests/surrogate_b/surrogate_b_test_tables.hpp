#pragma once
// Test tables for the candidate (B) runtime EOS (WP L2-C, issue #54): small Helmholtz phase
// tables fitted to the IF97 reference at Chebyshev-Gauss-Lobatto nodes, in the layout of
// include/stdg/eos/surrogate_b/table.hpp. They exercise every feature of the format
// (logarithmic and linear density coordinate, both shear directions, carried logarithm,
// extension, blend) on reduced domains; the production tables come from the L2-A pipeline.
//
// The degree of each table is the smallest of a fixed ladder for which the tolerances of
// the T3 chapter (Sect. 7, decision D-1), stored in the table header, hold on the builder's
// check states -- the rule of the pipeline (T3 Sect. 12.1, step 4).

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <vector>

#include "stdg/cheb/runtime.hpp"
#include "stdg/eos/if97/if97.hpp"
#include "stdg/eos/surrogate_b/surrogate_b.hpp"

namespace sbt {

using stdg::real;
namespace sb = stdg::eos::surrogate_b;
namespace if97 = stdg::eos::if97;

/// Deterministic uniform numbers in [0, 1) (independent of the standard library's
/// distribution implementations).
class uniform {
public:
  explicit uniform(std::uint64_t seed) : gen_(seed) {}
  real operator()() { return static_cast<real>(gen_() >> 11) * 0x1.0p-53; }
  real operator()(real a, real b) { return a + (b - a) * (*this)(); }

private:
  std::mt19937_64 gen_;
};

/// IF97 state at (rho, T) with a given equation.
inline if97::State reference(if97::Equation eq, real rho, real T) {
  return if97::evaluate_rhoT(eq, rho, T).value();
}

/// Chebyshev coefficients of the interpolant of g at the n CGL nodes of [-1, 1].
inline std::vector<real> fit1(std::size_t n, const std::function<real(real)>& g) {
  std::vector<real> x(n), v(n), c(n);
  stdg::cheb::cgl_nodes(n - 1, x);
  for (std::size_t k = 0; k < n; ++k) v[k] = g(x[k]);
  stdg::cheb::values_to_coeffs(v, c);
  return c;
}

/// Physical point (rho, T) of the reference point (X, u) of a patch.
inline void physical(const sb::patch& P, real X, real u, real& rho, real& T) {
  const real prim = P.u0 + P.hu * u;
  const real xi = stdg::cheb::eval(std::span<const real>(P.a), u) +
                  stdg::cheb::eval(std::span<const real>(P.w), u) * X;
  const real q = P.shear == sb::shear_axis::in_density ? xi : prim;
  T = P.shear == sb::shear_axis::in_density ? prim : xi;
  rho = P.dens == sb::density_coordinate::log_rho ? std::exp(q) : q;
}

/// Fill the potential coefficients of a patch whose geometry is set: tensor CGL
/// interpolation of f(rho, T) - carried * T * ln(rho).
inline void fit_potential(sb::patch& P, std::size_t nx, std::size_t ny, if97::Equation eq) {
  P.nx = nx;
  P.ny = ny;
  std::vector<real> X(nx), U(ny), V(nx * ny), tmp(nx * ny), col(nx), ccol(nx);
  stdg::cheb::cgl_nodes(nx - 1, X);
  stdg::cheb::cgl_nodes(ny - 1, U);
  for (std::size_t i = 0; i < nx; ++i)
    for (std::size_t j = 0; j < ny; ++j) {
      real rho = 0, T = 0;
      physical(P, X[i], U[j], rho, T);
      V[i * ny + j] = reference(eq, rho, T).helmholtz.f(0, 0) - P.carried * T * std::log(rho);
    }
  for (std::size_t i = 0; i < nx; ++i)
    stdg::cheb::values_to_coeffs(std::span<const real>(V).subspan(i * ny, ny),
                                 std::span<real>(tmp).subspan(i * ny, ny));
  P.c.assign(nx * ny, 0);
  for (std::size_t j = 0; j < ny; ++j) {
    for (std::size_t i = 0; i < nx; ++i) col[i] = tmp[i * ny + j];
    stdg::cheb::values_to_coeffs(col, ccol);
    for (std::size_t i = 0; i < nx; ++i) P.c[i * ny + j] = ccol[i];
  }
}

/// Tolerances of T3 Sect. 7 (decision D-1).
inline sb::tolerances t3_tolerances() { return {1e-3, 1e-6, 1e-4, 1e-4}; }

struct errors {
  real T = 0, p = 0, c2 = 0, cv = 0;
  std::size_t states = 0;  ///< states compared
  [[nodiscard]] bool within(const sb::tolerances& t) const {
    return T <= t.T_abs && p <= t.p_rel_rc2 && c2 <= t.c2_rel && cv <= t.cv_rel;
  }
};

/// Largest deviations from IF97 at the same (rho, e) over the states of one patch (pure
/// zone): `count` random interior states of the reference square and a sweep of its four
/// edges including the corners, where interpolation errors are largest (T3 Sect. 11.1:
/// the state set contains interior, edge and corner states).
/// `accept` restricts the states to a declared domain (default: the whole square).
inline errors measure(const sb::phase_table& table, std::size_t ipatch, if97::Equation eq,
                      std::uint64_t seed, std::size_t count,
                      const std::function<bool(real, real, const if97::State&)>& accept = {}) {
  const sb::helmholtz_eos eos(table);
  const sb::patch& P = table.patches[ipatch];
  uniform rnd(seed);
  errors m;
  bool failed = false;
  const auto visit = [&](real X, real u) {
    real rho = 0, T = 0;
    physical(P, X, u, rho, T);
    const real zeta = table.blend == sb::blend_coordinate::temperature ? T : std::log(rho);
    for (const sb::band& b : table.bands)
      if (zeta > b.lo && zeta < b.hi) return;  // blend zone
    // Skip states that belong to the pure zone of another patch.
    std::size_t zone = 0;
    while (zone < table.bands.size() && zeta >= table.bands[zone].hi) ++zone;
    if (zone != ipatch) return;
    const if97::State ref = reference(eq, rho, T);
    if (accept && !accept(rho, T, ref)) return;
    ++m.states;
    const sb::state<real> s = eos.eval(rho, ref.props.u);
    if (s.st == sb::status::invalid) {
      failed = true;
      return;
    }
    m.T = std::max(m.T, std::abs(s.T - T));
    m.p = std::max(m.p, std::abs(s.p - ref.props.p) / (rho * ref.props.w2));
    m.c2 = std::max(m.c2, std::abs(s.c2 / ref.props.w2 - 1));
    m.cv = std::max(m.cv, std::abs(s.cv / ref.props.cv - 1));
  };
  for (std::size_t k = 0; k < count; ++k) visit(rnd(-1, 1), rnd(-1, 1));
  constexpr int edge_points = 96;
  for (int k = 0; k <= edge_points; ++k) {
    const real t = -1 + 2 * static_cast<real>(k) / edge_points;
    visit(-1, t);
    visit(1, t);
    visit(t, -1);
    visit(t, 1);
  }
  if (failed) m.T = m.p = m.c2 = m.cv = std::numeric_limits<real>::infinity();
  return m;
}

inline constexpr std::uint64_t builder_seed = 20261216;

/// Smallest number of terms of the ladder for which make(n) meets its header tolerances
/// on the builder's check states of every patch.
template <class Make>
sb::phase_table smallest(Make&& make, if97::Equation eq) {
  sb::phase_table t;
  for (const std::size_t n : {9u, 13u, 17u, 21u, 25u, 29u}) {
    t = make(n);
    bool ok = true;
    for (std::size_t i = 0; i < t.patches.size(); ++i)
      ok = ok && measure(t, i, eq, builder_seed + i, 400).within(t.tol);
    if (ok) break;
  }
  return t;
}

// --------------------------------------------------------------------------- liquid
// Region 1, two patches in temperature (300-400 K, 380-480 K) blended over 385-395 K; the
// band in ln(rho) lies between the isobars 3 MPa and 20 MPa.
inline sb::patch liquid_patch(real T_lo, real T_hi, std::size_t n, real p_lo = 3e6, real p_hi = 20e6) {
  sb::patch P;
  P.dens = sb::density_coordinate::log_rho;
  P.shear = sb::shear_axis::in_density;
  P.u0 = (T_lo + T_hi) / 2;
  P.hu = (T_hi - T_lo) / 2;
  const auto q = [&](real p, real u) {
    return std::log(if97::evaluate_pT(if97::Equation::region1, p, P.u0 + P.hu * u).value().props.rho);
  };
  P.a = fit1(9, [&](real u) { return (q(p_hi, u) + q(p_lo, u)) / 2; });
  P.w = fit1(9, [&](real u) { return (q(p_hi, u) - q(p_lo, u)) / 2; });
  P.carried = 0;
  P.dmax_x = 1;
  P.dmax_u = 0.25;
  fit_potential(P, n, n, if97::Equation::region1);
  return P;
}

inline sb::phase_table liquid_table(std::size_t n) {
  sb::phase_table t;
  t.patches = {liquid_patch(300, 400, n), liquid_patch(380, 480, n)};
  t.blend = sb::blend_coordinate::temperature;
  t.bands = {{385, 395}};
  t.tol = t3_tolerances();
  return t;
}
inline sb::phase_table liquid_table() { return smallest([](std::size_t n) { return liquid_table(n); }, if97::Equation::region1); }

// Region 1 near the density maximum of liquid water (277 K at 0.1 MPa): one patch on
// 273.16-320 K between the isobars 0.05 MPa and 10 MPa.
inline sb::phase_table cold_liquid_table(std::size_t n) {
  sb::phase_table t;
  t.patches = {liquid_patch(273.16, 320, n, 0.05e6, 10e6)};
  t.blend = sb::blend_coordinate::temperature;
  t.tol = t3_tolerances();
  return t;
}
inline sb::phase_table cold_liquid_table() {
  return smallest([](std::size_t n) { return cold_liquid_table(n); }, if97::Equation::region1);
}

// --------------------------------------------------------------------------- vapour
// Region 2 (eq. 15), 0.5-10 kg/m^3 in ln(rho); the temperature band runs from a line above
// saturation, 440 K + 60 K x, to 700 K; the ideal part R T ln(rho) is carried.
inline sb::phase_table vapour_table(std::size_t n) {
  sb::patch P;
  P.dens = sb::density_coordinate::log_rho;
  P.shear = sb::shear_axis::in_temperature;
  const real q_lo = std::log(0.5), q_hi = std::log(10.0);
  P.u0 = (q_lo + q_hi) / 2;
  P.hu = (q_hi - q_lo) / 2;
  P.a = {570.0, 30.0};
  P.w = {130.0, -30.0};
  P.carried = if97::R;
  P.dmax_x = 0.25;
  P.dmax_u = 0.25;
  fit_potential(P, n, n, if97::Equation::region2);
  sb::phase_table t;
  t.patches = {P};
  t.blend = sb::blend_coordinate::log_rho;
  t.tol = t3_tolerances();
  return t;
}
inline sb::phase_table vapour_table() { return smallest([](std::size_t n) { return vapour_table(n); }, if97::Equation::region2); }

// --------------------------------------------------------------------------- region 3
// Liquid side of region 3: rectangle 580-700 kg/m^3, 625-655 K, linear density coordinate,
// n_1 R T ln(rho) carried (the remainder is a polynomial of degree 11 in rho).
inline sb::phase_table region3_table(std::size_t n) {
  sb::patch P;
  P.dens = sb::density_coordinate::lin_rho;
  P.shear = sb::shear_axis::in_density;
  P.u0 = 640;
  P.hu = 15;
  P.a = {640.0};
  P.w = {60.0};
  P.carried = 1.0658070028513 * if97::R;
  P.dmax_x = 0.25;
  P.dmax_u = 0.25;
  fit_potential(P, 13, n, if97::Equation::region3);
  sb::phase_table t;
  t.patches = {P};
  t.blend = sb::blend_coordinate::temperature;
  t.tol = t3_tolerances();
  return t;
}
inline sb::phase_table region3_table() { return smallest([](std::size_t n) { return region3_table(n); }, if97::Equation::region3); }

}  // namespace sbt
