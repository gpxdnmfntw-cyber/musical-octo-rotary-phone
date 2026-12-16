// Wall friction and form losses (WP-FRIC, issue #85): friction factor, pointwise sources,
// exact Jacobians against complex step, entropy sign, rest state and flow reversal, kernels.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <exception>
#include <limits>
#include <random>
#include <vector>

#include "euler_test_util.hpp"
#include "stdg/euler/euler.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::euler;
using cplx = std::complex<real>;

namespace {

constexpr real eps = std::numeric_limits<real>::epsilon();

// Colebrook (Darcy, constant 3.71) values computed by tools/friction/colebrook_table.py
// (mpmath, 50 digits).
struct cb_row {
  real Re, r, f;
};
constexpr cb_row colebrook_table[] = {
    {4e3, 0, 0.039907014055634898},      {4e3, 1e-6, 0.039908026709302129},
    {4e3, 1e-4, 0.040008158201962504},   {4e3, 1e-3, 0.040907716850295931},
    {4e3, 1e-2, 0.04905963186519052},    {4e3, 5e-2, 0.076903991326328212},
    {1e4, 0, 0.030882950353487691},      {1e4, 1e-6, 0.030884493919760639},
    {1e4, 1e-4, 0.031036797782255843},   {1e4, 1e-3, 0.032377890056709892},
    {1e4, 1e-2, 0.043099127389389666},   {1e4, 5e-2, 0.073714682259022163},
    {1e5, 0, 0.017989773084273838},      {1e5, 1e-6, 0.017995178589031279},
    {1e5, 1e-4, 0.01851249948164709},    {1e5, 1e-3, 0.022165459965379807},
    {1e5, 1e-2, 0.038470002733361505},   {1e5, 5e-2, 0.071691606542657563},
    {1e6, 0, 0.011645040997991623},      {1e6, 1e-6, 0.011668093417720503},
    {1e6, 1e-4, 0.013437558049336375},   {1e6, 1e-3, 0.019931175126555065},
    {1e6, 1e-2, 0.037930274052255918},   {1e6, 5e-2, 0.07148413344620058},
    {1e7, 0, 0.0081026694308749133},     {1e7, 1e-6, 0.0082128912478542616},
    {1e7, 1e-4, 0.012160323286045669},   {1e7, 1e-3, 0.01965422222961737},
    {1e7, 1e-2, 0.037875260125085045},   {1e7, 5e-2, 0.071463331405988607},
    {1e8, 0, 0.0059404663516367614},     {1e8, 1e-6, 0.0064314769096691373},
    {1e8, 1e-4, 0.011992946881127687},   {1e8, 1e-3, 0.019625744817310945},
    {1e8, 1e-2, 0.037869747926222083},   {1e8, 5e-2, 0.071461250651359422},
};

const friction_options cc{friction_correlation::churchill_colebrook};
const friction_options ch{friction_correlation::churchill_1977};

/// Churchill (1977) as printed (Benavides-Munoz 2024, Eqs. 12-14), evaluated directly.
real churchill_published(real Re, real r) {
  const real A = std::pow(2.457 * std::log(1.0 / (std::pow(7.0 / Re, 0.9) + 0.27 * r)), 16);
  const real B = std::pow(37530.0 / Re, 16);
  return 8.0 * std::pow(std::pow(8.0 / Re, 12) + std::pow(A + B, -1.5), 1.0 / 12.0);
}

/// Smooth state-dependent viscosity (verification): mu = mu0 (1 + a rho + b e).
struct linear_viscosity {
  real mu0 = 2e-5, a = 0.3, b = 1e-6;
  [[nodiscard]] viscosity_point viscosity(real rho, real e) const noexcept {
    return {mu0 * (1 + a * rho + b * e), mu0 * a, mu0 * b, eos_status::in_table};
  }
};
static_assert(Viscosity<linear_viscosity>);

/// Complex-step derivative of F: R^3 -> R (momentum source) w.r.t. q_j.
template <class Fc>
std::array<real, 3> complex_step(Fc&& F, const vec3<real>& q) {
  std::array<real, 3> d{};
  for (std::size_t j = 0; j < 3; ++j) {
    const real h = 1e-30 * std::max(std::abs(q[j]), 1.0);
    vec3<cplx> z{cplx(q[0]), cplx(q[1]), cplx(q[2])};
    z[j] += cplx(0, h);
    d[j] = F(z).imag() / h;
  }
  return d;
}

vec3<real> make_q(real rho, real u, real e, real A) { return {A * rho, A * rho * u, A * rho * (e + 0.5 * u * u)}; }

}  // namespace

// --------------------------------------------------------------------------------------
// Friction factor

STDG_TEST(colebrook_solver_matches_high_precision_table) {
  real worst = 0;
  for (const auto& row : colebrook_table) {
    const real f = colebrook_friction_factor(row.Re, row.r);
    worst = std::max(worst, std::abs(f / row.f - 1));
  }
  std::printf("  Colebrook solver vs 50-digit table: max rel. error %.2e\n", worst);
  STDG_CHECK(worst < 64 * eps);
}

STDG_TEST(friction_factor_against_colebrook) {
  // churchill_colebrook: f/f_C - 1 equals the closed-form contribution of the laminar and
  // B terms, ((8/Re)^12 A^1.5 + (1 + B/A)^-1.5)^(1/12) - 1 with A = (8/f_C)^8 (identity);
  // the deviations of both correlations from Colebrook are reported.
  real dev_cc = 0, dev_ch = 0, dev_ch_1e4 = 0;
  for (const auto& row : colebrook_table) {
    const real A = std::pow(8.0 / row.f, 8), B = std::pow(37530.0 / row.Re, 16);
    const real ratio = std::pow(std::pow(8.0 / row.Re, 12) * std::pow(A, 1.5) + std::pow(1 + B / A, -1.5), 1.0 / 12);
    const real fcc = friction_factor(row.Re, row.r, cc);
    STDG_CHECK_CLOSE(fcc / row.f, ratio, 64 * eps);
    dev_cc = std::max(dev_cc, std::abs(fcc / row.f - 1));
    const real fch = friction_factor(row.Re, row.r, ch);
    dev_ch = std::max(dev_ch, std::abs(fch / row.f - 1));
    if (row.Re >= 1e4) dev_ch_1e4 = std::max(dev_ch_1e4, std::abs(fch / row.f - 1));
  }
  std::printf("  max |f/f_Colebrook - 1| over the table: churchill_colebrook %.2e, churchill_1977 %.2e "
              "(Re >= 1e4: %.2e)\n", dev_cc, dev_ch, dev_ch_1e4);
}

STDG_TEST(churchill_1977_equals_published_formula) {
  for (real Re : {1.0, 50.0, 1e3, 2e3, 2.3e3, 3e3, 4e3, 1e4, 1e5, 1e6, 1e7, 1e8})
    for (real r : {0.0, 1e-5, 1e-3, 1e-2, 5e-2}) {
      const real f = friction_factor(Re, r, ch), g = churchill_published(Re, r);
      STDG_CHECK_CLOSE(f / g, 1.0, 64 * eps);
    }
}

STDG_TEST(laminar_limit_is_exact) {
  for (const auto& o : {cc, ch}) {
    STDG_CHECK(friction_phi(0.0, 0.0, o) == 64.0);
    STDG_CHECK(friction_phi(1e-300, 0.01, o) == 64.0);
    STDG_CHECK(friction_phi(1.0, 0.0, o) == 64.0);
    STDG_CHECK(friction_phi(100.0, 0.05, o) == 64.0);
    STDG_CHECK_CLOSE(friction_factor(1000.0, 0.0, o) * 1000.0, 64.0, 1e-10);
  }
}

STDG_TEST(friction_phi_derivative_against_complex_step) {
  real worst = 0;
  for (const auto& o : {cc, ch})
    for (real Re = 1.0; Re < 1e9; Re *= 1.37)
      for (real r : {0.0, 1e-4, 1e-2, 5e-2}) {
        const auto d = friction_phi(dual<1>::variable(Re, 0), r, o);
        const real h = 1e-30 * Re;
        const real cs = friction_phi(cplx(Re, h), r, o).imag() / h;
        STDG_CHECK(d.v == friction_phi(Re, r, o));
        const real scale = std::max(std::abs(cs), d.v / Re);
        worst = std::max(worst, std::abs(d.d[0] - cs) / scale);
      }
  std::printf("  phi'(Re): dual vs complex step, max rel. difference %.2e\n", worst);
  STDG_CHECK(worst < 1e3 * eps);
}

STDG_TEST(friction_factor_is_smooth_across_transition) {
  // Second differences of ln f on a fine log grid stay bounded (no kink): the curvature
  // in ln Re converges as the grid is refined (ratio of maxima ~1 for halved steps).
  for (const auto& o : {cc, ch}) {
    auto curv = [&](real h) {
      real m = 0;
      for (real l = std::log(500.0); l < std::log(2e4); l += h) {
        const real a = std::log(friction_factor(std::exp(l - h), 1e-3, o));
        const real b = std::log(friction_factor(std::exp(l), 1e-3, o));
        const real c = std::log(friction_factor(std::exp(l + h), 1e-3, o));
        m = std::max(m, std::abs(a - 2 * b + c) / (h * h));
      }
      return m;
    };
    const real c1 = curv(1e-2), c2 = curv(5e-3);
    std::printf("  max |d^2 ln f / d (ln Re)^2| in transition: %.3f (h=1e-2), %.3f (h=5e-3)\n", c1, c2);
    STDG_CHECK(std::abs(c2 / c1 - 1) < 0.1);
  }
}

// --------------------------------------------------------------------------------------
// Pointwise sources

STDG_TEST(wall_friction_jacobian_against_complex_step) {
  std::mt19937 g(7);
  std::uniform_real_distribution<real> U(-1, 1);
  const linear_viscosity lv;
  const constant_viscosity cv{1e-4};
  real worst = 0;
  for (int k = 0; k < 400; ++k) {
    const real A = 0.5 + 0.4 * U(g), rho = 700 + 200 * U(g), e = 1.2e6 * (1 + 0.1 * U(g));
    // velocities across 12 decades, both signs, and u = 0
    const real mag = std::pow(10.0, -9 + 11 * (0.5 + 0.5 * U(g)));
    const real u = k % 50 == 0 ? 0.0 : (U(g) > 0 ? mag : -mag);
    const wall w{0.02 + 0.01 * U(g), (k % 3) * 2e-5};
    const auto q = make_q(rho, u, e, A);
    for (const auto& o : {cc, ch})
      for (int which = 0; which < 2; ++which) {
        mat3 J{};
        std::array<real, 3> cs{};
        if (which == 0) {
          J = wall_friction_jacobian(cv, q, A, w, o);
          cs = complex_step([&](const vec3<cplx>& z) { return wall_friction(cv, z, A, w, o).force; }, q);
        } else {
          J = wall_friction_jacobian(lv, q, A, w, o);
          cs = complex_step([&](const vec3<cplx>& z) { return wall_friction(lv, z, A, w, o).force; }, q);
        }
        real s = 0;
        for (std::size_t j = 0; j < 3; ++j) s = std::max(s, std::abs(cs[j]) * std::max(std::abs(q[j]), 1e-300));
        for (std::size_t j = 0; j < 3; ++j) {
          STDG_CHECK(std::isfinite(J[1][j]));
          const real d = std::abs(J[1][j] - cs[j]) * std::max(std::abs(q[j]), 1e-300);
          worst = std::max(worst, s > 0 ? d / s : d);
        }
      }
  }
  std::printf("  dF_w/dq: dual vs complex step, max scaled difference %.2e\n", worst);
  STDG_CHECK(worst < 1e3 * eps);
}

STDG_TEST(rest_state_and_flow_reversal) {
  const constant_viscosity cv{1e-4};
  const real A = 0.3, rho = 750, e = 1.3e6;
  const wall w{0.0125, 1e-5};
  // At rest: exactly zero, Jacobian finite and equal to the laminar (Hagen-Poiseuille) value.
  const auto q0 = make_q(rho, 0.0, e, A);
  for (const auto& o : {cc, ch}) {
    STDG_CHECK(wall_friction(cv, q0, A, w, o).force == 0.0);
    const mat3 J = wall_friction_jacobian(cv, q0, A, w, o);
    const real D = w.hydraulic_diameter;
    STDG_CHECK_CLOSE(J[1][1], -32.0 * A * cv.mu / (D * D * q0[0]), 1e-14 * std::abs(J[1][1]));
    STDG_CHECK(J[1][0] == 0.0 && J[1][2] == 0.0);
  }
  STDG_CHECK(form_loss(q0, 3.0, A, 0.7 * A) == 0.0);
  STDG_CHECK(face_form_loss(q0, q0, A, A, 3.0, 0.7 * A) == 0.0);
  // Odd in u, bitwise, in every regime.
  for (real u : {1e-12, 1e-6, 1e-3, 0.1, 1.0, 5.0, 30.0}) {
    const auto qp = make_q(rho, u, e, A), qm = make_q(rho, -u, e, A);
    for (const auto& o : {cc, ch}) {
      STDG_CHECK(wall_friction(cv, qm, A, w, o).force == -wall_friction(cv, qp, A, w, o).force);
      const mat3 Jp = wall_friction_jacobian(cv, qp, A, w, o), Jm = wall_friction_jacobian(cv, qm, A, w, o);
      STDG_CHECK(Jm[1][1] == Jp[1][1]);  // d F/d q1 is even
    }
    STDG_CHECK(form_loss(qm, 2.0, A, 0.7 * A) == -form_loss(qp, 2.0, A, 0.7 * A));
  }
}

STDG_TEST(entropy_sign_of_friction_and_losses) {
  std::mt19937 g(11);
  std::uniform_real_distribution<real> U(-1, 1);
  const linear_viscosity lv;
  real min_w = 0, min_k = 0, min_face = 0;
  for (int k = 0; k < 2000; ++k) {
    const real A = 0.5 + 0.4 * U(g), rho = 1 + 900 * (0.5 + 0.5 * U(g)), e = 1e6 * (1 + 0.5 * U(g));
    const real u = 20 * U(g) * std::pow(10.0, -6 * (0.5 + 0.5 * U(g)));
    const auto q = make_q(rho, u, e, A);
    const wall w{0.01 + 0.005 * U(g), 1e-4 * (0.5 + 0.5 * U(g))};
    const real Fw = wall_friction(lv, q, A, w, cc).force;
    min_w = std::min(min_w, dissipation_rate(q, Fw));
    const real K = 5 * (0.5 + 0.5 * U(g));
    const real Aref = A * (1 + 0.5 * U(g));
    min_k = std::min(min_k, dissipation_rate(q, form_loss(q, K, A, Aref)));
    // face: traces with independent states (also opposite velocities)
    const real A2 = A * (1 + 0.1 * U(g));
    const auto q2 = make_q(rho * (1 + 0.2 * U(g)), 20 * U(g), e, A2);
    const real Fh = face_form_loss(q, q2, A, A2, K, Aref);
    const real ubar = 0.5 * (q[1] / q[0] + q2[1] / q2[0]);
    min_face = std::min(min_face, ubar * Fh);
  }
  std::printf("  min dissipation: wall %.3g, element loss %.3g, face loss %.3g\n", min_w, min_k, min_face);
  STDG_CHECK(min_w >= 0 && min_k >= 0 && min_face >= 0);
}

STDG_TEST(invalid_inputs_are_reported) {
  const constant_viscosity cv{1e-4};
  const auto q = make_q(700, 1, 1e6, 0.2);
  STDG_CHECK(wall_friction(cv, q, 0.0, wall{0.01, 0}).status == eos_status::invalid);
  STDG_CHECK(wall_friction(cv, q, 0.2, wall{0.0, 0}).status == eos_status::invalid);
  STDG_CHECK(wall_friction(cv, q, 0.2, wall{0.01, 0.04}).status == eos_status::invalid);
  STDG_CHECK(wall_friction(constant_viscosity{-1}, q, 0.2, wall{0.01, 0}).status == eos_status::invalid);
  STDG_CHECK(wall_friction(cv, vec3<real>{-1, 0, 1}, 0.2, wall{0.01, 0}).status == eos_status::invalid);
  STDG_CHECK(wall_friction(cv, vec3<real>{1, NAN, 1}, 0.2, wall{0.01, 0}).status == eos_status::invalid);
}

// --------------------------------------------------------------------------------------
// Kernels

namespace {
constexpr std::size_t N = 3;
using SK = source_kernel<N>;

std::vector<real> element_from(const std::function<vec3<real>(real, real)>& q) {
  // Coefficients of the CGL interpolant of q(xi, tau) (degree N in both).
  std::vector<real> U(element_size<N>);
  constexpr std::size_t nc = (N + 1) * (N + 1);
  for (std::size_t c = 0; c < 3; ++c) {
    const auto f = typed::sample<N, N>([&](real x, real t) { return q(x, t)[c]; });
    typed::from_nodes(f).store(std::span<real, nc>(U.data() + c * nc, nc));
  }
  return U;
}
}  // namespace

STDG_TEST(volume_source_tangent_matches_finite_differences) {
  const linear_viscosity lv;
  element_geometry<N> geo{};
  geo.area[0] = 0.3;
  geo.area[1] = 0.02;
  friction_geometry<N> fg{};
  fg.ds_dxi = 0.4;
  fg.hydraulic_diameter = constant_series<N>(0.0125);
  fg.hydraulic_diameter[1] = 5e-4;
  fg.roughness = 2e-6;
  fg.loss_coefficient = 1.5;
  fg.loss_area = 0.25;
  fg.loss_shape[1] = 0.3;
  const auto U = element_from([](real x, real t) {
    const real A = 0.3 + 0.02 * x, rho = 750 + 10 * x - 5 * t, u = 2.0 * std::sin(1.3 * x + 0.4 * t) + 0.3;
    return make_q(rho, u, 1.3e6 + 1e4 * t, A);
  });
  std::vector<real> dU(U.size());
  std::mt19937 g(3);
  std::uniform_real_distribution<real> R(-1, 1);
  for (std::size_t i = 0; i < U.size(); ++i) dU[i] = R(g) * (std::abs(U[i]) + 1e-3 * std::abs(U[0]));
  for (const auto& o : {cc, ch}) {
    std::vector<real> t(U.size(), 0.0), p1(U.size()), m1(U.size()), p2(U.size()), m2(U.size());
    STDG_CHECK(SK::add_volume_source_tangent(lv, U, dU, geo, fg, t, o) == eos_status::in_table);
    const real h = 1e-4;
    auto at = [&](real s, std::vector<real>& out) {
      std::vector<real> V(U);
      for (std::size_t i = 0; i < U.size(); ++i) V[i] += s * h * dU[i];
      std::fill(out.begin(), out.end(), 0.0);
      (void)SK::add_volume_source(lv, V, geo, fg, out, o);
    };
    at(1, p1);
    at(-1, m1);
    at(2, p2);
    at(-2, m2);
    real d = 0, s = 0;
    for (std::size_t i = 0; i < U.size(); ++i) {
      const real fd = (8 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12 * h);
      d = std::max(d, std::abs(fd - t[i]));
      s = std::max(s, std::abs(t[i]));
    }
    std::printf("  volume source tangent vs 4th-order FD: rel. difference %.2e\n", d / s);
    STDG_CHECK(d / s < 1e-8);
  }
}

STDG_TEST(volume_source_of_uniform_state_is_the_pointwise_source) {
  const constant_viscosity cv{9e-5};
  element_geometry<N> geo{};
  geo.area[0] = 0.25;
  friction_geometry<N> fg{};
  fg.ds_dxi = 0.7;
  fg.hydraulic_diameter = constant_series<N>(0.02);
  fg.roughness = 1e-6;
  const real K = 2.5, Aref = 0.2;
  fg.loss_coefficient = K;
  fg.loss_area = Aref;
  const auto q = make_q(720, 4.0, 1.25e6, 0.25);
  const auto U = element_from([&](real, real) { return q; });
  std::vector<real> out(U.size(), 0.0);
  STDG_CHECK(SK::add_volume_source(cv, U, geo, fg, out) == eos_status::in_table);
  const real Fw = wall_friction(cv, q, 0.25, wall{0.02, 1e-6}).force;
  constexpr std::size_t nc = (N + 1) * (N + 1);
  const real expect = -fg.ds_dxi * Fw - form_loss(q, K / 2, 0.25, Aref);
  STDG_CHECK_CLOSE(out[nc], expect, 1e-13 * std::abs(expect));
  for (std::size_t m = 0; m < U.size(); ++m)
    if (m != nc) STDG_CHECK(std::abs(out[m]) <= 1e-13 * std::abs(expect));
  // integral over xi of the element loss is the dynamic-head force A K rho u_ref|u_ref|/2
  const real uref = 4.0 * 0.25 / Aref;
  STDG_CHECK_CLOSE(2.0 * form_loss(q, K / 2, 0.25, Aref), -0.25 * K * 720 * uref * uref / 2,
                   1e-14 * std::abs(form_loss(q, K, 0.25, Aref)));
}

STDG_TEST(sources_vanish_at_hydrostatic_rest_with_gravity) {
  // Inclined pipe, constant density, p = p0 - rho0 phi: the Euler volume term balances
  // (docs/euler.md) and the friction/loss sources add exactly zero.
  const stiffened_gas eos{};
  element_geometry<N> geo{};
  geo.area = constant_series<N>(0.2);
  geo.phi[1] = 9.81 * 0.5;  // phi = g z, z linear in xi
  const real rho0 = 750, p0 = 15.5e6;
  const auto U = element_from([&](real x, real) {
    const real phi = 9.81 * 0.5 * x;
    return to_conservative(eos, rho0, 0.0, p0 - rho0 * phi, 0.2);
  });
  std::vector<real> V(U.size(), 0.0), V2(U.size(), 0.0);
  STDG_CHECK(element_kernel<N>::volume_term(eos, U, geo, V) == eos_status::in_table);
  V2 = V;
  friction_geometry<N> fg{};
  fg.ds_dxi = 0.5;
  fg.hydraulic_diameter = constant_series<N>(0.01);
  fg.loss_coefficient = 10.0;
  fg.loss_area = 0.15;
  STDG_CHECK(SK::add_volume_source(constant_viscosity{1e-4}, U, geo, fg, V2) == eos_status::in_table);
  for (std::size_t i = 0; i < V.size(); ++i) STDG_CHECK(V2[i] == V[i]);
  // the face loss is also exactly zero at rest: fluctuations with and without K agree bitwise
  const auto tl = xi_trace<N>(U, +1), tr = xi_trace<N>(U, -1);
  fluctuation_options fo{};
  fo.form_loss = 4.0;
  fo.form_loss_area = 0.15;
  const auto f0 = element_kernel<N>::face_fluctuations(eos, tl, tr, face_geometry(geo, +1), face_geometry(geo, -1));
  const auto fk = element_kernel<N>::face_fluctuations(eos, tl, tr, face_geometry(geo, +1), face_geometry(geo, -1), fo);
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t b = 0; b <= N; ++b) STDG_CHECK(f0.dm[c][b] == fk.dm[c][b] && f0.dp[c][b] == fk.dp[c][b]);
}

STDG_TEST(face_loss_enters_the_fluctuations) {
  const stiffened_gas eos{};
  const real A = 0.4, rho = 700, u = -3.0, p = 15.5e6, K = 1.7, Aref = 0.3;
  const geometry g{A, 0.0};
  fluctuation_options fo{};
  fo.form_loss = K;
  fo.form_loss_area = Aref;
  const auto q = to_conservative(eos, rho, u, p, A);
  const real F = face_form_loss(q, q, A, A, K, Aref);
  STDG_CHECK_CLOSE(F, -form_loss(q, K, A, Aref), 1e-13 * std::abs(F));  // same convention as the element loss
  const real uref = u * A / Aref;
  STDG_CHECK_CLOSE(F, A * K * rho * uref * std::abs(uref) / 2, 1e-13 * std::abs(F));  // A dp_K, reference head
  // equal traces: D^- + D^+ = F^ in momentum only
  const auto r = fluctuations(eos, q, q, g, g, fo);
  STDG_CHECK_CLOSE(r.dm[1] + r.dp[1], F, 1e-12 * std::abs(F));
  STDG_CHECK(std::abs(r.dm[0] + r.dp[0]) <= 1e-12 * std::abs(q[0]) && std::abs(r.dm[2] + r.dp[2]) <= 1e-12 * std::abs(q[2]));
  // the loss-balancing jump (same rho, u; p_R = p_L - F^/A) is stationary in momentum:
  // no acoustic dissipation, D^-_mom = D^+_mom = 0
  const auto qr = to_conservative(eos, rho, u, p - F / A, A);
  const auto s = fluctuations(eos, q, qr, g, g, fo);
  STDG_CHECK(std::abs(s.dm[1]) <= 1e-9 * std::abs(F) && std::abs(s.dp[1]) <= 1e-9 * std::abs(F));
  STDG_CHECK(std::abs(s.dm[0]) <= 1e-12 * std::abs(q[1]) && std::abs(s.dp[0]) <= 1e-12 * std::abs(q[1]));
  // and its exact Jacobian is the one of fluctuation_jacobian (dual numbers) vs FD
  const auto J = fluctuation_jacobian(eos, q, qr, g, g, fo);
  const auto fd = euler::test::fd_jacobian([&](const vec3<real>& x) { return fluctuations(eos, x, qr, g, g, fo).dm; }, q);
  STDG_CHECK(euler::test::rel_diff(J.dm_dql, fd) < 1e-7);
  // a loss without its reference area is rejected (D33: every K comes with its area)
  fluctuation_options bad{};
  bad.form_loss = K;
  bool threw = false;
  try {
    (void)fluctuations(eos, q, qr, g, g, bad);
  } catch (const std::exception&) {
    threw = true;
  }
  STDG_CHECK(threw);
}

// --------------------------------------------------------------------------------------
// Exact derivatives with respect to the loss coefficient K (D33: calibrated K are unknowns)

STDG_TEST(loss_coefficient_derivatives_against_complex_step) {
  // Pointwise: element loss, face loss and junction (node row M) loss, dual/closed form vs
  // complex step in K (the complex arithmetic runs through the same formula with K + ih).
  std::mt19937 g(5);
  std::uniform_real_distribution<real> U(-1, 1);
  real worst = 0;
  for (int k = 0; k < 200; ++k) {
    const real A = 0.5 + 0.4 * U(g), A2 = A * (1 + 0.1 * U(g)), Aref = A * (1 + 0.5 * U(g));
    const real rho = 700 + 50 * U(g), u = 10 * U(g), K = 3 * (0.5 + 0.5 * U(g));
    const auto q = make_q(rho, u, 1.2e6, A), q2 = make_q(rho * (1 + 0.1 * U(g)), 10 * U(g), 1.2e6, A2);
    const real h = 1e-30;
    const vec3<cplx> qc{cplx(q[0]), cplx(q[1]), cplx(q[2])}, q2c{cplx(q2[0]), cplx(q2[1]), cplx(q2[2])};
    const real cs_e = form_loss(qc, cplx(K, h), A, Aref).imag() / h;
    const real cs_f = face_form_loss(qc, q2c, A, A2, cplx(K, h), Aref).imag() / h;
    const real mdot = q[1];
    const real cs_n = node_form_loss(cplx(mdot), cplx(rho), cplx(K, h), Aref).imag() / h;
    const real de = form_loss_dK(q, A, Aref), df = face_form_loss_dK(q, q2, A, A2, Aref),
               dn = node_form_loss_dK(mdot, rho, Aref);
    auto rel = [](real a, real b) { return std::abs(a - b) / std::max(std::abs(b), 1e-300); };
    if (u != 0) worst = std::max({worst, rel(de, cs_e), rel(df, cs_f), rel(dn, cs_n)});
    // linearity: the source is K times its derivative
    STDG_CHECK_CLOSE(form_loss(q, K, A, Aref), K * de, 1e-14 * std::abs(K * de) + 1e-300);
    STDG_CHECK_CLOSE(node_form_loss(mdot, rho, K, Aref), K * dn, 1e-14 * std::abs(K * dn) + 1e-300);
  }
  std::printf("  dF_K/dK (element, face, node) vs complex step: max rel. difference %.2e\n", worst);
  STDG_CHECK(worst < 4 * eps);
}

STDG_TEST(face_fluctuation_derivative_in_K) {
  // fluctuations_dK (dual numbers, K seeded) vs (D(2.7) - D(0.7))/2: D is affine in K at
  // fixed traces, so this quotient is the derivative up to the round-off of D itself.
  const stiffened_gas eos{};
  const real A = 0.4, A2 = 0.35, Aref = 0.3;
  const geometry gl{A, 0.0}, gr{A2, 0.1};
  const auto ql = to_conservative(eos, 700.0, 3.0, 15.5e6, A), qr = to_conservative(eos, 690.0, 3.3, 15.48e6, A2);
  fluctuation_options fo{};
  fo.form_loss = 1.7;
  fo.form_loss_area = Aref;
  for (const auto kind : {dissipation::roe, dissipation::rusanov}) {
    fo.kind = kind;
    const auto d = fluctuations_dK(eos, ql, qr, gl, gr, fo);
    auto at = [&](real K) {
      auto o = fo;
      o.form_loss = K;
      return fluctuations(eos, ql, qr, gl, gr, o);
    };
    const auto a = at(2.7), b = at(0.7);
    real worst = 0, scale = 0;
    for (std::size_t i = 0; i < 3; ++i) {
      worst = std::max({worst, std::abs((a.dm[i] - b.dm[i]) / 2.0 - d.dm[i]), std::abs((a.dp[i] - b.dp[i]) / 2.0 - d.dp[i])});
      scale = std::max({scale, std::abs(a.dm[i]), std::abs(a.dp[i])});
    }
    std::printf("  dD/dK (face, %s) vs affine difference: %.2e of |D|\n", kind == dissipation::roe ? "roe" : "rusanov",
                worst / scale);
    STDG_CHECK(worst <= 64 * eps * scale);
    // momentum: d(D^- + D^+)/dK = dF^/dK
    STDG_CHECK_CLOSE(d.dm[1] + d.dp[1], face_form_loss_dK(ql, qr, A, A2, Aref), 1e-13 * std::abs(d.dm[1] + d.dp[1]));
  }
}

STDG_TEST(volume_source_derivative_in_K) {
  // add_loss_derivative vs the affine difference of add_volume_source in K, with wall friction
  // on (it does not depend on K), and its series vs the uniform-state closed form.
  const linear_viscosity lv;
  element_geometry<N> geo{};
  geo.area[0] = 0.3;
  geo.area[1] = 0.02;
  friction_geometry<N> fg{};
  fg.ds_dxi = 0.4;
  fg.hydraulic_diameter = constant_series<N>(0.0125);
  fg.roughness = 2e-6;
  fg.loss_area = 0.25;
  fg.loss_shape[1] = 0.3;
  const auto U = element_from([](real x, real t) {
    const real A = 0.3 + 0.02 * x, rho = 750 + 10 * x - 5 * t, u = 2.0 * std::sin(1.3 * x + 0.4 * t) + 0.3;
    return make_q(rho, u, 1.3e6 + 1e4 * t, A);
  });
  std::vector<real> d(U.size(), 0.0), a(U.size(), 0.0), b(U.size(), 0.0);
  STDG_CHECK(SK::add_loss_derivative(U, geo, fg, d) == eos_status::in_table);
  fg.loss_coefficient = 2.5;
  (void)SK::add_volume_source(lv, U, geo, fg, a);
  fg.loss_coefficient = 0.5;
  (void)SK::add_volume_source(lv, U, geo, fg, b);
  real worst = 0, scale = 0;
  for (std::size_t i = 0; i < U.size(); ++i) {
    worst = std::max(worst, std::abs((a[i] - b[i]) / 2.0 - d[i]));
    scale = std::max(scale, std::abs(a[i]));
  }
  std::printf("  dV_src/dK vs affine difference: %.2e of |V_src|\n", worst / scale);
  STDG_CHECK(worst <= 256 * eps * scale);
}

int main() { return stdg::test::run_all(); }
