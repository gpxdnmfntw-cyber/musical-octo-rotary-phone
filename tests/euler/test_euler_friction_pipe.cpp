// Steady fully developed pipe flow with wall friction (WP-FRIC, issue #85): the discrete
// steady state of the Euler kernels plus the friction source against the closed-form Fanno
// solution (constant area, adiabatic, constant Darcy f) and the Darcy-Weisbach pressure drop,
// for laminar and turbulent Reynolds numbers; convergence order; form-loss pressure drop.
//
// Steady residual of element e (tau-constant states, b = 0 rows):
//   R_e = V_e + V_src,e + l^+ D^-(right face) + l^- D^+(left face) = 0,
// with the exact inlet and outlet states as ghost states (weak, upwind boundary data).
// The root is found by Newton with a central-difference iteration matrix (test driver only;
// the root does not depend on the iteration matrix) until the residual stops decreasing.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <vector>

#include "stdg/euler/euler.hpp"
#include "stdg/solver/dense_lu.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::euler;

namespace {

/// Fanno line of a stiffened gas (ideal gas for p_inf = 0) with Darcy f: pi = p + p_inf.
struct fanno {
  real gamma, p_inf, G, f, D;  // mass flux G = rho u, Darcy f, diameter D
  real M1, pi1, rho1;          // inlet

  /// f L*/D as a function of M (distance to the sonic point).
  [[nodiscard]] real Lstar(real M) const {
    const real g = gamma, M2 = M * M;
    return (1 - M2) / (g * M2) + (g + 1) / (2 * g) * std::log((g + 1) * M2 / (2 + (g - 1) * M2));
  }
  /// Mach number at distance s from the inlet (subsonic branch; Lstar decreasing in M).
  [[nodiscard]] real mach(real s) const {
    const real target = Lstar(M1) - f * s / D;
    real lo = M1, hi = 1.0;
    for (int it = 0; it < 200; ++it) {
      const real mid = 0.5 * (lo + hi);
      if (mid <= lo || mid >= hi) break;
      if (Lstar(mid) > target) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
  }
  /// (rho, u, p) at s.
  [[nodiscard]] std::array<real, 3> state(real s) const {
    const real M = mach(s), g = gamma;
    const real a = 2 + (g - 1) * M1 * M1, b = 2 + (g - 1) * M * M;
    const real pi = pi1 * (M1 / M) * std::sqrt(a / b);
    const real rho = rho1 * (M1 / M) * std::sqrt(b / a);
    return {rho, G / rho, pi - p_inf};
  }
};

template <std::size_t N>
struct pipe_problem {
  using EK = element_kernel<N>;
  using SK = source_kernel<N>;
  static constexpr std::size_t nc = (N + 1) * (N + 1);
  static constexpr std::size_t per = 3 * (N + 1);  // unknowns per element (b = 0 rows)

  stiffened_gas eos;
  constant_viscosity visc;
  std::size_t E;
  real L, area, D, roughness;
  vec3<real> q_in, q_out;
  std::vector<real> K_face;  // form loss at interior faces (size E+1, ends unused)
  friction_options opt{};
  bool wall_friction = true;
  std::vector<real> K_elem;  // uniform form loss per element (size E, optional)
  real K_area = 0;           // reference area of the losses (0: the pipe area)

  [[nodiscard]] std::vector<real> element(std::span<const real> x, std::size_t e) const {
    std::vector<real> U(element_size<N>, 0.0);
    for (std::size_t c = 0; c < 3; ++c)
      for (std::size_t a = 0; a <= N; ++a) U[c * nc + a] = x[e * per + c * (N + 1) + a];
    return U;
  }

  [[nodiscard]] face_series<N> ghost(const vec3<real>& q) const {
    face_series<N> t{};
    for (std::size_t c = 0; c < 3; ++c) t[c][0] = q[c];
    return t;
  }

  void residual(std::span<const real> x, std::span<real> r) const {
    element_geometry<N> geo{};
    geo.area[0] = area;
    friction_geometry<N> fg{};
    fg.ds_dxi = 0.5 * L / static_cast<real>(E);
    fg.hydraulic_diameter[0] = D;
    fg.roughness = roughness;
    fg.wall_friction = wall_friction;
    const geometry g{area, 0.0};
    std::vector<std::vector<real>> U(E), R(E, std::vector<real>(element_size<N>, 0.0));
    for (std::size_t e = 0; e < E; ++e) U[e] = element(x, e);
    for (std::size_t e = 0; e < E; ++e) {
      fg.loss_coefficient = K_elem.empty() ? 0.0 : K_elem[e];
      fg.loss_area = K_area > 0 ? K_area : area;
      STDG_CHECK(EK::volume_term(eos, U[e], geo, R[e]) != eos_status::invalid);
      STDG_CHECK(SK::add_volume_source(visc, U[e], geo, fg, R[e], opt) != eos_status::invalid);
    }
    for (std::size_t f = 0; f <= E; ++f) {  // face f between element f-1 and f
      const auto tl = f == 0 ? ghost(q_in) : xi_trace<N>(U[f - 1], +1);
      const auto tr = f == E ? ghost(q_out) : xi_trace<N>(U[f], -1);
      fluctuation_options fo{};
      if (!K_face.empty() && f > 0 && f < E) fo.form_loss = K_face[f];
      fo.form_loss_area = K_area > 0 ? K_area : area;
      const auto fl = EK::face_fluctuations(eos, tl, tr, g, g, fo);
      STDG_CHECK(fl.status != eos_status::invalid);
      if (f > 0) lift_right_face<N>(fl.dm, R[f - 1]);
      if (f < E) lift_left_face<N>(fl.dp, R[f]);
    }
    for (std::size_t e = 0; e < E; ++e)
      for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t a = 0; a <= N; ++a) r[e * per + c * (N + 1) + a] = R[e][c * nc + a];
  }

  /// Newton with a central-difference iteration matrix, from x; returns the final |R|_inf
  /// relative to the momentum-flux scale.
  real solve(std::vector<real>& x) const {
    const std::size_t n = x.size();
    std::vector<real> r(n), rp(n), rm(n), J(n * n), xs(n);
    std::vector<index_t> piv(n);
    std::vector<real> scale(n);
    // unknown scale |q_in| for the difference steps; residual scale: the flux magnitudes with
    // the pressure counted as p + p_inf (the round-off scale of a stiffened-gas pressure)
    const auto w = to_primitive(eos, q_in, area);
    const real pp = w.p + eos.p_inf;
    const std::array<real, 3> fscale = {std::abs(q_in[1]), area * (w.rho * w.u * w.u + pp),
                                        area * std::abs(w.u) * (q_in[2] / area + pp)};
    std::vector<real> rscale(n);
    for (std::size_t i = 0; i < n; ++i) {
      scale[i] = std::abs(q_in[(i % per) / (N + 1)]);
      rscale[i] = fscale[(i % per) / (N + 1)];
    }
    auto norm = [&](const std::vector<real>& v) {
      real m = 0;
      for (std::size_t i = 0; i < n; ++i) m = std::max(m, std::abs(v[i]) / rscale[i]);
      return m;
    };
    residual(x, r);
    real best = norm(r);
    for (int it = 0; it < 60; ++it) {
      for (std::size_t j = 0; j < n; ++j) {
        const real h = 1e-6 * scale[j];
        xs = x;
        xs[j] += h;
        residual(xs, rp);
        xs[j] -= 2 * h;
        residual(xs, rm);
        for (std::size_t i = 0; i < n; ++i) J[i * n + j] = (rp[i] - rm[i]) / (2 * h);
      }
      if (solver::lu_factor(J, static_cast<index_t>(n), piv) != 0) break;
      std::vector<real> dx(r);
      solver::lu_solve(J, static_cast<index_t>(n), piv, dx);
      std::vector<real> xn(x);
      for (std::size_t i = 0; i < n; ++i) xn[i] -= dx[i];
      residual(xn, rp);
      const real nr = norm(rp);
      if (!(nr < best)) break;  // round-off floor reached
      x = xn;
      r = rp;
      best = nr;
    }
    return best;
  }

  /// Initial guess: the inlet state everywhere.
  [[nodiscard]] std::vector<real> uniform(const vec3<real>& q) const {
    std::vector<real> x(per * E, 0.0);
    for (std::size_t e = 0; e < E; ++e)
      for (std::size_t c = 0; c < 3; ++c) x[e * per + c * (N + 1)] = q[c];
    return x;
  }

  /// Pressure at xi in element e.
  [[nodiscard]] real pressure(std::span<const real> x, std::size_t e, real xi) const {
    vec3<real> q{};
    for (std::size_t c = 0; c < 3; ++c) {
      typed::coeffs<N> s{};
      for (std::size_t a = 0; a <= N; ++a) s[a] = x[e * per + c * (N + 1) + a];
      q[c] = typed::eval(s, xi);
    }
    return to_primitive(eos, q, area).p;
  }
};

struct case_data {
  stiffened_gas eos;
  real rho1, u1, p1, mu, D, L, eps;
};

/// Solve one case with E elements; returns (max nodal |p - p_exact| / dp_exact, dp_discrete,
/// dp_exact, dp_Darcy-Weisbach).
template <std::size_t N>
std::array<real, 4> run(const case_data& c, std::size_t E, const friction_options& opt = {}) {
  const real G = c.rho1 * c.u1, Re = G * c.D / c.mu;
  const real f = friction_factor(Re, c.eps / c.D, opt);
  const real pi1 = c.p1 + c.eos.p_inf;
  const real M1 = c.u1 / std::sqrt(c.eos.gamma * pi1 / c.rho1);
  const fanno ex{c.eos.gamma, c.eos.p_inf, G, f, c.D, M1, pi1, c.rho1};
  pipe_problem<N> P{c.eos, constant_viscosity{c.mu}, E, c.L, 0.1, c.D, c.eps, {}, {}, {}, opt, true, {}};
  auto qof = [&](const std::array<real, 3>& w) { return to_conservative(c.eos, w[0], w[1], w[2], P.area); };
  P.q_in = qof(ex.state(0));
  P.q_out = qof(ex.state(c.L));
  auto x = P.uniform(P.q_in);
  const real res = P.solve(x);
  STDG_CHECK(res < 1e-10);  // relative to the flux scale; the driver stops at its round-off floor
  const real dp_exact = c.p1 - ex.state(c.L)[2];
  real err = 0;
  const auto& xi = cheb::cgl_nodes<N>();
  for (std::size_t e = 0; e < E; ++e)
    for (real s : xi) {
      const real pos = (static_cast<real>(e) + 0.5 * (s + 1)) * c.L / static_cast<real>(E);
      err = std::max(err, std::abs(P.pressure(x, e, s) - ex.state(pos)[2]));
    }
  const real dp = c.p1 - P.pressure(x, E - 1, 1.0);
  const real dp_dw = f * c.L / c.D * 0.5 * c.rho1 * c.u1 * c.u1;
  return {err / dp_exact, dp, dp_exact, dp_dw};
}

// Water-like stiffened gas (gamma 4.4, p_inf 6e8 Pa), PWR-like pressure, low Mach.
const stiffened_gas water{4.4, 6.0e8, 0.0};

}  // namespace

/// Exact (Fanno) pressure drop over L for inlet (rho, u, p) with Darcy f.
real fanno_dp(const stiffened_gas& eos, real rho, real u, real p, real f, real D, real L) {
  const real pi = p + eos.p_inf, M = u / std::sqrt(eos.gamma * pi / rho);
  const fanno ex{eos.gamma, eos.p_inf, rho * u, f, D, M, pi, rho};
  return p - ex.state(L)[2];
}

STDG_TEST(steady_pipe_pressure_drop_matches_darcy_weisbach) {
  struct named {
    const char* what;
    case_data c;
  };
  // mu is chosen for the Reynolds number (a fictitious viscosity for the laminar case):
  // laminar Re = 1e3 (phi = 64 exactly), smooth turbulent Re = 1e6, rough turbulent Re = 5e5
  // with eps/D = 1e-3. Water-like stiffened gas at 15.5 MPa, u = 2 m/s (M ~ 1e-3).
  const real rho = 750, u = 2.0, D = 0.02, p1 = 15.5e6;
  const named cases[] = {
      {"laminar Re=1e3", {water, rho, u, p1, rho * u * D / 1e3, D, 2.0, 0.0}},
      {"smooth  Re=1e6", {water, rho, u, p1, rho * u * D / 1e6, D, 10.0, 0.0}},
      {"rough   Re=5e5", {water, rho, u, p1, rho * u * D / 5e5, D, 10.0, 2e-5}},
  };
  constexpr real u_round = std::numeric_limits<real>::epsilon() / 2;
  for (const auto& k : cases) {
    const auto r = run<3>(k.c, 8);
    // (1) the discrete steady state reproduces the exact solution: the pressure difference is
    // at the round-off level of p computed from the conservative variables, u (p + p_inf)
    const real roundoff = u_round * (p1 + water.p_inf);
    std::printf("  %s: dp discrete %.10e, exact (Fanno) %.10e, Darcy-Weisbach %.10e; "
                "|dp - dp_exact| = %.1f u (p + p_inf)\n",
                k.what, r[1], r[2], r[3], std::abs(r[1] - r[2]) / roundoff);
    STDG_CHECK(std::abs(r[1] - r[2]) < 100 * roundoff);
    // (2) the exact drop tends to Darcy-Weisbach as M -> 0 at order 2 (Re and f L/D fixed)
    const real f = friction_factor(rho * u * D / k.c.mu, k.c.eps / D);
    auto dev = [&](real s) {
      const real us = s * u;
      const real dw = f * k.c.L / D * 0.5 * rho * us * us;
      return std::abs(fanno_dp(water, rho, us, p1, f, D, k.c.L) / dw - 1);
    };
    const real d1 = dev(1.0), d2 = dev(0.5);
    const real order = std::log2(d1 / d2);
    std::printf("    exact vs Darcy-Weisbach: %.2e at u, %.2e at u/2, order in u %.2f\n", d1, d2, order);
    STDG_CHECK(order > 1.5);
  }
}

STDG_TEST(convergence_order_with_friction_source) {
  // Ideal gas at M1 = 0.3 over half the choking length: strongly varying state.
  const stiffened_gas gas{1.4, 0.0, 0.0};
  const real rho1 = 1.2, p1 = 1e5, c1 = std::sqrt(1.4 * p1 / rho1), u1 = 0.3 * c1, D = 0.05;
  const real mu = rho1 * u1 * D / 2e5;
  const real f = friction_factor(rho1 * u1 * D / mu, 0.0);
  const fanno ex{1.4, 0.0, rho1 * u1, f, D, 0.3, p1, rho1};
  const real L = 0.5 * ex.Lstar(0.3) * D / f;
  const case_data c{gas, rho1, u1, p1, mu, D, L, 0.0};
  constexpr std::size_t N = 2;
  real prev = 0;
  for (std::size_t E : {std::size_t{4}, std::size_t{8}, std::size_t{16}}) {
    const auto r = run<N>(c, E);
    if (prev > 0) {
      const real order = std::log2(prev / r[0]);
      std::printf("  N=%zu E=%zu: max nodal |p - p_exact|/dp %.3e, order %.2f\n", N, E, r[0], order);
      STDG_CHECK(order > static_cast<real>(N) + 0.5);
    } else {
      std::printf("  N=%zu E=%zu: max nodal |p - p_exact|/dp %.3e\n", N, E, r[0]);
    }
    prev = r[0];
  }
}

STDG_TEST(form_loss_pressure_drop) {
  // No wall friction; one loss K at an interior face, or spread over one element, referred to
  // the pipe area or to a reference area A_ref = A/2 (dynamic head at u_ref = 2u). Low-Mach
  // water: the pressure drop is K rho u_ref^2/2 up to O(M^2) (compressibility of the jump).
  constexpr std::size_t N = 3;
  const real rho = 750, u = 3.0, p1 = 15.5e6, A = 0.1, K = 2.5;
  const std::size_t E = 4;
  for (int where = 0; where < 4; ++where) {
    pipe_problem<N> P{water, constant_viscosity{1e-4}, E, 4.0, A, 0.02, 0.0, {}, {}, {}, {}, false, {}};
    P.wall_friction = false;
    const bool face = where % 2 == 0;
    const real Aref = where < 2 ? A : 0.5 * A;
    P.K_area = Aref;
    if (face) {
      P.K_face.assign(E + 1, 0.0);
      P.K_face[2] = K;
    } else {
      P.K_elem.assign(E, 0.0);
      P.K_elem[1] = K;
    }
    P.q_in = to_conservative(water, rho, u, p1, A);
    // outlet ghost: mass flux and total enthalpy of the inlet, pressure dropped by the
    // incompressible estimate (the discrete outlet trace is what is measured)
    const real uref = u * A / Aref;
    const real dp0 = K * 0.5 * rho * uref * uref;
    P.q_out = to_conservative(water, rho, u, p1 - dp0, A);
    auto x = P.uniform(P.q_in);
    STDG_CHECK(P.solve(x) < 1e-10);
    const real dp = P.pressure(x, 0, -1.0) - P.pressure(x, E - 1, 1.0);
    const real M2 = uref * uref / (water.gamma * (p1 + water.p_inf) / rho);
    std::printf("  %s loss K=%.2f, A_ref/A=%.1f: dp %.9e, K rho u_ref^2/2 %.9e, rel. diff %.1e (M_ref^2 = %.1e)\n",
                face ? "face" : "element", K, Aref / A, dp, dp0, std::abs(dp / dp0 - 1), M2);
    STDG_CHECK(std::abs(dp / dp0 - 1) < 10 * M2);
  }
}

int main() { return stdg::test::run_all(); }
