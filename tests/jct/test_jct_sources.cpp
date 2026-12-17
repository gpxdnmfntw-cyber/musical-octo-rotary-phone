// Sources in network pipes (P1, issue #166; ADR 0068 §2): EulerNetwork over dg::EulerSourceLaw
// with wall friction and distributed form loss (WP-FRIC kernels, D33), a prescribed linear heat
// rate, and one wall-heat slot (here a series resistance against a secondary temperature, the
// shape of ADR 0069 §3), on a network of two pipes through a volume node between a reservoir and
// an outflow. Stiffened water at PWR pressure.
//
//  * exact Jacobian against differences of the residual (D17 uncertainty, jacobian_error), with
//    every source and gravity;
//  * J v: the matrix-free tangent of each pipe slab against its assembled blocks, and the
//    assembled network J v against the difference quotient of the residual along v;
//  * parameter columns: dS/dtheta_k against a complex step (pointwise), and
//    EulerNetwork::parameter_derivative against differences of the residual in theta_k;
//  * conservation with a heat source: the change of mass and energy over a slab equals the
//    boundary fluxes plus the integrated source to round-off, and the integrated uniform source
//    is q' L dt;
//  * steady states reached by a KINSOL march (D16 defaults): the friction pressure drop against
//    the Fanno line and Darcy-Weisbach, the distributed form loss against K rho u^2/2, the uniform
//    heat against the enthalpy rise mdot (H_out - H_in) = q' L.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <numbers>
#include <random>
#include <vector>

#include "jct_cases.hpp"
#include "stdg/dg/euler_source_law.hpp"
#include "stdg/euler/friction.hpp"
#include "stdg/jct/pipe_sources.hpp"
#include "stdg/jct/solve.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace jct_test;

namespace {

constexpr std::size_t N = 2;
const euler::stiffened_gas water{4.4, 6.0e8, 0.0};
constexpr real cv = 416.0;  // J/(kg K): T = (e - q - p_inf/rho)/cv (stiffened gas)
constexpr real D = 0.1;     // m
const real Apipe = 0.25 * std::numbers::pi * D * D;

real rho_of_T(real p, real T) { return (p + water.p_inf) / ((water.gamma - 1) * cv * T); }

/// Wall-heat slot: q'_w = P (Ts - T) / (1/h + 1/H), a film coefficient h in series with the
/// outer coefficient H = theta (a class C parameter, nonlinear in it); fields (P, Ts).
struct SeriesWall {
  static constexpr std::size_t n_fields = 2;
  static constexpr std::size_t n_params = 1;
  static constexpr long operation_count = 24;
  real h_film = 2e4;
  template <class E, class X>
  [[nodiscard]] X heat(const E& /*eos: the law's own (stiffened gas above)*/, const std::array<X, 3>& q,
                       const dg::PipePoint& g, const dg::svec<2>& f, const std::array<X, 1>& th) const {
    const X rho = q[0] / g.area, u = q[1] / q[0];
    const X e = q[2] / q[0] - 0.5 * u * u;
    const X T = (e - water.q - water.p_inf / rho) / cv;
    return f[0] * (X(f[1]) - T) / (X(1.0 / h_film) + X(1.0) / th[0]);
  }
};
static_assert(dg::WallHeat<SeriesWall, euler::stiffened_gas>);

using Law = dg::EulerSourceLaw<euler::stiffened_gas, euler::constant_viscosity, SeriesWall>;
using Net = jct::EulerNetwork<euler::stiffened_gas, N, Law>;

std::string two_pipes(bool gravity, std::size_t elements = 4) {
  const std::string A = std::to_string(Apipe), E = std::to_string(elements);
  return std::string("stdg-net 1\n") + (gravity ? "gravity 0 0 -9.80665\n" : "gravity 0 0 0\n") +
         "pipe A\n  point 0 0 0\n  point 5 0 " + (gravity ? "1" : "0") + "\n  area const " + A +
         "\n  roughness 2e-5\n  degree 2\n  elements " + E + "\nendpipe\n" + "pipe B\n  point 5 0 " +
         (gravity ? "1" : "0") + "\n  point 10 0 " + (gravity ? "1" : "0") + "\n  area const " + A +
         "\n  degree 2\n  elements " + E + "\nendpipe\n" +
         "reservoir R A:start p=15.52e6 T=560\n"
         "volume J V=1e-3 z=" +
         (gravity ? "1" : "0") +
         " A:end B:start\n"
         "outflow O B:end p=15.5e6 T=560\n";
}

/// What enters the case: which sources, the parameters.
struct Setup {
  bool friction = true;
  real mu = 9e-5;           // Pa s (water near 560 K)
  real loss_k = 0;          // distributed K over pipe A, multiplied by theta[0]
  real heat = 0;            // q' over pipe B [W/m], multiplied by theta[1]
  bool wall = false;        // series wall over pipe B, H = theta[2]
  std::vector<real> theta{1.0, 1.0, 5e3};
};

struct Case {
  net::Network net;
  std::unique_ptr<Net> nt;
};

Case make_case(bool gravity, const Setup& su, std::vector<real>& theta, std::size_t elements = 4) {
  Case c{build(two_pipes(gravity, elements)), nullptr};
  theta = su.theta;
  std::vector<jct::PipeSources<2>> src(c.net.pipes.size());
  for (auto& s : src) s.wall = [](std::size_t, real) { return std::array<real, 2>{0.0, 0.0}; };
  if (su.loss_k != 0) src[0].losses.push_back({su.loss_k, 0.0, 0.0, -1.0});
  if (su.heat != 0) src[1].heat_rate = [h = su.heat](std::size_t, real) { return h; };
  if (su.wall) src[1].wall = [](std::size_t, real s) { return std::array<real, 2>{0.3 * (1 + 0.1 * s), 590.0}; };
  jct::PipeModel<Law, N> pm;
  pm.law = [&theta, su](std::size_t p) {
    Law l;
    l.base.eos = water;
    l.viscosity = euler::constant_viscosity{su.mu};
    l.wall_friction = su.friction;
    l.theta = theta.data();
    if (p == 0 && su.loss_k != 0) l.parameters.loss = 0;
    if (p == 1 && su.heat != 0) l.parameters.heat = 1;
    if (p == 1 && su.wall) l.parameters.wall[0] = 2;
    l.parameters.wall_value[0] = 1.0;  // unused where the fields are zero
    return l;
  };
  pm.fields = jct::source_field_model<Law, N>(c.net, src);
  jct::NetworkOptions opt;
  opt.density_from_temperature = rho_of_T;
  c.nt = std::make_unique<Net>(c.net, water, jct::thermo_of(water), pm, opt);
  return c;
}

/// Uniform flow (rho, u) with a linear pressure p(s) along the network path, node at the mean.
void set_flow(Net& nt, real rho, real u, real p0, real dpds) {
  nt.set_initial(
      [&](std::size_t pipe, real s, const dg::svec<2>& a) {
        const real x = 5.0 * static_cast<real>(pipe) + s;
        return euler::to_conservative(water, rho, u, p0 - dpds * x - rho * a[1], a[0]);
      },
      [&](std::size_t j) { return std::array<real, 2>{rho, p0 - dpds * 5.0 - rho * nt.node(j).phi}; });
}

/// A smooth state with flow plus coefficient noise.
std::vector<real> random_state(Net& nt, unsigned seed, real noise) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<real> U(-1, 1);
  nt.set_initial(
      [&](std::size_t pipe, real s, const dg::svec<2>& a) {
        const real pp = static_cast<real>(pipe);
        const real rho = 750 * (1 + 0.002 * std::sin(2 * s + pp));
        const real u = 3 + 0.5 * std::cos(s + 0.3 * pp);
        const real pr = 15.5e6 * (1 + 1e-3 * std::cos(3 * s + pp)) - rho * a[1];
        return euler::to_conservative(water, rho, u, pr, a[0]);
      },
      [&](std::size_t j) { return std::array<real, 2>{748.0, 15.51e6 - 748.0 * nt.node(j).phi}; });
  std::vector<real> X(nt.size()), M(nt.size());
  nt.set_dt(2e-3);
  nt.initial_guess(X);
  nt.magnitude(M);
  // Relative noise 1e-5: a relative change of the energy of a liquid moves its pressure by
  // about (p + gamma p_inf)/p times as much.
  for (std::size_t i = 0; i < X.size(); ++i) X[i] += noise * U(gen) * 1e-5 * (std::abs(X[i]) > 0 ? std::abs(X[i]) : M[i]);
  return X;
}

real p_of(const dg::svec<3>& q) { return euler::to_primitive(water, euler::vec3<real>{q[0], q[1], q[2]}, Apipe).p; }

/// March to the steady state with KINSOL defaults (D16): slabs of dt until KINSOL accepts the
/// predictor without a Newton step (its initial-guess test, D17: the residual of the slab-start
/// state is at the round-off level of its rows). Returns the number of slabs, or -1.
int march(Net& nt, real dt, int max_slabs) {
  solver::Context ctx;
  jct::NetworkStepper<Net> st(ctx, nt);
  std::vector<real> U;
  for (int k = 0; k < max_slabs; ++k) {
    const auto r = st.step(dt, U);
    if (!r.converged()) {
      std::printf("  slab %d: %s\n", k, r.message.c_str());
      return -1;
    }
    if (r.stats.nonlinear_iterations == 0) return k + 1;
  }
  return -1;
}

/// Distance of the slab-start state to the discrete steady state: the residual of the canonical
/// predictor (in its T_0 rows (dt/2) times the steady residual, T8 Prop. 2.1(a)) in units of the
/// D17 round-off level gamma_n T_i of its row. KINSOL accepts a predictor below 1 (D17 initial-
/// guess test), so a march that has stalled there is at the discrete steady state to round-off.
real steady_defect(Net& nt, real dt) {
  nt.set_dt(dt);
  std::vector<real> U(nt.size()), R(nt.size()), M(nt.size()), T(nt.size()), Tg(nt.size());
  nt.initial_guess(U);
  nt.residual(U, R);
  precond::NetworkMatrix J(nt.structure());
  nt.jacobian(U, J);
  nt.magnitude(M);
  J.abs_apply(M, T);  // T = |J| U with the D17 magnitudes U, as the stepper's scaling
  solver::residual_group_max(T, nt.residual_groups(J), Tg);
  const real g = solver::rounding_bound(static_cast<long>(Net::operation_count()));
  real w = 0;
  for (std::size_t i = 0; i < R.size(); ++i)
    if (R[i] != 0) w = std::max(w, std::abs(R[i]) / (g * Tg[i]));
  return w;
}

/// For the predictor U (constant in time) accept(U) changes nothing, so residual_totals(U, R) = 0:
/// the net outflow of mass and energy through the open ends minus the integrated source equals
/// (2/dt) (sum_pipes sum_e (ds_e/2) int int R + sum_volume V int R). Returns (2/dt) times the
/// same sums with |R| and |weights|, the bound of that defect, for mass and energy; third, the
/// same sum over the momentum rows of the pipes (the defect of the momentum balance of the pipes,
/// in N: A (p_in - p_out) + mdot (u_in - u_out) + int F ds over each pipe).
std::array<real, 3> balance_bound(Net& nt, real dt) {
  nt.set_dt(dt);
  std::vector<real> U(nt.size()), R(nt.size());
  nt.initial_guess(U);
  nt.residual(U, R);
  constexpr auto w = cheb::integral_weights<Net::n1>();
  std::array<real, 3> b{};
  for (std::size_t p = 0; p < nt.num_pipes(); ++p) {
    const auto& sl = nt.pipe(p);
    for (index_t e = 0; e < sl.elements(); ++e)
      for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t bb = 0; bb < Net::n1; ++bb)
          for (std::size_t a = 0; a < Net::n1; ++a)
            b[c == 0 ? 0 : c == 2 ? 1 : 2] += 0.5 * sl.ds(e) * std::abs(w[a] * w[bb]) *
                        std::abs(R[nt.pipe_offset(p) + static_cast<std::size_t>(e) * Net::nb + c * Net::n1 * Net::n1 +
                                   bb * Net::n1 + a]);
  }
  for (const auto& nd : nt.nodes())
    if (Net::is_volume(nd))
      for (std::size_t f = 0; f < 2; ++f)
        for (std::size_t n = 0; n < Net::n1; ++n) b[f] += nd.volume * std::abs(w[n] * R[nd.offset + f * Net::n1 + n]);
  return {2 / dt * b[0], 2 / dt * b[1], 2 / dt * b[2]};
}

/// Mass and energy flux through every port of `node` into the node (tau-node 0 of the predictor).
std::vector<Net::PortReport> ports(Net& nt, const std::string& node, real dt) {
  nt.set_dt(dt);
  std::vector<real> U(nt.size());
  nt.initial_guess(U);
  return nt.port_report(U, nt.node_index(node), 0);
}

/// Fanno line of the stiffened gas with Darcy f (constant area, adiabatic; as WP-FRIC
/// test_euler_friction_pipe): pi = p + p_inf; (rho, u, p) at distance s from the state (rho1, u1, p1).
std::array<real, 3> fanno(real rho1, real u1, real p1, real f, real s) {
  const real g = water.gamma, pi1 = p1 + water.p_inf, M1 = u1 / std::sqrt(g * pi1 / rho1);
  auto Lstar = [g](real M) {
    const real M2 = M * M;
    return (1 - M2) / (g * M2) + (g + 1) / (2 * g) * std::log((g + 1) * M2 / (2 + (g - 1) * M2));
  };
  const real target = Lstar(M1) - f * s / D;
  real lo = M1, hi = 1.0;
  for (int it = 0; it < 200; ++it) {
    const real mid = 0.5 * (lo + hi);
    if (mid <= lo || mid >= hi) break;
    if (Lstar(mid) > target) lo = mid; else hi = mid;
  }
  const real M = 0.5 * (lo + hi), a = 2 + (g - 1) * M1 * M1, b = 2 + (g - 1) * M * M;
  const real rho = rho1 * (M1 / M) * std::sqrt(b / a);
  return {rho, rho1 * u1 / rho, pi1 * (M1 / M) * std::sqrt(a / b) - water.p_inf};
}

std::vector<std::size_t> all_columns(std::size_t n) {
  std::vector<std::size_t> c(n);
  for (std::size_t i = 0; i < n; ++i) c[i] = i;
  return c;
}

}  // namespace

STDG_TEST(jacobian_with_all_sources) {
  Setup su;
  su.loss_k = 3.0;
  su.heat = 2e5;
  su.wall = true;
  std::vector<real> theta;
  auto c = make_case(true, su, theta);
  Net& nt = *c.nt;
  const auto X = random_state(nt, 7, 1.0);
  std::vector<real> M(nt.size());
  nt.magnitude(M);
  // Difference steps (as test_jct_apr1400): the D17 magnitudes scaled so that a step moves the
  // pressure by about eps^(1/5) p (rho c^2 is the bulk modulus of the stiffened gas).
  const real p0 = 15.5e6, rho = 750, c2 = water.gamma * (p0 + water.p_inf) / rho;
  for (auto& x : M) x *= p0 / (rho * c2);
  const real e = jacobian_error(nt, X, all_columns(nt.size()), M, true);
  std::printf("  friction, loss, heat, wall slot, gravity (%zu unknowns): |J - D| / uncertainty(D) %.2e\n", nt.size(), e);
  STDG_CHECK(e <= 1);
}

STDG_TEST(jv_matrix_free_against_assembled) {
  Setup su;
  su.loss_k = 3.0;
  su.heat = 2e5;
  su.wall = true;
  std::vector<real> theta;
  auto c = make_case(true, su, theta);
  Net& nt = *c.nt;
  const auto X = random_state(nt, 11, 1.0);
  std::vector<real> R(nt.size()), M(nt.size());
  nt.magnitude(M);
  nt.residual(X, R);  // sets the port fluxes of X in the slabs
  const real gam = solver::rounding_bound(static_cast<long>(Net::operation_count()));
  std::mt19937 gen(3);
  std::uniform_real_distribution<real> Ud(-1, 1);
  // (a) every pipe slab: SystemSlab::tangent (matrix-free, exact) against its assembled element
  // and coupling blocks; the bound is gamma_n (|J| |v|)_i (D17 round-off of a row).
  real worst_slab = 0;
  for (std::size_t p = 0; p < nt.num_pipes(); ++p) {
    const auto& s = nt.pipe(p);
    const auto Up = nt.of_pipe(X, p);
    const std::size_t nbk = Net::nb, K = static_cast<std::size_t>(s.elements());
    std::vector<real> v(Up.size()), jv(Up.size()), jav(Up.size(), 0.0), jabs(Up.size(), 0.0), blk(nbk * nbk);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = Ud(gen) * M[nt.pipe_offset(p) + i];  // any v: both are linear
    s.tangent(Up, v, jv);
    for (std::size_t e = 0; e < K; ++e) {
      auto acc = [&](std::size_t col_e) {
        for (std::size_t r = 0; r < nbk; ++r)
          for (std::size_t cc = 0; cc < nbk; ++cc) {
            const real a = blk[r * nbk + cc] * v[col_e * nbk + cc];
            jav[e * nbk + r] += a;
            jabs[e * nbk + r] += std::abs(a);
          }
      };
      s.element_jacobian(Up, static_cast<index_t>(e), blk);
      acc(e);
      if (e > 0) {
        s.element_coupling(Up, static_cast<index_t>(e), -1, blk);
        acc(e - 1);
      }
      if (e + 1 < K) {
        s.element_coupling(Up, static_cast<index_t>(e), +1, blk);
        acc(e + 1);
      }
    }
    for (std::size_t i = 0; i < v.size(); ++i)
      if (jv[i] != jav[i]) worst_slab = std::max(worst_slab, std::abs(jv[i] - jav[i]) / (gam * jabs[i]));
  }
  std::printf("  pipe slabs: |tangent - blocks v| / (gamma_n |J||v|) %.2e\n", worst_slab);
  STDG_CHECK(worst_slab <= 1);
  // (b) the network: assembled J v against the fourth-order difference quotient of the residual
  // along v, with the uncertainty of jacobian_error (truncation |D_h - D_2h| plus rounding).
  precond::NetworkMatrix J(nt.structure());
  nt.jacobian(X, J);
  std::vector<real> v(nt.size()), jv(nt.size()), aX(nt.size()), T(nt.size()), Tg(nt.size());
  // A direction of the size of the state (relative 1e-3), so that the difference steps stay in
  // the domain of the liquid.
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = Ud(gen) * 1e-3 * (std::abs(X[i]) > 0 ? std::abs(X[i]) : M[i]);
  J.apply(v, jv);
  for (std::size_t i = 0; i < X.size(); ++i) aX[i] = std::abs(X[i]);
  J.abs_apply(aX, T);
  solver::residual_group_max(T, nt.residual_groups(J), Tg);
  const real h = std::pow(std::numeric_limits<real>::epsilon(), 0.2);
  std::vector<std::vector<real>> r(4, std::vector<real>(nt.size()));
  const std::array<real, 4> steps{2, 1, -1, -2};
  std::vector<real> u(X.size());
  for (std::size_t k = 0; k < 4; ++k) {
    for (std::size_t i = 0; i < X.size(); ++i) u[i] = X[i] + steps[k] * h * v[i];
    nt.residual(u, r[k]);
  }
  std::vector<real> r4(nt.size()), r_4(nt.size());
  for (std::size_t i = 0; i < X.size(); ++i) u[i] = X[i] + 4 * h * v[i];
  nt.residual(u, r4);
  for (std::size_t i = 0; i < X.size(); ++i) u[i] = X[i] - 4 * h * v[i];
  nt.residual(u, r_4);
  real worst = 0;
  for (std::size_t i = 0; i < X.size(); ++i) {
    const real d1 = (-r[0][i] + 8 * r[1][i] - 8 * r[2][i] + r[3][i]) / (12 * h);
    const real d2 = (-r4[i] + 8 * r[0][i] - 8 * r[3][i] + r_4[i]) / (24 * h);
    const real bound = std::abs(d1 - d2) + 1.5 * gam * Tg[i] / h;
    const real err = std::abs(d1 - jv[i]);
    if (err > 0) worst = std::max(worst, bound > 0 ? err / bound : std::numeric_limits<real>::infinity());
  }
  nt.residual(X, R);
  std::printf("  network: |J v - D_v| / uncertainty(D_v) %.2e\n", worst);
  STDG_CHECK(worst <= 1);
}

STDG_TEST(parameter_columns) {
  Setup su;
  su.loss_k = 3.0;
  su.heat = 2e5;
  su.wall = true;
  std::vector<real> theta;
  auto c = make_case(true, su, theta);
  Net& nt = *c.nt;
  // (a) pointwise dS/dtheta_k against a complex step of the same source.
  {
    Law law = nt.pipe(1).law();
    const auto a = nt.pipe(1).fields_at(1, 0.3);
    const auto q = euler::to_conservative(water, 740.0, 3.0, 15.5e6, Apipe);
    const dg::svec<3> qs{q[0], q[1], q[2]};
    real worst = 0;
    for (const int k : {1, 2}) {
      const auto d = law.source_parameter_derivative(qs, a, k);
      constexpr real hstep = 1e-20;
      const std::array<std::complex<real>, 3> qc{q[0], q[1], q[2]};
      const auto Sc = law.source_t<std::complex<real>>(qc, a, k, hstep);
      for (std::size_t r = 0; r < 3; ++r) {
        const real cs = Sc[r].imag() / hstep;
        const real scale = std::abs(cs) + std::abs(d[r]);
        if (scale > 0) worst = std::max(worst, std::abs(cs - d[r]) / scale);
      }
    }
    Law la = nt.pipe(0).law();
    const auto aa = nt.pipe(0).fields_at(0, -0.2);
    const auto d0 = la.source_parameter_derivative(qs, aa, 0);
    const std::array<std::complex<real>, 3> qc{q[0], q[1], q[2]};
    const auto S0 = la.source_t<std::complex<real>>(qc, aa, 0, 1e-20);
    worst = std::max(worst, std::abs(S0[1].imag() / 1e-20 - d0[1]) / std::abs(d0[1]));
    std::printf("  dS/dtheta (loss, heat, wall H) against a complex step: max relative difference %.1e\n", worst);
    STDG_CHECK(worst <= 8 * std::numeric_limits<real>::epsilon());
  }
  // (b) the network column against differences of the residual in theta_k.
  const auto X = random_state(nt, 5, 1.0);
  std::vector<real> col(nt.size()), M(nt.size());
  nt.magnitude(M);
  precond::NetworkMatrix J(nt.structure());
  nt.jacobian(X, J);
  std::vector<real> aX(nt.size()), T(nt.size()), Tg(nt.size());
  for (std::size_t i = 0; i < X.size(); ++i) aX[i] = std::abs(X[i]);
  J.abs_apply(aX, T);
  solver::residual_group_max(T, nt.residual_groups(J), Tg);
  const real gam = solver::rounding_bound(static_cast<long>(Net::operation_count()));
  for (const int k : {0, 1, 2}) {
    nt.parameter_derivative(X, k, col);
    const real t0 = theta[static_cast<std::size_t>(k)];
    const real h = std::pow(std::numeric_limits<real>::epsilon(), 0.2) * std::abs(t0);
    std::vector<std::vector<real>> r(6, std::vector<real>(nt.size()));
    const std::array<real, 6> steps{4, 2, 1, -1, -2, -4};
    for (std::size_t j = 0; j < 6; ++j) {
      theta[static_cast<std::size_t>(k)] = t0 + steps[j] * h;
      nt.residual(X, r[j]);
    }
    theta[static_cast<std::size_t>(k)] = t0;
    real worst = 0, big = 0;
    std::size_t nz = 0;
    for (std::size_t i = 0; i < X.size(); ++i) {
      const real d1 = (-r[1][i] + 8 * r[2][i] - 8 * r[3][i] + r[4][i]) / (12 * h);
      const real d2 = (-r[0][i] + 8 * r[1][i] - 8 * r[4][i] + r[5][i]) / (24 * h);
      const real bound = std::abs(d1 - d2) + 1.5 * gam * Tg[i] / h;
      const real err = std::abs(d1 - col[i]);
      if (col[i] != 0) ++nz;
      big = std::max(big, std::abs(col[i]));
      if (err > 0) worst = std::max(worst, bound > 0 ? err / bound : std::numeric_limits<real>::infinity());
    }
    std::printf("  dR/dtheta_%d: |exact - D| / uncertainty(D) %.2e (%zu nonzero rows, max %.2e)\n", k, worst, nz, big);
    STDG_CHECK(worst <= 1);
    STDG_CHECK(nz > 0);
  }
  nt.residual(X, col);
}

STDG_TEST(conservation_with_heat_source) {
  Setup su;
  su.heat = 3e5;
  su.loss_k = 2.0;
  std::vector<real> theta;
  auto c = make_case(false, su, theta);
  Net& nt = *c.nt;
  set_flow(nt, 745.0, 2.5, 15.515e6, 1.0e3);
  const real gmm = solver::rounding_bound(static_cast<long>(Net::operation_count()));
  solver::Context ctx;
  jct::NetworkStepper<Net> st(ctx, nt);
  std::vector<real> U, R;
  real dm = 0, de = 0, ds = 0;
  const real dt = 0.05;
  for (int k = 0; k < 4; ++k) {
    const auto before = nt.totals();
    const auto r = st.solve(dt, U);
    STDG_CHECK(r.converged());
    if (!r.converged()) return;
    R.assign(U.size(), 0.0);
    nt.residual(U, R);
    const auto rt = nt.residual_totals(U, R);
    const auto src = nt.source_totals(U);
    nt.accept(U);
    const auto after = nt.totals();
    // Energy scale of the round-off: the energy of the network (rho e has an arbitrary zero;
    // here q = 0 and e > 0, so the total is the sum of magnitudes).
    dm = std::max(dm, std::abs(after[0] - before[0] - rt[0]) / before[0]);
    de = std::max(de, std::abs(after[1] - before[1] - rt[1]) / before[1]);
    // The integrated uniform source is q' L dt exactly (Clenshaw-Curtis integrates a constant).
    const real exact = su.heat * 5.0 * dt;
    ds = std::max(ds, std::abs(src[1] - exact) / exact);
    STDG_CHECK(src[0] == 0);
  }
  std::printf("  4 slabs: |dM - residual totals| / M %.2e, |dE - (boundary + source)| / E %.2e, "
              "|source - q' L dt| / (q' L dt) %.2e\n",
              dm, de, ds);
  STDG_CHECK(dm <= gmm);
  STDG_CHECK(de <= gmm);
  STDG_CHECK(ds <= solver::rounding_bound(4 * static_cast<long>(Net::n1 * Net::n1)));
}

STDG_TEST(steady_friction_pressure_drop) {
  Setup su;  // friction only
  std::vector<real> theta;
  auto c = make_case(false, su, theta);
  Net& nt = *c.nt;
  // Start near the Darcy state: u = 2 m/s, the drop of 10 m of pipe.
  const real rho0 = rho_of_T(15.52e6, 560), u0 = 2.0;
  const real f0 = euler::friction_factor(rho0 * u0 * D / su.mu, 2e-5 / D);
  set_flow(nt, rho0, u0, 15.52e6 - 0.5 * rho0 * u0 * u0, f0 / D * 0.5 * rho0 * u0 * u0);
  const int slabs = march(nt, 0.5, 400);
  std::printf("  march: %d slabs of 0.5 s until KINSOL accepts the predictor\n", slabs);
  STDG_CHECK(slabs > 0);
  // Discrete steady state: inlet trace of A and outlet trace of B.
  const auto qa = nt.pipe(0).value(0, -1.0);
  const auto& B = nt.pipe(1);
  const auto qb = B.value(B.elements() - 1, 1.0);
  const real p1 = p_of(qa), p2 = p_of(qb), rho1 = qa[0] / Apipe, u1 = qa[1] / qa[0];
  const real dp = p1 - p2;
  // Pipe A is rough (eps 2e-5), pipe B smooth: Fanno per pipe with the Darcy f of each, the
  // state carried through the node unchanged (equal areas, no loss: T6 Def 3.1 at rest of the
  // node keeps the stagnation state and the entropy).
  const real G = rho1 * u1, Re = G * D / su.mu;
  const real fA = euler::friction_factor(Re, 2e-5 / D), fB = euler::friction_factor(Re, 0.0);
  const real dw = (fA + fB) * 5.0 / D * 0.5 * rho1 * u1 * u1;
  const real c2 = water.gamma * (p1 + water.p_inf) / rho1, M2 = u1 * u1 / c2;
  std::printf("  Re %.3e, f_A %.5f, f_B %.5f: dp %.9e Pa, Darcy-Weisbach %.9e Pa, rel. diff %.2e (M^2 %.1e)\n", Re, fA,
              fB, dp, dw, std::abs(dp / dw - 1), M2);
  // Darcy-Weisbach is the incompressible limit: the difference is O(M^2) (the Fanno line,
  // WP-FRIC test_euler_friction_pipe).
  STDG_CHECK(std::abs(dp / dw - 1) <= 10 * M2);
  // The Fanno line through A (rough) and B (smooth): the state passes the node unchanged.
  const auto fa = fanno(rho1, u1, p1, fA, 5.0);
  const auto fb = fanno(fa[0], fa[1], fa[2], fB, 5.0);
  const real dpf = p1 - fb[2];
  const auto bm = balance_bound(nt, 0.5);
  std::printf("  Fanno %.9e Pa: |dp - dp_Fanno| %.2e Pa; residual left by the acceptance, in pressure: %.2e Pa\n", dpf,
              std::abs(dp - dpf), bm[2] / Apipe);
  // The discrete steady state is on the Fanno line up to the momentum residual that KINSOL's
  // acceptance leaves (the defect of the momentum balance of the two pipes over A) and the
  // round-off of the pressure of a stiffened gas, u (p + p_inf) per evaluation.
  STDG_CHECK(std::abs(dp - dpf) <= bm[2] / Apipe + 100 * std::numeric_limits<real>::epsilon() * (p1 + water.p_inf));
  // The state is the discrete steady state to round-off (KINSOL's initial-guess test, D17), and
  // the mass flux through the network is uniform: in at R, out at O (port fluxes), up to the
  // residual that the acceptance leaves (balance_bound).
  const real defect = steady_defect(nt, 0.5);
  const real min = -ports(nt, "R", 0.5)[0].mass_in, mout = ports(nt, "O", 0.5)[0].mass_in;
  const auto bb = balance_bound(nt, 0.5);
  const real gm = solver::rounding_bound(Net::operation_count());
  std::printf("  steady defect %.2f gamma_n T; mass flux in %.9f out %.9f kg/s, |out - in| %.1e (bound %.1e)\n", defect,
              min, mout, std::abs(mout - min), bb[0] + 4 * gm * min);
  STDG_CHECK(defect <= 1);
  STDG_CHECK(std::abs(mout - min) <= bb[0] + 4 * gm * min);
}

STDG_TEST(steady_form_loss_pressure_drop) {
  Setup su;
  su.friction = false;
  su.loss_k = 4.0;  // over pipe A, referred to the pipe area
  std::vector<real> theta;
  auto c = make_case(false, su, theta);
  Net& nt = *c.nt;
  const real rho0 = rho_of_T(15.52e6, 560), u0 = 2.0;
  set_flow(nt, rho0, u0, 15.52e6 - 0.5 * rho0 * u0 * u0, 0.1 * su.loss_k * 0.5 * rho0 * u0 * u0);
  const int slabs = march(nt, 0.5, 400);
  std::printf("  march: %d slabs of 0.5 s until KINSOL accepts the predictor\n", slabs);
  STDG_CHECK(slabs > 0);
  const auto qa = nt.pipe(0).value(0, -1.0);
  const auto& B = nt.pipe(1);
  const auto qb = B.value(B.elements() - 1, 1.0);
  const real p1 = p_of(qa), p2 = p_of(qb), rho1 = qa[0] / Apipe, u1 = qa[1] / qa[0];
  const real dp = p1 - p2, dk = su.loss_k * 0.5 * rho1 * u1 * u1;
  const real M2 = u1 * u1 * rho1 / (water.gamma * (p1 + water.p_inf));
  // K rho u^2/2 is the incompressible limit; at constant H, d rho/rho = gamma dp/(rho c^2) gives the
  // leading deviation gamma M^2 (1 + K/4) (review of #178), printed for comparison.
  const real lead = water.gamma * M2 * (1 + su.loss_k / 4);
  std::printf("  K = %.1f over A: dp %.9e Pa, K rho u^2/2 %.9e Pa, rel. diff %.2e (gamma M^2 (1 + K/4) %.2e)\n",
              su.loss_k, dp, dk, std::abs(dp / dk - 1), lead);
  // The distributed loss kappa = K/L on a constant-area adiabatic pipe is the Fanno line with
  // f/D = kappa: the discrete steady state is on it up to the momentum residual that the
  // acceptance leaves and the round-off of the pressure, as in steady_friction_pressure_drop.
  const auto fl = fanno(rho1, u1, p1, su.loss_k * D / 5.0, 5.0);
  const real dpf = p1 - fl[2];
  const auto bm = balance_bound(nt, 0.5);
  const real rnd = 100 * std::numeric_limits<real>::epsilon() * (p1 + water.p_inf);
  std::printf("  Fanno line with f/D = K/L: |dp - dp_Fanno| %.2e Pa (bound %.2e Pa)\n", std::abs(dp - dpf),
              bm[2] / Apipe + rnd);
  STDG_CHECK(std::abs(dp - dpf) <= bm[2] / Apipe + rnd);
  // Pipe B has no source: its pressure is uniform at the steady state, to the same bound.
  const real pb0 = p_of(B.value(0, -1.0));
  std::printf("  pipe B (no source): |p_in - p_out| %.1e Pa\n", std::abs(pb0 - p2));
  STDG_CHECK(std::abs(pb0 - p2) <= bm[2] / Apipe + rnd);
}

STDG_TEST(steady_uniform_heat_enthalpy_rise) {
  Setup su;
  su.friction = false;
  su.heat = 4e5;  // W/m over pipe B
  std::vector<real> theta;
  auto c = make_case(false, su, theta);
  Net& nt = *c.nt;
  const real rho0 = rho_of_T(15.52e6, 560), u0 = 2.0;
  set_flow(nt, rho0, u0, 15.52e6 - 0.5 * rho0 * u0 * u0, 0.0);
  const int slabs = march(nt, 0.5, 400);
  std::printf("  march: %d slabs of 0.5 s until KINSOL accepts the predictor\n", slabs);
  STDG_CHECK(slabs > 0);
  const real defect = steady_defect(nt, 0.5);
  // Port fluxes (the fluxes the pipe ends and the nodes share, T6 Prop 4.2): into pipe A from R,
  // through J (port 1 is B:start), out of B into O.
  const auto r = ports(nt, "R", 0.5)[0], o = ports(nt, "O", 0.5)[0];
  const auto j = ports(nt, "J", 0.5);
  const real mdot = -r.mass_in, Hin = -r.energy_in / mdot, HJ = -j[1].energy_in / -j[1].mass_in;
  const real Hout = o.energy_in / o.mass_in;
  const real rise = o.energy_in + j[1].energy_in;  // energy out of B minus energy into B
  const real QL = su.heat * 5.0;
  const real g = solver::rounding_bound(Net::operation_count());
  std::printf("  steady defect %.2f gamma_n T; q' L %.9e W, energy flux rise of B %.9e W, rel. diff %.2e\n", defect, QL,
              rise, std::abs(rise / QL - 1));
  std::printf("  mdot %.9f kg/s: H_out - H_J %.9e J/kg (q' L/mdot %.9e), H_J - H_in %.1e J/kg\n", mdot, Hout - HJ,
              QL / mdot, HJ - Hin);
  STDG_CHECK(defect <= 1);
  // Steady energy balance of the network: out at O minus in at R equals q' L, up to the residual
  // that the acceptance leaves (balance_bound) and the rounding of the four fluxes.
  const auto bb = balance_bound(nt, 0.5);
  const real net_rise = o.energy_in + r.energy_in;
  const real bound = bb[1] + 4 * g * (std::abs(o.energy_in) + std::abs(r.energy_in) + QL);
  std::printf("  network: E_out - E_in - q' L = %.2e W (bound %.2e W); pipe B alone %.2e W\n", net_rise - QL, bound,
              rise - QL);
  STDG_CHECK(std::abs(net_rise - QL) <= bound);
  STDG_CHECK(std::abs(rise - QL) <= bound);
  // The enthalpy rise is q' L/mdot, and pipe A (no source) keeps its total enthalpy, to the same
  // relative level.
  STDG_CHECK(std::abs((Hout - HJ) * mdot - QL) <= 2 * bound + bb[0] * std::abs(Hout));
  STDG_CHECK(std::abs(HJ - Hin) * mdot <= bound + bb[0] * std::abs(Hout));
}

STDG_TEST(source_law_without_parameters_has_zero_columns) {
  Setup su;
  su.loss_k = 1.0;
  std::vector<real> theta;
  auto c = make_case(false, su, theta);
  Net& nt = *c.nt;
  const auto X = random_state(nt, 2, 0.5);
  std::vector<real> col(nt.size());
  nt.parameter_derivative(X, 1, col);  // theta_1 (heat) enters no law here
  STDG_CHECK(std::all_of(col.begin(), col.end(), [](real v) { return v == 0; }));
  nt.parameter_derivative(X, 0, col);
  STDG_CHECK(std::any_of(col.begin(), col.end(), [](real v) { return v != 0; }));
}

int main() { return stdg::test::run_all(); }
