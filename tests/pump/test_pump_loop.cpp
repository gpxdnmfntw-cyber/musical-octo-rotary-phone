// Pump in a single loop and pump coastdown, solved slab by slab with KINSOL at its default
// tolerances (D16) and the D17 scaling (WP-PUMP, #82).
//
// Loop: the pump volume node and one pipe of length Lp, represented by a single finite-volume
// cell (the N = 0 member of the space-time DG pipe, time degree Nt), whose start is attached
// to the discharge and whose end to the suction. The cell receives exactly the port fluxes
// f(q*) of the node (T6 Prop 4.2), has a wall-friction loss K_f (1/2) rho u|u| over its
// length and a cooler that relaxes its internal energy to e_ref at rate lambda (without a
// heat sink no steady state exists: shaft work is dissipated in the loop).
//
// Coastdown: the shaft ODE alone with the flow following the speed homologously (v = a,
// theta = pi/4), no motor and no friction torque: I omega' = -tau_R (omega/omega_R)^2
// (2 W_B(pi/4) = 1 up to round-off: pi/4 is a sample angle of the fit, as M is a multiple
// of 4, and the synthetic table holds beta = 1 there). Solution
// omega(t) = omega_0 / (1 + k omega_0 t), k = tau_R/(I omega_R^2) (separation of variables).
// The friction in the loop pipe uses the throughflow (mean face mass flux), see Loop::eval.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <functional>
#include <initializer_list>
#include <limits>
#include <vector>

#include "pump_cases.hpp"
#include "stdg/cheb/calculus.hpp"
#include "stdg/pump/node.hpp"
#include "stdg/solver/dense_lu.hpp"
#include "stdg/solver/kinsol_solver.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::pump;
namespace tc = stdg::pump::test_cases;
namespace sv = stdg::solver;
constexpr real eps = std::numeric_limits<real>::epsilon();
// Unit round-off u of D17 (gamma_n and u^(1/3)): DBL_EPSILON, the convention of SUNDIALS
// (SUN_UNIT_ROUNDOFF) and of the kinetics slab (#115), so that all modules use the same u.
constexpr real unit_roundoff = DBL_EPSILON;

namespace {

/// D17 residual scale S = max(B, 100 gamma_n T / u^(1/3)), T_r = sum_j |J_rj| U_j.
std::vector<real> d17_f_scale(const std::vector<real>& J, const std::vector<real>& U,
                              const std::vector<real>& B, std::size_t n_ops) {
  const std::size_t n = U.size();
  const real nu = static_cast<real>(n_ops) * unit_roundoff;
  const real gamma_n = nu / (1 - nu);
  std::vector<real> f(n);
  for (std::size_t r = 0; r < n; ++r) {
    real T = 0;
    for (std::size_t j = 0; j < n; ++j) T += std::abs(J[r * n + j]) * U[j];
    const real S = std::max(std::abs(B[r]), 100 * gamma_n * T / std::cbrt(unit_roundoff));
    f[r] = 1 / S;
  }
  return f;
}

using EvalFn = std::function<void(std::span<const real>, std::span<real>, std::vector<real>*)>;

/// Newton problem with an exact dense Jacobian: J v exact, preconditioner = LU of J.
struct DenseProblem {
  std::size_t n = 0;
  EvalFn eval;
  std::vector<real> J, LU;
  std::vector<index_t> piv;

  sv::NonlinearProblem make() {
    sv::NonlinearProblem p;
    p.size = static_cast<index_t>(n);
    p.residual = [this](std::span<const real> u, std::span<real> f) {
      eval(u, f, nullptr);
      return sv::CallbackStatus::ok;
    };
    p.jac_times_vec = [this](std::span<const real> u, std::span<const real> v, std::span<real> jv,
                             bool new_u) {
      if (new_u || J.empty()) {
        std::vector<real> f(n);
        eval(u, f, &J);
      }
      for (std::size_t r = 0; r < n; ++r) {
        real s = 0;
        for (std::size_t j = 0; j < n; ++j) s += J[r * n + j] * v[j];
        jv[r] = s;
      }
      return sv::CallbackStatus::ok;
    };
    p.prec_setup = [this](std::span<const real> u, std::span<const real>) {
      std::vector<real> f(n);
      eval(u, f, &LU);
      piv.assign(n, 0);
      return sv::lu_factor(LU, static_cast<index_t>(n), piv) == 0 ? sv::CallbackStatus::ok
                                                                   : sv::CallbackStatus::recoverable;
    };
    p.prec_solve = [this](std::span<const real>, std::span<const real>, std::span<real> v) {
      sv::lu_solve(LU, static_cast<index_t>(n), piv, v);
      return sv::CallbackStatus::ok;
    };
    return p;
  }
};

constexpr std::size_t Nt = 2;
using Node = PumpNode<Nt>;
constexpr std::size_t n1 = Nt + 1, m1 = Node::m1;

struct Loop {
  Node node;
  real A, Lp, Kf, lambda, e_ref;
  net::NodeContext ctx;
  std::vector<real> prev;  // rho_J, E_J, omega, (8 star fields unused), pipe q0, q1, q2
  static constexpr std::size_t np = Node::size, n = Node::size + 3 * n1;

  /// Residual and (optionally) the dense Jacobian of the whole loop.
  void eval(std::span<const real> u, std::span<real> F, std::vector<real>* J,
            PumpEvaluation* out = nullptr) const {
    std::span<const real> un = u.first(np), q = u.subspan(np, 3 * n1);
    const std::array<std::span<const real>, 2> tr{q, q};
    PumpEvaluation ev;
    net::NodeContext c = ctx;
    c.previous = std::span<const real>(prev.data(), 11);
    node.evaluate(c, tr, un, ev, J != nullptr);
    for (std::size_t r = 0; r < np; ++r) F[r] = ev.residual[r];
    if (J) {
      J->assign(n * n, 0.0);
      for (std::size_t r = 0; r < np; ++r) {
        for (std::size_t j = 0; j < np; ++j) (*J)[r * n + j] = ev.dres_dnode[r * np + j];
        for (std::size_t j = 0; j < 3 * n1; ++j)
          (*J)[r * n + np + j] = ev.dres_dtrace[0][r * 3 * n1 + j] + ev.dres_dtrace[1][r * 3 * n1 + j];
      }
    }
    // Pipe cell rows: L q - l^- q_prev - (dt/2) Pi I [ (f(s=0) - f(s=Lp))/Lp + S ].
    const real dt = ctx.t_end - ctx.t_begin;
    const auto& V = cheb::padded_values_matrix<Nt, Node::Mt>();
    const auto& P = nodal_projection<Nt>();
    const auto& L = cheb::time_dg_operator<Nt>();
    const auto& lm = cheb::lift_minus<Nt>();
    using D = dual<3>;
    std::array<std::array<real, m1>, 3> G{};
    std::array<std::array<std::array<real, 3>, m1>, 3> dS{};
    std::array<real, m1> dS_dm{};
    for (std::size_t k = 0; k < m1; ++k) {
      std::array<D, 3> qk{};
      for (std::size_t v = 0; v < 3; ++v) {
        real s = 0;
        for (std::size_t m = 0; m < n1; ++m) s += V(k, m) * q[v * n1 + m];
        qk[v] = D::variable(s, v);
      }
      // Friction from the throughflow mbar (mean of the two face mass fluxes), so that the
      // steady state does not depend on the velocity jump at the faces of the single cell.
      const real mbar = 0.5 * (ev.port_flux[0 * m1 + k] + ev.port_flux[3 * m1 + k]);
      const D Smom = -(Kf / (2 * Lp)) * signed_square(D(mbar)) / qk[0];
      dS_dm[k] = -(Kf / (2 * Lp)) * 2 * std::abs(mbar) / qk[0].v;
      const D Sen = -lambda * (qk[2] - 0.5 * qk[1] * qk[1] / qk[0] - qk[0] * e_ref);
      const std::array<D, 3> S{D(0.0), Smom, Sen};
      for (std::size_t v = 0; v < 3; ++v) {
        // Discharge port = pipe start (s = 0), suction port = pipe end (s = Lp).
        G[v][k] = (ev.port_flux[(3 + v) * m1 + k] - ev.port_flux[v * m1 + k]) / Lp + S[v].v;
        dS[v][k] = S[v].d;
      }
    }
    for (std::size_t v = 0; v < 3; ++v)
      for (std::size_t i = 0; i < n1; ++i) {
        const std::size_t r = np + v * n1 + i;
        real s = 0, gp = 0;
        for (std::size_t j = 0; j < n1; ++j) s += L(i, j) * q[v * n1 + j];
        for (std::size_t k = 0; k < m1; ++k) gp += P(i, k) * G[v][k];
        F[r] = s - lm[i] * prev[11 + v] - 0.5 * dt * gp;
        if (!J) continue;
        for (std::size_t j = 0; j < n1; ++j) (*J)[r * n + np + v * n1 + j] += L(i, j);
        for (std::size_t k = 0; k < m1; ++k) {
          const real w = -0.5 * dt * P(i, k);
          const std::size_t rd = (3 + v) * m1 + k, rs = v * m1 + k;
          for (std::size_t j = 0; j < np; ++j)
            (*J)[r * n + j] += w * (ev.dflux_dnode[rd * np + j] - ev.dflux_dnode[rs * np + j]) / Lp;
          for (std::size_t j = 0; j < 3 * n1; ++j) {
            real d = 0;
            for (std::size_t p = 0; p < 2; ++p)
              d += ev.dflux_dtrace[p][rd * 3 * n1 + j] - ev.dflux_dtrace[p][rs * 3 * n1 + j];
            (*J)[r * n + np + j] += w * d / Lp;
          }
          for (std::size_t vv = 0; vv < 3; ++vv)
            for (std::size_t m = 0; m < n1; ++m) (*J)[r * n + np + vv * n1 + m] += w * dS[v][k][vv] * V(k, m);
          if (v == 1) {  // d S_mom / d mbar through the mass fluxes of both ports
            const real wm = w * dS_dm[k] * 0.5;
            for (std::size_t j = 0; j < np; ++j)
              (*J)[r * n + j] += wm * (ev.dflux_dnode[k * np + j] + ev.dflux_dnode[(3 * m1 + k) * np + j]);
            for (std::size_t j = 0; j < 3 * n1; ++j)
              for (std::size_t p = 0; p < 2; ++p)
                (*J)[r * n + np + j] +=
                    wm * (ev.dflux_dtrace[p][k * 3 * n1 + j] + ev.dflux_dtrace[p][(3 * m1 + k) * 3 * n1 + j]);
          }
        }
      }
    if (out) *out = std::move(ev);
  }
};

real energy_of(const StiffenedGas& g, real rho, real p) {
  return (p + g.gamma * g.p_inf) / (g.gamma - 1) + rho * g.q;
}

template <std::size_t N>
real end_value(std::span<const real> c) {
  std::array<real, N + 1> a{};
  for (std::size_t m = 0; m <= N; ++m) a[m] = c[m];
  return cheb::trace_plus(a);
}

template <std::size_t N>
real integral_of(std::span<const real> c) {
  std::array<real, N + 1> a{};
  for (std::size_t m = 0; m <= N; ++m) a[m] = c[m];
  return cheb::integral(a);
}

}  // namespace

STDG_TEST(steady_loop_matches_analytic_operating_point) {
  PumpNodeConfig cfg;
  cfg.model = tc::model();
  cfg.eos = tc::water();
  cfg.volume = 2.0;
  const real A = 0.4;
  cfg.ports[0] = {A, +1, 0.0, 0.0};
  cfg.ports[1] = {A, -1, 0.0, 0.0};
  cfg.mode = SpeedMode::prescribed;
  cfg.speed = net::TimeSeries::constant(cfg.model.rated.speed);
  const PumpModel pm = cfg.model;
  const real g = pm.gravity;
  const real uR = pm.rated.flow / A;
  // Loss coefficient: 0.9 of the one that puts the operating point at the rated flow.
  Loop lp{Node(cfg), A, 50.0, 0.9 * 2 * g * pm.rated.head / (uR * uR), 1.0, 0.0, {}, {}};
  const real rho0 = 750, p0 = 15.5e6;
  const real E0 = energy_of(cfg.eos, rho0, p0);
  lp.e_ref = E0 / rho0;
  lp.prev.assign(14, 0.0);  // rest, uniform
  lp.prev[0] = rho0;
  lp.prev[1] = E0;
  lp.prev[2] = pm.rated.speed;
  lp.prev[11] = A * rho0;
  lp.prev[13] = A * E0;
  std::vector<real> star_prev{0.0, p0, 0.0, p0};
  lp.ctx.time_degree = static_cast<int>(Nt);
  sv::Context sctx;
  real t = 0, dt = 0.02;
  real worst_mass_identity = 0, last_dE = 0, last_RE = 0, last_dt = 0;
  long newton = 0;
  int slabs = 0;
  std::vector<real> u(Loop::n);
  PumpEvaluation last;
  while (t < 300.0) {
    lp.ctx.t_begin = t;
    lp.ctx.t_end = t + dt;
    // Canonical predictor: previous slab end, constant in tau.
    std::fill(u.begin(), u.end(), 0.0);
    u[Node::off_rho] = lp.prev[0];
    u[Node::off_E] = lp.prev[1];
    u[Node::off_omega] = lp.prev[2];
    for (std::size_t j = 0; j < 4; ++j)
      for (std::size_t k = 0; k < m1; ++k) u[Node::off_star_var(j) + k] = star_prev[j];
    for (std::size_t v = 0; v < 3; ++v) u[Loop::np + v * n1] = lp.prev[11 + v];
    // D17 scaling from the slab-start state.
    std::vector<real> U = lp.node.unknown_magnitudes(lp.prev[0], lp.prev[1]);
    const real rP = lp.prev[11] / A;
    const real pP = cfg.eos.pressure(rP, lp.prev[13] / A - 0.5 * lp.prev[12] * lp.prev[12] / (A * lp.prev[11]));
    const real cP = std::sqrt(cfg.eos.sound_speed2(rP, pP));
    for (real s : {A * rP, A * rP * cP, A * rP * cP * cP})
      for (std::size_t m = 0; m < n1; ++m) U.push_back(s);
    std::vector<real> B(Loop::n), J;
    lp.eval(u, B, &J);
    DenseProblem dp;
    dp.n = Loop::n;
    dp.eval = [&lp](std::span<const real> x, std::span<real> f, std::vector<real>* JJ) { lp.eval(x, f, JJ); };
    sv::KinsolOptions o;
    o.u_scale.resize(Loop::n);
    for (std::size_t j = 0; j < Loop::n; ++j) o.u_scale[j] = 1 / U[j];
    o.f_scale = d17_f_scale(J, U, B, lp.node.operation_count());
    sv::KinsolSolver solver(sctx, dp.make(), o);
    const auto res = solver.solve(u);
    STDG_CHECK(res.converged());
    if (!res.converged()) {
      std::printf("  slab %d at t = %g: %s\n", slabs, t, res.message.c_str());
      return;
    }
    newton += res.stats.nonlinear_iterations;
    // Mass identity of the slab: node and pipe exchange the same fluxes (T6 Prop 4.2), so
    // V rho(+1) + Lp q0(+1) - (previous) = V int R_rho + Lp int R_q0 for ANY iterate.
    std::vector<real> F(Loop::n);
    lp.eval(u, F, nullptr, &last);
    const std::span<const real> us(u);
    const std::span<const real> Fs(F);
    const real m_end = cfg.volume * end_value<Nt>(us.subspan(Node::off_rho, n1)) +
                       lp.Lp * end_value<Nt>(us.subspan(Loop::np, n1));
    const real m_prev = cfg.volume * lp.prev[0] + lp.Lp * lp.prev[11];
    const real m_res = cfg.volume * integral_of<Nt>(Fs.subspan(Node::off_rho, n1)) +
                       lp.Lp * integral_of<Nt>(Fs.subspan(Loop::np, n1));
    last_dE = end_value<Nt>(us.subspan(Node::off_E, n1)) - lp.prev[1];
    last_RE = integral_of<Nt>(Fs.subspan(Node::off_E, n1));
    last_dt = dt;
    worst_mass_identity = std::max(worst_mass_identity, std::abs(m_end - m_prev - m_res) / m_prev);
    // Slab-end values for the next slab.
    lp.prev[0] = end_value<Nt>(us.subspan(Node::off_rho, n1));
    lp.prev[1] = end_value<Nt>(us.subspan(Node::off_E, n1));
    lp.prev[2] = end_value<Nt>(us.subspan(Node::off_omega, n1));
    for (std::size_t v = 0; v < 3; ++v) lp.prev[11 + v] = end_value<Nt>(us.subspan(Loop::np + v * n1, n1));
    for (std::size_t j = 0; j < 4; ++j) star_prev[j] = u[Node::off_star_var(j) + 0];  // tau = +1
    t += dt;
    dt = std::min(dt * 1.4, 20.0);
    ++slabs;
  }
  // Steady state against the analytic operating point H_pump(Q) = H_loss(Q),
  // H_loss = K_f Q^2/(2 g A^2) (incompressible, uniform density).
  const real Q = last.flow[0];
  auto f = [&](real QQ) { return pm.head(1.0, QQ / pm.rated.flow) - lp.Kf * QQ * QQ / (2 * g * A * A); };
  real lo = 0.1 * pm.rated.flow, hi = 3 * pm.rated.flow;
  while (true) {  // bisection to adjacent doubles (f(lo) > 0 > f(hi))
    const real mid = 0.5 * (lo + hi);
    if (mid <= lo || mid >= hi) break;
    (f(mid) > 0 ? lo : hi) = mid;
  }
  const real Qa = 0.5 * (lo + hi);
  const real rel = std::abs(Q - Qa) / Qa;
  // First-order bound of what the incompressible operating point omits: the Mach number
  // squared of the stagnation relations and the density differences between the node and
  // the pipe (heating by the pump losses and by friction, removed by the cooler).
  const real rhoJ = lp.prev[0], rhoP = lp.prev[11] / A;
  const real pJ = cfg.eos.pressure(rhoJ, lp.prev[1]);
  const real cJ = std::sqrt(cfg.eos.sound_speed2(rhoJ, pJ));
  const real Mach = (Q / A) / cJ;
  const real drho = std::abs(rhoJ - rhoP) / rhoP;
  const real bound = Mach * Mach + drho;
  const real H = last.head[0], tau = last.torque[0], omega = pm.rated.speed;
  const real useful = rhoJ * g * H * Q, shaft = tau * omega;
  std::printf("  %d slabs to t = %.0f s, %ld Newton iterations; mass identity defect %.1e\n", slabs, t,
              newton, worst_mass_identity);
  std::printf("  Q = %.6f m3/s, analytic Q* = %.6f m3/s, rel. diff %.2e (bound M^2 + drho/rho = %.2e)\n", Q,
              Qa, rel, bound);
  std::printf("  H = %.3f m, shaft power %.5e W, rho g H Q %.5e W, loss %.4e W (efficiency %.4f)\n", H,
              shaft, useful, shaft - useful, useful / shaft);
  STDG_CHECK(rel <= bound);
  STDG_CHECK(worst_mass_identity <= 64 * eps);
  STDG_CHECK(shaft >= useful);  // second law at the operating point (T6 Prop 8.2(b))
  // Energy at steady state: the shaft work leaves the node as enthalpy flux,
  // tau omega = mdot_d H_d + mdot_s H_s (outward) = -sum sigma F_E.
  const real flux_E = -(cfg.ports[0].outward_sign * last.port_flux[2 * m1] +
                        cfg.ports[1].outward_sign * last.port_flux[5 * m1]);
  std::printf("  mdot %.2f kg/s; mdot (H_d - H_s) = %.6e W vs shaft work %.6e W (rel. diff %.1e)\n",
              last.mdot_discharge[0], flux_E, shaft, std::abs(flux_E - shaft) / shaft);
  // The time-DG energy row gives V (E(+1) - E_prev - int R_E) = dt * mean(tau omega - mdot H):
  // the imbalance is bounded by the last slab's storage change and residual.
  const real e_bound = 2 * cfg.volume * (std::abs(last_dE) + std::abs(last_RE)) / last_dt + 64 * eps * shaft;
  std::printf("  energy imbalance bound from the last slab: %.2e W\n", e_bound);
  STDG_CHECK(std::abs(flux_E - shaft) <= e_bound);
}

namespace {

template <std::size_t N>
real coastdown_error(real dt, real t_end) {
  PumpModel pm = tc::model();
  pm.friction = {};
  const real k = pm.rated.torque / (pm.rated.inertia * pm.rated.speed * pm.rated.speed);
  const real w0 = pm.rated.speed;
  sv::Context sctx;
  real w_prev = w0, t = 0;
  const auto steps = static_cast<std::size_t>(std::llround(t_end / dt));
  constexpr std::size_t M = padded_degree<N>;
  for (std::size_t s = 0; s < steps; ++s) {
    const auto& V = cheb::padded_values_matrix<N, M>();
    const auto& P = nodal_projection<N>();
    const auto& L = cheb::time_dg_operator<N>();
    EvalFn eval = [&](std::span<const real> w, std::span<real> F, std::vector<real>* J) {
      std::array<real, M + 1> g{}, dg{};
      for (std::size_t kk = 0; kk <= M; ++kk) {
        real wk = 0;
        for (std::size_t m = 0; m <= N; ++m) wk += V(kk, m) * w[m];
        using D = dual<1>;
        const D om = D::variable(wk, 0);
        const D Q = om * (pm.rated.flow / pm.rated.speed);  // v = a
        const D r = pm.shaft_rhs(om, Q, D(pm.rated.density), 0.0);
        g[kk] = r.v;
        dg[kk] = r.d[0];
      }
      time_dg_rows<N>(w, w_prev, dt, g, F);
      if (!J) return;
      J->assign((N + 1) * (N + 1), 0.0);
      for (std::size_t i = 0; i <= N; ++i)
        for (std::size_t j = 0; j <= N; ++j) {
          real s2 = L(i, j);
          for (std::size_t kk = 0; kk <= M; ++kk) s2 -= 0.5 * dt * P(i, kk) * dg[kk] * V(kk, j);
          (*J)[i * (N + 1) + j] = s2;
        }
    };
    std::vector<real> w(N + 1, 0.0), B(N + 1), J;
    w[0] = w_prev;
    eval(w, B, &J);
    DenseProblem dp;
    dp.n = N + 1;
    dp.eval = eval;
    sv::KinsolOptions o;
    o.u_scale.assign(N + 1, 1 / pm.rated.speed);
    // Declared operation count: the curve evaluation (2 series of degree 128) and the
    // projection; see PumpNode::operation_count().
    o.f_scale = d17_f_scale(J, std::vector<real>(N + 1, pm.rated.speed), B, 150 + 8 * 128 + 2 * (M + 1));
    sv::KinsolSolver solver(sctx, dp.make(), o);
    const auto res = solver.solve(w);
    if (!res.converged()) {
      std::printf("  [slab %zu: %s]", s, res.message.c_str());
      return std::numeric_limits<real>::quiet_NaN();
    }
    w_prev = end_value<N>(w);
    t += dt;
  }
  const real exact = w0 / (1 + k * w0 * t);
  return std::abs(w_prev - exact) / w0;
}

template <std::size_t N>
real coastdown_order(std::initializer_list<real> dts) {
  const real T = 16.0;
  real e_prev = 0, order = 0, dt_prev = 0;
  std::printf("  Nt = %zu:", N);
  for (real dt : dts) {
    const real e = coastdown_error<N>(dt, T);
    std::printf("  dt %.3f err %.2e", dt, e);
    if (e_prev > 0) order = std::log(e_prev / e) / std::log(dt_prev / dt);
    e_prev = e;
    dt_prev = dt;
  }
  std::printf("  order %.2f (2Nt+1 = %zu)\n", order, 2 * N + 1);
  return order;
}

}  // namespace

STDG_TEST(coastdown_against_analytic_solution) {
  // Slab-end superconvergence of the upwind time DG (order 2Nt+1, cheb/lifting.hpp): the
  // padded collocation (Mt = 2Nt+1) is exact for the quadratic torque, so the scheme is the
  // DG method itself.
  const real o1 = coastdown_order<1>({2.0, 1.0, 0.5});
  const real o2 = coastdown_order<2>({2.4, 2.0, 1.6});
  STDG_CHECK(o1 >= 2.5);
  STDG_CHECK(o2 >= 4.5);
  // Nt = 3 reaches the accuracy at which KINSOL stops (default fnormtol with the D17 residual
  // scale, about 1e-11 per slab relative to omega) already at dt = 2.4, so no order can be
  // measured with slabs that KINSOL (default settings) solves from the predictor (it stops
  // at the iteration limit on the first slab for dt = 3.2 with Nt = 2); it must not be worse
  // than Nt = 2.
  const real e2 = coastdown_error<2>(2.4, 16.0), e3 = coastdown_error<3>(2.4, 16.0);
  std::printf("  dt 2.4: error Nt = 2 %.2e, Nt = 3 %.2e\n", e2, e3);
  STDG_CHECK(e3 <= e2);
}

int main() { return stdg::test::run_all(); }
