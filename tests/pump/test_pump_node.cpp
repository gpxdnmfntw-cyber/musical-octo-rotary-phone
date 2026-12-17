// Pump volume node: Jacobian against complex step, value-path consistency, slab balances
// of mass and energy with the port fluxes and the shaft work (WP-PUMP, #82).

#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "pump_cases.hpp"
#include "stdg/cheb/calculus.hpp"
#include "stdg/pump/node.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::pump;
namespace tc = stdg::pump::test_cases;
constexpr real eps = std::numeric_limits<real>::epsilon();
constexpr std::size_t Nt = 2;
using Node = PumpNode<Nt>;
using cplx = std::complex<real>;

namespace {

struct Case {
  PumpNodeConfig cfg;
  std::vector<real> u, ts, td, prev;
  net::NodeContext ctx;
};

/// A state near operation (flow_sign +1) or in reverse flow (-1), with random time variation.
Case make_case(SpeedMode mode, int flow_sign, unsigned seed) {
  Case c;
  c.cfg.model = tc::model();
  c.cfg.eos = tc::water();
  c.cfg.volume = 2.0;
  c.cfg.ports[0] = {0.4, +1, 0.3, 0.5};   // suction: end of the cold-leg pipe
  c.cfg.ports[1] = {0.4, -1, 0.2, 0.1};   // discharge: start of the next pipe
  c.cfg.mode = mode;
  c.cfg.motor_torque = net::TimeSeries::ramp(0.0, 1.0, 4.0e5, 3.0e5);
  c.cfg.speed = net::TimeSeries::ramp(0.0, 1.0, 120.0, 110.0);
  const StiffenedGas& g = c.cfg.eos;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<real> U(-1, 1);
  const std::size_t n1 = Nt + 1;
  auto series = [&](real mean, real rel) {
    std::vector<real> s(n1);
    s[0] = mean;
    for (std::size_t n = 1; n < n1; ++n) s[n] = rel * mean * U(rng);
    return s;
  };
  const real rho = 750, p = 15.5e6, u0 = 15.0 * flow_sign;
  const real E = (p + g.gamma * g.p_inf) / (g.gamma - 1) + rho * g.q;
  c.u.assign(Node::size, 0.0);
  auto put = [&](std::size_t off, const std::vector<real>& s) {
    for (std::size_t n = 0; n < n1; ++n) c.u[off + n] = s[n];
  };
  put(Node::off_rho, series(rho, 1e-3));
  put(Node::off_E, series(E * 1.0005, 1e-4));
  put(Node::off_omega, series(118.0, 1e-2));
  for (std::size_t k = 0; k < Node::m1; ++k) {
    c.u[Node::off_star_var(0) + k] = -u0 * (1 + 0.05 * U(rng));
    c.u[Node::off_star_var(1) + k] = p * (1 + 1e-3 * U(rng));
    c.u[Node::off_star_var(2) + k] = u0 * (1 + 0.05 * U(rng));
    c.u[Node::off_star_var(3) + k] = (p + 0.6e6) * (1 + 1e-3 * U(rng));
  }
  auto trace = [&](real r, real uu, real pp, real A) {
    const real Et = (pp + g.gamma * g.p_inf) / (g.gamma - 1) + 0.5 * r * uu * uu;
    std::vector<real> t(3 * n1);
    const auto a = series(A * r, 1e-3), b = series(A * r * uu, 1e-2), d = series(A * Et, 1e-4);
    for (std::size_t n = 0; n < n1; ++n) {
      t[n] = a[n];
      t[n1 + n] = b[n];
      t[2 * n1 + n] = d[n];
    }
    return t;
  };
  c.ts = trace(752, u0, p - 2e3, 0.4);
  c.td = trace(749, u0, p + 0.6e6, 0.4);
  c.prev = {rho * 0.999, E, 119.0};
  c.ctx.t_begin = 0.3;
  c.ctx.t_end = 0.35;
  c.ctx.time_degree = static_cast<int>(Nt);
  return c;
}

void finish_ctx(Case& c) { c.ctx.previous = c.prev; }

std::vector<real> magnitudes(const Case& c, const Node& node) {
  auto U = node.unknown_magnitudes(c.u[0], c.u[Node::off_E]);
  for (std::size_t j = 0; j < c.ts.size(); ++j) U.push_back(std::abs(c.ts[j / (Nt + 1) * (Nt + 1)]));
  for (std::size_t j = 0; j < c.td.size(); ++j) U.push_back(std::abs(c.td[j / (Nt + 1) * (Nt + 1)]));
  return U;
}

void check_complex_step(SpeedMode mode, int flow_sign, unsigned seed) {
  Case c = make_case(mode, flow_sign, seed);
  finish_ctx(c);
  Node node(c.cfg);
  PumpEvaluation ev;
  const std::array<std::span<const real>, 2> tr{c.ts, c.td};
  node.evaluate(c.ctx, tr, c.u, ev, true);
  const std::size_t ns = Node::size, nt = Node::trace_size, nf = 6 * Node::m1, ng = 6 * (Nt + 1);
  const std::size_t ncol = ns + 2 * nt;
  const auto Umag = magnitudes(c, node);
  // Complex-step columns.
  std::vector<real> err_res(ns, 0.0), mag_res(ns, 0.0), err_f(nf, 0.0), mag_f(nf, 0.0),
      err_g(ng, 0.0), mag_g(ng, 0.0);
  for (std::size_t j = 0; j < ncol; ++j) {
    std::vector<cplx> u(c.u.begin(), c.u.end()), ts(c.ts.begin(), c.ts.end()), td(c.td.begin(), c.td.end());
    const real h = 1e-30 * Umag[j];
    if (j < ns) u[j] += cplx(0, h);
    else if (j < ns + nt) ts[j - ns] += cplx(0, h);
    else td[j - ns - nt] += cplx(0, h);
    std::vector<cplx> R(ns), F(nf), G(ng);
    node.values<cplx>(c.ctx, ts, td, u, R, F, G);
    auto jac = [&](const std::vector<real>& dn, const std::array<std::vector<real>, 2>& dt,
                   std::size_t r) {
      if (j < ns) return dn[r * ns + j];
      if (j < ns + nt) return dt[0][r * nt + (j - ns)];
      return dt[1][r * nt + (j - ns - nt)];
    };
    for (std::size_t r = 0; r < ns; ++r) {
      const real cs = R[r].imag() / h, an = jac(ev.dres_dnode, ev.dres_dtrace, r);
      err_res[r] = std::max(err_res[r], std::abs(cs - an) * Umag[j]);
      mag_res[r] = std::max(mag_res[r], std::abs(cs) * Umag[j]);
    }
    for (std::size_t r = 0; r < nf; ++r) {
      const real cs = F[r].imag() / h, an = jac(ev.dflux_dnode, ev.dflux_dtrace, r);
      err_f[r] = std::max(err_f[r], std::abs(cs - an) * Umag[j]);
      mag_f[r] = std::max(mag_f[r], std::abs(cs) * Umag[j]);
    }
    for (std::size_t r = 0; r < ng; ++r) {
      const real cs = G[r].imag() / h, an = jac(ev.dghost_dnode, ev.dghost_dtrace, r);
      err_g[r] = std::max(err_g[r], std::abs(cs - an) * Umag[j]);
      mag_g[r] = std::max(mag_g[r], std::abs(cs) * Umag[j]);
    }
  }
  auto worst = [](const std::vector<real>& e, const std::vector<real>& m) {
    real w = 0;
    for (std::size_t i = 0; i < e.size(); ++i) w = std::max(w, e[i] / m[i]);
    return w;
  };
  const real wr = worst(err_res, mag_res), wf = worst(err_f, mag_f), wg = worst(err_g, mag_g);
  std::printf("  mode %s, flow %+d: rel. Jacobian error (scaled rows) residual %.1e, flux %.1e, ghost %.1e\n",
              mode == SpeedMode::shaft ? "shaft" : "speed", flow_sign, wr, wf, wg);
  // Both are exact derivatives; the difference is the round-off of the sums over Mt+1
  // nodes and of the row terms (a few hundred operations): 1e3 eps relative to the row.
  STDG_CHECK(wr <= 1e3 * eps);
  STDG_CHECK(wf <= 1e3 * eps);
  STDG_CHECK(wg <= 1e3 * eps);

  // Value path (values<real>, used by node_residual) equals evaluate() to round-off.
  std::vector<real> R(ns), F(nf), G(ng);
  node.values<real>(c.ctx, c.ts, c.td, c.u, R, F, G);
  real d = 0;
  for (std::size_t r = 0; r < ns; ++r) d = std::max(d, std::abs(R[r] - ev.residual[r]) / (mag_res[r] + 1e-300));
  STDG_CHECK(d <= 1e3 * eps);
  // The net::NodeCondition Jacobian blocks are the same numbers.
  net::NodeJacobian J;
  node.jacobian(c.ctx, tr, c.u, J);
  STDG_CHECK(J.node_res_wrt_node == ev.dres_dnode);
  STDG_CHECK(J.node_res_wrt_interior[1] == ev.dres_dtrace[1]);
  STDG_CHECK(J.ghost_wrt_interior[1][0].size() == nt * nt);
}

}  // namespace

STDG_TEST(jacobian_against_complex_step) {
  check_complex_step(SpeedMode::shaft, +1, 1);
  check_complex_step(SpeedMode::shaft, -1, 2);
  check_complex_step(SpeedMode::prescribed, +1, 3);
  check_complex_step(SpeedMode::prescribed, -1, 4);
}

STDG_TEST(slab_balances_of_mass_and_energy) {
  // For ANY unknowns, integrating the time-DG rows over the slab gives
  //   y(+1) - y_prev - (dt/2) int I_Mt g = int R  (cheb/lifting.hpp),
  // with g built from the port fluxes f(q*) that the pipes receive. Mass: g = sum sigma F_m / V;
  // energy: g = (tau_hyd omega + sum sigma F_E)/V (shaft work = enthalpy outflow + storage).
  Case c = make_case(SpeedMode::shaft, +1, 5);
  finish_ctx(c);
  Node node(c.cfg);
  PumpEvaluation ev;
  const std::array<std::span<const real>, 2> tr{c.ts, c.td};
  node.evaluate(c.ctx, tr, c.u, ev, false);
  constexpr std::size_t Mt = Node::Mt, n1 = Nt + 1;
  const real dt = c.ctx.t_end - c.ctx.t_begin, V = c.cfg.volume;
  for (int which = 0; which < 2; ++which) {
    std::array<real, Mt + 1> g{};
    real scale = 0;
    for (std::size_t k = 0; k <= Mt; ++k) {
      real s = which == 1 ? ev.shaft_power[k] : 0.0;
      for (std::size_t i = 0; i < 2; ++i)
        s += static_cast<real>(c.cfg.ports[i].outward_sign) *
             ev.port_flux[(i * 3 + (which == 0 ? 0 : 2)) * (Mt + 1) + k];
      g[k] = s / V;
      scale = std::max(scale, std::abs(ev.port_flux[(3 + (which == 0 ? 0 : 2)) * (Mt + 1) + k]) / V);
    }
    const real ig = cheb::integral(cheb::values_to_coeffs<Mt>(g));
    std::array<real, n1> y{}, R{};
    for (std::size_t n = 0; n < n1; ++n) {
      y[n] = c.u[(which == 0 ? Node::off_rho : Node::off_E) + n];
      R[n] = ev.residual[(which == 0 ? Node::off_rho : Node::off_E) + n];
    }
    const real y1 = cheb::trace_plus(y);
    const real lhs = y1 - c.prev[static_cast<std::size_t>(which)] - 0.5 * dt * ig;
    const real defect = std::abs(lhs - cheb::integral(R));
    const real ref = std::abs(y1) + dt * scale;
    std::printf("  %s balance defect %.2e (relative %.1e)\n", which == 0 ? "mass" : "energy", defect, defect / ref);
    STDG_CHECK(defect <= 64 * eps * ref);
  }
  // Mass flow through the pump node agrees with the port fluxes: sigma F_m = -mdot_out.
  for (std::size_t k = 0; k <= Mt; ++k) {
    STDG_CHECK_CLOSE(-ev.port_flux[0 * (Mt + 1) + k] * c.cfg.ports[0].outward_sign, ev.mdot_suction[k],
                     4 * eps * std::abs(ev.mdot_suction[k]));
    STDG_CHECK_CLOSE(-ev.port_flux[3 * (Mt + 1) + k] * c.cfg.ports[1].outward_sign, ev.mdot_discharge[k],
                     4 * eps * std::abs(ev.mdot_discharge[k]));
  }
}

int main() { return stdg::test::run_all(); }
