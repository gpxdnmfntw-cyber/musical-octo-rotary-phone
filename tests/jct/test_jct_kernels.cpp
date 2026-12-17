// Pointwise junction kernels (WP-JCT, issue #87): exact derivatives against complex steps,
// T6 Prop 3.4 (transparency, nozzle invariants), Prop 3.5 (scattering at rest), Prop 6.8
// (critical-flow junction: root, pivot), the open end (D18 (i)) at its two branches.

#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "stdg/jct/critical_flow.hpp"
#include "stdg/jct/port.hpp"
#include "stdg/jct/thermo.hpp"
#include "stdg/solver/dense_lu.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::jct;
using cplx = std::complex<real>;

namespace {

constexpr real h_cs = 1e-30;

template <class T>
NodeSide<T> node_of(const Thermo& th, const T& rho, const T& E) {
  NodeSide<T> J;
  J.rho = rho;
  J.p = th.pressure(rho, E);
  J.h = th.enthalpy(rho, J.p);
  return J;
}

/// Outputs of the port kernel as a flat list: C, M, flux[3], mass_in, energy_in.
template <class T>
std::array<T, 7> port_outputs(const Thermo& th, const PortData& pd, const std::array<T, 7>& x, real dp, bool open,
                              const NodeSide<real>* res) {
  NodeSide<T> J = res ? NodeSide<T>{T(res->p), T(res->h), T(res->rho)} : node_of(th, x[0], x[1]);
  const auto r = port_point<T>(th, pd, J, x[2], x[3], {x[4], x[5], x[6]}, dp, open);
  STDG_CHECK(r.valid);
  return {r.C, r.M, r.flux[0], r.flux[1], r.flux[2], r.mass_in, r.energy_in};
}

/// max over outputs and inputs of |dual - complex step| / max(|dual|, |cs|, tiny).
real port_derivative_error(const Thermo& th, const PortData& pd, const std::array<real, 7>& x0, real dp, bool open,
                           const NodeSide<real>* res = nullptr) {
  using D = dual<7>;
  std::array<D, 7> xd{};
  for (std::size_t j = 0; j < 7; ++j) xd[j] = D::variable(x0[j], j);
  const auto yd = port_outputs<D>(th, pd, xd, dp, open, res);
  real worst = 0;
  for (std::size_t j = 0; j < 7; ++j) {
    std::array<cplx, 7> xc{};
    for (std::size_t i = 0; i < 7; ++i) xc[i] = cplx(x0[i], i == j ? h_cs * std::max(1.0, std::abs(x0[j])) : 0.0);
    const real hj = h_cs * std::max(1.0, std::abs(x0[j]));
    const auto yc = port_outputs<cplx>(th, pd, xc, dp, open, res);
    for (std::size_t i = 0; i < 7; ++i) {
      const real cs = yc[i].imag() / hj, du = yd[i].d[j];
      real ref = 0;
      for (std::size_t k = 0; k < 7; ++k) ref = std::max(ref, std::abs(yd[i].d[k]) * std::max(1.0, std::abs(x0[k])));
      ref /= std::max(1.0, std::abs(x0[j]));
      if (ref > 0) worst = std::max(worst, std::abs(cs - du) / ref);
    }
  }
  return worst;
}

const Thermo gas{1.4, 0.0, 0.0};
const Thermo water{4.4, 6.0e8, 0.0};

/// Trace (A rho, A rho u_s, A rho E) from primitives.
std::array<real, 3> trace(const Thermo& th, real A, real rho, real u, real p) {
  return {A * rho, A * rho * u, A * (th.rho_e(rho, p) + 0.5 * rho * u * u)};
}

}  // namespace

STDG_TEST(port_kernel_derivatives_vs_complex_step) {
  real worst = 0;
  for (const Thermo& th : {gas, water}) {
    const bool liq = th.p_inf > 0;
    const real rho = liq ? 750.0 : 1.2, p = liq ? 1.55e7 : 1.0e5;
    const real E = th.rho_e(rho, p);
    for (const int sigma : {-1, 1})
      for (const real ustar : {0.7 * (liq ? 10.0 : 30.0), -0.6 * (liq ? 10.0 : 30.0)}) {
        PortData pd;
        pd.area = 0.3;
        pd.outward_sign = sigma;
        pd.loss = {0.8, 1.3, 0.2, 0.5};
        pd.multiplicity = 3;
        pd.dphi = 4.0;
        const real us = -sigma * ustar * 0.9;  // pipe velocity of the same sense
        const auto q = trace(th, pd.area, rho * 1.01, us, p * 1.001);
        const std::array<real, 7> x{rho, E, ustar, p * 0.999, q[0], q[1], q[2]};
        for (const real dp : {0.0, 0.01 * p}) worst = std::max(worst, port_derivative_error(th, pd, x, dp, false));
        // Open end: both branches; reservoir side.
        const NodeSide<real> R{p * 0.98, th.enthalpy(rho * 0.97, p * 0.98), rho * 0.97};
        worst = std::max(worst, port_derivative_error(th, pd, x, 0.0, true, &R));
        // Sonic branch of the open end: reservoir far below.
        const NodeSide<real> R0{p * 0.05, th.enthalpy(rho, p * 0.05), rho};
        std::array<real, 7> xs = x;
        xs[2] = -std::abs(ustar);
        worst = std::max(worst, port_derivative_error(th, pd, xs, 0.0, true, &R0));
      }
  }
  std::printf("  port kernel: max relative |dual - complex step| = %.2e\n", worst);
  STDG_CHECK(worst < 1e-13);
}

STDG_TEST(critical_flow_derivatives_vs_complex_step) {
  const Thermo& th = gas;
  const auto gc = ChebyshevSurface::interpolate(
      [](real p0, real h0) {  // single-phase critical flux of the ideal gas (T6 Prop 6.1)
        const real g = 1.4, rho0 = g * p0 / ((g - 1) * h0), c0 = std::sqrt((g - 1) * h0);
        return rho0 * c0 * std::pow(2 / (g + 1), (g + 1) / (2 * (g - 1)));
      },
      2e4, 4e5, 1e5, 6e5, 12, 12);
  const CriticalFlowData d{0.01, 0.8, &gc};
  real worst = 0;
  const real rho = 1.2, p = 1e5, E = th.rho_e(rho, p);
  for (const real pR : {2e4, 0.99e5, 1.01e5, 3e5}) {
    const NodeSide<real> R{pR, th.enthalpy(1.0, pR), 1.0};
    for (const real g : {-300.0, -20.0, 20.0, 300.0}) {
      using D = dual<3>;
      const auto rd = critical_flow_point<D>(th, d, node_of<D>(th, D::variable(rho, 0), D::variable(E, 1)), R,
                                             D::variable(g, 2));
      const std::array<real, 3> x{rho, E, g};
      for (std::size_t j = 0; j < 3; ++j) {
        std::array<cplx, 3> xc{x[0], x[1], x[2]};
        const real hj = h_cs * std::max(1.0, std::abs(x[j]));
        xc[j] += cplx(0, hj);
        const auto rc = critical_flow_point<cplx>(th, d, node_of<cplx>(th, xc[0], xc[1]), R, xc[2]);
        const std::array<real, 3> cs{rc.row.imag() / hj, rc.mass_in.imag() / hj, rc.energy_in.imag() / hj};
        const std::array<real, 3> du{rd.row.d[j], rd.mass_in.d[j], rd.energy_in.d[j]};
        const std::array<const D*, 3> outs{&rd.row, &rd.mass_in, &rd.energy_in};
        for (std::size_t i = 0; i < 3; ++i) {
          real ref = 0;
          for (std::size_t k = 0; k < 3; ++k) ref = std::max(ref, std::abs(outs[i]->d[k]) * std::max(1.0, std::abs(x[k])));
          ref /= std::max(1.0, std::abs(x[j]));
          if (ref > 0) worst = std::max(worst, std::abs(cs[i] - du[i]) / ref);
        }
      }
    }
  }
  std::printf("  critical-flow row: max relative |dual - complex step| = %.2e\n", worst);
  STDG_CHECK(worst < 1e-13);
}

// T6 Prop 6.8: unique root clamp(g_orf, -C_D G_c(Y_R), C_D G_c(Y_J)), monotone through flow
// reversal; choked pivot 1 (up to the 1/c_J factor of the middle argument, absent there).
STDG_TEST(critical_flow_root_and_pivots) {
  const Thermo& th = gas;
  const auto gc = ChebyshevSurface::interpolate(
      [](real p0, real h0) {
        const real g = 1.4, rho0 = g * p0 / ((g - 1) * h0), c0 = std::sqrt((g - 1) * h0);
        return rho0 * c0 * std::pow(2 / (g + 1), (g + 1) / (2 * (g - 1)));
      },
      1e3, 4e5, 1e5, 6e5, 16, 16);
  const real rhoJ = 1.2, pJ = 1e5, hJ = th.enthalpy(rhoJ, pJ);
  const NodeSide<real> J{pJ, hJ, rhoJ};
  real worst = 0;
  int branches[3] = {0, 0, 0};
  for (const real cd : {0.6, 1.0})
    for (int i = 0; i <= 40; ++i) {
      const real pR = 0.02e5 + 2.5e5 * i / 40.0, rhoR = 1.0;
      const NodeSide<real> R{pR, th.enthalpy(rhoR, pR), rhoR};
      const CriticalFlowData d{0.01, cd, &gc};
      auto row = [&](real g) { return critical_flow_point<real>(th, d, J, R, g).row; };
      real a = -1e4, b = 1e4;  // bisection to the last bit
      for (int it = 0; it < 200; ++it) {
        const real c = 0.5 * (a + b);
        (row(c) > 0 ? b : a) = c;
      }
      const real g = 0.5 * (a + b);
      const real vhat = pJ >= pR ? 1 / rhoJ : 1 / rhoR;
      const real dpj = pJ - pR;
      const real gorf = cd * (dpj >= 0 ? 1 : -1) * std::sqrt(2 * std::abs(dpj) / vhat);
      const real lo = -cd * gc(pR, R.h).f, hi = cd * gc(pJ, hJ).f;
      const real expect = std::clamp(gorf, lo, hi);
      worst = std::max(worst, std::abs(g - expect) / (cd * gc(pJ, hJ).f));
      ++branches[expect == hi ? 2 : (expect == lo ? 0 : 1)];
      if (expect == hi) {  // choked: pivot 1
        using D = dual<1>;
        const auto rd = critical_flow_point<D>(th, d, NodeSide<D>{D(pJ), D(hJ), D(rhoJ)}, R, D::variable(g + 1.0, 0));
        STDG_CHECK_CLOSE(rd.row.d[0], 1.0, 0.0);
      }
    }
  std::printf("  root vs clamp formula: max rel %.2e; branches reverse/orifice/choked %d %d %d\n", worst, branches[0],
              branches[1], branches[2]);
  STDG_CHECK(worst < 1e-14);
  STDG_CHECK(branches[1] > 0 && branches[2] > 0);
}

// T6 Prop 3.4(a): equal areas and a continuous state: the star state is the trace, every row
// vanishes and the junction flux is the pipe's own flux.
STDG_TEST(transparent_two_port) {
  for (const Thermo& th : {gas, water}) {
    const bool liq = th.p_inf > 0;
    const real rho = liq ? 740.0 : 1.1, p = liq ? 1.5e7 : 1.2e5, u = liq ? 12.0 : 25.0, A = 0.4;
    const real h = th.enthalpy(rho, p), H = h + 0.5 * u * u;
    const real p0 = th.stagnation_pressure(p, h, H);
    const real rhoJ = th.density_ph(p0, H);
    const NodeSide<real> J{p0, H, rhoJ};
    const auto q = trace(th, A, rho, u, p);
    // Pipe 1 ends at the node (sigma = +1), flow into the node: u_out = -u.
    PortData in{A, +1, {}, 1, 0};
    const auto r1 = port_point<real>(th, in, J, -u, p, q);
    // Pipe 2 starts at the node (sigma = -1), flow into the pipe: u_out = +u.
    PortData out{A, -1, {}, 1, 0};
    const auto r2 = port_point<real>(th, out, J, u, p, q);
    const real fs = rho * u * u + p;
    STDG_CHECK(std::abs(r1.C) + std::abs(r2.C) <= 4e-16 * p);
    STDG_CHECK(std::abs(r1.M) <= 8e-16 * p0 && std::abs(r2.M) <= 8e-16 * p0);
    for (const auto* r : {&r1, &r2}) {
      STDG_CHECK_CLOSE(r->flux[0], q[1], 4e-16 * std::abs(q[1]));
      STDG_CHECK_CLOSE(r->flux[1], A * fs, 4e-16 * A * fs);
      STDG_CHECK_CLOSE(r->flux[2], q[1] * H, 8e-16 * std::abs(q[1] * H));
    }
    STDG_CHECK(std::abs(r1.mass_in + r2.mass_in) <= 4e-16 * std::abs(q[1]));
  }
}

// T6 Prop 3.4(b): an area change A1 -> A2, K = 0: star states with the nozzle invariants
// (A rho u, H, s) satisfy every row of a direct two-port junction (p_J = p_0, h_J = H).
STDG_TEST(nozzle_invariants_two_port) {
  const Thermo& th = gas;
  const real A1 = 1.0, A2 = 0.45, rho1 = 1.2, u1 = 30.0, p1 = 1e5;
  const real h1 = th.enthalpy(rho1, p1), H = h1 + 0.5 * u1 * u1, k = th.isentrope(rho1, p1), mdot = A1 * rho1 * u1;
  // Pipe 2 state: rho2 on the isentrope with A2 rho2 u2 = mdot and h2 + u2^2/2 = H (Newton).
  real rho2 = rho1;
  for (int it = 0; it < 60; ++it) {
    auto f = [&](real r) {
      const real pp = k * std::pow(r, th.gamma), u2 = mdot / (A2 * r);
      return th.enthalpy(r, pp) + 0.5 * u2 * u2 - H;
    };
    const real hh = 1e-7 * rho2;
    rho2 -= f(rho2) * 2 * hh / (f(rho2 + hh) - f(rho2 - hh));
  }
  const real p2 = k * std::pow(rho2, th.gamma), u2 = mdot / (A2 * rho2);
  const real p0 = th.stagnation_pressure(p1, h1, H);
  const NodeSide<real> J{p0, H, th.density_ph(p0, H)};
  const auto r1 = port_point<real>(th, PortData{A1, +1, {}, 1, 0}, J, -u1, p1, trace(th, A1, rho1, u1, p1));
  const auto r2 = port_point<real>(th, PortData{A2, -1, {}, 1, 0}, J, u2, p2, trace(th, A2, rho2, u2, p2));
  std::printf("  nozzle invariants: rows C %.1e %.1e, M %.1e %.1e, mass %.1e, energy %.1e (Pa, kg/s, W)\n", r1.C, r2.C,
              r1.M, r2.M, r1.mass_in + r2.mass_in, r1.energy_in + r2.energy_in);
  STDG_CHECK(std::abs(r1.C) <= 16 * 2.2e-16 * p0 && std::abs(r2.C) <= 16 * 2.2e-16 * p0);
  STDG_CHECK(std::abs(r1.M) <= 16 * 2.2e-16 * p0 && std::abs(r2.M) <= 16 * 2.2e-16 * p0);
  STDG_CHECK(std::abs(r1.mass_in + r2.mass_in) <= 1e-13 * mdot);
  STDG_CHECK(std::abs(r1.energy_in + r2.energy_in) <= 1e-13 * mdot * H);
}

// T6 Prop 3.5: direct junction linearized at rest: w+* = S w-, S = 2 1 a^T - I, a_i = A_i/sum A.
// At zero throughput the energy row and the node enthalpy decouple (Prop 3.7(b): the direct
// junction is singular there), so the mechanical system (C, M, mass) is solved for
// (u*, p*, E_J) at fixed rho_J, which moves p_J.
STDG_TEST(scattering_matrix_at_rest) {
  const Thermo& th = gas;
  const std::vector<real> A{1.0, 0.5, 0.25, 0.8};
  const std::size_t P = A.size(), n = 2 * P + 1;
  const real rho = 1.2, p = 1e5, c = std::sqrt(th.sound_speed2(rho, p)), E = th.rho_e(rho, p);
  // Unknowns x = (u*_i, p*_i, E_J); rows (C_i, M_i, mass); all ports sigma = -1.
  std::vector<real> Jx(n * n, 0.0), Jq(n * 3 * P, 0.0);
  using D = dual<7>;
  for (std::size_t i = 0; i < P; ++i) {
    const auto q = trace(th, A[i], rho, 0.0, p);
    std::array<D, 7> x{D::variable(rho, 0), D::variable(E, 1), D::variable(0.0, 2), D::variable(p, 3),
                       D::variable(q[0], 4), D::variable(q[1], 5), D::variable(q[2], 6)};
    const auto J = node_of<D>(th, x[0], x[1]);
    const auto r = port_point<D>(th, PortData{A[i], -1, {}, 1, 0}, J, x[2], x[3], {x[4], x[5], x[6]});
    const std::array<const D*, 3> rows{&r.C, &r.M, &r.mass_in};
    const std::array<std::size_t, 3> ri{2 * i, 2 * i + 1, 2 * P};
    for (std::size_t a = 0; a < 3; ++a) {
      const D& y = *rows[a];
      Jx[ri[a] * n + 2 * i] += y.d[2];
      Jx[ri[a] * n + 2 * i + 1] += y.d[3];
      Jx[ri[a] * n + 2 * P] += y.d[1];
      for (std::size_t cc = 0; cc < 3; ++cc) Jq[ri[a] * 3 * P + 3 * i + cc] += y.d[4 + cc];
    }
  }
  std::vector<stdg::index_t> piv(n);
  STDG_CHECK(solver::lu_factor(Jx, static_cast<stdg::index_t>(n), piv) == 0);
  real worst = 0;
  const real sumA = A[0] + A[1] + A[2] + A[3];
  for (std::size_t j = 0; j < P; ++j) {
    // Outgoing amplitude w- = dp - rho c du = 1 in pipe j only (outward u; pipe start: u = u_s).
    const real dp = 0.5, du = -0.5 / (rho * c);
    const std::array<real, 3> dq{A[j] * dp / (c * c), A[j] * rho * du, A[j] * dp / (th.gamma - 1)};
    std::vector<real> rhs(n, 0.0);
    for (std::size_t r = 0; r < n; ++r)
      for (std::size_t cc = 0; cc < 3; ++cc) rhs[r] -= Jq[r * 3 * P + 3 * j + cc] * dq[cc];
    solver::lu_solve(Jx, static_cast<stdg::index_t>(n), piv, rhs);
    for (std::size_t i = 0; i < P; ++i) {
      const real wplus = rhs[2 * i + 1] + rho * c * rhs[2 * i];
      const real S = 2 * A[j] / sumA - (i == j ? 1.0 : 0.0);
      worst = std::max(worst, std::abs(wplus - S));
    }
  }
  std::printf("  scattering matrix: max |S - (2 1 a^T - I)| = %.2e\n", worst);
  STDG_CHECK(worst < 1e-13);
}

int main() { return stdg::test::run_all(); }
