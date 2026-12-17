#pragma once
// Shared cases of the pump-in-the-network tests (P2, issue #167; ADR 0068 §3).
//
// Steady head against flow. Reservoir RA -> suction pipe S -> pump PU (volume node, homologous
// model, prescribed speed) -> discharge pipe D -> reservoir RB. No gravity, no friction (the
// pipe law has no sources before P1), so at a steady state of the discrete equations both pipes
// are uniform and equal to the star states of their pump ports: suction (inflow to the node,
// k_in = 0) p0(w*_s) = p_J, discharge (outflow, k_out = 0) p0(w*_d) = p_J + rho_J g H(a, v) with
// v = Q/Q_R, Q = mdot_d/rho_J. Hence, measured on the pipes alone,
//     p0(pipe D) - p0(pipe S) = rho_J g H_R r^2 W_H(theta),
// a relation that a march reaches as the state stops changing. The back pressure p_RB moves the
// operating point along the characteristic: at RB the exit row (B) of D18 (i) sets the static
// pressure p_RB, so rho_J g H = p_RB + (dynamic pressure of D) - p_RA.

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "jct/jct_cases.hpp"
#include "pump/pump_cases.hpp"
#include "stdg/jct/solve.hpp"
#include "stdg/pump/network_pump.hpp"

namespace stdg::pump::network_cases {

constexpr std::size_t N = 2;
using Net = jct::EulerNetwork<euler::stiffened_gas, N>;

/// Rated data of the test pump: the illustrative pump of pump_cases.hpp (eta_R = 0.8).
inline RatedData rated() { return test_cases::rated(); }

/// Pipe area [m^2]: the rated flow at 15 m/s.
constexpr real area = 0.4;
constexpr real p_suction = 15.5e6;  ///< p of reservoir RA [Pa]
constexpr real T_res = 560;         ///< temperature of both reservoirs [K]
constexpr real cv = 431;            ///< c_v of the reservoir density rho(p, T) [J/(kg K)]

/// Density of the stiffened water at (p, T) for the reservoir statements: rho = (p + p_inf) /
/// ((gamma - 1) c_v T), 750 kg/m3 at (15.5 MPa, 560 K). Any positive function serves: it only
/// fixes the reservoir states.
inline real rho_of_T(real p, real T) {
  const euler::stiffened_gas w{};
  return (p + w.p_inf) / ((w.gamma - 1) * cv * T);
}

/// The loop with back pressure p_back and a pump with curves=`key`.
inline std::string loop_net(real p_back, const std::string& key) {
  const RatedData r = rated();
  char buf[2048];
  std::snprintf(buf, sizeof buf,
                "stdg-net 1\n"
                "gravity 0 0 0\n"
                "pipe S\n  point 0 0 0\n  point 5 0 0\n  area const %.17g\n  degree 2\n  elements 4\nendpipe\n"
                "pipe D\n  point 5 0 0\n  point 10 0 0\n  area const %.17g\n  degree 2\n  elements 4\nendpipe\n"
                "reservoir RA S:start p=%.17g T=%.17g\n"
                "pump PU V=0.5 curves=%s H_R=%.17g Q_R=%.17g omega_R=%.17g rho_R=%.17g tau_R=%.17g "
                "speed=%.17g S:end D:start\n"
                "reservoir RB D:end p=%.17g T=%.17g\n",
                area, area, p_suction, T_res, key.c_str(), r.head, r.flow, r.speed, r.density, r.torque, r.speed,
                p_back, T_res);
  return buf;
}

struct OperatingPoint {
  real v = 0;          ///< Q/Q_R at the last slab
  real rho = 0;        ///< rho_J at the last slab
  real dp0 = 0;        ///< p0(D) - p0(S) [Pa], measured on the pipes
  real rise = 0;       ///< rho_J g H_R r^2 W_ref(theta) at the measured Q [Pa]
  real bound = 0;      ///< KINSOL's test on the term size of the pressure rows [Pa]
  int slabs = 0;
  long newton = 0;
  bool converged = true;   ///< every slab met KINSOL's test
  bool stationary = false; ///< a slab returned at its predictor: steady to KINSOL's test
};

/// Stagnation pressure, mass flow and pressure of a pipe at arc length s.
inline std::array<real, 3> pipe_state(const Net& nt, std::size_t p, real s) {
  const jct::Thermo& th = nt.thermo();
  const auto q = nt.pipe(p).value_at(s);
  const real rho = q[0] / area, u = q[1] / q[0];
  const real pr = th.pressure(rho, q[2] / area - 0.5 * rho * u * u);
  const real h = th.enthalpy(rho, pr);
  return {th.stagnation_pressure(pr, h, h + 0.5 * u * u), q[1], pr};
}

/// March the loop at back pressure p_back from uniform flow at v0 until a slab returns at its
/// predictor (KINSOL's initial-guess test: the state no longer changes to KINSOL's test, D24 §1;
/// counted, at most `max_slabs`), and measure the operating point there. `w_ref(c, s)` is the
/// reference characteristic W_H for `rise`.
///
/// Bound. At a state that KINSOL accepts, every row is at most fnorm_tol times its D17 scale,
/// which is at most its term size (S_i <= T_i, ADR 0017). The pressure relation is a
/// combination of the momentum rows of the two pipes and rows (M) of the two ports, whose
/// terms are of the size of the pressures, so |dp0 - rise| <= fnorm_tol (|p0(D)| + |p0(S)|).
/// A modelling error (another density in H, the suction flow in Q, g missing) is of the order
/// of 1e-3 of the head or more and exceeds it.
inline OperatingPoint operating_point(const std::map<std::string, PumpCurves>& curves, const std::string& key,
                                      real p_back, real v0, const std::function<real(real, real)>& w_ref,
                                      int max_slabs = 200, real dt = 0.2) {
  const RatedData r = rated();
  const auto nw = jct_test::build(loop_net(p_back, key));
  jct::NetworkOptions opt;
  opt.density_from_temperature = rho_of_T;
  opt.pump_model = network_pump_model(curves);
  const euler::stiffened_gas water{};
  Net nt(nw, water, opt);
  const real rho0 = rho_of_T(p_suction, T_res), u0 = v0 * r.flow / area;
  nt.set_initial([&](std::size_t, real, const dg::svec<2>& a) {
    return euler::to_conservative(water, rho0, u0, p_suction, a[0]);
  },
                 [&](std::size_t) { return std::array<real, 2>{rho0, p_suction}; });
  solver::Context ctx;
  jct::NetworkStepper<Net> st(ctx, nt);
  const std::size_t pu = nt.node_index("PU");
  OperatingPoint op;
  std::vector<real> U;
  for (int k = 0; k < max_slabs && !op.stationary; ++k) {
    const auto res = st.step(dt, U);
    op.newton += res.stats.nonlinear_iterations;
    if (!res.converged()) {
      op.converged = false;
      std::printf("    slab %d: %s\n", k, res.message.c_str());
      return op;
    }
    op.stationary = res.stats.initial_guess_returns > 0;
    const auto sS = pipe_state(nt, 0, 2.5), sD = pipe_state(nt, 1, 7.5);
    const real rhoJ = nt.node(pu).prev[0];
    const real Q = sD[1] / rhoJ, v = Q / r.flow;  // sD[1] = A rho u, the mass flow
    const real a = 1.0;                           // speed = omega_R
    const real r2 = a * a + v * v, rr = std::sqrt(r2);
    op.v = v;
    op.rho = rhoJ;
    op.dp0 = sD[0] - sS[0];
    op.rise = rhoJ * standard_gravity * r.head * r2 * w_ref(a / rr, v / rr);
    op.bound = res.fnorm_tol * (std::abs(sD[0]) + std::abs(sS[0]));
    op.slabs = k + 1;
    if (std::getenv("STDG_PUMP_DEBUG"))
      std::printf("    slab %d: v %.8f dp0 - rise %.3e Pa, Newton %ld\n", k, v, op.dp0 - op.rise,
                  res.stats.nonlinear_iterations);
  }
  return op;
}

}  // namespace stdg::pump::network_cases
