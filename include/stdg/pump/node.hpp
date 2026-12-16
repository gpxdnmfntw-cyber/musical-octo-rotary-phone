#pragma once
// The pump as a volume node of the pipe network (WP-PUMP, issue #82; T6 Def 3.1, Def 4.1,
// §8.3, PR #59), single phase, written against the merged stdg::net node interface
// (net::NodeCondition) and the stdg::precond node unknowns (one dense group of node
// unknowns per node, attached to the end elements of its pipes).
//
// Ports. Slot 0 is the suction, slot 1 the discharge (net::NodeSpec order). All port
// quantities are in the outward coordinate of T6 §1: u > 0 is flow from the node into the
// pipe. A pipe trace in its own coordinate s has u_s; at a connection with outward_sign
// sigma (+1 at the pipe end, -1 at the pipe start; net/network.hpp) u = -sigma u_s.
//
// Unknowns (each a group of Nt+1 numbers, a "field" of net::LayoutOptions::node_fields):
//   field 0     rho_J     node density, Chebyshev coefficients in tau
//   field 1     E_J       node internal energy per volume rho_J e_J (the node stores no
//                         kinetic energy: stagnation state, T6 §1)
//   field 2     omega     shaft speed [rad/s]
//   fields 3-4  u*_s      suction star velocity at the Mt+1 = 2(Nt+1) padded CGL nodes in tau
//   fields 5-6  p*_s      suction star pressure, same nodes
//   fields 7-8  u*_d      discharge star velocity
//   fields 9-10 p*_d      discharge star pressure
// The star unknowns are nodal values at the padded nodes at which the port fluxes are
// evaluated (T6 Def 4.1(ii), Mt = 2Nt+1); since Mt+1 = 2(Nt+1), each occupies exactly two
// fields of the merged layout. 11 fields, 11(Nt+1) unknowns.
//
// Rows (same layout):
//   mass    L y - l^- rho_prev - (dt/2) Pi I [ -(mdot_s + mdot_d)/V ]
//   energy  L y - l^- E_prev   - (dt/2) Pi I [ (-mdot_s H*_s - mdot_d H*_d + tau_hyd omega)/V ]
//   shaft   L y - l^- w_prev   - (dt/2) Pi I [ (tau_m - tau_hyd - tau_fr)/I ]    (shaft mode)
//           or  omega^ - (prescribed speed series on the slab)                    (speed mode)
//   per port and padded node k:
//     (C) p* - p - rho c (u* - u)            characteristic leaving the pipe (pipe trace)
//     (M) p0(w*) - p_J - [discharge] rho_J g H + K 1/2 rho^ u*|u*|
// with mdot_i = A_i rho^_i u*_i, rho^ upwinded along u* (T6 (3.1)): u* > 0, state from the
// node, rho^ = rho(p*, h_J - u*^2/2) and H* = h_J; u* <= 0, entropy of the pipe trace,
// rho^ = rho(p*, s_i). K = k_out (u* > 0) or k_in (u* <= 0) of the connection. Pump flow
// Q = mdot_d/rho_J (volumetric, node density), a = omega/omega_R, v = Q/Q_R, head and
// torque from PumpModel. The pump work tau_hyd omega is the energy source of the node;
// its part beyond rho_J g H Q heats the node inventory (T6 §8.3: a volume is required).
//
// Fluxes (T6 Def 4.1(i), Prop 4.2). The flux of port i into its pipe, in the pipe's own
// coordinate, is f(q*) = (A rho^ u*_s, A(rho^ u*_s^2 + p*), A rho^ u*_s H*), u*_s = -sigma u*,
// at the Mt+1 padded nodes. These exact values enter the node balances; conservation over
// the network holds to round-off only if the pipe face uses the same values (the face
// fluctuation f(q) - f(q*) at these nodes). PumpNode::evaluate() returns them with their
// Jacobians; ghost_trace() returns Pi_Nt I_Mt q*, for pipe codes that accept a ghost state
// only (conservative only up to the difference between f(Pi q*) and Pi f(q*)). See
// docs/pump.md, "Adapter for PR #67".
//
// Thermodynamics: stiffened gas p = (gamma-1) rho (e - q) - gamma p_inf (euler::stiffened_gas,
// ideal gas for p_inf = q = 0), for which the inverse maps of T6 are closed form:
//   h - q = gamma (p + p_inf)/((gamma-1) rho),   isentrope (p + p_inf)/rho^gamma = const,
//   p0 + p_inf = (p + p_inf) ((H - q)/(h - q))^(gamma/(gamma-1)),   c^2 = gamma (p + p_inf)/rho.
// An EOS without these closed forms (IF97 surrogates) needs a backward p(h, s) (T6 §9 item 8).
//
// Ports at the node elevation (no hydrostatic correction of T6 §3.4); single phase (the
// Degradation interface of pump.hpp is not used here).

#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/lifting.hpp"
#include "stdg/core.hpp"
#include "stdg/net/interfaces.hpp"
#include "stdg/net/network.hpp"
#include "stdg/net/timeseries.hpp"
#include "stdg/pump/pump.hpp"
#include "stdg/pump/scalar.hpp"

namespace stdg::pump {

/// Stiffened-gas thermodynamics with the closed-form maps needed by the port rows.
struct StiffenedGas {
  real gamma = 1.4;
  real p_inf = 0;
  real q = 0;

  template <class T>
  [[nodiscard]] T pressure(const T& rho, const T& rho_e) const {
    return (gamma - 1) * (rho_e - rho * q) - gamma * p_inf;
  }
  /// rho from (p, h).
  template <class T>
  [[nodiscard]] T density_ph(const T& p, const T& h) const {
    return gamma * (p + p_inf) / ((gamma - 1) * (h - q));
  }
  /// h - q from (rho, p).
  template <class T>
  [[nodiscard]] T enthalpy_q(const T& rho, const T& p) const {
    return gamma * (p + p_inf) / ((gamma - 1) * rho);
  }
  /// Isentrope constant (p + p_inf)/rho^gamma.
  template <class T>
  [[nodiscard]] T isentrope(const T& rho, const T& p) const {
    return (p + p_inf) / pow_t(rho, gamma);
  }
  /// rho from (p, isentrope constant).
  template <class T>
  [[nodiscard]] T density_pk(const T& p, const T& k) const {
    return pow_t((p + p_inf) / k, 1 / gamma);
  }
  template <class T>
  [[nodiscard]] T sound_speed2(const T& rho, const T& p) const {
    return gamma * (p + p_inf) / rho;
  }
};

/// Port data of one connection.
struct PortData {
  real area = 0;         ///< A_i [m^2], pipe area at the port
  int outward_sign = 1;  ///< sigma (net::Connection::outward_sign)
  real k_in = 0;         ///< loss coefficient for flow from the pipe into the node (u* <= 0)
  real k_out = 0;        ///< loss coefficient for flow from the node into the pipe (u* > 0)
};

/// Port data of a connection of a built network: area of the pipe's area law at that end,
/// orientation and the loss coefficients.
[[nodiscard]] PortData port_from_connection(const net::Network& net, std::size_t connection);

enum class SpeedMode {
  shaft,       ///< I d omega/dt = tau_motor(t) - tau_hyd - tau_fr
  prescribed,  ///< omega(t) given (e.g. synchronous motor at speed)
};

struct PumpNodeConfig {
  PumpModel model;
  StiffenedGas eos;
  real volume = 0;                 ///< V > 0 [m^3]
  std::array<PortData, 2> ports;   ///< suction, discharge
  SpeedMode mode = SpeedMode::shaft;
  net::TimeSeries motor_torque;    ///< [N m] (shaft mode)
  net::TimeSeries speed;           ///< [rad/s] (prescribed mode)
};

/// Pointwise values at one padded tau node (also the diagnostics of the node).
template <class T>
struct PumpPoint {
  std::array<T, 2> C, M;        ///< port rows
  T g_rho, g_E, g_omega;        ///< right-hand sides of the three ODE rows
  std::array<std::array<T, 3>, 2> flux;   ///< f(q*) in the pipe coordinate, per port
  std::array<std::array<T, 3>, 2> qstar;  ///< conservative star state (A rho, A rho u_s, A rho E)
  std::array<T, 2> mdot;        ///< outward mass flow per port
  std::array<T, 2> H;           ///< total enthalpy of the port stream
  T head, torque, friction, Q, p_J, h_J;
};

/// Number of inputs of the pointwise kernel: rho_J, E_J, omega, u*_s, p*_s, u*_d, p*_d,
/// trace_s (3), trace_d (3).
inline constexpr std::size_t kPointInputs = 13;

/// The pointwise kernel (see the file comment). x: the 13 inputs; tau_motor at this time.
template <class T>
[[nodiscard]] PumpPoint<T> pump_point(const PumpNodeConfig& cfg, const std::array<T, kPointInputs>& x,
                                      real tau_motor) {
  const StiffenedGas& eos = cfg.eos;
  const PumpModel& pm = cfg.model;
  PumpPoint<T> r{};
  const T& rhoJ = x[0];
  const T& EJ = x[1];
  const T& omega = x[2];
  const T pJ = eos.pressure(rhoJ, EJ);
  const T hJq = eos.enthalpy_q(rhoJ, pJ);  // h_J - q
  r.p_J = pJ;
  r.h_J = hJq + eos.q;
  std::array<T, 2> rho_hat{};
  for (std::size_t i = 0; i < 2; ++i) {
    const PortData& pd = cfg.ports[i];
    const T& us = x[3 + 2 * i];
    const T& ps = x[4 + 2 * i];
    const T q0 = x[7 + 3 * i], q1 = x[8 + 3 * i], q2 = x[9 + 3 * i];
    const T rho = q0 / pd.area;
    const T u_pipe = q1 / q0;
    const T pp = eos.pressure(rho, q2 / pd.area - 0.5 * rho * u_pipe * u_pipe);
    const T u_out = -static_cast<real>(pd.outward_sign) * u_pipe;
    const T rc = sqrt_t(eos.sound_speed2(rho, pp)) * rho;
    r.C[i] = ps - pp - rc * (us - u_out);
    T rh, hq, H;
    real K;
    if (val(us) > 0) {  // into the pipe: node state
      hq = hJq - 0.5 * us * us;
      rh = eos.density_ph(ps, hq);
      H = r.h_J;
      K = pd.k_out;
    } else {  // into the node: entropy of the pipe trace
      rh = eos.density_pk(ps, eos.isentrope(rho, pp));
      hq = eos.enthalpy_q(rh, ps);
      H = hq + eos.q + 0.5 * us * us;
      K = pd.k_in;
    }
    rho_hat[i] = rh;
    const T p0 = (ps + eos.p_inf) * pow_t((hq + 0.5 * us * us) / hq, eos.gamma / (eos.gamma - 1)) - eos.p_inf;
    r.M[i] = p0 - pJ + 0.5 * K * rh * signed_square(us);
    r.mdot[i] = pd.area * rh * us;
    r.H[i] = H;
    const T u_s = -static_cast<real>(pd.outward_sign) * us;
    const T m_s = pd.area * rh * u_s;
    r.flux[i] = {m_s, m_s * u_s + pd.area * ps, m_s * H};
    r.qstar[i] = {pd.area * rh, m_s, pd.area * (rh * H - ps)};
  }
  r.Q = r.mdot[1] / rhoJ;
  const T a = omega / pm.rated.speed, v = r.Q / pm.rated.flow;
  r.head = pm.head(a, v);
  r.torque = pm.hydraulic_torque(a, v, rhoJ);
  r.friction = pm.friction_torque(a);
  r.M[1] = r.M[1] - rhoJ * pm.gravity * r.head;
  r.g_rho = -(r.mdot[0] + r.mdot[1]) / cfg.volume;
  r.g_E = (r.torque * omega - r.mdot[0] * r.H[0] - r.mdot[1] * r.H[1]) / cfg.volume;
  r.g_omega = (tau_motor - r.torque - r.friction) / pm.rated.inertia;
  return r;
}

/// Everything the node computes on one slab, with optional Jacobians (all row-major).
struct PumpEvaluation {
  std::vector<real> residual;           ///< node rows, node_size
  std::vector<real> port_flux;          ///< [port][var][k], 2 x 3 x (Mt+1)
  std::vector<real> ghost;              ///< [port][var][n], 2 x 3 x (Nt+1)
  // Jacobians (filled if requested):
  std::vector<real> dres_dnode;         ///< node_size x node_size
  std::array<std::vector<real>, 2> dres_dtrace;   ///< node_size x 3(Nt+1), per port
  std::vector<real> dflux_dnode;        ///< 6(Mt+1) x node_size
  std::array<std::vector<real>, 2> dflux_dtrace;  ///< 6(Mt+1) x 3(Nt+1)
  std::vector<real> dghost_dnode;       ///< 6(Nt+1) x node_size
  std::array<std::vector<real>, 2> dghost_dtrace; ///< 6(Nt+1) x 3(Nt+1)
  // Diagnostics at the padded nodes:
  std::vector<real> head, torque, flow, mdot_suction, mdot_discharge, shaft_power;
};

template <std::size_t Nt>
class PumpNode final : public net::NodeCondition {
public:
  static constexpr std::size_t Mt = padded_degree<Nt>;
  static constexpr std::size_t n1 = Nt + 1;
  static constexpr std::size_t m1 = Mt + 1;
  static constexpr std::size_t fields = 11;
  static constexpr std::size_t size = fields * n1;
  static constexpr std::size_t trace_size = 3 * n1;
  static_assert(m1 == 2 * n1);

  /// Offsets of the unknown groups.
  static constexpr std::size_t off_rho = 0, off_E = n1, off_omega = 2 * n1, off_star = 3 * n1;
  /// Offset of star variable j (0 u*_s, 1 p*_s, 2 u*_d, 3 p*_d).
  static constexpr std::size_t off_star_var(std::size_t j) { return off_star + j * m1; }

  explicit PumpNode(PumpNodeConfig cfg) : cfg_(std::move(cfg)) {
    expects(cfg_.volume > 0, "PumpNode: volume must be > 0 (T6 decision 1)");
    expects(cfg_.ports[0].area > 0 && cfg_.ports[1].area > 0, "PumpNode: port areas must be > 0");
    const RatedData& r = cfg_.model.rated;
    expects(r.head > 0 && r.flow > 0 && r.speed > 0 && r.density > 0 && r.torque > 0 && r.inertia > 0,
            "PumpNode: rated data must be positive");
  }

  [[nodiscard]] const PumpNodeConfig& config() const { return cfg_; }
  [[nodiscard]] std::size_t num_fields() const override { return fields; }

  /// Evaluates rows, port fluxes, ghost traces and (if jac) all Jacobians. interior[i]: the
  /// trace of the pipe at port i (3(Nt+1) coefficients [var][degree]).
  void evaluate(const net::NodeContext& ctx, std::span<const std::span<const real>> interior,
                std::span<const real> u, PumpEvaluation& ev, bool jac) const {
    expects(ctx.time_degree == static_cast<int>(Nt), "PumpNode: time degree mismatch");
    expects(interior.size() == 2 && interior[0].size() == trace_size && interior[1].size() == trace_size,
            "PumpNode: need two traces of size 3(Nt+1)");
    expects(u.size() == size, "PumpNode: node unknowns of wrong size");
    expects(ctx.previous.size() >= 3, "PumpNode: previous state (rho, E, omega) missing");
    const real dt = ctx.t_end - ctx.t_begin;
    const auto& V = cheb::padded_values_matrix<Nt, Mt>();
    const auto& P = nodal_projection<Nt>();
    const auto times = slab_node_times<Nt>(ctx.t_begin, ctx.t_end);

    resize(ev, jac);
    using D = dual<kPointInputs>;
    std::array<std::array<real, m1>, 3> g{};                 // ODE right-hand sides at nodes
    std::array<std::array<std::array<real, kPointInputs>, m1>, 3> dg{};
    for (std::size_t k = 0; k < m1; ++k) {
      std::array<real, kPointInputs> x0{};
      for (std::size_t f = 0; f < 3; ++f) {
        real s = 0;
        for (std::size_t n = 0; n < n1; ++n) s += V(k, n) * u[f * n1 + n];
        x0[f] = s;
      }
      for (std::size_t j = 0; j < 4; ++j) x0[3 + j] = u[off_star_var(j) + k];
      for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t var = 0; var < 3; ++var) {
          real s = 0;
          for (std::size_t n = 0; n < n1; ++n) s += V(k, n) * interior[i][var * n1 + n];
          x0[7 + 3 * i + var] = s;
        }
      const real tm = cfg_.mode == SpeedMode::shaft ? cfg_.motor_torque.value(times[k]) : 0.0;
      std::array<D, kPointInputs> xd{};
      for (std::size_t j = 0; j < kPointInputs; ++j) xd[j] = D::variable(x0[j], j);
      const PumpPoint<D> pt = pump_point<D>(cfg_, xd, tm);

      // Port rows at node k: rows off_star_var(0)+k (C_s), (1)+k (M_s), (2)+k (C_d), (3)+k (M_d).
      const std::array<const D*, 4> rows{&pt.C[0], &pt.M[0], &pt.C[1], &pt.M[1]};
      for (std::size_t j = 0; j < 4; ++j) {
        const std::size_t row = off_star_var(j) + k;
        ev.residual[row] = rows[j]->v;
        if (jac) scatter_point(rows[j]->d, k, V, ev.dres_dnode, ev.dres_dtrace, row, size);
      }
      const std::array<const D*, 3> gs{&pt.g_rho, &pt.g_E, &pt.g_omega};
      for (std::size_t f = 0; f < 3; ++f) {
        g[f][k] = gs[f]->v;
        dg[f][k] = gs[f]->d;
      }
      for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t var = 0; var < 3; ++var) {
          const std::size_t row = (i * 3 + var) * m1 + k;
          ev.port_flux[row] = pt.flux[i][var].v;
          if (jac) scatter_point(pt.flux[i][var].d, k, V, ev.dflux_dnode, ev.dflux_dtrace, row, size);
        }
      // Ghost: Pi I q*, accumulate the projection directly.
      for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t var = 0; var < 3; ++var)
          for (std::size_t n = 0; n < n1; ++n) {
            const std::size_t row = (i * 3 + var) * n1 + n;
            ev.ghost[row] += P(n, k) * pt.qstar[i][var].v;
            if (jac) {
              std::array<real, kPointInputs> d = pt.qstar[i][var].d;
              for (auto& e : d) e *= P(n, k);
              scatter_point(d, k, V, ev.dghost_dnode, ev.dghost_dtrace, row, size, true);
            }
          }
      ev.head[k] = pt.head.v;
      ev.torque[k] = pt.torque.v;
      ev.flow[k] = pt.Q.v;
      ev.mdot_suction[k] = pt.mdot[0].v;
      ev.mdot_discharge[k] = pt.mdot[1].v;
      ev.shaft_power[k] = pt.torque.v * x0[2];
    }

    // ODE rows (time-DG).
    const auto& L = cheb::time_dg_operator<Nt>();
    for (std::size_t f = 0; f < 3; ++f) {
      std::span<real> R(ev.residual.data() + f * n1, n1);
      if (f == 2 && cfg_.mode == SpeedMode::prescribed) {
        std::array<real, n1> w{};
        ctx.series(cfg_.speed, w);
        for (std::size_t n = 0; n < n1; ++n) R[n] = u[off_omega + n] - w[n];
        if (jac)
          for (std::size_t n = 0; n < n1; ++n) ev.dres_dnode[(off_omega + n) * size + off_omega + n] = 1;
        continue;
      }
      time_dg_rows<Nt>(u.subspan(f * n1, n1), ctx.previous[f], dt, g[f], R);
      if (!jac) continue;
      for (std::size_t i = 0; i < n1; ++i) {
        const std::size_t row = f * n1 + i;
        for (std::size_t j = 0; j < n1; ++j) ev.dres_dnode[row * size + f * n1 + j] += L(i, j);
        for (std::size_t k = 0; k < m1; ++k) {
          std::array<real, kPointInputs> d = dg[f][k];
          for (auto& e : d) e *= -0.5 * dt * P(i, k);
          scatter_point(d, k, V, ev.dres_dnode, ev.dres_dtrace, row, size, true);
        }
      }
    }
  }

  /// Value path for any scalar type (real: production residual; std::complex: complex-step
  /// verification of the Jacobian of evaluate()). trace_s, trace_d: 3(Nt+1) each; u: size;
  /// outputs: residual (size), port_flux (6(Mt+1)), ghost (6(Nt+1)).
  template <class T>
  void values(const net::NodeContext& ctx, std::span<const T> trace_s, std::span<const T> trace_d,
              std::span<const T> u, std::span<T> residual, std::span<T> port_flux,
              std::span<T> ghost) const {
    expects(ctx.time_degree == static_cast<int>(Nt), "PumpNode: time degree mismatch");
    expects(trace_s.size() == trace_size && trace_d.size() == trace_size && u.size() == size &&
                residual.size() == size && port_flux.size() == 6 * m1 && ghost.size() == 6 * n1,
            "PumpNode::values: wrong sizes");
    expects(ctx.previous.size() >= 3, "PumpNode: previous state (rho, E, omega) missing");
    const real dt = ctx.t_end - ctx.t_begin;
    const auto& V = cheb::padded_values_matrix<Nt, Mt>();
    const auto& P = nodal_projection<Nt>();
    const auto times = slab_node_times<Nt>(ctx.t_begin, ctx.t_end);
    const std::array<std::span<const T>, 2> tr{trace_s, trace_d};
    std::array<std::array<T, m1>, 3> g{};
    for (auto& x : ghost) x = T(0.0);
    for (std::size_t k = 0; k < m1; ++k) {
      std::array<T, kPointInputs> x{};
      for (std::size_t f = 0; f < 3; ++f) {
        T s(0.0);
        for (std::size_t n = 0; n < n1; ++n) s += V(k, n) * u[f * n1 + n];
        x[f] = s;
      }
      for (std::size_t j = 0; j < 4; ++j) x[3 + j] = u[off_star_var(j) + k];
      for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t var = 0; var < 3; ++var) {
          T s(0.0);
          for (std::size_t n = 0; n < n1; ++n) s += V(k, n) * tr[i][var * n1 + n];
          x[7 + 3 * i + var] = s;
        }
      const real tm = cfg_.mode == SpeedMode::shaft ? cfg_.motor_torque.value(times[k]) : 0.0;
      const PumpPoint<T> pt = pump_point<T>(cfg_, x, tm);
      residual[off_star_var(0) + k] = pt.C[0];
      residual[off_star_var(1) + k] = pt.M[0];
      residual[off_star_var(2) + k] = pt.C[1];
      residual[off_star_var(3) + k] = pt.M[1];
      g[0][k] = pt.g_rho;
      g[1][k] = pt.g_E;
      g[2][k] = pt.g_omega;
      for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t var = 0; var < 3; ++var) {
          port_flux[(i * 3 + var) * m1 + k] = pt.flux[i][var];
          for (std::size_t n = 0; n < n1; ++n) ghost[(i * 3 + var) * n1 + n] += P(n, k) * pt.qstar[i][var];
        }
    }
    const auto& L = cheb::time_dg_operator<Nt>();
    const auto& lm = cheb::lift_minus<Nt>();
    for (std::size_t f = 0; f < 3; ++f) {
      if (f == 2 && cfg_.mode == SpeedMode::prescribed) {
        std::array<real, n1> w{};
        ctx.series(cfg_.speed, w);
        for (std::size_t n = 0; n < n1; ++n) residual[off_omega + n] = u[off_omega + n] - w[n];
        continue;
      }
      for (std::size_t i = 0; i < n1; ++i) {
        T s(0.0);
        for (std::size_t j = 0; j < n1; ++j) s += L(i, j) * u[f * n1 + j];
        T gp(0.0);
        for (std::size_t k = 0; k < m1; ++k) gp += P(i, k) * g[f][k];
        residual[f * n1 + i] = s - lm[i] * ctx.previous[f] - 0.5 * dt * gp;
      }
    }
  }

  // --- net::NodeCondition ------------------------------------------------------------
  void ghost_trace(const net::NodeContext& ctx, std::span<const std::span<const real>> interior,
                   std::span<const real> u, std::size_t slot, std::span<real> ghost) const override {
    std::vector<real> res(size), flux(6 * m1), gh(6 * n1);
    values<real>(ctx, interior[0], interior[1], u, res, flux, gh);
    for (std::size_t j = 0; j < trace_size; ++j) ghost[j] = gh[slot * trace_size + j];
  }
  void node_residual(const net::NodeContext& ctx, std::span<const std::span<const real>> interior,
                     std::span<const real> u, std::span<real> out) const override {
    std::vector<real> flux(6 * m1), gh(6 * n1);
    values<real>(ctx, interior[0], interior[1], u, out.first(size), flux, gh);
  }
  [[nodiscard]] bool has_jacobian() const override { return true; }
  void jacobian(const net::NodeContext& ctx, std::span<const std::span<const real>> interior,
                std::span<const real> u, net::NodeJacobian& J) const override {
    PumpEvaluation ev;
    evaluate(ctx, interior, u, ev, true);
    J.ghost_wrt_interior.assign(2, std::vector<std::vector<real>>(2));
    J.ghost_wrt_node.assign(2, {});
    J.node_res_wrt_interior.assign(2, {});
    for (std::size_t c = 0; c < 2; ++c) {
      for (std::size_t j = 0; j < 2; ++j) {
        auto& b = J.ghost_wrt_interior[c][j];
        b.resize(trace_size * trace_size);
        for (std::size_t r = 0; r < trace_size; ++r)
          for (std::size_t q = 0; q < trace_size; ++q)
            b[r * trace_size + q] = ev.dghost_dtrace[j][(c * trace_size + r) * trace_size + q];
      }
      J.ghost_wrt_node[c].assign(ev.dghost_dnode.begin() + static_cast<std::ptrdiff_t>(c * trace_size * size),
                                 ev.dghost_dnode.begin() + static_cast<std::ptrdiff_t>((c + 1) * trace_size * size));
      J.node_res_wrt_interior[c] = ev.dres_dtrace[c];
    }
    J.node_res_wrt_node = ev.dres_dnode;
  }

  /// D17 magnitudes U of the node unknowns from a state: rho_J, |E_J|, omega_R, and the
  /// acoustic scales c_J, rho_J c_J^2 of the node for the star velocities and pressures.
  [[nodiscard]] std::vector<real> unknown_magnitudes(real rho_J, real E_J) const {
    const real p = cfg_.eos.pressure(rho_J, E_J);
    const real c = std::sqrt(cfg_.eos.sound_speed2(rho_J, p));
    std::vector<real> U(size);
    for (std::size_t n = 0; n < n1; ++n) {
      U[off_rho + n] = std::abs(rho_J);
      U[off_E + n] = std::abs(E_J);
      U[off_omega + n] = cfg_.model.rated.speed;
    }
    for (std::size_t k = 0; k < m1; ++k) {
      U[off_star_var(0) + k] = U[off_star_var(2) + k] = c;
      U[off_star_var(1) + k] = U[off_star_var(3) + k] = rho_J * c * c;
    }
    return U;
  }

  /// Declared operation count of one residual entry (D17 gamma_n): the pointwise kernel
  /// (about 150 flops, counted on pump_point including the curve evaluation at degree M
  /// of the homologous series, 4M per series) plus the projection sum over Mt+1 nodes.
  [[nodiscard]] std::size_t operation_count() const {
    return 150 + 8 * cfg_.model.head_curve.degree() + 2 * m1;
  }

private:
  static void resize(PumpEvaluation& ev, bool jac) {
    ev.residual.assign(size, 0.0);
    ev.port_flux.assign(6 * m1, 0.0);
    ev.ghost.assign(6 * n1, 0.0);
    for (auto* v : {&ev.head, &ev.torque, &ev.flow, &ev.mdot_suction, &ev.mdot_discharge, &ev.shaft_power})
      v->assign(m1, 0.0);
    if (!jac) return;
    ev.dres_dnode.assign(size * size, 0.0);
    ev.dflux_dnode.assign(6 * m1 * size, 0.0);
    ev.dghost_dnode.assign(6 * n1 * size, 0.0);
    for (std::size_t i = 0; i < 2; ++i) {
      ev.dres_dtrace[i].assign(size * trace_size, 0.0);
      ev.dflux_dtrace[i].assign(6 * m1 * trace_size, 0.0);
      ev.dghost_dtrace[i].assign(6 * n1 * trace_size, 0.0);
    }
  }

  /// Adds the chain rule of pointwise derivatives d (w.r.t. the 13 inputs at padded node k)
  /// into row `row` of the node block (ncols columns) and the two trace blocks.
  static void scatter_point(const std::array<real, kPointInputs>& d, std::size_t k,
                            const cheb::matrix<m1, n1>& V, std::vector<real>& dnode,
                            std::array<std::vector<real>, 2>& dtrace, std::size_t row,
                            std::size_t ncols, bool /*accumulate*/ = false) {
    for (std::size_t f = 0; f < 3; ++f)
      for (std::size_t n = 0; n < n1; ++n) dnode[row * ncols + f * n1 + n] += d[f] * V(k, n);
    for (std::size_t j = 0; j < 4; ++j) dnode[row * ncols + off_star_var(j) + k] += d[3 + j];
    for (std::size_t i = 0; i < 2; ++i)
      for (std::size_t var = 0; var < 3; ++var)
        for (std::size_t n = 0; n < n1; ++n)
          dtrace[i][row * trace_size + var * n1 + n] += d[7 + 3 * i + var] * V(k, n);
  }

  PumpNodeConfig cfg_;
};

}  // namespace stdg::pump
