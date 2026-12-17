#pragma once
// Pointwise port kernels of the single-phase junction (WP-JCT, issue #87; T6 Def 3.1, §3.4,
// Def 4.1, §6.4, §8.1, PLAN.md D18, D33).
//
// Orientation (T6 §1). Formulas are written in the OUTWARD coordinate of the port: u* > 0 is
// flow from the node into the pipe. A pipe trace in its own coordinate s has u_s; at a
// connection with outward_sign sigma (+1 at the pipe end, -1 at the pipe start,
// net/network.hpp) the outward velocity is u = -sigma u_s.
//
// Star state (T6 (3.1)): unknowns (u*, p*); the thermodynamic state is upwinded along the
// u-characteristic:
//   u* > 0  (node -> pipe):  rho^ = rho(p*, h = H_Ji - u*^2/2),  H* = H_Ji   (node state),
//   u* <= 0 (pipe -> node):  rho^ = rho(p*, s of the pipe trace),  H* = h(rho^, p*) + u*^2/2.
// Rows per port:
//   (C)  p* - p - rho c (u* - u)                            characteristic leaving the pipe
//   (M)  p_0(w*) - p_Ji - dp + K (A/A_ref)^2 rho^ u*|u*|/2  stagnation pressure, form loss
// with K = k_out, A_ref = area_ref_out for u* > 0 and k_in, area_ref_in otherwise (D33: each
// loss coefficient with its reference area; A_ref = 0 means the port area). dp is the
// pressure rise of the pump on its discharge port, else 0: the prescribed dp(t) of the `dp=`
// placeholder, or rho_J g H(mdot, rho_J, omega) of a pump model (jct::PumpWork, ADR 0068 §3)
// with mdot = n A rho^ u* the port's own outward mass flow (ADR 0031 §5), so that the head
// depends on the star state and is part of the local solve and of its derivatives.
//
// Elevation (T6 §3.4, ports at different elevations): with dphi = phi_i - phi_J (phi = |g| z),
// the node is seen at the port as p_Ji = p_J - rho_J dphi and H_Ji = h_J - dphi, and the
// energy carried into the node per unit mass is H* + dphi. Total energy (internal, kinetic
// and potential) is then conserved through the node, and a node at rest with uniform density
// balances hydrostatic pipes at any port elevation. The rule is T6's design rule; its entropy
// consistency for flow through a stratified node is open (T6 §11 item 7).
//
// Flux into the pipe (T6 Def 4.1(i)), in the pipe coordinate, u_s* = -sigma u*:
//   f(q*) = (A rho^ u_s*, A (rho^ u_s*^2 + p*), A rho^ u_s* H*).
// The node receives mass_in = sigma n f_0 and energy_in = sigma n (f_2 + dphi f_0), n the
// pipe multiplicity (issue #87): the pipe stands for n identical paths.
//
// Open end (D18 (i), T6 §6.4): a port of a reservoir with prescribed (p_R, h_R, rho_R) and
// the row (B) instead of (M):
//   u* > 0:  (M) with the reservoir as the node (inflow from a stagnation state, loss k_out);
//   u* <= 0: min(p* - p_R, rho^ c* (c* - |u*|)),  rho^, c* on the isentrope of the pipe trace,
// i.e. p* = max(p_R, p_sonic): the cap "the characteristic u - c no longer enters the pipe"
// is a complementarity between two characteristic relations, not a tuned switch. The second
// argument is scaled to a pressure by the characteristic impedance rho^ c* of the star state.
// Both branches give p* - p_R at u* = 0, so the row is continuous through flow reversal.
// Tie rule (ruling on #87, item 12): u* = 0 belongs to the branch u* <= 0 in every row, in the
// residual, the assembled Jacobian and the matrix-free product alike (branches frozen, T1 C10).

#include <array>
#include <concepts>
#include <type_traits>

#include "stdg/core.hpp"
#include "stdg/jct/pump_work.hpp"
#include "stdg/jct/scalar.hpp"
#include "stdg/jct/thermo.hpp"

namespace stdg::jct {

/// Form-loss data of one port (T6 Rem 3.8, §8.1; D33). area_ref_* = 0: the port area.
struct PortLoss {
  real k_in = 0;          ///< flow from the pipe into the node (u* <= 0)
  real k_out = 0;         ///< flow from the node into the pipe (u* > 0)
  real area_ref_in = 0;   ///< reference area of k_in
  real area_ref_out = 0;  ///< reference area of k_out
};

/// Borda-Carnot loss of a sudden expansion from area a_up into a_down > a_up (T6 Prop 2.3,
/// §8.1): K = (1 - a_up/a_down)^2 referred to the upstream dynamic head. To be put on the
/// outflow (downstream) port of a two-port node with area_ref = a_up.
[[nodiscard]] inline PortLoss borda_carnot_outflow(real a_up, real a_down) {
  expects(a_up > 0 && a_down > a_up, "borda_carnot_outflow: 0 < a_up < a_down");
  const real r = 1 - a_up / a_down;
  return {0.0, r * r, 0.0, a_up};
}

struct PortData {
  real area = 0;           ///< A_i: pipe area at the port (one path)
  int outward_sign = 1;    ///< sigma (net::Connection::outward_sign)
  PortLoss loss;
  real multiplicity = 1;   ///< n identical parallel paths
  real dphi = 0;           ///< phi_port - phi_node [m^2/s^2]
};

/// State of the node as seen by its ports: pressure, enthalpy and density (stagnation).
template <class T>
struct NodeSide {
  T p, h, rho;
};

template <class T>
struct PortPoint {
  T C, M;                     ///< rows (C) and (M) (open end: (B))
  std::array<T, 3> flux;      ///< f(q*) in the pipe coordinate
  T mass_in, energy_in;       ///< into the node (multiplicity included)
  T dM_dk_in, dM_dk_out;      ///< exact d(M)/dK of the two loss coefficients (D33)
  T rho_hat, H;               ///< upwinded density and total enthalpy of the star state
  T rise;                     ///< pressure rise of row (M): dp + rho_J g H of the pump model
  bool valid = true;          ///< D19 status: false if any state is inadmissible
};

namespace detail {
[[nodiscard]] inline real ratio2(const PortData& pd, real a_ref) {
  const real r = a_ref > 0 ? pd.area / a_ref : 1.0;
  return r * r;
}
}  // namespace detail

/// A port thermodynamics that hands on the states its maps compute (GenericThermo::trace,
/// static_ph, static_pk): port_point then solves each state once (ADR 0088 §2.2). A model without
/// them (the closed forms) is used through the plain maps.
template <class Th, class T>
concept StaticStateThermo = requires(const Th& th, const T& x, const typename Th::template Trace<T>& tr,
                                     const typename Th::template Static<T>& st) {
  { th.trace(x, x) } -> std::same_as<typename Th::template Trace<T>>;
  { th.isentrope(x, tr) } -> std::same_as<T>;
  { th.enthalpy(x, tr) } -> std::same_as<T>;
  { th.static_ph(x, x, 0.0) } -> std::same_as<typename Th::template Static<T>>;
  { th.static_pk(x, x, 0.0, 0.0) } -> std::same_as<typename Th::template Static<T>>;
  { th.enthalpy(st, x) } -> std::same_as<T>;
  { th.sound_speed2(st, x) } -> std::same_as<T>;
  { th.stagnation_pressure(st, x, x, x) } -> std::same_as<T>;
};

namespace detail {
struct NoStatic {};
template <class Th, class T, bool>
struct StaticOf {
  using type = NoStatic;
};
template <class Th, class T>
struct StaticOf<Th, T, true> {
  using type = typename Th::template Static<T>;
};
template <class Th, class T, bool>
struct TraceOf {
  using type = NoStatic;
};
template <class Th, class T>
struct TraceOf<Th, T, true> {
  using type = typename Th::template Trace<T>;
};
}  // namespace detail

/// Rows, flux and node inflow of one port at one padded tau-node. `J`: the node (or reservoir)
/// state; `us`, `ps`: star state; `q`: pipe trace (A rho, A rho u_s, A rho E); `dp`: pump
/// placeholder pressure rise on this port; `open_end`: row (B) of D18 (i) instead of (M);
/// `work`: the pump model of a discharge port (null elsewhere) at shaft speed `omega`.
template <class T, class Th>
[[nodiscard]] PortPoint<T> port_point(const Th& th, const PortData& pd, const NodeSide<T>& J, const T& us,
                                      const T& ps, const std::array<T, 3>& q, real dp = 0,
                                      bool open_end = false, const PumpWork* work = nullptr, real omega = 0) {
  PortPoint<T> r{};
  const real A = pd.area;
  const real sigma = static_cast<real>(pd.outward_sign);
  // Pipe trace.
  constexpr bool fast = StaticStateThermo<Th, T>;
  const T rho = q[0] / A;
  const T u_pipe = q[1] / q[0];
  const T rho_e = q[2] / A - 0.5 * rho * u_pipe * u_pipe;
  T p, c2;
  typename detail::StaticOf<Th, T, fast>::type st{};  // static state of the star (fast path)
  [[maybe_unused]] typename detail::TraceOf<Th, T, fast>::type tr{};
  if constexpr (fast) {
    tr = th.trace(rho, rho_e);  // one EOS point: p and c^2 of the trace
    p = tr.p;
    c2 = tr.c2;
  } else {
    p = th.pressure(rho, rho_e);
  }
  r.valid = val(q[0]) > 0 && finite_t(q[1]) && finite_t(q[2]) && th.admissible(rho, p) &&
            th.admissible(J.rho, J.p) && finite_t(us) && finite_t(ps) && th.pressure_admissible(ps);
  if (!r.valid) return r;
  const T u = -sigma * u_pipe;
  if constexpr (!fast) c2 = th.sound_speed2(rho, p);
  const T rc = sqrt_t(c2) * rho;
  r.C = ps - p - rc * (us - u);
  // Node at the port elevation.
  const T pJi = J.p - J.rho * pd.dphi;
  const T HJi = J.h - pd.dphi;
  T h;  // static enthalpy of the star state
  if (val(us) > 0) {
    h = HJi - 0.5 * us * us;
    if (!th.enthalpy_admissible(h)) {
      r.valid = false;
      return r;
    }
    if constexpr (fast) {
      st = th.static_ph(ps, h, val(J.rho));  // starts at the node density
      r.rho_hat = st.rho;
    } else {
      r.rho_hat = th.density_ph(ps, h);
    }
    r.H = HJi;
  } else {
    if constexpr (fast) {
      st = th.static_pk(ps, th.isentrope(rho, tr), val(rho), tr.e);  // starts at the trace state
      r.rho_hat = st.rho;
      h = th.enthalpy(st, ps);
    } else {
      r.rho_hat = th.density_pk(ps, th.isentrope(rho, p));
      h = th.enthalpy(r.rho_hat, ps);
    }
    r.H = h + 0.5 * us * us;
  }
  if (!th.admissible(r.rho_hat, ps)) {
    r.valid = false;
    return r;
  }
  const T head = 0.5 * r.rho_hat * signed_square(us);
  r.rise = T(dp);
  if (work != nullptr) {
    const T mdot = (pd.multiplicity * A) * r.rho_hat * us;  // outward mass flow of the port
    r.rise = r.rise + lift_work(work->pressure_rise(val(mdot), val(J.rho), omega), mdot, J.rho);
  }
  const real fin = detail::ratio2(pd, pd.loss.area_ref_in), fout = detail::ratio2(pd, pd.loss.area_ref_out);
  r.dM_dk_in = T(0.0);
  r.dM_dk_out = T(0.0);
  if (open_end && !(val(us) > 0)) {
    T c;
    if constexpr (fast) {
      c = sqrt_t(th.sound_speed2(st, ps));
    } else {
      c = sqrt_t(th.sound_speed2(r.rho_hat, ps));
    }
    // |u*| = -u* on this branch (u* <= 0; the tie u* = 0 belongs to it, ruling on #87 item 12).
    r.M = min_t(T(ps - J.p), T(r.rho_hat * c * (c + us)));
  } else {
    T p0;
    if constexpr (fast) {
      p0 = th.stagnation_pressure(st, ps, h, r.H);
    } else {
      p0 = th.stagnation_pressure(ps, h, r.H);
    }
    if (val(us) > 0) {
      r.M = p0 - pJi - r.rise + pd.loss.k_out * fout * head;
      r.dM_dk_out = fout * head;
    } else {
      r.M = p0 - pJi - r.rise + pd.loss.k_in * fin * head;
      r.dM_dk_in = fin * head;
    }
  }
  if (!finite_t(r.C) || !finite_t(r.M)) {  // an inverse map of the port thermodynamics failed (D19)
    r.valid = false;
    return r;
  }
  const T u_s = -sigma * us;
  const T m_s = A * r.rho_hat * u_s;
  r.flux = {m_s, m_s * u_s + A * ps, m_s * r.H};
  const real sn = sigma * pd.multiplicity;
  r.mass_in = sn * r.flux[0];
  r.energy_in = sn * (r.flux[2] + pd.dphi * r.flux[0]);
  if (!finite_t(r.rho_hat) || !finite_t(r.H) || !finite_t(r.flux[0]) || !finite_t(r.flux[1]) ||
      !finite_t(r.flux[2]) || !finite_t(r.energy_in))
    r.valid = false;  // a failed map of the port thermodynamics (D19)
  return r;
}

}  // namespace stdg::jct
