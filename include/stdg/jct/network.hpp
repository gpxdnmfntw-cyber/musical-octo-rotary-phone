#pragma once
// Network residual of single-phase quasi-1D Euler pipes coupled through junctions and volume
// nodes (WP-JCT, issue #87). Theory: T6 (Def 3.1, Prop 3.2-3.9, Def 4.1, Prop 4.2, §6.4,
// Def 6.7, Prop 7.1, §8.1, §8.4), T7 (BlockLine, Schur complement); decisions PLAN.md D15-D19,
// D24, D33. Design and verification: docs/jct.md.
//
// Template parameters (P1, issue #166; ADR 0068 §2, §4): the pipe law `Law` (dg::SystemLaw with
// the Euler port interface: m = 3, a[0] = A and a[1] = phi among its stationary fields; default
// dg::EulerLaw<E>, with sources dg::EulerSourceLaw) and the port thermodynamics `Th`
// (jct::PortThermo; default the closed forms of Thermo, an EOS without closed forms through
// GenericThermo). A law with more stationary fields gets them from PipeModel::fields; the sources
// enter the pipe slabs only (the node rows are unchanged). source_totals() and the integrated
// sources in residual_totals(), and the exact transient parameter columns parameter_derivative(),
// come from the volume terms of a slab of dg::SourceTermLaw per pipe.
//
// Unknowns of one slab, [ pipe 0 | pipe 1 | ... | node 0 | node 1 | ... ]:
//  * every pipe a dg::SystemSlab<Law, N> with open ends; an end at a junction node,
//    pump or open end is a *port* (SystemSlab::set_port), an end at a wall or massflow
//    boundary keeps the single-pipe BoundaryCondition of L1-B;
//  * every node with a state one contiguous group (the border of the network matrix):
//      volume (V > 0)    rho_J, E_J = rho_J e_J: degree-N series in tau (T6 Def 4.1(iii));
//                        `volume` statements, and `junction` statements with V= (T6
//                        decision 1: a node carries its physical volume),
//      pump              a volume node (T6 §8.4: a pump is a volume node, V= required; ADR
//                        0065, 0068 §3). With `curves=`, a pump model of stdg::pump through
//                        jct::PumpWork (NetworkOptions::pump_model): rho_J g H(Q) in row (M) of
//                        the discharge port, Q = mdot_d/rho_J from that port's star state, and
//                        the hydraulic power tau_hyd omega in the node energy balance; speed
//                        prescribed. With `dp=`, the test placeholder: dp(t) in row (M) of the
//                        discharge port, no work in the energy balance,
//      direct (V = 0)    rho_J, E_J: nodal values at the gt = Mt+1 padded tau-nodes, rows
//                        collocated there (T6 Def 4.1 with V = 0). Singular at zero
//                        throughput (Prop 3.7 (b)): only for a `junction` without V= when
//                        NetworkOptions::direct_junctions is set (verification at flow),
//    then per critical-flow junction of a volume node its flux g (degree-N series). An open
//    end (reservoir/outflow, D18 (i)) has no unknowns.
// Rows: the node balances and the critical-flow rows. Volume-node balances (T6 (3.3),
// Def 4.1(iii)):
//      L_tau Y - l^- Y_prev - (dt / 2V) Pi_N W_Mt [ sum_ports inflow + sum_cfj inflow ] = 0,
// with the hydraulic power tau_hyd omega of a pump model added to the energy inflow.
//
// Port star states (T6 Def 4.1(ii)) are condensed: at every padded tau-node the star state
// (u*, p*) of a port solves that port's rows (C) and (M) (open end: (B)), which involve only
// the port's own pipe trace and the node state at that tau-node, so it is a 2x2 Newton solve
// per port and tau-node (solve_star) and its derivatives follow from the implicit function
// theorem. The star state is the ghost of an L1-B boundary condition made implicit: KINSOL
// sees pipes, node states and critical-flow fluxes only. (With the star values as KINSOL
// unknowns, rows (C), (M) whose predictor residual vanishes sit at the D17 round-off floor
// while the pipe rows they drive carry the slab's change, and the line search backtracks on
// almost every Newton step; see docs/jct.md.)
//
// Conservation (T6 Prop 4.2): the port flux f(q*) is evaluated once per padded tau-node and
// used both by the pipe face (full flux difference) and by the node balance, so mass and
// energy of the network change by the boundary fluxes only, to round-off, at every state
// (residual_totals()). Momentum is not a junction invariant (Prop 2.1).
//
// Jacobian (T6 Prop 7.1): exact, assembled into a precond::NetworkMatrix: per pipe the line
// (element blocks of SystemSlab plus, at a port, the dependence of f(q*) on the pipe's own
// trace), attach_in = d R_end / d u_node (through f(q*)), attach_out = d R_node / d U_end
// (through the trace), the border block d R_node / d u_node. No pipe-pipe blocks. The node
// kernels are differentiated with euler::dual (branches frozen, T1 C10) and verified against
// complex steps (tests/jct); the condensation adds y_s ds/dx with ds/dx = -Js^{-1} R_x.
//
// Status (D19, #40): an inadmissible state at a port, node or reservoir, or a port without an
// admissible star state, throws dg::InadmissibleState; the stepper maps it to
// solver::CallbackStatus::inadmissible.
//
// Scaling (D17, ADR 0017): magnitude() gives U per unknown (pipes: SystemSlab; node: rho_J
// for the mass, rho_J c_J^2 for the energy E_J, rho_J c_J for g); with precond::SlabScaling (T from the assembled Jacobian, B from the
// predictor residual over the fields of residual_groups(), ADR 0054 / D64) and operation_count() the stepper of solve.hpp
// sets the KINSOL scales. KINSOL defaults (D16).

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "stdg/cheb/cheb.hpp"
#include "stdg/cheb/typed.hpp"
#include "stdg/core.hpp"
#include "stdg/dg/euler_boundary.hpp"
#include "stdg/dg/euler_law.hpp"
#include "stdg/dg/euler_source_law.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/dg/system_slab.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/jct/critical_flow.hpp"
#include "stdg/jct/port.hpp"
#include "stdg/jct/pump_work.hpp"
#include "stdg/jct/scalar.hpp"
#include "stdg/jct/thermo.hpp"
#include "stdg/net/network.hpp"
#include "stdg/precond/network.hpp"
#include "stdg/precond/slab_scaling.hpp"
#include "stdg/solver/scaling.hpp"

namespace stdg::jct {

enum class NodeModel { volume, direct, pump, open_end, boundary };

[[nodiscard]] inline const char* to_string(NodeModel m) {
  switch (m) {
    case NodeModel::volume: return "volume";
    case NodeModel::direct: return "direct";
    case NodeModel::pump: return "pump";
    case NodeModel::open_end: return "open_end";
    case NodeModel::boundary: return "boundary";
  }
  return "?";
}

/// A critical-flow junction from a volume node of the network to a reservoir (D18 (ii)).
struct CriticalFlowSpec {
  std::string node;                    ///< name of a `volume` node
  real area = 0, cd = 1;               ///< A_b, C_D
  std::shared_ptr<const ChebyshevSurface> gc;  ///< G_c(p_0, h_0)
  std::function<real(real)> p, rho;    ///< reservoir pressure and density of time
};

struct NetworkOptions {
  /// Density of the fluid at (p, T), for the temperatures of reservoir, outflow and massflow
  /// statements (the L1-A EOS has no temperature; L2 supplies it). Required only if the
  /// network has such boundaries.
  std::function<real(real p, real T)> density_from_temperature;
  /// Density of the inflow of a massflow statement at temperature T. A massflow boundary
  /// prescribes no pressure, so the density cannot come from density_from_temperature;
  /// required only if the network has massflow statements.
  std::function<real(real T)> massflow_density;
  /// Area jumps at element faces inside a pipe are rejected (T6 §2.3 rule: a flowing area
  /// change is a two-port node); true admits them for verification at rest only.
  bool allow_face_area_jumps = false;
  /// A `junction` statement needs V= and is a volume node (T6 decision 1, §8.4; #68 item 1).
  /// true admits a junction without V= as a direct junction (V = 0), which is singular at zero
  /// throughput (T6 Prop 3.7 (b)): for verification of the junction relations at flow only.
  bool direct_junctions = false;
  /// Path parameters of the local star solve (D24 §2; listed in docs/solver.md): Newton
  /// iterations and step halvings per port and tau-node. They cannot change which star state
  /// is accepted (the round-off test of solve_star decides); a solve that ends at a limit
  /// without passing it makes the port inadmissible (D19, recoverable), and the statistics
  /// count it.
  int star_max_iterations = 200;
  int star_max_halvings = 64;
  std::vector<CriticalFlowSpec> critical_flow;
  /// Pump model of a `pump` statement with `curves=<key>` (ADR 0068 §3): supplied by stdg::pump
  /// (pump::network_pump_model), which maps the key to the user's curves (D30, ADR 0031 §1).
  /// Required only if the network has such a pump; it must not return null.
  std::function<std::shared_ptr<const PumpWork>(const net::Node&)> pump_model;
};

/// Counters of the local star solves since the last reset (ruling on #87, item 1).
struct StarStatistics {
  long solves = 0;          ///< star solves (ports x padded tau-nodes x evaluations)
  long iterations = 0;      ///< Newton iterations over all solves
  long max_iterations = 0;  ///< largest count of one solve
  long at_limit = 0;        ///< solves that ended at star_max_iterations without passing the test
  long evaluations = 0;     ///< port kernel evaluations of the solves (start, accepted steps and rejected trials)
  long rejected = 0;        ///< trial points that did not lower the residual or were inadmissible
  long after_accept = 0;    ///< evaluations made after an iterate had passed the round-off test (0 since J1)
  long failed = 0;          ///< solves without an admissible star state (port inadmissible)
  long sign_changes = 0;    ///< ports whose slab-end u* changed sign at accept() (item 12)
  [[nodiscard]] real mean_iterations() const noexcept {
    return solves > 0 ? static_cast<real>(iterations) / static_cast<real>(solves) : 0.0;
  }
};


/// A pipe law of EulerNetwork: a dg::SystemLaw of quasi-1D Euler whose stationary fields start
/// with (A, phi), the fields the ports and the single-pipe boundary conditions read.
template <class L>
concept EulerPipeLaw = dg::SystemLaw<L> && L::m == 3 && L::n_aux >= 2;

/// The pipe model of a network with a law other than dg::EulerLaw: the law of each pipe (its
/// parameters, viscosity and wall slot) and the stationary fields beyond (A, phi), as degree-N
/// Chebyshev coefficients of element e (jct::source_fields builds them for EulerSourceLaw).
template <class Law, std::size_t N>
struct PipeModel {
  static constexpr std::size_t n_extra = Law::n_aux - 2;
  std::function<Law(std::size_t pipe)> law;
  std::function<std::array<cheb::typed::coeffs<N>, n_extra>(std::size_t pipe, std::size_t element)> fields;
};

/// A single-pipe boundary condition of the Euler fields (A, phi) used by a law with more fields.
template <std::size_t na>
class AuxSliceBoundary final : public dg::BoundaryCondition<3, na> {
public:
  explicit AuxSliceBoundary(const dg::BoundaryCondition<3, 2>& bc) : bc_(bc) {}
  dg::svec<3> ghost(const dg::BoundaryPoint& p, const dg::svec<3>& q, const dg::svec<na>& a) const override {
    return bc_.ghost(p, q, {a[0], a[1]});
  }
  dg::smat<3> ghost_jacobian(const dg::BoundaryPoint& p, const dg::svec<3>& q, const dg::svec<na>& a) const override {
    return bc_.ghost_jacobian(p, q, {a[0], a[1]});
  }

private:
  const dg::BoundaryCondition<3, 2>& bc_;
};

template <euler::Eos E, std::size_t N, EulerPipeLaw PipeLaw = dg::EulerLaw<E>, PortThermo Th = Thermo>
class EulerNetwork {
public:
  using Law = PipeLaw;
  using Thermodynamics = Th;
  using Slab = dg::SystemSlab<Law, N>;
  using Model = PipeModel<Law, N>;
  static constexpr std::size_t na = Law::n_aux;
  static constexpr std::size_t m = 3;
  static constexpr std::size_t n1 = N + 1;
  static constexpr std::size_t Mt = 2 * N + 1;
  static constexpr std::size_t gt = Slab::gt;
  static constexpr std::size_t nb = Slab::nb;
  static constexpr std::size_t ntr = m * n1;  ///< size of an end trace [c][b]
  using state = dg::svec<3>;
  using face_series = typename Slab::face_series;

  struct Port {
    std::size_t connection = 0, pipe = 0;
    int side = -1;             ///< -1: pipe start, +1: pipe end
    PortData data;
    std::size_t attachment = 0;
  };
  struct Cfj {
    CriticalFlowData data;
    std::shared_ptr<const ChebyshevSurface> gc;
    std::function<real(real)> p, rho;
    std::size_t off = 0;  ///< offset of g in the node unknowns
    real prev = 0;        ///< g at the end of the previous slab
  };
  struct NodeRec {
    NodeModel model = NodeModel::volume;
    std::size_t net_node = 0;
    std::string name;
    real volume = 0;
    real phi = 0;  ///< |g| z of the node
    std::vector<Port> ports;
    std::vector<Cfj> cfj;
    std::size_t size = 0, offset = 0, index = 0;  ///< unknowns, global offset, NetworkMatrix node
    std::size_t s1 = 0;                           ///< n1 (volume, pump) or gt (direct)
    std::array<real, 2> prev{};                   ///< rho_J, E_J at the end of the previous slab
    std::function<real(real)> p_res, rho_res;     ///< open end: reservoir data
    std::function<real(real)> dp;                 ///< pump placeholder
    std::shared_ptr<const PumpWork> work;         ///< pump model (`curves=`), else null
    std::vector<std::array<real, 2>> star_prev;   ///< per port (u*, p*) at the slab end
  };

  /// dg::EulerLaw pipes and the closed-form port thermodynamics of the EOS.
  EulerNetwork(const net::Network& net, E eos, NetworkOptions opt = {})
    requires(std::same_as<Law, dg::EulerLaw<E>> && std::same_as<Th, Thermo>)
      : net_(net), eos_(std::move(eos)), th_(thermo_of(eos_)), opt_(std::move(opt)) {
    model_.law = [this](std::size_t) { return Law{eos_}; };
    build();
  }
  /// Any pipe law and port thermodynamics: `model` gives the law of each pipe and its stationary
  /// fields beyond (A, phi) (not needed for dg::EulerLaw).
  EulerNetwork(const net::Network& net, E eos, Th thermo, Model model, NetworkOptions opt = {})
      : net_(net), eos_(std::move(eos)), th_(std::move(thermo)), opt_(std::move(opt)), model_(std::move(model)) {
    if (!model_.law) {
      if constexpr (std::same_as<Law, dg::EulerLaw<E>>) {
        model_.law = [this](std::size_t) { return Law{eos_}; };
      } else {
        throw contract_violation("EulerNetwork: PipeModel::law is required for this pipe law");
      }
    }
    if constexpr (na > 2) expects(static_cast<bool>(model_.fields), "EulerNetwork: PipeModel::fields is required");
    build();
  }
  EulerNetwork(const EulerNetwork&) = delete;
  EulerNetwork& operator=(const EulerNetwork&) = delete;

  // ------------------------------------------------------------------ access
  [[nodiscard]] const net::Network& network() const noexcept { return net_; }
  [[nodiscard]] const Th& thermo() const noexcept { return th_; }
  [[nodiscard]] const E& eos() const noexcept { return eos_; }
  [[nodiscard]] std::size_t num_pipes() const noexcept { return slabs_.size(); }
  [[nodiscard]] Slab& pipe(std::size_t p) { return *slabs_.at(p); }
  [[nodiscard]] const Slab& pipe(std::size_t p) const { return *slabs_.at(p); }
  [[nodiscard]] real multiplicity(std::size_t p) const { return mult_.at(p); }
  [[nodiscard]] const std::vector<NodeRec>& nodes() const noexcept { return nodes_; }
  [[nodiscard]] const NodeRec& node(std::size_t j) const { return nodes_.at(j); }
  [[nodiscard]] std::size_t node_index(const std::string& name) const {
    for (std::size_t j = 0; j < nodes_.size(); ++j)
      if (nodes_[j].name == name) return j;
    throw contract_violation("EulerNetwork: no node '" + name + "'");
  }
  [[nodiscard]] std::size_t size() const noexcept { return total_; }
  [[nodiscard]] std::size_t pipe_offset(std::size_t p) const { return pipe_off_.at(p); }
  [[nodiscard]] std::span<const real> of_pipe(std::span<const real> U, std::size_t p) const {
    return U.subspan(pipe_off_[p], static_cast<std::size_t>(slabs_[p]->size()));
  }
  [[nodiscard]] std::span<const real> of_node(std::span<const real> U, std::size_t j) const {
    return U.subspan(nodes_[j].offset, nodes_[j].size);
  }
  [[nodiscard]] const precond::NetworkStructure& structure() const noexcept { return structure_; }
  /// D17 residual fields (ADR 0054, D64): field c of the law over the rows of component c of
  /// every pipe (precond::network_residual_groups); the mass and energy balances of every node
  /// join the law's mass and energy fields, and the critical-flow rows the momentum field.
  /// Other border rows (globals) stay fields of their own.
  [[nodiscard]] std::vector<index_t> residual_groups(const precond::NetworkMatrix& J) const {
    auto g = precond::network_residual_groups(J, static_cast<index_t>(m));
    for (const auto& nd : nodes_) {
      if (nd.size == 0) continue;
      for (std::size_t r = 0; r < nd.size; ++r) {
        const index_t k = r < nd.s1 ? 0 : r < 2 * nd.s1 ? static_cast<index_t>(m) - 1 : 1;
        g[nd.offset + r] = k;
      }
    }
    return g;
  }
  /// A node whose state is a degree-N series with a balance over its volume: `volume`, a
  /// `junction` with V=, and the pump placeholder (T6 §8.4).
  [[nodiscard]] static bool is_volume(const NodeRec& nd) noexcept {
    return nd.model == NodeModel::volume || nd.model == NodeModel::pump;
  }
  [[nodiscard]] real time() const noexcept { return t_; }
  [[nodiscard]] real dt() const noexcept { return dt_; }
  void set_dt(real dt) {
    expects(dt > 0, "EulerNetwork::set_dt: dt > 0");
    dt_ = dt;
    for (auto& s : slabs_) s->set_dt(dt);
  }

  // ------------------------------------------------------------------ state
  /// Initial state: pipes by interpolation of q(pipe, s, a) (a = (A, phi) at s); nodes with
  /// state (volume, direct, pump) from (rho_J, p_J) = node_state(node); the start values of
  /// the star solves from the pipe trace at each port (u* = outward pipe velocity, p* = pipe
  /// pressure).
  void set_initial(const std::function<state(std::size_t, real, const dg::svec<2>&)>& q0,
                   const std::function<std::array<real, 2>(std::size_t)>& node_state, real t0 = 0) {
    for (std::size_t p = 0; p < slabs_.size(); ++p)
      slabs_[p]->set_initial_interpolate(
          [&, p](index_t, real s, const dg::svec<na>& a) { return q0(p, s, dg::svec<2>{a[0], a[1]}); }, t0);
    for (std::size_t j = 0; j < nodes_.size(); ++j) {
      auto& nd = nodes_[j];
      if (nd.model == NodeModel::volume || nd.model == NodeModel::direct || nd.model == NodeModel::pump) {
        const auto rp = node_state(j);
        nd.prev = {rp[0], th_.rho_e(rp[0], rp[1])};
      }
      for (std::size_t i = 0; i < nd.ports.size(); ++i) {
        const auto& pt = nd.ports[i];
        const state q = slabs_[pt.pipe]->value(pt.side < 0 ? 0 : slabs_[pt.pipe]->elements() - 1,
                                               static_cast<real>(pt.side));
        const real A = pt.data.area;
        const real rho = q[0] / A, us = q[1] / q[0];
        const real p = th_.pressure(rho, q[2] / A - 0.5 * rho * us * us);
        nd.star_prev[i] = {-static_cast<real>(pt.data.outward_sign) * us, p};
      }
      for (auto& c : nd.cfj) c.prev = 0;
    }
    t_ = t0;
  }
  /// The start value of a port's star solve and the critical-flow flux of the previous slab
  /// end can be set explicitly (e.g. from a converged state of another network).
  void set_star(std::size_t node, std::size_t port, real u, real p) { nodes_.at(node).star_prev.at(port) = {u, p}; }
  /// The start value of a port's star solve: the star state (u*, p*) at the previous slab end
  /// (set_initial: from the pipe trace). It is part of the network state, not recomputed from
  /// the traces, so a restart snapshot must write it (with set_star to restore) for the run to
  /// be reproduced bit for bit (D53; ruling on #87, item 1).
  [[nodiscard]] std::array<real, 2> star(std::size_t node, std::size_t port) const {
    return nodes_.at(node).star_prev.at(port);
  }
  /// Star-solve counters since the last reset (largest and mean iteration counts, solves at
  /// the iteration limit, failed solves, sign changes of u* at accept()).
  [[nodiscard]] const StarStatistics& star_statistics() const noexcept { return stats_; }
  void reset_star_statistics() noexcept { stats_ = {}; }
  void set_critical_flow(std::size_t node, std::size_t k, real g) { nodes_.at(node).cfj.at(k).prev = g; }
  void set_node_state(std::size_t node, real rho, real p) {
    nodes_.at(node).prev = {rho, th_.rho_e(rho, p)};
  }

  /// The canonical predictor (D17): slab-start state held constant in time.
  void initial_guess(std::span<real> U) const {
    expects(U.size() == total_, "EulerNetwork::initial_guess: size");
    std::fill(U.begin(), U.end(), 0.0);
    for (std::size_t p = 0; p < slabs_.size(); ++p)
      slabs_[p]->initial_guess(U.subspan(pipe_off_[p], static_cast<std::size_t>(slabs_[p]->size())));
    for (const auto& nd : nodes_) {
      if (nd.size == 0) continue;
      auto u = U.subspan(nd.offset, nd.size);
      if (is_volume(nd)) {
        u[0] = nd.prev[0];
        u[n1] = nd.prev[1];
      } else if (nd.model != NodeModel::open_end) {
        for (std::size_t k = 0; k < gt; ++k) {
          u[k] = nd.prev[0];
          u[gt + k] = nd.prev[1];
        }
      }
      for (const auto& c : nd.cfj) u[c.off] = c.prev;
    }
  }

  /// Accept a converged slab: states at tau = +1, t += dt. Throws dg::InadmissibleState for an
  /// inadmissible U; then nothing is written.
  void accept(std::span<const real> U) {
    expects(U.size() == total_, "EulerNetwork::accept: size");
    write_start(U, true);
    t_ += dt_;
  }

  /// Slab start from U (D83, ADR 0083): writes exactly what accept(U) writes (pipe slab starts
  /// u(., tau = +1), node states, per-port star start values (u*, p*) at tau = +1) and nothing
  /// else: time(), dt(), the per-pipe slab clocks, star_statistics() and the counters of the
  /// port thermodynamics (stats()/restore_stats(), e.g. GenericThermo) are unchanged. Throws
  /// dg::InadmissibleState for the same U as accept(U); then nothing is written.
  void set_slab_start(std::span<const real> U) {
    expects(U.size() == total_, "EulerNetwork::set_slab_start: size");
    const StarStatistics keep = stats_;
    // The counters of the port thermodynamics, if it keeps any (GenericThermo::stats()).
    constexpr bool counted = requires(const Th& t) { t.restore_stats(t.stats()); };
    auto keep_th = [&] {
      if constexpr (counted) {
        return th_.stats();
      } else {
        return 0;
      }
    }();
    auto restore = [&] {
      stats_ = keep;
      if constexpr (counted) th_.restore_stats(keep_th);
    };
    try {
      write_start(U, false);
    } catch (...) {
      restore();
      throw;
    }
    restore();
  }

  /// Loss coefficients of the port of a connection (D33, D83): the K that loss_derivative()
  /// differentiates (k_in: pipe into node, k_out: node into pipe). The reference areas are
  /// unchanged. Contract violation if the connection has no port, or k < 0 or not finite.
  void set_port_loss(std::size_t connection, real k_in, real k_out) {
    expects(std::isfinite(k_in) && std::isfinite(k_out) && k_in >= 0 && k_out >= 0,
            "EulerNetwork::set_port_loss: K >= 0, finite");
    Port& pt = port_of(connection);
    pt.data.loss.k_in = k_in;
    pt.data.loss.k_out = k_out;
  }
  [[nodiscard]] std::array<real, 2> port_loss(std::size_t connection) const {
    for (const auto& nd : nodes_)
      for (const auto& pt : nd.ports)
        if (pt.connection == connection) return {pt.data.loss.k_in, pt.data.loss.k_out};
    throw contract_violation("EulerNetwork: connection " + std::to_string(connection) + " has no port");
  }

  // ------------------------------------------------------------------ residual
  /// R <- F(U). Throws dg::InadmissibleState for an inadmissible state (D19).
  void residual(std::span<const real> U, std::span<real> R) {
    expects(U.size() == total_ && R.size() == total_, "EulerNetwork::residual: sizes");
    Local loc;
    for (const auto& nd : nodes_) {
      if (nd.ports.empty() && nd.size == 0) continue;
      eval_node(nd, U, loc, false);
      std::copy_n(loc.v.begin(), nd.size, R.begin() + static_cast<std::ptrdiff_t>(nd.offset));
      set_port_fluxes(nd, loc);
    }
    for (std::size_t p = 0; p < slabs_.size(); ++p)
      slabs_[p]->residual(of_pipe(U, p), R.subspan(pipe_off_[p], static_cast<std::size_t>(slabs_[p]->size())));
  }

  /// Exact Jacobian at U into J (structure()). Throws dg::InadmissibleState.
  void jacobian(std::span<const real> U, precond::NetworkMatrix& J) {
    expects(U.size() == total_ && static_cast<std::size_t>(J.size()) == total_, "EulerNetwork::jacobian: sizes");
    J.set_zero();
    std::vector<real> blk(nb * nb);
    for (std::size_t p = 0; p < slabs_.size(); ++p) {
      const Slab& s = *slabs_[p];
      const auto Up = of_pipe(U, p);
      auto& L = J.pipe(static_cast<index_t>(p));
      const index_t K = s.elements();
      for (index_t e = 0; e < K; ++e) {
        s.element_jacobian(Up, e, L.diag(e));
        if (e > 0) {
          s.element_coupling(Up, e, -1, blk);
          set_dense(L.lower(e), blk);
        }
        if (e + 1 < K) {
          s.element_coupling(Up, e, +1, blk);
          set_dense(L.upper(e), blk);
        }
      }
    }
    Local loc;
    auto border = J.border();
    const auto nbor = static_cast<std::size_t>(J.border_size());
    const auto node0 = structure_.nodes.empty() ? std::size_t{0} : static_cast<std::size_t>(J.node_offset(0));
    for (const auto& nd : nodes_) {
      if (nd.ports.empty() && nd.size == 0) continue;
      eval_node(nd, U, loc, true);
      const std::size_t nr = loc.rows, nc = loc.cols;
      // Border: d R_node / d u_node.
      const std::size_t bo =
          nd.size > 0 ? static_cast<std::size_t>(J.node_offset(static_cast<index_t>(nd.index))) - node0 : 0;
      for (std::size_t r = 0; r < nd.size; ++r)
        for (std::size_t c = 0; c < nd.size; ++c) border[(bo + r) * nbor + bo + c] = loc.J[r * nc + c];
      for (std::size_t i = 0; i < nd.ports.size(); ++i) {
        const Port& pt = nd.ports[i];
        const Slab& s = *slabs_[pt.pipe];
        const std::size_t frow = nd.size + i * m * gt;  // flux rows of this port
        const std::size_t tcol = nd.size + i * ntr;     // trace columns of this port
        // Self coupling through f(q*): diag(end) += Pc dF/dtr Ttr.
        auto& L = J.pipe(static_cast<index_t>(pt.pipe));
        const index_t eend = pt.side < 0 ? 0 : s.elements() - 1;
        auto D = L.diag(eend);
        const bool attached = nd.size > 0;  // an open end has no node unknowns: no attachment
        const auto ain = attached ? J.attach_in(static_cast<index_t>(pt.attachment)) : std::span<real>{};
        const auto aout = attached ? J.attach_out(static_cast<index_t>(pt.attachment)) : std::span<real>{};
        for (std::size_t c = 0; c < m; ++c)
          for (std::size_t b = 0; b < n1; ++b)
            for (std::size_t a = 0; a < n1; ++a) {
              const std::size_t row = c * n1 * n1 + b * n1 + a;
              // PF[k] = port_flux_coupling(a, b, k)
              std::array<real, gt> pf{};
              for (std::size_t k = 0; k < gt; ++k) pf[k] = s.port_flux_coupling(pt.side, a, b, k);
              // d/dtrace: sum_k pf[k] dF[(c,k)][trace col]
              for (std::size_t c2 = 0; c2 < m; ++c2)
                for (std::size_t b2 = 0; b2 < n1; ++b2) {
                  real v = 0;
                  for (std::size_t k = 0; k < gt; ++k) v += pf[k] * loc.J[(frow + c * gt + k) * nc + tcol + c2 * n1 + b2];
                  if (v == 0) continue;
                  for (std::size_t a2 = 0; a2 < n1; ++a2)
                    D[row * nb + c2 * n1 * n1 + b2 * n1 + a2] += v * side_pow(pt.side, a2);
                }
              // attach_in: d R_end / d u_node.
              for (std::size_t j = 0; j < nd.size; ++j) {
                real v = 0;
                for (std::size_t k = 0; k < gt; ++k) v += pf[k] * loc.J[(frow + c * gt + k) * nc + j];
                ain[row * nd.size + j] = v;
              }
            }
        // attach_out: d R_node / d U_end = d R_node / d trace * d trace / d U.
        for (std::size_t r = 0; r < nd.size; ++r)
          for (std::size_t c2 = 0; c2 < m; ++c2)
            for (std::size_t b2 = 0; b2 < n1; ++b2) {
              const real v = loc.J[r * nc + tcol + c2 * n1 + b2];
              if (v == 0) continue;
              for (std::size_t a2 = 0; a2 < n1; ++a2) aout[r * nb + c2 * n1 * n1 + b2 * n1 + a2] = v * side_pow(pt.side, a2);
            }
        (void)nr;
      }
    }
  }

  /// d R / d K of the loss coefficients of one connection (D33): two columns of size(), for
  /// k_in and k_out. K enters row (M) of its port; through the condensed star state it
  /// reaches the port flux, hence the end element of the pipe and the node balances.
  /// Calibration unknowns use them.
  void loss_derivative(std::span<const real> U, std::size_t connection, std::span<real> d_kin,
                       std::span<real> d_kout) {
    expects(d_kin.size() == total_ && d_kout.size() == total_, "EulerNetwork::loss_derivative: sizes");
    std::fill(d_kin.begin(), d_kin.end(), 0.0);
    std::fill(d_kout.begin(), d_kout.end(), 0.0);
    const std::array<std::span<real>, 2> out{d_kin, d_kout};
    for (const auto& nd : nodes_)
      for (std::size_t i = 0; i < nd.ports.size(); ++i) {
        if (nd.ports[i].connection != connection) continue;
        Local loc;
        eval_node(nd, U, loc, true, i);
        const std::size_t nc = loc.cols, P = nd.ports.size();
        const Port& pt = nd.ports[i];
        const Slab& s = *slabs_[pt.pipe];
        const std::size_t frow = nd.size + i * m * gt;
        const std::size_t eend = static_cast<std::size_t>(pt.side < 0 ? 0 : s.elements() - 1);
        for (std::size_t q = 0; q < 2; ++q) {
          const std::size_t kc = nd.size + P * ntr + q;
          for (std::size_t r = 0; r < nd.size; ++r) out[q][nd.offset + r] = loc.J[r * nc + kc];
          for (std::size_t c = 0; c < m; ++c)
            for (std::size_t b = 0; b < n1; ++b)
              for (std::size_t a = 0; a < n1; ++a) {
                real v = 0;
                for (std::size_t k = 0; k < gt; ++k)
                  v += s.port_flux_coupling(pt.side, a, b, k) * loc.J[(frow + c * gt + k) * nc + kc];
                out[q][pipe_off_[pt.pipe] + eend * nb + c * n1 * n1 + b * n1 + a] = v;
              }
        }
      }
  }

  /// Mass and energy that the pipe sources add over the slab at U, as discretized:
  /// sum_pipes n sum_e (dt/2)(ds_e/2) int int I_M S (= -(dt/2) int int V_src with V_src the volume
  /// term of the source alone; Pi_N keeps the integral). Zero for a law without sources. With a
  /// heat source this is the energy that residual_totals() adds to the boundary fluxes. Not
  /// thread-safe on one network (it sets the mutable source selection).
  [[nodiscard]] std::array<real, 2> source_totals(std::span<const real> U) const {
    std::array<real, 2> t{};
    if constexpr (Law::has_source) {
      constexpr auto w = cheb::integral_weights<n1>();
      const int keep = select_;
      select_ = -1;
      std::vector<real> V(nb);
      for (std::size_t p = 0; p < slabs_.size(); ++p) {
        const auto Up = of_pipe(U, p);
        const auto& S = *src_[p];
        for (index_t e = 0; e < S.elements(); ++e) {
          S.volume_term(e, Up.subspan(static_cast<std::size_t>(e) * nb, nb), V);
          for (const std::size_t c : {std::size_t{0}, std::size_t{2}}) {
            real v = 0;
            for (std::size_t b = 0; b < n1; b += 2)
              for (std::size_t a = 0; a < n1; a += 2) v += w[a] * w[b] * V[c * n1 * n1 + b * n1 + a];
            t[c == 0 ? 0 : 1] -= 0.5 * dt_ * mult_[p] * v;
          }
        }
      }
      select_ = keep;
    }
    (void)U;
    return t;
  }

  /// d R / d theta_k of a class C parameter of the pipe laws (dg::EulerSourceLaw::Parameters), at
  /// U: in the pipe rows (dt/ds_e) V_e of dS/dtheta_k alone (exact: the slab residual depends on
  /// theta only through its source), zero in the node rows. Port loss coefficients: see
  /// loss_derivative(). Not thread-safe on one network (it sets the mutable source selection).
  void parameter_derivative(std::span<const real> U, int k, std::span<real> col) const {
    expects(U.size() == total_ && col.size() == total_, "EulerNetwork::parameter_derivative: sizes");
    expects(k >= 0, "EulerNetwork::parameter_derivative: parameter index >= 0");
    std::fill(col.begin(), col.end(), 0.0);
    if constexpr (Law::has_source) {
      const int keep = select_;
      select_ = k;
      std::vector<real> V(nb);
      for (std::size_t p = 0; p < slabs_.size(); ++p) {
        if constexpr (requires(const Law& l) { l.uses_parameter(0); })
          if (!slabs_[p]->law().uses_parameter(k)) continue;
        const auto Up = of_pipe(U, p);
        const auto& S = *src_[p];
        for (index_t e = 0; e < S.elements(); ++e) {
          const auto off = pipe_off_[p] + static_cast<std::size_t>(e) * nb;
          S.volume_term(e, Up.subspan(static_cast<std::size_t>(e) * nb, nb), V);
          const real nu = dt_ / S.ds(e);
          for (std::size_t i = 0; i < nb; ++i) col[off + i] = nu * V[i];
        }
      }
      select_ = keep;
    }
  }

  // ------------------------------------------------------------------ D17 hooks
  /// U <- magnitude of every unknown at the slab start (PLAN.md D17).
  void magnitude(std::span<real> Umag) const {
    expects(Umag.size() == total_, "EulerNetwork::magnitude: size");
    for (std::size_t p = 0; p < slabs_.size(); ++p) {
      const std::vector<index_t> off{0, slabs_[p]->size()};
      const std::vector<real> dummy(static_cast<std::size_t>(slabs_[p]->size()));
      const dg::SlabState st(dummy, off);
      slabs_[p]->magnitude(st, 0, Umag.subspan(pipe_off_[p], dummy.size()));
    }
    for (const auto& nd : nodes_) {
      if (nd.size == 0) continue;  // open ends have no unknowns
      auto u = Umag.subspan(nd.offset, nd.size);
      // ADR 0017: U = rho (1, c, c^2) for mass, momentum and energy. The energy scale is rho
      // c^2, not |rho e|: e has an EOS-dependent zero (q of the stiffened gas, the IF97 zero),
      // so |rho e| is arbitrary and can vanish.
      const real rho = nd.prev[0], rhoE = nd.prev[1];
      const real p = th_.pressure(rho, rhoE);
      const real c2 = th_.sound_speed2(rho, p);
      const real c = c2 > 0 ? std::sqrt(c2) : 0.0;
      for (std::size_t k = 0; k < nd.s1; ++k) {
        u[k] = std::abs(rho);
        u[nd.s1 + k] = std::abs(rho) * c2;
      }
      for (const auto& cf : nd.cfj)
        for (std::size_t n = 0; n < n1; ++n) u[cf.off + n] = std::abs(rho) * c;
    }
  }
  /// Declared operation count of one residual entry (D17 gamma_n): the larger of the pipe
  /// slab's count and the node rows' (port kernel, about 120 operations including the closed-
  /// form stagnation pressure with one pow, plus the evaluation of the node and trace series at
  /// a tau-node, 2(N+1) each, and the projection over gt tau-nodes). An a priori count.
  [[nodiscard]] static constexpr long operation_count() noexcept {
    long port = 120;
    if constexpr (requires { Th::node_operation_count; }) port = Th::node_operation_count;
    const long node = port + 4 * static_cast<long>(n1) + 2 * static_cast<long>(gt);
    return std::max(Slab::slab_operation_count, node);
  }

  // ------------------------------------------------------------------ diagnostics
  /// Mass and energy of the network at the previous slab end: sum_pipes n int q ds + sum_volume
  /// V Y_J (index 0 mass, 1 energy; the potential energy is not included).
  [[nodiscard]] std::array<real, 2> totals() const {
    std::array<real, 2> t{};
    for (std::size_t p = 0; p < slabs_.size(); ++p) {
      const state s = slabs_[p]->totals();
      t[0] += mult_[p] * s[0];
      t[1] += mult_[p] * s[2];
    }
    for (const auto& nd : nodes_)
      if (is_volume(nd)) {
        t[0] += nd.volume * nd.prev[0];
        t[1] += nd.volume * nd.prev[1];
      }
    return t;
  }
  /// The change of totals() that accept(U) makes, computed from the residual R = F(U)
  /// (T6 Prop 4.2): sum_pipes n (ds/2) int int R + sum_volume V int R_node
  /// - (dt/2) sum_direct int_CC R_node + the boundary outflows (open ends, critical-flow
  /// junctions, wall and massflow ends) + the work of pump models (energy) + the integrated
  /// pipe sources (source_totals()). For every U, to round-off, without gravity for the energy
  /// (with gravity the pipe energy is not
  /// conserved, docs/dg-systems.md §1).
  [[nodiscard]] std::array<real, 2> residual_totals(std::span<const real> U, std::span<const real> R) {
    std::array<real, 2> t = source_totals(U);
    for (std::size_t p = 0; p < slabs_.size(); ++p) {
      const state s = slabs_[p]->residual_totals(R.subspan(pipe_off_[p], static_cast<std::size_t>(slabs_[p]->size())));
      t[0] += mult_[p] * s[0];
      t[1] += mult_[p] * s[2];
    }
    constexpr auto w = cheb::integral_weights<n1>();
    const auto& wcc = cc_weights();
    Local loc;
    for (const auto& nd : nodes_) {
      if (nd.ports.empty() && nd.size == 0) continue;
      const auto r = R.subspan(nd.offset, nd.size);
      if (is_volume(nd)) {
        for (std::size_t n = 0; n < n1; ++n) {
          t[0] += nd.volume * w[n] * r[n];
          t[1] += nd.volume * w[n] * r[n1 + n];
        }
      } else if (nd.model != NodeModel::open_end) {
        for (std::size_t k = 0; k < gt; ++k) {
          t[0] -= 0.5 * dt_ * wcc[k] * r[k];
          t[1] -= 0.5 * dt_ * wcc[k] * r[gt + k];
        }
      }
      // Boundary outflows: open ends and critical-flow junctions; the work of a pump model.
      if (nd.model == NodeModel::open_end || !nd.cfj.empty() || nd.work) {
        eval_node(nd, U, loc, false);
        for (std::size_t k = 0; k < gt; ++k) {
          t[0] -= 0.5 * dt_ * wcc[k] * loc.boundary_out[k][0];
          t[1] -= 0.5 * dt_ * wcc[k] * (loc.boundary_out[k][1] - loc.work[k]);
        }
      }
    }
    // Wall and massflow ends: their end flux.
    for (std::size_t p = 0; p < slabs_.size(); ++p)
      for (const int side : {-1, 1})
        if (!slabs_[p]->is_port(side)) {
          const auto ef = slabs_[p]->end_flux_integrals(of_pipe(U, p));
          const state& f = side < 0 ? ef.first : ef.second;
          const real sg = side < 0 ? 1.0 : -1.0;  // the flux f along +s enters at the start
          t[0] += 0.5 * dt_ * mult_[p] * sg * f[0];
          t[1] += 0.5 * dt_ * mult_[p] * sg * f[2];
        }
    return t;
  }

  /// Star state, node inflow and the residuals of the condensed rows (C), (M) of every port
  /// at tau-node k (diagnostics).
  struct PortReport {
    real u = 0, p = 0, rho = 0, mass_in = 0, energy_in = 0, row_C = 0, row_M = 0;
    real work = 0;  ///< pump power into the node at this tau-node (reported on the discharge port)
    real bound = 0;  ///< round-off bound of |row_C| + |row_M| accepted by the star solve (solve_star)
  };
  [[nodiscard]] std::vector<PortReport> port_report(std::span<const real> U, std::size_t node, std::size_t k) {
    const auto& nd = nodes_.at(node);
    if (nd.ports.empty()) return {};
    Local loc;
    eval_node(nd, U, loc, false);
    std::vector<PortReport> r(nd.ports.size());
    for (std::size_t i = 0; i < nd.ports.size(); ++i) {
      r[i].u = loc.star[i][k][0];
      r[i].p = loc.star[i][k][1];
      r[i].rho = loc.rho_hat[i][k];
      r[i].bound = loc.bound[i][k];
      r[i].mass_in = loc.port_in[i][k][0];
      r[i].energy_in = loc.port_in[i][k][1];
      r[i].row_C = loc.cm[i][k][0];
      r[i].row_M = loc.cm[i][k][1];
    }
    if (nd.work && nd.ports.size() == 2) r[1].work = loc.work[k];
    return r;
  }

  /// Clenshaw-Curtis weights of the gt padded tau-nodes (int_{-1}^{1} of the interpolant).
  static const std::array<real, gt>& cc_weights() {
    static const std::array<real, gt> w = [] {
      std::array<real, gt> r{};
      const auto& W = cheb::values_to_coeffs_matrix<Mt>();
      constexpr auto I = cheb::integral_weights<gt>();
      for (std::size_t k = 0; k < gt; ++k)
        for (std::size_t n = 0; n < gt; ++n) r[k] += W(n, k) * I[n];
      return r;
    }();
    return w;
  }

private:
  /// Local evaluation of one node: rows = node rows then the port fluxes [port][c][k];
  /// columns = node unknowns then the port traces [port][c][b] (then k_in, k_out of one port
  /// for loss_derivative).
  struct Local {
    std::size_t rows = 0, cols = 0;
    std::vector<real> v, J;
    std::vector<std::vector<std::array<real, 2>>> star;  ///< per port and k: (u*, p*)
    std::vector<std::vector<std::array<real, 2>>> cm;    ///< per port and k: rows (C), (M) at the star state
    std::vector<std::vector<real>> rho_hat;
    std::vector<std::vector<real>> bound;  ///< per port and k: the round-off bound of the star rows (solve_star)
    std::vector<std::vector<std::array<real, 2>>> port_in;  ///< per port and k: mass, energy into the node
    std::vector<std::array<real, 2>> boundary_out;         ///< per k: mass, energy leaving the network
    std::vector<real> work;                                ///< per k: pump power into the node
  };

  static real side_pow(int side, std::size_t a) noexcept { return (side < 0 && a % 2 == 1) ? -1.0 : 1.0; }
  static real end_value(std::span<const real> c) noexcept {
    real s = 0;
    for (const real x : c) s += x;
    return s;
  }
  static void set_dense(precond::LowRank& L, std::span<const real> blk) {
    // Coupling blocks stored with rank b: left = the block, right = identity.
    auto l = L.left();
    auto r = L.right();
    std::copy(blk.begin(), blk.end(), l.begin());
    std::fill(r.begin(), r.end(), 0.0);
    for (std::size_t i = 0; i < nb; ++i) r[i * nb + i] = 1;
  }
  [[nodiscard]] std::array<real, gt> node_times() const {
    std::array<real, gt> t{};
    const auto& x = cheb::cgl_nodes<Mt>();
    for (std::size_t k = 0; k < gt; ++k) t[k] = t_ + 0.5 * dt_ * (1 + x[k]);
    return t;
  }

  void set_port_fluxes(const NodeRec& nd, const Local& loc) {
    for (std::size_t i = 0; i < nd.ports.size(); ++i) {
      std::array<real, m * gt> F{};
      std::copy_n(loc.v.begin() + static_cast<std::ptrdiff_t>(nd.size + i * m * gt), m * gt, F.begin());
      slabs_[nd.ports[i].pipe]->set_port_flux(nd.ports[i].side, F);
    }
  }

  /// Port of a connection (contract violation if the connection ends at a single-pipe boundary).
  Port& port_of(std::size_t connection) {
    for (auto& nd : nodes_)
      for (auto& pt : nd.ports)
        if (pt.connection == connection) return pt;
    throw contract_violation("EulerNetwork: connection " + std::to_string(connection) + " has no port");
  }

  /// The slab-start write of accept() and set_slab_start(): every node is evaluated first (an
  /// evaluation reads only U and that node's own start state), then the starts are written.
  void write_start(std::span<const real> U, bool from_accept) {
    Local loc;
    std::vector<std::vector<std::array<real, 2>>> star(nodes_.size());
    for (std::size_t k = 0; k < nodes_.size(); ++k) {
      if (nodes_[k].ports.empty()) continue;
      eval_node(nodes_[k], U, loc, false);
      star[k].resize(nodes_[k].ports.size());
      for (std::size_t i = 0; i < nodes_[k].ports.size(); ++i) star[k][i] = loc.star[i][0];  // tau-node 0: tau = +1
    }
    for (std::size_t p = 0; p < slabs_.size(); ++p) {
      if (from_accept) {
        slabs_[p]->accept(of_pipe(U, p));
      } else {
        auto& s = *slabs_[p];
        const auto Up = of_pipe(U, p);
        std::vector<real> tr(static_cast<std::size_t>(s.elements()) * m * n1);
        for (std::size_t e = 0; e < static_cast<std::size_t>(s.elements()); ++e)
          for (std::size_t c = 0; c < m; ++c)
            for (std::size_t a = 0; a < n1; ++a) {
              real v = 0;  // the sum of SystemSlab::accept, in its order
              for (std::size_t b = 0; b < n1; ++b) v += Up[e * nb + c * n1 * n1 + b * n1 + a];
              tr[e * m * n1 + c * n1 + a] = v;
            }
        s.set_trace(tr, s.time());
      }
    }
    for (std::size_t k = 0; k < nodes_.size(); ++k) {
      auto& nd = nodes_[k];
      if (nd.ports.empty()) continue;
      for (std::size_t i = 0; i < nd.ports.size(); ++i) {
        const real u0 = nd.star_prev[i][0], u1 = star[k][i][0];
        if (from_accept && (u0 > 0) != (u1 > 0)) ++stats_.sign_changes;  // tie u* = 0 with u* <= 0 (item 12)
        nd.star_prev[i] = star[k][i];
      }
      if (nd.size == 0) continue;
      const auto u = U.subspan(nd.offset, nd.size);
      if (is_volume(nd)) {
        nd.prev = {end_value(u.subspan(0, n1)), end_value(u.subspan(n1, n1))};
      } else if (nd.model != NodeModel::open_end) {
        nd.prev = {u[0], u[gt]};  // tau-node 0 is tau = +1
      }
      for (auto& c : nd.cfj) c.prev = end_value(u.subspan(c.off, n1));
    }
  }

  // ------------------------------------------------------------------ node kernel
  /// The star state of one port at one tau-node (T6 (3.1)): (u*, p*) solving that port's
  /// rows (C) and (M) (open end: (B)) for the given node state and pipe trace, by Newton's
  /// method on the 2x2 system with step halving, started from the slab-start star state.
  /// Stops at the first iterate whose rows are at their round-off level gamma_n * (sum of the
  /// magnitudes of their terms), plus, at the
  /// discharge port of a pump model, the rounding level of its pressure rise
  /// (gamma of PumpWork::operation_count() times |rho_J g H|) (ADR 0088 §2.1, J1); or, if no iterate
  /// passes, when a step no longer lowers |C| + |M| or at the limit (the port is then inadmissible).
  struct StarSolve {
    real u = 0, p = 0;
    bool ok = false;
    int iterations = 0;
    bool at_limit = false;
    real bound = 0;  ///< the round-off bound |C| + |M| is tested against, at the reported state
    long evaluations = 0, rejected = 0, after_accept = 0;  ///< counters (StarStatistics)
  };
  [[nodiscard]] StarSolve solve_star(const PortData& pd, const NodeSide<real>& Jr, const std::array<real, 3>& q,
                                     real dp, bool open, const std::array<real, 2>& start,
                                     const PumpWork* work = nullptr, real omega = 0) const {
    using D2 = dual<2>;
    const NodeSide<D2> J{D2(Jr.p), D2(Jr.h), D2(Jr.rho)};
    const std::array<D2, 3> qd{D2(q[0]), D2(q[1]), D2(q[2])};
    std::array<real, 4> jm{};
    real rise = dp;  // pressure rise of row (M) at the current iterate
    long evals = 0, rejected = 0, after = 0;
    bool passed = false;  // the current iterate passes the round-off test
    auto eval = [&](real us, real ps, std::array<real, 4>& jn, bool& ok) {
      ++evals;
      after += passed ? 1 : 0;
      const auto r = port_point<D2>(th_, pd, J, D2::variable(us, 0), D2::variable(ps, 1), qd, dp, open, work, omega);
      ok = r.valid;
      if (!ok) return std::array<real, 2>{0.0, 0.0};
      jn = {r.C.d[0], r.C.d[1], r.M.d[0], r.M.d[1]};
      rise = r.rise.v;
      return std::array<real, 2>{r.C.v, r.M.v};
    };
    // Trace state for the start fallback and the round-off level.
    const real A = pd.area, rho = q[0] / A, up = q[1] / q[0];
    const real rho_e = q[2] / A - 0.5 * rho * up * up;
    real p = 0, c2 = 0;
    if constexpr (StaticStateThermo<Th, real>) {
      const auto tr = th_.trace(rho, rho_e);  // one EOS point for p and c^2
      p = tr.p;
      c2 = tr.c2;
    } else {
      p = th_.pressure(rho, rho_e);
      c2 = th_.sound_speed2(rho, p);
    }
    if (!(rho > 0) || !(c2 > 0) || !std::isfinite(p)) return {};
    const real c = std::sqrt(c2), u = -static_cast<real>(pd.outward_sign) * up;
    real us = start[0], ps = start[1];
    bool ok = false;
    auto f = eval(us, ps, jm, ok);
    if (!ok) {  // the slab-start star state is not admissible here: start from the trace
      ++rejected;
      us = u;
      ps = p;
      f = eval(us, ps, jm, ok);
      if (!ok) return {};
    }
    const real kmax = std::max(pd.loss.k_in * detail::ratio2(pd, pd.loss.area_ref_in),
                               pd.loss.k_out * detail::ratio2(pd, pd.loss.area_ref_out));
    const real gamma_n = solver::rounding_bound(operation_count());
    // The round-off bound of rows (C) and (M) at an iterate (us, ps) with pump rise `rs`: the acceptance test
    // is |C| + |M| <= bound.
    auto bound = [&](real usv, real psv, real rs) {
      const real level = std::abs(psv) + std::abs(p) + std::abs(Jr.p) + std::abs(Jr.rho * pd.dphi) + std::abs(rs) +
                         rho * c * (std::abs(usv) + std::abs(u) + c) + (1 + kmax) * rho * usv * usv;
      const real work_level = work != nullptr ? solver::rounding_bound(work->operation_count()) * std::abs(rs) : 0.0;
      return gamma_n * level + work_level;
    };
    auto accepted = [&](real usv, real psv, real res, real rs) { return res <= bound(usv, psv, rs); };
    real best = std::abs(f[0]) + std::abs(f[1]);
    real best_rise = rise;
    passed = accepted(us, ps, best, best_rise);
    int it = 0;
    // Stop at the first iterate that passes the round-off test (ADR 0088 §2.1): no evaluation is made
    // on an accepted iterate, so a solve does not end in a failed line search.
    for (; it < opt_.star_max_iterations && !passed && best > 0; ++it) {
      const real det = jm[0] * jm[3] - jm[1] * jm[2];
      if (!(std::abs(det) > 0) || !std::isfinite(det)) break;
      const real du = (f[0] * jm[3] - f[1] * jm[1]) / det, dq = (jm[0] * f[1] - jm[2] * f[0]) / det;
      real lam = 1;
      bool improved = false;
      for (int h = 0; h < opt_.star_max_halvings; ++h, lam *= 0.5) {
        const real un = us - lam * du, pn = ps - lam * dq;
        if (un == us && pn == ps) break;
        std::array<real, 4> jn{};
        bool okn = false;
        const auto fn = eval(un, pn, jn, okn);
        if (!okn) {
          ++rejected;
          continue;
        }
        const real nr = std::abs(fn[0]) + std::abs(fn[1]);
        if (!(nr < best)) ++rejected;
        if (nr < best) {
          us = un;
          ps = pn;
          f = fn;
          jm = jn;
          best = nr;
          best_rise = rise;
          passed = accepted(us, ps, best, best_rise);
          improved = true;
          break;
        }
      }
      if (!improved) break;
    }
    StarSolve r;
    r.u = us;
    r.p = ps;
    r.ok = passed;
    r.bound = bound(us, ps, best_rise);
    r.iterations = it;
    r.at_limit = !r.ok && it >= opt_.star_max_iterations;
    r.evaluations = evals;
    r.rejected = rejected;
    r.after_accept = after;
    return r;
  }

  void eval_node(const NodeRec& nd, std::span<const real> U, Local& L, bool jac,
                 std::size_t kport = static_cast<std::size_t>(-1)) const {
    const std::size_t P = nd.ports.size();
    L.rows = nd.size + P * m * gt;
    L.cols = nd.size + P * ntr + (kport < P ? 2 : 0);
    L.v.assign(L.rows, 0.0);
    if (jac) L.J.assign(L.rows * L.cols, 0.0);
    L.star.assign(P, std::vector<std::array<real, 2>>(gt, {0.0, 0.0}));
    L.cm.assign(P, std::vector<std::array<real, 2>>(gt, {0.0, 0.0}));
    L.rho_hat.assign(P, std::vector<real>(gt, 0.0));
    L.bound.assign(P, std::vector<real>(gt, 0.0));
    L.port_in.assign(P, std::vector<std::array<real, 2>>(gt, {0.0, 0.0}));
    L.boundary_out.assign(gt, {0.0, 0.0});
    L.work.assign(gt, 0.0);
    const auto u = U.subspan(nd.offset, nd.size);
    std::vector<face_series> tr(P);
    for (std::size_t i = 0; i < P; ++i) tr[i] = slabs_[nd.ports[i].pipe]->end_trace(of_pipe(U, nd.ports[i].pipe), nd.ports[i].side);
    const auto& Vt = Slab::tau_values();
    const auto& At = Slab::tau_projection();
    const auto times = node_times();
    const bool has_state = nd.model == NodeModel::volume || nd.model == NodeModel::direct || nd.model == NodeModel::pump;
    expects(has_state || nd.model == NodeModel::open_end, "EulerNetwork: node without a junction model");
    const bool series = is_volume(nd);
    // Node balance integrands at the tau-nodes with their derivative rows.
    std::vector<std::array<real, 2>> G(gt, {0.0, 0.0});
    std::vector<real> dG;  // [k][field][col]
    if (jac) dG.assign(gt * 2 * L.cols, 0.0);
    using D7 = dual<7>;
    for (std::size_t k = 0; k < gt; ++k) {
      // Node state at tau-node k.
      real rho = 0, Eint = 0;
      if (has_state) {
        if (series) {
          for (std::size_t n = 0; n < n1; ++n) {
            rho += Vt(k, n) * u[n];
            Eint += Vt(k, n) * u[n1 + n];
          }
        } else {
          rho = u[k];
          Eint = u[gt + k];
        }
      }
      // Column map of the node-state inputs.
      auto node_cols = [&](std::size_t field, real d, auto&& add) {
        if (!has_state || d == 0) return;
        if (series)
          for (std::size_t n = 0; n < n1; ++n) add(field * nd.s1 + n, d * Vt(k, n));
        else
          add(field * nd.s1 + k, d);
      };
      NodeSide<real> Rres{};
      if (nd.model == NodeModel::open_end) {
        const real pr = nd.p_res(times[k]), rr = nd.rho_res(times[k]);
        Rres = {pr, th_.enthalpy(rr, pr), rr};
        if (!th_.admissible(rr, pr) || !std::isfinite(Rres.h)) throw dg::InadmissibleState("EulerNetwork: inadmissible reservoir state");
      }
      // Pump model (discharge port, slot 1) and its prescribed speed at tau-node k.
      const PumpWork* const pw = nd.model == NodeModel::pump ? nd.work.get() : nullptr;
      const real omega = pw != nullptr ? pw->speed(times[k]) : 0.0;
      // The node state seen by every port at this tau-node (real, and with its derivatives in
      // (rho_J, E_J)): the same for all ports, so evaluated once.
      NodeSide<real> Jnode{};
      NodeSide<D7> Jnode_d{};
      if (!(nd.model == NodeModel::open_end) && P > 0) {
        const D7 rho_d = D7::variable(rho, 0), E_d = D7::variable(Eint, 1);
        Jnode.rho = rho;
        Jnode_d.rho = rho_d;
        if constexpr (StaticStateThermo<Th, real> && StaticStateThermo<Th, D7>) {
          // The energy of the node is known: p and h from one EOS point, no solve for e(rho, p).
          const auto trn = th_.trace(rho, Eint, false);
          const auto tr_d = th_.trace(rho_d, E_d, false);
          Jnode.p = trn.p;
          if (!th_.admissible(rho, Jnode.p))
            throw dg::InadmissibleState("EulerNetwork: inadmissible node state at '" + nd.name + "'");
          Jnode.h = th_.enthalpy(rho, trn);
          Jnode_d.p = tr_d.p;
          Jnode_d.h = th_.enthalpy(rho_d, tr_d);
        } else {
          Jnode.p = th_.pressure(rho, Eint);
          if (!th_.admissible(rho, Jnode.p))
            throw dg::InadmissibleState("EulerNetwork: inadmissible node state at '" + nd.name + "'");
          Jnode.h = th_.enthalpy(rho, Jnode.p);
          Jnode_d.p = th_.pressure(rho_d, E_d);
          Jnode_d.h = th_.enthalpy(rho_d, Jnode_d.p);
        }
        // A failed map (NaN) is inadmissible even where no port reads h_J (D19; #178 B2).
        if (!std::isfinite(Jnode.h))
          throw dg::InadmissibleState("EulerNetwork: no node enthalpy at '" + nd.name + "'");
      }
      for (std::size_t i = 0; i < P; ++i) {
        const Port& pt = nd.ports[i];
        std::array<real, 3> qk{};
        for (std::size_t c = 0; c < m; ++c)
          for (std::size_t b = 0; b < n1; ++b) qk[c] += Vt(k, b) * tr[i][c * n1 + b];
        const bool discharge = nd.model == NodeModel::pump && i == 1;
        const real dp = discharge && nd.dp ? nd.dp(times[k]) : 0.0;
        const PumpWork* const wk = discharge ? pw : nullptr;
        const bool open = nd.model == NodeModel::open_end;
        // Node state seen by the port (real), for the local solve of the star state: computed once
        // per tau-node, not per port (ADR 0088 §2.2).
        const NodeSide<real>& Jr = open ? Rres : Jnode;
        const auto st = solve_star(pt.data, Jr, qk, dp, open, nd.star_prev[i], wk, omega);
        ++stats_.solves;
        stats_.iterations += st.iterations;
        stats_.max_iterations = std::max(stats_.max_iterations, static_cast<long>(st.iterations));
        stats_.at_limit += st.at_limit ? 1 : 0;
        stats_.evaluations += st.evaluations;
        stats_.rejected += st.rejected;
        stats_.after_accept += st.after_accept;
        stats_.failed += st.ok ? 0 : 1;
        if (!st.ok) throw dg::InadmissibleState("EulerNetwork: no admissible star state at a port of '" + nd.name + "'");
        L.star[i][k] = {st.u, st.p};
        L.bound[i][k] = st.bound;
        PortPoint<D7> r;
        D7 power(0.0);  // hydraulic power of a pump model into the node (discharge port)
        {
          const NodeSide<D7> J = open ? NodeSide<D7>{D7(Rres.p), D7(Rres.h), D7(Rres.rho)} : Jnode_d;
          const std::array<D7, 3> qd{D7::variable(qk[0], 4), D7::variable(qk[1], 5), D7::variable(qk[2], 6)};
          r = port_point<D7>(th_, pt.data, J, D7::variable(st.u, 2), D7::variable(st.p, 3), qd, dp, open, wk, omega);
          if (wk != nullptr && r.valid) {
            // tau_hyd omega at Q = mdot_d / rho_J, mdot_d = -mass_in the outward mass flow of
            // the discharge port (ADR 0031 §5 to §7, ADR 0068 §3.2).
            const D7 mdot = -r.mass_in;
            power = lift_work(wk->power(mdot.v, rho, omega), mdot, J.rho);
          }
        }
        if (!r.valid) throw dg::InadmissibleState("EulerNetwork: inadmissible port state at node '" + nd.name + "'");
        // Static condensation of the star state (u*, p*)(x), x = (rho_J, E_J, q): rows (C),
        // (M) vanish, so ds/dx = -Js^{-1} dR/dx with Js = d(C, M)/d(u*, p*), and every output
        // y(x, s(x)) has the total derivative y_x + y_s ds/dx (implicit function theorem).
        const real a11 = r.C.d[2], a12 = r.C.d[3], a21 = r.M.d[2], a22 = r.M.d[3];
        const real det = a11 * a22 - a12 * a21;
        if (!(std::abs(det) > 0) || !std::isfinite(det))
          throw dg::InadmissibleState("EulerNetwork: singular star system at a port of '" + nd.name + "'");
        std::array<real, 7> dus{}, dps{};
        for (std::size_t x : {0u, 1u, 4u, 5u, 6u}) {
          dus[x] = -(a22 * r.C.d[x] - a12 * r.M.d[x]) / det;
          dps[x] = -(-a21 * r.C.d[x] + a11 * r.M.d[x]) / det;
        }
        // d(u*, p*)/dK of the two loss coefficients (only (M) depends on K, D33).
        const std::array<real, 2> dMk{r.dM_dk_in.v, r.dM_dk_out.v};
        std::array<real, 2> duk{}, dpk{};
        for (std::size_t q = 0; q < 2; ++q) {
          duk[q] = -(-a12 * dMk[q]) / det;
          dpk[q] = -(a11 * dMk[q]) / det;
        }
        auto total = [&](D7 y) {
          for (std::size_t x : {0u, 1u, 4u, 5u, 6u}) y.d[x] += y.d[2] * dus[x] + y.d[3] * dps[x];
          return y;
        };
        auto dK = [&](const D7& y, std::size_t q) { return y.d[2] * duk[q] + y.d[3] * dpk[q]; };
        L.rho_hat[i][k] = r.rho_hat.v;
        L.port_in[i][k] = {r.mass_in.v, r.energy_in.v};
        L.cm[i][k] = {r.C.v, r.M.v};
        for (std::size_t c = 0; c < m; ++c) L.v[nd.size + i * m * gt + c * gt + k] = r.flux[c].v;
        if (open) {
          L.boundary_out[k][0] += r.mass_in.v;  // into the reservoir
          L.boundary_out[k][1] += r.energy_in.v;
        } else {
          G[k][0] += r.mass_in.v;
          G[k][1] += r.energy_in.v + power.v;
          L.work[k] += power.v;
        }
        if (!jac) continue;
        // Scatter d(out)/d(inputs) into row `row` of the target array; the K columns (if
        // requested for this port) after the trace columns.
        auto scatter = [&](const D7& y, std::vector<real>& tgt, std::size_t row) {
          const D7 x = total(y);
          auto add = [&](std::size_t col, real val_) { tgt[row * L.cols + col] += val_; };
          node_cols(0, x.d[0], add);
          node_cols(1, x.d[1], add);
          for (std::size_t c = 0; c < m; ++c)
            if (x.d[4 + c] != 0)
              for (std::size_t b = 0; b < n1; ++b) add(nd.size + i * ntr + c * n1 + b, x.d[4 + c] * Vt(k, b));
          if (i == kport)
            for (std::size_t q = 0; q < 2; ++q) add(nd.size + P * ntr + q, dK(y, q));
        };
        for (std::size_t c = 0; c < m; ++c) scatter(r.flux[c], L.J, nd.size + i * m * gt + c * gt + k);
        if (!open) {
          scatter(r.mass_in, dG, k * 2 + 0);
          scatter(r.energy_in, dG, k * 2 + 1);
          if (wk != nullptr) scatter(power, dG, k * 2 + 1);
        }
      }
      // Critical-flow junctions of a volume node.
      for (const auto& cf : nd.cfj) {
        using D3 = dual<3>;
        real g = 0;
        for (std::size_t n = 0; n < n1; ++n) g += Vt(k, n) * u[cf.off + n];
        const real pr = cf.p(times[k]), rr = cf.rho(times[k]);
        const NodeSide<real> R{pr, th_.enthalpy(rr, pr), rr};
        const D3 rho_d = D3::variable(rho, 0), E_d = D3::variable(Eint, 1);
        NodeSide<D3> J{};
        J.rho = rho_d;
        J.p = th_.pressure(rho_d, E_d);
        J.h = th_.enthalpy(rho_d, J.p);
        const auto r = critical_flow_point<D3>(th_, cf.data, J, R, D3::variable(g, 2));
        if (!r.valid) throw dg::InadmissibleState("EulerNetwork: inadmissible critical-flow state at '" + nd.name + "'");
        G[k][0] += r.mass_in.v;
        G[k][1] += r.energy_in.v;
        L.boundary_out[k][0] -= r.mass_in.v;  // leaves the network
        L.boundary_out[k][1] -= r.energy_in.v;
        for (std::size_t n = 0; n < n1; ++n) L.v[cf.off + n] += At(n, k) * r.row.v;
        if (!jac) continue;
        auto scatter3 = [&](const D3& x, std::vector<real>& tgt, std::size_t row, real s) {
          auto add = [&](std::size_t col, real val_) { tgt[row * L.cols + col] += s * val_; };
          node_cols(0, x.d[0], add);
          node_cols(1, x.d[1], add);
          if (x.d[2] != 0)
            for (std::size_t n = 0; n < n1; ++n) add(cf.off + n, x.d[2] * Vt(k, n));
        };
        for (std::size_t n = 0; n < n1; ++n) scatter3(r.row, L.J, cf.off + n, At(n, k));
        scatter3(r.mass_in, dG, k * 2 + 0, 1.0);
        scatter3(r.energy_in, dG, k * 2 + 1, 1.0);
      }
    }
    // Every value of the node (balance integrands, port fluxes, rows) is finite, or the state is
    // inadmissible: a NaN of a thermodynamic map never reaches the residual (D19; #178 B2).
    for (const auto& gk : G)
      if (!std::isfinite(gk[0]) || !std::isfinite(gk[1]))
        throw dg::InadmissibleState("EulerNetwork: non-finite node balance at '" + nd.name + "'");
    for (const real v : L.v)
      if (!std::isfinite(v)) throw dg::InadmissibleState("EulerNetwork: non-finite node row at '" + nd.name + "'");
    if (!has_state) return;
    if (series) {
      // L_tau Y - l^- Y_prev - (dt / 2V) Pi_N W [G].
      const auto& Lt = cheb::time_dg_operator<N>();
      const auto& lm = cheb::lift_minus<N>();
      const real f = 0.5 * dt_ / nd.volume;
      for (std::size_t fld = 0; fld < 2; ++fld)
        for (std::size_t n = 0; n < n1; ++n) {
          const std::size_t row = fld * n1 + n;
          real s = -lm[n] * nd.prev[fld];
          for (std::size_t j = 0; j < n1; ++j) s += Lt(n, j) * u[fld * n1 + j];
          for (std::size_t k = 0; k < gt; ++k) s -= f * At(n, k) * G[k][fld];
          L.v[row] = s;
          if (!jac) continue;
          for (std::size_t j = 0; j < n1; ++j) L.J[row * L.cols + fld * n1 + j] += Lt(n, j);
          for (std::size_t k = 0; k < gt; ++k) {
            const real c = -f * At(n, k);
            const real* src = dG.data() + (k * 2 + fld) * L.cols;
            for (std::size_t col = 0; col < L.cols; ++col) L.J[row * L.cols + col] += c * src[col];
          }
        }
    } else {
      // Direct junction: balances collocated at the tau-nodes.
      for (std::size_t fld = 0; fld < 2; ++fld)
        for (std::size_t k = 0; k < gt; ++k) {
          const std::size_t row = fld * gt + k;
          L.v[row] = G[k][fld];
          if (!jac) continue;
          const real* src = dG.data() + (k * 2 + fld) * L.cols;
          for (std::size_t col = 0; col < L.cols; ++col) L.J[row * L.cols + col] += src[col];
        }
    }
  }

  // ------------------------------------------------------------------ construction
  void build_pipes() {
    for (std::size_t p = 0; p < net_.pipes.size(); ++p) {
      const net::Pipe& pp = net_.pipes[p];
      const net::PipeMesh& mesh = pp.mesh;
      // One degree per network solve (ruling on #87, item 6): the pipes must agree, and the
      // network degree, a run input (net::BuildOptions::degree), overrides their `degree` keys.
      if (p > 0 && mesh.degree != net_.pipes[0].mesh.degree)
        throw contract_violation("EulerNetwork: pipes '" + net_.pipes[0].name + "' (degree " +
                                 std::to_string(net_.pipes[0].mesh.degree) + ") and '" + pp.name + "' (degree " +
                                 std::to_string(mesh.degree) +
                                 ") disagree; one degree per network: give the network degree as a run input "
                                 "(net::BuildOptions::degree)");
      if (static_cast<std::size_t>(mesh.degree) != N)
        throw contract_violation("EulerNetwork: the pipes have degree " + std::to_string(mesh.degree) +
                                 ", the network is built for degree " + std::to_string(N) +
                                 " (SystemSlab ties the time degree to N; all ports of a node share the padded tau-grid)");
      std::vector<typename Slab::aux_series> fields(mesh.num_elements);
      for (std::size_t e = 0; e < mesh.num_elements; ++e) {
        std::array<real, n1> A{}, phi{};
        for (std::size_t n = 0; n < n1; ++n) {
          A[n] = mesh.area[e * n1 + n];
          phi[n] = gnorm_ * mesh.elevation[e * n1 + n];
        }
        fields[e][0] = cheb::typed::coeffs<N>(A);
        fields[e][1] = cheb::typed::coeffs<N>(phi);
        if constexpr (na > 2) {
          const auto extra = model_.fields(p, e);
          for (std::size_t f = 0; f + 2 < na; ++f) fields[e][2 + f] = extra[f];
        }
      }
      const Law law = model_.law(p);
      auto slab = std::make_unique<Slab>(law, mesh.breaks, fields, dg::Ends::open);
      if constexpr (Law::has_source) {
        auto src = std::make_unique<SourceSlab>(dg::SourceTermLaw<Law>{law, -1, &select_}, mesh.breaks, fields,
                                                dg::Ends::open);
        src->set_port(-1);
        src->set_port(+1);
        src_.push_back(std::move(src));
      }
      if (!opt_.allow_face_area_jumps) {
        // Face area jump inside a pipe (T6 §2.3): beyond the rounding bound of the two
        // Chebyshev evaluations of the area, it is a modelling statement and is rejected.
        for (std::size_t e = 0; e + 1 < mesh.num_elements; ++e) {
          const real al = cheb::typed::eval(fields[e][0], 1.0), ar = cheb::typed::eval(fields[e + 1][0], -1.0);
          real scale = 0;
          for (std::size_t n = 0; n < n1; ++n) scale += std::abs(A_of(fields[e], n)) + std::abs(A_of(fields[e + 1], n));
          if (std::abs(al - ar) > solver::rounding_bound(static_cast<long>(4 * n1)) * scale)
            throw contract_violation("EulerNetwork: pipe '" + pp.name + "' has an area jump at s = " +
                                     std::to_string(mesh.breaks[e + 1]) +
                                     "; a flowing area change is a two-port volume node (T6 §2.3, §8.1). "
                                     "Split the pipe there, or set allow_face_area_jumps for rest tests");
        }
      }
      slabs_.push_back(std::move(slab));
      mult_.push_back(static_cast<real>(pp.multiplicity));
    }
  }
  static real A_of(const typename Slab::aux_series& f, std::size_t n) { return f[0][n]; }

  std::function<real(real)> series_fn(const net::TimeSeries& s) const {
    return [s](real t) { return s.value(t); };
  }
  std::function<real(real)> density_fn(const net::Node& n, const char* pkey) const {
    if (!opt_.density_from_temperature)
      throw contract_violation("EulerNetwork: node '" + n.name +
                               "' gives a temperature; NetworkOptions::density_from_temperature is required");
    const auto it = n.params.find("T");
    if (it == n.params.end()) throw contract_violation("EulerNetwork: node '" + n.name + "' needs T= (backflow state)");
    const net::TimeSeries Ts = it->second;
    const net::TimeSeries ps = n.params.at(pkey);
    auto f = opt_.density_from_temperature;
    return [f, Ts, ps](real t) { return f(ps.value(t), Ts.value(t)); };
  }

  void build_nodes() {
    for (std::size_t j = 0; j < net_.nodes.size(); ++j) {
      const net::Node& n = net_.nodes[j];
      NodeRec nd;
      nd.net_node = j;
      nd.name = n.name;
      nd.phi = gnorm_ * n.z;
      switch (n.kind) {
        case net::NodeKind::volume:
          nd.model = NodeModel::volume;
          nd.volume = n.volume;
          expects(n.volume > 0, "EulerNetwork: volume node needs V > 0");
          break;
        case net::NodeKind::junction:
          if (n.volume > 0) {
            nd.model = NodeModel::volume;
            nd.volume = n.volume;
          } else if (opt_.direct_junctions) {
            nd.model = NodeModel::direct;
          } else {
            throw contract_violation("EulerNetwork: junction '" + n.name +
                                     "' needs V=<m3>: a junction is a volume node (T6 decision 1, §8.4); a V = 0 "
                                     "junction is singular at zero throughput (T6 Prop 3.7 (b)). "
                                     "NetworkOptions::direct_junctions admits it for verification at flow");
          }
          break;
        case net::NodeKind::pump:
          nd.model = NodeModel::pump;
          nd.volume = n.volume;
          if (!(n.volume > 0))
            throw contract_violation("EulerNetwork: pump '" + n.name +
                                     "' needs V=<m3>: a pump is a volume node (T6 §8.4)");
          if (!n.curves.empty()) {
            if (!opt_.pump_model)
              throw contract_violation("EulerNetwork: pump '" + n.name + "' names curves '" + n.curves +
                                       "'; NetworkOptions::pump_model is required (stdg::pump)");
            nd.work = opt_.pump_model(n);
            if (!nd.work) throw contract_violation("EulerNetwork: no pump model for pump '" + n.name + "'");
          } else {
            nd.dp = series_fn(n.params.at("dp"));
          }
          break;
        case net::NodeKind::reservoir:
        case net::NodeKind::outflow:
          nd.model = NodeModel::open_end;
          nd.p_res = series_fn(n.params.at("p"));
          nd.rho_res = density_fn(n, "p");
          break;
        case net::NodeKind::massflow:
        case net::NodeKind::wall: nd.model = NodeModel::boundary; break;
      }
      for (const std::size_t ci : n.connections) {
        const net::Connection& c = net_.connections[ci];
        if (c.valve != net::npos)
          throw contract_violation("EulerNetwork: connection of node '" + n.name +
                                   "' has a valve; the valve law of T6 §8.2 (#68 item 4) is not implemented here");
        Slab& s = *slabs_[c.pipe];
        const int side = c.end == net::End::start ? -1 : 1;
        if (nd.model == NodeModel::boundary) {
          if (n.kind == net::NodeKind::wall) {
            bcs_.push_back(std::make_unique<dg::EulerWall>());
          } else {
            const net::TimeSeries md = n.params.at("mdot");
            bcs_.push_back(std::make_unique<dg::EulerMassFlowInlet<E>>(
                eos_, [md](real t) { return md.value(t); }, density_fn_mdot(n)));
          }
          if constexpr (na == 2) {
            s.set_boundary(side, bcs_.back().get());
          } else {
            slices_.push_back(std::make_unique<AuxSliceBoundary<na>>(*bcs_.back()));
            s.set_boundary(side, slices_.back().get());
          }
          continue;
        }
        s.set_port(side);
        Port pt;
        pt.connection = ci;
        pt.pipe = c.pipe;
        pt.side = side;
        pt.data.area = s.end_fields(side)[0];
        pt.data.outward_sign = c.outward_sign;
        pt.data.loss = {c.k_in, c.k_out, 0.0, 0.0};
        pt.data.multiplicity = mult_[c.pipe];
        pt.data.dphi = nd.model == NodeModel::open_end ? 0.0 : s.end_fields(side)[1] - nd.phi;
        nd.ports.push_back(pt);
      }
      if (nd.model == NodeModel::pump) expects(nd.ports.size() == 2, "EulerNetwork: pump needs two ports");
      nodes_.push_back(std::move(nd));
    }
    for (const auto& cs : opt_.critical_flow) {
      auto& nd = nodes_[node_index(cs.node)];
      if (nd.model != NodeModel::volume)
        throw contract_violation("EulerNetwork: critical-flow junction at '" + cs.node + "': needs a volume node (D18)");
      expects(cs.gc && cs.p && cs.rho && cs.area > 0 && cs.cd > 0, "EulerNetwork: critical-flow junction data");
      Cfj c;
      c.gc = cs.gc;
      c.data = {cs.area, cs.cd, cs.gc.get()};
      c.p = cs.p;
      c.rho = cs.rho;
      nd.cfj.push_back(std::move(c));
    }
  }
  std::function<real(real)> density_fn_mdot(const net::Node& n) const {
    if (!opt_.massflow_density)
      throw contract_violation("EulerNetwork: massflow node '" + n.name +
                               "' gives a temperature; NetworkOptions::massflow_density is required");
    const net::TimeSeries Ts = n.params.at("T");
    auto f = opt_.massflow_density;
    return [f, Ts](real t) { return f(Ts.value(t)); };
  }

  void build_layout() {
    std::size_t off = 0;
    for (const auto& s : slabs_) {
      pipe_off_.push_back(off);
      off += static_cast<std::size_t>(s->size());
      structure_.pipes.push_back({s->elements(), static_cast<index_t>(nb), -1, false});
    }
    std::size_t idx = 0;
    for (auto& nd : nodes_) {
      if (nd.model == NodeModel::boundary) continue;
      nd.s1 = is_volume(nd) ? n1 : gt;
      std::size_t sz = nd.model == NodeModel::open_end ? 0 : 2 * nd.s1;
      for (auto& c : nd.cfj) {
        c.off = sz;
        sz += n1;
      }
      nd.size = sz;
      nd.offset = off;
      nd.star_prev.assign(nd.ports.size(), {0.0, 0.0});
      if (sz == 0) continue;  // open end: no unknowns, its port flux acts on the pipe end only
      nd.index = idx++;
      off += sz;
      structure_.nodes.push_back({static_cast<index_t>(sz)});
      for (auto& pt : nd.ports) {
        pt.attachment = structure_.attachments.size();
        structure_.attachments.push_back({static_cast<index_t>(pt.pipe),
                                          pt.side < 0 ? precond::PipeEnd::left : precond::PipeEnd::right,
                                          static_cast<index_t>(nd.index)});
      }
    }
    total_ = off;
  }

  using SourceSlab = dg::SystemSlab<dg::SourceTermLaw<Law>, N>;
  void build() {
    const geom::Vec3& gv = net_.gravity;
    gnorm_ = std::sqrt(gv[0] * gv[0] + gv[1] * gv[1] + gv[2] * gv[2]);
    build_pipes();
    build_nodes();
    build_layout();
  }

  const net::Network& net_;
  E eos_;
  Th th_;
  NetworkOptions opt_;
  Model model_{};
  real gnorm_ = 0;
  std::vector<std::unique_ptr<Slab>> slabs_;
  std::vector<std::unique_ptr<SourceSlab>> src_;  ///< per pipe: the source term alone (Law::has_source)
  /// Selection of the SourceTermLaw slabs, written by the const source_totals() and
  /// parameter_derivative(): those two must not run concurrently on one network (one network per
  /// thread for parallel parameter columns).
  mutable int select_ = -1;
  std::vector<real> mult_;
  std::vector<std::unique_ptr<dg::BoundaryCondition<3, 2>>> bcs_;
  std::vector<std::unique_ptr<dg::BoundaryCondition<3, na>>> slices_;
  std::vector<NodeRec> nodes_;
  std::vector<std::size_t> pipe_off_;
  precond::NetworkStructure structure_;
  std::size_t total_ = 0;
  real t_ = 0, dt_ = 1;
  mutable StarStatistics stats_;
};

}  // namespace stdg::jct
