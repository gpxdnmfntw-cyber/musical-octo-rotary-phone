#pragma once
// SteadySystem of a pipe network of junctions and volume nodes (WP-NSS, issue #168; P3 of
// ADR 0068 §5; ADR 0070 §3 to §6 for stagnant branches). Offline (ADR 0053).
//
// Residual. T8 Prop. 2.1(a) for every component of the network, exactly as SlabSteady does for
// one pipe: at the constant predictor U = e_0 (x) w with slab start u^prev = w and dt = 2, the
// T_0 rows of the network's slab residual (Net::residual) are the steady residual G(w); every
// other row vanishes. There is no second physics code path.
//   * pipe p:  w = its slab trace, xi coefficients [e][c][a]; G = the T_0 rows of its slab.
//   * volume or pump node:  w = (rho_J, E_J); G = the T_0 rows of its balance,
//     -(1/V) (sum of the port inflows), because L_tau(0,0) Y - l^-_0 Y = 0 exactly.
//   * open end:  no unknowns (its port flux acts on the pipe end).
// The slab start is written by Net::set_slab_start(e_0 (x) w) (D83, ADR 0083 §1 and §4), which
// sets each pipe trace and node state to the sum of its tau-coefficients, i.e. to w exactly
// (sums with zeros), and the start values of the condensed port solves to the star states at w,
// and changes nothing else: neither the network clock nor star_statistics() nor the counters
// of the port thermodynamics. dt is set to 2 (the only state of the network besides the slab
// start that an evaluation writes). The constructor still rejects a node whose parameters are
// not constants: a steady state needs steady data (ADR 0083 §4). Every evaluation (residual,
// Jacobian, magnitude, certify) leaves the slab start at the last evaluated state, so a caller
// that runs a transient from w calls load(w) first.
//
// Not supported (constructor error): direct junctions (V = 0, a test option of WP-JCT, ADR 0065
// §3) and critical-flow junctions (no M1 component has one).
//
// Jacobian. The exact network Jacobian (Net::jacobian) at e_0 (x) w, restricted to T_0 rows and
// T_0 columns, minus l^-_0 on the diagonal of every pipe and node unknown (u^prev = w as well,
// T8 Prop. 2.2): one BlockLine per pipe with block m (N+1) and dense couplings, nodes of size
// 2, the attachments of the network. Recomputed at w on every call: no linearization is kept
// between calls, so every certificate solve linearizes afresh (D24, D45).
//
// Parameters (ADR 0068 §5.2). A setter writes theta where the network reads it; column k is
// dR/dtheta_k of the network's slab residual at U (NetworkParameterColumn), of which the T_0 rows
// are taken. A D33 port loss coefficient is set by network_loss_setter (EulerNetwork::
// set_port_loss, D83) and its column is network_loss_column (EulerNetwork::loss_derivative);
// the class C parameters of the pipe law (P1, dg::EulerSourceLaw) by the law's theta storage and
// network_source_column (EulerNetwork::parameter_derivative).
//
// Stagnant branches (ADR 0070; T8 Prop. 3.4, Rem. 3.5). A branch without throughflow has an
// undetermined temperature in the steady equations, so the steady Jacobian of a network with
// one is singular. For a declared branch (pipes and dead-end volume nodes, declared temperature
// T_d, class I):
//   * pipe element e: its N+1 energy rows are replaced by the N+1 Chebyshev coefficients of the
//     degree-N interpolant of T(q) - T_d at the CGL nodes of the element (equivalently:
//     T(q(xi_j)) = T_d at the N+1 CGL nodes); coefficient a takes the row of the energy
//     coefficient a (ADR 0086: the form of record; the per-node rows stall, docs/steady.md §10);
//   * dead-end node: its energy row is replaced by T(rho_J, E_J) - T_d.
// Mass and momentum rows are unchanged: the branch finds its discrete hydrostatic state under
// the pressure of the node it hangs on. T(rho, rho e) with its two derivatives is supplied by the
// caller (the thermodynamics of the case; with P1 its port-thermodynamics model). certify()
// runs the four tests of ADR 0082 at one state, without changing it: the certificate test of
// the unmodified residual and of this (solved) system, the rank check of D26 §5 of this system,
// and the stagnation bound (stagnation()). The rank is measured in
// tests/steady/test_network_steady.cpp, not argued.
//
// D17. magnitude: the network's (EulerNetwork::magnitude at the slab start w), T_0 entries.
// Residual fields (ADR 0054, D79, D87): one per conserved component of the law over every
// element of every pipe (as SlabSteady); the mass and energy rows of every node join the law's
// mass and energy fields; the replaced temperature rows of stagnant branches (pipe elements
// and dead-end nodes) are one field of their own. Operation count: the network's, or that of a
// replaced row if larger.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "stdg/cheb/cheb.hpp"
#include "stdg/core.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/precond/network.hpp"
#include "stdg/solver/context.hpp"
#include "stdg/solver/scaling.hpp"
#include "stdg/steady/driver.hpp"
#include "stdg/steady/system.hpp"

namespace stdg::steady {

/// dR/dtheta_k of the network's slab residual at the slab-layout state U (the slab start is
/// loaded and theta applied by the caller). dR has the network's size.
using NetworkParameterColumn = std::function<void(std::span<const real> U, std::span<real> dR)>;

/// Temperature of the fluid from density and internal energy per volume, with its derivatives:
/// {T, dT/drho, dT/d(rho e)}.
using TemperatureFunction = std::function<std::array<real, 3>(real rho, real rho_e)>;

/// A declared stagnant branch (ADR 0070 §2, §3): pipes and dead-end volume nodes of the
/// network, by index, and the declared temperature (class I).
struct StagnantBranch {
  std::string id;
  std::vector<std::size_t> pipes;
  std::vector<std::size_t> nodes;
  real temperature = 0;
};

struct NetworkSteadyOptions {
  std::vector<StagnantBranch> stagnant;
  /// Required if `stagnant` is not empty.
  TemperatureFunction temperature;
  /// Declared operation count of one evaluation of `temperature` (D17 gamma_n).
  long temperature_operation_count = 0;
  /// Writes theta where the network reads it (may be empty if there are no parameters).
  std::function<void(std::span<const real>)> set_parameters;
  std::vector<NetworkParameterColumn> columns;
  /// ADR 0089 §4.2: run the Jacobi refinement of the rank check where the direct enclosure does
  /// not decide. A resource choice: off can turn a verdict into "not evaluated", nothing else.
  bool rank_refine = true;
};

/// ADR 0070 §6 with ADR 0082 §3 to §7: the largest |u| in each declared branch against its
/// rounding bound.
///
/// The bound. Let s = max_i |G_i| / (gamma_n T_i) of the solved system at w (the computed
/// residual is at most s gamma_n T_i and its evaluation error at most gamma_n T_i), sigma_min the
/// smallest singular value of the D17-scaled Jacobian T^-1 J U of the solved system at w (the
/// rank check of D26 §5, ADR 0070 §5) and n its dimension. To first order the D17-scaled
/// distance of w from the exact root of the solved system is at most
/// sqrt(n) gamma_n (1 + s) / sigma_min, and a pipe value q_1(xi) is a sum of N+1 coefficients,
/// so
///   B = sqrt(N+1) sqrt(n) gamma_n (1 + s) / sigma_min,
///   pipe:  |q_1(xi_j)| <= B U_q1 at every CGL node of every element (U_q1 the D17 momentum
///          magnitude of the element, its largest momentum magnitude);
///   dead-end node:  rho^ |u*| <= B rho_J c_J at each port (rho_J c_J from the node magnitudes).
/// The exact root of the solved system has q_1 = 0 in a branch without throughflow. B is not
/// available if the rank outcome is not regular (ADR 0089 §4.3; sigma_min below is sigma~_min - delta), B is not finite, or B >= 1 (the bound would
/// exceed the magnitude it is measured in); then no branch is stagnant (ADR 0082 §6).
struct StagnationReport {
  struct Branch {
    std::string id;
    real max_velocity = 0;  ///< max |u| over the branch, m/s
    /// The bound as a velocity, B U_q1 / (A rho) at a pipe node and B rho_J c_J / rho^ at a
    /// port, smallest over the branch, m/s
    real bound_velocity = std::numeric_limits<real>::infinity();
    /// max over the nodes and ports of the branch of |u| / bound there, i.e. |q_1| / (B U_q1)
    /// and rho^ |u*| / (B rho_J c_J) (<= 1: stagnant)
    real ratio = 0;
  };
  std::vector<Branch> branches;
  real gamma_n = 0;          ///< of the operation count of the solved system
  real sigma_min = 0;        ///< sigma~_min - delta of its D17-scaled Jacobian (ADR 0089 §4.3; NaN: not regular)
  real scaled_residual = 0;  ///< s
  std::size_t dimension = 0; ///< n
  real factor = 0;           ///< B (NaN if the rank outcome is not regular)
  [[nodiscard]] bool available() const noexcept { return std::isfinite(factor) && factor < 1; }
  /// The bound is available and every branch is at or below it.
  [[nodiscard]] bool stagnant() const noexcept {
    return available() && std::all_of(branches.begin(), branches.end(), [](const Branch& b) { return b.ratio <= 1; });
  }
};

/// ADR 0091 §3: test (a) on one replaced row (ADR 0070 §3).
struct ReplacedRowReport {
  std::size_t row = 0;     ///< index in w
  std::size_t branch = 0;  ///< index into NetworkSteadyOptions::stagnant
  std::string branch_id;
  real scaled_residual = 0;  ///< s_u,i of the unmodified residual
  real bound = std::numeric_limits<real>::quiet_NaN();  ///< b_i (NaN: not computed)
  real ratio = std::numeric_limits<real>::quiet_NaN();  ///< s_u,i / b_i
  bool available = false;  ///< b_i finite and b_i gamma_n,u < 1
  [[nodiscard]] bool passes() const noexcept { return available && scaled_residual <= bound; }
  real y_max = std::numeric_limits<real>::quiet_NaN();  ///< largest |y_ij| of J^T y_i = j_i^T (ADR 0091 §4 escalation)
  std::size_t y_max_index = 0;                          ///< its j
  real y_residual = std::numeric_limits<real>::quiet_NaN();  ///< backward error of that solve
};

/// ADR 0091 §3 at one port of a declared branch: the end of a branch pipe and the node it meets.
/// Flows and the product are signed from the node into the pipe. A node without unknowns
/// (reservoir, open end) gives T from its `T` parameter and NaN for the enthalpy and the product.
struct PortFigures {
  std::string pipe, node;
  bool pipe_start = true;  ///< the end at s = 0
  real mass_flow = std::numeric_limits<real>::quiet_NaN();  ///< kg/s, node into pipe
  real T_pipe = std::numeric_limits<real>::quiet_NaN(), T_node = T_pipe;  ///< K
  real power = std::numeric_limits<real>::quiet_NaN();  ///< W: mass_flow (h_node - h_pipe)
};

/// ADR 0091 §3 per declared branch.
struct BranchCertificate {
  std::string id;
  /// largest s_u,i over the replaced rows of the branch, with its row, b_i and the ratio
  real max_scaled_residual = 0, bound = std::numeric_limits<real>::quiet_NaN(), ratio = bound;
  std::size_t row = 0;
  /// the largest ratio s_u,i / b_i and its row (NaN: no available bound)
  real max_ratio = std::numeric_limits<real>::quiet_NaN();
  std::size_t max_ratio_row = 0;
  /// §2.7: 1 + sqrt(n)(1 + s)/(sigma~_min - delta); reported next to b_i, judged by nothing
  real estimate = std::numeric_limits<real>::quiet_NaN();
  real mass_flow = 0;  ///< kg/s, the momentum coefficient q_1 of the largest magnitude in the branch pipes
  std::vector<PortFigures> ports;
};

/// ADR 0082 §1 at one state: the four tests, each kept, and their conjunction.
struct NetworkCertificate {
  /// certified iff (a) to (d) pass; with no declared branch the driver's certificate of the
  /// unmodified residual (D24 §6) and nothing else. message names every test that failed.
  Certificate certificate;
  Certificate unmodified;  ///< (a) probe of the unmodified residual (ADR 0070 §4)
  Certificate solved;      ///< (b) probe of the solved (replaced) system
  RankReport rank;         ///< (c) D26 §5 on the solved system; empty without declared branches
  StagnationReport stagnation;  ///< (d) ADR 0082 §3
  bool rank_regular = false;    ///< (c) passed: the outcome is regular (ADR 0089 §4)
  /// (a) ADR 0091: every replaced row with s_u,i and b_i (empty without declared branches)
  std::vector<ReplacedRowReport> replaced;
  std::vector<BranchCertificate> branches;  ///< ADR 0091 §3
  real unreplaced_max = 0;  ///< (a) largest s_u,i over the rows that are not replaced (bound 1)
  bool test_a = false;      ///< (a) passed
};

template <class Net>
class NetworkSteady final : public SteadySystem {
public:
  using Slab = typename Net::Slab;
  static constexpr std::size_t m = Net::m, n1 = Net::n1, N = n1 - 1;
  static constexpr std::size_t nc = Slab::nc, nb = Slab::nb;
  static constexpr std::size_t bs = m * n1;  ///< steady unknowns per element

  /// `net` must outlive this object; its slab start and dt are overwritten by every evaluation
  /// (not its clock or statistics: set_slab_start, D83).
  explicit NetworkSteady(Net& net, NetworkSteadyOptions opt = {})
      : net_(net), opt_(std::move(opt)), Jf_(net.structure()) {
    expects(cheb::time_dg_operator<N>()(0, 0) == cheb::lift_minus<N>()[0],
            "NetworkSteady: L_tau(0,0) must equal l^-_0");
    // Steady data: every boundary series a constant.
    for (const auto& nd : net_.network().nodes)
      for (const auto& [key, s] : nd.params)
        if (!s.is_constant())
          throw contract_violation("NetworkSteady: node '" + nd.name + "' parameter '" + key +
                                   "' depends on time; a steady state needs constant boundary data");
    // Layout and structure.
    std::size_t off = 0;
    for (std::size_t p = 0; p < net_.num_pipes(); ++p) {
      const auto& s = net_.pipe(p);
      expects(!s.periodic(), "NetworkSteady: periodic pipes are not network pipes");
      pipe_off_.push_back(off);
      off += static_cast<std::size_t>(s.elements()) * bs;
      structure_.pipes.push_back({s.elements(), static_cast<index_t>(bs), -1, false});
    }
    node_off_.assign(net_.nodes().size(), npos);
    for (std::size_t j = 0; j < net_.nodes().size(); ++j) {
      const auto& nd = net_.node(j);
      if (nd.size == 0) continue;
      if (!Net::is_volume(nd) || !nd.cfj.empty() || nd.size != 2 * n1)
        throw contract_violation("NetworkSteady: node '" + nd.name + "' (" + std::string(jct_model_name(nd)) +
                                 ") is not supported: only volume and pump nodes without critical-flow "
                                 "junctions, and open ends");
      node_off_[j] = off;
      off += 2;
      structure_.nodes.push_back({2});
    }
    structure_.attachments = net_.structure().attachments;
    n_ = off;
    // Stagnant branches.
    pipe_td_.assign(net_.num_pipes(), nan());
    node_td_.assign(net_.nodes().size(), nan());
    if (!opt_.stagnant.empty())
      expects(static_cast<bool>(opt_.temperature), "NetworkSteady: stagnant branches need a temperature function");
    for (std::size_t b = 0; b < opt_.stagnant.size(); ++b) {
      const auto& br = opt_.stagnant[b];
      expects(std::isfinite(br.temperature) && br.temperature > 0, "NetworkSteady: declared temperature > 0");
      for (const std::size_t p : br.pipes) {
        expects(p < net_.num_pipes() && std::isnan(pipe_td_[p]), "NetworkSteady: stagnant pipe index or duplicate");
        pipe_td_[p] = br.temperature;
      }
      for (const std::size_t j : br.nodes) {
        expects(j < node_td_.size() && node_off_[j] != npos && std::isnan(node_td_[j]),
                "NetworkSteady: a stagnant node must be a volume node, given once");
        node_td_[j] = br.temperature;
      }
    }
    U_.assign(net_.size(), 0.0);
    R_.assign(net_.size(), 0.0);
  }

  [[nodiscard]] Net& network() const noexcept { return net_; }
  [[nodiscard]] const NetworkSteadyOptions& options() const noexcept { return opt_; }
  [[nodiscard]] index_t size() const override { return static_cast<index_t>(n_); }
  [[nodiscard]] index_t parameters() const override { return static_cast<index_t>(opt_.columns.size()); }
  [[nodiscard]] precond::NetworkStructure structure() const override { return structure_; }
  /// Offset of pipe p, and of node j (npos for a node without unknowns), in w.
  [[nodiscard]] std::size_t pipe_offset(std::size_t p) const { return pipe_off_.at(p); }
  [[nodiscard]] std::size_t node_offset(std::size_t j) const { return node_off_.at(j); }
  static constexpr std::size_t npos = static_cast<std::size_t>(-1);

  /// U <- e_0 (x) w in the network's slab layout.
  void expand(std::span<const real> w, std::span<real> U) const {
    expects(w.size() == n_ && U.size() == net_.size(), "NetworkSteady::expand: sizes");
    std::fill(U.begin(), U.end(), 0.0);
    for (std::size_t p = 0; p < pipe_off_.size(); ++p) {
      const std::size_t K = static_cast<std::size_t>(net_.pipe(p).elements()), o = net_.pipe_offset(p);
      for (std::size_t e = 0; e < K; ++e)
        for (std::size_t c = 0; c < m; ++c)
          for (std::size_t a = 0; a < n1; ++a) U[o + e * nb + c * nc + a] = w[pipe_off_[p] + (e * m + c) * n1 + a];
    }
    for (std::size_t j = 0; j < node_off_.size(); ++j)
      if (node_off_[j] != npos) {
        const std::size_t o = net_.node(j).offset;
        U[o] = w[node_off_[j]];
        U[o + n1] = w[node_off_[j] + 1];
      }
  }
  /// The network's slab start <- w (dt = 2); the slab-layout state e_0 (x) w is left in
  /// `state()`. After this the network's diagnostics (port_report, totals, values) describe w,
  /// and a transient slab from w starts at the steady state. Throws dg::InadmissibleState.
  void load(std::span<const real> w) const {
    expects(w.size() == n_, "NetworkSteady::load: size");
    net_.set_dt(2.0);
    expand(w, U_);
    net_.set_slab_start(U_);
  }
  [[nodiscard]] std::span<const real> state() const noexcept { return U_; }

  void residual(std::span<const real> w, std::span<const real> theta, std::span<real> G) const override {
    expects(G.size() == n_, "NetworkSteady::residual: size");
    apply(theta);
    load(w);
    net_.residual(U_, R_);
    restrict(R_, G);
    replace_rows(w, G);
  }

  void jacobian(std::span<const real> w, std::span<const real> theta, precond::NetworkMatrix& M) const override {
    apply(theta);
    load(w);
    net_.jacobian(U_, Jf_);
    const real l0 = cheb::lift_minus<N>()[0];
    std::vector<real> blk(nb * nb);
    for (std::size_t p = 0; p < pipe_off_.size(); ++p) {
      const auto& Lf = Jf_.pipe(static_cast<index_t>(p));
      auto& L = M.pipe(static_cast<index_t>(p));
      const index_t K = net_.pipe(p).elements();
      for (index_t e = 0; e < K; ++e) {
        restrict_pipe(Lf.diag(e), L.diag(e));
        for (std::size_t i = 0; i < bs; ++i) L.diag(e)[i * bs + i] -= l0;
        if (e > 0) coupling(Lf.lower(e), L.lower(e), blk);
        if (e + 1 < K) coupling(Lf.upper(e), L.upper(e), blk);
      }
    }
    const auto& st = net_.structure();
    for (std::size_t a = 0; a < st.attachments.size(); ++a) {
      const auto ai = static_cast<index_t>(a);
      const auto fin = Jf_.attach_in(ai), fout = Jf_.attach_out(ai);
      auto in = M.attach_in(ai), out = M.attach_out(ai);
      const std::size_t nf = 2 * n1;
      for (std::size_t r = 0; r < bs; ++r)
        for (std::size_t f = 0; f < 2; ++f) in[r * 2 + f] = fin[slab_index(r) * nf + f * n1];
      for (std::size_t f = 0; f < 2; ++f)
        for (std::size_t c = 0; c < bs; ++c) out[f * bs + c] = fout[(f * n1) * nb + slab_index(c)];
    }
    if (!structure_.nodes.empty()) {
      const auto bf = Jf_.border();
      auto bm = M.border();
      const auto nbf = static_cast<std::size_t>(Jf_.border_size()), nbm = static_cast<std::size_t>(M.border_size());
      const auto f0 = static_cast<std::size_t>(Jf_.node_offset(0)), m0 = static_cast<std::size_t>(M.node_offset(0));
      for (std::size_t j = 0; j < node_off_.size(); ++j) {
        if (node_off_[j] == npos) continue;
        const auto rj = net_.node(j).index;
        const std::size_t ofr = static_cast<std::size_t>(Jf_.node_offset(static_cast<index_t>(rj))) - f0;
        const std::size_t omr = static_cast<std::size_t>(M.node_offset(static_cast<index_t>(rj))) - m0;
        for (std::size_t k = 0; k < node_off_.size(); ++k) {
          if (node_off_[k] == npos) continue;
          const auto ck = net_.node(k).index;
          const std::size_t ofc = static_cast<std::size_t>(Jf_.node_offset(static_cast<index_t>(ck))) - f0;
          const std::size_t omc = static_cast<std::size_t>(M.node_offset(static_cast<index_t>(ck))) - m0;
          for (std::size_t f = 0; f < 2; ++f)
            for (std::size_t g = 0; g < 2; ++g) bm[(omr + f) * nbm + omc + g] = bf[(ofr + f * n1) * nbf + ofc + g * n1];
        }
        for (std::size_t f = 0; f < 2; ++f) bm[(omr + f) * nbm + omr + f] -= l0;
      }
    }
    replace_jacobian(w, M);
  }

  void parameter_jacobian(std::span<const real> w, std::span<const real> theta, index_t k,
                          std::span<real> col) const override {
    expects(k >= 0 && k < parameters() && col.size() == n_, "NetworkSteady::parameter_jacobian: index or size");
    apply(theta);
    load(w);
    opt_.columns[static_cast<std::size_t>(k)](U_, R_);
    restrict(R_, col);
    // The replaced rows do not depend on theta.
    for (std::size_t p = 0; p < pipe_off_.size(); ++p)
      if (!std::isnan(pipe_td_[p]))
        for (std::size_t e = 0; e < static_cast<std::size_t>(net_.pipe(p).elements()); ++e)
          std::fill_n(col.begin() + static_cast<std::ptrdiff_t>(pipe_off_[p] + (e * m + 2) * n1), n1, 0.0);
    for (std::size_t j = 0; j < node_off_.size(); ++j)
      if (!std::isnan(node_td_[j])) col[node_off_[j] + 1] = 0;
  }

  void magnitude(std::span<const real> w, std::span<real> U) const override {
    expects(U.size() == n_, "NetworkSteady::magnitude: size");
    load(w);
    std::vector<real> Uf(net_.size());
    net_.magnitude(Uf);
    restrict(Uf, U);
  }

  void residual_fields(std::span<index_t> field) const override {
    expects(field.size() == n_, "NetworkSteady::residual_fields: size");
    // ADR 0054 / D79: field c of the law over all pipe elements; node mass and energy rows in
    // the law's mass and energy fields (D87); the replaced temperature rows (kelvin) of
    // stagnant branches one field of their own, id m. The energy component is 2, as in the
    // replaced rows above.
    constexpr std::size_t energy = 2;
    const auto replaced = static_cast<index_t>(m);
    for (std::size_t p = 0; p < pipe_off_.size(); ++p) {
      const bool stag = !std::isnan(pipe_td_[p]);
      for (std::size_t e = 0; e < static_cast<std::size_t>(net_.pipe(p).elements()); ++e)
        for (std::size_t c = 0; c < m; ++c)
          std::fill_n(field.begin() + static_cast<std::ptrdiff_t>(pipe_off_[p] + (e * m + c) * n1), n1,
                      stag && c == energy ? replaced : static_cast<index_t>(c));
    }
    for (std::size_t j = 0; j < node_off_.size(); ++j)
      if (node_off_[j] != npos) {
        field[node_off_[j]] = 0;
        field[node_off_[j] + 1] = std::isnan(node_td_[j]) ? static_cast<index_t>(energy) : replaced;
      }
  }

  [[nodiscard]] long operation_count() const override {
    // A replaced row: the state at a CGL node (2 (N+1) per component), rho and rho e (about 8),
    // and the temperature function.
    const long rep = opt_.stagnant.empty() ? 0 : 2 * static_cast<long>(m * n1) + 8 + opt_.temperature_operation_count;
    return std::max(Net::operation_count(), rep);
  }

  /// ADR 0082 §3 at w: B from sigma_min of the D17-scaled Jacobian of this system (NaN if not
  /// evaluated), its dimension n (with the border rows) and the scaled residual s of this system
  /// at w; per declared branch the largest |u|, the bound as a velocity, and their ratio.
  [[nodiscard]] StagnationReport stagnation(std::span<const real> w, real sigma_min, real scaled_residual,
                                            std::size_t dimension) const {
    StagnationReport r;
    r.gamma_n = solver::rounding_bound(operation_count());
    r.sigma_min = sigma_min;
    r.scaled_residual = scaled_residual;
    r.dimension = dimension;
    r.factor = std::sqrt(static_cast<real>(n1)) * std::sqrt(static_cast<real>(dimension)) * r.gamma_n *
               (1 + scaled_residual) / sigma_min;
    if (!(sigma_min > 0) || !std::isfinite(r.factor)) r.factor = std::numeric_limits<real>::quiet_NaN();
    load(w);
    std::vector<real> Uf(net_.size());
    net_.magnitude(Uf);
    const auto& x = cheb::cgl_nodes<N>();
    const real B = r.factor;
    for (const auto& br : opt_.stagnant) {
      StagnationReport::Branch b;
      b.id = br.id;
      auto add = [&](real u, real bound_u) {
        b.max_velocity = std::max(b.max_velocity, std::abs(u));
        b.bound_velocity = std::min(b.bound_velocity, bound_u);
        b.ratio = std::max(b.ratio, std::abs(u) / bound_u);
      };
      for (const std::size_t p : br.pipes) {
        const auto& s = net_.pipe(p);
        for (std::size_t e = 0; e < static_cast<std::size_t>(s.elements()); ++e) {
          const real Uq1 = Uf[net_.pipe_offset(p) + e * nb + 1 * nc];
          for (std::size_t j = 0; j < n1; ++j) {
            const auto q = point(w, p, e, x[j]);
            add(q[1] / q[0], B * Uq1 / std::abs(q[0]));  // |q_1| / (B U_q1) = |u| / (B U_q1 / (A rho))
          }
        }
      }
      for (const std::size_t j : br.nodes) {
        const auto& nd = net_.node(j);
        const real rho = Uf[nd.offset], c = std::sqrt(Uf[nd.offset + n1] / rho);
        for (const auto& pr : net_.port_report(U_, j, 0)) add(pr.u, B * rho * c / pr.rho);
      }
      if (std::isnan(B)) b.ratio = b.bound_velocity = std::numeric_limits<real>::quiet_NaN();
      r.branches.push_back(std::move(b));
    }
    return r;
  }

  /// Junction counters of the network since the last reset (ADR 0088 §2.4): star solves with their
  /// iterations, port-kernel evaluations, rejected trials, solves at a limit; and, for a thermodynamics
  /// model with counters (GenericThermo), the inverse maps: evaluations by kind, iterations, forward EOS
  /// points, line-search failures, failures. They count every residual and Jacobian evaluation of the
  /// solve (a residual evaluation is a function of its argument; the counters are not read by it).
  [[nodiscard]] const auto& star_statistics() const noexcept { return net_.star_statistics(); }
  void reset_junction_statistics() {
    net_.reset_star_statistics();
    if constexpr (requires { net_.thermo().reset_stats(); }) net_.thermo().reset_stats();
  }
  /// One line per counter group, for the drivers' reports.
  [[nodiscard]] std::string junction_report() const {
    const auto& s = net_.star_statistics();
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "star solves %ld (iterations %ld, mean %.2f, max %ld; port evaluations %ld, rejected trials %ld, "
                  "after an accepted iterate %ld; at a limit %ld, failed %ld)",
                  s.solves, s.iterations, s.mean_iterations(), s.max_iterations, s.evaluations, s.rejected,
                  s.after_accept, s.at_limit, s.failed);
    std::string r = buf;
    if constexpr (requires { net_.thermo().stats(); }) {
      const auto& ms = net_.thermo().stats();
      std::snprintf(buf, sizeof buf,
                    "; inverse maps: e(rho,p) %llu, rho(p,h) %llu, (rho,e)(p,s) %llu, stagnation %llu evaluations; "
                    "%llu iterating calls, %llu Newton steps (mean %.2f, max %d); %llu forward EOS points; "
                    "%llu line-search failures; %llu failures",
                    static_cast<unsigned long long>(ms.by_kind[0]), static_cast<unsigned long long>(ms.by_kind[1]),
                    static_cast<unsigned long long>(ms.by_kind[2]), static_cast<unsigned long long>(ms.by_kind[3]),
                    static_cast<unsigned long long>(ms.calls), static_cast<unsigned long long>(ms.iterations),
                    ms.mean(), ms.max_iterations, static_cast<unsigned long long>(ms.eos_points),
                    static_cast<unsigned long long>(ms.line_search_failures),
                    static_cast<unsigned long long>(ms.failures));
      r += buf;
    }
    return r;
  }

  /// The rows of w replaced under ADR 0070 §3 (pipe energy rows, node temperature rows), with the
  /// index of their branch in `options().stagnant`.
  /// ADR 0091 §3: mass flow and the ports of the declared branch b at w.
  void branch_figures(std::span<const real> w, std::size_t b, BranchCertificate& out) const {
    const auto& br = opt_.stagnant[b];
    const auto& x = cheb::cgl_nodes<N>();
    out.mass_flow = 0;
    for (const std::size_t p : br.pipes)
      for (std::size_t e = 0; e < static_cast<std::size_t>(net_.pipe(p).elements()); ++e)
        for (const real xi : x) {
          const real q1 = point(w, p, e, xi)[1];
          if (std::abs(q1) > std::abs(out.mass_flow)) out.mass_flow = q1;
        }
    for (const std::size_t p : br.pipes)
      for (const bool start : {true, false}) {
        const std::size_t c = start ? net_.network().pipes[p].conn_start : net_.network().pipes[p].conn_end;
        if (c == static_cast<std::size_t>(-1)) continue;
        const std::size_t j = net_.network().connections[c].node;
        PortFigures f;
        f.pipe = net_.network().pipes[p].name;
        f.node = net_.network().nodes[j].name;
        f.pipe_start = start;
        const std::size_t e = start ? 0 : static_cast<std::size_t>(net_.pipe(p).elements()) - 1;
        const real xi = start ? -1.0 : 1.0;
        const auto q = point(w, p, e, xi);
        const real A = net_.pipe(p).fields_at(static_cast<index_t>(e), xi)[0];
        const real rho = q[0] / A, rhoe = (q[2] - 0.5 * q[1] * q[1] / q[0]) / A;
        f.T_pipe = opt_.temperature(rho, rhoe)[0];
        f.mass_flow = start ? q[1] : -q[1];
        real h_pipe = nan(), h_node = nan();
        if constexpr (requires { net_.thermo().pressure(rho, rhoe); net_.thermo().enthalpy(rho, rhoe); })
          h_pipe = net_.thermo().enthalpy(rho, net_.thermo().pressure(rho, rhoe));
        if (node_off_[j] != npos) {
          const real rn = w[node_off_[j]], en = w[node_off_[j] + 1];
          f.T_node = opt_.temperature(rn, en)[0];
          if constexpr (requires { net_.thermo().pressure(rn, en); net_.thermo().enthalpy(rn, en); })
            h_node = net_.thermo().enthalpy(rn, net_.thermo().pressure(rn, en));
        } else {
          const auto it = net_.network().nodes[j].params.find("T");
          if (it != net_.network().nodes[j].params.end()) f.T_node = it->second.value(0);
        }
        f.power = f.mass_flow * (h_node - h_pipe);
        out.ports.push_back(std::move(f));
      }
  }

  [[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> replaced_rows() const {
    std::vector<std::pair<std::size_t, std::size_t>> out;
    for (std::size_t b = 0; b < opt_.stagnant.size(); ++b) {
      for (const std::size_t p : opt_.stagnant[b].pipes)
        for (std::size_t e = 0; e < static_cast<std::size_t>(net_.pipe(p).elements()); ++e)
          for (std::size_t a = 0; a < n1; ++a) out.emplace_back(pipe_off_[p] + (e * m + 2) * n1 + a, b);
      for (const std::size_t j : opt_.stagnant[b].nodes) out.emplace_back(node_off_[j] + 1, b);
    }
    std::sort(out.begin(), out.end());
    return out;
  }

  /// ADR 0082 §1 at w, with the borders, parameters and multipliers of the solve. With at least
  /// one declared branch the status is certified only if all four tests pass at w:
  ///   (a) the certificate test of D24 §6 on the *unmodified* steady residual (ADR 0070 §4), by
  ///       rows (ADR 0091 §2): s_u,i <= 1 on every row that is not replaced, s_u,i <= b_i on a
  ///       replaced row, b_i from the solved system's LU factors of (c); not available (no
  ///       regular rank, b_i not finite or b_i gamma_n,u >= 1) fails;
  ///   (b) the same test on this (solved, replaced) system;
  ///   (c) the rank check of D26 §5 (SteadyDriver::rank_check) of this system: evaluated (D49)
  ///       and regular (ADR 0070 §5);
  ///   (d) the stagnation bound of every declared branch (stagnation(), ADR 0082 §3).
  /// (b) is the driver's probe (one default solve on a copy, certified iff it returns at the
  /// initial guess). (a) is one residual evaluation of the unmodified system and its Jacobian
  /// rows (no solve: its Jacobian is singular in the branch temperature). w is not changed. `solved_borders` (default: `borders`) and `solved_multipliers` are those of the
  /// solved system, whose invariants can differ (a declared branch fixes its enthalpy, so the
  /// energy total is not an invariant of it). Without declared branches this is the driver's
  /// certify (repeated default solves, which change w) and nothing else. A state at which the
  /// residual is not defined (dg::InadmissibleState, D19) has no certificate: not_certified
  /// with no solve (calls = 0), so the results file writes max_scaled_residual null (D48).
  [[nodiscard]] NetworkCertificate certify(solver::Context& ctx, std::span<real> w, std::vector<Border> borders = {},
                                           std::vector<Parameter> params = {},
                                           std::span<const real> multipliers = {},
                                           std::optional<std::vector<Border>> solved_borders = std::nullopt,
                                           std::span<const real> solved_multipliers = {}) const {
    NetworkSteadyOptions plain = opt_;
    plain.stagnant.clear();
    const NetworkSteady unmodified(net_, std::move(plain));
    NetworkCertificate r;
    auto& c = r.certificate;
    auto inadmissible = [&](const dg::InadmissibleState& e) {
      c = Certificate{};
      c.status = Status::not_certified;
      c.max_scaled_residual = std::numeric_limits<real>::quiet_NaN();
      c.message = std::string("no certificate: the residual is not defined at the state (") + e.what() + ")";
    };
    if (opt_.stagnant.empty()) {
      try {
        SteadyDriver drv(ctx, unmodified, std::move(borders), std::move(params));
        if (!multipliers.empty()) drv.set_multipliers(multipliers);
        c = drv.certify(w);
        r.unmodified = c;
      } catch (const dg::InadmissibleState& e) {
        inadmissible(e);
      }
      return r;
    }
    std::vector<Border> sb = solved_borders ? std::move(*solved_borders) : borders;
    const std::span<const real> sm = solved_borders ? solved_multipliers : multipliers;
    const std::size_t dim = n_ + sb.size();
    try {
      SteadyDriver da(ctx, unmodified, std::move(borders), params);
      if (!multipliers.empty()) da.set_multipliers(multipliers);
      SteadyDriver db(ctx, *this, std::move(sb), std::move(params));
      if (!sm.empty()) db.set_multipliers(sm);
      r.solved = db.probe(w);
      const auto rr = replaced_rows();
      RankOptions ro{.refine = opt_.rank_refine};
      ro.unmodified = &da;
      for (const auto& [row, br] : rr) ro.replaced_rows.push_back(row);
      r.rank = db.rank_check(w, false, ro);
      // (a), ADR 0091 §2: by rows, from one residual evaluation of the unmodified system.
      const std::vector<real> su = da.scaled_residual_rows(w);
      std::vector<bool> is_replaced(su.size(), false);
      for (std::size_t k = 0; k < rr.size(); ++k) {
        const auto& rb = r.rank.replaced[k];
        ReplacedRowReport q;
        q.row = rr[k].first;
        q.branch = rr[k].second;
        q.branch_id = opt_.stagnant[q.branch].id;
        q.scaled_residual = su[q.row];
        q.bound = rb.bound;
        q.available = rb.available;
        q.ratio = rb.available ? q.scaled_residual / rb.bound : std::numeric_limits<real>::quiet_NaN();
        q.y_max = rb.y_max;
        q.y_max_index = rb.y_max_index;
        q.y_residual = rb.y_residual;
        is_replaced[q.row] = true;
        r.replaced.push_back(std::move(q));
      }
      for (std::size_t i = 0; i < su.size(); ++i)
        if (!is_replaced[i])  // a NaN row fails (a): std::max would keep the old value
          r.unreplaced_max = std::isnan(su[i]) ? std::numeric_limits<real>::infinity() : std::max(r.unreplaced_max, su[i]);
      const real est = r.rank.regular() ? 1 + std::sqrt(static_cast<real>(dim)) * (1 + r.solved.max_scaled_residual) /
                                                 r.rank.sigma_min_lower
                                        : std::numeric_limits<real>::quiet_NaN();
      for (std::size_t b = 0; b < opt_.stagnant.size(); ++b) {
        BranchCertificate bc;
        bc.id = opt_.stagnant[b].id;
        bc.estimate = est;
        bool first = true;
        for (const auto& q : r.replaced) {
          if (q.branch != b) continue;
          if (first || !(q.scaled_residual <= bc.max_scaled_residual)) {
            bc.max_scaled_residual = q.scaled_residual;
            bc.row = q.row;
            bc.bound = q.bound;
            bc.ratio = q.ratio;
            first = false;
          }
          if (q.available && !(q.ratio <= bc.max_ratio)) {  // NaN max_ratio: first available row
            if (std::isnan(bc.max_ratio) || q.ratio > bc.max_ratio) {
              bc.max_ratio = q.ratio;
              bc.max_ratio_row = q.row;
            }
          }
        }
        branch_figures(w, b, bc);
        r.branches.push_back(std::move(bc));
      }
      r.test_a = r.rank.regular() && r.unreplaced_max <= 1 &&
                 std::all_of(r.replaced.begin(), r.replaced.end(), [](const ReplacedRowReport& q) { return q.passes(); });
      r.unmodified.status = r.test_a ? Status::certified : Status::not_certified;
      r.unmodified.calls = 0;
      r.unmodified.bound = 0;
      r.unmodified.max_scaled_residual = su.empty() ? 0 : *std::max_element(su.begin(), su.end());
      r.unmodified.message = "no solve (ADR 0091): rows not replaced max s " + std::to_string(r.unreplaced_max) +
                             "; replaced rows " + std::to_string(r.replaced.size());
      // ADR 0089 §4.3: B uses sigma~_min - delta and exists only for a regular outcome.
      r.stagnation = stagnation(w, r.rank.regular() ? r.rank.sigma_min_lower : std::numeric_limits<real>::quiet_NaN(),
                                r.solved.max_scaled_residual, dim);
    } catch (const dg::InadmissibleState& e) {
      inadmissible(e);
      return r;
    }
    r.rank_regular = r.rank.regular();
    // The conjunction; the figures of (a) (scaled residual, multipliers, pivots) are reported.
    c = r.unmodified;
    c.calls = r.unmodified.calls + r.solved.calls;
    c.counts.add(r.solved.counts);
    c.message = "(a) unmodified: " + r.unmodified.message + "; (b) solved: " + r.solved.message;
    bool ok = true;
    auto reject = [&](const std::string& why) {
      ok = false;
      c.message += "; FAILED " + why;
    };
    if (r.unmodified.status != Status::certified)
      reject("(a) the certificate test of the unmodified residual: a row that is not replaced above 1, or a "
             "replaced row above its bound b_i or without one (ADR 0091 §2)");
    if (r.solved.status != Status::certified)
      reject("(b) the certificate test of the solved system (ADR 0082 §1)");
    if (!r.rank.evaluated) reject("(c) rank of the solved system not evaluated (D49, ADR 0089 §1, ADR 0070 §5)");
    else if (r.rank.deficient) reject("(c) the solved system is rank deficient (ADR 0070 §5)");
    if (!r.stagnation.available())
      reject("(d) the stagnation bound is not available (rank not regular, B not finite, or B >= 1; "
             "ADR 0082 §6)");
    else if (!r.stagnation.stagnant())
      reject("(d) a declared stagnant branch carries flow above its bound (ADR 0070 §6, ADR 0082 §3)");
    c.status = ok ? Status::certified : Status::not_certified;
    return r;
  }

  /// Conserved state of pipe p, element e, at xi from w.
  [[nodiscard]] std::array<real, m> point(std::span<const real> w, std::size_t p, std::size_t e, real xi) const {
    const auto Tb = basis(xi);
    std::array<real, m> q{};
    const std::size_t o = pipe_off_[p] + e * bs;
    for (std::size_t c = 0; c < m; ++c)
      for (std::size_t a = 0; a < n1; ++a) q[c] += w[o + c * n1 + a] * Tb[a];
    return q;
  }

private:
  static real nan() { return std::numeric_limits<real>::quiet_NaN(); }
  template <class Nd>
  static const char* jct_model_name(const Nd& nd) {
    return to_string(nd.model);
  }
  /// Index in a slab element block of steady index r = c n1 + a (tau-coefficient b = 0).
  static std::size_t slab_index(std::size_t r) { return (r / n1) * nc + r % n1; }
  /// Chebyshev polynomials T_0..T_N at xi.
  static std::array<real, n1> basis(real xi) {
    std::array<real, n1> T{};
    T[0] = 1;
    if (n1 > 1) T[1] = xi;
    for (std::size_t a = 2; a < n1; ++a) T[a] = 2 * xi * T[a - 1] - T[a - 2];
    return T;
  }

  void apply(std::span<const real> theta) const {
    if (opt_.set_parameters) opt_.set_parameters(theta);
  }

public:
  /// out <- T_0 entries of a slab-layout vector R of the network (rows or unknowns).
  void restrict(std::span<const real> R, std::span<real> out) const {
    for (std::size_t p = 0; p < pipe_off_.size(); ++p) {
      const std::size_t K = static_cast<std::size_t>(net_.pipe(p).elements()), o = net_.pipe_offset(p);
      for (std::size_t e = 0; e < K; ++e)
        for (std::size_t r = 0; r < bs; ++r) out[pipe_off_[p] + e * bs + r] = R[o + e * nb + slab_index(r)];
    }
    for (std::size_t j = 0; j < node_off_.size(); ++j)
      if (node_off_[j] != npos) {
        const std::size_t o = net_.node(j).offset;
        out[node_off_[j]] = R[o];
        out[node_off_[j] + 1] = R[o + n1];
      }
  }

private:

  static void restrict_pipe(std::span<const real> full, std::span<real> out) {
    for (std::size_t r = 0; r < bs; ++r)
      for (std::size_t c = 0; c < bs; ++c) out[r * bs + c] = full[slab_index(r) * nb + slab_index(c)];
  }
  static void coupling(const precond::LowRank& full, precond::LowRank& out, std::vector<real>& blk) {
    expects(out.rank() == static_cast<index_t>(bs), "NetworkSteady: dense couplings expected");
    std::fill(blk.begin(), blk.end(), 0.0);
    full.add_to_dense(blk, static_cast<index_t>(nb));
    auto L = out.left();
    std::fill(L.begin(), L.end(), 0.0);
    for (std::size_t i = 0; i < bs; ++i) L[i * bs + i] = 1.0;
    restrict_pipe(blk, out.right());
  }

  /// Rows of the replaced energy equations (ADR 0070 §3): row a of element e is the
  /// Chebyshev coefficient a of the degree-N interpolant of T(q) - T_d at the CGL nodes, so the
  /// row of coefficient a is paired with the energy unknown of coefficient a (for a uniform
  /// state its Jacobian block is dT/d(q_2) times the identity) and the pseudo-time term of the
  /// continuation acts on it as on a conservation row.
  void replace_rows(std::span<const real> w, std::span<real> G) const {
    const auto& x = cheb::cgl_nodes<N>();
    const auto& W = cheb::values_to_coeffs_matrix<N>();
    for (std::size_t p = 0; p < pipe_off_.size(); ++p) {
      if (std::isnan(pipe_td_[p])) continue;
      for (std::size_t e = 0; e < static_cast<std::size_t>(net_.pipe(p).elements()); ++e) {
        std::array<real, n1> d{};
        for (std::size_t j = 0; j < n1; ++j) d[j] = pipe_temperature(w, p, e, x[j]).T - pipe_td_[p];
        for (std::size_t a = 0; a < n1; ++a) {
          real s = 0;
          for (std::size_t j = 0; j < n1; ++j) s += W(a, j) * d[j];
          G[pipe_off_[p] + (e * m + 2) * n1 + a] = s;
        }
      }
    }
    for (std::size_t j = 0; j < node_off_.size(); ++j)
      if (!std::isnan(node_td_[j])) {
        const auto T = opt_.temperature(w[node_off_[j]], w[node_off_[j] + 1]);
        G[node_off_[j] + 1] = T[0] - node_td_[j];
      }
  }

  struct PointT {
    real T = 0;
    std::array<real, m> dq{};  ///< dT/dq_c
    std::array<real, n1> basis{};
  };
  [[nodiscard]] PointT pipe_temperature(std::span<const real> w, std::size_t p, std::size_t e, real xi) const {
    PointT r;
    r.basis = basis(xi);
    const auto q = point(w, p, e, xi);
    const real A = net_.pipe(p).fields_at(static_cast<index_t>(e), xi)[0];
    const real rho = q[0] / A, rhoe = (q[2] - 0.5 * q[1] * q[1] / q[0]) / A;
    const auto T = opt_.temperature(rho, rhoe);
    r.T = T[0];
    // d rho / dq = (1/A, 0, 0); d rho e / dq = (q1^2 / (2 q0^2), -q1 / q0, 1) / A.
    r.dq = {(T[1] + T[2] * 0.5 * q[1] * q[1] / (q[0] * q[0])) / A, -T[2] * q[1] / (q[0] * A), T[2] / A};
    return r;
  }

  void replace_jacobian(std::span<const real> w, precond::NetworkMatrix& M) const {
    const auto& x = cheb::cgl_nodes<N>();
    const auto& st = structure_;
    for (std::size_t p = 0; p < pipe_off_.size(); ++p) {
      if (std::isnan(pipe_td_[p])) continue;
      auto& L = M.pipe(static_cast<index_t>(p));
      const index_t K = net_.pipe(p).elements();
      for (index_t e = 0; e < K; ++e) {
        auto D = L.diag(e);
        auto zero_rows = [](std::span<real> blk, std::size_t cols) {
          for (std::size_t j = 0; j < n1; ++j) std::fill_n(blk.begin() + static_cast<std::ptrdiff_t>((2 * n1 + j) * cols), cols, 0.0);
        };
        zero_rows(D, bs);
        if (e > 0) zero_rows(L.lower(e).right(), bs);  // left = I: the block is `right`
        if (e + 1 < K) zero_rows(L.upper(e).right(), bs);
        for (std::size_t a = 0; a < st.attachments.size(); ++a) {
          const auto& at = st.attachments[a];
          const index_t ea = at.end == precond::PipeEnd::left ? 0 : K - 1;
          if (static_cast<std::size_t>(at.pipe) == p && ea == e) zero_rows(M.attach_in(static_cast<index_t>(a)), 2);
        }
        const auto& W = cheb::values_to_coeffs_matrix<N>();
        for (std::size_t j = 0; j < n1; ++j) {
          const auto t = pipe_temperature(w, p, static_cast<std::size_t>(e), x[j]);
          for (std::size_t r = 0; r < n1; ++r)
            for (std::size_t c = 0; c < m; ++c)
              for (std::size_t a = 0; a < n1; ++a) D[(2 * n1 + r) * bs + c * n1 + a] += W(r, j) * t.dq[c] * t.basis[a];
        }
      }
    }
    if (structure_.nodes.empty()) return;
    auto bm = M.border();
    const auto nbm = static_cast<std::size_t>(M.border_size());
    const auto m0 = static_cast<std::size_t>(M.node_offset(0));
    const std::size_t nnodes = 2 * structure_.nodes.size();  // node columns of the border
    for (std::size_t j = 0; j < node_off_.size(); ++j) {
      if (std::isnan(node_td_[j])) continue;
      const auto idx = net_.node(j).index;
      const std::size_t o = static_cast<std::size_t>(M.node_offset(static_cast<index_t>(idx))) - m0;
      std::fill_n(bm.begin() + static_cast<std::ptrdiff_t>((o + 1) * nbm), nnodes, 0.0);
      for (std::size_t a = 0; a < st.attachments.size(); ++a)
        if (static_cast<std::size_t>(st.attachments[a].node) == idx) {
          auto out = M.attach_out(static_cast<index_t>(a));
          std::fill_n(out.begin() + static_cast<std::ptrdiff_t>(bs), bs, 0.0);
        }
      const auto T = opt_.temperature(w[node_off_[j]], w[node_off_[j] + 1]);
      bm[(o + 1) * nbm + o] = T[1];
      bm[(o + 1) * nbm + o + 1] = T[2];
    }
  }

  Net& net_;
  NetworkSteadyOptions opt_;
  precond::NetworkStructure structure_;
  std::vector<std::size_t> pipe_off_, node_off_;
  std::vector<real> pipe_td_, node_td_;
  std::size_t n_ = 0;
  mutable precond::NetworkMatrix Jf_;
  mutable std::vector<real> U_, R_;
};

/// Column of the D33 loss coefficient k_in (`out` false) or k_out (`out` true) of a connection
/// of the network (EulerNetwork::loss_derivative). `net` must outlive the returned function.
template <class Net>
[[nodiscard]] NetworkParameterColumn network_loss_column(Net& net, std::size_t connection, bool out) {
  return [&net, connection, out](std::span<const real> U, std::span<real> dR) {
    std::vector<real> other(dR.size());
    if (out)
      net.loss_derivative(U, connection, other, dR);
    else
      net.loss_derivative(U, connection, dR, other);
  };
}

/// Column of a loss coefficient that sets both k_in and k_out of a connection (the `k=` of a
/// port): the sum of the two columns of loss_derivative.
template <class Net>
[[nodiscard]] NetworkParameterColumn network_loss_column(Net& net, std::size_t connection) {
  return [&net, connection](std::span<const real> U, std::span<real> dR) {
    std::vector<real> other(dR.size());
    net.loss_derivative(U, connection, dR, other);
    for (std::size_t i = 0; i < dR.size(); ++i) dR[i] += other[i];
  };
}

/// NetworkSteadyOptions::set_parameters for port loss coefficients (D83): theta_k sets k_in and
/// k_out of connections[k] through EulerNetwork::set_port_loss, on the one network (ADR 0083 §4).
/// `net` must outlive the returned function.
template <class Net>
[[nodiscard]] std::function<void(std::span<const real>)> network_loss_setter(Net& net,
                                                                            std::vector<std::size_t> connections) {
  return [&net, c = std::move(connections)](std::span<const real> theta) {
    expects(theta.size() >= c.size(), "network_loss_setter: one theta per connection");
    for (std::size_t k = 0; k < c.size(); ++k) net.set_port_loss(c[k], theta[k], theta[k]);
  };
}

/// Column of class C parameter k of the pipe laws (dg::EulerSourceLaw::Parameters; P1):
/// EulerNetwork::parameter_derivative. The law reads theta from its own storage, which the
/// caller's set_parameters writes. `net` must outlive the returned function.
template <class Net>
[[nodiscard]] NetworkParameterColumn network_source_column(Net& net, int k) {
  return [&net, k](std::span<const real> U, std::span<real> dR) { net.parameter_derivative(U, k, dR); };
}

}  // namespace stdg::steady
