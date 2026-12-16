#pragma once
// Abstract, physics-agnostic interfaces through which nodes (junctions, 0D volumes, boundary
// components, pumps) contribute to the slab residual (WP L1-C, issue #45). L1-B/L1-E (single-
// phase Euler) implement them; the n-phase layers L6+ re-implement them without any change
// to the network code.
//
// A *trace* is the space-time trace of a pipe's state at a pipe end over the slab: a vector
// of m (Nt+1) numbers, the Chebyshev coefficients in the slab time tau in [-1,1] of each of
// the m state variables at xi = -1 (pipe start) or xi = +1 (pipe end), laid out
// [variable][time degree]. The meaning of the m variables is the physics' business. A
// node's own unknowns are `num_fields` series of the same time degree, [field][time degree].
//
// Division of labour (T1 Prop. 5.2, T6): the pipe's face fluctuation needs a *ghost* state
// across the end; the node supplies it (boundary component: from the prescribed data and the
// interior trace; junction: from the node unknowns and all traces) and adds algebraic or ODE
// balances for its own unknowns (junction pressure, volume mass/energy). The residual of
// the pipe element adjacent to the end is built by the pipe code from the ghost trace.

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "stdg/net/network.hpp"

namespace stdg::net {

struct NodeContext {
  const Network* net = nullptr;
  std::size_t node = 0;
  real t_begin = 0.0, t_end = 0.0;  ///< slab window; tau = (2t - t_begin - t_end)/(t_end - t_begin)
  int time_degree = 0;
  /// The state of the node at the previous slab end (ODE nodes: volumes), [field][one value
  /// per field]; empty if the node has no history.
  std::span<const real> previous;
  [[nodiscard]] const Node& n() const { return net->nodes[node]; }
  /// Coefficients of a prescribed series on the slab window (time_degree+1 entries).
  void series(const TimeSeries& s, std::span<real> out) const {
    s.project(t_begin, t_end, out);
  }
};

/// Dense row-major Jacobian blocks of a node contribution, sized by the caller.
struct NodeJacobian {
  /// d ghost[c] / d interior[j] for connection slot c and interior trace slot j:
  /// ghost_wrt_interior[c][j] has size ghost_size x interior_size (row-major).
  std::vector<std::vector<std::vector<real>>> ghost_wrt_interior;
  /// d ghost[c] / d node unknowns: size ghost_size x node_size.
  std::vector<std::vector<real>> ghost_wrt_node;
  /// d node residual / d interior[j]: size node_size x interior_size.
  std::vector<std::vector<real>> node_res_wrt_interior;
  /// d node residual / d node unknowns: node_size x node_size.
  std::vector<real> node_res_wrt_node;
};

class NodeCondition {
public:
  virtual ~NodeCondition() = default;

  /// Number of scalar unknown fields of the node (0 for pure boundary conditions).
  [[nodiscard]] virtual std::size_t num_fields() const = 0;

  /// Ghost trace seen by the pipe end in `slot`, from the interior traces of all
  /// connections of the node and the node unknowns. `interior[c]` is the trace at slot c.
  virtual void ghost_trace(const NodeContext& ctx,
                           std::span<const std::span<const real>> interior,
                           std::span<const real> node_unknowns, std::size_t slot,
                           std::span<real> ghost) const = 0;

  /// Residual of the node's own unknowns (size num_fields()*(time_degree+1)); a node with
  /// no unknowns writes nothing.
  virtual void node_residual(const NodeContext& ctx,
                             std::span<const std::span<const real>> interior,
                             std::span<const real> node_unknowns, std::span<real> out) const = 0;

  /// Exact Jacobian blocks (optional; the line solve needs them, matrix-free JFNK does not).
  [[nodiscard]] virtual bool has_jacobian() const { return false; }
  virtual void jacobian(const NodeContext&, std::span<const std::span<const real>>,
                        std::span<const real>, NodeJacobian&) const {
    throw contract_violation("NodeCondition::jacobian: not implemented by this condition");
  }
};

/// Creates the condition of a node (dispatch on NodeKind and parameters).
class ConditionFactory {
public:
  virtual ~ConditionFactory() = default;
  [[nodiscard]] virtual std::unique_ptr<NodeCondition> make(const Network& net,
                                                            std::size_t node) const = 0;
};

/// One condition per node of a network, plus the matching LayoutOptions::node_fields.
class ConditionSet {
public:
  ConditionSet(const Network& net, const ConditionFactory& factory);
  [[nodiscard]] const NodeCondition& at(std::size_t node) const { return *conds_[node]; }
  [[nodiscard]] std::vector<std::size_t> node_fields() const;
  [[nodiscard]] std::size_t size() const { return conds_.size(); }

private:
  std::vector<std::unique_ptr<NodeCondition>> conds_;
};

}  // namespace stdg::net
