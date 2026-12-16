// Global unknown layout, node conditions, valve law (WP L1-C, issue #45).

#include <algorithm>
#include <cmath>

#include "stdg/net/interfaces.hpp"
#include "stdg/net/network.hpp"

namespace stdg::net {

real Valve::loss(real fraction) const {
  const real f = std::clamp(fraction, 0.0, 1.0);
  return k_open + (k_closed - k_open) * (1.0 - f) * (1.0 - f);
}

Layout make_layout(const Network& net, const LayoutOptions& opt) {
  expects(opt.vars_per_point >= 1, "layout: vars_per_point >= 1");
  expects(opt.time_degree >= 0, "layout: time_degree >= 0");
  expects(opt.node_fields.empty() || opt.node_fields.size() == net.nodes.size(),
          "layout: node_fields must be empty or have one entry per node");
  const std::size_t nt = static_cast<std::size_t>(opt.time_degree) + 1;
  Layout L;
  std::size_t off = 0;
  for (const auto& p : net.pipes) {
    const std::size_t b = opt.vars_per_point * nt * p.mesh.n();
    L.block_size.push_back(b);
    L.pipe_offset.push_back(off);
    L.pipe_size.push_back(b * p.num_elements());
    off += b * p.num_elements();
  }
  L.pipe_total = off;
  for (std::size_t n = 0; n < net.nodes.size(); ++n) {
    const std::size_t sz = (opt.node_fields.empty() ? 0 : opt.node_fields[n]) * nt;
    L.node_offset.push_back(off);
    L.node_size.push_back(sz);
    off += sz;
    for (std::size_t c : net.nodes[n].connections) {
      const Connection& cn = net.connections[c];
      const Pipe& p = net.pipes[cn.pipe];
      BorderCoupling bc;
      bc.node = n;
      bc.pipe = cn.pipe;
      bc.connection = c;
      bc.end = cn.end;
      bc.local_element = cn.end == End::start ? 0 : p.num_elements() - 1;
      bc.element = p.first_element + bc.local_element;
      L.couplings.push_back(bc);
    }
  }
  L.total = off;
  L.border_total = off - L.pipe_total;
  return L;
}

std::size_t Layout::element_offset_global(const Network& net, std::size_t global) const {
  std::size_t p = 0, e = 0;
  net.locate_element(global, p, e);
  return pipe_offset[p] + e * block_size[p];
}

ConditionSet::ConditionSet(const Network& net, const ConditionFactory& factory) {
  for (std::size_t n = 0; n < net.nodes.size(); ++n) {
    conds_.push_back(factory.make(net, n));
    expects(conds_.back() != nullptr, "ConditionFactory returned a null condition");
  }
}

std::vector<std::size_t> ConditionSet::node_fields() const {
  std::vector<std::size_t> f;
  for (const auto& c : conds_) f.push_back(c->num_fields());
  return f;
}

}  // namespace stdg::net
