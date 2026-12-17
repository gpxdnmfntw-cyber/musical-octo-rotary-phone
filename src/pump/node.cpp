// Pump volume node: port data from a built network (WP-PUMP, #82).

#include "stdg/pump/node.hpp"

#include "stdg/cheb/runtime.hpp"

namespace stdg::pump {

PortData port_from_connection(const net::Network& net, std::size_t connection) {
  expects(connection < net.connections.size(), "port_from_connection: bad connection index");
  const net::Connection& c = net.connections[connection];
  const net::Pipe& p = net.pipes[c.pipe];
  const std::size_t local = c.end == net::End::start ? 0 : p.num_elements() - 1;
  const real xi = c.end == net::End::start ? -1.0 : 1.0;
  PortData d;
  d.area = cheb::eval(p.mesh.coeffs(p.mesh.area, local), xi);
  d.outward_sign = c.outward_sign;
  d.k_in = c.k_in;
  d.k_out = c.k_out;
  return d;
}

}  // namespace stdg::pump
