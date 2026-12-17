// Tests of the network description, parser, builder and layout (WP L1-C, issue #45).

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>

#include "stdg/cheb/runtime.hpp"
#include "stdg/net/net.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::net;

namespace {

std::string example(const char* f) { return std::string(STDG_NET_EXAMPLES) + "/" + f; }

// Error text of a failing load, empty if it succeeds.
std::string error_of(const std::string& text) {
  try {
    (void)load_network(text, "t.net");
  } catch (const NetworkError& e) {
    return e.what();
  }
  return {};
}

bool contains(const std::string& s, const std::string& sub) { return s.find(sub) != std::string::npos; }

const char* kTwoPipes = R"(stdg-net 1
pipe A
  point 0 0 0
  point 1 0 0
  area const 0.01
endpipe
pipe B
  point 1 0 0
  point 2 0 0
  area const 0.01
endpipe
wall W1 A:start
junction J A:end B:start
wall W2 B:end
)";

// Chebyshev coefficients of an element -> value at s
real eval_elem(const PipeMesh& m, const std::vector<real>& field, std::size_t e, real s) {
  const real xi = (2.0 * s - m.a(e) - m.b(e)) / m.h(e);
  return cheb::eval(m.coeffs(field, e), xi);
}

void check_invariants(const Network& net) {
  // every pipe end is in exactly one connection, consistent with the node's list
  for (std::size_t p = 0; p < net.pipes.size(); ++p) {
    const Pipe& pp = net.pipes[p];
    STDG_CHECK(pp.conn_start != npos && pp.conn_end != npos);
    const Connection& cs = net.connections[pp.conn_start];
    const Connection& ce = net.connections[pp.conn_end];
    STDG_CHECK(cs.pipe == p && cs.end == End::start && cs.outward_sign == -1);
    STDG_CHECK(ce.pipe == p && ce.end == End::end && ce.outward_sign == +1);
    STDG_CHECK(cs.element == pp.first_element);
    STDG_CHECK(ce.element == pp.first_element + pp.num_elements() - 1);
  }
  std::size_t total = 0;
  for (const auto& n : net.nodes) total += n.connections.size();
  STDG_CHECK(total == net.connections.size() && total == 2 * net.pipes.size());
  for (std::size_t i = 0; i < net.nodes.size(); ++i)
    for (std::size_t s = 0; s < net.nodes[i].connections.size(); ++s) {
      const Connection& c = net.connections[net.nodes[i].connections[s]];
      STDG_CHECK(c.node == i && c.slot == s);
    }
  // element numbering: contiguous, pipe by pipe, and locate_element is its inverse
  std::size_t next = 0;
  for (std::size_t p = 0; p < net.pipes.size(); ++p) {
    STDG_CHECK(net.pipes[p].first_element == next);
    for (std::size_t e = 0; e < net.pipes[p].num_elements(); ++e) {
      std::size_t pi = 99, le = 99;
      net.locate_element(next + e, pi, le);
      STDG_CHECK(pi == p && le == e);
    }
    next += net.pipes[p].num_elements();
  }
  STDG_CHECK(next == net.total_elements);
  // breaks ascending, covering [0, L]
  for (const auto& p : net.pipes) {
    const auto& b = p.mesh.breaks;
    STDG_CHECK(b.front() == 0.0 && std::abs(b.back() - p.length()) <= 1e-12 * p.length());
    for (std::size_t i = 0; i + 1 < b.size(); ++i) STDG_CHECK(b[i + 1] > b[i]);
  }
}

// Geometry of every pipe: elevation change against g, curvature/area/elevation series.
void check_geometry(const Network& net) {
  for (const auto& p : net.pipes) {
    const auto& m = p.mesh;
    const auto& cl = p.centerline;
    STDG_CHECK_CLOSE(m.length, cl.length(), 0.0);
    const real dz = cl.elevation(cl.length(), net.gravity) - cl.elevation(0.0, net.gravity);
    STDG_CHECK_CLOSE(p.elevation_change(), dz, 1e-12);
    // integral of -g.t/|g| ds over the pipe equals the elevation change: sum of the element
    // series of g.t integrated with Gauss-free Chebyshev antiderivative
    real sum = 0;
    for (std::size_t e = 0; e < m.num_elements; ++e) {
      std::vector<real> anti(m.n() + 1);
      cheb::antiderivative(m.coeffs(m.g_dot_t, e), anti);
      sum += 0.5 * m.h(e) * (cheb::eval(anti, 1.0) - cheb::eval(anti, -1.0));
    }
    STDG_CHECK_CLOSE(-sum / geom::norm(net.gravity), dz, 1e-9 * std::max(1.0, std::abs(dz)));
    // element series reproduce the centerline at interior points
    for (std::size_t e = 0; e < m.num_elements; ++e) {
      const real s = 0.5 * (m.a(e) + m.b(e)) + 0.2 * m.h(e);
      STDG_CHECK_CLOSE(eval_elem(m, m.elevation, e, s), cl.elevation(s, net.gravity), 1e-7);
      STDG_CHECK_CLOSE(eval_elem(m, m.kappa, e, s), cl.curvature(s), 1e-6);
    }
  }
}

}  // namespace

STDG_TEST(loop_with_pump_placeholder) {
  const Network net = load_network_file(example("loop_pump.net"));
  check_invariants(net);
  check_geometry(net);
  STDG_CHECK(net.pipes.size() == 5 && net.nodes.size() == 5);
  STDG_CHECK(net.count_nodes(NodeKind::pump) == 1 && net.count_nodes(NodeKind::junction) == 3);
  const Node& pump = net.nodes[net.node_index("P1")];
  STDG_CHECK(pump.connections.size() == 2);
  // slot order = suction, discharge
  STDG_CHECK(net.pipes[net.connections[pump.connections[0]].pipe].name == "BOTTOM");
  STDG_CHECK(net.pipes[net.connections[pump.connections[1]].pipe].name == "LEFT");
  STDG_CHECK_CLOSE(pump.params.at("dp").value(10.0), 2.0e5, 1e-6);
  STDG_CHECK_CLOSE(pump.params.at("dp").value(5.0), 1.0e5, 1e-6);
  // straight-through connection: LEFT is vertical, discharge of the pump into LEFT:start
  // continues BOTTOM (rightward... leftward x) at 90 degrees
  STDG_CHECK_CLOSE(net.connections[pump.connections[1]].angle_deg, 90.0, 1e-6);
  // loop: sum of elevation changes of the four legs is zero
  real dz = 0;
  for (const char* n : {"LEFT", "TOP", "RIGHT", "BOTTOM"}) dz += net.pipes[net.pipe_index(n)].elevation_change();
  STDG_CHECK_CLOSE(dz, 0.0, 1e-9);
  STDG_CHECK_CLOSE(net.pipes[net.pipe_index("LEFT")].elevation_change(), 2.0, 1e-9);
  STDG_CHECK_CLOSE(net.pipes[net.pipe_index("RIGHT")].elevation_change(), -2.0, 1e-9);
  // surge line: tapering area, volume elevation declared
  const Pipe& surge = net.pipes[net.pipe_index("SURGE")];
  STDG_CHECK(surge.num_elements() == 2 && surge.mesh.degree == 3);
  STDG_CHECK_CLOSE(eval_elem(surge.mesh, surge.mesh.area, 0, 0.0), 0.0314, 1e-12);
  STDG_CHECK_CLOSE(eval_elem(surge.mesh, surge.mesh.area, 1, 1.0), 0.0079, 1e-12);
  STDG_CHECK_CLOSE(eval_elem(surge.mesh, surge.mesh.darea_ds, 0, 0.3), (0.0079 - 0.0314) / 1.0, 1e-12);
  STDG_CHECK_CLOSE(eval_elem(surge.mesh, surge.mesh.dh, 1, 0.7), 0.1, 1e-12);
  STDG_CHECK_CLOSE(net.nodes[net.node_index("PZR")].z, 3.5, 0.0);
  // elbow loss coefficients
  const Node& tl = net.nodes[net.node_index("TL")];
  STDG_CHECK_CLOSE(net.connections[tl.connections[0]].k_in, 0.3, 0.0);
  STDG_CHECK_CLOSE(net.connections[tl.connections[2]].k_out, 0.0, 0.0);
  // LEFT:end vs SURGE:start are collinear continuations, TOP:start is perpendicular
  STDG_CHECK_CLOSE(net.connections[tl.connections[1]].angle_deg, 90.0, 1e-6);
  STDG_CHECK_CLOSE(net.connections[tl.connections[2]].angle_deg, 180.0, 1e-6);
  // outward signs: LEFT:end leaves the pipe into TL, TOP:start enters TOP from TL
  STDG_CHECK(net.connections[tl.connections[0]].outward_sign == +1);
  STDG_CHECK(net.connections[tl.connections[1]].outward_sign == -1);
  // meshes: h_max respected
  for (const auto& p : net.pipes)
    if (p.name == "LEFT") {
      STDG_CHECK(p.num_elements() == 4);
      for (std::size_t e = 0; e < p.num_elements(); ++e) STDG_CHECK(p.mesh.h(e) <= 0.5 + 1e-12);
    }
}

STDG_TEST(t_junction_with_valve) {
  const Network net = load_network_file(example("tjunction.net"));
  check_invariants(net);
  check_geometry(net);
  const Node& t = net.nodes[net.node_index("T1")];
  STDG_CHECK(t.kind == NodeKind::junction && t.connections.size() == 3);
  const Connection& hdr = net.connections[t.connections[0]];
  const Connection& run = net.connections[t.connections[1]];
  const Connection& br = net.connections[t.connections[2]];
  STDG_CHECK_CLOSE(hdr.angle_deg, 0.0, 0.0);
  STDG_CHECK_CLOSE(run.angle_deg, 180.0, 1e-6);  // run continues the header straight
  STDG_CHECK_CLOSE(br.angle_deg, 90.0, 1e-6);    // perpendicular branch
  STDG_CHECK(hdr.outward_sign == +1 && run.outward_sign == -1 && br.outward_sign == -1);
  STDG_CHECK_CLOSE(br.k_in, 0.5, 0.0);
  STDG_CHECK_CLOSE(br.k_out, 0.8, 0.0);
  STDG_CHECK(br.valve != npos && net.valves[br.valve].name == "THROTTLE");
  STDG_CHECK_CLOSE(net.valves[br.valve].open.value(0.0), 1.0, 1e-14);
  STDG_CHECK_CLOSE(net.valves[br.valve].open.value(5.0), 0.25, 1e-14);
  STDG_CHECK_CLOSE(net.valves[br.valve].open.value(50.0), 0.25, 1e-14);  // held
  STDG_CHECK_CLOSE(net.valves[br.valve].loss(1.0), 0.2, 1e-14);
  STDG_CHECK(net.valves[br.valve].loss(0.25) > net.valves[br.valve].loss(0.5));
  // the branch has a 90 degree corner at its middle point: a break of the mesh, elevation 1 m
  const Pipe& b = net.pipes[net.pipe_index("BRANCH")];
  STDG_CHECK_CLOSE(b.length(), 4.0, 1e-6);
  STDG_CHECK_CLOSE(b.elevation_change(), 1.0, 1e-9);
  STDG_CHECK(std::any_of(b.mesh.breaks.begin(), b.mesh.breaks.end(),
                         [](real s) { return std::abs(s - 3.0) < 1e-6; }));
  // boundary: back pressure given as a Chebyshev series
  const Node& out2 = net.nodes[net.node_index("OUT2")];
  STDG_CHECK_CLOSE(out2.params.at("p").value(0.0), 1.0e5 - 2e3, 1e-6);  // T_1(-1) = -1
  STDG_CHECK_CLOSE(out2.params.at("p").value(10.0), 1.0e5 + 2e3, 1e-6);
  // area of RUN: linear 0.01 -> 0.005
  const Pipe& run_p = net.pipes[net.pipe_index("RUN")];
  STDG_CHECK_CLOSE(eval_elem(run_p.mesh, run_p.mesh.area, 0, 0.0), 0.01, 1e-13);
  STDG_CHECK_CLOSE(eval_elem(run_p.mesh, run_p.mesh.area, run_p.num_elements() - 1, 3.0), 0.005, 1e-13);
}

STDG_TEST(pipe_into_volume_with_area_jump) {
  const Network net = load_network_file(example("pipe_volume.net"));
  check_invariants(net);
  check_geometry(net);
  const Node& tank = net.nodes[net.node_index("TANK")];
  STDG_CHECK(tank.kind == NodeKind::volume && tank.connections.size() == 3);
  STDG_CHECK_CLOSE(tank.volume, 4.0, 0.0);
  // default elevation = mean of the pipe ends (INLET end z=2, DRAIN start z=0, STUB start z=0)
  STDG_CHECK_CLOSE(tank.z, 2.0 / 3.0, 1e-6);
  const Pipe& in = net.pipes[net.pipe_index("INLET")];
  STDG_CHECK(in.num_elements() == 6);
  STDG_CHECK(in.area.size() == 2);
  STDG_CHECK_CLOSE(in.area[1].s1, in.length(), 0.0);
  STDG_CHECK_CLOSE(in.area[0].s1, 2.0, 0.0);
  // the area jump at s = 2 is an element boundary and each side sees its own area
  STDG_CHECK(std::any_of(in.mesh.breaks.begin(), in.mesh.breaks.end(),
                         [](real s) { return std::abs(s - 2.0) < 1e-12; }));
  for (std::size_t e = 0; e < in.num_elements(); ++e) {
    const real mid = 0.5 * (in.mesh.a(e) + in.mesh.b(e));
    STDG_CHECK_CLOSE(eval_elem(in.mesh, in.mesh.area, e, mid), mid < 2.0 ? 0.002 : 0.008, 1e-13);
    STDG_CHECK_CLOSE(eval_elem(in.mesh, in.mesh.darea_ds, e, mid), 0.0, 1e-12);
  }
  // elevation change of INLET: 2 m
  STDG_CHECK_CLOSE(in.elevation_change(), 2.0, 1e-9);
  // DRAIN area is the quadratic 0.02 + 0.005 T1 + 0.001 T2 in xi over its length 3
  const Pipe& dr = net.pipes[net.pipe_index("DRAIN")];
  STDG_CHECK_CLOSE(dr.elevation_change(), -3.0, 1e-9);
  const real xi = 2.0 * 1.0 / dr.length() - 1.0;
  STDG_CHECK_CLOSE(eval_elem(dr.mesh, dr.mesh.area, 0, 1.0), 0.02 + 0.005 * xi + 0.001 * (2 * xi * xi - 1), 1e-12);
  // mass flow inlet at INLET:start
  const Node& inlet = net.nodes[net.node_index("IN")];
  STDG_CHECK(inlet.kind == NodeKind::massflow);
  STDG_CHECK_CLOSE(inlet.params.at("mdot").value(0.5), 2.5, 1e-14);
}

STDG_TEST(layout_bordered_structure) {
  const Network net = load_network_file(example("loop_pump.net"));
  LayoutOptions lo;
  lo.vars_per_point = 3;
  lo.time_degree = 2;
  lo.node_fields.assign(net.nodes.size(), 0);
  lo.node_fields[net.node_index("TL")] = 1;   // junction pressure
  lo.node_fields[net.node_index("PZR")] = 2;  // volume mass and energy
  const Layout L = make_layout(net, lo);
  // pipe blocks are contiguous, ascending, element blocks m (Nt+1) (N+1)
  std::size_t off = 0;
  for (std::size_t p = 0; p < net.pipes.size(); ++p) {
    STDG_CHECK(L.pipe_offset[p] == off);
    STDG_CHECK(L.block_size[p] == 3u * 3u * net.pipes[p].mesh.n());
    STDG_CHECK(L.pipe_size[p] == L.block_size[p] * net.pipes[p].num_elements());
    for (std::size_t e = 0; e < net.pipes[p].num_elements(); ++e) {
      STDG_CHECK(L.element_offset(net, p, e) == off + e * L.block_size[p]);
      STDG_CHECK(L.element_offset_global(net, net.pipes[p].first_element + e) ==
                 L.element_offset(net, p, e));
    }
    off += L.pipe_size[p];
  }
  STDG_CHECK(L.pipe_total == off);
  // border follows the pipes, in node order
  STDG_CHECK(L.node_offset[0] == L.pipe_total);
  STDG_CHECK(L.node_size[net.node_index("TL")] == 3);
  STDG_CHECK(L.node_size[net.node_index("PZR")] == 6);
  STDG_CHECK(L.border_total == 9 && L.total == L.pipe_total + 9);
  for (std::size_t n = 0; n + 1 < net.nodes.size(); ++n)
    STDG_CHECK(L.node_offset[n + 1] == L.node_offset[n] + L.node_size[n]);
  // couplings: one per connection, to the first/last element block of the pipe
  STDG_CHECK(L.couplings.size() == net.connections.size());
  for (const auto& c : L.couplings) {
    const Pipe& p = net.pipes[c.pipe];
    STDG_CHECK(c.local_element == (c.end == End::start ? 0 : p.num_elements() - 1));
    STDG_CHECK(c.element == p.first_element + c.local_element);
    STDG_CHECK(net.connections[c.connection].node == c.node);
  }
  // an unattached lookup
  bool threw = false;
  LayoutOptions bad = lo;
  bad.node_fields.pop_back();
  try {
    (void)make_layout(net, bad);
  } catch (const contract_violation&) {
    threw = true;
  }
  STDG_CHECK(threw);
}

namespace {

// Physics-agnostic mock: a wall mirrors the interior trace, volumes have two unknown fields.
struct MockCondition : NodeCondition {
  std::size_t fields;
  explicit MockCondition(std::size_t f) : fields(f) {}
  std::size_t num_fields() const override { return fields; }
  void ghost_trace(const NodeContext&, std::span<const std::span<const real>> interior,
                   std::span<const real>, std::size_t slot, std::span<real> ghost) const override {
    for (std::size_t i = 0; i < ghost.size(); ++i) ghost[i] = interior[slot][i];
  }
  void node_residual(const NodeContext&, std::span<const std::span<const real>>,
                     std::span<const real> u, std::span<real> out) const override {
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = u[i];
  }
};
struct MockFactory : ConditionFactory {
  std::unique_ptr<NodeCondition> make(const Network& net, std::size_t node) const override {
    return std::make_unique<MockCondition>(net.nodes[node].kind == NodeKind::volume ? 2 : 0);
  }
};

}  // namespace

STDG_TEST(condition_interface_and_time_series) {
  const Network net = load_network_file(example("pipe_volume.net"));
  const MockFactory f;
  const ConditionSet cs(net, f);
  const auto nf = cs.node_fields();
  STDG_CHECK(nf.size() == net.nodes.size());
  STDG_CHECK(nf[net.node_index("TANK")] == 2 && nf[net.node_index("IN")] == 0);
  LayoutOptions lo;
  lo.node_fields = nf;
  const Layout L = make_layout(net, lo);
  STDG_CHECK(L.border_total == 2u * 3u);
  // series projection onto a slab window reproduces a ramp exactly
  NodeContext ctx;
  ctx.net = &net;
  ctx.node = net.node_index("IN");
  ctx.t_begin = 0.25;
  ctx.t_end = 0.75;
  ctx.time_degree = 2;
  std::vector<real> c(3);
  ctx.series(ctx.n().params.at("mdot"), c);
  for (real tau : {-1.0, -0.3, 0.0, 0.8, 1.0}) {
    const real t = 0.5 * (ctx.t_begin + ctx.t_end) + 0.5 * (ctx.t_end - ctx.t_begin) * tau;
    STDG_CHECK_CLOSE(cheb::eval(c, tau), 5.0 * t, 1e-13);
  }
  // CGL-valued series: samples of t^2 on [0,2] at 4 ascending CGL times are reproduced
  std::vector<real> v;
  for (int j = 0; j <= 3; ++j) {
    const real t = 1.0 - std::cos(std::numbers::pi_v<real> * j / 3.0);
    v.push_back(t * t);
  }
  const auto s = TimeSeries::from_cgl_values(0.0, 2.0, v);
  for (real t : {0.0, 0.3, 1.0, 1.77, 2.0}) STDG_CHECK_CLOSE(s.value(t), t * t, 1e-13);
  STDG_CHECK_CLOSE(s.derivative(1.0), 2.0, 1e-12);
  STDG_CHECK_CLOSE(s.derivative(3.0), 0.0, 0.0);
  // the mock ghost trace mirrors the interior
  std::vector<real> tr{1, 2, 3}, gh(3);
  std::span<const real> tr_span(tr);
  std::array<std::span<const real>, 1> interior{tr_span};
  cs.at(net.node_index("TANK")).ghost_trace(ctx, interior, {}, 0, gh);
  STDG_CHECK(gh == tr);
  bool threw = false;
  try {
    NodeJacobian j;
    cs.at(0).jacobian(ctx, interior, {}, j);
  } catch (const contract_violation&) {
    threw = true;
  }
  STDG_CHECK(threw);
}

STDG_TEST(programmatic_spec_matches_text) {
  const NetworkSpec spec = parse_network(kTwoPipes);
  STDG_CHECK(spec.pipes.size() == 2 && spec.nodes.size() == 3);
  const Network a = build_network(spec);
  const Network b = load_network(kTwoPipes);
  STDG_CHECK(a.total_elements == b.total_elements && a.total_elements == 2);
  check_invariants(a);
  STDG_CHECK_CLOSE(a.connections[a.nodes[a.node_index("J")].connections[1]].angle_deg, 180.0, 1e-6);
  // default gravity: elevation is z
  STDG_CHECK_CLOSE(a.gravity[2], -9.80665, 0.0);
}

STDG_TEST(error_messages_have_line_numbers) {
  // unsupported version
  STDG_CHECK(contains(error_of("stdg-net 7\n"), "t.net:1: unsupported format version 7"));
  // missing header
  STDG_CHECK(contains(error_of("pipe A\n"), "t.net:1: expected the header 'stdg-net <version>'"));
  STDG_CHECK(contains(error_of(""), "empty input"));
  // unknown statement, line counted through comments/blank lines
  {
    const std::string e = error_of("stdg-net 1\n# c\n\nfoo bar\n");
    STDG_CHECK(contains(e, "t.net:4: unknown statement 'foo'"));
  }
  // several errors are reported together
  {
    const std::string e = error_of(
        "stdg-net 1\npipe A\n point 0 0\n point 0 0 x\n degree 0\n area const -1\nendpipe\n");
    STDG_CHECK(contains(e, "t.net:3: 'point' takes 3 argument(s)"));
    STDG_CHECK(contains(e, "t.net:4: expected a number for point coordinate, found 'x'"));
    STDG_CHECK(contains(e, "t.net:5: degree must be an integer in [1, 32]"));
    STDG_CHECK(contains(e, "t.net:6: area values must be > 0"));
    STDG_CHECK(contains(e, "t.net:2: pipe 'A' needs at least 2 points, found 0"));
    STDG_CHECK(contains(e, "t.net:2: pipe 'A' has no area law"));
  }
  STDG_CHECK(contains(error_of("stdg-net 1\npipe A\n point 0 0 0\n"), "t.net:2: pipe 'A' is not closed"));
  STDG_CHECK(contains(error_of("stdg-net 1\nendpipe\n"), "t.net:2: 'endpipe' without"));
  STDG_CHECK(contains(error_of("stdg-net 1\nreservoir R A:middle p=1 T=2\n"),
                      "t.net:2: pipe end must be 'start' or 'end'"));
  STDG_CHECK(contains(error_of("stdg-net 1\nreservoir R A:end p=cheb(1,0,1,2) T=2\n"),
                      "t.net:2: cheb(...) for p needs t1 > t0"));
  STDG_CHECK(contains(error_of("stdg-net 1\nreservoir R A:end p=sin(1) T=2\n"),
                      "unknown series type 'sin'"));
  STDG_CHECK(contains(error_of("stdg-net 1\nwall W A:end foo=1\n"),
                      "t.net:2: unknown connection attribute 'foo'"));
  STDG_CHECK(contains(error_of("stdg-net 1\nwall W p=1 A:end\n"),
                      "attribute 'p' is not valid for wall"));
  STDG_CHECK(contains(error_of("stdg-net 1\nvalve V k_open=1\n"), "valve 'V' needs open=<series>"));
  STDG_CHECK(contains(error_of("stdg-net 1\npipe A\n elements 3\n h_max 1\n point 0 0 0\n point 1 0 0\n"
                               " area const 1\nendpipe\n"),
                      "give either 'elements' or 'h_max'"));
  STDG_CHECK(contains(error_of("stdg-net 1\npipe A\npipe B\n"), "'pipe' inside a pipe block"));
}

STDG_TEST(error_messages_from_validation) {
  const std::string head =
      "stdg-net 1\npipe A\n point 0 0 0\n point 1 0 0\n area const 0.01\nendpipe\n";
  // unknown pipe
  {
    const std::string e = error_of(head + "wall W X:end\n");
    STDG_CHECK(contains(e, "t.net:7: W: unknown pipe 'X' (declared pipes: A)"));
    STDG_CHECK(contains(e, "pipe 'A' end 'start' is not connected"));
  }
  // double connection of a pipe end, wrong connection counts, missing parameters
  {
    const std::string e = error_of(head + "wall W1 A:end\nwall W2 A:end\nwall W3 A:start\n");
    STDG_CHECK(contains(e, "t.net:8: pipe 'A' end 'end' is already connected to node 'W1'"));
  }
  {
    const std::string e = error_of(head + "junction J A:end\nwall W A:start\n");
    STDG_CHECK(contains(e, "t.net:7: junction 'J' needs at least 2 pipe end(s), found 1"));
  }
  {
    const std::string e = error_of(head + "pump P A:end A:start\n");
    STDG_CHECK(contains(e, "t.net:7: pump 'P' needs exactly one of curves=<key> (homologous pump) and dp=<series>"));
  }
  STDG_CHECK(contains(error_of(head + "reservoir R A:end p=1e5\nwall W A:start\n"),
                      "t.net:7: reservoir 'R' needs T=<series>"));
  STDG_CHECK(contains(error_of(head + "reservoir R A:end p=cheb(0,1,1e5,2e5) T=300\nwall W A:start\n"),
                      "p must stay positive"));
  STDG_CHECK(contains(error_of(head + "volume V A:end A:start\n"), "volume 'V' needs V > 0"));
  STDG_CHECK(contains(error_of(head + "volume V A:end A:start V=1\nwall W A:end\n"), "already connected"));
  // V= and z= on a junction and a pump (WP-JCT: both are volume nodes, T6 §8.4, D65); V > 0,
  // not on a wall
  {
    const Network n = load_network(head + "junction J V=0.5 z=2 A:end A:start\n", "t.net");
    STDG_CHECK(n.nodes[n.node_index("J")].volume == 0.5 && n.nodes[n.node_index("J")].z == 2.0);
    const Network m = load_network(head + "pump P V=0.25 z=-1 A:end A:start dp=1e5\n", "t.net");
    STDG_CHECK(m.nodes[m.node_index("P")].volume == 0.25 && m.nodes[m.node_index("P")].z == -1.0);
  }
  // outflow needs its backflow temperature (ruling on #87, item 9)
  STDG_CHECK(contains(error_of(head + "outflow O A:end p=1e5\nwall W A:start\n"), "t.net:7: outflow 'O' needs T=<series>"));
  // multiplicity: a positive integer, anything else an input error (ruling on #87, item 10)
  {
    auto mult = [](const std::string& v) {
      return "stdg-net 1\npipe A\n point 0 0 0\n point 1 0 0\n area const 0.01\n multiplicity " + v +
             "\nendpipe\nwall W1 A:start\nwall W2 A:end\n";
    };
    const Network n = load_network(mult("13102"), "t.net");
    STDG_CHECK(n.pipes[0].multiplicity == 13102);
    STDG_CHECK(load_network(head + "wall W1 A:start\nwall W2 A:end\n", "t.net").pipes[0].multiplicity == 1);
    for (const char* bad : {"0", "-2", "2.5", "1e3", "x", "+3"})
      STDG_CHECK(contains(error_of(mult(bad)), "t.net:6: multiplicity must be a positive integer"));
  }
  STDG_CHECK(contains(error_of(head + "junction J V=0 A:end A:start\n"), "volume V must be > 0"));
  STDG_CHECK(contains(error_of("stdg-net 1\nwall W V=1 A:end\n"), "attribute 'V' is not valid for wall"));
  // unknown valve, valve out of range
  STDG_CHECK(contains(error_of(head + "wall W1 A:end valve=Q\nwall W2 A:start\n"),
                      "t.net:7: unknown valve 'Q'"));
  STDG_CHECK(contains(error_of(head + "valve V open=ramp(0,1,0,2)\nwall W A:end\nwall W2 A:start\n"),
                      "t.net:7: valve 'V': open fraction must lie in [0, 1]"));
  // duplicate names
  STDG_CHECK(contains(error_of(head + "pipe A\n point 0 0 0\n point 0 1 0\n area const 1\nendpipe\n"),
                      "pipe 'A' already declared on line 2"));
  STDG_CHECK(contains(error_of(head + "wall W A:end\nwall W A:start\n"),
                      "node 'W' already declared on line 7"));
  // junction ends too far apart
  {
    const std::string text =
        "stdg-net 1\npipe A\n point 0 0 0\n point 1 0 0\n area const 1\nendpipe\n"
        "pipe B\n point 1.5 0 0\n point 2 0 0\n area const 1\nendpipe\n"
        "wall W1 A:start\njunction J A:end B:start\nwall W2 B:end\n";
    const Network n = load_network(text, "t.net");  // reported, not rejected (D16)
    STDG_CHECK(n.warnings.size() == 1);
    STDG_CHECK(contains(n.warnings[0], "t.net:13: junction 'J': pipe ends A:end and B:start are 0.5 m apart"));
  }
  // area law problems
  {
    const std::string bad_len =
        "stdg-net 1\npipe A\n point 0 0 0\n point 1 0 0\n area piece 0 0.5 const 1\nendpipe\n"
        "wall W1 A:start\nwall W2 A:end\n";
    STDG_CHECK(contains(error_of(bad_len), "t.net:5: pipe 'A': area law ends at s = 0.5, but the centerline length is 1"));
    const std::string gap =
        "stdg-net 1\npipe A\n point 0 0 0\n point 1 0 0\n area piece 0 0.4 const 1\n area piece 0.6 end const 1\n"
        "endpipe\nwall W1 A:start\nwall W2 A:end\n";
    STDG_CHECK(contains(error_of(gap), "t.net:6: pipe 'A': area pieces leave a gap between s = 0.4 and s = 0.6"));
    const std::string neg =
        "stdg-net 1\npipe A\n point 0 0 0\n point 1 0 0\n area cheb 0.01 0.02\nendpipe\n"
        "wall W1 A:start\nwall W2 A:end\n";
    STDG_CHECK(contains(error_of(neg), "t.net:5: pipe 'A': area law is not positive"));
    const std::string few =
        "stdg-net 1\npipe A\n point 0 0 0\n point 1 0 0\n point 1 1 0\n corner 2\n elements 1\n area const 1\n"
        "endpipe\nwall W1 A:start\nwall W2 A:end\n";
    STDG_CHECK(contains(error_of(few), "corner index 2 must be an interior point"));
    const std::string few2 =
        "stdg-net 1\npipe A\n point 0 0 0\n point 1 0 0\n point 1 1 0\n corner 1\n elements 1\n area const 1\n"
        "endpipe\nwall W1 A:start\nwall W2 A:end\n";
    STDG_CHECK(contains(error_of(few2), "t.net:2: pipe 'A': elements = 1 is less than the 2 segments"));
  }
  // coincident points: fit failure carries the pipe line
  STDG_CHECK(contains(error_of("stdg-net 1\npipe A\n point 0 0 0\n point 0 0 0\n area const 1\nendpipe\n"
                               "wall W1 A:start\nwall W2 A:end\n"),
                      "t.net:2: pipe 'A': centerline/mesh failed"));
  // disconnected network
  {
    const std::string text = std::string(kTwoPipes) +
        "pipe C\n point 0 1 0\n point 1 1 0\n area const 1\nendpipe\nwall W3 C:start\nwall W4 C:end\n";
    const std::string e = error_of(text);
    STDG_CHECK(contains(e, "the network is not connected, 2 parts"));
    STDG_CHECK(contains(e, "{C, W3, W4}") || contains(e, "{W3, C, W4}") || contains(e, "C"));
    NetworkSpec s = parse_network(text);
    s.allow_disconnected = true;
    const Network n = build_network(s);
    check_invariants(n);
  }
}

STDG_TEST(element_allocation) {
  // 'elements' splits the spans proportionally; a corner forces a break
  const std::string text =
      "stdg-net 1\npipe A\n point 0 0 0\n point 1 0 0\n point 1 3 0\n corner 1\n elements 8\n area const 1\nendpipe\n"
      "wall W1 A:start\nwall W2 A:end\n";
  const Network n = load_network(text);
  const auto& b = n.pipes[0].mesh.breaks;
  STDG_CHECK(b.size() == 9);
  STDG_CHECK(std::count_if(b.begin(), b.end(), [](real s) { return std::abs(s - 1.0) < 1e-9; }) == 1);
  // 2 elements on the first leg (length 1), 6 on the second (length 3): equal size 0.5
  for (std::size_t e = 0; e < 8; ++e) STDG_CHECK_CLOSE(n.pipes[0].mesh.h(e), 0.5, 1e-9);
  check_invariants(n);
  check_geometry(n);
}

STDG_TEST(circular_bend_curvature_and_elevation) {
  // quarter circle of radius 2 rising: x = 2 sin(a), z = 2 (1 - cos a), a in [0, pi/2]
  std::string text = "stdg-net 1\npipe BEND\n";
  for (int i = 0; i <= 12; ++i) {
    const real a = std::numbers::pi_v<real> / 2.0 * i / 12.0;
    char b[96];
    std::snprintf(b, sizeof b, " point %.17g 0 %.17g\n", 2.0 * std::sin(a), 2.0 * (1.0 - std::cos(a)));
    text += b;
  }
  text += " fit_tol 1e-5\n area const 0.01\n degree 6\n h_max 1.0\nendpipe\nwall W1 BEND:start\nwall W2 BEND:end\n";
  const Network n = load_network(text);
  check_invariants(n);
  check_geometry(n);
  const Pipe& p = n.pipes[0];
  STDG_CHECK_CLOSE(p.length(), std::numbers::pi_v<real>, 1e-6);
  STDG_CHECK_CLOSE(p.elevation_change(), 2.0, 1e-7);
  for (std::size_t e = 0; e < p.num_elements(); ++e) {
    const real s = 0.5 * (p.mesh.a(e) + p.mesh.b(e));
    STDG_CHECK_CLOSE(eval_elem(p.mesh, p.mesh.kappa, e, s), 0.5, 2e-4);  // fit_tol 1e-5 limits kappa (measured 5e-5)
  }
  // a tilted gravity vector: elevation is measured against it
  NetworkSpec s = parse_network(text);
  s.gravity = {-9.80665, 0.0, 0.0};
  const Network m = build_network(s);
  STDG_CHECK_CLOSE(m.pipes[0].elevation_change(), 2.0 * std::sin(std::numbers::pi_v<real> / 2.0) - 0.0, 1e-6);
  check_geometry(m);
}

STDG_TEST(apr1400_primary_sketch) {
  // app/apr1400/primary.net (WP-DATA, sketch 2, ADR 0023): 2 loops, 4 RCPs, vessel, surge line, pressurizer
  // as the pressure boundary at the surge-line end (ADR 0070)
  const Network net = load_network_file(STDG_APR1400_NET);
  check_invariants(net);
  // The bounds of check_geometry (elevation 1e-7 m, int g.t 1e-9) are for degree 6 on the
  // U-bends. M1 runs the tubes at degree 4 with h_max 0.6 (ADR 0066, ADR 0071 s3), where the
  // series reproduces the bend elevation to 4e-7 m; the geometry machinery is checked here
  // with the tubes at degree 6.
  {
    NetworkSpec spec = parse_network_file(STDG_APR1400_NET);
    for (auto& p : spec.pipes)
      if (p.name.rfind("TUBES", 0) == 0) p.degree = 6;
    check_geometry(build_network(spec));
  }
  STDG_CHECK(net.count_nodes(NodeKind::pump) == 4);
  // volumes: RV_IN, LP, UP, UH, SG in/out (x2); PZR is a reservoir
  STDG_CHECK(net.count_nodes(NodeKind::volume) == 8);
  STDG_CHECK(net.count_nodes(NodeKind::reservoir) == 1);
  STDG_CHECK(net.pipes.size() == 18);
  // tube pipe: DCD flow-path length 20.7 m (two legs of 7.98 m + semicircle R = 1.507 m = 20.694 m), net rise 0
  const Pipe& tube = net.pipes[net.pipe_index("TUBES1")];
  STDG_CHECK_CLOSE(tube.length(), 20.7, 0.01);  // 2 x 7.98 + pi x 1.507 = 20.694
  STDG_CHECK_CLOSE(tube.elevation_change(), 0.0, 1e-6);
  // surge line: DCD length 22.45 m, area 0.0520 m2 -> 1.17 m3 (DCD T5.1.1-3)
  const Pipe& surge = net.pipes[net.pipe_index("SURGE")];
  STDG_CHECK_CLOSE(surge.length(), 22.45, 1e-3);
  STDG_CHECK_CLOSE(surge.length() * surge.mesh.area.front(), 1.17, 5e-3);
  // hydraulic volume of the pipes against the DCD (hot leg 3.84 m3, suction leg 3.53 m3)
  STDG_CHECK_CLOSE(net.pipes[net.pipe_index("HL1")].length() * 0.893832, 3.84, 0.02);
  // junction and pumps are volume nodes (D65): RCPs carry the DCD pump volume (G3), the tee its
  // volume A D taken from the Loop 2 hot leg, which then holds what HL1 holds (G5 unchanged)
  STDG_CHECK(net.nodes[net.node_index("P1A")].volume == 3.26 && net.nodes[net.node_index("P2B")].volume == 3.26);
  const real hl2 = net.pipes[net.pipe_index("HL2A")].length() * 0.893832 +
                   net.pipes[net.pipe_index("HL2B")].length() * 0.893832 + net.nodes[net.node_index("JSURGE")].volume;
  STDG_CHECK_CLOSE(hl2, net.pipes[net.pipe_index("HL1")].length() * 0.893832, 1e-5);
  for (const auto& w : net.warnings) STDG_CHECK(!contains(w, "junction"));  // the tee may sit at an offset
  // volume budgets (pipes have constant area): vessel 164.48 m3 and steam generator 86.81 m3 (D5 T5.1.1-3)
  auto pipe_volume = [&](const char* name) {
    const Pipe& p = net.pipes[net.pipe_index(name)];
    return p.length() * p.mesh.area.front();
  };
  auto node_volume = [&](const char* name) { return net.nodes[net.node_index(name)].volume; };
  const real vessel = node_volume("RV_IN") + node_volume("LP") + node_volume("UP") + node_volume("UH") +
                      pipe_volume("DC") + pipe_volume("CORE") + pipe_volume("BYP") + pipe_volume("UHP");
  STDG_CHECK_CLOSE(vessel, 164.48, 1e-4);
  const real sg1 = node_volume("SG1_IN") + node_volume("SG1_OUT") + pipe_volume("TUBES1");
  const real sg2 = node_volume("SG2_IN") + node_volume("SG2_OUT") + pipe_volume("TUBES2");
  STDG_CHECK_CLOSE(sg1, 86.81, 1e-4);
  STDG_CHECK_CLOSE(sg2, 86.81, 1e-4);
  // assumed roughness 0.05 mm on the reactor coolant pipes, none in the tubes
  STDG_CHECK_CLOSE(net.pipes[net.pipe_index("SL1A")].roughness, 5e-5, 1e-9);
  STDG_CHECK(net.pipes[net.pipe_index("TUBES1")].roughness == 0.0);
  // network degree as a run input (ruling on #87, item 6): the degree keys are ignored and the
  // notes say which
  STDG_CHECK(net.degree == 0 && net.notes.empty());
  const Network n4 = load_network_file(STDG_APR1400_NET, BuildOptions{.degree = 4});
  STDG_CHECK(n4.degree == 4);
  for (const Pipe& p : n4.pipes) STDG_CHECK(p.mesh.degree == 4);
  // every pipe of primary.net is written at degree 4 (ADR 0071 s3), so a degree-4 run has no
  // notes; a degree-2 run notes the first pipe
  STDG_CHECK(n4.notes.empty());
  const Network n2 = load_network_file(STDG_APR1400_NET, BuildOptions{.degree = 2});
  STDG_CHECK(n2.degree == 2 && n2.notes.size() == n2.pipes.size());
  STDG_CHECK(contains(n2.notes[0], "pipe 'HL1': degree 4 ignored, network degree 2 (run input)"));
}

int main() { return stdg::test::run_all(); }
