#pragma once
// The validated network graph (WP L1-C, issue #45): pipes with fitted centerlines and
// meshes, nodes (junctions, 0D volumes, boundaries, pump placeholders), pipe-end
// connections with orientation, and the global numbering of elements.
//
// Orientation. Every pipe has a fixed direction of increasing arc length s (the order of its
// points). A Connection attaches one pipe end to one node; `outward_sign` is +1 where the
// positive-s direction leaves the pipe into the node (pipe `end`) and -1 where it enters
// the pipe from the node (pipe `start`). A positive volumetric flow along +s through a
// connection therefore carries the node-outflow count `outward_sign`: node balances use
// sum_c outward_sign_c * (A rho u)_c.
//
// Numbering. Pipes keep the order of the description; elements are numbered consecutively
// pipe by pipe, ascending in s (global element id = first_element + local index); nodes and
// connections keep the order of the description (connection order: node by node, in slot
// order).

#include <cstddef>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "stdg/geom/centerline.hpp"
#include "stdg/net/spec.hpp"

namespace stdg::net {

inline constexpr std::size_t npos = static_cast<std::size_t>(-1);

/// Per-element geometry of one pipe: the nodal fields of the mesh, and the Chebyshev
/// coefficients (degree N, in xi in [-1,1] with s = mid + half*xi) of the geometric fields.
struct PipeMesh {
  int degree = 0;
  std::size_t num_elements = 0;
  real length = 0.0;
  std::vector<real> breaks;  ///< num_elements+1 element boundaries in s
  /// Coefficient arrays, element-major: [e*(degree+1) + n].
  std::vector<real> kappa;      ///< curvature of the centerline [1/m]
  std::vector<real> elevation;  ///< height against gravity [m]
  std::vector<real> g_dot_t;    ///< g . t, the gravity component along s [m/s^2]
  std::vector<real> area;       ///< flow area A(s) [m^2] (interpolant of the area law)
  std::vector<real> darea_ds;   ///< dA/ds of the area law, exact derivative, then interpolated
  std::vector<real> dh;         ///< hydraulic diameter [m]
  geom::MeshGeometry nodal;     ///< positions, tangents at the CGL nodes (diagnostics, plots)

  [[nodiscard]] std::size_t n() const { return static_cast<std::size_t>(degree) + 1; }
  [[nodiscard]] real a(std::size_t e) const { return breaks[e]; }
  [[nodiscard]] real b(std::size_t e) const { return breaks[e + 1]; }
  [[nodiscard]] real h(std::size_t e) const { return breaks[e + 1] - breaks[e]; }
  [[nodiscard]] std::span<const real> coeffs(const std::vector<real>& field, std::size_t e) const {
    return std::span<const real>(field).subspan(e * n(), n());
  }
};

struct Pipe {
  std::string name;
  int line = 0;
  geom::Centerline centerline;
  PipeMesh mesh;
  real roughness = 0.0;
  std::size_t multiplicity = 1;     ///< identical parallel paths (PipeSpec::multiplicity)
  std::vector<AreaPiece> area;      ///< resolved pieces (s1 filled in), tiling [0, length]
  std::size_t first_element = 0;    ///< global id of element 0
  std::size_t conn_start = npos;    ///< connection at s = 0
  std::size_t conn_end = npos;      ///< connection at s = length
  [[nodiscard]] std::size_t num_elements() const { return mesh.num_elements; }
  [[nodiscard]] real length() const { return mesh.length; }
  /// Net elevation gain along the pipe (end minus start), using the network gravity.
  [[nodiscard]] real elevation_change() const {
    return mesh.nodal.elevation.back() - mesh.nodal.elevation.front();
  }
};

struct Valve {
  std::string name;
  TimeSeries open;
  real k_open = 0.0, k_closed = 1e8;
  /// Form-loss coefficient at area fraction f in (0,1]: k_open at f = 1, growing like
  /// k_open + (k_closed - k_open)(1 - f)^2 (placeholder law, replaced by L1-E/L7 closures).
  [[nodiscard]] real loss(real fraction) const;
};

struct Connection {
  std::size_t node = npos;
  std::size_t slot = 0;      ///< position within the node's connection list
  std::size_t pipe = npos;
  End end = End::end;
  int outward_sign = 1;      ///< +1 at pipe end, -1 at pipe start (see file comment)
  real k_in = 0.0, k_out = 0.0;
  std::size_t valve = npos;  ///< index into Network::valves, npos if none
  /// Angle between this pipe's axis pointing away from the node and that of slot 0 of the
  /// same node, in degrees (0 for slot 0; 180 for a straight continuation, 90 for a
  /// perpendicular T branch), unless overridden in the description.
  real angle_deg = 0.0;
  geom::Vec3 axis_from_node{};  ///< unit tangent pointing from the node into the pipe
  geom::Vec3 position{};        ///< position of the pipe end
  real elevation = 0.0;         ///< elevation of the pipe end
  std::size_t element = 0;      ///< global id of the adjacent element (first at start, last at end)
};

struct Node {
  NodeKind kind = NodeKind::junction;
  std::string name;
  int line = 0;
  std::vector<std::size_t> connections;  ///< indices into Network::connections, slot order
  std::map<std::string, TimeSeries> params;
  real volume = 0.0;
  real z = 0.0;  ///< elevation of a volume (declared, else the mean of its pipe ends)
  std::string curves;  ///< pump: key of its homologous curves (empty: `dp=` placeholder)
};

struct Network {
  std::string source;
  geom::Vec3 gravity{};
  std::vector<Pipe> pipes;
  std::vector<Valve> valves;
  std::vector<Node> nodes;
  std::vector<Connection> connections;
  std::size_t total_elements = 0;
  std::vector<std::string> warnings;
  /// Network degree given as a run input (BuildOptions::degree), 0 if none: every pipe is
  /// meshed at that degree and its `degree` key is ignored (ruling on #87, item 6).
  int degree = 0;
  /// Report lines of the build that are not warnings (e.g. ignored `degree` keys).
  std::vector<std::string> notes;

  [[nodiscard]] std::size_t pipe_index(const std::string& name) const;  ///< npos if absent
  [[nodiscard]] std::size_t node_index(const std::string& name) const;  ///< npos if absent
  /// Pipe and local element of a global element id.
  void locate_element(std::size_t global, std::size_t& pipe, std::size_t& local) const;
  /// Number of pipe ends attached to nodes of the given kind.
  [[nodiscard]] std::size_t count_nodes(NodeKind k) const;
};

/// Validate the description, fit the centerlines, build meshes, orient and number.
/// Throws NetworkError listing every problem found (with the source lines).
[[nodiscard]] Network build_network(const NetworkSpec& spec);

/// Inputs of a run that are not part of the description.
struct BuildOptions {
  /// Network degree (> 0): every pipe is meshed at this degree and the `degree` keys of the
  /// description are ignored; Network::notes says so (ruling on #87, item 6). 0: each pipe
  /// keeps its own `degree`.
  int degree = 0;
};
[[nodiscard]] Network build_network(const NetworkSpec& spec, const BuildOptions& opt);

// --- Global unknown layout -------------------------------------------------------------

struct LayoutOptions {
  /// Number of state variables m at a point of a pipe (the physics fixes it: L1: 3 or 4).
  std::size_t vars_per_point = 3;
  /// Polynomial degree in time of the slab (unknowns are T_k(tau) T_j(xi) coefficients).
  int time_degree = 2;
  /// Number of scalar unknown fields of a node (each one is a degree-time_degree series in
  /// tau over the slab, so a node contributes fields*(time_degree+1) unknowns).
  std::vector<std::size_t> node_fields;  ///< per node; empty: all zero
};

/// A coupling of node unknowns to the first/last element block of a pipe: the border of the
/// bordered block-tridiagonal system (T1 Remark 5.5(iii)).
struct BorderCoupling {
  std::size_t node = 0, pipe = 0, connection = 0, element = 0;  ///< element: global id
  std::size_t local_element = 0;
  End end = End::end;
};

/// Global layout of the unknown vector of one slab:
///   [ pipe 0: elements 0..K0-1 | pipe 1: ... | ... | node 0 | node 1 | ... ]
/// every element an m*(Nt+1)*(N+1) contiguous block, every pipe one contiguous range (so a
/// per-pipe block-Thomas sweep works on a contiguous subvector); node unknowns last, the
/// border. Within an element block the order is [variable][time degree][space degree],
/// space fastest (as the L0-D slab, docs/dg.md).
struct Layout {
  std::size_t total = 0, pipe_total = 0, border_total = 0;
  std::vector<std::size_t> pipe_offset, pipe_size;
  std::vector<std::size_t> block_size;           ///< per pipe: m (Nt+1) (N+1)
  std::vector<std::size_t> node_offset, node_size;
  std::vector<BorderCoupling> couplings;         ///< ordered by node, then slot

  [[nodiscard]] std::size_t element_offset(const Network& net, std::size_t pipe,
                                           std::size_t local) const {
    (void)net;
    return pipe_offset[pipe] + local * block_size[pipe];
  }
  [[nodiscard]] std::size_t element_offset_global(const Network& net, std::size_t global) const;
};

[[nodiscard]] Layout make_layout(const Network& net, const LayoutOptions& opt);

}  // namespace stdg::net
