#pragma once
// Network description: what the user states, before validation against each other and
// before the centerlines are fitted (WP L1-C, issue #45). Produced by parse_network()
// or built programmatically; consumed by build_network(). Every entity carries the source
// line it was declared on so that later validation errors can point at the input.

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "stdg/geom/centerline.hpp"
#include "stdg/net/timeseries.hpp"

namespace stdg::net {

/// Which end of a pipe: `start` is s = 0 (first point), `end` is s = length.
enum class End { start, end };

[[nodiscard]] inline const char* to_string(End e) { return e == End::start ? "start" : "end"; }

/// A piece of the area law A(s) = sum_k c_k T_k(xi), xi = (2s - s0 - s1)/(s1 - s0).
/// s1 < 0 stands for "up to the pipe length" (the length is known only after fitting).
struct AreaPiece {
  real s0 = 0.0;
  real s1 = -1.0;
  std::vector<real> c;  ///< >= 1 coefficients
  int line = 0;
};

struct PipeSpec {
  std::string name;
  int line = 0;
  std::vector<geom::Vec3> points;       ///< ordered centerline points, flow-positive direction s
  std::vector<std::size_t> corners;     ///< interior point indices that are tangent corners
  std::vector<real> break_positions;    ///< forced smooth breaks (arc length)
  real fit_tol = 1e-6;                  ///< absolute, length unit of the points (metres)
  int degree = 4;                       ///< polynomial degree N of every element
  std::size_t elements = 0;             ///< total elements (0: unspecified)
  real h_max = 0.0;                     ///< maximum element length (0: unspecified)
  real roughness = 0.0;                 ///< absolute wall roughness [m]
  /// Number of identical parallel flow paths the pipe stands for (steam generator tubes, core
  /// subchannels): the area law is that of ONE path and the fluxes at its ends are multiplied
  /// by this count in the node balances (WP-JCT, issue #87). Default 1.
  std::size_t multiplicity = 1;
  std::optional<real> hydraulic_diameter;  ///< constant D_h [m]; default sqrt(4 A/pi) (circular)
  std::vector<AreaPiece> area;          ///< pieces tiling [0, length]; one piece may use s1 < 0
};

/// A valve is a named, time-dependent area fraction that a connection may refer to.
struct ValveSpec {
  std::string name;
  int line = 0;
  TimeSeries open;        ///< area fraction in [0, 1] (1: fully open)
  real k_open = 0.0;      ///< form-loss coefficient when fully open
  real k_closed = 1e8;    ///< loss coefficient used as the fraction tends to 0
};

/// One pipe end attached to a node.
struct ConnectionSpec {
  std::string pipe;
  End end = End::end;
  real k_in = 0.0;   ///< loss coefficient for flow from the pipe into the node
  real k_out = 0.0;  ///< loss coefficient for flow from the node into the pipe
  std::optional<real> angle_deg;  ///< override of the geometric angle (see Connection::angle_deg)
  std::string valve;  ///< name of a valve in the connection (empty: none)
  int line = 0;
};

enum class NodeKind {
  junction,   ///< junction of >= 2 pipe ends (pipe-to-pipe, T, manifold); optional volume V
  volume,     ///< 0D volume with >= 1 pipe ends
  reservoir,  ///< prescribed total pressure and temperature (params p, T)
  massflow,   ///< prescribed mass flow into the pipe and temperature (params mdot, T)
  wall,       ///< closed end
  outflow,    ///< prescribed back pressure (param p), optional backflow temperature (T)
  pump        ///< two ends (suction, discharge), volume V; a homologous pump (curves=<key>, rated data,
              ///< speed=<series>) or the placeholder with prescribed pressure rise dp
};

[[nodiscard]] const char* to_string(NodeKind k);

struct NodeSpec {
  NodeKind kind = NodeKind::junction;
  std::string name;
  int line = 0;
  std::vector<ConnectionSpec> connections;  ///< order = slot order (pump: suction, discharge)
  std::map<std::string, TimeSeries> params;  ///< "p", "T", "mdot", "dp"; pump: rated data and "speed"
  std::string curves;                        ///< pump: key of its homologous curves (the run maps it to a file)
  real volume = 0.0;                         ///< volume nodes (required), junctions and pumps (V=, optional) [m^3]
  std::optional<real> z;                     ///< volume nodes: elevation of the centre [m]
};

struct NetworkSpec {
  int format_version = 1;
  std::string source = "<memory>";
  geom::Vec3 gravity{0.0, 0.0, -9.80665};
  bool allow_disconnected = false;
  std::vector<PipeSpec> pipes;
  std::vector<ValveSpec> valves;
  std::vector<NodeSpec> nodes;
};

}  // namespace stdg::net
