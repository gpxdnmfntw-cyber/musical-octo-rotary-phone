// APR1400 gate M1 driver (WP-S1, issue #89). See m1.hpp.

#include "m1.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "stdg/dg/euler_law.hpp"
#include "stdg/eos/if97/if97.hpp"
#include "stdg/eos/surrogate_a/euler_adapter.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/jct/network.hpp"
#include "stdg/jct/thermo.hpp"
#include "stdg/net/parse.hpp"
#include "stdg/pump/homologous.hpp"
#include "stdg/pump/input_report.hpp"
#include "model.hpp"
#include "stdg/dg/euler_source_law.hpp"
#include "walls.hpp"

namespace stdg::apr1400 {

namespace {

std::string trim(std::string s) {
  const auto b = s.find_first_not_of(" \t\r");
  if (b == std::string::npos) return {};
  const auto e = s.find_last_not_of(" \t\r");
  return s.substr(b, e - b + 1);
}

std::vector<std::string> split_fields(const std::string& s) {
  // Fields are separated by " | " (plant.kv header); a value never contains '|'.
  std::vector<std::string> out;
  std::size_t start = 0;
  for (;;) {
    const auto k = s.find('|', start);
    out.push_back(trim(s.substr(start, k == std::string::npos ? std::string::npos : k - start)));
    if (k == std::string::npos) break;
    start = k + 1;
  }
  return out;
}

std::string read_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

const net::Pipe& pipe_of(const net::Network& nw, const std::string& name) {
  const std::size_t i = nw.pipe_index(name);
  if (i == net::npos) throw std::runtime_error("M1 network: no pipe '" + name + "'");
  return nw.pipes[i];
}

std::size_t node_index_of(const net::Network& nw, const std::string& name) {
  const std::size_t i = nw.node_index(name);
  if (i == net::npos) throw std::runtime_error("M1 network: no node '" + name + "'");
  return i;
}

const net::Node& node_of(const net::Network& nw, const std::string& name) {
  const std::size_t i = nw.node_index(name);
  if (i == net::npos) throw std::runtime_error("M1 network: no node '" + name + "'");
  return nw.nodes[i];
}

/// Sum of the volumes of the named pipes and nodes.
real volume_of(const net::Network& nw, const std::vector<std::string>& pipes, const std::vector<std::string>& nodes) {
  real v = 0;
  for (const auto& p : pipes) v += pipe_volume(pipe_of(nw, p));
  for (const auto& n : nodes) v += node_of(nw, n).volume;
  return v;
}

std::string join(const std::vector<std::string>& a, const std::vector<std::string>& b) {
  std::string s;
  for (const auto& x : a) s += (s.empty() ? "" : " + ") + x;
  for (const auto& x : b) s += (s.empty() ? "" : " + ") + x;
  return s;
}

/// An EOS that the junction and port thermodynamics of WP-JCT accept (jct::thermo_of).
template <class E>
concept JunctionThermo = requires(const E& e) { jct::thermo_of(e); };

/// The pump statements of the network carry only the placeholder pressure rise `dp=` (WP-JCT
/// NodeModel::pump), not a homologous pump (#68).
bool pumps_are_placeholders(const net::Network& nw) {
  bool any = false, placeholder = true;
  for (const auto& n : nw.nodes) {
    if (n.kind != net::NodeKind::pump) continue;
    any = true;
    placeholder = placeholder && n.params.contains("dp");
  }
  return any && placeholder;
}

}  // namespace

// ------------------------------------------------------------------------- plant data

PlantData PlantData::parse(const std::string& text, const std::string& source) {
  PlantData d;
  std::istringstream in(text);
  std::string line;
  int no = 0;
  while (std::getline(in, line)) {
    ++no;
    const std::string t = trim(line);
    if (t.empty() || t.front() == '#') continue;
    const auto eq = t.find('=');
    if (eq == std::string::npos)
      throw std::runtime_error(source + ":" + std::to_string(no) + ": expected 'key = value | unit | source | note'");
    PlantEntry e;
    e.line = no;
    e.key = trim(t.substr(0, eq));
    const auto f = split_fields(t.substr(eq + 1));
    if (e.key.empty() || f.size() < 3)
      throw std::runtime_error(source + ":" + std::to_string(no) + ": expected 'key = value | unit | source | note'");
    e.value = f[0];
    e.unit = f[1];
    e.source = f[2];
    for (std::size_t i = 3; i < f.size(); ++i) e.note += (i > 3 ? " | " : "") + f[i];
    if (!d.entries_.emplace(e.key, e).second)
      throw std::runtime_error(source + ":" + std::to_string(no) + ": repeated key '" + e.key + "'");
  }
  return d;
}

PlantData PlantData::load(const std::string& path) { return parse(read_file(path), path); }

const PlantEntry& PlantData::entry(const std::string& key) const {
  const auto it = entries_.find(key);
  if (it == entries_.end()) throw std::runtime_error("plant.kv: no key '" + key + "'");
  return it->second;
}

real PlantData::number(const std::string& key) const {
  const PlantEntry& e = entry(key);
  if (e.not_public()) throw std::runtime_error("plant.kv: '" + key + "' is not_public");
  real v = 0;
  const char* b = e.value.data();
  const char* end = b + e.value.size();
  const auto [ptr, ec] = std::from_chars(b, end, v);
  if (ec != std::errc{} || ptr != end)
    throw std::runtime_error("plant.kv:" + std::to_string(e.line) + ": '" + key + "' is not a number: " + e.value);
  return v;
}

// ------------------------------------------------------------------------- network

net::Network load_m1_network(const std::string& path, int degree, real h_max_factor) {
  expects(h_max_factor > 0, "load_m1_network: h_max_factor > 0");
  auto spec = net::parse_network(read_file(path), path);
  for (auto& p : spec.pipes) {
    p.degree = degree;
    p.h_max *= h_max_factor;
  }
  return net::build_network(spec);
}

real pipe_volume(const net::Pipe& p) {
  // int_{-1}^{1} T_n dxi = 2/(1 - n^2) for even n, 0 for odd n; ds = (h/2) dxi.
  const net::PipeMesh& m = p.mesh;
  real v = 0;
  for (std::size_t e = 0; e < m.num_elements; ++e) {
    const auto c = m.coeffs(m.area, e);
    real integral = 0;
    for (std::size_t n = 0; n < c.size(); n += 2) {
      const real nn = static_cast<real>(n);
      integral += c[n] * 2 / (1 - nn * nn);
    }
    v += 0.5 * m.h(e) * integral;
  }
  return static_cast<real>(p.multiplicity) * v;
}

// ------------------------------------------------------------------------- class G

std::vector<GeometryCheck> geometry_checks(const net::Network& nw, const PlantData& plant) {
  std::vector<GeometryCheck> out;
  // The pressurizer is the pressure boundary of M1 (ADR 0070 s1): not a node of the flow
  // model, but a component volume of the class G accounting (plant.kv, DCD T5.1.1-3).
  const real pzr = plant.number("rcs.volume.pressurizer");
  auto add = [&](std::string id, const std::vector<std::vector<std::string>>& pipes,
                 const std::vector<std::vector<std::string>>& nodes, const std::vector<std::string>& names) {
    GeometryCheck g;
    g.id = std::move(id);
    for (std::size_t k = 0; k < pipes.size(); ++k)
      g.copies.emplace_back(names.at(k), volume_of(nw, pipes[k], nodes[k]));
    g.model = g.copies.front().second;
    g.parts = join(pipes.front(), nodes.front());
    if (g.copies.size() == 1) g.copies.clear();
    out.push_back(std::move(g));
  };
  // G1: vessel = downcomer, core, bypass, upper-head stub pipes + the four vessel nodes.
  add("G1", {{"DC", "CORE", "BYP", "UHP"}}, {{"RV_IN", "LP", "UP", "UH"}}, {"vessel"});
  // G2: steam generator primary side, each.
  add("G2", {{"TUBES1"}, {"TUBES2"}}, {{"SG1_IN", "SG1_OUT"}, {"SG2_IN", "SG2_OUT"}}, {"SG1", "SG2"});
  // G3: reactor coolant pump, each: the volume node of the pump (ADR 0065, ADR 0071 s4).
  add("G3", {{}, {}, {}, {}}, {{"P1A"}, {"P1B"}, {"P2A"}, {"P2B"}}, {"P1A", "P1B", "P2A", "P2B"});
  {
    GeometryCheck g4;
    g4.id = "G4";
    g4.model = pzr;
    g4.parts = "component volume rcs.volume.pressurizer (plant.kv; PZR is the pressure boundary, ADR 0070)";
    out.push_back(std::move(g4));
  }
  // G5: hot leg, each; the Loop 2 hot leg is split at the surge nozzle. The tee JSURGE takes
  // its volume A D from HL2A and HL2B (primary.net), so Loop 2 is HL2A + HL2B + JSURGE.
  add("G5", {{"HL1"}, {"HL2A", "HL2B"}}, {{}, {"JSURGE"}}, {"HL1", "HL2"});
  // G6: cold leg, each = suction leg + discharge leg (plant.kv rcs.volume.cold_leg).
  add("G6", {{"SL1A", "CL1A"}, {"SL1B", "CL1B"}, {"SL2A", "CL2A"}, {"SL2B", "CL2B"}}, {{}, {}, {}, {}},
      {"1A", "1B", "2A", "2B"});
  add("G7", {{"SURGE"}}, {{}}, {"SURGE"});
  // G8: everything in the network plus the pressurizer (the DCD total includes the spray
  // line, 0.45 m3, which the M1 network does not model). A reservoir node has no volume.
  GeometryCheck g8;
  g8.id = "G8";
  for (const auto& p : nw.pipes) g8.model += pipe_volume(p);
  for (const auto& n : nw.nodes) g8.model += n.volume;
  g8.model += pzr;
  g8.parts = "all pipes (with multiplicity) + all nodes of the network + the pressurizer component volume";
  out.push_back(std::move(g8));
  return out;
}

// ------------------------------------------------------------------------- class C

std::vector<CalibrationSite> calibration_sites(const net::Network& nw) {
  struct Def {
    const char *id, *equation, *where, *basis;
    real initial;
    std::vector<std::string> pipes, nodes;
  };
  const std::vector<Def> defs = {
      {"K_SG_PRIMARY", "A9",
       "half at the tube inlet port (SGk_IN -> TUBESk) and half at the tube outlet port (TUBESk -> SGk_OUT) of both "
       "steam generators, referred to the tube flow area",
       "ADR 0023 s2", 0.0, {"TUBES1", "TUBES2"}, {"SG1_IN", "SG1_OUT", "SG2_IN", "SG2_OUT"}},
      {"K_BYPASS", "A11 (3.0 %)", "uniform over BYP, A_ref = BYP area; K/A^2 reported",
       "ADR 0023 s5; ADR 0071 s1 (area 0.17475 m2, K uniform over BYP)", 0.0, {"BYP"}, {"LP", "UP"}},
      {"K_VESSEL_C1", "C1", "port RV_IN -> DC (inlet nozzle to downcomer junction)",
       "ADR 0023 s2; ADR 0071 s2 (irrecoverable loss between the stations)", 0.0, {"DC"}, {"RV_IN"}},
      {"K_VESSEL_C2", "C2", "port LP -> CORE (core inlet)", "ADR 0023 s2; ADR 0071 s2 (irrecoverable loss between the stations)", 0.0,
       {"CORE"}, {"LP"}},
      {"K_VESSEL_C3", "C3", "uniform over CORE (active length)", "ADR 0023 s2; ADR 0071 s2 (irrecoverable loss between the stations)",
       0.0, {"CORE"}, {}},
      {"K_VESSEL_C4", "C4", "ports UP -> HL1 and UP -> HL2A (outlet nozzle junction)",
       "ADR 0023 s2; ADR 0071 s2 (irrecoverable loss between the stations)", 0.0, {"HL1", "HL2A"}, {"UP"}},
      {"H_SECONDARY", "A4",
       "secondary-side coefficient of the sink at T_sat(F4) over the heated 19.391 m of TUBES1 and TUBES2",
       "ADR 0023 s7, s8; series wall model of ADR 0069 s3 (apr1400::SgTubeWall), theta0 = registry magnitude (ADR 0071 s6)", 7541.0, {"TUBES1", "TUBES2"}, {}},
  };
  std::vector<CalibrationSite> out;
  for (const auto& d : defs) {
    CalibrationSite s{d.id, d.equation, d.where, d.basis, d.initial, true};
    for (const auto& p : d.pipes) s.sites_exist = s.sites_exist && nw.pipe_index(p) != net::npos;
    for (const auto& n : d.nodes) s.sites_exist = s.sites_exist && nw.node_index(n) != net::npos;
    out.push_back(std::move(s));
  }
  return out;
}

// ------------------------------------------------------------------------- inventory

std::vector<Component> component_inventory(const net::Network& nw, const M1Options& opt) {
  std::vector<Component> out;
  // P3: the steady residual of a pipe network, with the declared stagnant branches.
#if __has_include("stdg/steady/network_steady.hpp")
  constexpr bool network_steady = true;
#else
  constexpr bool network_steady = false;
#endif
  out.push_back({"steady residual of a pipe network with declared stagnant branches (steady::NetworkSteady)",
                 "every class P and C quantity; certificate; calibration; null transient", network_steady,
                 "header stdg/steady/network_steady.hpp present: " + std::string(network_steady ? "yes" : "no") +
                     "; M1Model (model.hpp) builds it on primary.net with the D83 accessors",
                 "P3 of ADR 0068 (WP-NSS, #173, #184); stagnant rows by ADR 0070 s3"});
  // P1: sources in the pipes of a network (friction, form loss, prescribed heat, wall slot).
  constexpr bool law_sources = dg::WallHeat<dg::NoWallHeat, euler::stiffened_gas>;
  out.push_back({"pipe law with sources in network pipes: friction, form loss, prescribed linear heat rate, "
                 "wall heat slot",
                 "A9-A17, B4.p, B6.p, C1-C5, the six loss parameters; every temperature, A8, A18, A19, F1, H_SECONDARY",
                 law_sources,
                 "dg::EulerSourceLaw with the wall slot over any EOS and scalar (real, dual<1>, complex): " +
                     std::string(law_sources ? "yes" : "no"),
                 "P1 of ADR 0068 (#166, #178)"});
  // This pull request: what fills the two heat slots (ADR 0069).
  out.push_back({"core heat rate and steam generator wall term in their steady limit (B1, B2)",
                 "every temperature, A8, A18, A19, F1, H_SECONDARY", true,
                 "apr1400::CoreHeat and apr1400::SgTubeWall (app/apr1400/m1/walls.hpp) are compiled into this driver",
                 "WP-S1 (this PR, ADR 0069)"});
  // P2: the pump as a volume node of the network.
  const bool placeholder = pumps_are_placeholders(nw);
  out.push_back({"homologous pump as a volume node of the network",
                 "loop momentum balance (A9 with K_SG_PRIMARY), pump heat", !placeholder,
                 "pump statements of primary.net carry the dp= placeholder: " + std::string(placeholder ? "yes" : "no"),
                 "P2 of ADR 0068 (#167)"});
  // P7: the pump table.
  bool table_ok = false;
  std::string table_note = "no path given (D30: the file is user-supplied, data/pump/README.md)";
  if (!opt.pump_table.empty()) {
    try {
      const auto data = pump::read_homologous_tables(opt.pump_table);
      table_ok = true;
      table_note = "read and validated: " + data.head.provenance +
                   "; SHA-256 is checked by tools/pump/homologous_data.py (test_pump_inac_sha256)";
    } catch (const std::exception& e) {
      table_note = std::string("unreadable: ") + e.what();
    }
  }
  out.push_back({"pump curve set INAC 2015 (U4)", "pump head at the operating flow, shaft power", table_ok, table_note,
                 "P7 of ADR 0068: the user (D30, D31); absent in hosted CI"});
  // P6: the EOS of the gate. The generic junction thermodynamics exist (P1), the gate EOS does not.
  out.push_back({"IF97 water EOS of the gate (the EOS the gate is judged with)",
                 "every temperature (tolerance 0.33 K), volumetric flows, A8", false,
                 "not in this tree (#125, the L2 gate). A trial EOS, candidate (B) of data/eos/if97_surrogate_B.txt "
                 "(table format v1), runs through the generic junction thermodynamics and is selected with "
                 "--eos-table; it is not the gate EOS",
                 "P6 (#125 and the L2 gate)"});
  // This pull request: the pressurizer boundary (ADR 0070 s1).
  const std::size_t pz = nw.node_index("PZR");
  const bool pzr_boundary = pz != net::npos && nw.nodes[pz].kind == net::NodeKind::reservoir;
  out.push_back({"pressurizer pressure boundary at the upper end of the surge line (U1, ADR 0070)",
                 "pressure level of B4.p, B6.p; no border", pzr_boundary,
                 "PZR in primary.net is a " +
                     std::string(pz == net::npos ? "absent" : net::to_string(nw.nodes[pz].kind)) + " node",
                 "WP-S1 (this PR)"});
  return out;
}

bool inventory_complete(const std::vector<Component>& c) {
  for (const auto& x : c)
    if (!x.available) return false;
  return true;
}

std::string missing_components(const std::vector<Component>& c) {
  std::string s;
  for (const auto& x : c)
    if (!x.available) s += "  - " + x.name + " [" + x.supplied_by + "]\n";
  return s;
}

// ------------------------------------------------------------------------- input checks

std::vector<InputCheck> input_checks(const net::Network& nw, const PlantData& plant, const M1Options& opt) {
  std::vector<InputCheck> out;
  auto area = [&](const char* p) { return pipe_of(nw, p).mesh.area.front(); };
  auto add = [&](std::string what, std::string key, real network) {
    InputCheck c{std::move(what), key, plant.number(key), network, 0};
    c.relative = std::abs(c.network - c.plant) / std::abs(c.plant);
    out.push_back(std::move(c));
  };
  add("core flow area, m2", "core.flow_area", area("CORE"));
  add("core active length, m", "core.active_length", pipe_of(nw, "CORE").length());
  add("bypass model flow area, m2 (U6: 3 % of the core flow area, ADR 0071 s1)", "bypass.model_flow_area",
      area("BYP"));
  add("SG tube flow area, m2", "sg.tube_flow_area_total", area("TUBES1"));
  add("SG tube flow path, m", "sg.tube_length_flow_path", pipe_of(nw, "TUBES1").length());
  add("hot leg volume, m3", "hot_leg.volume", pipe_volume(pipe_of(nw, "HL1")));
  add("suction leg volume, m3", "suction_leg.volume", pipe_volume(pipe_of(nw, "SL1A")));
  add("discharge leg volume, m3", "discharge_leg.volume", pipe_volume(pipe_of(nw, "CL1A")));
  add("surge line volume, m3", "surge_line.volume", pipe_volume(pipe_of(nw, "SURGE")));
  add("RCP volume, m3 (pump volume node, ADR 0065)", "rcp.water_volume", node_of(nw, "P1A").volume);
  // The reservoir PZR (ADR 0070 s1): T = T_sat(A3), p = p(A3) + rho_sat g (z_level - z_end).
  const net::Node& pz = nw.nodes.at(node_index_of(nw, "PZR"));
  if (pz.kind == net::NodeKind::reservoir) {
    const real Ts = eos::if97::Tsat(opt.p_A3);
    const auto sat = eos::if97::saturation_T(Ts);
    if (!sat) throw std::runtime_error("input_checks: IF97 saturation at A3 failed");
    const real z_end = nw.connections.at(pz.connections.at(0)).elevation;
    const real g = std::sqrt(nw.gravity[0] * nw.gravity[0] + nw.gravity[1] * nw.gravity[1] +
                             nw.gravity[2] * nw.gravity[2]);
    const real p = opt.p_A3 + sat->liquid.props.rho * g * (plant.number("pzr.liquid_level_top_elevation") - z_end);
    auto add_value = [&](std::string what, std::string key, real ref, real network) {
      out.push_back({std::move(what), std::move(key), ref, network, std::abs(network - ref) / std::abs(ref)});
    };
    add_value("reservoir PZR pressure, Pa: A3 + rho_sat(A3) g (level - SURGE end), IF97", "PZR p=",
              p, pz.params.at("p").value(0));
    add_value("reservoir PZR temperature, K: T_sat(A3), IF97", "PZR T=", Ts, pz.params.at("T").value(0));
  }
  return out;
}

// ------------------------------------------------------------------------- stagnant branches

std::vector<StagnantBranch> stagnant_branches(const net::Network& nw, const M1Options& opt) {
  const real Ts = eos::if97::Tsat(opt.p_A3);
  std::vector<StagnantBranch> out;
  const net::Node& pz = nw.nodes.at(node_index_of(nw, "PZR"));
  const real T_res = pz.params.contains("T") ? pz.params.at("T").value(0) : Ts;
  out.push_back({"U34", {"SURGE"}, {}, T_res, opt.T_A4, Ts,
                 "surge line to the pressure boundary: the reservoir temperature, T_sat(A3) (ADR 0070 s2)"});
  out.push_back({"U35", {"UHP"}, {"UH"}, opt.T_A5, opt.T_A4, Ts,
                 "upper-head stub and dead-end volume: the DCD hot-leg temperature A5 (ADR 0070 s2)"});
  for (const auto& b : out) {
    for (const auto& p : b.pipes) (void)pipe_of(nw, p);
    for (const auto& n : b.nodes) (void)node_of(nw, n);
  }
  return out;
}

// ------------------------------------------------------------------------- driver

// First solve with the trial EOS (opt.eos_table): the continuation at the initial parameters
// with KINSOL defaults, the certificate of ADR 0082 (a) to (d) with the rank and the stagnation
// bound, the rank of the system as drawn, and the quantities of targets.json. The inventory is
// not complete (P6, P7), so the verdict stays FAIL: the results file carries these figures, the
// outcome and the message say why they are not a gate result.
static void trial_solve(M1Run& run, const M1Options& opt, const PlantData& plant) {
  std::ostringstream o;
  char buf[512];
  M1Model m(opt, plant, opt.eos_table);
  solver::Context ctx;
  const auto theta = m.initial_theta();
  auto w = m.initial_state();
  o << m.eos_description() << "\n";
  std::snprintf(buf, sizeof buf, "unknowns %zu, EOS operation count of the network %ld\n", m.unknowns(),
                m.operation_count());
  o << buf;
  steady::Status stage1_status = steady::Status::failed;
  bool have_state = false;
  if (!opt.state_file.empty()) {
    std::ifstream in(opt.state_file, std::ios::binary);
    if (in) {
      in.read(reinterpret_cast<char*>(w.data()), static_cast<std::streamsize>(w.size() * sizeof(real)));
      have_state = static_cast<std::size_t>(in.gcount()) == w.size() * sizeof(real);
      if (have_state) o << "state read from " << opt.state_file << " (continuation not repeated)\n";
    }
  }
  if (!have_state) {
    auto s1 = m.stage1(ctx, w, theta);
    w = std::move(s1.w);
    const auto& r = s1.report;
    stage1_status = r.status;
    std::snprintf(buf, sizeof buf,
                  "stage 1 (continuation, KINSOL defaults): %s, %ld pseudo steps (%ld rejected), Newton %ld, "
                  "residuals %ld, Krylov %ld; max scaled residual %.3e\n",
                  steady::to_string(r.status), r.pseudo_steps, r.rejected_steps, r.counts.newton, r.counts.residuals,
                  r.counts.krylov, r.certificate.max_scaled_residual);
    o << buf;
    if (!opt.state_file.empty()) {
      std::ofstream out(opt.state_file, std::ios::binary);
      out.write(reinterpret_cast<const char*>(w.data()), static_cast<std::streamsize>(w.size() * sizeof(real)));
    }
  }
  auto nc = m.certify(ctx, w, theta);
  auto cert_line = [&](const char* tag, const steady::Certificate& c) {
    std::snprintf(buf, sizeof buf, "  %-34s %s, max scaled residual %.3e, %ld calls\n", tag,
                  steady::to_string(c.status), c.max_scaled_residual, c.calls);
    o << buf;
    if (!c.message.empty()) o << "      " << c.message << "\n";
  };
  o << "Certificate of ADR 0082\n";
  cert_line("(a) unmodified residual probe", nc.unmodified);
  cert_line("(b) solved system probe", nc.solved);
  std::snprintf(buf, sizeof buf,
                "  (c) rank of the solved system: %s, sigma_min %.6e, sigma_max %.6e, ratio %.3e, gamma_n %.3e\n",
                !nc.rank.evaluated ? "not evaluated" : (nc.rank.deficient ? "DEFICIENT" : "regular"),
                nc.rank.sigma_min, nc.rank.sigma_max, nc.rank.ratio, nc.rank.gamma_n);
  o << buf;
  const auto& sg = nc.stagnation;
  std::snprintf(buf, sizeof buf,
                "  (d) stagnation bound: B = %.6e (n = %zu, gamma_n %.3e, s = %.3e, sigma_min %.6e): %s\n", sg.factor,
                sg.dimension, sg.gamma_n, sg.scaled_residual, sg.sigma_min,
                sg.stagnant() ? "every declared branch at or below the bound"
                              : (sg.available() ? "a branch exceeds the bound" : "bound not available (B >= 1 or not finite)"));
  o << buf;
  for (const auto& b : sg.branches) {
    std::snprintf(buf, sizeof buf, "      branch %-12s max|u| %.3e m/s, bound velocity %.3e m/s, ratio %.3e\n",
                  b.id.c_str(), b.max_velocity, b.bound_velocity, b.ratio);
    o << buf;
  }
  cert_line("certificate (a) to (d)", nc.certificate);
  // Smallest max|u| over the pipes that are not declared (ADR 0082 s7).
  const auto& declared = m.stagnant_pipe_names();
  std::string smallest;
  real smallest_u = std::numeric_limits<real>::infinity();
  for (const auto& [name, u] : m.pipe_max_velocity(w)) {
    if (std::find(declared.begin(), declared.end(), name) != declared.end()) continue;
    if (u < smallest_u) {
      smallest_u = u;
      smallest = name;
    }
  }
  std::snprintf(buf, sizeof buf, "  smallest max|u| over the undeclared pipes: %.4e m/s (%s)\n", smallest_u,
                smallest.c_str());
  o << buf;
  o << "Rank evidence (D84), dense SVD of the D17-scaled Jacobian\n";
  for (const auto& e : m.rank(ctx, w, theta, true)) {
    const auto& r = e.report;
    std::snprintf(buf, sizeof buf,
                  "  %s\n      n %zu, %s, sigma_min %.6e, sigma_max %.6e, ratio %.3e, gamma_n %.3e, sigma_min/gamma_n "
                  "%.3e\n",
                  e.what.c_str(), e.dimension, !r.evaluated ? "not evaluated" : (r.deficient ? "DEFICIENT" : "regular"),
                  r.sigma_min, r.sigma_max, r.ratio, r.gamma_n, r.gamma_n > 0 ? r.sigma_min / r.gamma_n : 0.0);
    o << buf;
    if (r.deficient && !r.largest_components.empty()) {
      o << "      largest components of the singular vector:";
      for (std::size_t i = 0; i < r.largest_components.size() && i < 8; ++i)
        o << " " << r.largest_components[i] << " (" << r.singular_vector[static_cast<std::size_t>(r.largest_components[i])]
          << ")";
      o << "\n";
    }
  }
  o << "Quantities (targets.json ids, si_unit)\n";
  for (const auto& [id, v] : m.quantities(w, theta)) {
    std::snprintf(buf, sizeof buf, "  %-8s %.8g\n", id.c_str(), v);
    o << buf;
    run.evidence.quantities.emplace_back(id, v);
  }
  run.evidence.certificate = nc.certificate;
  run.evidence.outcome = steady::Status::failed;
  run.steady_state_run = true;
  run.message = "TRIAL solve, not a gate result: the inventory is incomplete (P6 gate EOS, P7 pump table); stage 1 "
                "status " + std::string(have_state ? "(state read from file)" : steady::to_string(stage1_status)) +
                "; certificate " + steady::to_string(nc.certificate.status);
  run.trial_report = o.str();
}

M1Run run_m1(const M1Options& opt) {
  M1Run run;
  const PlantData plant = PlantData::load(opt.plant_path);
  run.network = load_m1_network(opt.net_path, opt.degree);
  // The network builds as a WP-JCT EulerNetwork (topology, ports, node models). The
  // stiffened gas is only the carrier of the topology check: it is not the M1 water (P6).
  // The reservoir density comes from IF97 region 1 at its (p, T).
  if (opt.degree != 4) throw std::runtime_error("run_m1: only N = 4 is instantiated (ADR 0066, ADR 0071 s3)");
  jct::NetworkOptions jo;
  jo.density_from_temperature = [](real p, real T) {
    const auto st = eos::if97::evaluate_pT(eos::if97::Equation::region1, p, T);
    if (!st) throw std::runtime_error("run_m1: IF97 region 1 density failed at a reservoir");
    return st->props.rho;
  };
  for (const real f : {1.0, 0.5}) {
    const net::Network nw = f == 1.0 ? run.network : load_m1_network(opt.net_path, opt.degree, f);
    jct::EulerNetwork<euler::stiffened_gas, 4> en(nw, euler::stiffened_gas{}, jo);
    Resolution r;
    r.h_max_factor = f;
    r.elements = nw.total_elements;
    r.tube_elements = nw.pipes[nw.pipe_index("TUBES1")].num_elements();
    r.unknowns = en.size();
    run.resolutions.push_back(r);
  }
  run.unknowns = run.resolutions.front().unknowns;
  run.geometry = geometry_checks(run.network, plant);
  run.calibration = calibration_sites(run.network);
  run.components = component_inventory(run.network, opt);
  run.inputs = input_checks(run.network, plant, opt);
  run.stagnant = stagnant_branches(run.network, opt);
  // Pump input report at M and 2M (ADR 0031 s8, ADR 0071 s7) when the table is there.
  if (!opt.pump_table.empty()) {
    try {
      const auto data = pump::read_homologous_tables(opt.pump_table);
      pump::RatedData rated;
      rated.head = plant.number("rcp.rated_head");
      rated.flow = plant.number("rcp.rated_volumetric_flow");
      rated.speed = plant.number("rcp.rated_speed") * 2 * std::numbers::pi / 60;
      // rho_R from the rated pressure rise rho g H (plant.kv, D4 T4.4-9 density)
      rated.density = plant.number("rcp.rated_head_pressure_rise") / (pump::standard_gravity * rated.head);
      // tau_R from the rated brake power: eta_R = rho g H Q / P_brake (U5)
      rated.torque = plant.number("rcp.rated_brake_power") / rated.speed;
      rated.inertia = plant.number("rcp.rotating_inertia_min");
      run.pump_input_report = pump::input_report(data, opt.pump_fit_order, rated, 1.0, opt.pump_flow_ratio).format();
    } catch (const std::exception& e) {
      run.pump_input_report = std::string("pump input report not made: ") + e.what();
    }
  }

  steady::Evidence& ev = run.evidence;
  ev.gate = "M1";
  for (const auto& g : run.geometry) ev.quantities.emplace_back(g.id, g.model);
  std::string missing;
  for (const auto& c : run.components)
    if (!c.available) missing += (missing.empty() ? "" : "; ") + c.name + " [" + c.supplied_by + "]";
  if (!inventory_complete(run.components)) {
    if (!opt.eos_table.empty()) trial_solve(run, opt, plant);
    if (run.steady_state_run) return run;
    // D48: no certificate solve was made; the results file says so and carries the outcome.
    ev.outcome = steady::Status::failed;
    ev.certificate.status = steady::Status::not_certified;
    ev.certificate.calls = 0;
    ev.certificate.max_scaled_residual = std::numeric_limits<real>::quiet_NaN();
    ev.certificate.message = "steady state not run: missing model components: " + missing;
    run.message = ev.certificate.message;
    return run;
  }
  // Every component present: step 5 belongs here (continuation with Alg. 4.8, staged
  // calibration of the seven parameters, certificate, null transient). It cannot be written
  // against interfaces that do not exist yet; reaching this point is a contract violation so
  // that a build with the components cannot silently produce a results file without a run.
  throw contract_violation("run_m1: all M1 components present but the steady-state step is not implemented");
}

std::string report(const M1Run& run) {
  std::ostringstream o;
  char buf[512];
  o << "APR1400 M1 driver (WP-S1): primary side, with the secondary side imposed and the walls in their steady "
       "limit\n";
  o << "network: " << run.network.pipes.size() << " pipes, " << run.network.nodes.size() << " nodes, "
    << run.network.total_elements << " elements; EulerNetwork unknowns per slab: " << run.unknowns << "\n";
  for (const auto& r : run.resolutions) {
    std::snprintf(buf, sizeof buf, "  h_max x %.2g: %zu elements (%zu per tube pipe), %zu unknowns per slab\n",
                  r.h_max_factor, r.elements, r.tube_elements, r.unknowns);
    o << buf;
  }
  o << "\n";
  o << "Model components\n";
  for (const auto& c : run.components) {
    o << "  [" << (c.available ? "present" : "MISSING") << "] " << c.name << "\n      needed for: " << c.needed_for
      << "\n      evidence: " << c.evidence << "\n      supplied by: " << c.supplied_by << "\n";
  }
  o << "\nGeometry (class G), m3\n";
  for (const auto& g : run.geometry) {
    std::snprintf(buf, sizeof buf, "  %-3s %12.6f  %s\n", g.id.c_str(), g.model, g.parts.c_str());
    o << buf;
    for (const auto& [name, v] : g.copies) {
      std::snprintf(buf, sizeof buf, "        %-6s %12.6f\n", name.c_str(), v);
      o << buf;
    }
  }
  o << "\nCalibrated parameters (class C)\n";
  for (const auto& s : run.calibration) {
    std::snprintf(buf, sizeof buf, "  %-12s eq. on %-12s theta0 %-8g sites %s\n", s.id.c_str(), s.equation.c_str(),
                  s.initial, s.sites_exist ? "found" : "MISSING");
    o << buf << "      " << s.where << "\n      basis: " << s.basis << "\n";
  }
  o << "\nplant.kv against primary.net (reported, not judged)\n";
  for (const auto& c : run.inputs) {
    std::snprintf(buf, sizeof buf, "  %-40s plant %12.6g  network %12.6g  rel. diff %.2e  (%s)\n", c.key.c_str(),
                  c.plant, c.network, c.relative, c.what.c_str());
    o << buf;
  }
  o << "\nDeclared stagnant branches (class I, ADR 0070 s2; rows replaced in NetworkSteady, P3)\n";
  for (const auto& b : run.stagnant) {
    std::string where;
    for (const auto& p : b.pipes) where += (where.empty() ? "" : ", ") + p;
    for (const auto& n : b.nodes) where += (where.empty() ? "" : ", ") + n;
    std::snprintf(buf, sizeof buf, "  %-4s %-10s T = %.3f K, range %.3f to %.3f K\n", b.assumption.c_str(),
                  where.c_str(), b.temperature, b.range_lo, b.range_hi);
    o << buf << "      " << b.basis << "\n";
  }
  o << "\nPump input report (ADR 0031 s8; M = 128 is the M1 input, 2M = 256 reported, ADR 0071 s7)\n";
  o << (run.pump_input_report.empty() ? std::string("  not made: no pump table (P7)\n") : run.pump_input_report);
  if (!run.trial_report.empty()) o << "\nTrial solve\n" << run.trial_report;
  o << "\nsteady state: " << (run.steady_state_run ? "run" : "not run") << "\n  " << run.message << "\n";
  return o.str();
}

}  // namespace stdg::apr1400
