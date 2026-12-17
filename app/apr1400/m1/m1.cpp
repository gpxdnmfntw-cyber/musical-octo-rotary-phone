// APR1400 gate M1 driver (WP-S1, issue #89). See m1.hpp.

#include "m1.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "stdg/dg/euler_law.hpp"
#include "stdg/eos/surrogate_a/euler_adapter.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/jct/network.hpp"
#include "stdg/jct/thermo.hpp"
#include "stdg/net/parse.hpp"
#include "stdg/pump/homologous.hpp"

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

net::Network load_m1_network(const std::string& path, int degree) {
  auto spec = net::parse_network(read_file(path), path);
  for (auto& p : spec.pipes) p.degree = degree;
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

std::vector<GeometryCheck> geometry_checks(const net::Network& nw) {
  std::vector<GeometryCheck> out;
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
  // G3: reactor coolant pump, each. The pump statements of primary.net are WP-JCT direct
  // junctions with V = 0 until the pump node is in the format (#68; design brief B7).
  add("G3", {{}, {}, {}, {}}, {{"P1A"}, {"P1B"}, {"P2A"}, {"P2B"}}, {"P1A", "P1B", "P2A", "P2B"});
  add("G4", {{}}, {{"PZR"}}, {"PZR"});
  // G5: hot leg, each; the Loop 2 hot leg is split at the surge nozzle (direct junction, V = 0).
  add("G5", {{"HL1"}, {"HL2A", "HL2B"}}, {{}, {}}, {"HL1", "HL2"});
  // G6: cold leg, each = suction leg + discharge leg (plant.kv rcs.volume.cold_leg).
  add("G6", {{"SL1A", "CL1A"}, {"SL1B", "CL1B"}, {"SL2A", "CL2A"}, {"SL2B", "CL2B"}}, {{}, {}, {}, {}},
      {"1A", "1B", "2A", "2B"});
  add("G7", {{"SURGE"}}, {{}}, {"SURGE"});
  // G8: everything in the network (the DCD total includes the spray line, 0.45 m3, which the
  // M1 network does not model).
  GeometryCheck g8;
  g8.id = "G8";
  for (const auto& p : nw.pipes) g8.model += pipe_volume(p);
  for (const auto& n : nw.nodes) g8.model += n.volume;
  g8.parts = "all pipes (with multiplicity) + all nodes of the network";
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
       "ADR 0023 s5; distribution and area: design brief B4 (pending)", 0.0, {"BYP"}, {"LP", "UP"}},
      {"K_VESSEL_C1", "C1", "port RV_IN -> DC (inlet nozzle to downcomer junction)",
       "ADR 0023 s2; stations: design brief B5 (pending)", 0.0, {"DC"}, {"RV_IN"}},
      {"K_VESSEL_C2", "C2", "port LP -> CORE (core inlet)", "ADR 0023 s2; stations: design brief B5 (pending)", 0.0,
       {"CORE"}, {"LP"}},
      {"K_VESSEL_C3", "C3", "uniform over CORE (active length)", "ADR 0023 s2; stations: design brief B5 (pending)",
       0.0, {"CORE"}, {}},
      {"K_VESSEL_C4", "C4", "ports UP -> HL1 and UP -> HL2A (outlet nozzle junction)",
       "ADR 0023 s2; stations: design brief B5 (pending)", 0.0, {"HL1", "HL2A"}, {"UP"}},
      {"H_SECONDARY", "A4",
       "secondary-side coefficient of the sink at T_sat(F4) over the heated 19.391 m of TUBES1 and TUBES2",
       "ADR 0023 s7, s8; wall model: design brief B2 (pending)", 7541.0, {"TUBES1", "TUBES2"}, {}},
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
  // 1. A steady residual of a pipe network for the WP-SS driver.
#if __has_include("stdg/steady/network_steady.hpp")
  constexpr bool network_steady = true;
#else
  constexpr bool network_steady = false;
#endif
  out.push_back({"steady residual of a pipe network (steady::SteadySystem)",
                 "every class P and C quantity; certificate; calibration; null transient", network_steady,
                 "header stdg/steady/network_steady.hpp present: " + std::string(network_steady ? "yes" : "no") +
                     " (WP-SS has SlabSteady for one pipe only, docs/steady.md s9)",
                 "design brief A1: WP-S1 or a WP-SS follow-up (#146)"});
  // 2./3. Sources in the pipes of a network: friction, form losses, core heat, SG sink.
  constexpr bool law_sources = dg::EulerLaw<euler::stiffened_gas>::has_source;
  out.push_back({"wall friction and form losses in network pipes",
                 "A9-A17, B4.p, B6.p, C1-C5 and the six form-loss parameters", law_sources,
                 "dg::EulerLaw<E>::has_source = " + std::string(law_sources ? "true" : "false") +
                     " (the law jct::EulerNetwork is built on)",
                 "WP-FRIC kernels (#119) wired into the network law: design brief A2 (#150 or WP-HSI #130)"});
  out.push_back({"core heat source and steam generator heat sink in network pipes",
                 "every temperature, A8, A18, A19, F1, H_SECONDARY", law_sources,
                 "dg::EulerLaw<E>::has_source = " + std::string(law_sources ? "true" : "false"),
                 "WP-HSI (#130): source hook in the system slab"});
  // 4. Pump.
  const bool placeholder = pumps_are_placeholders(nw);
  out.push_back({"homologous pump node in the network", "loop momentum balance (A9 with K_SG_PRIMARY), G3, pump heat",
                 !placeholder,
                 "pump statements of primary.net carry dp= (WP-JCT placeholder): " +
                     std::string(placeholder ? "yes" : "no"),
                 "#68 (net format) and the coupling of pump::PumpNode to jct::EulerNetwork"});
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
                 "the user (D30, D31); absent in hosted CI"});
  // 5. Water with a temperature in the junction thermodynamics.
  constexpr bool eos_ok = JunctionThermo<eos::surrogate_a::euler_eos>;
  out.push_back({"IF97-class water EOS in junction and port thermodynamics",
                 "every temperature (tolerance 0.33 K), volumetric flows, A8", eos_ok,
                 "jct::thermo_of(surrogate_a::euler_eos) exists: " + std::string(eos_ok ? "yes" : "no") +
                     " (only the closed-form stiffened gas has one)",
                 "WP-EOS1 (#125) and the L2 gate"});
  // 6. Pressurizer boundary.
  const std::size_t pz = nw.node_index("PZR");
  const bool pzr_boundary = pz == net::npos || nw.nodes[pz].kind == net::NodeKind::reservoir;
  out.push_back({"pressurizer pressure boundary at the liquid level (U1)", "pressure level of B4.p, B6.p; no border",
                 pzr_boundary,
                 "PZR in primary.net is a " + std::string(pz == net::npos ? "absent" : net::to_string(nw.nodes[pz].kind)) +
                     " node",
                 "WP-S1, design brief B3 (pending)"});
  return out;
}

// ------------------------------------------------------------------------- input checks

std::vector<InputCheck> input_checks(const net::Network& nw, const PlantData& plant) {
  std::vector<InputCheck> out;
  auto area = [&](const char* p) { return pipe_of(nw, p).mesh.area.front(); };
  auto add = [&](std::string what, std::string key, real network) {
    InputCheck c{std::move(what), key, plant.number(key), network, 0};
    c.relative = std::abs(c.network - c.plant) / std::abs(c.plant);
    out.push_back(std::move(c));
  };
  add("core flow area, m2", "core.flow_area", area("CORE"));
  add("core active length, m", "core.active_length", pipe_of(nw, "CORE").length());
  add("bypass model flow area, m2 (U6 says 3 % of the core area: design brief B4)", "bypass.model_flow_area",
      area("BYP"));
  add("SG tube flow area, m2", "sg.tube_flow_area_total", area("TUBES1"));
  add("SG tube flow path, m", "sg.tube_length_flow_path", pipe_of(nw, "TUBES1").length());
  add("hot leg volume, m3", "hot_leg.volume", pipe_volume(pipe_of(nw, "HL1")));
  add("suction leg volume, m3", "suction_leg.volume", pipe_volume(pipe_of(nw, "SL1A")));
  add("discharge leg volume, m3", "discharge_leg.volume", pipe_volume(pipe_of(nw, "CL1A")));
  add("surge line volume, m3", "surge_line.volume", pipe_volume(pipe_of(nw, "SURGE")));
  add("pressurizer volume, m3", "rcs.volume.pressurizer", node_of(nw, "PZR").volume);
  add("RCP volume, m3 (pump node not in the format: design brief B7)", "rcp.water_volume",
      node_of(nw, "P1A").volume);
  return out;
}

// ------------------------------------------------------------------------- driver

M1Run run_m1(const M1Options& opt) {
  M1Run run;
  const PlantData plant = PlantData::load(opt.plant_path);
  run.network = load_m1_network(opt.net_path, opt.degree);
  // The network builds as a WP-JCT EulerNetwork (topology, ports, node models). The
  // stiffened gas is only the carrier of the topology check: it is not the M1 water (A5).
  if (opt.degree != 4) throw std::runtime_error("run_m1: only N = 4 is instantiated (design brief B6)");
  {
    jct::EulerNetwork<euler::stiffened_gas, 4> en(run.network, euler::stiffened_gas{});
    run.unknowns = en.size();
  }
  run.geometry = geometry_checks(run.network);
  run.calibration = calibration_sites(run.network);
  run.components = component_inventory(run.network, opt);
  run.inputs = input_checks(run.network, plant);

  steady::Evidence& ev = run.evidence;
  ev.gate = "M1";
  for (const auto& g : run.geometry) ev.quantities.emplace_back(g.id, g.model);
  std::string missing;
  for (const auto& c : run.components)
    if (!c.available) missing += (missing.empty() ? "" : "; ") + c.name + " [" + c.supplied_by + "]";
  if (!missing.empty()) {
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
  o << "APR1400 M1 driver (WP-S1): primary side, with the secondary side imposed\n";
  o << "network: " << run.network.pipes.size() << " pipes, " << run.network.nodes.size() << " nodes, "
    << run.network.total_elements << " elements; EulerNetwork unknowns per slab: " << run.unknowns << "\n\n";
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
  o << "\nsteady state: " << (run.steady_state_run ? "run" : "not run") << "\n  " << run.message << "\n";
  return o.str();
}

}  // namespace stdg::apr1400
