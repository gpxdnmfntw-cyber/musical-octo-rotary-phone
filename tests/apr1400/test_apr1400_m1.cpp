// The M1 driver of app/apr1400/m1 (WP-S1, issue #89) without the steady state: plant data,
// the M1 network, the geometry checks G1-G8, the class C parameter sites, the component
// inventory, and the results file it writes while a component is missing (D48).
//
// Bounds are round-off bounds (D16); no value is compared with the DCD here: that is the
// checker's task (WP-ACC, D28).

#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

#include "m1.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::apr1400;

namespace {

const std::string src = STDG_SOURCE_DIR;
const std::string net_file = src + "/app/apr1400/primary.net";
const std::string plant_file = src + "/app/apr1400/plant.kv";
constexpr real u = std::numeric_limits<real>::epsilon();

}  // namespace

STDG_TEST(plant_data_reads_every_line) {
  const PlantData d = PlantData::load(plant_file);
  std::printf("  plant.kv: %zu entries\n", d.size());
  STDG_CHECK(d.size() > 100);
  STDG_CHECK(d.number("rcs.volume.reactor_vessel") == 164.48);
  STDG_CHECK(d.entry("rcp.homologous_curves").not_public());
  bool threw = false;
  try {
    (void)d.number("bypass.flow_areas");  // not_public
  } catch (const std::runtime_error&) {
    threw = true;
  }
  STDG_CHECK(threw);
  threw = false;
  try {
    (void)PlantData::parse("a = 1 | m | src\na = 2 | m | src\n");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  STDG_CHECK(threw);
}

STDG_TEST(pipe_volume_is_length_times_area_for_constant_area) {
  const net::Network nw = load_m1_network(net_file, 4);
  for (const auto& p : nw.pipes) {
    const real a = p.mesh.area.front(), v = pipe_volume(p);
    const real ref = static_cast<real>(p.multiplicity) * a * p.length();
    // Round-off of the sum over elements and coefficients.
    const real bound = static_cast<real>(4 * p.num_elements() * p.mesh.n()) * u * ref;
    STDG_CHECK(std::abs(v - ref) <= bound);
  }
}

STDG_TEST(geometry_copies_agree_and_g8_is_the_sum) {
  const net::Network nw = load_m1_network(net_file, 4);
  const PlantData plant = PlantData::load(plant_file);
  const auto g = geometry_checks(nw, plant);
  STDG_CHECK(g.size() == 8);
  real g8 = 0;
  for (const auto& c : g) {
    std::printf("  %s %.6f m3 (%s)\n", c.id.c_str(), c.model, c.parts.c_str());
    for (const auto& [name, v] : c.copies) {
      std::printf("      %s %.15g\n", name.c_str(), v);
      // Copies of one component are built from the same numbers, up to the split of a pipe and
      // the written tee volume JSURGE V=0.95354 (A D = 0.9535399776, written to 1e-5 m3).
      STDG_CHECK(std::abs(v - c.model) <= 64 * u * std::abs(c.model) + 0.5e-5);
    }
    if (c.id == "G8") g8 = c.model;
  }
  // G8 counts every pipe and node once and the pressurizer component volume; the others count
  // the vessel, both SGs, four pumps, the pressurizer, both hot legs (Loop 2 with the tee
  // JSURGE), four cold legs and the surge line, which is all of it.
  const real parts = g[0].model + 2 * g[1].model + 4 * g[2].model + g[3].model + 2 * g[4].model +
                     4 * g[5].model + g[6].model;
  STDG_CHECK(std::abs(parts - g8) <= 64 * u * g8 + 0.5e-5);  // G5 counts HL1 twice (JSURGE V written to 1e-5)
  // G3 is the pump volume node (ADR 0065, 0071 s4) and G4 the pressurizer component volume.
  STDG_CHECK(g[2].model == plant.number("rcp.water_volume"));
  STDG_CHECK(g[3].model == plant.number("rcs.volume.pressurizer"));
}

STDG_TEST(primary_net_applies_the_rulings_of_issue_89) {
  const net::Network nw = load_m1_network(net_file, 4);
  const PlantData plant = PlantData::load(plant_file);
  // B4 (ADR 0071 s1): bypass area 3 % of the core flow area.
  const real a_byp = nw.pipes[nw.pipe_index("BYP")].mesh.area.front();
  STDG_CHECK(std::abs(a_byp - 0.03 * plant.number("core.flow_area")) <= 4 * u * a_byp);
  STDG_CHECK(a_byp == plant.number("bypass.model_flow_area"));
  // B3 (ADR 0070 s1): PZR is a reservoir at the SURGE end; its p and T agree with the
  // derivation from A3 to the 10 printed digits of primary.net.
  const std::size_t pz = nw.node_index("PZR");
  STDG_CHECK(pz != net::npos && nw.nodes[pz].kind == net::NodeKind::reservoir);
  M1Options opt;
  const auto in = input_checks(nw, plant, opt);
  int reservoir_rows = 0;
  for (const auto& c : in) {
    if (c.key != "PZR p=" && c.key != "PZR T=") continue;
    ++reservoir_rows;
    std::printf("  %s derived %.10g, primary.net %.10g, rel. %.2e\n", c.key.c_str(), c.plant, c.network, c.relative);
    STDG_CHECK(c.relative <= 1e-9);  // primary.net prints 10 significant digits
  }
  STDG_CHECK(reservoir_rows == 2);
  // B6 (ADR 0071 s3): one degree, TUBES at h_max 0.6, and h_max/2 doubles the elements (up to one
  // element lost to rounding in each of the pieces, whose ends are the ends of the heated length).
  const net::Network fine = load_m1_network(net_file, 4, 0.5);
  for (const char* t : {"TUBES1", "TUBES2"}) {
    const auto& p = nw.pipes[nw.pipe_index(t)];
    STDG_CHECK(p.mesh.n() == 5);
    for (std::size_t e = 0; e < p.num_elements(); ++e) STDG_CHECK(p.mesh.h(e) <= 0.6 * (1 + 4 * u));
    STDG_CHECK(fine.pipes[fine.pipe_index(t)].num_elements() >= 2 * p.num_elements() - 4);
  }
  // ADR 0070 s2: the two declared stagnant branches with their class I temperatures.
  const auto sb = stagnant_branches(nw, opt);
  STDG_CHECK(sb.size() == 2 && sb[0].assumption == "U34" && sb[1].assumption == "U35");
  STDG_CHECK(sb[0].temperature == nw.nodes[pz].params.at("T").value(0));
  STDG_CHECK(sb[1].temperature == opt.T_A5);
  for (const auto& b : sb) STDG_CHECK(b.range_lo == opt.T_A4 && b.range_hi > b.range_lo);
}

STDG_TEST(calibration_sites_are_the_m1_registry) {
  const net::Network nw = load_m1_network(net_file, 4);
  const auto s = calibration_sites(nw);
  const std::set<std::string> ids = {"K_SG_PRIMARY", "K_BYPASS",    "K_VESSEL_C1", "K_VESSEL_C2",
                                     "K_VESSEL_C3",  "K_VESSEL_C4", "H_SECONDARY"};
  std::set<std::string> got;
  for (const auto& c : s) {
    got.insert(c.id);
    STDG_CHECK(c.sites_exist);
  }
  STDG_CHECK(got == ids);  // seven parameters for seven targets (D23, steady-state.md 4.3)
}

STDG_TEST(missing_component_gives_the_d48_results_file) {
  M1Options opt;
  opt.net_path = net_file;
  opt.plant_path = plant_file;
  const M1Run run = run_m1(opt);
  std::fputs(report(run).c_str(), stdout);
  bool missing = false;
  for (const auto& c : run.components) {
    missing = missing || !c.available;
    if (!c.available) STDG_CHECK(!c.supplied_by.empty());
  }
  // The pieces of this PR are present (ADR 0069, 0070).
  for (const auto& c : run.components)
    if (c.supplied_by.find("this PR") != std::string::npos) STDG_CHECK(c.available);
  STDG_CHECK(run.resolutions.size() == 2 && run.resolutions[1].unknowns > run.resolutions[0].unknowns);
  if (!missing) return;  // then the gate test runs the steady state
  STDG_CHECK(!run.steady_state_run);
  STDG_CHECK(run.evidence.outcome && *run.evidence.outcome == steady::Status::failed);
  STDG_CHECK(run.evidence.certificate.calls == 0);
  STDG_CHECK(!run.evidence.null_transient);
  STDG_CHECK(run.evidence.quantities.size() == 8);  // class G only: nothing is estimated
  const std::string js = steady::to_json(run.evidence);
  STDG_CHECK(js.find("\"status\": \"not_certified\"") != std::string::npos);
  STDG_CHECK(js.find("\"max_scaled_residual\": null") != std::string::npos);
  STDG_CHECK(js.find("\"null_transient\": null") != std::string::npos);
}

int main() { return stdg::test::run_all(); }
