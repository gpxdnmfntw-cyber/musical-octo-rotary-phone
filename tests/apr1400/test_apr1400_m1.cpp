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
  const auto g = geometry_checks(nw);
  STDG_CHECK(g.size() == 8);
  real g8 = 0;
  for (const auto& c : g) {
    std::printf("  %s %.6f m3 (%s)\n", c.id.c_str(), c.model, c.parts.c_str());
    for (const auto& [name, v] : c.copies) {
      std::printf("      %s %.15g\n", name.c_str(), v);
      // Copies of one component are built from the same numbers, up to the split of a pipe.
      STDG_CHECK(std::abs(v - c.model) <= 64 * u * std::abs(c.model));
    }
    if (c.id == "G8") g8 = c.model;
  }
  // G8 counts every pipe and node once; the others count the vessel, both SGs, four pumps,
  // the pressurizer, both hot legs, four cold legs and the surge line, which is all of it.
  const real parts = g[0].model + 2 * g[1].model + 4 * g[2].model + g[3].model + 2 * g[4].model +
                     4 * g[5].model + g[6].model;
  STDG_CHECK(std::abs(parts - g8) <= 64 * u * g8);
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
