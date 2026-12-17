// Gate M1 (WP-S1, issue #89): the APR1400 primary loop with the secondary side imposed and the
// walls in their steady limit. Two tests are registered from this program
// (tests/apr1400/CMakeLists.txt):
//
//   test_apr1400_m1_gate     runs the M1 driver, writes the results file for the WP-ACC checker
//                            and asserts the D24 certificate of the steady state
//                            (steady-state.md section 4.4 item 1) and the null transient;
//   test_apr1400_m1_checker  (--checker) runs the WP-ACC checker (acceptance.py, PR #111) on
//                            that file for gate M1 and asserts its exit status 0. The 1 %
//                            verdict is the checker's, not this program's (D16, D28).
//
// Expected-failure marker (ADR 0072, under ADR 0040 s2): while the marker exists, CMake passes
// --marker-adr0072 and registers the test WILL_FAIL. With that flag the program returns failure
// if and only if the component inventory of the driver is incomplete (and, for --checker,
// acceptance.py is not in the tree), and prints what is missing; with a complete inventory it
// returns success without judging the solve, so the strict marker fails the run and has to be
// removed (with the flag, in the same CMake line). A marker therefore never hides a steady
// solve that fails. Without the flag the final condition is asserted.
//
// Without the user's pump table (D30, D31) the program exits 77 (skipped), as test_pump_inac.

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "m1.hpp"
#include "test_util.hpp"

using namespace stdg;

namespace {

bool g_checker = false;

apr1400::M1Options options() {
  apr1400::M1Options opt;
  opt.net_path = std::string(STDG_SOURCE_DIR) + "/app/apr1400/primary.net";
  opt.plant_path = std::string(STDG_SOURCE_DIR) + "/app/apr1400/plant.kv";
  opt.pump_table = STDG_PUMP_INAC_FILE;
  return opt;
}

const std::string acceptance = std::string(STDG_SOURCE_DIR) + "/app/apr1400/validation/acceptance.py";

/// Marker mode: 1 iff an input of ADR 0072 s1 is missing, else 0 (the solve is not judged).
int marker_mode() {
  const apr1400::M1Options opt = options();
  const net::Network nw = apr1400::load_m1_network(opt.net_path, opt.degree);
  std::string missing = apr1400::missing_components(apr1400::component_inventory(nw, opt));
  if (g_checker && !std::filesystem::exists(acceptance))
    missing += "  - the WP-ACC checker app/apr1400/validation/acceptance.py [PR #111]\n";
  if (!missing.empty()) {
    std::printf("Expected failure (ADR 0072, issue #89): the M1 model is not assemblable; missing:\n%s"
                "It waits for P1 (#166), P2 (#167), P3 (#168) and P6 (#125, the L2 gate) of ADR 0068%s.\n",
                missing.c_str(), g_checker ? ", and acceptance.py (#111)" : "");
    return 1;
  }
  std::printf("Component inventory complete: remove the ADR 0072 marker line (WILL_FAIL and its flag) from "
              "tests/apr1400/CMakeLists.txt. This pass fails the strict marker by design.\n");
  return 0;
}

}  // namespace

STDG_TEST(m1_steady_state_is_certified) {
  const apr1400::M1Run run = apr1400::run_m1(options());
  std::fputs(apr1400::report(run).c_str(), stdout);
  steady::write_json(run.evidence, STDG_M1_RESULTS);
  std::printf("  results file: %s\n", STDG_M1_RESULTS);
  STDG_CHECK(run.steady_state_run);
  STDG_CHECK(run.evidence.certificate.status == steady::Status::certified);
  STDG_CHECK(run.evidence.null_transient.has_value());
}

int main(int argc, char** argv) {
  bool marker = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--marker-adr0072") marker = true;
    else if (a == "--checker") g_checker = true;
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (std::string(STDG_PUMP_INAC_FILE).empty()) {
    std::printf("SKIPPED: no pump table (configure with -DSTDG_PUMP_INAC_FILE=FILE; D30, D31, ADR 0072 s6)\n");
    return 77;
  }
  if (marker) return marker_mode();
  if (g_checker) {
    if (!std::filesystem::exists(acceptance)) {
      std::printf("FAIL: %s is not in the tree (PR #111)\n", acceptance.c_str());
      return 1;
    }
    const std::string cmd = std::string(STDG_PYTHON) + " -I " + acceptance + " " + STDG_M1_RESULTS + " --gate M1";
    std::printf("+ %s\n", cmd.c_str());
    const int rc = std::system(cmd.c_str());
    std::printf("checker exit status %d\n", rc);
    return rc == 0 ? 0 : 1;
  }
  return stdg::test::run_all();
}
