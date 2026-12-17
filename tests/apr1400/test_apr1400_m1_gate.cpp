// Gate M1 (WP-S1, issue #89): the APR1400 primary loop with the secondary side imposed. Runs
// the M1 driver, writes the results file for the WP-ACC checker and asserts the D24
// certificate of the steady state (steady-state.md section 4.4 item 1). The 1 % verdict is
// the checker's (test_apr1400_m1_checker), not this test's (D16, D28).
//
// Labelled `slow`. Registered as a strict expected failure until the model components that
// the driver lists as missing exist (tests/apr1400/CMakeLists.txt).

#include <cstdio>
#include <string>

#include "m1.hpp"
#include "test_util.hpp"

using namespace stdg;

STDG_TEST(m1_steady_state_is_certified) {
  apr1400::M1Options opt;
  opt.net_path = std::string(STDG_SOURCE_DIR) + "/app/apr1400/primary.net";
  opt.plant_path = std::string(STDG_SOURCE_DIR) + "/app/apr1400/plant.kv";
  opt.pump_table = STDG_PUMP_INAC_FILE;
  const apr1400::M1Run run = apr1400::run_m1(opt);
  std::fputs(apr1400::report(run).c_str(), stdout);
  steady::write_json(run.evidence, STDG_M1_RESULTS);
  std::printf("  results file: %s\n", STDG_M1_RESULTS);
  STDG_CHECK(run.steady_state_run);
  STDG_CHECK(run.evidence.certificate.status == steady::Status::certified);
  STDG_CHECK(run.evidence.null_transient.has_value());
}

int main() { return stdg::test::run_all(); }
