// Consistency of the gate table with docs/verification/L1.md (WP L1-V): every gate id is
// documented, ids are unique, expected orders are as stated.
#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>

#include "stdg/verify/gates.hpp"
#include "test_util.hpp"

using namespace stdg::verify::l1;

STDG_TEST(gate_ids_unique_and_documented) {
  std::ifstream in(std::string(STDG_SOURCE_DIR) + "/docs/verification/L1.md");
  STDG_CHECK(in.good());
  std::stringstream ss;
  ss << in.rdbuf();
  const std::string doc = ss.str();
  for (std::size_t i = 0; i < gates.size(); ++i) {
    const std::string id(gates[i].id);
    STDG_CHECK(doc.find("### " + id) != std::string::npos);
    for (std::size_t j = i + 1; j < gates.size(); ++j) STDG_CHECK(gates[i].id != gates[j].id);
  }
}

STDG_TEST(expected_orders) {
  const Gate* g = find_gate("MMS-1");
  STDG_CHECK(g != nullptr);
  STDG_CHECK_CLOSE(expected_order(*g, 3), 4.0, 0);
  STDG_CHECK(find_gate("nope") == nullptr);
  STDG_CHECK_CLOSE(expected_order(*find_gate("ST-1"), 4), 0.5, 0);
  STDG_CHECK(find_gate("ST-1")->one_sided && !find_gate("MMS-1")->one_sided);
}

int main() { return stdg::test::run_all(); }
