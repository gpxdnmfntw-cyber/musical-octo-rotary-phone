#include "stdg/core.hpp"
#include "test_util.hpp"

STDG_TEST(expects_throws_on_violation) {
  bool thrown = false;
  try {
    stdg::expects(false, "deliberate");
  } catch (const stdg::contract_violation&) {
    thrown = true;
  }
  STDG_CHECK(thrown);
}

int main() { return stdg::test::run_all(); }
