// Unit test of the minimal value-or-error type stdg::eos::Expected.

#include <string>

#include "stdg/eos/if97/expected.hpp"
#include "test_util.hpp"

using stdg::eos::Expected;
using stdg::eos::unexpected;

namespace {
enum class E : unsigned char { a, b };

Expected<int, E> half(int x) {
  if (x % 2 != 0) return unexpected(E::b);
  return x / 2;
}

template <class F>
bool throws_contract(F&& f) {
  try {
    f();
  } catch (const stdg::contract_violation&) {
    return true;
  }
  return false;
}
}  // namespace

STDG_TEST(value_and_error) {
  const auto v = half(8);
  STDG_CHECK(v.has_value() && static_cast<bool>(v));
  STDG_CHECK(*v == 4 && v.value() == 4);
  STDG_CHECK(v == 4);
  STDG_CHECK(v.value_or(-1) == 4);

  const auto e = half(3);
  STDG_CHECK(!e.has_value() && !static_cast<bool>(e));
  STDG_CHECK(e.error() == E::b);
  STDG_CHECK(!(e == 0));
  STDG_CHECK(e.value_or(-1) == -1);
}

STDG_TEST(misuse_is_a_contract_violation) {
  // value() on an error and error() on a value must not return silent defaults.
  STDG_CHECK(throws_contract([] { (void)half(3).value(); }));
  STDG_CHECK(throws_contract([] { (void)half(4).error(); }));
}

STDG_TEST(non_trivial_value_type) {
  Expected<std::string, E> s = std::string("water");
  STDG_CHECK(s->size() == 5);
  s->append("/steam");
  STDG_CHECK(*s == "water/steam");
  Expected<std::string, E> f = unexpected(E::a);
  STDG_CHECK(f.error() == E::a && f.value_or("none") == "none");
}

int main() { return stdg::test::run_all(); }
