// Tests of the EOS surrogate table reader (include/stdg/eos/table, WP L2-A #56) on the shipped
// tables data/eos/if97_surrogate_{A,B}.txt.

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>

#include "stdg/eos/table/table.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::eos::table;

namespace {

std::string path(char c) { return std::string(STDG_EOS_TABLE_DIR) + "/if97_surrogate_" + c + ".txt"; }

std::string slurp(const std::string& p) {
  std::ifstream in(p, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

bool rejects(const std::string& text) {
  try {
    (void)parse(text);
  } catch (const format_error&) {
    return true;
  }
  return false;
}

/// Replace the checksum so that a modified body passes the SHA-256 test (to reach later checks).
std::string rehash(const std::string& text) {
  const auto nl1 = text.find('\n');
  const auto nl2 = text.find('\n', nl1 + 1);
  const std::string body = text.substr(nl2 + 1);
  return text.substr(0, nl1 + 1) + "sha256 " + sha256_hex(body) + "\n" + body;
}

}  // namespace

STDG_TEST(sha256_known_vectors) {
  STDG_CHECK(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  STDG_CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  STDG_CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
             "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  STDG_CHECK(sha256_hex(std::string(1000, 'a')) ==
             "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
}

STDG_TEST(load_both_candidates) {
  for (char c : {'A', 'B'}) {
    const table t = load(path(c));
    STDG_CHECK(t.cand == (c == 'A' ? candidate::A : candidate::B));
    STDG_CHECK(t.phases.size() == 2);
    const phase* liq = t.find("liquid");
    const phase* vap = t.find("vapour");
    STDG_CHECK(liq && vap);
    STDG_CHECK(liq->patches.size() == 3 && vap->patches.size() == 3);
    STDG_CHECK(liq->bands.size() == 2 && vap->bands.size() == 2);
    STDG_CHECK(!liq->checks.empty() && !vap->checks.empty());
    for (const auto& ph : t.phases)
      for (const auto& P : ph.patches) {
        STDG_CHECK(P.errors.contains("c2_rel") && P.errors.contains("T") && P.errors.contains("p_rel"));
        STDG_CHECK(P.errors.at("not_in_table") == 0);
      }
    STDG_CHECK(t.meta.at("if97_release").find("R7-97(2012)") != std::string::npos);
  }
}

STDG_TEST(rejects_corruption) {
  const std::string good = slurp(path('A'));
  STDG_CHECK(!rejects(good));
  // any changed byte breaks the checksum
  std::string bad = good;
  bad[bad.size() / 2] = bad[bad.size() / 2] == '1' ? '2' : '1';
  STDG_CHECK(rejects(bad));
  // a changed coefficient with a valid checksum: extension pieces or check vectors disagree
  const auto p = good.find("\npiece 0 0 ");
  const auto line = good.find('\n', p + 1) + 1;  // coefficient line of the interior piece
  bad = good;
  bad.insert(line, "1");
  STDG_CHECK(rejects(rehash(bad)));
  // wrong blend weight
  bad = good;
  const auto w = bad.find("\nweight 8 0.5 ");
  bad.replace(w + 1, 14, "weight 8 0.25 ");
  STDG_CHECK(rejects(rehash(bad)));
  // unknown version
  bad = good;
  bad.replace(0, 16, "STDG-EOS-TABLE 2");
  STDG_CHECK(rejects(bad));
}

STDG_TEST(status_and_continuity) {
  for (char c : {'A', 'B'}) {
    const table t = load(path(c));
    for (const auto& ph : t.phases) {
      const patch& P = ph.patches[1];  // a middle patch: pure zone in the interior of the chain
      // walk from the patch centre outward along the sheared coordinate X (band-normal direction)
      const real u = 0.0;
      auto at = [&](real X) {
        // physical point: u = 0 -> primary = u0; X -> sheared = a(0) + X w(0)
        real a0 = 0, w0 = 0;
        for (std::size_t k = 0; k < P.a.size(); k += 2) a0 += (k % 4 == 0 ? 1 : -1) * P.a[k];
        for (std::size_t k = 0; k < P.w.size(); k += 2) w0 += (k % 4 == 0 ? 1 : -1) * P.w[k];
        const real sh = a0 + X * w0, pr = P.u0 + P.hu * u;
        const real tcoord = P.shear == shear_kind::density ? sh : pr;
        const real z = P.shear == shear_kind::density ? pr : sh;
        const real rho = P.dens == dens_coord::log_rho ? std::exp(tcoord) : tcoord;
        return evaluate(t, ph, rho, z);
      };
      STDG_CHECK(at(0.5).st == status::in_table);
      STDG_CHECK(at(1 + 0.5 * P.dX).st == status::extended);
      STDG_CHECK(at(-1 - 0.5 * P.dX).st == status::extended);
      STDG_CHECK(at(1 + 1.01 * P.dX).st == status::invalid);
      STDG_CHECK(std::isnan(at(1 + 1.01 * P.dX).d[0]));
      // C^3 across the table edge X = 1: every partial up to order 3 jumps by O(h) only
      // (first-order convergence of the jump as h -> h/10; 1e-9 relative allows for rounding)
      const real h0 = 1e-4, h1 = 1e-5;
      const auto in0 = at(1 - h0), out0 = at(1 + h0), in1 = at(1 - h1), out1 = at(1 + h1);
      STDG_CHECK(in1.st == status::in_table && out1.st == status::extended);
      for (std::size_t i = 0; i < 10; ++i) {
        const real j0 = std::abs(in0.d[i] - out0.d[i]), j1 = std::abs(in1.d[i] - out1.d[i]);
        STDG_CHECK(j1 <= 0.2 * j0 + 1e-9 * std::abs(in1.d[i]));
      }
    }
    // invalid inputs
    STDG_CHECK(evaluate(t, t.phases[0], -1.0, 300.0).st == status::invalid);
    STDG_CHECK(evaluate(t, t.phases[0], std::nan(""), 300.0).st == status::invalid);
  }
}

int main() { return stdg::test::run_all(); }
