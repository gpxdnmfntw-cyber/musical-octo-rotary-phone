// Tests of the EOS surrogate table reader (include/stdg/eos/table, WP L2-A #56) on the shipped
// tables data/eos/if97_surrogate_{A,B}.txt.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>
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

/// Replace the first occurrence of `from` by `to` (the mutation must apply).
std::string mutate(std::string text, const std::string& from, const std::string& to) {
  const auto p = text.find(from);
  if (p == std::string::npos) throw std::runtime_error("mutation anchor not found: " + from);
  return text.replace(p, from.size(), to);
}

/// Replace the whole line starting with `prefix` by `line` (without line feed).
std::string replace_line(std::string text, const std::string& prefix, const std::string& line) {
  const auto p = text.find("\n" + prefix);
  if (p == std::string::npos) throw std::runtime_error("line not found: " + prefix);
  const auto e = text.find('\n', p + 1);
  return text.replace(p + 1, e - p - 1, line);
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

// Malformed files of review #72 B1. Run under -fsanitize=address,undefined,float-cast-overflow
// (ctest -L eos in a sanitizer build): every case must be rejected or accepted without UB.
STDG_TEST(malformed_files) {
  const std::string good = slurp(path('A'));
  // white-space-only lines are blank lines (no data), in the meta block and before 'end phase'
  STDG_CHECK(!rejects(rehash(mutate(good, "\ncandidate ", "\n \n\t \ncandidate "))));
  STDG_CHECK(!rejects(rehash(mutate(good, "\nend phase", "\n   \nend phase"))));
  // counts: negative, huge, NaN, non-integer, wrong
  for (const char* v : {"nphase -1", "nphase 1e300", "nphase nan", "nphase 2.5", "nphase 1", "nphase 3", "nphase 02x"})
    STDG_CHECK(rejects(rehash(replace_line(good, "nphase ", v))));
  STDG_CHECK(rejects(rehash(mutate(good, "\npiece -1 -1 3 ", "\npiece -1 -1 -5e20 "))));
  STDG_CHECK(rejects(rehash(mutate(good, "\npiece -1 -1 3 ", "\npiece -1 -1 99999999999999999999999 "))));
  STDG_CHECK(rejects(rehash(mutate(good, "\npiece -1 -1 3 ", "\npiece -1 -1 nan "))));
  STDG_CHECK(rejects(rehash(mutate(good, "\ncurve a ", "\ncurve a -7 "))));
  STDG_CHECK(rejects(rehash(mutate(good, "\ncurve a ", "\ncurve a 1e300 "))));
  STDG_CHECK(rejects(rehash(mutate(good, "\nphase liquid z 3", "\nphase liquid z -3"))));
  STDG_CHECK(rejects(rehash(mutate(good, "\nphase liquid z 3", "\nphase liquid z 1e19"))));
  STDG_CHECK(rejects(rehash(mutate(good, "\npatch L1a 1 ", "\npatch L1a 4 "))));
  STDG_CHECK(rejects(rehash(mutate(good, "\norder 3", "\norder 3.0"))));
  // duplicate phase names
  STDG_CHECK(rejects(rehash(mutate(good, "\nphase vapour ", "\nphase liquid "))));
  // check vectors: inf / nan in a non-invalid vector, a number in an invalid one, a bad status
  {
    const auto c = good.find("\ncheck ");
    const auto e = good.find('\n', c + 1);
    auto f = good.substr(c + 1, e - c - 1);  // "check rho z st j0 ... j9"
    std::vector<std::string> tok;
    for (std::size_t a = 0, b; a <= f.size(); a = b + 1) {
      b = f.find(' ', a);
      if (b == std::string::npos) b = f.size();
      tok.push_back(f.substr(a, b - a));
    }
    STDG_CHECK(tok.size() == 14 && tok[3] != "2");
    auto with = [&](std::size_t i, const std::string& v) {
      auto t2 = tok;
      t2[i] = v;
      std::string l = t2[0];
      for (std::size_t j = 1; j < t2.size(); ++j) l += " " + t2[j];
      std::string out = good;
      return out.replace(c + 1, e - c - 1, l);
    };
    STDG_CHECK(rejects(rehash(with(6, "inf"))));
    STDG_CHECK(rejects(rehash(with(6, "-inf"))));
    STDG_CHECK(rejects(rehash(with(6, "nan"))));
    STDG_CHECK(rejects(rehash(with(1, "inf"))));
    STDG_CHECK(rejects(rehash(with(3, "7"))));
    STDG_CHECK(rejects(rehash(with(3, "-1"))));
    STDG_CHECK(rejects(rehash(with(3, "1e300"))));
    // a finite but wrong value is a recorded deviation, not a rejection (D16)
    const real v = std::strtod(tok[6].c_str(), nullptr);
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", v == 0 ? 1.0 : 1.5 * v);
    const table t = parse(rehash(with(6, buf)));
    STDG_CHECK(t.find("liquid")->replay_deviation[2] > 1e-3);
  }
  {
    const auto c = good.find(" 2 nan nan nan nan nan nan nan nan nan nan\n");
    STDG_CHECK(c != std::string::npos);
    std::string bad = good;
    STDG_CHECK(rejects(rehash(bad.replace(c, 10, " 2 0.5 nan"))));
  }
  // truncated files
  STDG_CHECK(rejects(rehash(good.substr(0, good.find("\nend phase") + 1))));
  STDG_CHECK(rejects(rehash(good.substr(0, good.find("\npiece 0 0 ") + 1))));
}

STDG_TEST(replay_deviation_is_recorded) {
  for (char c : {'A', 'B'}) {
    const table t = load(path(c));
    for (const auto& ph : t.phases) {
      real worst = 0;
      for (real d : ph.replay_deviation) {
        STDG_CHECK(std::isfinite(d));
        worst = std::max(worst, d);
      }
      std::printf("  table %c %-7s check-vector replay: max relative deviation %.2e (recorded, not gated)\n", c,
                  ph.name.c_str(), worst);
    }
  }
}

STDG_TEST(certified_positivity) {
  using detail::certify_positive;
  STDG_CHECK(certify_positive({1.0, 0.5}));
  STDG_CHECK(!certify_positive({0.1, 0.2}));            // w(-1) = -0.1
  STDG_CHECK(!certify_positive({0.5, 0.0, 0.5}));       // x^2: zero at 0, not certifiably positive
  STDG_CHECK(certify_positive({0.5 + 1e-6, 0.0, 0.5}));  // x^2 + 1e-6
  STDG_CHECK(!certify_positive({0.5 - 1e-9, 0.0, 0.5}));
  // shipped curves: certified by load(); recheck explicitly
  for (char c : {'A', 'B'})
    for (const auto& ph : load(path(c)).phases)
      for (const auto& P : ph.patches) {
        STDG_CHECK(certify_positive(P.w));
        STDG_CHECK(P.w_gate[0] > 0 && P.w_gate[1] > 0);
      }
}

// The piece-identity bound is derived (format section 8) and must accept a correct table up to
// max_degree with a non-dyadic extension length, whatever the summation order of the producer.
STDG_TEST(piece_bound_at_max_degree) {
  using namespace detail;
  std::mt19937_64 gen(72);
  std::uniform_real_distribution<real> U(-1, 1);
  patch P;
  P.name = "synthetic";
  P.dX = 0.3;
  P.du = 0.7;
  const std::size_t n = max_degree;
  series2 c;
  c.n1 = c.n2 = n;
  c.g.resize((n + 1) * (n + 1));
  for (auto& v : c.g) v = U(gen) * std::pow(10.0, 6 * U(gen));
  for (int sx = -1; sx <= 1; ++sx)
    for (int su = -1; su <= 1; ++su) {
      std::size_t r1 = 0, r2 = 0;
      const auto LX = direction_map(n, sx, P.dX, order, r1);
      const auto LU = direction_map(n, su, P.du, order, r2);
      // producer order: (L_X c) L_u^T, as numpy does
      std::vector<real> T1(r1 * (n + 1), 0);
      for (std::size_t a = 0; a < r1; ++a)
        for (std::size_t j = 0; j <= n; ++j)
          for (std::size_t i = 0; i <= n; ++i) T1[a * (n + 1) + j] += LX[a * (n + 1) + i] * c.g[i * (n + 1) + j];
      series2 g;
      g.n1 = r1 - 1;
      g.n2 = r2 - 1;
      g.g.assign(r1 * r2, 0);
      for (std::size_t a = 0; a < r1; ++a)
        for (std::size_t b = 0; b < r2; ++b)
          for (std::size_t j = 0; j <= n; ++j) g.g[a * r2 + b] += T1[a * (n + 1) + j] * LU[b * (n + 1) + j];
      P.piece[static_cast<std::size_t>(3 * (sx + 1) + (su + 1))] = std::move(g);
    }
  bool ok = true;
  try {
    check_pieces(P, order, 0);
  } catch (const format_error&) {
    ok = false;
  }
  STDG_CHECK(ok);
  // a perturbation far above rounding is caught
  P.piece[0].g[0] *= 1 + 1e-6;
  bool caught = false;
  try {
    check_pieces(P, order, 0);
  } catch (const format_error&) {
    caught = true;
  }
  STDG_CHECK(caught);
}

STDG_TEST(status_and_stability) {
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
        return std::pair{rho, z};
      };
      auto ev = [&](real X) {
        const auto [rho, z] = at(X);
        return evaluate(t, ph, rho, z);
      };
      STDG_CHECK(ev(0.5).st == status::in_table);
      STDG_CHECK(ev(1 + 0.5 * P.dX).st == status::extended);
      STDG_CHECK(ev(-1 - 0.5 * P.dX).st == status::extended);
      STDG_CHECK(ev(1 + 1.01 * P.dX).st == status::invalid);
      STDG_CHECK(std::isnan(ev(1 + 1.01 * P.dX).d[0]));
      // the D19 stability indicator: in_table states of the pure zone are stable, invalid ones are not
      const auto [r0, z0] = at(0.5);
      STDG_CHECK(stability(t, r0, z0, ev(0.5)).stable());
      const auto [r1, z1] = at(1 + 1.01 * P.dX);
      STDG_CHECK(!stability(t, r1, z1, ev(1 + 1.01 * P.dX)).stable());
      // C^3 across the table edges is implied by the piece identity that load() certifies
      // (format section 3); the realised join is reported in data/eos/build_report.txt.
    }
    // invalid inputs
    STDG_CHECK(evaluate(t, t.phases[0], -1.0, 300.0).st == status::invalid);
    STDG_CHECK(evaluate(t, t.phases[0], std::nan(""), 300.0).st == status::invalid);
  }
}

int main() { return stdg::test::run_all(); }
