// Decay-heat data reader (T4 3.2): SHA-256, the merged ENDF/B-VIII.0 data sets, load-time rules,
// and the fitted pulse response against the exact summation table. WP L2b-PK (#57).
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <regex>
#include <sstream>
#include <string>

#include "stdg/kinetics/decay_heat_data.hpp"
#include "stdg/kinetics/model.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::kinetics;

namespace {
const std::string kDir = std::string(STDG_SOURCE_DIR) + "/data/decay_heat/";

std::string slurp(const std::string& p) {
  std::ifstream in(p, std::ios::binary);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

bool throws_with(const std::string& text, const std::string& what, const DecayHeatLoadOptions& o = {}) {
  try {
    (void)parse_decay_heat(text, "t", o);
  } catch (const DecayHeatFormatError& e) {
    return std::string(e.what()).find(what) != std::string::npos;
  }
  return false;
}

// A small valid file (synthetic; not data) without checksum.
const std::string kSmall =
    "format_version 1\ntitle synthetic\nsource synthetic\nplaceholder yes\nenergy_convention total\n"
    "nuclide X energy_rec_J 3.0e-11\ngroup X 1.0e-13 1.0\ngroup X 2.0e-13 0.1 1.0e-14\n"
    "actinide capture_per_fission 0.5 U239 1.0e-14 5.0e-4 NP239 1.0e-14 3.0e-6\n"
    "capture_correction table 0 1.0 1e5 1.02\n";
}  // namespace

STDG_TEST(sha256_known_vectors) {
  STDG_CHECK(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  STDG_CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  STDG_CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
             "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  STDG_CHECK(sha256_hex(std::string(1000000, 'a')) ==
             "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
  // padding boundaries (reference digests from Python hashlib)
  STDG_CHECK(sha256_hex(std::string(55, 'x')) == "d5e285683cd4efc02d021a5c62014694958901005d6f71e89e0989fac77e4072");
  STDG_CHECK(sha256_hex(std::string(56, 'x')) == "04c26261370ee7541549d16dee320c723e3fd14671e66a099afe0a377c16888e");
  STDG_CHECK(sha256_hex(std::string(64, 'x')) == "7ce100971f64e7001e8fe5a51973ecdfe1ced42befe7ee8d5fd6219506b5393c");
  STDG_CHECK(sha256_hex(std::string(119, 'x')) == "000b48d4edf0fa7bee3c6236ecd2785baa5db4eeb8bb54341b029e0d9fa5fb0c");
}

STDG_TEST(merged_endf_data_sets_load_with_checksum) {
  struct C {
    const char* file;
    const char* nuc;
    std::size_t groups;
    real erec_MeV;
  };
  for (const C c : {C{"endfb80_U235_thermal.txt", "U235", 47, 194.08}, C{"endfb80_U238_fast.txt", "U238", 53, 197.19},
                    C{"endfb80_PU239_thermal.txt", "PU239", 55, 198.58},
                    C{"endfb80_PU241_thermal.txt", "PU241", 56, 201.98}}) {
    DecayHeatLoadOptions o;
    o.require_checksum = true;
    const DecayHeatData d = load_decay_heat(kDir + c.file, o);
    STDG_CHECK(d.checksum_verified);
    STDG_CHECK(!d.placeholder);
    STDG_CHECK(d.energy_convention == EnergyConvention::total);
    STDG_CHECK(d.nuclides.size() == 1 && d.nuclides[0].name == c.nuc);
    STDG_CHECK(d.nuclides[0].groups.size() == c.groups);
    STDG_CHECK_CLOSE(d.nuclides[0].energy_rec_J / 1.602176634e-13, c.erec_MeV, 0.006);
    STDG_CHECK(d.actinide.has_value() && d.actinide->capture_per_fission == 0);
    STDG_CHECK(d.capture_correction.empty());
    // delayed energy sum alpha/lambda between 10 and 17 MeV (data README)
    const real eps = d.delayed_energy(c.nuc, 0) / 1.602176634e-13;
    STDG_CHECK(eps > 10 && eps < 17);
  }
}

STDG_TEST(checksum_is_over_canonical_records) {
  std::string t = slurp(kDir + "endfb80_U235_thermal.txt");
  // Whitespace and comments are not part of the canonical text.
  std::string t2 = std::regex_replace(t, std::regex("group            U235"), "group U235   ");
  t2 = std::regex_replace(t2, std::regex("\nplaceholder      no"), "\n# extra comment\nplaceholder no   # c");
  STDG_CHECK(parse_decay_heat(t2, "t").checksum_verified);
  // Any change of a number breaks it.
  const auto pos = t.find("group            U235 ");
  std::string t3 = t;
  t3[pos + 22] = t3[pos + 22] == '1' ? '2' : '1';
  STDG_CHECK(throws_with(t3, "checksum mismatch"));
}

STDG_TEST(load_time_rules) {
  const DecayHeatLoadOptions ph{0, true, false};
  const DecayHeatData d = parse_decay_heat(kSmall, "t", ph);
  STDG_CHECK(d.nuclides[0].groups.size() == 2);
  STDG_CHECK(d.nuclides[0].groups[1].alpha_sigma == 1.0e-14);
  STDG_CHECK(d.capture_correction.size() == 2 && d.capture_correction[1].G == 1.02);
  STDG_CHECK_CLOSE(d.delayed_energy("X", 0), 1e-13 + 2e-12 + 0.5 * 2e-14, 1e-27);
  STDG_CHECK_CLOSE(d.delayed_energy("X", 2), 1e-13 + 2e-12 + 2 * 1e-13 + 0.5 * 2e-14, 1e-27);
  STDG_CHECK_CLOSE(d.pulse("X", 1.0), 1e-13 * std::exp(-1.0) + 2e-13 * std::exp(-0.1), 1e-28);
  STDG_CHECK(throws_with(kSmall, "placeholder data refused"));
  auto rep = [&](const std::string& a, const std::string& b) { return std::regex_replace(kSmall, std::regex(a), b); };
  STDG_CHECK(throws_with(rep("group X 1.0e-13 1.0", "group X 1.0e-13 0.0"), "lambda must be > 0", ph));
  STDG_CHECK(throws_with(rep("group X 1.0e-13", "group X -1.0e-13"), "alpha and alpha_sigma", ph));
  STDG_CHECK(throws_with(rep("0.1 1.0e-14", "0.1 -1.0e-14"), "alpha and alpha_sigma", ph));
  STDG_CHECK(throws_with(rep("3.0e-11", "2.0e-12"), "energy check failed", ph));
  STDG_CHECK(parse_decay_heat(rep("total", "prompt_only"), "t", ph).energy_convention ==
             EnergyConvention::prompt_only);
  DecayHeatLoadOptions mm = ph;
  mm.m_max = 1000;  // 1000 sigma: delayed energy exceeds E_rec
  STDG_CHECK(throws_with(kSmall, "energy check failed", mm));
  STDG_CHECK(throws_with(rep("1e5 1.02", "1e5 0"), "G must be > 0", ph));
  STDG_CHECK(parse_decay_heat(rep("1e5 1.02", "1e5 0.9"), "t", ph).warnings.size() == 1);
  STDG_CHECK(throws_with(kSmall + "bogus 1\n", "unknown key", ph));
  STDG_CHECK(throws_with(kSmall + "title again\n", "duplicate title", ph));
  STDG_CHECK(throws_with(kSmall + "group Y 1 1\n", "undeclared nuclide", ph));
  STDG_CHECK(throws_with(rep("format_version 1", "format_version 2"), "unsupported format_version", ph));
  STDG_CHECK(throws_with(rep("energy_convention total", "energy_convention both"), "total|prompt_only", ph));
  STDG_CHECK(throws_with(rep("group X 1.0e-13 1.0", "group X 1.0e-13 abc"), "not a finite number", ph));
  STDG_CHECK(throws_with(kSmall + "checksum sha256 00\n", "checksum mismatch", ph));
  DecayHeatLoadOptions rq = ph;
  rq.require_checksum = true;
  STDG_CHECK(throws_with(kSmall, "checksum record required", rq));
  // A correct checksum appended to the small file verifies.
  std::string canon;
  std::istringstream in(kSmall);
  for (std::string line; std::getline(in, line);) canon += line + "\n";
  STDG_CHECK(parse_decay_heat(kSmall + "checksum sha256 " + sha256_hex(canon) + "\n", "t", rq).checksum_verified);
}

// The fitted pulse response f(t) = sum alpha e^{-lambda t} against the exact summation values
// (endfb80_pulse_summation.csv, not the fit): the relative error is within the fit error that
// each data file states per decade (header "fit error" line, 2 significant digits), plus the
// rounding of the CSV values to 7 significant digits (5e-7 relative). The CSV times are
// rounded too, so the exact grid time t = 0.1 * 2^k is used.
STDG_TEST(pulse_fit_vs_summation_table) {
  const real MeV = 1.602176634e-13;
  std::ifstream csv(kDir + "endfb80_pulse_summation.csv");
  std::string line;
  std::vector<std::string> head;
  std::vector<std::vector<real>> rows;
  while (std::getline(csv, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::stringstream ss(line);
    std::string tok;
    std::vector<std::string> f;
    while (std::getline(ss, tok, ',')) f.push_back(tok);
    if (head.empty()) {
      head = f;
      continue;
    }
    std::vector<real> r;
    for (const auto& x : f) r.push_back(std::stod(x));
    rows.push_back(r);
  }
  STDG_CHECK(rows.size() > 30);
  struct C {
    const char* file;
    const char* nuc;
    const char* col;
  };
  for (const C c : {C{"endfb80_U235_thermal.txt", "U235", "U235_total_MeV_per_s"},
                    C{"endfb80_U238_fast.txt", "U238", "U238_total_MeV_per_s"},
                    C{"endfb80_PU239_thermal.txt", "PU239", "PU239_total_MeV_per_s"},
                    C{"endfb80_PU241_thermal.txt", "PU241", "PU241_total_MeV_per_s"}}) {
    const std::string text = slurp(kDir + c.file);
    const DecayHeatData d = parse_decay_heat(text, c.file);
    // per-decade claims "1e+05:1.6e-04"
    std::map<int, real> claim;
    const std::regex re("(1e[+-][0-9]+):([0-9.]+e[+-][0-9]+)");
    const auto fe = text.find("fit error");
    const std::string fl = text.substr(fe, text.find('\n', fe) - fe);
    for (auto it = std::sregex_iterator(fl.begin(), fl.end(), re); it != std::sregex_iterator(); ++it) {
      const real dec = std::stod((*it)[1]), val = std::stod((*it)[2]);
      const real ulp = 0.05 * std::pow(10.0, std::floor(std::log10(val)));  // rounding to 2 digits
      claim[static_cast<int>(std::lround(std::log10(dec)))] = val + ulp;
    }
    STDG_CHECK(claim.size() == 10);
    std::size_t col = 0;
    for (std::size_t k = 0; k < head.size(); ++k)
      if (head[k] == c.col) col = k;
    STDG_CHECK(col > 0);
    std::size_t tested = 0;
    for (const auto& r : rows) {
      const real t = 0.1 * std::exp2(std::round(std::log2(r[0] / 0.1)));
      if (t < 0.1 || t > 1e9) continue;
      const int dec = static_cast<int>(std::floor(std::log10(t) + 1e-12));
      if (!claim.count(dec)) continue;
      const real fit = d.pulse(c.nuc, t) / MeV;
      const real rel = std::abs(fit - r[col]) / r[col];
      if (!(rel <= claim[dec] + 5e-7)) {
        char buf[200];
        std::snprintf(buf, sizeof buf, "%s t=%g rel=%.3g claim=%.3g", c.nuc, t, rel, claim[dec]);
        stdg::test::report(__FILE__, __LINE__, buf);
      }
      ++tested;
    }
    STDG_CHECK(tested > 30);
  }
}

// Fission fractions given to four decimals (non-blocking 5 of the #115 review): the sum may
// miss 1 by up to K/2 rounding units. The admissible defect is derived from the declared
// resolution (DecayHeatOptions::fission_fraction_resolution), the model uses the normalised
// fractions and reports the defect.
STDG_TEST(fission_fractions_with_declared_precision) {
  const std::string three =
      "format_version 1\ntitle synthetic\nsource synthetic\nplaceholder yes\nenergy_convention total\n"
      "nuclide X energy_rec_J 3.0e-11\ngroup X 1.0e-13 1.0\n"
      "nuclide Y energy_rec_J 3.1e-11\ngroup Y 2.0e-13 0.1\n"
      "nuclide Z energy_rec_J 3.2e-11\ngroup Z 3.0e-13 0.01\n";
  DecayHeatLoadOptions lo;
  lo.allow_placeholder = true;  // synthetic data
  const DecayHeatData d = parse_decay_heat(three, "t", lo);
  auto build = [&](real phi, real resolution, DecayHeatModel* out) {
    DecayHeatOptions o;
    o.P0 = 1e9;
    o.fission_fractions = {{"X", phi}, {"Y", phi}, {"Z", phi}};
    o.fission_fraction_resolution = resolution;
    try {
      const DecayHeatModel m = make_decay_heat_model(d, o);
      if (out) *out = m;
      return true;
    } catch (const contract_violation&) {
      return false;
    }
  };
  DecayHeatModel exact, rounded;
  STDG_CHECK(build(1.0 / 3.0, 0.0, &exact));         // exact data, round-off only
  STDG_CHECK(!build(0.3333, 0.0, nullptr));          // four decimals not declared: rejected
  STDG_CHECK(build(0.3333, 1e-4, &rounded));         // declared: |sum - 1| = 1e-4 <= 3/2 1e-4
  STDG_CHECK(!build(0.3330, 1e-4, nullptr));         // 1e-3 is more than the rounding allows
  std::printf("  four-decimal fractions: defect %.3e\n", rounded.fission_fraction_defect);
  STDG_CHECK(std::abs(rounded.fission_fraction_defect + 1e-4) <= 1e-15);
  // Normalised: the same model as the exact fractions 1/3, to round-off.
  STDG_CHECK(rounded.a.size() == exact.a.size());
  for (std::size_t j = 0; j < exact.a.size(); ++j)
    STDG_CHECK(std::abs(rounded.a[j] - exact.a[j]) <= 8 * std::numeric_limits<real>::epsilon() * exact.a[j]);
}

int main() { return stdg::test::run_all(); }
