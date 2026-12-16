// Decay-heat data reader (T4 section 3.2); mirrors tools/decay_heat/t4format.py. WP L2b-PK.
#include "stdg/kinetics/decay_heat_data.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>

namespace stdg::kinetics {

// ------------------------------------------------------------------ SHA-256 (FIPS 180-4)
namespace {

constexpr std::array<std::uint32_t, 64> k_sha = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

constexpr std::uint32_t rotr(std::uint32_t x, unsigned n) noexcept {
  return (x >> n) | (x << (32U - n));
}

void sha_block(std::array<std::uint32_t, 8>& h, const unsigned char* p) noexcept {
  std::array<std::uint32_t, 64> w{};
  for (std::size_t i = 0; i < 16; ++i)
    w[i] = (std::uint32_t{p[4 * i]} << 24) | (std::uint32_t{p[4 * i + 1]} << 16) |
           (std::uint32_t{p[4 * i + 2]} << 8) | std::uint32_t{p[4 * i + 3]};
  for (std::size_t i = 16; i < 64; ++i) {
    const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
  for (std::size_t i = 0; i < 64; ++i) {
    const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    const std::uint32_t ch = (e & f) ^ (~e & g);
    const std::uint32_t t1 = hh + S1 + ch + k_sha[i] + w[i];
    const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    const std::uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
    const std::uint32_t t2 = S0 + mj;
    hh = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
  h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

}  // namespace

std::string sha256_hex(std::string_view bytes) {
  std::array<std::uint32_t, 8> h = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  const std::size_t n = bytes.size();
  std::size_t off = 0;
  const auto* p = reinterpret_cast<const unsigned char*>(bytes.data());
  for (; off + 64 <= n; off += 64) sha_block(h, p + off);
  std::array<unsigned char, 128> tail{};
  const std::size_t rem = n - off;
  for (std::size_t i = 0; i < rem; ++i) tail[i] = p[off + i];
  tail[rem] = 0x80;
  const std::size_t tl = (rem + 1 + 8 <= 64) ? 64 : 128;
  const std::uint64_t bits = static_cast<std::uint64_t>(n) * 8U;
  for (std::size_t i = 0; i < 8; ++i)
    tail[tl - 1 - i] = static_cast<unsigned char>((bits >> (8U * i)) & 0xffU);
  for (std::size_t b = 0; b < tl; b += 64) sha_block(h, tail.data() + b);
  static constexpr char hex[] = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (const std::uint32_t v : h)
    for (int s = 28; s >= 0; s -= 4) out.push_back(hex[(v >> static_cast<unsigned>(s)) & 0xfU]);
  return out;
}

// ------------------------------------------------------------------ reader
namespace {

[[noreturn]] void fail(const std::string& where, const std::string& msg) {
  throw DecayHeatFormatError(where + ": " + msg);
}

real number(const std::string& tok, const std::string& where) {
  errno = 0;
  char* end = nullptr;
  const real v = std::strtod(tok.c_str(), &end);
  if (tok.empty() || end != tok.c_str() + tok.size() || errno == ERANGE || !std::isfinite(v))
    fail(where, "not a finite number: '" + tok + "'");
  return v;
}

std::vector<std::string> split_ws(std::string_view s) {
  std::vector<std::string> f;
  std::size_t i = 0;
  auto ws = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\v' || c == '\f'; };
  while (i < s.size()) {
    while (i < s.size() && ws(s[i])) ++i;
    std::size_t j = i;
    while (j < s.size() && !ws(s[j])) ++j;
    if (j > i) f.emplace_back(s.substr(i, j - i));
    i = j;
  }
  return f;
}

std::string join(const std::vector<std::string>& f, std::size_t from) {
  std::string r;
  for (std::size_t i = from; i < f.size(); ++i) {
    if (i > from) r += ' ';
    r += f[i];
  }
  return r;
}

std::string lower(std::string s) {
  for (char& c : s)
    if (c >= 'A' && c <= 'F') c = static_cast<char>(c - 'A' + 'a');
  return s;
}

}  // namespace

DecayHeatData parse_decay_heat(std::string_view text, const std::string& where0,
                               const DecayHeatLoadOptions& opt) {
  DecayHeatData d;
  std::string canonical;
  bool seen_version = false, seen_title = false, seen_source = false, seen_placeholder = false,
       seen_conv = false, seen_actinide = false, seen_cc = false;
  std::string version, placeholder, conv;
  std::size_t lineno = 0, pos = 0;
  while (pos <= text.size()) {
    const std::size_t nl = text.find('\n', pos);
    const std::size_t end = nl == std::string_view::npos ? text.size() : nl;
    std::string_view raw = text.substr(pos, end - pos);
    pos = end + 1;
    ++lineno;
    if (const std::size_t h = raw.find('#'); h != std::string_view::npos) raw = raw.substr(0, h);
    const std::vector<std::string> f = split_ws(raw);
    if (f.empty()) {
      if (nl == std::string_view::npos) break;
      continue;
    }
    const std::string where = where0 + ":" + std::to_string(lineno);
    const std::string& key = f[0];
    const std::string rec = join(f, 0);
    if (key == "checksum") {
      if (f.size() != 3 || f[1] != "sha256") fail(where, "checksum must be 'checksum sha256 <hex>'");
      if (sha256_hex(canonical) != lower(f[2])) fail(where, "checksum mismatch");
      d.checksum_verified = true;
      canonical += rec + "\n";
      continue;
    }
    canonical += rec + "\n";
    auto single = [&](bool& seen, std::string& dst) {
      if (seen) fail(where, "duplicate " + key);
      seen = true;
      dst = join(f, 1);
    };
    if (key == "format_version") {
      single(seen_version, version);
    } else if (key == "title") {
      single(seen_title, d.title);
    } else if (key == "source") {
      single(seen_source, d.source);
    } else if (key == "placeholder") {
      single(seen_placeholder, placeholder);
    } else if (key == "energy_convention") {
      single(seen_conv, conv);
    } else if (key == "nuclide") {
      if (f.size() != 4 || f[2] != "energy_rec_J")
        fail(where, "nuclide record must be 'nuclide <name> energy_rec_J <E>'");
      for (const auto& nu : d.nuclides)
        if (nu.name == f[1]) fail(where, "duplicate nuclide " + f[1]);
      d.nuclides.push_back({f[1], number(f[3], where), {}});
    } else if (key == "group") {
      if (f.size() != 4 && f.size() != 5) fail(where, "group record must have 3 or 4 fields");
      DecayHeatNuclide* nu = nullptr;
      for (auto& x : d.nuclides)
        if (x.name == f[1]) nu = &x;
      if (nu == nullptr) fail(where, "group for undeclared nuclide " + f[1]);
      DecayHeatGroup g{number(f[2], where), number(f[3], where),
                       f.size() == 5 ? number(f[4], where) : 0.0};
      if (!(g.lambda > 0)) fail(where, "lambda must be > 0");
      if (g.alpha < 0 || g.alpha_sigma < 0) fail(where, "alpha and alpha_sigma must be >= 0");
      nu->groups.push_back(g);
    } else if (key == "actinide") {
      if (f.size() != 9 || f[1] != "capture_per_fission" || f[3] != "U239" || f[6] != "NP239")
        fail(where, "malformed actinide record");
      if (seen_actinide) fail(where, "duplicate actinide");
      seen_actinide = true;
      d.actinide = ActinideChain{number(f[2], where), number(f[4], where), number(f[5], where),
                                 number(f[7], where), number(f[8], where)};
    } else if (key == "capture_correction") {
      if (seen_cc) fail(where, "duplicate capture_correction");
      seen_cc = true;
      if (f.size() == 2 && f[1] == "none") {
        d.capture_correction.clear();
      } else if (f.size() >= 4 && f[1] == "table" && f.size() % 2 == 0) {
        for (std::size_t i = 2; i < f.size(); i += 2) {
          const CaptureCorrectionPoint p{number(f[i], where), number(f[i + 1], where)};
          if (!(p.G > 0)) fail(where, "G must be > 0");
          if (p.G < 1) d.warnings.push_back(where + ": capture correction G < 1");
          d.capture_correction.push_back(p);
        }
      } else {
        fail(where, "malformed capture_correction record");
      }
    } else {
      fail(where, "unknown key '" + key + "'");
    }
    if (nl == std::string_view::npos) break;
  }

  if (!seen_version) fail(where0, "missing format_version");
  if (!seen_title) fail(where0, "missing title");
  if (!seen_source) fail(where0, "missing source");
  if (!seen_placeholder) fail(where0, "missing placeholder");
  if (!seen_conv) fail(where0, "missing energy_convention");
  if (version != "1") fail(where0, "unsupported format_version " + version);
  if (placeholder != "yes" && placeholder != "no") fail(where0, "placeholder must be yes|no");
  d.placeholder = placeholder == "yes";
  if (d.placeholder && !opt.allow_placeholder) fail(where0, "placeholder data refused");
  if (conv == "total") {
    d.energy_convention = EnergyConvention::total;
  } else if (conv == "prompt_only") {
    d.energy_convention = EnergyConvention::prompt_only;
  } else {
    fail(where0, "energy_convention must be total|prompt_only");
  }
  if (d.nuclides.empty()) fail(where0, "no nuclide record");
  if (opt.require_checksum && !d.checksum_verified) fail(where0, "checksum record required");
  for (const auto& nu : d.nuclides) {
    if (nu.groups.empty()) fail(where0, "nuclide " + nu.name + " has no groups");
    if (d.energy_convention == EnergyConvention::total) {
      const real eps = d.delayed_energy(nu.name, opt.m_max);
      if (!(eps < nu.energy_rec_J))
        fail(where0, "energy check failed for " + nu.name + ": delayed energy " +
                         std::to_string(eps) + " J >= E_rec " + std::to_string(nu.energy_rec_J));
    }
  }
  return d;
}

DecayHeatData load_decay_heat(const std::filesystem::path& path, const DecayHeatLoadOptions& opt) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw DecayHeatFormatError(path.string() + ": cannot open");
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  return parse_decay_heat(text, path.string(), opt);
}

const DecayHeatNuclide& DecayHeatData::nuclide(std::string_view name) const {
  for (const auto& n : nuclides)
    if (n.name == name) return n;
  throw DecayHeatFormatError("no nuclide '" + std::string(name) + "' in data set '" + title + "'");
}

real DecayHeatData::pulse(std::string_view name, real t, real m) const {
  real s = 0;
  for (const auto& g : nuclide(name).groups) s += (g.alpha + m * g.alpha_sigma) * std::exp(-g.lambda * t);
  return s;
}

real DecayHeatData::delayed_energy(std::string_view name, real m, std::optional<real> r_c) const {
  if (energy_convention == EnergyConvention::prompt_only) return 0;
  real eps = 0;
  for (const auto& g : nuclide(name).groups) eps += (g.alpha + m * g.alpha_sigma) / g.lambda;
  if (actinide) eps += r_c.value_or(actinide->capture_per_fission) * (actinide->e_U + actinide->e_Np);
  return eps;
}

}  // namespace stdg::kinetics
