// Results file of the steady-state driver (WP-SS, issue #88) for the WP-ACC checker (PR #111).

#include "stdg/steady/evidence.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace stdg::steady {

namespace {

std::string num(real v) {
  if (!std::isfinite(v)) return "null";
  char buf[40];
  std::snprintf(buf, sizeof buf, "%.17g", v);
  return buf;
}

std::string str(const std::string& s) {
  std::string r = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\') r += '\\';
    r += c;
  }
  return r + "\"";
}

std::string object(const std::vector<std::pair<std::string, real>>& kv, const std::string& ind) {
  if (kv.empty()) return "{}";
  std::string r = "{\n";
  for (std::size_t i = 0; i < kv.size(); ++i)
    r += ind + "  " + str(kv[i].first) + ": " + num(kv[i].second) + (i + 1 < kv.size() ? ",\n" : "\n");
  return r + ind + "}";
}

}  // namespace

std::vector<CalibratedValue> calibrated_values(const std::vector<Parameter>& params) {
  std::vector<CalibratedValue> r;
  for (const auto& p : params) r.push_back({p.id, p.value, p.admissible()});
  return r;
}

std::string to_json(const Evidence& ev) {
  const auto& c = ev.certificate;
  const auto& nt = ev.null_transient;
  std::string r = "{\n";
  if (!ev.gate.empty()) r += "  \"gate\": " + str(ev.gate) + ",\n";
  r += "  \"quantities\": " + object(ev.quantities, "  ") + ",\n";
  r += "  \"calibrated\": {";
  for (std::size_t i = 0; i < ev.calibrated.size(); ++i) {
    const auto& p = ev.calibrated[i];
    r += std::string(i ? "," : "") + "\n    " + str(p.id) + ": {\"value\": " + num(p.value) +
         ", \"admissible\": " + (p.admissible ? "true" : "false") + "}";
  }
  r += ev.calibrated.empty() ? "},\n" : "\n  },\n";
  r += "  \"steady_state\": {\n";
  r += "    \"certificate\": {\"status\": " + str(to_string(c.status)) +
       ", \"repeated_solves\": " + std::to_string(c.calls) +
       ", \"max_scaled_residual\": " + num(c.max_scaled_residual) + "},\n";
  r += "    \"null_transient\": {\n";
  r += "      \"duration\": " + num(nt.duration) + ",\n";
  r += "      \"reference_times\": " + object(ev.reference_times, "      ") + ",\n";
  r += "      \"slab_size\": " + num(nt.slab_size) + ",\n";
  r += "      \"time_degree\": " + std::to_string(nt.time_degree) + ",\n";
  r += "      \"max_visible_growth_rate\": " + num(nt.max_visible_growth_rate) + ",\n";
  r += "      \"slabs\": " + std::to_string(nt.slabs) + ",\n";
  r += "      \"initial_guess_returns\": " + std::to_string(nt.initial_guess_returns) + ",\n";
  r += "      \"drift\": " + object(nt.drift, "      ") + "\n";
  r += "    }\n  }\n}\n";
  return r;
}

void write_json(const Evidence& ev, const std::string& path) {
  std::ofstream f(path);
  if (!f) throw std::runtime_error("write_json: cannot open " + path);
  f << to_json(ev);
  if (!f) throw std::runtime_error("write_json: write failed " + path);
}

}  // namespace stdg::steady
