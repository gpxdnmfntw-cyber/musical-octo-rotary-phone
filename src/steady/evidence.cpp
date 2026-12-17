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

std::string pivots(const PivotReport& p) {
  if (!p.available) return "null";
  std::string r = "{\"shifted\": " + std::string(p.shifted ? "true" : "false") + ", \"dtau\": " + num(p.dtau) +
                  ", \"pipe_min_pivot\": [";
  for (std::size_t i = 0; i < p.pipe_min_pivot.size(); ++i) r += (i ? ", " : "") + num(p.pipe_min_pivot[i]);
  r += "], \"schur_size\": " + std::to_string(p.schur_size) + ", \"schur_min_pivot\": " + num(p.schur_min_pivot) +
       ", \"failed_pipe\": " + (p.failed_pipe >= 0 ? std::to_string(p.failed_pipe) : "null") +
       ", \"schur_failed\": " + (p.schur_failed ? "true" : "false") + "}";
  return r;
}

std::string array(const std::vector<real>& v) {
  std::string r = "[";
  for (std::size_t i = 0; i < v.size(); ++i) r += (i ? ", " : "") + num(v[i]);
  return r + "]";
}

}  // namespace

const char* evidence_status(const Certificate& c) noexcept {
  if (c.calls == 0) return "not_certified";
  switch (c.status) {
    case Status::certified:
    case Status::not_certified:
    case Status::stalled: return to_string(c.status);
    default: return "not_certified";
  }
}

std::vector<CalibratedValue> calibrated_values(const std::vector<Parameter>& params) {
  std::vector<CalibratedValue> r;
  for (const auto& p : params) r.push_back({p.id, p.value, p.admissible()});
  return r;
}

std::string to_json(const Evidence& ev) {
  const auto& c = ev.certificate;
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
  r += "    \"certificate\": {\"status\": " + str(evidence_status(c)) +
       ", \"repeated_solves\": " + std::to_string(c.calls) + ", \"max_scaled_residual\": " +
       (c.calls == 0 ? std::string("null") : num(c.max_scaled_residual)) + "},\n";
  if (ev.null_transient) {
    const auto& nt = *ev.null_transient;
    r += "    \"null_transient\": {\n";
    r += "      \"duration\": " + num(nt.duration) + ",\n";
    r += "      \"reference_times\": " + object(ev.reference_times, "      ") + ",\n";
    r += "      \"slab_size\": " + num(nt.slab_size) + ",\n";
    r += "      \"time_degree\": " + std::to_string(nt.time_degree) + ",\n";
    r += "      \"max_visible_growth_rate\": " + num(nt.max_visible_growth_rate) + ",\n";
    r += "      \"slabs\": " + std::to_string(nt.slabs) + ",\n";
    r += "      \"initial_guess_returns\": " + std::to_string(nt.initial_guess_returns) + ",\n";
    r += "      \"drift\": " + object(nt.drift, "      ") + "\n";
    r += "    }\n  },\n";
  } else {
    r += "    \"null_transient\": null\n  },\n";  // D48: not available
  }
  r += "  \"solver_report\": {\n";
  r += "    \"outcome\": " + (ev.outcome ? str(to_string(*ev.outcome)) : std::string("null")) + ",\n";
  r += "    \"certificate\": {\"pivots\": " + pivots(c.pivots) + ", \"lambda\": " + array(c.lambda) +
       ", \"lambda_bound\": " + array(c.lambda_bound) + "},\n";
  r += "    \"stage2\": {\"pivots\": " + pivots(ev.stage2_pivots) +
       ", \"krylov_per_newton\": " + num(ev.stage2_krylov_per_newton) + "}\n";
  r += "  }\n}\n";
  return r;
}

void write_json(const Evidence& ev, const std::string& path) {
  std::ofstream f(path);
  if (!f) throw std::runtime_error("write_json: cannot open " + path);
  f << to_json(ev);
  if (!f) throw std::runtime_error("write_json: write failed " + path);
}

}  // namespace stdg::steady
