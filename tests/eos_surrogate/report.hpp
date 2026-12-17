#pragma once
// Result collection and JSON output of the verification suite (consumed by tools/eos_verify).

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "eos_surrogate.hpp"

namespace stdg::eos::verify {

struct Check {
  std::string id;      ///< e.g. "accuracy.T"
  std::string group;   ///< accuracy | consistency | stability | smoothness | status | release
  std::string what;    ///< one-line description incl. where the limit comes from
  bool pass = false;
  bool flag = false;  ///< a yes/no check: `pass` is not derived from measured <= limit
  bool reported = false;  ///< a reported figure, not a gate (limit +inf, always passes)
  double measured = 0.0;
  double limit = 0.0;
  std::string note;
};

struct Table {
  std::string name;
  std::vector<std::string> columns;
  std::vector<std::vector<double>> rows;
};

struct Report {
  std::string surrogate;
  ClaimedErrors claimed;
  std::vector<Check> checks;
  std::vector<Table> tables;
  std::vector<std::pair<std::string, std::string>> notes;

  void add(std::string id, std::string group, std::string what, double measured, double limit,
           std::string note = {}) {
    Check c;
    c.id = std::move(id);
    c.group = std::move(group);
    c.what = std::move(what);
    c.measured = measured;
    c.limit = limit;
    c.pass = std::isfinite(measured) && measured <= limit;
    c.note = std::move(note);
    checks.push_back(std::move(c));
  }
  void add_flag(std::string id, std::string group, std::string what, bool ok, double measured,
                std::string note = {}) {
    Check c;
    c.id = std::move(id);
    c.group = std::move(group);
    c.what = std::move(what);
    c.pass = ok;
    c.flag = true;
    c.measured = measured;
    c.limit = 0.0;
    c.note = std::move(note);
    checks.push_back(std::move(c));
  }
  /// A measured figure that is reported, not gated (D16: e.g. the header claims, the quantities
  /// T3 §7 has no row for). Stored as a check with limit +inf so that it appears in every report.
  void report(std::string id, std::string group, std::string what, double measured, std::string note = {}) {
    add(std::move(id), std::move(group), std::move(what), measured, std::numeric_limits<double>::infinity(),
        std::move(note));
    checks.back().reported = true;
    checks.back().pass = true;
  }
  [[nodiscard]] const Check* find(const std::string& id) const {
    for (const auto& c : checks)
      if (c.id == id) return &c;
    return nullptr;
  }
  [[nodiscard]] bool passed(const std::string& id) const {
    const Check* c = find(id);
    return c && c->pass;
  }
  [[nodiscard]] int failures() const {
    int n = 0;
    for (const auto& c : checks) n += c.pass ? 0 : 1;
    return n;
  }
};

namespace detail {
inline std::string esc(const std::string& s) {
  std::string o;
  for (char ch : s) {
    if (ch == '"' || ch == '\\') {
      o += '\\';
      o += ch;
    } else if (ch == '\n') {
      o += "\\n";
    } else {
      o += ch;
    }
  }
  return o;
}
inline std::string num(double x) {
  if (std::isnan(x)) return "null";
  if (std::isinf(x)) return x > 0 ? "1e999" : "-1e999";
  char b[40];
  std::snprintf(b, sizeof b, "%.17g", x);
  return b;
}
}  // namespace detail

inline void write_json(const Report& r, const std::string& path) {
  std::ofstream o(path);
  using detail::esc;
  using detail::num;
  o << "{\n\"surrogate\": \"" << esc(r.surrogate) << "\",\n";
  const auto& c = r.claimed;
  o << "\"claimed\": {\"source\": \"" << esc(c.source) << "\", \"s_abs\": " << num(c.s_abs)
    << ", \"T_abs\": " << num(c.T_abs) << ", \"p_rel_rhoc2\": " << num(c.p_rel_rhoc2)
    << ", \"c2_rel\": " << num(c.c2_rel) << ", \"cv_rel\": " << num(c.cv_rel)
    << ", \"g_abs\": " << num(c.g_abs) << ", \"third_rel\": " << num(c.third_rel)
    << ", \"consistency_rel\": " << num(c.consistency_rel) << ", \"jet_order\": " << c.jet_order
    << ", \"extension_order\": " << c.extension_order << "},\n";
  o << "\"checks\": [\n";
  for (std::size_t i = 0; i < r.checks.size(); ++i) {
    const auto& k = r.checks[i];
    o << " {\"id\": \"" << esc(k.id) << "\", \"group\": \"" << esc(k.group) << "\", \"what\": \""
      << esc(k.what) << "\", \"flag\": " << (k.flag ? "true" : "false")
      << ", \"reported\": " << (k.reported ? "true" : "false") << ", \"pass\": " << (k.pass ? "true" : "false")
      << ", \"measured\": " << num(k.measured) << ", \"limit\": " << num(k.limit)
      << ", \"note\": \"" << esc(k.note) << "\"}" << (i + 1 < r.checks.size() ? "," : "") << "\n";
  }
  o << "],\n\"tables\": [\n";
  for (std::size_t t = 0; t < r.tables.size(); ++t) {
    const auto& tb = r.tables[t];
    o << " {\"name\": \"" << esc(tb.name) << "\", \"columns\": [";
    for (std::size_t i = 0; i < tb.columns.size(); ++i)
      o << (i ? ", " : "") << "\"" << esc(tb.columns[i]) << "\"";
    o << "], \"rows\": [";
    for (std::size_t i = 0; i < tb.rows.size(); ++i) {
      o << (i ? ", " : "") << "[";
      for (std::size_t j = 0; j < tb.rows[i].size(); ++j) o << (j ? ", " : "") << num(tb.rows[i][j]);
      o << "]";
    }
    o << "]}" << (t + 1 < r.tables.size() ? "," : "") << "\n";
  }
  o << "],\n\"notes\": {";
  for (std::size_t i = 0; i < r.notes.size(); ++i)
    o << (i ? ", " : "") << "\"" << esc(r.notes[i].first) << "\": \"" << esc(r.notes[i].second) << "\"";
  o << "}\n}\n";
}

}  // namespace stdg::eos::verify
