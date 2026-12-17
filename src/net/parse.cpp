// Parser of the "stdg-net 1" text format (WP L1-C, issue #45). See docs/net-format.md.

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <utility>

#include "stdg/net/error.hpp"
#include "stdg/net/network.hpp"
#include "stdg/net/parse.hpp"

namespace stdg::net {

const char* to_string(NodeKind k) {
  switch (k) {
    case NodeKind::junction: return "junction";
    case NodeKind::volume: return "volume";
    case NodeKind::reservoir: return "reservoir";
    case NodeKind::massflow: return "massflow";
    case NodeKind::wall: return "wall";
    case NodeKind::outflow: return "outflow";
    case NodeKind::pump: return "pump";
  }
  return "?";
}

namespace {

std::vector<std::string> split_ws(const std::string& line) {
  std::vector<std::string> t;
  std::string cur;
  for (char ch : line) {
    if (ch == '#') break;
    if (std::isspace(static_cast<unsigned char>(ch))) {
      if (!cur.empty()) t.push_back(std::move(cur)), cur.clear();
    } else {
      cur.push_back(ch);
    }
  }
  if (!cur.empty()) t.push_back(std::move(cur));
  return t;
}

bool to_real(const std::string& s, real& v) {
  if (s.empty()) return false;
  char* e = nullptr;
  errno = 0;
  v = std::strtod(s.c_str(), &e);
  return e == s.c_str() + s.size() && std::isfinite(v);
}

bool to_size(const std::string& s, std::size_t& v) {
  if (s.empty() || s[0] == '-' || s[0] == '+') return false;
  char* e = nullptr;
  errno = 0;
  const unsigned long long x = std::strtoull(s.c_str(), &e, 10);
  if (e != s.c_str() + s.size() || errno != 0) return false;
  v = static_cast<std::size_t>(x);
  return true;
}

bool valid_name(const std::string& s) {
  if (s.empty() || !(std::isalpha(static_cast<unsigned char>(s[0])) || s[0] == '_')) return false;
  for (char c : s)
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '-'))
      return false;
  return true;
}

std::vector<std::string> split_on(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : s) {
    if (c == sep) out.push_back(std::move(cur)), cur.clear();
    else cur.push_back(c);
  }
  out.push_back(std::move(cur));
  return out;
}

class Parser {
public:
  Parser(std::string_view text, std::string_view source) : text_(text) {
    spec_.source = std::string(source);
  }

  NetworkSpec run() {
    std::istringstream in{std::string(text_)};
    std::string line;
    bool header_seen = false;
    while (std::getline(in, line)) {
      ++lineno_;
      if (!line.empty() && line.back() == '\r') line.pop_back();
      auto tok = split_ws(line);
      if (tok.empty()) continue;
      if (!header_seen) {
        header_seen = true;
        header(tok);
        if (fatal_) break;
        continue;
      }
      if (in_pipe_) pipe_statement(tok);
      else top_statement(tok);
    }
    if (!header_seen) {
      lineno_ = 0;
      err("empty input: expected the header line 'stdg-net " + std::to_string(kFormatVersion) + "'");
    }
    if (in_pipe_) {
      lineno_ = pipe_line_;
      err("pipe '" + pipe_.name + "' is not closed by 'endpipe'");
    }
    if (!errors_.empty()) throw NetworkError(errors_);
    return std::move(spec_);
  }

private:
  void err(const std::string& m) { errors_.push_back({spec_.source, lineno_, m}); }
  void err_at(int line, const std::string& m) { errors_.push_back({spec_.source, line, m}); }

  void header(const std::vector<std::string>& t) {
    std::size_t v = 0;
    if (t[0] != "stdg-net" || t.size() != 2 || !to_size(t[1], v)) {
      err("expected the header 'stdg-net <version>' as first statement, found '" + t[0] + "'");
      fatal_ = true;
      return;
    }
    if (static_cast<int>(v) != kFormatVersion) {
      err("unsupported format version " + t[1] + " (this reader supports version " +
          std::to_string(kFormatVersion) + ")");
      fatal_ = true;
      return;
    }
    spec_.format_version = static_cast<int>(v);
  }

  bool need(const std::vector<std::string>& t, std::size_t n, const char* usage) {
    if (t.size() == n) return true;
    err(std::string("'") + t[0] + "' takes " + std::to_string(n - 1) + " argument(s): " + usage);
    return false;
  }

  bool num(const std::string& s, real& v, const char* what) {
    if (to_real(s, v)) return true;
    err(std::string("expected a number for ") + what + ", found '" + s + "'");
    return false;
  }

  // series: <number> | cheb(t0,t1,c0,c1,...) | ramp(t0,t1,v0,v1) | cgl(t0,t1,v0,v1,...)
  bool series(const std::string& s, TimeSeries& out, const char* what) {
    real v = 0;
    if (to_real(s, v)) {
      out = TimeSeries::constant(v);
      return true;
    }
    const auto lp = s.find('(');
    if (lp == std::string::npos || s.back() != ')') {
      err(std::string("expected a number or cheb(...)/ramp(...)/cgl(...) for ") + what +
          ", found '" + s + "'");
      return false;
    }
    const std::string fn = s.substr(0, lp);
    std::vector<real> a;
    for (const auto& p : split_on(s.substr(lp + 1, s.size() - lp - 2), ',')) {
      real x = 0;
      if (!to_real(p, x)) {
        err(std::string("bad number '") + p + "' in " + what + " series '" + s + "'");
        return false;
      }
      a.push_back(x);
    }
    if (fn != "cheb" && fn != "ramp" && fn != "cgl") {
      err("unknown series type '" + fn + "' (use cheb, ramp or cgl)");
      return false;
    }
    const std::size_t minargs = fn == "cheb" ? 3 : 4;
    if (a.size() < minargs || (fn == "ramp" && a.size() != 4)) {
      err(fn + "(...) for " + what +
          (fn == "ramp"   ? " needs exactly t0,t1,v0,v1"
           : fn == "cheb" ? " needs t0,t1 and at least 1 coefficient"
                          : " needs t0,t1 and at least 2 values"));
      return false;
    }
    if (!(a[1] > a[0])) {
      err(fn + "(...) for " + what + " needs t1 > t0");
      return false;
    }
    std::vector<real> rest(a.begin() + 2, a.end());
    if (fn == "cheb") out = TimeSeries::chebyshev(a[0], a[1], std::move(rest));
    else if (fn == "ramp") out = TimeSeries::ramp(a[0], a[1], a[2], a[3]);
    else out = TimeSeries::from_cgl_values(a[0], a[1], rest);
    return true;
  }

  // ---- top level ----
  void top_statement(const std::vector<std::string>& t) {
    const std::string& k = t[0];
    if (k == "gravity") {
      if (!need(t, 4, "gx gy gz")) return;
      geom::Vec3 g{};
      for (std::size_t i = 0; i < 3; ++i)
        if (!num(t[i + 1], g[i], "gravity")) return;
      spec_.gravity = g;
    } else if (k == "allow_disconnected") {
      spec_.allow_disconnected = true;
    } else if (k == "pipe") {
      if (!need(t, 2, "name")) return;
      if (!valid_name(t[1])) return err("invalid pipe name '" + t[1] + "'");
      for (const auto& p : spec_.pipes)
        if (p.name == t[1])
          return err("pipe '" + t[1] + "' already declared on line " + std::to_string(p.line));
      in_pipe_ = true;
      pipe_ = PipeSpec{};
      pipe_.name = t[1];
      pipe_.line = pipe_line_ = lineno_;
    } else if (k == "valve") {
      valve(t);
    } else if (k == "junction" || k == "volume" || k == "reservoir" || k == "massflow" ||
               k == "wall" || k == "outflow" || k == "pump") {
      node(t);
    } else if (k == "endpipe") {
      err("'endpipe' without a matching 'pipe'");
    } else {
      err("unknown statement '" + k + "'");
    }
  }

  static bool split_kv(const std::string& tok, std::string& k, std::string& v) {
    const auto e = tok.find('=');
    if (e == std::string::npos || e == 0) return false;
    k = tok.substr(0, e);
    v = tok.substr(e + 1);
    return true;
  }

  void valve(const std::vector<std::string>& t) {
    if (t.size() < 2 || !valid_name(t[1])) return err("'valve' needs a name: valve <name> open=<series> ...");
    for (const auto& x : spec_.valves)
      if (x.name == t[1])
        return err("valve '" + t[1] + "' already declared on line " + std::to_string(x.line));
    ValveSpec v;
    v.name = t[1];
    v.line = lineno_;
    bool have_open = false, ok = true;
    for (std::size_t i = 2; i < t.size(); ++i) {
      std::string k, val;
      if (!split_kv(t[i], k, val)) {
        err("expected key=value, found '" + t[i] + "'");
        ok = false;
      } else if (k == "open") {
        have_open = series(val, v.open, "open");
        if (!have_open) ok = false;
      } else if (k == "k_open" || k == "k_closed") {
        real x = 0;
        if (!num(val, x, k.c_str())) ok = false;
        else if (x < 0) err(k + " must be >= 0"), ok = false;
        else (k == "k_open" ? v.k_open : v.k_closed) = x;
      } else {
        err("unknown valve attribute '" + k + "' (open, k_open, k_closed)");
        ok = false;
      }
    }
    if (!have_open && ok) err("valve '" + v.name + "' needs open=<series>");
    spec_.valves.push_back(std::move(v));
  }

  void node(const std::vector<std::string>& t) {
    NodeSpec n;
    const std::string& kw = t[0];
    n.kind = kw == "junction"    ? NodeKind::junction
             : kw == "volume"    ? NodeKind::volume
             : kw == "reservoir" ? NodeKind::reservoir
             : kw == "massflow"  ? NodeKind::massflow
             : kw == "wall"      ? NodeKind::wall
             : kw == "outflow"   ? NodeKind::outflow
                                 : NodeKind::pump;
    n.line = lineno_;
    if (t.size() < 2 || !valid_name(t[1])) return err("'" + kw + "' needs a name: " + kw + " <name> ...");
    n.name = t[1];
    for (const auto& x : spec_.nodes)
      if (x.name == n.name)
        return err("node '" + n.name + "' already declared on line " + std::to_string(x.line));
    static const std::map<NodeKind, std::set<std::string>> node_keys = {
        {NodeKind::junction, {"V", "z"}},
        {NodeKind::volume, {"V", "z"}},
        {NodeKind::reservoir, {"p", "T"}},
        {NodeKind::massflow, {"mdot", "T"}},
        {NodeKind::wall, {}},
        {NodeKind::outflow, {"p", "T"}},
        {NodeKind::pump, {"V", "z", "dp", "curves", "H_R", "Q_R", "omega_R", "rho_R", "tau_R", "eta_R", "speed"}}};
    bool ok = true;
    for (std::size_t i = 2; i < t.size(); ++i) {
      std::string k, val;
      const bool kv = split_kv(t[i], k, val);
      if (!kv) {
        const auto c = t[i].find(':');
        if (c == std::string::npos) {
          err("expected <pipe>:<start|end> or key=value, found '" + t[i] + "'");
          ok = false;
          continue;
        }
        ConnectionSpec cs;
        cs.pipe = t[i].substr(0, c);
        const std::string e = t[i].substr(c + 1);
        cs.line = lineno_;
        if (e == "start") cs.end = End::start;
        else if (e == "end") cs.end = End::end;
        else {
          err("pipe end must be 'start' or 'end', found '" + e + "' in '" + t[i] + "'");
          ok = false;
          continue;
        }
        if (!valid_name(cs.pipe)) {
          err("invalid pipe name in '" + t[i] + "'");
          ok = false;
          continue;
        }
        n.connections.push_back(std::move(cs));
        continue;
      }
      static const std::set<std::string> conn_keys = {"k", "k_in", "k_out", "angle", "valve"};
      if (!n.connections.empty() && (conn_keys.count(k) || !node_keys.at(n.kind).count(k))) {
        // attribute of the last connection
        auto& c = n.connections.back();
        real x = 0;
        if (k == "k") {
          if (!num(val, x, "k")) ok = false;
          else if (x < 0) err("loss coefficient k must be >= 0"), ok = false;
          else c.k_in = c.k_out = x;
        } else if (k == "k_in" || k == "k_out") {
          if (!num(val, x, k.c_str())) ok = false;
          else if (x < 0) err("loss coefficient " + k + " must be >= 0"), ok = false;
          else (k == "k_in" ? c.k_in : c.k_out) = x;
        } else if (k == "angle") {
          if (!num(val, x, "angle")) ok = false;
          else if (x < 0 || x > 180) err("angle must be in [0, 180] degrees"), ok = false;
          else c.angle_deg = x;
        } else if (k == "valve") {
          c.valve = val;
        } else {
          err("unknown connection attribute '" + k + "' (k, k_in, k_out, angle, valve)");
          ok = false;
        }
        continue;
      }
      if (!node_keys.at(n.kind).count(k)) {
        err("attribute '" + k + "' is not valid for " + kw + " (valid before the connections: " +
            list_keys(node_keys.at(n.kind)) + ")");
        ok = false;
        continue;
      }
      if (k == "curves") {
        if (!valid_name(val)) err("curves needs a key name, found '" + val + "'"), ok = false;
        else n.curves = val;
      } else if (k == "V" || k == "z") {
        real x = 0;
        if (!num(val, x, k.c_str())) ok = false;
        else if (k == "V") {
          if (!(x > 0)) err("volume V must be > 0"), ok = false;
          else n.volume = x;
        } else {
          n.z = x;
        }
      } else {
        TimeSeries s;
        if (!series(val, s, k.c_str())) ok = false;
        else n.params[k] = std::move(s);
      }
    }
    (void)ok;
    spec_.nodes.push_back(std::move(n));
  }

  static std::string list_keys(const std::set<std::string>& s) {
    if (s.empty()) return "none";
    std::string r;
    for (const auto& x : s) r += (r.empty() ? "" : ", ") + x;
    return r;
  }

  // ---- pipe block ----
  void pipe_statement(const std::vector<std::string>& t) {
    const std::string& k = t[0];
    real v = 0;
    std::size_t n = 0;
    if (k == "endpipe") {
      end_pipe();
    } else if (k == "point") {
      if (!need(t, 4, "x y z")) return;
      geom::Vec3 p{};
      for (std::size_t i = 0; i < 3; ++i)
        if (!num(t[i + 1], p[i], "point coordinate")) return;
      pipe_.points.push_back(p);
    } else if (k == "corner") {
      if (need(t, 2, "point-index")) {
        if (!to_size(t[1], n)) err("corner needs a non-negative point index, found '" + t[1] + "'");
        else pipe_.corners.push_back(n);
      }
    } else if (k == "break_at") {
      if (need(t, 2, "arclength") && num(t[1], v, "break_at")) {
        if (v <= 0) err("break_at must be > 0");
        else pipe_.break_positions.push_back(v);
      }
    } else if (k == "fit_tol") {
      if (need(t, 2, "tol") && num(t[1], v, "fit_tol")) {
        if (!(v > 0)) err("fit_tol must be > 0");
        else pipe_.fit_tol = v;
      }
    } else if (k == "degree") {
      if (need(t, 2, "N")) {
        if (!to_size(t[1], n) || n < 1 || n > 32) err("degree must be an integer in [1, 32]");
        else pipe_.degree = static_cast<int>(n);
      }
    } else if (k == "elements") {
      if (need(t, 2, "count")) {
        if (!to_size(t[1], n) || n < 1) err("elements must be a positive integer");
        else pipe_.elements = n;
      }
    } else if (k == "h_max") {
      if (need(t, 2, "length") && num(t[1], v, "h_max")) {
        if (!(v > 0)) err("h_max must be > 0");
        else pipe_.h_max = v;
      }
    } else if (k == "roughness") {
      if (need(t, 2, "metres") && num(t[1], v, "roughness")) {
        if (v < 0) err("roughness must be >= 0");
        else pipe_.roughness = v;
      }
    } else if (k == "multiplicity") {
      if (need(t, 2, "count")) {
        if (!to_size(t[1], n) || n < 1) err("multiplicity must be a positive integer");
        else pipe_.multiplicity = n;
      }
    } else if (k == "dh") {
      if (need(t, 2, "metres") && num(t[1], v, "dh")) {
        if (!(v > 0)) err("dh must be > 0");
        else pipe_.hydraulic_diameter = v;
      }
    } else if (k == "area") {
      area(t);
    } else if (k == "pipe") {
      err("'pipe' inside a pipe block (missing 'endpipe' for '" + pipe_.name + "' from line " +
          std::to_string(pipe_line_) + "?)");
    } else {
      err("unknown pipe statement '" + k + "'");
    }
  }

  void area(const std::vector<std::string>& t) {
    AreaPiece p;
    p.line = lineno_;
    std::size_t i = 1;
    if (i < t.size() && t[i] == "piece") {
      if (t.size() < i + 3) return err("area piece needs: area piece <s0> <s1|end> <const|linear|cheb> ...");
      if (!num(t[i + 1], p.s0, "piece s0")) return;
      if (t[i + 2] == "end") p.s1 = -1.0;  // up to the pipe length
      else if (!num(t[i + 2], p.s1, "piece s1")) return;
      if ((t[i + 2] != "end" && !(p.s1 > p.s0)) || p.s0 < 0)
        return err("area piece needs 0 <= s0 < s1 (or s1 = end)");
      i += 3;
    }
    if (i >= t.size()) return err("area needs const <A>, linear <A0> <A1> or cheb <c0> ...");
    const std::string kind = t[i++];
    std::vector<real> a;
    for (; i < t.size(); ++i) {
      real x = 0;
      if (!num(t[i], x, "area value")) return;
      a.push_back(x);
    }
    if (kind == "const") {
      if (a.size() != 1) return err("area const takes one value");
      p.c = {a[0]};
    } else if (kind == "linear") {
      if (a.size() != 2) return err("area linear takes two values (A at the piece start and end)");
      p.c = {0.5 * (a[0] + a[1]), 0.5 * (a[1] - a[0])};
    } else if (kind == "cheb") {
      if (a.empty()) return err("area cheb needs at least one coefficient");
      p.c = a;
    } else {
      return err("unknown area law '" + kind + "' (const, linear, cheb)");
    }
    if (kind != "cheb" && a[0] <= 0) return err("area values must be > 0");
    if (kind == "linear" && a[1] <= 0) return err("area values must be > 0");
    pipe_.area.push_back(std::move(p));
  }

  void end_pipe() {
    in_pipe_ = false;
    const int l = pipe_line_;
    if (pipe_.points.size() < 2)
      err_at(l, "pipe '" + pipe_.name + "' needs at least 2 points, found " +
                    std::to_string(pipe_.points.size()));
    for (std::size_t c : pipe_.corners)
      if (c == 0 || c + 1 >= pipe_.points.size())
        err_at(l, "pipe '" + pipe_.name + "': corner index " + std::to_string(c) +
                      " must be an interior point (1.." +
                      std::to_string(pipe_.points.size() >= 2 ? pipe_.points.size() - 2 : 0) + ")");
    if (pipe_.area.empty()) err_at(l, "pipe '" + pipe_.name + "' has no area law (add 'area ...')");
    if (pipe_.elements > 0 && pipe_.h_max > 0)
      err_at(l, "pipe '" + pipe_.name + "': give either 'elements' or 'h_max', not both");
    spec_.pipes.push_back(std::move(pipe_));
    pipe_ = PipeSpec{};
  }

  std::string_view text_;
  NetworkSpec spec_;
  std::vector<Diagnostic> errors_;
  int lineno_ = 0;
  bool fatal_ = false;
  bool in_pipe_ = false;
  int pipe_line_ = 0;
  PipeSpec pipe_;
};

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw NetworkError({{path, 0, "cannot open file"}});
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

NetworkSpec parse_network(std::string_view text, std::string_view source) {
  return Parser(text, source).run();
}

NetworkSpec parse_network_file(const std::string& path) {
  return parse_network(read_file(path), path);
}

Network load_network(std::string_view text, std::string_view source) {
  return build_network(parse_network(text, source));
}

Network load_network_file(const std::string& path) {
  return build_network(parse_network_file(path));
}

Network load_network_file(const std::string& path, const BuildOptions& opt) {
  return build_network(parse_network_file(path), opt);
}

}  // namespace stdg::net
