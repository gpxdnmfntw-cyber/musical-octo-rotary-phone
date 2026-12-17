// Validation, orientation, numbering and meshing of a network description (WP L1-C, #45).

#include <algorithm>
#include <cmath>
#include <array>
#include <cstdio>
#include <exception>
#include <limits>
#include <numbers>
#include <set>

#include "stdg/cheb/runtime.hpp"
#include "stdg/net/error.hpp"
#include "stdg/net/network.hpp"

namespace stdg::net {

std::size_t Network::pipe_index(const std::string& name) const {
  for (std::size_t i = 0; i < pipes.size(); ++i)
    if (pipes[i].name == name) return i;
  return npos;
}

std::size_t Network::node_index(const std::string& name) const {
  for (std::size_t i = 0; i < nodes.size(); ++i)
    if (nodes[i].name == name) return i;
  return npos;
}

void Network::locate_element(std::size_t global, std::size_t& pipe, std::size_t& local) const {
  expects(global < total_elements, "Network::locate_element: id out of range");
  for (std::size_t p = pipes.size(); p-- > 0;) {
    if (global >= pipes[p].first_element) {
      pipe = p;
      local = global - pipes[p].first_element;
      return;
    }
  }
}

std::size_t Network::count_nodes(NodeKind k) const {
  return static_cast<std::size_t>(
      std::count_if(nodes.begin(), nodes.end(), [k](const Node& n) { return n.kind == k; }));
}

namespace {

class Diag {
public:
  explicit Diag(std::string source) : source_(std::move(source)) {}
  void err(int line, std::string m) { d_.push_back({source_, line, std::move(m)}); }
  [[nodiscard]] bool any() const { return !d_.empty(); }
  [[nodiscard]] std::vector<Diagnostic> take() { return std::move(d_); }
  [[nodiscard]] const std::string& source() const { return source_; }

private:
  std::string source_;
  std::vector<Diagnostic> d_;
};

std::string fmt(real v) {
  char b[48];
  std::snprintf(b, sizeof b, "%.6g", v);
  return b;
}

// Resolve and validate the area pieces of a pipe of length L; returns false on error.
bool resolve_area(const PipeSpec& ps, real L, std::vector<AreaPiece>& out, Diag& d) {
  out = ps.area;
  bool ok = true;
  const real tol = 1e-6 * L;
  for (auto& p : out)
    if (p.s1 < 0) p.s1 = L;
  std::sort(out.begin(), out.end(),
            [](const AreaPiece& a, const AreaPiece& b) { return a.s0 < b.s0; });
  if (std::abs(out.front().s0) > tol) {
    d.err(out.front().line, "pipe '" + ps.name + "': area law starts at s = " + fmt(out.front().s0) +
                                ", but must start at 0");
    ok = false;
  }
  out.front().s0 = 0.0;
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (!(out[i].s1 > out[i].s0)) {
      d.err(out[i].line, "pipe '" + ps.name + "': area piece [" + fmt(out[i].s0) + ", " +
                             fmt(out[i].s1) + "] is empty or beyond the pipe length " + fmt(L));
      ok = false;
      continue;
    }
    if (i + 1 < out.size()) {
      const real gap = out[i + 1].s0 - out[i].s1;
      if (std::abs(gap) > tol) {
        d.err(out[i + 1].line,
              "pipe '" + ps.name + "': area pieces " + (gap > 0 ? "leave a gap" : "overlap") +
                  " between s = " + fmt(out[i].s1) + " and s = " + fmt(out[i + 1].s0));
        ok = false;
      } else {
        out[i + 1].s0 = out[i].s1;
      }
    }
  }
  if (std::abs(out.back().s1 - L) > tol) {
    d.err(out.back().line, "pipe '" + ps.name + "': area law ends at s = " + fmt(out.back().s1) +
                               ", but the centerline length is " + fmt(L));
    ok = false;
  }
  out.back().s1 = L;
  if (!ok) return false;
  std::vector<real> xi(65);
  cheb::cgl_nodes(64, xi);
  for (const auto& p : out) {
    real mn = std::numeric_limits<real>::infinity();
    for (real x : xi) mn = std::min(mn, cheb::eval(p.c, x));
    if (!(mn > 0)) {
      d.err(p.line, "pipe '" + ps.name + "': area law is not positive on [" + fmt(p.s0) + ", " +
                        fmt(p.s1) + "] (minimum " + fmt(mn) + " m^2)");
      ok = false;
    }
  }
  return ok;
}

std::size_t piece_of(const std::vector<AreaPiece>& pieces, real s) {
  for (std::size_t i = 0; i < pieces.size(); ++i)
    if (s < pieces[i].s1) return i;
  return pieces.size() - 1;
}

// Element breakpoints: geometry breaks and area-piece edges are always breakpoints.
bool make_breaks(const PipeSpec& ps, const geom::Centerline& cl,
                 const std::vector<AreaPiece>& area, std::vector<real>& breaks, Diag& d) {
  const real L = cl.length();
  std::vector<real> edges = geom::aligned_breakpoints(cl, 10.0 * L, geom::Align::patches);
  for (const auto& p : area) {
    edges.push_back(p.s0);
    edges.push_back(p.s1);
  }
  std::sort(edges.begin(), edges.end());
  std::vector<real> spans{edges.front()};
  for (real e : edges)
    if (e - spans.back() > 1e-9 * L) spans.push_back(e);
  spans.back() = L;
  const std::size_t m = spans.size() - 1;
  std::vector<std::size_t> cnt(m, 1);
  if (ps.elements > 0) {
    if (ps.elements < m) {
      d.err(ps.line, "pipe '" + ps.name + "': elements = " + std::to_string(ps.elements) +
                         " is less than the " + std::to_string(m) +
                         " segments required by centerline patches and area pieces");
      return false;
    }
    for (std::size_t extra = ps.elements - m; extra > 0; --extra) {
      std::size_t best = 0;
      real bl = 0;
      for (std::size_t k = 0; k < m; ++k) {
        const real l = (spans[k + 1] - spans[k]) / static_cast<real>(cnt[k]);
        if (l > bl) bl = l, best = k;
      }
      ++cnt[best];
    }
  } else if (ps.h_max > 0) {
    for (std::size_t k = 0; k < m; ++k)
      cnt[k] = static_cast<std::size_t>(
          std::max(1.0, std::ceil((spans[k + 1] - spans[k]) / ps.h_max * (1.0 - 1e-12))));
  }
  breaks.assign(1, 0.0);
  for (std::size_t k = 0; k < m; ++k)
    for (std::size_t e = 1; e <= cnt[k]; ++e)
      breaks.push_back(e == cnt[k] ? spans[k + 1]
                                   : spans[k] + (spans[k + 1] - spans[k]) * static_cast<real>(e) /
                                                    static_cast<real>(cnt[k]));
  return true;
}

// nodal values at ascending-s nodes -> Chebyshev coefficients in xi (descending CGL nodes)
void to_coeffs(const std::vector<real>& nodal, std::size_t e, std::size_t n, std::vector<real>& out) {
  std::vector<real> f(n), c(n);
  for (std::size_t k = 0; k < n; ++k) f[k] = nodal[e * n + (n - 1 - k)];
  cheb::values_to_coeffs(f, c);
  out.insert(out.end(), c.begin(), c.end());
}

PipeMesh make_mesh(const PipeSpec& ps, const geom::Centerline& cl,
                   const std::vector<AreaPiece>& area, std::vector<real> breaks,
                   const geom::Vec3& g) {
  PipeMesh m;
  m.degree = ps.degree;
  m.length = cl.length();
  m.num_elements = breaks.size() - 1;
  m.breaks = std::move(breaks);
  m.nodal = geom::map_to_mesh(cl, m.breaks, ps.degree, g);
  const std::size_t n = m.n();
  std::vector<real> A(m.nodal.s.size()), dA(A.size()), Dh(A.size());
  for (std::size_t e = 0; e < m.num_elements; ++e) {
    const AreaPiece& p = area[piece_of(area, 0.5 * (m.breaks[e] + m.breaks[e + 1]))];
    std::vector<real> d(p.c.size());
    cheb::derivative(p.c, d);
    for (std::size_t j = 0; j < n; ++j) {
      const std::size_t k = e * n + j;
      const real xi = std::clamp((2.0 * m.nodal.s[k] - p.s0 - p.s1) / (p.s1 - p.s0), -1.0, 1.0);
      A[k] = cheb::eval(p.c, xi);
      dA[k] = cheb::eval(d, xi) * 2.0 / (p.s1 - p.s0);
      Dh[k] = ps.hydraulic_diameter ? *ps.hydraulic_diameter
                                    : std::sqrt(4.0 * A[k] / std::numbers::pi_v<real>);
    }
  }
  for (std::size_t e = 0; e < m.num_elements; ++e) {
    to_coeffs(m.nodal.kappa, e, n, m.kappa);
    to_coeffs(m.nodal.elevation, e, n, m.elevation);
    to_coeffs(m.nodal.g_dot_t, e, n, m.g_dot_t);
    to_coeffs(A, e, n, m.area);
    to_coeffs(dA, e, n, m.darea_ds);
    to_coeffs(Dh, e, n, m.dh);
  }
  return m;
}

real angle_deg(const geom::Vec3& a, const geom::Vec3& b) {
  return std::acos(std::clamp(geom::dot(a, b), -1.0, 1.0)) * 180.0 / std::numbers::pi_v<real>;
}

void check_series_positive(const NodeSpec& n, const char* key, Diag& d) {
  real lo = 0, hi = 0;
  n.params.at(key).range(lo, hi);
  if (!(lo > 0))
    d.err(n.line, std::string(to_string(n.kind)) + " '" + n.name + "': " + key +
                      " must stay positive (minimum " + fmt(lo) + ")");
}

/// A pump is either the homologous pump of issue #68 item 3 (curves=<key>, constant positive
/// rated data H_R, Q_R, omega_R, rho_R and one of tau_R, eta_R, prescribed speed=<series>;
/// ADR 0068 §3.3) or the dp=<series> placeholder, a test device (ADR 0065 §2).
void check_pump(const NodeSpec& n, Diag& d) {
  static const std::array<const char*, 7> rated{"H_R", "Q_R", "omega_R", "rho_R", "tau_R", "eta_R", "speed"};
  const std::string who = "pump '" + n.name + "'";
  const bool dp = n.params.count("dp") > 0, hom = !n.curves.empty();
  if (dp == hom) {
    d.err(n.line, who + " needs exactly one of curves=<key> (homologous pump) and dp=<series> (placeholder)");
    return;
  }
  if (dp) {
    for (const char* k : rated)
      if (n.params.count(k))
        d.err(n.line, who + ": " + k + "= belongs to a homologous pump (curves=<key>), not to the dp= placeholder");
    return;
  }
  for (const char* k : {"H_R", "Q_R", "omega_R", "rho_R"}) {
    const auto it = n.params.find(k);
    if (it == n.params.end()) {
      d.err(n.line, who + " needs " + k + "=<number> (rated data)");
    } else if (!it->second.is_constant() || !(it->second.value(0) > 0)) {
      d.err(n.line, who + ": " + k + " must be a positive constant");
    }
  }
  const bool tau = n.params.count("tau_R") > 0, eta = n.params.count("eta_R") > 0;
  if (tau == eta) {
    d.err(n.line, who + " needs exactly one of tau_R=<N m> and eta_R=<rated efficiency>");
  } else {
    const TimeSeries& s = n.params.at(tau ? "tau_R" : "eta_R");
    if (!s.is_constant() || !(s.value(0) > 0))
      d.err(n.line, who + ": " + (tau ? "tau_R" : "eta_R") + " must be a positive constant");
  }
  if (!n.params.count("speed")) d.err(n.line, who + " needs speed=<series> (prescribed shaft speed, rad/s)");
}

}  // namespace

Network build_network(const NetworkSpec& spec) {
  Diag d(spec.source);
  Network net;
  net.source = spec.source;
  net.gravity = spec.gravity;
  const real gn = geom::norm(spec.gravity);

  // --- names -------------------------------------------------------------------------
  auto dup = [&](const auto& v, const char* what) {
    std::set<std::string> seen;
    for (const auto& x : v)
      if (!seen.insert(x.name).second)
        d.err(x.line, std::string("duplicate ") + what + " name '" + x.name + "'");
  };
  dup(spec.pipes, "pipe");
  dup(spec.nodes, "node");
  dup(spec.valves, "valve");
  if (spec.pipes.empty()) d.err(0, "the network has no pipes");

  // --- valves --------------------------------------------------------------------------
  for (const auto& vs : spec.valves) {
    real lo = 0, hi = 0;
    vs.open.range(lo, hi);
    if (lo < -1e-9 || hi > 1.0 + 1e-9)
      d.err(vs.line, "valve '" + vs.name + "': open fraction must lie in [0, 1], found range [" +
                         fmt(lo) + ", " + fmt(hi) + "]");
    if (vs.k_open < 0 || vs.k_closed < vs.k_open)
      d.err(vs.line, "valve '" + vs.name + "': need 0 <= k_open <= k_closed");
    net.valves.push_back({vs.name, vs.open, vs.k_open, vs.k_closed});
  }

  // --- pipes: fit centerline, area, mesh ---------------------------------------------------
  std::vector<bool> pipe_ok(spec.pipes.size(), false);
  for (std::size_t i = 0; i < spec.pipes.size(); ++i) {
    const PipeSpec& ps = spec.pipes[i];
    Pipe p;
    p.name = ps.name;
    p.line = ps.line;
    p.roughness = ps.roughness;
    p.multiplicity = ps.multiplicity;
    if (ps.points.size() < 2 || ps.area.empty() || ps.degree < 1) {
      d.err(ps.line, "pipe '" + ps.name + "': needs >= 2 points, an area law and degree >= 1");
      net.pipes.push_back(std::move(p));
      continue;
    }
    try {
      geom::FitOptions fo;
      fo.tol = ps.fit_tol;
      fo.corners = ps.corners;
      fo.break_positions = ps.break_positions;
      p.centerline = geom::Centerline::fit(ps.points, fo);
      const auto& rep = p.centerline.report();
      if (rep.patches_over_tol > 0)  // reported, not rejected (PLAN.md D16)
        net.warnings.push_back(spec.source + ":" + std::to_string(ps.line) + ": pipe '" + ps.name +
                               "': the fit tolerance " + fmt(ps.fit_tol) + " m is not met on " +
                               std::to_string(rep.patches_over_tol) + " patch(es) (max residual " +
                               fmt(rep.max_residual) + " m)");
      if (rep.suspicious_corners)
        net.warnings.push_back(spec.source + ":" + std::to_string(ps.line) + ": pipe '" + ps.name +
                               "': many corners detected, check the points");
      if (rep.curvature_suspect)
        net.warnings.push_back(spec.source + ":" + std::to_string(ps.line) + ": pipe '" + ps.name +
                               "': fitted curvature does not follow the data (add break_at)");
      std::vector<AreaPiece> area;
      std::vector<real> breaks;
      if (!resolve_area(ps, p.centerline.length(), area, d) ||
          !make_breaks(ps, p.centerline, area, breaks, d)) {
        net.pipes.push_back(std::move(p));
        continue;
      }
      p.area = area;
      p.mesh = make_mesh(ps, p.centerline, area, std::move(breaks), spec.gravity);
      pipe_ok[i] = true;
    } catch (const std::exception& ex) {
      d.err(ps.line, "pipe '" + ps.name + "': centerline/mesh failed: " + ex.what());
    }
    net.pipes.push_back(std::move(p));
  }

  // --- nodes and connections ----------------------------------------------------------------
  std::vector<std::array<std::size_t, 2>> end_conn(spec.pipes.size(), {npos, npos});
  for (const auto& ns : spec.nodes) {
    Node n;
    n.kind = ns.kind;
    n.name = ns.name;
    n.line = ns.line;
    n.params = ns.params;
    n.volume = ns.volume;
    n.curves = ns.curves;
    const std::size_t nc = ns.connections.size();
    auto want = [&](std::size_t lo, std::size_t hi) {
      if (nc < lo || nc > hi)
        d.err(ns.line, std::string(to_string(ns.kind)) + " '" + ns.name + "' needs " +
                           (lo == hi ? std::to_string(lo) : "at least " + std::to_string(lo)) +
                           " pipe end(s), found " + std::to_string(nc));
    };
    auto req = [&](const char* k) {
      if (!ns.params.count(k)) {
        d.err(ns.line, std::string(to_string(ns.kind)) + " '" + ns.name + "' needs " + k +
                           "=<series>");
        return false;
      }
      return true;
    };
    switch (ns.kind) {
      case NodeKind::junction: want(2, 1000); break;
      case NodeKind::volume:
        want(1, 1000);
        if (!(ns.volume > 0)) d.err(ns.line, "volume '" + ns.name + "' needs V > 0");
        break;
      case NodeKind::pump:
        want(2, 2);
        check_pump(ns, d);
        break;
      case NodeKind::reservoir:
        want(1, 1);
        if (req("p")) check_series_positive(ns, "p", d);
        if (req("T")) check_series_positive(ns, "T", d);
        break;
      case NodeKind::massflow:
        want(1, 1);
        req("mdot");
        if (req("T")) check_series_positive(ns, "T", d);
        break;
      case NodeKind::outflow:
        want(1, 1);
        if (req("p")) check_series_positive(ns, "p", d);
        if (req("T")) check_series_positive(ns, "T", d);  // backflow state (ruling on #87, item 9)
        break;
      case NodeKind::wall: want(1, 1); break;
    }
    const std::size_t ni = net.nodes.size();
    for (std::size_t slot = 0; slot < nc; ++slot) {
      const ConnectionSpec& cs = ns.connections[slot];
      std::size_t pi = npos;
      for (std::size_t k = 0; k < spec.pipes.size(); ++k)
        if (spec.pipes[k].name == cs.pipe) pi = k;
      if (pi == npos) {
        std::string known;
        for (const auto& p : spec.pipes) known += (known.empty() ? "" : ", ") + p.name;
        d.err(cs.line, ns.name + ": unknown pipe '" + cs.pipe + "' (declared pipes: " +
                           (known.empty() ? "none" : known) + ")");
        continue;
      }
      const std::size_t side = cs.end == End::start ? 0 : 1;
      if (end_conn[pi][side] != npos) {
        const Connection& other = net.connections[end_conn[pi][side]];
        d.err(cs.line, "pipe '" + cs.pipe + "' end '" + to_string(cs.end) +
                           "' is already connected to node '" + net.nodes[other.node].name +
                           "' (a pipe end attaches to exactly one node)");
        continue;
      }
      Connection c;
      c.node = ni;
      c.slot = n.connections.size();
      c.pipe = pi;
      c.end = cs.end;
      c.outward_sign = cs.end == End::end ? +1 : -1;
      c.k_in = cs.k_in;
      c.k_out = cs.k_out;
      if (!cs.valve.empty()) {
        for (std::size_t v = 0; v < spec.valves.size(); ++v)
          if (spec.valves[v].name == cs.valve) c.valve = v;
        if (c.valve == npos) {
          d.err(cs.line, "unknown valve '" + cs.valve + "' in connection to pipe '" + cs.pipe + "'");
          continue;
        }
      }
      if (pipe_ok[pi]) {
        const auto& cl = net.pipes[pi].centerline;
        const geom::Sample q = cs.end == End::start ? cl.sample(0.0, geom::Side::right)
                                                    : cl.sample(cl.length(), geom::Side::left);
        c.position = q.x;
        c.elevation = gn > 0 ? q.elevation(spec.gravity) : q.elevation();
        c.axis_from_node = cs.end == End::start ? q.t : geom::Vec3{-q.t[0], -q.t[1], -q.t[2]};
      }
      end_conn[pi][side] = net.connections.size();
      n.connections.push_back(net.connections.size());
      net.connections.push_back(c);
    }
    net.nodes.push_back(std::move(n));
  }

  // --- every pipe end connected exactly once; node-level geometry -----------------------------
  for (std::size_t i = 0; i < spec.pipes.size(); ++i)
    for (std::size_t side = 0; side < 2; ++side)
      if (end_conn[i][side] == npos)
        d.err(spec.pipes[i].line, "pipe '" + spec.pipes[i].name + "' end '" +
                                      (side == 0 ? "start" : "end") +
                                      "' is not connected to any node (use a wall for a closed end)");
  for (std::size_t i = 0; i < spec.pipes.size(); ++i) {
    net.pipes[i].conn_start = end_conn[i][0];
    net.pipes[i].conn_end = end_conn[i][1];
  }
  for (std::size_t ni = 0; ni < net.nodes.size(); ++ni) {
    Node& n = net.nodes[ni];
    if (n.connections.empty()) continue;
    const NodeSpec& ns = spec.nodes[ni];
    bool geo = true;
    for (std::size_t c : n.connections) geo = geo && pipe_ok[net.connections[c].pipe];
    if (!geo) continue;
    const Connection& c0 = net.connections[n.connections[0]];
    real zsum = 0;
    for (std::size_t k = 0; k < n.connections.size(); ++k) {
      Connection& c = net.connections[n.connections[k]];
      zsum += c.elevation;
      const std::size_t sc = n.connections[k];
      const auto& cs = ns.connections[std::min(k, ns.connections.size() - 1)];
      (void)sc;
      c.angle_deg = cs.angle_deg ? *cs.angle_deg : (k == 0 ? 0.0 : angle_deg(c.axis_from_node, c0.axis_from_node));
    }
    n.z = ns.z ? *ns.z : zsum / static_cast<real>(n.connections.size());
    // Gap between the ends of a junction without volume: reported, not rejected (D16). A
    // junction with V= is a volume node and may sit at an offset, like volumes and pumps.
    if (n.kind == NodeKind::junction && !(ns.volume > 0)) {
      for (std::size_t a = 0; a < n.connections.size(); ++a)
        for (std::size_t b = a + 1; b < n.connections.size(); ++b) {
          const auto& ca = net.connections[n.connections[a]];
          const auto& cb = net.connections[n.connections[b]];
          const geom::Vec3 dv{ca.position[0] - cb.position[0], ca.position[1] - cb.position[1],
                              ca.position[2] - cb.position[2]};
          const real dist = geom::norm(dv);
          if (dist > 1e-6)
            net.warnings.push_back(spec.source + ":" + std::to_string(ns.line) + ": junction '" +
                                   n.name + "': pipe ends " + net.pipes[ca.pipe].name + ":" +
                                   to_string(ca.end) + " and " + net.pipes[cb.pipe].name + ":" +
                                   to_string(cb.end) + " are " + fmt(dist) + " m apart");
        }
    }
  }

  // --- connectivity ------------------------------------------------------------------------
  if (!spec.allow_disconnected && !spec.pipes.empty() && !spec.nodes.empty()) {
    const std::size_t np = net.pipes.size(), nn = net.nodes.size();
    std::vector<std::size_t> comp(np + nn, npos);
    std::size_t ncomp = 0;
    std::vector<std::vector<std::size_t>> adj(np + nn);
    for (const auto& c : net.connections) {
      adj[c.pipe].push_back(np + c.node);
      adj[np + c.node].push_back(c.pipe);
    }
    std::vector<std::string> desc;
    for (std::size_t s = 0; s < np + nn; ++s) {
      if (comp[s] != npos) continue;
      std::vector<std::size_t> stack{s};
      comp[s] = ncomp;
      std::string members;
      while (!stack.empty()) {
        const std::size_t v = stack.back();
        stack.pop_back();
        members += (members.empty() ? "" : ", ") +
                   (v < np ? net.pipes[v].name : net.nodes[v - np].name);
        for (std::size_t w : adj[v])
          if (comp[w] == npos) comp[w] = ncomp, stack.push_back(w);
      }
      desc.push_back("{" + members + "}");
      ++ncomp;
    }
    if (ncomp > 1) {
      std::string m = "the network is not connected, " + std::to_string(ncomp) + " parts: ";
      for (std::size_t k = 0; k < desc.size(); ++k) m += (k ? ", " : "") + desc[k];
      m += " (add 'allow_disconnected' if intended)";
      d.err(0, m);
    }
  }

  if (d.any()) throw NetworkError(d.take());

  // --- numbering ---------------------------------------------------------------------------
  std::size_t next = 0;
  for (auto& p : net.pipes) {
    p.first_element = next;
    next += p.num_elements();
  }
  net.total_elements = next;
  for (auto& c : net.connections) {
    const Pipe& p = net.pipes[c.pipe];
    c.element = p.first_element + (c.end == End::start ? 0 : p.num_elements() - 1);
  }
  return net;
}


Network build_network(const NetworkSpec& spec, const BuildOptions& opt) {
  if (opt.degree <= 0) return build_network(spec);
  if (opt.degree > 32)
    throw NetworkError(std::vector<Diagnostic>{{spec.source, 0, "network degree must be an integer in [1, 32]"}});
  NetworkSpec s = spec;
  std::vector<std::string> notes;
  for (auto& p : s.pipes)
    if (p.degree != opt.degree) {
      notes.push_back(spec.source + ":" + std::to_string(p.line) + ": pipe '" + p.name + "': degree " +
                      std::to_string(p.degree) + " ignored, network degree " + std::to_string(opt.degree) +
                      " (run input)");
      p.degree = opt.degree;
    }
  Network n = build_network(s);
  n.degree = opt.degree;
  n.notes.insert(n.notes.end(), notes.begin(), notes.end());
  return n;
}

}  // namespace stdg::net
