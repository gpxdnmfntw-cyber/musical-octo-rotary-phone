// Homologous pump curves: tables, Suter mapping and the Chebyshev fit (WP-PUMP, #82).

#include "stdg/pump/homologous.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numbers>
#include <sstream>
#include <stdexcept>

#include "stdg/cheb/runtime.hpp"

namespace stdg::pump {

namespace {

constexpr std::array<Mode, 4> kModes{Mode::N, Mode::D, Mode::T, Mode::R};
constexpr std::array<Form, 2> kForms{Form::A, Form::V};

/// Signs of (a, v) in a mode (zero allowed on the octant boundary).
void mode_signs(Mode m, int& sa, int& sv) {
  switch (m) {
    case Mode::N: sa = 1; sv = 1; return;
    case Mode::D: sa = 1; sv = -1; return;
    case Mode::T: sa = -1; sv = -1; return;
    case Mode::R: sa = -1; sv = 1; return;
  }
}

/// Abscissa range of an octant: x = v/a (A) or a/v (V) has the sign sa*sv.
void x_range(Mode m, real& lo, real& hi) {
  int sa = 0, sv = 0;
  mode_signs(m, sa, sv);
  if (sa * sv > 0) {
    lo = 0;
    hi = 1;
  } else {
    lo = -1;
    hi = 0;
  }
}

real interp(const Octant& o, real x) {
  const auto& xs = o.x;
  if (x <= xs.front()) return o.y.front();
  if (x >= xs.back()) return o.y.back();
  const auto it = std::upper_bound(xs.begin(), xs.end(), x);
  const std::size_t i = static_cast<std::size_t>(it - xs.begin());
  const real t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
  return (1 - t) * o.y[i - 1] + t * o.y[i];
}

bool parse_name(const std::string& n, char& q, Mode& m, Form& f) {
  if (n.size() != 3) return false;
  q = n[0];
  if (q != 'H' && q != 'B') return false;
  if (n[1] == 'A') f = Form::A;
  else if (n[1] == 'V') f = Form::V;
  else return false;
  switch (n[2]) {
    case 'N': m = Mode::N; return true;
    case 'D': m = Mode::D; return true;
    case 'T': m = Mode::T; return true;
    case 'R': m = Mode::R; return true;
    default: return false;
  }
}

}  // namespace

std::string octant_name(char quantity, Mode m, Form f) {
  static constexpr char modes[] = {'N', 'D', 'T', 'R'};
  std::string s;
  s += quantity;
  s += (f == Form::A ? 'A' : 'V');
  s += modes[static_cast<std::size_t>(m)];
  return s;
}

void HomologousTable::validate() const {
  std::string err;
  for (Mode m : kModes)
    for (Form f : kForms) {
      const Octant& o = at(m, f);
      const std::string name = octant_name(quantity, m, f);
      if (o.x.size() < 2) {
        err += name + ": fewer than 2 points\n";
        continue;
      }
      if (o.x.size() != o.y.size()) err += name + ": x and y differ in size\n";
      real lo = 0, hi = 0;
      x_range(m, lo, hi);
      for (std::size_t i = 0; i < o.x.size(); ++i) {
        if (!std::isfinite(o.x[i]) || o.x[i] < lo || o.x[i] > hi)
          err += name + ": abscissa " + std::to_string(o.x[i]) + " outside [" + std::to_string(lo) +
                 ", " + std::to_string(hi) + "]\n";
        if (i > 0 && !(o.x[i] > o.x[i - 1])) err += name + ": abscissae not ascending\n";
        if (i < o.y.size() && !std::isfinite(o.y[i])) err += name + ": non-finite ordinate\n";
      }
    }
  if (!err.empty()) throw contract_violation("homologous table:\n" + err);
}

std::vector<SuterPoint> HomologousTable::points() const {
  std::vector<SuterPoint> p;
  for (Mode m : kModes)
    for (Form f : kForms) {
      int sa = 0, sv = 0;
      mode_signs(m, sa, sv);
      const Octant& o = at(m, f);
      for (std::size_t i = 0; i < o.x.size(); ++i) {
        const real x = o.x[i];
        // A: |a| = 1 on the scaled ray, v = x a; V: |v| = 1, a = x v.
        const real a = f == Form::A ? static_cast<real>(sa) : x * static_cast<real>(sv);
        const real v = f == Form::A ? x * static_cast<real>(sa) : static_cast<real>(sv);
        const real r = std::hypot(a, v);
        SuterPoint q;
        q.c = a / r;
        q.s = v / r;
        q.theta = std::atan2(v, a);
        q.w = o.y[i] / (1 + x * x);
        q.mode = m;
        q.form = f;
        p.push_back(q);
      }
    }
  return p;
}

real HomologousTable::boundary_mismatch() const {
  const auto p = points();
  real worst = 0;
  for (std::size_t i = 0; i < p.size(); ++i)
    for (std::size_t j = i + 1; j < p.size(); ++j)
      if (std::abs(p[i].c - p[j].c) + std::abs(p[i].s - p[j].s) < 1e-14)
        worst = std::max(worst, std::abs(p[i].w - p[j].w));
  return worst;
}

real HomologousTable::w(real c, real s) const {
  // A non-finite (c, s) would select no octant consistently and interp() would read past
  // the end of the abscissae (std::upper_bound returns end() for NaN).
  expects(std::isfinite(c) && std::isfinite(s) && (c != 0 || s != 0),
          "HomologousTable::w: (c, s) must be finite and not both zero");
  Mode m;
  Form f;
  real x;
  if (std::abs(s) <= std::abs(c)) {
    f = Form::A;
    x = s / c;
    m = c > 0 ? (s >= 0 ? Mode::N : Mode::D) : (s > 0 ? Mode::R : Mode::T);
  } else {
    f = Form::V;
    x = c / s;
    m = s > 0 ? (c >= 0 ? Mode::N : Mode::R) : (c > 0 ? Mode::D : Mode::T);
  }
  return interp(at(m, f), x) / (1 + x * x);
}

HomologousData read_homologous_tables(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("read_homologous_tables: cannot open " + path);
  HomologousData d;
  Octant* cur = nullptr;
  std::string line;
  int ln = 0;
  while (std::getline(in, line)) {
    ++ln;
    const auto hash = line.find('#');
    if (hash != std::string::npos) line.erase(hash);
    std::istringstream ss(line);
    std::string w;
    if (!(ss >> w)) continue;
    if (w == "provenance") {
      std::string rest;
      std::getline(ss, rest);
      d.head.provenance += rest;
      d.torque.provenance += rest;
      continue;
    }
    if (w == "octant") {
      std::string name;
      char q = 0;
      Mode m{};
      Form f{};
      if (!(ss >> name) || !parse_name(name, q, m, f))
        throw std::runtime_error(path + ":" + std::to_string(ln) + ": bad octant name");
      cur = q == 'H' ? &d.head.at(m, f) : &d.torque.at(m, f);
      if (!cur->empty())
        throw std::runtime_error(path + ":" + std::to_string(ln) + ": octant " + name + " repeated");
      continue;
    }
    if (cur == nullptr) throw std::runtime_error(path + ":" + std::to_string(ln) + ": data before octant");
    std::istringstream nums(line);
    real x = 0, y = 0;
    std::string extra;
    if (!(nums >> x >> y) || (nums >> extra))
      throw std::runtime_error(path + ":" + std::to_string(ln) + ": expected 'x y'");
    cur->x.push_back(x);
    cur->y.push_back(y);
  }
  d.head.validate();
  d.torque.validate();
  return d;
}

HomologousCurve HomologousCurve::fit(const std::function<real(real, real)>& w, std::size_t M) {
  // D31 section 2: M a multiple of 4, so that theta = pi/4 (the rated point a = v = 1) is one
  // of the sample angles pi j/M and the fitted curve passes through the rated value.
  expects(M >= 4 && M % 4 == 0, "HomologousCurve::fit: M must be a positive multiple of 4");
  std::vector<real> c(M + 1), even(M + 1), odd_s(M + 1);
  cheb::cgl_nodes(M, c);
  for (std::size_t j = 0; j <= M; ++j) {
    // s_j = sin(pi j/M) >= 0, exactly 0 at j = 0, M.
    const real s = (j == 0 || j == M)
                       ? 0.0
                       : std::sin(std::numbers::pi * static_cast<real>(j) / static_cast<real>(M));
    const real wp = w(c[j], s), wm = w(c[j], -s);
    even[j] = 0.5 * (wp + wm);
    odd_s[j] = 0.5 * (wp - wm) * s;  // (1 - c^2) O(c) at c_j
  }
  HomologousCurve h;
  h.e_.assign(M + 1, 0.0);
  cheb::values_to_coeffs(even, h.e_);
  std::vector<real> hk(M + 1);
  cheb::values_to_coeffs(odd_s, hk);
  // o_1 = 2 h_0, o_2 = 2 h_1, o_{k+1} = 2 h_k + o_{k-1}; sine_[n-1] = o_n, n = 1..M-1.
  h.sine_.assign(M - 1, 0.0);
  for (std::size_t n = 1; n <= M - 1; ++n) {
    const std::size_t k = n - 1;
    h.sine_[n - 1] = 2 * hk[k] + (n >= 3 ? h.sine_[n - 3] : 0.0);
  }
  h.finish();
  return h;
}

HomologousCurve HomologousCurve::from_trigonometric(std::vector<real> cosine, std::vector<real> sine) {
  expects(cosine.size() >= 3 && sine.size() + 2 == cosine.size(),
          "HomologousCurve::from_trigonometric: need sine.size() == cosine.size() - 2 >= 1");
  HomologousCurve h;
  h.e_ = std::move(cosine);
  h.sine_ = std::move(sine);
  h.finish();
  return h;
}

void HomologousCurve::finish() {
  const std::size_t n1 = e_.size();
  // O = d/dc F, F = sum_n (o_n/n) T_n.
  std::vector<real> F(n1, 0.0);
  for (std::size_t n = 1; n <= sine_.size(); ++n) F[n] = sine_[n - 1] / static_cast<real>(n);
  o_.assign(n1, 0.0);
  cheb::derivative(F, o_);
  de_.assign(n1, 0.0);
  do_.assign(n1, 0.0);
  cheb::derivative(e_, de_);
  cheb::derivative(o_, do_);
}

real HomologousCurve::w(real c, real s) const { return cheb::eval(e_, c) + s * cheb::eval(o_, c); }

real HomologousCurve::w_theta(real theta) const { return w(std::cos(theta), std::sin(theta)); }

real HomologousCurve::dw_dtheta(real theta) const {
  real w0, wc, ws;
  const real c = std::cos(theta), s = std::sin(theta);
  w_grad(c, s, w0, wc, ws);
  return -s * wc + c * ws;
}

void HomologousCurve::w_grad(real c, real s, real& w0, real& wc, real& ws) const {
  const real O = cheb::eval(o_, c);
  w0 = cheb::eval(e_, c) + s * O;
  wc = cheb::eval(de_, c) + s * cheb::eval(do_, c);
  ws = O;
}

TableFit fit_table(const HomologousTable& t, std::size_t M) {
  t.validate();
  TableFit f;
  f.curve = HomologousCurve::fit([&t](real c, real s) { return t.w(c, s); }, M);
  const auto pts = t.points();
  real s2 = 0;
  for (const auto& p : pts) {
    const real e = std::abs(f.curve.w(p.c, p.s) - p.w);
    f.max_error = std::max(f.max_error, e);
    s2 += e * e;
  }
  f.rms_error = std::sqrt(s2 / static_cast<real>(pts.size()));
  return f;
}

}  // namespace stdg::pump
