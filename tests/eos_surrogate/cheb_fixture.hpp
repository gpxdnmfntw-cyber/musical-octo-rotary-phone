#pragma once
// A small candidate-(A)-style surrogate used to show that the suite can fail: a tensor Chebyshev
// patch of s(rho,e) in (a,e) = (ln rho, e), built with stdg::cheb (CGL nodes, DCT-I, exact
// coefficient derivatives), the clamped-Taylor extension of order 2 of T3 D10.1, and the status
// flag. It is NOT the L2-B runtime EOS; it exists so that every check of the suite has a model
// that passes and models with a known defect that must fail (negative controls):
//   * degree N too small          -> accuracy checks vs the claimed header fail
//   * concavity defect            -> the certificate finds non-concave cells
//   * glued patches of different degree / offset in s -> interface jump checks fail
//   * status liar                 -> status checks fail
// The data are plain Chebyshev coefficients (D15); no other basis appears.

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "if97_reference.hpp"
#include "stdg/cheb/runtime.hpp"

namespace stdg::eos::verify {

struct PatchSpec {
  double a0 = 0, a1 = 1;  ///< range of ln rho
  double e0 = 0, e1 = 1;  ///< range of e [J/kg]
  std::size_t N = 12;     ///< degree in each direction
  std::string phase = "liquid";
  double s_offset = 0.0;           ///< defect: constant added to s [J/(kg K)]
  double concavity_defect = 0.0;   ///< defect: adds factor x min(-s_ee) to s_ee through T_2(y)
  bool flag_nonphysical = true;    ///< false: a naive model that does not set invalid for T_e <= 0 or c^2 <= 0
};

class ChebPatch {
public:
  ChebPatch(const PatchSpec& spec, ClaimedErrors claims, Domain dom)
      : sp_(spec), claims_(std::move(claims)), dom_(std::move(dom)) {
    build();
  }

  [[nodiscard]] std::string name() const { return "ChebPatch(N=" + std::to_string(sp_.N) + ")"; }
  [[nodiscard]] ClaimedErrors claimed() const { return claims_; }
  void set_claimed(const ClaimedErrors& c) { claims_ = c; }
  [[nodiscard]] Domain domain() const { return dom_; }
  [[nodiscard]] const PatchSpec& spec() const { return sp_; }

  /// Inverse e(rho,p) on the patch rectangle: scan 400 intervals of e for sign changes of p - p*,
  /// bisection. `lowest_only` is a defect model: it ignores the guess and returns the lowest root
  /// (violates the basin rule when the guess lies in the warm basin).
  [[nodiscard]] InverseResult inverse_e(double rho, double p, double e_guess) const {
    const std::size_t n = 400;
    std::vector<double> es(n + 1), f(n + 1), g(n + 1);
    std::vector<bool> ok(n + 1);
    for (std::size_t i = 0; i <= n; ++i) {
      es[i] = sp_.e0 + (sp_.e1 - sp_.e0) * static_cast<double>(i) / static_cast<double>(n);
      const EosPoint o = evaluate(rho, es[i]);
      ok[i] = o.status == Status::in_table;
      f[i] = o.p - p;
      g[i] = o.p_e;
    }
    std::vector<int> basin(n + 1, 0);
    for (std::size_t i = 1; i <= n; ++i) basin[i] = basin[i - 1] + ((ok[i] && ok[i - 1] && ((g[i] < 0) != (g[i - 1] < 0))) ? 1 : 0);
    int gb = -1;
    if (std::isfinite(e_guess) && !lowest_only)
      for (std::size_t i = 1; i <= n; ++i)
        if (es[i - 1] <= e_guess && e_guess <= es[i]) gb = basin[i];
    for (std::size_t i = 1; i <= n; ++i) {
      if (!ok[i] || !ok[i - 1]) continue;
      if ((f[i - 1] < 0) == (f[i] < 0) && f[i] != 0.0) continue;
      if (gb >= 0 && basin[i] != gb) continue;
      double a = es[i - 1], b = es[i], fa = f[i - 1];
      for (int it = 0; it < 90; ++it) {
        const double m = 0.5 * (a + b);
        const double fm = evaluate(rho, m).p - p;
        if ((fa < 0) == (fm < 0)) { a = m; fa = fm; } else b = m;
      }
      return InverseResult{Status::in_table, 0.5 * (a + b)};
    }
    return InverseResult{};
  }
  bool lowest_only = false;

  [[nodiscard]] EosPoint evaluate(double rho, double e) const {
    EosPoint o;
    o.status = Status::invalid;
    o.rho = rho;
    o.e = e;
    if (!std::isfinite(rho) || !std::isfinite(e) || !(rho > 0.0)) return o;
    const double a = std::log(rho);
    const double x = (a - 0.5 * (sp_.a0 + sp_.a1)) / (0.5 * (sp_.a1 - sp_.a0));
    const double y = (e - 0.5 * (sp_.e0 + sp_.e1)) / (0.5 * (sp_.e1 - sp_.e0));
    const double xc = std::clamp(x, -1.0, 1.0), yc = std::clamp(y, -1.0, 1.0);
    const double dx = x - xc, dy = y - yc;
    const bool cx = dx != 0.0, cy = dy != 0.0;
    if (std::abs(dx) > 3.0 || std::abs(dy) > 3.0) return o;
    // F[i][j] = d^i_x d^j_y S at (x', y'), x' = xc if clamped else x
    const double xs = cx ? xc : x, ys = cy ? yc : y;
    std::array<std::array<double, 4>, 4> F{};
    for (std::size_t i = 0; i < 4; ++i)
      for (std::size_t j = 0; j < 4; ++j) F[i][j] = eval2(d_[i][j], xs, ys);
    // jets in (x,y) of the extended function, orders (al, be) with al, be <= 3, al + be <= 3
    constexpr int r = 2;  // order of the extension (D10.1)
    std::array<std::array<double, 4>, 4> Sxy{};
    for (int al = 0; al <= 3; ++al)
      for (int be = 0; al + be <= 3; ++be) {
        double sum = 0.0;
        const int i0 = cx ? al : 0, i1 = cx ? r : 0;
        const int j0 = cy ? be : 0, j1 = cy ? r : 0;
        for (int i = i0; i <= i1; ++i)
          for (int j = j0; j <= j1; ++j) {
            const int ii = cx ? i : al, jj = cy ? j : be;
            if (ii > 3 || jj > 3) continue;
            const double fx = cx ? std::pow(dx, i - al) / fact(i - al) : 1.0;
            const double fy = cy ? std::pow(dy, j - be) / fact(j - be) : 1.0;
            sum += F[static_cast<unsigned>(ii)][static_cast<unsigned>(jj)] * fx * fy;
          }
        Sxy[static_cast<unsigned>(al)][static_cast<unsigned>(be)] = sum;
      }
    // (x,y) -> (a,e): divide by half-widths
    const double ha = 0.5 * (sp_.a1 - sp_.a0), he = 0.5 * (sp_.e1 - sp_.e0);
    double A[4][4] = {};
    for (int al = 0; al <= 3; ++al)
      for (int be = 0; al + be <= 3; ++be)
        A[al][be] = Sxy[static_cast<unsigned>(al)][static_cast<unsigned>(be)] / (std::pow(ha, al) * std::pow(he, be));
    // a = ln rho: d_rho = (1/rho) d_a ; d_rho^2 = rho^-2 (d_a^2 - d_a); d_rho^3 = rho^-3 (d_a^3 - 3 d_a^2 + 2 d_a)
    SJet& j = o.sj;
    j.order = 3;
    for (int be = 0; be <= 3; ++be) {
      j(0, be) = A[0][be];
      if (be <= 2) j(1, be) = A[1][be] / rho;
      if (be <= 1) j(2, be) = (A[2][be] - A[1][be]) / (rho * rho);
      if (be == 0) j(3, 0) = (A[3][0] - 3.0 * A[2][0] + 2.0 * A[1][0]) / (rho * rho * rho);
    }
    EosPoint q = point_from_sjet(rho, e, j, sp_.flag_nonphysical);
    if (q.status != Status::in_table) return o;
    o = q;
    o.status = (cx || cy) ? Status::extended : Status::in_table;
    return o;
  }

private:
  static double fact(int n) { return n <= 1 ? 1.0 : n * fact(n - 1); }

  [[nodiscard]] double eval2(const std::vector<double>& c, double x, double y) const {
    const std::size_t n = sp_.N + 1;
    std::vector<double> col(n);
    for (std::size_t i = 0; i < n; ++i)
      col[i] = stdg::cheb::eval(std::span<const double>(c.data() + i * n, n), y);
    return stdg::cheb::eval(std::span<const double>(col.data(), n), x);
  }

  void build() {
    const std::size_t N = sp_.N, n = N + 1;
    std::vector<double> nodes(n);
    stdg::cheb::cgl_nodes(N, nodes);
    const If97Reference ref(sp_.phase);
    std::vector<double> v(n * n);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        const double a = 0.5 * (sp_.a0 + sp_.a1) + 0.5 * (sp_.a1 - sp_.a0) * nodes[i];
        const double e = 0.5 * (sp_.e0 + sp_.e1) + 0.5 * (sp_.e1 - sp_.e0) * nodes[j];
        const EosPoint o = ref.evaluate(std::exp(a), e);
        v[i * n + j] = o.s + sp_.s_offset;
      }
    std::vector<double> c(n * n), tmp(n), out(n);
    for (std::size_t i = 0; i < n; ++i) {  // along y (second index)
      std::copy(v.begin() + static_cast<std::ptrdiff_t>(i * n), v.begin() + static_cast<std::ptrdiff_t>((i + 1) * n), tmp.begin());
      stdg::cheb::values_to_coeffs(tmp, out);
      std::copy(out.begin(), out.end(), c.begin() + static_cast<std::ptrdiff_t>(i * n));
    }
    for (std::size_t j = 0; j < n; ++j) {  // along x (first index)
      for (std::size_t i = 0; i < n; ++i) tmp[i] = c[i * n + j];
      stdg::cheb::values_to_coeffs(tmp, out);
      for (std::size_t i = 0; i < n; ++i) c[i * n + j] = out[i];
    }
    if (sp_.concavity_defect != 0.0) {
      // smallest -s_ee of the clean fit on a coarse grid of the patch, then add f x that through T_2(y)
      d_[0][0] = c;
      derive_all(c);
      double amin = 1e300;
      const double he = 0.5 * (sp_.e1 - sp_.e0);
      for (int i = -4; i <= 4; ++i)
        for (int j = -4; j <= 4; ++j) amin = std::min(amin, -eval2(d_[0][2], i / 4.0, j / 4.0) / (he * he));
      c[0 * n + 2] += sp_.concavity_defect * amin * he * he / 4.0;
    }
    d_[0][0] = c;
    derive_all(c);
  }

  void derive_all(const std::vector<double>& c) {
    const std::size_t n = sp_.N + 1;
    d_[0][0] = c;
    std::vector<double> tmp(n), out(n);
    for (std::size_t j = 1; j < 4; ++j) {  // y derivatives of the base
      d_[0][j] = d_[0][j - 1];
      for (std::size_t i = 0; i < n; ++i) {
        std::copy(d_[0][j - 1].begin() + static_cast<std::ptrdiff_t>(i * n), d_[0][j - 1].begin() + static_cast<std::ptrdiff_t>((i + 1) * n), tmp.begin());
        stdg::cheb::derivative(tmp, out);
        std::copy(out.begin(), out.end(), d_[0][j].begin() + static_cast<std::ptrdiff_t>(i * n));
      }
    }
    for (std::size_t i = 1; i < 4; ++i)
      for (std::size_t j = 0; j < 4; ++j) {
        d_[i][j] = d_[i - 1][j];
        for (std::size_t k = 0; k < n; ++k) {
          for (std::size_t m = 0; m < n; ++m) tmp[m] = d_[i - 1][j][m * n + k];
          stdg::cheb::derivative(tmp, out);
          for (std::size_t m = 0; m < n; ++m) d_[i][j][m * n + k] = out[m];
        }
      }
  }

  PatchSpec sp_;
  ClaimedErrors claims_;
  Domain dom_;
  std::array<std::array<std::vector<double>, 4>, 4> d_{};
};

static_assert(EosSurrogate<ChebPatch>);

/// Two patches glued at a = a_split (defect model for the interface checks).
template <EosSurrogate L>
class Glued {
public:
  Glued(L left, L right, double a_split) : l_(std::move(left)), r_(std::move(right)), a_(a_split) {}
  [[nodiscard]] std::string name() const { return "Glued[" + l_.name() + "|" + r_.name() + "]"; }
  [[nodiscard]] ClaimedErrors claimed() const { return l_.claimed(); }
  [[nodiscard]] Domain domain() const { return l_.domain(); }
  [[nodiscard]] EosPoint evaluate(double rho, double e) const {
    return std::log(rho) < a_ ? l_.evaluate(rho, e) : r_.evaluate(rho, e);
  }
  [[nodiscard]] std::vector<InterfacePoint> interfaces() const {
    std::vector<InterfacePoint> out;
    const double rho = std::exp(a_);
    const auto& sp = l_.spec();
    for (int k = 1; k <= 7; ++k) {
      InterfacePoint ip;
      ip.rho = rho;
      ip.e = sp.e0 + (sp.e1 - sp.e0) * k / 8.0;
      ip.phi_rho = 1.0 / rho;
      ip.phi_e = 0.0;
      ip.label = "glue";
      ip.kind = InterfaceKind::patch_edge;
      out.push_back(ip);
    }
    return out;
  }

private:
  L l_, r_;
  double a_;
};


/// Two overlapping patches blended in ln rho over [a_lo, a_hi] by a smoothstep weight (T3 P9.2):
/// s_b = w s_left + (1 - w) s_right, w = 1 - smoothstep(u), u = (a - a_lo)/(a_hi - a_lo). `order` 5 gives a C^2
/// weight (quintic), 7 a C^3 weight (septic, T3 consequence (i) of P9.3). The blend edges are the lateral
/// blend interfaces (the weight changes across the band).
class Blended {
public:
  Blended(ChebPatch left, ChebPatch right, double a_lo, double a_hi, int order)
      : l_(std::move(left)), r_(std::move(right)), a_lo_(a_lo), a_hi_(a_hi), order_(order) {}
  [[nodiscard]] std::string name() const { return "Blended[order " + std::to_string(order_) + "]"; }
  [[nodiscard]] ClaimedErrors claimed() const { return l_.claimed(); }
  [[nodiscard]] Domain domain() const { return l_.domain(); }
  [[nodiscard]] EosPoint evaluate(double rho, double e) const {
    const double a = std::log(rho);
    if (a <= a_lo_) return l_.evaluate(rho, e);
    if (a >= a_hi_) return r_.evaluate(rho, e);
    const EosPoint pl = l_.evaluate(rho, e), pr = r_.evaluate(rho, e);
    if (pl.status == Status::invalid || pr.status == Status::invalid) return EosPoint{};
    const double L = a_hi_ - a_lo_, u = (a - a_lo_) / L;
    // w(u) = smoothstep, omega = 1 - w; derivatives in a
    double w[4];
    if (order_ == 5) {
      w[0] = u * u * u * (10 - 15 * u + 6 * u * u);
      w[1] = 30 * u * u - 60 * u * u * u + 30 * u * u * u * u;
      w[2] = 60 * u - 180 * u * u + 120 * u * u * u;
      w[3] = 60 - 360 * u + 360 * u * u;
    } else {
      const double u2 = u * u, u3 = u2 * u, u4 = u3 * u, u5 = u4 * u, u6 = u5 * u, u7 = u6 * u;
      w[0] = 35 * u4 - 84 * u5 + 70 * u6 - 20 * u7;
      w[1] = 140 * u3 - 420 * u4 + 420 * u5 - 140 * u6;
      w[2] = 420 * u2 - 1680 * u3 + 2100 * u4 - 840 * u5;
      w[3] = 840 * u - 5040 * u2 + 8400 * u3 - 4200 * u4;
    }
    double om[4];  // d^k omega / da^k
    om[0] = 1.0 - w[0];
    for (int k = 1; k < 4; ++k) om[k] = -w[k] / std::pow(L, k);
    // to rho: d_rho = d_a / rho; d_rho^2 = (d_a^2 - d_a)/rho^2; d_rho^3 = (d_a^3 - 3 d_a^2 + 2 d_a)/rho^3
    double omr[4];
    omr[0] = om[0];
    omr[1] = om[1] / rho;
    omr[2] = (om[2] - om[1]) / (rho * rho);
    omr[3] = (om[3] - 3.0 * om[2] + 2.0 * om[1]) / (rho * rho * rho);
    SJet j;
    j.order = 3;
    for (int i = 0; i <= 3; ++i)
      for (int k = 0; i + k <= 3; ++k) {
        double sum = 0.0;
        static const double binom[4][4] = {{1, 0, 0, 0}, {1, 1, 0, 0}, {1, 2, 1, 0}, {1, 3, 3, 1}};
        for (int m = 0; m <= i; ++m) {
          const double jl = pl.sj(i - m, k), jr = pr.sj(i - m, k);
          sum += binom[i][m] * (m == 0 ? om[0] * jl + (1.0 - om[0]) * jr : omr[m] * (jl - jr));
        }
        j(i, k) = sum;
      }
    EosPoint o = point_from_sjet(rho, e, j);
    if (o.status == Status::in_table && (pl.status != Status::in_table || pr.status != Status::in_table)) o.status = Status::extended;
    return o;
  }
  [[nodiscard]] std::vector<InterfacePoint> interfaces() const {
    std::vector<InterfacePoint> out;
    const auto& sp = l_.spec();
    for (double a : {a_lo_, a_hi_})
      for (int k = 1; k <= 7; ++k) {
        InterfacePoint ip;
        ip.rho = std::exp(a);
        ip.e = sp.e0 + (sp.e1 - sp.e0) * k / 8.0;
        ip.phi_rho = 1.0 / ip.rho;
        ip.phi_e = 0.0;
        ip.kind = InterfaceKind::blend_lateral;
        ip.label = "blend edge";
        out.push_back(ip);
      }
    return out;
  }

private:
  ChebPatch l_, r_;
  double a_lo_, a_hi_;
  int order_;
};
static_assert(EosSurrogate<Blended>);
static_assert(HasInterfaces<Blended>);

/// Reports in_table for every finite state (defect model for the status checks).
template <EosSurrogate S>
class StatusLiar {
public:
  explicit StatusLiar(S s) : s_(std::move(s)) {}
  [[nodiscard]] std::string name() const { return "StatusLiar[" + s_.name() + "]"; }
  [[nodiscard]] ClaimedErrors claimed() const { return s_.claimed(); }
  [[nodiscard]] Domain domain() const { return s_.domain(); }
  [[nodiscard]] EosPoint evaluate(double rho, double e) const {
    EosPoint o = s_.evaluate(rho, e);
    if (o.status == Status::extended) o.status = Status::in_table;
    if (o.status == Status::invalid && std::isfinite(rho) && std::isfinite(e) && rho > 0.0) o.status = Status::in_table;
    return o;
  }

private:
  S s_;
};

}  // namespace stdg::eos::verify
