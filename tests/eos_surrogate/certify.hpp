#pragma once
// (3) Stability certificates: concavity of s(v,e) via Chebyshev coefficient enclosures.
//
// Stability criterion (T3 P3.3): tilde s(v,e) = s(1/v,e) has a negative definite Hessian H iff
//   A  = -s_ee > 0                                     (c_v > 0; s_ee = -1/(T^2 c_v)), and
//   Dp = det H / rho^2 = (rho^2 s_rr + 2 rho s_r) s_ee - rho^2 s_re^2 > 0   (kappa_T > 0 given A>0)
// where the s_.. are the partials of s(rho,e) from the surrogate's jet (Dp is the determinant
// of the (v,e) Hessian with the factor rho^2 removed: for a polynomial patch in (ln rho, e) Dp is
// again a polynomial, det H itself is not).
//
// Certificate. Each cell of the (a,b) = (ln rho, e/E0) plane is mapped to [-1,1]^2; A and Dp are
// sampled at the (M+1)^2 Chebyshev-Gauss-Lobatto nodes, converted to tensor Chebyshev
// coefficients with stdg::cheb (DCT-I, values_to_coeffs, one axis after the other), and the
// range of the interpolant is enclosed by
//     c00 - R <= q(u,w) <= c00 + R,    R = sum_{(j,k) != (0,0)} |c_jk|      (|T_j T_k| <= 1).
// That enclosure is exact for the interpolant (up to round-off, covered by 8 eps sum|c|). Two cases:
//   exact:     the top coefficient layers vanish to round-off (<= 64 eps sum|c|), i.e. the
//              sampled function is a polynomial of degree < M in each variable (surrogates built
//              from Chebyshev patches with M >= degree of A, Dp): the enclosure encloses the
//              function itself;
//   resolved:  otherwise the interpolation error is added as tail = 2 L_M / (1 - r), with L_M
//              the sum of |c_jk| on the top layer max(j,k) = M and r = min(0.9, L_M / L_{M-1})
//              (geometric extrapolation of the coefficient decay, cf. T3 P6.1/P6.2). This is an
//              a-posteriori estimate, not a proof, and is reported as such.
// Cells whose enclosures straddle zero are bisected (up to max_depth), then reported undecided.

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "checks.hpp"
#include "stdg/cheb/runtime.hpp"

namespace stdg::eos::verify {

struct Enclosure {
  double lo = 0.0, hi = 0.0;
  bool exact = false;
};

/// Enclosure of the tensor Chebyshev interpolant of the (M+1)^2 node values `v` (row-major,
/// index i*(M+1)+j with node i along u, node j along w).
[[nodiscard]] inline Enclosure enclose_tensor(const std::vector<double>& v, std::size_t M) {
  const std::size_t n = M + 1;
  std::vector<double> c(n * n), tmp(n), out(n);
  // along w (fixed i)
  for (std::size_t i = 0; i < n; ++i) {
    std::copy(v.begin() + static_cast<std::ptrdiff_t>(i * n), v.begin() + static_cast<std::ptrdiff_t>((i + 1) * n), tmp.begin());
    stdg::cheb::values_to_coeffs(tmp, out);
    std::copy(out.begin(), out.end(), c.begin() + static_cast<std::ptrdiff_t>(i * n));
  }
  // along u (fixed k)
  for (std::size_t k = 0; k < n; ++k) {
    for (std::size_t i = 0; i < n; ++i) tmp[i] = c[i * n + k];
    stdg::cheb::values_to_coeffs(tmp, out);
    for (std::size_t i = 0; i < n; ++i) c[i * n + k] = out[i];
  }
  double sum = 0.0, layer_top = 0.0, layer_prev = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t k = 0; k < n; ++k) {
      if (i == 0 && k == 0) continue;
      const double a = std::abs(c[i * n + k]);
      sum += a;
      const std::size_t m = std::max(i, k);
      if (m == M) layer_top += a;
      if (m + 1 == M) layer_prev += a;
    }
  const double scale = sum + std::abs(c[0]);
  Enclosure e;
  const double rnd = 8.0 * eps * scale;
  double tail = 0.0;
  e.exact = layer_top + layer_prev <= 64.0 * eps * scale;
  if (!e.exact) {
    const double r = layer_prev > 0.0 ? std::min(0.9, layer_top / layer_prev) : 0.0;
    tail = 2.0 * layer_top / (1.0 - r);
  }
  e.lo = c[0] - sum - rnd - tail;
  e.hi = c[0] + sum + rnd + tail;
  return e;
}

struct CertCfg {
  double a0 = 0, a1 = 1, b0 = 0, b1 = 1;  ///< box in (ln rho, e/E0)
  double E0 = 1.0e6;                      ///< energy scale [J/kg]
  double cell_a = 0.1, cell_b = 0.1;      ///< initial cell sizes
  std::size_t M = 8;                      ///< Chebyshev degree of the cell interpolants
  int max_depth = 4;
  bool require_in_table = true;           ///< nodes with status != in_table make a cell an 'edge' cell
};

struct Cell {
  double a0, a1, b0, b1;
  Enclosure A, D;
  double node_min_A = 0, node_min_D = 0;  ///< smallest sampled value of A, Dp at the interpolation nodes
};

struct CertResult {
  double area_concave = 0, area_nonconcave = 0, area_undecided = 0, area_edge = 0;
  std::size_t cells_concave = 0, cells_nonconcave = 0, cells_undecided = 0, cells_edge = 0;
  std::size_t cells_exact = 0, cells_total = 0;
  std::vector<Cell> nonconcave, undecided, concave;
  double min_A = 1e300, min_D = 1e300;  ///< smallest certified lower bounds over concave cells (margins)
};

/// A and Dp (scaled by positive factors to O(1)) from one evaluation. nullopt: not usable.
template <EosSurrogate S>
[[nodiscard]] std::optional<std::array<double, 2>> hessian_functions(const S& sur, double rho, double e,
                                                                     bool require_in_table, double E0) {
  const EosPoint o = sur.evaluate(rho, e);
  if (require_in_table ? o.status != Status::in_table : false) return std::nullopt;
  if (!std::isfinite(o.T) || !(o.T > 0.0) || !std::isfinite(o.T_e)) return std::nullopt;
  const double r = rho, T = o.T;
  const double sr = o.sj(1, 0), srr = o.sj(2, 0), sre = o.sj(1, 1), see = o.sj(0, 2);
  (void)T;
  // Positive constants only (E0^2 / 1e3 and E0^2 / 1e6) bring A and Dp to O(1); no point-dependent
  // factor is used so that polynomial surrogates give polynomial A and Dp (exact enclosures).
  const double A = -see * E0 * E0 / 1.0e3;
  const double Dp = ((r * r * srr + 2.0 * r * sr) * see - r * r * sre * sre) * E0 * E0 / 1.0e6;
  if (!std::isfinite(A) || !std::isfinite(Dp)) return std::nullopt;
  return std::array<double, 2>{A, Dp};
}

template <EosSurrogate S>
[[nodiscard]] CertResult certify_concavity(const S& sur, const CertCfg& cfg) {
  CertResult res;
  const std::size_t n = cfg.M + 1;
  std::vector<double> nodes(n);
  stdg::cheb::cgl_nodes(cfg.M, nodes);
  struct Item {
    double a0, a1, b0, b1;
    int depth;
  };
  std::vector<Item> work;
  for (double a = cfg.a0; a < cfg.a1 - 1e-12; a += cfg.cell_a)
    for (double b = cfg.b0; b < cfg.b1 - 1e-12; b += cfg.cell_b)
      work.push_back({a, std::min(a + cfg.cell_a, cfg.a1), b, std::min(b + cfg.cell_b, cfg.b1), 0});
  while (!work.empty()) {
    const Item it = work.back();
    work.pop_back();
    ++res.cells_total;
    std::vector<double> vA(n * n), vD(n * n);
    std::size_t bad = 0;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        const double a = 0.5 * (it.a0 + it.a1) + 0.5 * (it.a1 - it.a0) * nodes[i];
        const double b = 0.5 * (it.b0 + it.b1) + 0.5 * (it.b1 - it.b0) * nodes[j];
        const auto f = hessian_functions(sur, std::exp(a), b * cfg.E0, cfg.require_in_table, cfg.E0);
        if (!f) {
          ++bad;
          vA[i * n + j] = vD[i * n + j] = 0.0;
        } else {
          vA[i * n + j] = (*f)[0];
          vD[i * n + j] = (*f)[1];
        }
      }
    const double area = (it.a1 - it.a0) * (it.b1 - it.b0);
    if (bad == n * n) {
      continue;  // outside the table / not evaluable: discarded (not part of the claim)
    }
    if (bad > 0) {
      if (it.depth < cfg.max_depth + 2) {
        const double am = 0.5 * (it.a0 + it.a1), bm = 0.5 * (it.b0 + it.b1);
        work.push_back({it.a0, am, it.b0, bm, it.depth + 1});
        work.push_back({am, it.a1, it.b0, bm, it.depth + 1});
        work.push_back({it.a0, am, bm, it.b1, it.depth + 1});
        work.push_back({am, it.a1, bm, it.b1, it.depth + 1});
      } else {
        res.area_edge += area;
        ++res.cells_edge;
      }
      continue;
    }
    Cell cell{it.a0, it.a1, it.b0, it.b1, enclose_tensor(vA, cfg.M), enclose_tensor(vD, cfg.M), *std::min_element(vA.begin(), vA.end()), *std::min_element(vD.begin(), vD.end())};
    if (cell.A.exact && cell.D.exact) ++res.cells_exact;
    const bool pos = cell.A.lo > 0.0 && cell.D.lo > 0.0;
    const bool neg = cell.A.hi < 0.0 || cell.D.hi < 0.0;
    if (pos) {
      res.area_concave += area;
      ++res.cells_concave;
      res.min_A = std::min(res.min_A, cell.A.lo);
      res.min_D = std::min(res.min_D, cell.D.lo);
      res.concave.push_back(cell);
    } else if (neg) {
      res.area_nonconcave += area;
      ++res.cells_nonconcave;
      res.nonconcave.push_back(cell);
    } else if (it.depth < cfg.max_depth) {
      const double am = 0.5 * (it.a0 + it.a1), bm = 0.5 * (it.b0 + it.b1);
      work.push_back({it.a0, am, it.b0, bm, it.depth + 1});
      work.push_back({am, it.a1, it.b0, bm, it.depth + 1});
      work.push_back({it.a0, am, bm, it.b1, it.depth + 1});
      work.push_back({am, it.a1, bm, it.b1, it.depth + 1});
    } else {
      res.area_undecided += area;
      ++res.cells_undecided;
      res.undecided.push_back(cell);
    }
  }
  return res;
}

}  // namespace stdg::eos::verify
