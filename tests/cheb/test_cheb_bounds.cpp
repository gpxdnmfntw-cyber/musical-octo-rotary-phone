// Range certificates and subcell objects of stdg::cheb (WP L1-D).
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "stdg/cheb/bounds.hpp"
#include "stdg/cheb/cheb.hpp"
#include "stdg/cheb/subcell.hpp"
#include "test_util.hpp"

using namespace stdg;
using cheb::Certificate;
using cheb::RangeCertifier;

namespace {

real eval2(const std::vector<real>& c, std::size_t n0, std::size_t n1, real x, real y) {
  std::vector<real> row(n1);
  for (std::size_t k = 0; k < n1; ++k)
    row[k] = cheb::eval(std::span<const real>(c).subspan(k * n0, n0), x);
  return cheb::eval(row, y);
}

real brute_min(const std::vector<real>& c, std::size_t n0, std::size_t n1, int m) {
  real best = 1e300;
  for (int i = 0; i <= m; ++i)
    for (int j = 0; j <= (n1 > 1 ? m : 0); ++j)
      best = std::min(best, eval2(c, n0, n1, -1 + 2.0 * i / m, n1 > 1 ? -1 + 2.0 * j / m : 0.0));
  return best;
}

}  // namespace

STDG_TEST(half_restriction_is_exact) {
  for (std::size_t n : {2u, 4u, 7u, 13u}) {
    const auto L = cheb::half_restriction_matrix(n, false);
    const auto U = cheb::half_restriction_matrix(n, true);
    std::mt19937 gen(7);
    std::uniform_real_distribution<real> d(-1, 1);
    std::vector<real> c(n), cl(n, 0.0), cu(n, 0.0);
    for (auto& v : c) v = d(gen);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        cl[i] += L[i * n + j] * c[j];
        cu[i] += U[i * n + j] * c[j];
      }
    for (real y : {-1.0, -0.3, 0.2, 1.0}) {
      STDG_CHECK_CLOSE(cheb::eval(cl, y), cheb::eval(c, 0.5 * (y - 1)), 1e-13);
      STDG_CHECK_CLOSE(cheb::eval(cu, y), cheb::eval(c, 0.5 * (y + 1)), 1e-13);
    }
  }
}

// The enclosure contains the true minimum and is tight to round-off (1D and 2D, random).
STDG_TEST(min_enclosure_random) {
  std::mt19937 gen(11);
  std::uniform_real_distribution<real> d(-1, 1);
  for (auto [n0, n1] : {std::pair<std::size_t, std::size_t>{4, 1}, {7, 1}, {13, 1}, {4, 4},
                        {6, 6}, {7, 7}, {13, 13}}) {
    RangeCertifier cert(n0, n1);
    long worst_boxes = 0;
    for (int trial = 0; trial < 20; ++trial) {
      std::vector<real> c(n0 * n1);
      for (std::size_t i = 0; i < c.size(); ++i)
        c[i] = d(gen) / (1.0 + static_cast<real>(i % n0) + static_cast<real>(i / n0));
      const real tol = n1 > 1 ? 1e-8 : 0.0;       // 1D: to round-off
      const auto e = cert.min(c, tol);
      const real bm = brute_min(c, n0, n1, n1 > 1 ? 200 : 4000);
      STDG_CHECK(e.resolved);
      STDG_CHECK(e.lo <= e.hi);
      STDG_CHECK(e.lo <= bm + 1e-14);             // lower bound
      STDG_CHECK(e.hi - e.lo <= tol + 1e-10);     // tight (round-off estimate ~ 1e-11)
      const auto M = cert.max(c, tol);
      std::vector<real> neg(c);
      for (auto& v : neg) v = -v;
      STDG_CHECK_CLOSE(M.hi, -cert.min(neg, tol).lo, 1e-15);
      worst_boxes = std::max(worst_boxes, e.boxes);
    }
    std::printf("  extents %zu x %zu, tol %.0e: at most %ld boxes\n", n0, n1, n1 > 1 ? 1e-8 : 0.0,
                worst_boxes);
  }
}

// Certificates: decide positivity of p = q^2 + s for s > 0 (certified) and s < 0 (refuted),
// where the unrefined bound c00 - sum|c| fails.
STDG_TEST(certify_thresholds) {
  constexpr std::size_t N = 4;
  // q = T_1(xi) T_1(tau) + 0.5 T_2(xi) ; p = q^2 has minimum 0 on a curve
  std::array<real, 3> qx1{0, 1, 0}, qx2{0, 0, 0.5};
  std::vector<real> p((N + 1) * (N + 1), 0.0);
  // build q^2 by collocation on the (N+1)^2 CGL grid (exact: degree 4 in xi, 2 in tau)
  const auto& x = cheb::cgl_nodes<N>();
  const auto& W = cheb::values_to_coeffs_matrix<N>();
  std::array<real, (N + 1) * (N + 1)> v{};
  for (std::size_t k = 0; k <= N; ++k)
    for (std::size_t j = 0; j <= N; ++j) {
      const real q = cheb::eval(std::span<const real>(qx1), x[j]) * x[k] +
                     cheb::eval(std::span<const real>(qx2), x[j]);
      v[k * (N + 1) + j] = q * q;
    }
  const auto t = cheb::apply_axis<0, N + 1, N + 1>(W, v);
  const auto c = cheb::apply_axis<1, N + 1, N + 1>(W, t);
  std::copy(c.begin(), c.end(), p.begin());
  RangeCertifier cert(N + 1, N + 1);
  // the cap is exercised below: set it explicitly, do not rely on the default (D25 / ADR 0025)
  cert.max_boxes = 4096;
  STDG_CHECK(RangeCertifier::l1_lower(p) < -0.5);  // the one-pass bound is useless here
  for (real s : {1e-1, 1e-3, 1e-6}) {
    auto ps = p;
    ps[0] += s;
    // margin s along a whole curve: O(1/sqrt(s)) boxes; beyond the cost cap the answer is
    // "undecided" (never a wrong "refuted")
    const auto cs = cert.certify_above(ps, 0.0);
    STDG_CHECK(s >= 1e-3 ? cs == Certificate::certified : cs != Certificate::refuted);
    if (s < 1e-3) {
      // the cap is a resource limit (D25): it decides cost and `undecided`, never a wrong answer
      RangeCertifier big(N + 1, N + 1);
      big.max_boxes = 1L << 22;
      const auto cb = big.certify_above(ps, 0.0);
      std::printf("  margin %.0e on a curve: cap %ld -> %s, cap %ld -> %s\n", s, cert.max_boxes,
                  cs == Certificate::certified ? "certified" : "undecided", big.max_boxes,
                  cb == Certificate::certified ? "certified" : "undecided");
      STDG_CHECK(cb == Certificate::certified);
    }
    ps[0] -= 2 * s;
    STDG_CHECK(cert.certify_above(ps, 0.0) == Certificate::refuted);
    STDG_CHECK(cert.certify_below(ps, 10.0) == Certificate::certified);
  }
  // exactly touching the threshold on a curve: never "certified"
  STDG_CHECK(cert.certify_above(p, 0.0) != Certificate::certified);
  // non-finite data: nothing certified
  auto bad = p;
  bad[3] = std::nan("");
  STDG_CHECK(cert.certify_above(bad, -1e300) != Certificate::certified);
  STDG_CHECK(!cert.min(bad).resolved);
}

template <std::size_t N>
void subcell_objects() {
  constexpr std::size_t n = N + 1;
  const auto& e = cheb::subcell_edges<N>();
  const auto& h = cheb::subcell_sizes<N>();
  const auto& A = cheb::subcell_average_matrix<N>();
  const auto& Ai = cheb::subcell_reconstruction_matrix<N>();
  const auto& E = cheb::subcell_level_matrix<N>();
  const auto& Ei = cheb::subcell_level_inverse<N>();
  const auto& P = cheb::subcell_constant_projection_matrix<N>();
  real hs = 0;
  for (std::size_t a = 0; a < n; ++a) {
    STDG_CHECK(h[a] > 0);
    STDG_CHECK_CLOSE(h[a], e[a + 1] - e[a], 1e-15);
    STDG_CHECK_CLOSE(h[a], h[N - a], 1e-15);  // symmetric grid
    hs += h[a];
  }
  STDG_CHECK_CLOSE(hs, 2.0, 1e-14);
  std::mt19937 gen(3);
  std::uniform_real_distribution<real> d(-1, 1);
  std::array<real, n> c{};
  for (auto& v : c) v = d(gen);
  // averages against the antiderivative of stdg::cheb, mean preserved, round trips
  const auto F = cheb::antiderivative(c);
  const auto w = cheb::matvec(A, c);
  real mean = 0;
  for (std::size_t a = 0; a < n; ++a) {
    STDG_CHECK_CLOSE(w[a], (cheb::eval(F, e[a + 1]) - cheb::eval(F, e[a])) / h[a], 2e-13);
    mean += h[a] * w[a];
  }
  STDG_CHECK_CLOSE(mean, cheb::integral(c), 1e-13);
  const auto back = cheb::matvec(Ai, w);
  const auto lv = cheb::matvec(E, c);
  const auto back2 = cheb::matvec(Ei, lv);
  for (std::size_t j = 0; j < n; ++j) {
    STDG_CHECK_CLOSE(back[j], c[j], 1e-11);
    STDG_CHECK_CLOSE(back2[j], c[j], 1e-11);
    STDG_CHECK_CLOSE(lv[j], cheb::eval(c, e[j + 1]), 1e-13);
  }
  STDG_CHECK_CLOSE(lv[N], cheb::eval(c, 1.0), 1e-13);
  // projection of a subcell-wise constant g: int (P g) T_i = sum_a g_a int_{I_a} T_i
  std::array<real, n> g{};
  for (auto& v : g) v = d(gen);
  const auto pg = cheb::matvec(P, g);
  for (std::size_t i = 0; i < n; ++i) {
    std::array<real, n> ti{};
    ti[i] = 1;
    const auto prod = cheb::product(pg, ti);
    real rhs = 0;
    for (std::size_t a = 0; a < n; ++a) rhs += g[a] * h[a] * A(a, i);
    STDG_CHECK_CLOSE(cheb::integral(prod), rhs, 1e-12);
  }
}

STDG_TEST(subcell_objects_all_degrees) {
  subcell_objects<1>();
  subcell_objects<2>();
  subcell_objects<3>();
  subcell_objects<4>();
  subcell_objects<5>();
  subcell_objects<6>();
  subcell_objects<8>();
}

int main() { return stdg::test::run_all(); }
