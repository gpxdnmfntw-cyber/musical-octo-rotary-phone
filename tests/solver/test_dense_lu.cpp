// Tests for the dense LU with partial pivoting and the block-Jacobi storage.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "stdg/solver/block_jacobi.hpp"
#include "stdg/solver/dense_lu.hpp"
#include "test_util.hpp"

using stdg::index_t;
using stdg::real;
namespace sv = stdg::solver;

namespace {

/// Deterministic pseudo-random numbers in [-1, 1) (64-bit LCG, Knuth MMIX constants).
struct Lcg {
  std::uint64_t s;
  real next() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<real>(s >> 11) * 0x1.0p-52 - 1.0;
  }
};

std::vector<real> random_matrix(index_t n, Lcg& g) {
  std::vector<real> a(static_cast<std::size_t>(n * n));
  for (auto& x : a) x = g.next();
  return a;
}

std::vector<real> matvec(const std::vector<real>& a, index_t n, const std::vector<real>& x) {
  std::vector<real> y(static_cast<std::size_t>(n), 0.0);
  for (index_t i = 0; i < n; ++i)
    for (index_t j = 0; j < n; ++j)
      y[static_cast<std::size_t>(i)] += a[static_cast<std::size_t>(i * n + j)] * x[static_cast<std::size_t>(j)];
  return y;
}

real max_abs_diff(const std::vector<real>& a, const std::vector<real>& b) {
  real m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

}  // namespace

// Random dense systems of the sizes expected for DG element blocks: compare with a
// manufactured solution. Random matrices with entries in [-1,1) have moderate
// condition numbers; the tolerance allows for kappa ~ 1e4.
STDG_TEST(lu_random_systems_manufactured_solution) {
  Lcg g{12345};
  for (index_t n : {1, 2, 3, 7, 16, 45, 100, 250}) {
    auto a = random_matrix(n, g);
    std::vector<real> x(static_cast<std::size_t>(n));
    for (auto& v : x) v = g.next();
    auto b = matvec(a, n, x);
    std::vector<index_t> piv(static_cast<std::size_t>(n));
    auto lu = a;
    STDG_CHECK(sv::lu_factor(lu, n, piv) == 0);
    sv::lu_solve(lu, n, piv, b);
    STDG_CHECK_CLOSE(max_abs_diff(b, x), 0.0, 1e-9);
  }
}

// A matrix with a zero leading entry cannot be factorized without pivoting.
STDG_TEST(lu_requires_pivoting) {
  std::vector<real> a = {0, 1, 2,  //
                         1, 0, 3,  //
                         4, -3, 8};
  const std::vector<real> x = {1, -2, 3};
  auto b = matvec(a, 3, x);
  std::vector<index_t> piv(3);
  STDG_CHECK(sv::lu_factor(a, 3, piv) == 0);
  STDG_CHECK(piv[0] == 2);  // |4| is the largest entry of column 0
  sv::lu_solve(a, 3, piv, b);
  STDG_CHECK_CLOSE(max_abs_diff(b, x), 0.0, 1e-14);
}

// Partial pivoting keeps |l_ij| <= 1: check on a matrix where no-pivot LU would
// produce a huge multiplier.
STDG_TEST(lu_multipliers_bounded) {
  std::vector<real> a = {1e-14, 1, 1, 1};
  std::vector<index_t> piv(2);
  STDG_CHECK(sv::lu_factor(a, 2, piv) == 0);
  STDG_CHECK(std::abs(a[2]) <= 1.0);
  std::vector<real> b = {1.0, 2.0};  // exact solution ~ (1, 1)
  sv::lu_solve(a, 2, piv, b);
  STDG_CHECK_CLOSE(b[0], 1.0, 1e-13);
  STDG_CHECK_CLOSE(b[1], 1.0, 1e-13);
}

STDG_TEST(lu_detects_singular) {
  std::vector<real> a = {1, 2, 3,  //
                         2, 4, 6,  //
                         1, 0, 1};
  std::vector<index_t> piv(3);
  STDG_CHECK(sv::lu_factor(a, 3, piv) == 3);  // rank 2: zero pivot at step 2
  std::vector<real> z(4, 0.0);
  std::vector<index_t> pz(2);
  STDG_CHECK(sv::lu_factor(z, 2, pz) == 1);
}

STDG_TEST(lu_size_contract) {
  std::vector<real> a(5);
  std::vector<index_t> piv(2);
  bool threw = false;
  try {
    (void)sv::lu_factor(a, 2, piv);
  } catch (const stdg::contract_violation&) {
    threw = true;
  }
  STDG_CHECK(threw);
}

// Block-Jacobi with unequal block sizes: P^{-1} (P x) == x, offsets/sizes.
STDG_TEST(block_jacobi_variable_sizes) {
  Lcg g{777};
  sv::BlockJacobi P(std::vector<index_t>{3, 1, 5, 2});
  STDG_CHECK(P.num_blocks() == 4);
  STDG_CHECK(P.size() == 11);
  STDG_CHECK(P.offset(2) == 4);
  STDG_CHECK(P.block_size(2) == 5);
  P.set_zero();
  for (index_t e = 0; e < P.num_blocks(); ++e) {
    auto B = P.block(e);
    const index_t b = P.block_size(e);
    for (auto& v : B) v = g.next();
    for (index_t i = 0; i < b; ++i) B[static_cast<std::size_t>(i * b + i)] += 4.0;  // diag. dominant
  }
  std::vector<real> x(11), y(11);
  for (auto& v : x) v = g.next();
  P.apply(x, y);
  STDG_CHECK(P.factorize());
  STDG_CHECK(P.factorized());
  P.solve_in_place(y);
  STDG_CHECK_CLOSE(max_abs_diff(x, y), 0.0, 1e-14);
}

STDG_TEST(block_jacobi_reports_singular_block) {
  sv::BlockJacobi P(3, 2);
  P.set_zero();
  for (index_t e = 0; e < 3; ++e) {
    auto B = P.block(e);
    B[0] = 1.0;
    B[3] = (e == 1) ? 0.0 : 1.0;  // block 1 singular
  }
  STDG_CHECK(!P.factorize());
  STDG_CHECK(P.failed_block() == 1);
  STDG_CHECK(!P.factorized());
}

// --- conditioning safeguards (issue #28, item 3) ---

STDG_TEST(checked_factor_flags_nan_in_upper_triangle) {
  // NaN in the strictly upper triangle with an otherwise diagonal matrix: no
  // pivot ever sees it (all multipliers are zero), so lu_factor reports success.
  const index_t n = 3;
  std::vector<real> a = {1, std::numeric_limits<real>::quiet_NaN(), 0, 0, 2, 0, 0, 0, 3};
  std::vector<index_t> piv(3);
  auto a2 = a;
  STDG_CHECK(sv::lu_factor(a2, n, piv) == 0);  // the gap this safeguard closes
  const auto rep = sv::lu_factor_checked(a, n, piv);
  STDG_CHECK(rep.info == 0);
  STDG_CHECK(!rep.finite);
  STDG_CHECK(!rep.ok());
  STDG_CHECK(std::isinf(rep.pivot_ratio()) || !rep.finite);
}

STDG_TEST(checked_factor_pivot_ratio_and_norm) {
  const index_t n = 3;
  std::vector<real> a = {4, 0, 0, 0, 2, 0, 0, 0, 1e-300};
  std::vector<index_t> piv(3);
  const auto rep = sv::lu_factor_checked(a, n, piv);
  STDG_CHECK(rep.info == 0 && rep.finite);  // lu_factor accepts a 1e-300 pivot
  STDG_CHECK_CLOSE(rep.norm1, 4.0, 0.0);
  STDG_CHECK_CLOSE(rep.pivot_max, 4.0, 0.0);
  STDG_CHECK(rep.pivot_min == 1e-300);
  STDG_CHECK(rep.pivot_ratio() > 1e15);
  std::vector<real> id = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const auto r2 = sv::lu_factor_checked(id, n, piv);
  STDG_CHECK_CLOSE(r2.pivot_ratio(), 1.0, 0.0);
  std::vector<real> sing = {1, 2, 2, 4};
  std::vector<index_t> p2(2);
  STDG_CHECK(std::isinf(sv::lu_factor_checked(sing, 2, p2).pivot_ratio()));
}

STDG_TEST(transpose_solve_and_condition_estimate) {
  Lcg g{7};
  for (const index_t n : {1, 2, 5, 20, 60}) {
    auto a = random_matrix(n, g);
    for (index_t i = 0; i < n; ++i) a[static_cast<std::size_t>(i * n + i)] += 2.0;
    // A^T x = b via the transposed factors.
    std::vector<real> at(a.size());
    for (index_t i = 0; i < n; ++i)
      for (index_t j = 0; j < n; ++j) at[static_cast<std::size_t>(j * n + i)] = a[static_cast<std::size_t>(i * n + j)];
    std::vector<real> x(static_cast<std::size_t>(n));
    for (auto& v : x) v = g.next();
    auto b = matvec(at, n, x);
    auto lu = a;
    std::vector<index_t> piv(static_cast<std::size_t>(n));
    const auto rep = sv::lu_factor_checked(lu, n, piv);
    STDG_CHECK(rep.ok());
    sv::lu_solve_transpose(lu, n, piv, b);
    STDG_CHECK(max_abs_diff(b, x) < 1e-9);
    // Exact ||A^{-1}||_1 by explicit inversion; the estimate is a lower bound
    // that must be close.
    real inv_norm = 0;
    for (index_t j = 0; j < n; ++j) {
      std::vector<real> e(static_cast<std::size_t>(n), 0.0);
      e[static_cast<std::size_t>(j)] = 1;
      sv::lu_solve(lu, n, piv, e);
      real s = 0;
      for (const real v : e) s += std::abs(v);
      inv_norm = std::max(inv_norm, s);
    }
    const real exact = 1.0 / (rep.norm1 * inv_norm);
    const real est = sv::lu_rcond_estimate(lu, n, piv, rep.norm1);
    std::printf("    n=%ld rcond exact %.4e estimate %.4e\n", static_cast<long>(n), exact, est);
    STDG_CHECK(est >= exact * (1 - 1e-12));  // ||A^-1|| estimate is a lower bound
    STDG_CHECK(est <= 10.0 * exact);
  }
}

STDG_TEST(condition_estimate_hilbert) {
  // Hilbert matrix: cond_1(H_8) = 3.387e10 (known), the estimate must find it
  // to within a small factor.
  const index_t n = 8;
  std::vector<real> h(static_cast<std::size_t>(n * n));
  for (index_t i = 0; i < n; ++i)
    for (index_t j = 0; j < n; ++j) h[static_cast<std::size_t>(i * n + j)] = 1.0 / static_cast<real>(i + j + 1);
  std::vector<index_t> piv(static_cast<std::size_t>(n));
  const auto rep = sv::lu_factor_checked(h, n, piv);
  const real cond = 1.0 / sv::lu_rcond_estimate(h, n, piv, rep.norm1);
  std::printf("    cond_1(H_8) estimate %.4e (reference 3.387e10)\n", cond);
  STDG_CHECK(cond > 3.387e10 / 3 && cond < 3.387e10 * 1.01);
  // Singular factors give rcond = 0.
  std::vector<real> z = {0, 0, 0, 0};
  std::vector<index_t> p2(2);
  const auto rz = sv::lu_factor_checked(z, 2, p2);
  STDG_CHECK(sv::lu_rcond_estimate(z, 2, p2, rz.norm1) == 0.0);
}

STDG_TEST(block_jacobi_conditioning_reports) {
  const real nan_v = std::numeric_limits<real>::quiet_NaN();
  sv::BlockJacobi P(std::vector<index_t>{2, 2, 2, 2});
  P.set_zero();
  auto set = [&](index_t e, real a, real b, real c, real d) {
    auto B = P.block(e);
    B[0] = a; B[1] = b; B[2] = c; B[3] = d;
  };
  set(0, 2, 0, 0, 3);          // healthy
  set(1, 1, 0, 0, 1e-300);     // tiny pivot: passes lu_factor, rejected by the ratio test
  set(2, 1, nan_v, 0, 1);      // NaN in the strictly upper triangle
  set(3, 1, 1, 1, 1);          // exactly singular
  sv::BlockLuOptions ratio;     // opt-in ratio test (default is report-only, D16)
  ratio.max_pivot_ratio = 1e15;
  STDG_CHECK(!P.factorize(ratio));
  STDG_CHECK(P.failed_block() == 1);
  const auto rep = P.reports();
  STDG_CHECK(rep.size() == 4);
  STDG_CHECK(rep[0].health == sv::BlockHealth::ok);
  STDG_CHECK(rep[1].health == sv::BlockHealth::ill_conditioned);
  STDG_CHECK(rep[2].health == sv::BlockHealth::nonfinite);
  STDG_CHECK(rep[3].health == sv::BlockHealth::singular);
  STDG_CHECK_CLOSE(rep[0].pivot_ratio, 1.5, 1e-14);
  // The default (report-only, D16) accepts the tiny pivot (block 1).
  sv::BlockLuOptions off;
  off.max_pivot_ratio = 0;
  set(0, 2, 0, 0, 3); set(1, 1, 0, 0, 1e-300); set(2, 1, 0, 0, 1); set(3, 2, 1, 1, 2);
  STDG_CHECK(P.factorize(off));
  // ... but the solve then overflows, which solve_checked reports.
  std::vector<real> v(8, 1e10);
  STDG_CHECK(!P.solve_checked(v));
  // rcond diagnostics and rcond-based rejection.
  sv::BlockLuOptions est;
  est.estimate_condition = true;
  est.min_rcond = 1e-3;
  set(0, 2, 0, 0, 3); set(1, 1, 0, 0, 1e-2); set(2, 1, 0, 0, 1); set(3, 2, 1, 1, 2);
  STDG_CHECK(P.factorize(est));  // all rcond >= 1e-2
  STDG_CHECK_CLOSE(P.min_rcond(), 1e-2, 1e-12);
  est.min_rcond = 0.5;  // rejects everything but the well conditioned block 0 (rcond 2/3)
  set(0, 2, 0, 0, 3); set(1, 1, 0, 0, 1e-2); set(2, 1, 0, 0, 1); set(3, 2, 1, 1, 2);
  STDG_CHECK(!P.factorize(est));
  STDG_CHECK(P.failed_block() == 1);
  STDG_CHECK_CLOSE(P.reports()[0].rcond, 2.0 / 3.0, 1e-12);
  STDG_CHECK(P.reports()[1].health == sv::BlockHealth::ill_conditioned);
}

int main() { return stdg::test::run_all(); }
