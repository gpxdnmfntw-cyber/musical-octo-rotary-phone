// Tests for the dense LU with partial pivoting and the block-Jacobi storage.

#include <cmath>
#include <cstdint>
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

int main() { return stdg::test::run_all(); }
