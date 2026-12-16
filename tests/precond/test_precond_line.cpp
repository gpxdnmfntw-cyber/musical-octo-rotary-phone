// Tests of the low-rank block-tridiagonal line factorization (WP L1-E, #44).

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#include "precond_cases.hpp"
#include "stdg/precond/block_line.hpp"
#include "stdg/precond/low_rank.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::precond;
using namespace stdg::precond::testing;

namespace {

std::vector<real> line_dense(const BlockLine& L) {
  const std::size_t n = sz(L.size());
  std::vector<real> A(n * n), e(n, 0.0), y(n);
  for (std::size_t j = 0; j < n; ++j) {
    e[j] = 1.0;
    std::fill(y.begin(), y.end(), 0.0);
    L.apply_add(e, y);
    e[j] = 0.0;
    for (std::size_t i = 0; i < n; ++i) A[i * n + j] = y[i];
  }
  return A;
}

}  // namespace

STDG_TEST(compress_recovers_rank) {
  Lcg g;
  const index_t rows = 27, cols = 27, r = 9;
  LowRank M(rows, cols, r);
  fill_random(M.left(), g, 1.0);
  fill_random(M.right(), g, 1.0);
  std::vector<real> D(sz(rows * cols), 0.0);
  M.add_to_dense(D, cols);
  const LowRank C = compress(D, rows, cols, 1e-12);
  STDG_CHECK(C.rank() == r);
  std::vector<real> E(D.size(), 0.0);
  C.add_to_dense(E, cols);
  real err = 0;
  for (std::size_t i = 0; i < D.size(); ++i) err = std::max(err, std::abs(E[i] - D[i]));
  STDG_CHECK(err <= 1e-13 * norm_inf(D) * cols);
}

// m = 3 (Euler), N = 2: b = 27, face rank r = m(N+1) = 9.
STDG_TEST(line_matches_dense_lu) {
  Lcg g;
  for (const real coupling : {0.5, 1.0, 2.0}) {
    BlockLine L(12, 27, 9);
    fill_pipe(L, g, 2.0, coupling);
    const auto A = line_dense(L);
    const auto v = random_vector(sz(L.size()), g);
    const auto xd = dense_solve(A, v);
    auto x = v;
    STDG_CHECK(L.factorize());
    L.solve_in_place(x);
    const real be = backward_error(A, x, v);
    real dif = 0;
    for (std::size_t i = 0; i < x.size(); ++i) dif = std::max(dif, std::abs(x[i] - xd[i]));
    std::printf("  coupling %.1f: backward error %.2e, |x - x_dense| / |x| = %.2e, growth %.2f\n",
                coupling, be, dif / norm_inf(xd), L.stats().max_growth);
    STDG_CHECK(be <= 1e-15);
    STDG_CHECK(dif <= 1e-11 * norm_inf(xd));
  }
}

STDG_TEST(line_with_shift) {
  Lcg g;
  BlockLine L(8, 12, 4);
  fill_pipe(L, g);
  std::vector<real> shift(sz(L.size()));
  for (auto& s : shift) s = 1.0 + g.next();
  auto A = line_dense(L);
  const std::size_t n = shift.size();
  for (std::size_t i = 0; i < n; ++i) A[i * n + i] += shift[i];
  const auto v = random_vector(n, g);
  auto x = v;
  STDG_CHECK(L.factorize(shift));
  L.solve_in_place(x);
  STDG_CHECK(backward_error(A, x, v) <= 1e-15);
}

// Low-rank couplings vs the same couplings stored densely (as rank-b factors M = M * I):
// identical solution. Flops relative to K element LUs: (2/3 b^3 + 4 b^2 r + 4 b r^2) / (2/3 b^3)
// = 1 + 6 r/b + 6 (r/b)^2 (T1 Rem. 5.5 quotes the leading part 1 + 6 r/b); a dense Schur update
// costs 1 + 3 + 3 = 7 (the rank-b emulation here does one extra product, 13).
STDG_TEST(low_rank_cost_model) {
  Lcg g;
  const index_t K = 16, b = 48, r = 12;  // m = 3, N = 3
  BlockLine Lr(K, b, r);
  fill_pipe(Lr, g);
  BlockLine Ld(K, b, -1);
  for (index_t i = 0; i < K; ++i) {
    std::copy_n(Lr.diag(i).data(), b * b, Ld.diag(i).data());
    for (int side = 0; side < 2; ++side) {
      const LowRank& C = side == 0 ? Lr.lower(i) : Lr.upper(i);
      LowRank& D = side == 0 ? Ld.lower(i) : Ld.upper(i);
      if (D.rank() == 0) continue;
      std::fill(D.left().begin(), D.left().end(), 0.0);
      std::vector<real> full(sz(b * b), 0.0);
      C.add_to_dense(full, b);
      std::copy(full.begin(), full.end(), D.left().begin());  // M = full * I
      std::fill(D.right().begin(), D.right().end(), 0.0);
      for (index_t k = 0; k < b; ++k) D.right()[sz(k * b + k)] = 1.0;
    }
  }
  STDG_CHECK(Lr.factorize());
  STDG_CHECK(Ld.factorize());
  const auto v = random_vector(sz(Lr.size()), g);
  auto x1 = v, x2 = v;
  Lr.solve_in_place(x1);
  Ld.solve_in_place(x2);
  real dif = 0;
  for (std::size_t i = 0; i < x1.size(); ++i) dif = std::max(dif, std::abs(x1[i] - x2[i]));
  STDG_CHECK(dif <= 1e-12 * norm_inf(x1));
  const double bj = static_cast<double>(K) * 2.0 / 3.0 * b * b * b;
  const double ratio_lr = Lr.stats().flops / bj, ratio_d = Ld.stats().flops / bj;
  const double q = r / static_cast<double>(b);
  const double model = 1.0 + 6.0 * q + 6.0 * q * q;
  std::printf("  flops / block-Jacobi: low-rank %.3f (model 1+6r/b+6(r/b)^2 = %.3f), "
              "rank-b emulation %.2f\n", ratio_lr, model, ratio_d);
  // K-1 couplings for K elements: the ratio is slightly below the per-element model.
  STDG_CHECK(ratio_lr <= model && ratio_lr > model - 0.15);
  STDG_CHECK(ratio_d > 6.0);
}

// Cost O(K) per pipe: model flops exactly linear in K, wall time roughly linear.
STDG_TEST(cost_linear_in_K) {
  Lcg g;
  const index_t b = 48, r = 12;
  double prev = 0.0;
  for (const index_t K : {16, 32, 64, 128}) {
    BlockLine L(K, b, r);
    fill_pipe(L, g);
    const auto t0 = std::chrono::steady_clock::now();
    STDG_CHECK(L.factorize());
    const auto t1 = std::chrono::steady_clock::now();
    auto v = random_vector(sz(L.size()), g);
    L.solve_in_place(v);
    const auto t2 = std::chrono::steady_clock::now();
    const double f = L.stats().flops;
    std::printf("  K = %3td: factor %.3e flops, %.2f ms (%.1f us/element); solve %.1f us/element\n",
                K, f, std::chrono::duration<double, std::milli>(t1 - t0).count(),
                std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(K),
                std::chrono::duration<double, std::micro>(t2 - t1).count() / static_cast<double>(K));
    if (prev > 0) STDG_CHECK(std::abs(f / prev - 2.0) < 0.05);
    prev = f;
  }
}

STDG_TEST(periodic_line_requires_border) {
  BlockLine L(6, 4, 2, true);
  bool threw = false;
  try {
    (void)L.factorize();
  } catch (const contract_violation&) {
    threw = true;
  }
  STDG_CHECK(threw);
  Lcg g;
  fill_pipe(L, g);
  STDG_CHECK(L.factorize({}, 5));  // the leading K-1 elements are a plain line
}

int main() { return stdg::test::run_all(); }
