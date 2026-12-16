// Tests of the network Schur-complement solver (WP L1-E, #44): exactness vs dense LU for a tree,
// a loop and a periodic pipe, bordered globals, shifts, scaling, Schur size and O(K) cost.

#include <cmath>
#include <cstdio>
#include <vector>

#include "precond_cases.hpp"
#include "stdg/precond/network.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::precond;
using namespace stdg::precond::testing;

namespace {

constexpr index_t m = 3;  // Euler components

NetworkStructure::Pipe pipe(index_t K, index_t N) {
  return {K, m * (N + 1) * (N + 1), m * (N + 1), false};
}

// Tree: inlet boundary node 0 -> pipe 0 -> junction 1 -> pipes 1, 2; pipe 1 -> junction 2 ->
// pipe 3 -> outlet node 3; pipe 2 -> outlet node 4. Junction unknowns: m + 1 (state and a
// 0D-volume pressure), boundary nodes: m.
NetworkStructure tree(index_t K, index_t N, index_t globals = 0) {
  NetworkStructure s;
  s.pipes = {pipe(K, N), pipe(K + 2, N), pipe(K - 1, N), pipe(K, N)};
  s.nodes = {{m}, {m + 1}, {m + 1}, {m}, {m}};
  s.attachments = {{0, PipeEnd::left, 0},  {0, PipeEnd::right, 1}, {1, PipeEnd::left, 1},
                   {2, PipeEnd::left, 1},  {1, PipeEnd::right, 2}, {3, PipeEnd::left, 2},
                   {3, PipeEnd::right, 3}, {2, PipeEnd::right, 4}};
  s.globals = globals;
  return s;
}

// Loop: pipes 0, 1, 2 form a ring through junctions 0, 1, 2; pipe 3 branches off junction 1 to
// the boundary node 3.
NetworkStructure loop(index_t K, index_t N) {
  NetworkStructure s;
  s.pipes = {pipe(K, N), pipe(K, N), pipe(K + 1, N), pipe(K, N)};
  s.nodes = {{m}, {m + 1}, {m}, {m}};
  s.attachments = {{0, PipeEnd::right, 0}, {1, PipeEnd::left, 0}, {1, PipeEnd::right, 1},
                   {2, PipeEnd::left, 1},  {2, PipeEnd::right, 2}, {0, PipeEnd::left, 2},
                   {3, PipeEnd::left, 1},  {3, PipeEnd::right, 3}};
  return s;
}

index_t node_unknowns(const NetworkStructure& s) {
  index_t n = 0;
  for (const auto& nd : s.nodes) n += nd.size;
  return n;
}

struct Check {
  real backward = 0, forward = 0;
};

Check check_exact(NetworkMatrix& M, Lcg& g, std::span<const real> shift = {}, int refine = 0) {
  auto A = M.to_dense();
  const std::size_t n = sz(M.size());
  if (!shift.empty())
    for (std::size_t i = 0; i < n; ++i) A[i * n + i] += shift[i];
  const auto v = random_vector(n, g);
  const auto xd = dense_solve(A, v);
  NetworkSolver S(M, {refine});
  STDG_CHECK(S.factorize(shift));
  auto x = v;
  S.solve_in_place(x);
  Check c;
  c.backward = backward_error(A, x, v);
  for (std::size_t i = 0; i < n; ++i) c.forward = std::max(c.forward, std::abs(x[i] - xd[i]));
  c.forward /= norm_inf(xd);
  return c;
}

}  // namespace

STDG_TEST(tree_network_exact) {
  Lcg g;
  const auto s = tree(6, 2);
  NetworkMatrix M(s);
  fill_network(M, g);
  const auto c = check_exact(M, g);
  NetworkSolver S(M);
  STDG_CHECK(S.factorize());
  std::printf("  tree: n = %td, Schur size %td (node unknowns %td), backward error %.2e, "
              "forward diff vs dense LU %.2e\n",
              M.size(), S.schur_size(), node_unknowns(s), c.backward, c.forward);
  STDG_CHECK(S.schur_size() == node_unknowns(s));
  STDG_CHECK(c.backward <= 4 * 0x1p-52);
  STDG_CHECK(c.forward <= 1e-12);
}

STDG_TEST(loop_network_exact) {
  Lcg g{777};
  const auto s = loop(5, 2);
  NetworkMatrix M(s);
  fill_network(M, g);
  const auto c = check_exact(M, g);
  NetworkSolver S(M);
  STDG_CHECK(S.factorize());
  std::printf("  loop: n = %td, Schur size %td (node unknowns %td), backward error %.2e, "
              "forward diff %.2e\n",
              M.size(), S.schur_size(), node_unknowns(s), c.backward, c.forward);
  STDG_CHECK(S.schur_size() == node_unknowns(s));
  STDG_CHECK(c.backward <= 4 * 0x1p-52);
  STDG_CHECK(c.forward <= 1e-12);
}

// Single periodic pipe: cyclic correction = Schur complement on the last element (size b).
STDG_TEST(periodic_pipe_exact) {
  Lcg g{99};
  for (const index_t K : {2, 3, 10}) {
    NetworkStructure s;
    s.pipes = {{K, 12, 6, true}};
    NetworkMatrix M(s);
    fill_network(M, g);
    const auto c = check_exact(M, g);
    NetworkSolver S(M);
    STDG_CHECK(S.factorize());
    std::printf("  periodic K = %td: Schur size %td, backward error %.2e\n", K, S.schur_size(),
                c.backward);
    STDG_CHECK(S.schur_size() == 12);
    STDG_CHECK(c.backward <= 4 * 0x1p-52);
  }
}

// Tree that also contains a periodic pipe and the bordered globals (6 delayed-neutron groups +
// power, D9): Schur size = node unknowns + globals + b.
STDG_TEST(bordered_globals_exact) {
  Lcg g{4242};
  auto s = tree(5, 1, 7);
  s.pipes.push_back({4, 12, 6, true});
  NetworkMatrix M(s);
  fill_network(M, g);
  const auto c = check_exact(M, g);
  NetworkSolver S(M);
  STDG_CHECK(S.factorize());
  std::printf("  tree + periodic pipe + 7 globals: Schur size %td, backward error %.2e\n",
              S.schur_size(), c.backward);
  STDG_CHECK(S.schur_size() == node_unknowns(s) + 7 + 12);
  STDG_CHECK(c.backward <= 4 * 0x1p-52);
  STDG_CHECK(c.forward <= 1e-12);
}

STDG_TEST(shift_and_refinement) {
  Lcg g{5};
  NetworkMatrix M(loop(4, 1));
  fill_network(M, g, 0.5, 1.5);  // weak diagonal: block growth
  std::vector<real> shift(sz(M.size()));
  for (auto& x : shift) x = 0.1 * (1.0 + g.next());
  Lcg g0{8}, g1{8};
  const auto c0 = check_exact(M, g0, shift, 0);
  const auto c1 = check_exact(M, g1, shift, 1);
  NetworkSolver S(M);
  STDG_CHECK(S.factorize(shift));
  std::printf("  weak diagonal: growth %.2f, pivot ratio %.1f, Schur pivot ratio %.1f; backward "
              "error %.2e (no refinement), %.2e (1 step)\n",
              S.stats().lines.max_growth, S.stats().lines.max_pivot_ratio,
              S.stats().schur_pivot_ratio, c0.backward, c1.backward);
  STDG_CHECK(c0.backward <= 1e-13);
  STDG_CHECK(c1.backward <= 4 * 0x1p-52);
}

// Ruiz scaling: rows/columns equilibrated; the unscaled solution is recovered as D_c y.
STDG_TEST(ruiz_scaling) {
  Lcg g{31};
  NetworkMatrix M(tree(4, 1));
  fill_network(M, g);
  const std::size_t n = sz(M.size());
  // Badly scaled variables: component k of every element/node multiplied by 10^(3k).
  std::vector<real> row(n), col(n);
  for (std::size_t i = 0; i < n; ++i) {
    col[i] = std::pow(10.0, 3.0 * static_cast<real>(i % 3));
    row[i] = 1.0 / std::pow(10.0, 2.0 * static_cast<real>((i + 1) % 3));
  }
  M.scale(row, col);
  const auto A = M.to_dense();
  const auto v = random_vector(n, g);
  const Scaling sc = equilibrate_ruiz(M, 6);
  std::vector<real> rmax(n), cmax(n);
  M.row_col_max(rmax, cmax);
  real lo = 1e300, hi = 0;
  for (std::size_t i = 0; i < n; ++i) {
    lo = std::min({lo, rmax[i], cmax[i]});
    hi = std::max({hi, rmax[i], cmax[i]});
  }
  std::printf("  after Ruiz: row/col max-norms in [%.3f, %.3f]\n", lo, hi);
  STDG_CHECK(lo > 0.25 && hi <= 2.0);
  NetworkSolver S(M);
  STDG_CHECK(S.factorize());
  auto x = v;
  for (std::size_t i = 0; i < n; ++i) x[i] *= sc.row[i];
  S.solve_in_place(x);
  for (std::size_t i = 0; i < n; ++i) x[i] *= sc.col[i];
  const real be = backward_error(A, x, v);
  std::printf("  backward error of the unscaled system: %.2e\n", be);
  STDG_CHECK(be <= 1e-15);
}

// Cost O(K) per pipe; Schur size independent of K.
STDG_TEST(network_cost_linear_in_K) {
  Lcg g;
  double prev = 0;
  for (const index_t K : {8, 16, 32, 64}) {
    NetworkMatrix M(tree(K, 3, 7));
    fill_network(M, g);
    NetworkSolver S(M);
    STDG_CHECK(S.factorize());
    const double f = S.stats().lines.flops + S.stats().schur_flops;
    std::printf("  K = %2td: n = %6td, Schur %td, line flops %.3e, Schur flops %.3e\n", K,
                M.size(), S.schur_size(), S.stats().lines.flops, S.stats().schur_flops);
    STDG_CHECK(S.schur_size() == 5 * m + 2 + 7);
    if (prev > 0) STDG_CHECK(f / prev < 2.1);
    prev = f;
  }
}

int main() { return stdg::test::run_all(); }
