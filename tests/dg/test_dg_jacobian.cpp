// Exact linearization of the slab residual (WP L0-D): tangent vs central differences,
// element blocks and neighbour couplings vs tangent columns, line Jacobian = full Jacobian,
// (cyclic) block-tridiagonal solve.

#include <cmath>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "stdg/dg/dg.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::dg;

namespace {

std::mt19937 rng(2024);
real rnd(real a = 1) { return std::uniform_real_distribution<real>(-a, a)(rng); }

real max_abs(const std::vector<real>& v) {
  real m = 0;
  for (const real x : v) m = std::max(m, std::abs(x));
  return m;
}

template <class Law, std::size_t N>
void check_linearization(SlabOptions o, real dt) {
  constexpr index_t K = 5;
  constexpr std::size_t nb = (N + 1) * (N + 1);
  ScalarSlab<Law, N> s(Law{}, PeriodicMesh{K, 1.0, 0.0}, o);
  s.set_initial_project([](real x) { return 0.5 + 0.25 * std::sin(2 * std::numbers::pi * x); });
  s.set_dt(dt);
  const auto n = static_cast<std::size_t>(s.size());
  std::vector<real> U(n), V(n), Rp(n), Rm(n), J(n);
  s.initial_guess(U);
  for (auto& x : U) x += rnd(0.2);
  for (auto& x : V) x = rnd();

  // (1) tangent vs central difference; error O(h^2) + O(eps/h).
  const real h = 1e-5;
  std::vector<real> Up(U), Um(U);
  for (std::size_t i = 0; i < n; ++i) {
    Up[i] += h * V[i];
    Um[i] -= h * V[i];
  }
  s.residual(Up, Rp);
  s.residual(Um, Rm);
  s.tangent(U, V, J);
  real err = 0;
  for (std::size_t i = 0; i < n; ++i) err = std::max(err, std::abs((Rp[i] - Rm[i]) / (2 * h) - J[i]));
  STDG_CHECK(err <= 1e-7 * std::max(real{1}, max_abs(J)));

  // (2) element blocks and couplings equal the tangent columns; (3) line Jacobian = J.
  BlockTridiagonal T(K, static_cast<index_t>(nb), true);
  s.line_jacobian(SlabState(U, std::vector<index_t>{0, static_cast<index_t>(n)}), 0, T);
  real berr = 0;
  std::vector<real> B(nb * nb), W(n);
  for (index_t e = 0; e < K; ++e) {
    s.element_jacobian(U, e, B);
    for (std::size_t c = 0; c < nb; ++c) {
      std::fill(W.begin(), W.end(), 0.0);
      W[static_cast<std::size_t>(e) * nb + c] = 1;
      s.tangent(U, W, J);
      for (std::size_t r = 0; r < nb; ++r)
        berr = std::max(berr, std::abs(J[static_cast<std::size_t>(e) * nb + r] - B[r * nb + c]));
    }
  }
  STDG_CHECK(berr <= 1e-13);
  std::vector<real> TV(n);
  T.apply(V, TV);
  s.tangent(U, V, J);
  real lerr = 0;
  for (std::size_t i = 0; i < n; ++i) lerr = std::max(lerr, std::abs(TV[i] - J[i]));
  STDG_CHECK(lerr <= 1e-12 * std::max(real{1}, max_abs(J)));

  // (4) factorized line solve inverts it.
  STDG_CHECK(T.factorize());
  T.solve_in_place(TV);
  real serr = 0;
  for (std::size_t i = 0; i < n; ++i) serr = std::max(serr, std::abs(TV[i] - V[i]));
  STDG_CHECK(serr <= 1e-10);
}

template <std::size_t N>
void all_options() {
  using VI = VolumeIntegration;
  using NF = NumericalFlux;
  using FS = FaceSpeed;
  for (VI v : {VI::projection, VI::interpolation})
    for (auto [f, sp] : {std::pair{NF::rusanov, FS::slab_max}, std::pair{NF::rusanov, FS::pointwise},
                         std::pair{NF::godunov, FS::pointwise}})
      for (real dt : {0.05, 1.0}) {
        check_linearization<Burgers, N>({v, f, sp}, dt);
        check_linearization<LinearAdvection, N>({v, f, sp}, dt);
      }
}

void block_tridiagonal_random(bool periodic) {
  constexpr index_t K = 7, b = 5;
  BlockTridiagonal T(K, b, periodic);
  for (index_t i = 0; i < K; ++i) {
    auto D = T.diag(i);
    auto L = T.lower(i);
    auto U = T.upper(i);
    for (std::size_t k = 0; k < static_cast<std::size_t>(b * b); ++k) {
      D[k] = rnd();
      L[k] = rnd(0.3);
      U[k] = rnd(0.3);
    }
    for (std::size_t k = 0; k < static_cast<std::size_t>(b); ++k) D[k * static_cast<std::size_t>(b) + k] += 4;
  }
  std::vector<real> x(static_cast<std::size_t>(K * b)), y(x.size());
  for (auto& v : x) v = rnd();
  T.apply(x, y);
  STDG_CHECK(T.factorize());
  T.solve_in_place(y);
  real e = 0;
  for (std::size_t i = 0; i < x.size(); ++i) e = std::max(e, std::abs(y[i] - x[i]));
  STDG_CHECK(e <= 1e-13);
}

}  // namespace

STDG_TEST(tangent_blocks_line_N1) { all_options<1>(); }
STDG_TEST(tangent_blocks_line_N3) { all_options<3>(); }
STDG_TEST(tangent_blocks_line_N6) { all_options<6>(); }
STDG_TEST(block_tridiagonal_cyclic) { block_tridiagonal_random(true); }
STDG_TEST(block_tridiagonal_open) { block_tridiagonal_random(false); }

int main() { return stdg::test::run_all(); }
