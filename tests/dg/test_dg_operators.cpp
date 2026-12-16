// Element-level operators of the space-time DG slab (WP L0-D): exact products on the padded
// grid, L2 projection, traces and integrals.

#include <array>
#include <cmath>
#include <random>
#include <utility>

#include "stdg/cheb/cheb.hpp"
#include "stdg/dg/operators.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::dg;

namespace {

std::mt19937 rng(12345);
real rnd() { return std::uniform_real_distribution<real>(-1, 1)(rng); }

// Padded evaluation + DCT of size 2N reproduces the exact Chebyshev product (issue #29).
template <std::size_t N>
void padded_product() {
  constexpr std::size_t M = 2 * N;
  cheb::coeffs<N> u{};
  for (auto& c : u) c = rnd();
  const auto& V = padded_vandermonde<N, M>();
  auto v = cheb::matvec(V, u);
  for (auto& x : v) x = x * x;
  const auto pad = cheb::matvec(cheb::values_to_coeffs_matrix<M>(), v);
  const auto ex = cheb::product(u, u);
  for (std::size_t k = 0; k <= M; ++k) STDG_CHECK_CLOSE(pad[k], ex[k], 1e-14);
}

// Pi_N: identity on P_N; int (g - Pi_N g) T_k = 0 for k <= N; int Pi_N g = int g.
template <std::size_t N>
void projection() {
  constexpr std::size_t M = 2 * N;
  const auto& P = l2_projection_matrix<M, N>();
  std::array<real, M + 1> g{};
  for (auto& c : g) c = rnd();
  const auto pg = cheb::matvec(P, g);
  for (std::size_t k = 0; k <= N; ++k) {
    std::array<real, N + 1> e{};
    e[k] = 1;
    const auto a = cheb::integral(cheb::product(g, e));
    const auto b = cheb::integral(cheb::product(pg, e));
    STDG_CHECK_CLOSE(a, b, 1e-14);
  }
  std::array<real, M + 1> p{};
  for (std::size_t k = 0; k <= N; ++k) p[k] = g[k];
  const auto pp = cheb::matvec(P, p);
  for (std::size_t k = 0; k <= N; ++k) STDG_CHECK_CLOSE(pp[k], p[k], 1e-15);
}

template <std::size_t N>
void traces() {
  element_coeffs<N> U{};
  for (auto& c : U) c = rnd();
  auto eval2 = [&](real xi, real tau) {
    real s = 0;
    for (std::size_t b = 0; b <= N; ++b)
      for (std::size_t a = 0; a <= N; ++a)
        s += U[b * (N + 1) + a] * std::cos(static_cast<real>(a) * std::acos(xi)) *
             std::cos(static_cast<real>(b) * std::acos(tau));
    return s;
  };
  const auto tp = xi_trace<N>(U, +1);
  const auto tm = xi_trace<N>(U, -1);
  const auto te = tau_end_trace<N>(U);
  for (real z : {-1.0, -0.3, 0.7, 1.0}) {
    STDG_CHECK_CLOSE(cheb::eval(tp, z), eval2(1.0, z), 1e-13);
    STDG_CHECK_CLOSE(cheb::eval(tm, z), eval2(-1.0, z), 1e-13);
    STDG_CHECK_CLOSE(cheb::eval(te, z), eval2(z, 1.0), 1e-13);
  }
  // Integral against a 1D integral of the tau-integrated series.
  real ref = 0;
  constexpr auto w = cheb::integral_weights<N + 1>();
  for (std::size_t b = 0; b <= N; ++b)
    for (std::size_t a = 0; a <= N; ++a) ref += w[a] * w[b] * U[b * (N + 1) + a];
  STDG_CHECK_CLOSE(element_integral<N>(U), ref, 1e-14);
}

template <std::size_t... Ns>
void all(std::index_sequence<Ns...>) {
  (padded_product<Ns + 1>(), ...);
  (projection<Ns + 1>(), ...);
  (traces<Ns + 1>(), ...);
}

}  // namespace

STDG_TEST(dg_operators_N1_to_8) { all(std::make_index_sequence<8>{}); }

int main() { return stdg::test::run_all(); }
