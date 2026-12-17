// D17 magnitude of the conservative unknowns (PLAN.md D17, ADR 0017): U = A rho (1, c, c^2),
// pointwise and per element and field; declared operation counts.

#include <cmath>
#include <vector>

#include "euler_test_util.hpp"
#include "stdg/solver/scaling.hpp"

using namespace stdg;
using namespace stdg::euler;

STDG_TEST(pointwise_magnitude) {
  const stiffened_gas water{4.4, 6.0e8, 0.0};
  const real rho = 1000, u = 0.0, p = 1e5, A = 0.25;  // at rest: momentum scale is rho c
  const auto q = to_conservative(water, rho, u, p, A);
  const auto m = magnitude(water, q, A);
  const real c = std::sqrt(water.gamma * (p + water.p_inf) / rho);
  STDG_CHECK_CLOSE(m[0], A * rho, 1e-15 * A * rho);
  STDG_CHECK_CLOSE(m[1], A * rho * c, 1e-14 * A * rho * c);
  STDG_CHECK_CLOSE(m[2], A * rho * c * c, 1e-14 * A * rho * c * c);
  // Inadmissible: zeros (d17_scales then uses 1).
  const auto z = magnitude(water, vec3<real>{-1.0, 0.0, 1.0}, A);
  STDG_CHECK(z[0] == 0 && z[1] == 0 && z[2] == 0);
}

STDG_TEST(element_magnitude_is_max_over_nodes_per_field) {
  constexpr std::size_t N = 3, nc = (N + 1) * (N + 1);
  const ideal_gas air{1.4};
  element_geometry<N> g{};
  g.area[0] = 1.0;  // constant area
  // Constant state plus a linear density variation in xi: rho = 1.2 (1 + 0.1 xi).
  std::vector<real> U(element_size<N>, 0.0), out(element_size<N>, 0.0);
  const real rho = 1.2, p = 1e5, u = 30;
  const auto q = to_conservative(air, rho, u, p, 1.0);
  for (std::size_t c = 0; c < 3; ++c) U[c * nc] = q[c];
  U[1] = 0.1 * rho;  // T_1(xi) coefficient of A rho
  element_magnitude<N>(air, U, g, out);
  // Max over the CGL nodes is at xi = 1 (density largest); compare with the pointwise value.
  const vec3<real> qmax{1.1 * rho, q[1], q[2]};
  const auto m = magnitude(air, qmax, 1.0);
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t i = 0; i < nc; ++i) {
      STDG_CHECK(out[c * nc + i] == out[c * nc]);
    }
  STDG_CHECK_CLOSE(out[0], m[0], 1e-14 * m[0]);
  // momentum/energy maxima are attained at some node; they are at least the node value at xi=1
  STDG_CHECK(out[nc] >= m[1] * (1 - 1e-14));
  STDG_CHECK(out[2 * nc] >= m[2] * (1 - 1e-14));
}

STDG_TEST(operation_counts_are_declared) {
  STDG_CHECK(pointwise_operation_count == 64);
  using K = element_kernel<3>;
  STDG_CHECK(K::operation_count > pointwise_operation_count);
  // gamma_n stays far below 1 for the declared counts.
  STDG_CHECK(solver::rounding_bound(K::operation_count) < 1e-13);
}

int main() { return stdg::test::run_all(); }
