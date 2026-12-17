// Pointwise flux, non-conservative terms and their Jacobians (WP L1-A, issue #38).

#include <cmath>
#include <initializer_list>
#include <limits>

#include "euler_test_util.hpp"

using namespace stdg;
using namespace stdg::euler;
using stdg::euler::test::fd_jacobian;
using stdg::euler::test::nonlinear_test_eos;
using stdg::euler::test::rel_diff;

namespace {

struct pstate {
  real rho, u, p, A;
};

template <class E>
void check_jacobians(const E& eos, std::initializer_list<pstate> states) {
  for (const auto& s : states) {
    const auto q = to_conservative(eos, s.rho, s.u, s.p, s.A);
    const mat3 J = flux_jacobian(eos, q, s.A);
    const mat3 Jfd = fd_jacobian([&](const vec3<real>& x) { return flux(eos, x, s.A); }, q);
    STDG_CHECK(rel_diff(J, Jfd) < 1e-6);
    const real dA = 0.3, dphi = -9.81 * 0.7;
    const mat3 B = nonconservative_jacobian(eos, q, s.A, dA, dphi);
    const mat3 Bfd =
        fd_jacobian([&](const vec3<real>& x) { return nonconservative(eos, x, s.A, dA, dphi); }, q);
    STDG_CHECK(rel_diff(B, Bfd) < 1e-6);
    // Eigenvalues of df/dq (fixed A) are u - c, u, u + c: check det(J - lambda I) = 0.
    const real c = std::sqrt(to_primitive(eos, q, s.A).c2);
    for (real lam : {s.u - c, s.u, s.u + c}) {
      mat3 M = J;
      for (std::size_t i = 0; i < 3; ++i) M[i][i] -= lam;
      const real det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) -
                       M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
                       M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
      const real scale = (std::abs(s.u) + c) * (std::abs(s.u) + c) * (std::abs(s.u) + c);
      STDG_CHECK(std::abs(det) < 1e-10 * scale);
    }
  }
}

}  // namespace

STDG_TEST(flux_values) {
  const ideal_gas g{1.4};
  const real rho = 1.2, u = 3.0, p = 2.0, A = 0.5;
  const auto q = to_conservative(g, rho, u, p, A);
  const auto f = flux(g, q, A);
  const real E = p / (0.4 * rho) + 0.5 * u * u;
  STDG_CHECK_CLOSE(f[0], A * rho * u, 1e-14);
  STDG_CHECK_CLOSE(f[1], A * (rho * u * u + p), 1e-13);
  STDG_CHECK_CLOSE(f[2], A * u * (rho * E + p), 1e-13);
  const auto w = to_primitive(g, q, A);
  STDG_CHECK_CLOSE(w.rho, rho, 1e-15);
  STDG_CHECK_CLOSE(w.u, u, 1e-15);
  STDG_CHECK_CLOSE(w.p, p, 1e-14);
  // Non-conservative term: (0, -p dA + A rho dphi, A rho u dphi).
  const auto b = nonconservative(g, q, A, 0.2, -3.0);
  STDG_CHECK_CLOSE(b[0], 0.0, 0.0);
  STDG_CHECK_CLOSE(b[1], -p * 0.2 + A * rho * -3.0, 1e-13);
  STDG_CHECK_CLOSE(b[2], A * rho * u * -3.0, 1e-13);
  STDG_CHECK(admissible(g, q, A));
  STDG_CHECK(!admissible(g, {-1.0, 0.0, 1.0}, A));
  STDG_CHECK(!admissible(g, {1.0, 0.0, -1.0}, A));
}

STDG_TEST(flux_and_nonconservative_jacobians) {
  check_jacobians(ideal_gas{1.4}, {{1.0, 0.3, 1.0, 1.0}, {0.125, -2.0, 0.1, 0.3}, {5.0, 400.0, 2e5, 2.0}});
  check_jacobians(stiffened_gas{4.4, 6e8, 0}, {{1000.0, 2.0, 1e5, 0.01}, {960.0, -15.0, 1.5e7, 0.2}});
  check_jacobians(nonlinear_test_eos{}, {{1.0, 0.5, 1.0, 0.7}, {2.0, -1.0, 3.0, 1.5}});
}

STDG_TEST(invalid_states_are_reported) {
  const ideal_gas g{1.4};
  const stiffened_gas w{4.4, 6e8, 0};
  const geometry G{1.0, 0.0};
  const vec3<real> ok = to_conservative(g, 1.0, 0.5, 1.0, 1.0);
  const vec3<real> bad[] = {{-1.0, 0.0, 2.5},  // negative density
                            {0.0, 0.0, 2.5},   // vacuum
                            {1.0, 0.0, -2.5},  // negative internal energy
                            {1.0, 3.0, 2.5}};  // kinetic > total energy
  for (const auto& q : bad) {
    STDG_CHECK(!to_primitive(g, q, 1.0).valid());
    STDG_CHECK(!admissible(g, q, 1.0));
    const auto D = fluctuations(g, ok, q, G, G);
    STDG_CHECK(D.status == eos_status::invalid);
    STDG_CHECK(D.dm[0] == 0 && D.dm[1] == 0 && D.dm[2] == 0 && D.dp[0] == 0);
    STDG_CHECK(fluctuation_jacobian(g, q, ok, G, G).status == eos_status::invalid);
  }
  STDG_CHECK(!to_primitive(g, ok, 0.0).valid());  // zero area
  // Stiffened gas: p + p_inf <= 0 (c^2 <= 0) is invalid (the EOS status); the sign of p is not.
  STDG_CHECK(w.pressure(1000.0, 0.0).status == eos_status::invalid);
  STDG_CHECK(!admissible(w, to_conservative(w, 1000.0, 0.0, -7e8, 1.0), 1.0));  // p + p_inf < 0
  STDG_CHECK(admissible(w, to_conservative(w, 1000.0, 0.0, 1e5, 1.0), 1.0));
}

STDG_TEST(stiffened_gas_negative_pressure_is_admissible) {  // D19, D62, issue #169
  const stiffened_gas w{4.4, 6e8, 0};
  const real A = 0.5;
  for (real p : {-1e8, -1e5, 0.0}) {
    const real rho = 1000.0, u = 2.0;
    const auto q = to_conservative(w, rho, u, p, A);
    const auto pr = to_primitive(w, q, A);
    STDG_CHECK(pr.valid());
    STDG_CHECK(pr.status == eos_status::in_table);
    STDG_CHECK(admissible(w, q, A));
    STDG_CHECK_CLOSE(pr.rho, rho, 1e-14);
    STDG_CHECK_CLOSE(pr.u, u, 1e-14);
    STDG_CHECK(std::abs(pr.p - p) <= 1e-9 * (std::abs(p) + w.p_inf));
    STDG_CHECK(pr.c2 > 0);
    // Round trip primitive -> conservative -> primitive.
    const auto q2 = to_conservative(w, pr.rho, pr.u, pr.p, A);
    for (std::size_t i = 0; i < 3; ++i) STDG_CHECK(std::abs(q2[i] - q[i]) <= 1e-12 * std::abs(q[i]) + 1e-9);
    // The kernels run on the state.
    const auto f = flux(w, q, A);
    STDG_CHECK_CLOSE(f[1], A * (rho * u * u + pr.p), 1e-9);
    const vec3<real> m = magnitude(w, q, A);
    STDG_CHECK(m[0] > 0 && m[2] > 0);
  }
}

STDG_TEST(invalid_state_returns_status_without_throwing) {
  const stiffened_gas w{4.4, 6e8, 0};
  const ideal_gas g{1.4};
  bool threw = false;
  try {
    // p + p_inf < 0: outside the EOS domain, with negative p.
    const auto q = to_conservative(w, 1000.0, 0.0, -7e8, 1.0);
    const auto pr = to_primitive(w, q, 1.0);
    STDG_CHECK(pr.status == eos_status::invalid);
    STDG_CHECK(!pr.valid());
    STDG_CHECK(!admissible(w, q, 1.0));
    // Ideal gas at e < 0 and non-finite input.
    STDG_CHECK(to_primitive(g, vec3<real>{1.0, 0.0, -2.5}, 1.0).status == eos_status::invalid);
    const real nan = std::numeric_limits<real>::quiet_NaN();
    STDG_CHECK(to_primitive(w, vec3<real>{1000.0, nan, 1e6}, 1.0).status == eos_status::invalid);
  } catch (...) {
    threw = true;
  }
  STDG_CHECK(!threw);
}

int main() { return stdg::test::run_all(); }
