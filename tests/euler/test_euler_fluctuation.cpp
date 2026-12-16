// Path-conservative fluctuations: identity, exact path integral, well-balancing, low-Mach
// scaling, Jacobians (WP L1-A, issue #38).

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "euler_test_util.hpp"

using namespace stdg;
using namespace stdg::euler;
using stdg::euler::test::fd_jacobian;
using stdg::euler::test::max_abs;
using stdg::euler::test::nonlinear_test_eos;
using stdg::euler::test::rel_diff;
using stdg::euler::test::rng;

namespace {

constexpr dissipation kinds[] = {dissipation::roe, dissipation::roe_lm, dissipation::rusanov};

/// Independent evaluation of N = int_0^1 B(psi) psi' dsigma for the primitive-linear path:
/// CGL interpolation of the integrand on 17 nodes + exact Chebyshev integration (exact for
/// the cubic integrand, independent of Simpson's rule).
template <class E>
vec3<real> path_integral_reference(const E& eos, const vec3<real>& ql, const vec3<real>& qr, const geometry& gl,
                                   const geometry& gr) {
  const auto wl = to_primitive(eos, ql, gl.area), wr = to_primitive(eos, qr, gr.area);
  constexpr std::size_t M = 16;
  const auto& x = cheb::cgl_nodes<M>();
  std::array<std::array<real, M + 1>, 3> v{};
  for (std::size_t k = 0; k <= M; ++k) {
    const real s = 0.5 * (1 + x[k]);
    const real rho = wl.rho + s * (wr.rho - wl.rho), u = wl.u + s * (wr.u - wl.u), p = wl.p + s * (wr.p - wl.p);
    const real A = gl.area + s * (gr.area - gl.area);
    const real dA = gr.area - gl.area, dphi = gr.phi - gl.phi;
    v[0][k] = 0;
    v[1][k] = -p * dA + A * rho * dphi;
    v[2][k] = A * rho * u * dphi;
  }
  vec3<real> r{};
  for (std::size_t c = 0; c < 3; ++c) r[c] = 0.5 * cheb::integral(cheb::values_to_coeffs<M>(v[c]));
  return r;
}

template <class E>
vec3<real> random_state(const E& eos, rng& R, real A, real rho0, real p0, real umax) {
  return to_conservative(eos, rho0 * R(0.5, 1.5), R(-umax, umax), p0 * R(0.5, 1.5), A);
}

}  // namespace

STDG_TEST(fluctuation_sum_identity_and_exact_path_integral) {
  rng R;
  const ideal_gas g{1.4};
  const nonlinear_test_eos t{};
  real worst_id = 0, worst_path = 0;
  for (int it = 0; it < 50; ++it) {
    const geometry gl{R(0.5, 2.0), R(-5.0, 5.0)}, gr{R(0.5, 2.0), R(-5.0, 5.0)};
    for (int which = 0; which < 2; ++which) {
      auto run = [&](const auto& eos) {
        const auto ql = random_state(eos, R, gl.area, 1.0, 1.0, 2.0);
        const auto qr = random_state(eos, R, gr.area, 1.0, 1.0, 2.0);
        const auto wl = to_primitive(eos, ql, gl.area), wr = to_primitive(eos, qr, gr.area);
        const auto N = path_integral(wl, wr, gl, gr);
        const auto Nref = path_integral_reference(eos, ql, qr, gl, gr);
        for (std::size_t c = 0; c < 3; ++c) worst_path = std::max(worst_path, std::abs(N[c] - Nref[c]));
        const auto fl = flux(eos, ql, gl.area), fr = flux(eos, qr, gr.area);
        for (auto k : kinds) {
          const auto D = fluctuations(eos, ql, qr, gl, gr, {k});
          for (std::size_t c = 0; c < 3; ++c)
            worst_id = std::max(worst_id, std::abs(D.dm[c] + D.dp[c] - (fr[c] - fl[c] + N[c])) /
                                              (1 + std::abs(fr[c]) + std::abs(fl[c])));
        }
      };
      if (which == 0) run(g); else run(t);
    }
  }
  std::printf("  max |D- + D+ - (df + N)| (rel) = %.2e, max |N_simpson - N_ref| = %.2e\n", worst_id, worst_path);
  STDG_CHECK(worst_id < 1e-15 * 8);
  STDG_CHECK(worst_path < 1e-13);
}

STDG_TEST(fluctuation_consistency_at_equal_states) {
  const ideal_gas g{1.4};
  const geometry G{0.8, 2.0};
  const auto q = to_conservative(g, 1.1, 0.4, 0.9, G.area);
  for (auto k : kinds) {
    const auto D = fluctuations(g, q, q, G, G, {k});
    STDG_CHECK(max_abs(D.dm) == 0 && max_abs(D.dp) == 0);
  }
}

STDG_TEST(well_balanced_face_at_rest) {
  // u = 0, area jump, density jump (stationary contact), pressure continuous, dphi = 0.
  const ideal_gas g{1.4};
  const stiffened_gas w{4.4, 6e8, 0};
  {
    const geometry gl{1.0, 3.0}, gr{0.25, 3.0};
    const auto ql = to_conservative(g, 1.0, 0.0, 1e5, gl.area), qr = to_conservative(g, 3.7, 0.0, 1e5, gr.area);
    for (auto k : {dissipation::roe, dissipation::roe_lm}) {
      const auto D = fluctuations(g, ql, qr, gl, gr, {k});
      STDG_CHECK(max_abs(D.dm) < 1e-16 * 1e5 * 4 && max_abs(D.dp) < 1e-16 * 1e5 * 4);
    }
    // Rusanov: well-balanced for continuous density, not for a stationary density jump.
    const auto qr2 = to_conservative(g, 1.0, 0.0, 1e5, gr.area);
    const auto D2 = fluctuations(g, ql, qr2, gl, gr, {dissipation::rusanov});
    STDG_CHECK(max_abs(D2.dm) < 1e-16 * 1e5 * 4 && max_abs(D2.dp) < 1e-16 * 1e5 * 4);
    const auto D3 = fluctuations(g, ql, qr, gl, gr, {dissipation::rusanov});
    STDG_CHECK(max_abs(D3.dp) > 1e-3);
  }
  // Discontinuous potential trace: discrete hydrostatic jump A_bar dp = -dphi int A rho.
  for (int e = 0; e < 2; ++e) {
    const geometry gl{0.03, 0.0}, gr{0.05, 9.81 * 0.4};
    const real rl = e == 0 ? 1.2 : 1000.0, rr = e == 0 ? 1.25 : 990.0, pl = e == 0 ? 1e5 : 1.5e7;
    const real Am = 0.5 * (gl.area + gr.area);
    const real Arho = gl.area * rl / 3 + gr.area * rr / 3 + (gl.area * rr + gr.area * rl) / 6;
    const real pr = pl - (gr.phi - gl.phi) * Arho / Am;
    for (auto k : {dissipation::roe, dissipation::roe_lm}) {
      fluctuation_result<real> D{};
      if (e == 0) {
        D = fluctuations(g, to_conservative(g, rl, 0.0, pl, gl.area), to_conservative(g, rr, 0.0, pr, gr.area), gl,
                         gr, {k});
      } else {
        D = fluctuations(w, to_conservative(w, rl, 0.0, pl, gl.area), to_conservative(w, rr, 0.0, pr, gr.area), gl,
                         gr, {k});
      }
      // round-off relative to A_bar (p + gamma p_inf), the magnitude of the momentum/energy data
      const real scale = 1e-13 * Am * (e == 0 ? pl : pl + 4.4 * 6e8);
      std::printf("  hydrostatic face (%s): |D-| = %.2e, |D+| = %.2e\n", e == 0 ? "ideal" : "stiffened",
                  max_abs(D.dm), max_abs(D.dp));
      STDG_CHECK(max_abs(D.dm) < scale && max_abs(D.dp) < scale);
    }
  }
}

STDG_TEST(low_mach_scaling_of_dissipation) {
  // Low-Mach data: u ~ M c, du ~ M c, dp ~ M^2 rho c^2 (c = 1). Momentum dissipation
  // d = D+ - D- divided by M^2: bounded for roe_lm, ~ 1/M for roe.
  const ideal_gas g{1.4};
  const geometry G{1.0, 0.0};
  real prev_lm = 0, prev_roe = 0;
  for (real M : {1e-1, 1e-2, 1e-3, 1e-4}) {
    const real rho = 1, p = 1 / 1.4;
    const auto ql = to_conservative(g, rho, M, p, 1.0);
    const auto qr = to_conservative(g, rho * (1 + M * M), 1.3 * M, p * (1 + 0.5 * M * M), 1.0);
    const auto Dl = fluctuations(g, ql, qr, G, G, {dissipation::roe_lm});
    const auto Dr = fluctuations(g, ql, qr, G, G, {dissipation::roe});
    const real lm = std::abs(Dl.dp[1] - Dl.dm[1]) / (M * M);
    const real roe = std::abs(Dr.dp[1] - Dr.dm[1]) / (M * M);
    std::printf("  M = %.0e: |d_mom|/M^2  roe_lm = %.3e  roe = %.3e\n", M, lm, roe);
    if (prev_lm > 0) {
      STDG_CHECK(lm < 2 * prev_lm);            // bounded as M -> 0
      STDG_CHECK(roe > 5 * prev_roe);          // grows like 1/M
    }
    prev_lm = lm;
    prev_roe = roe;
  }
}

STDG_TEST(fluctuation_jacobians_vs_differences) {
  rng R;
  const ideal_gas g{1.4};
  const nonlinear_test_eos t{};
  const stiffened_gas w{4.4, 6e8, 0};
  real worst = 0;
  auto run = [&](const auto& eos, real rho0, real p0, real umax, const geometry& gl, const geometry& gr) {
    const auto ql = random_state(eos, R, gl.area, rho0, p0, umax);
    const auto qr = random_state(eos, R, gr.area, rho0, p0, umax);
    for (auto k : kinds) {
      const fluctuation_options opt{k, 0.1, 0.0};
      const auto J = fluctuation_jacobian(eos, ql, qr, gl, gr, opt);
      const auto Dv = fluctuations(eos, ql, qr, gl, gr, opt);
      STDG_CHECK(max_abs({J.dm[0] - Dv.dm[0], J.dm[1] - Dv.dm[1], J.dm[2] - Dv.dm[2]}) <=
                 1e-14 * (max_abs(Dv.dm) + max_abs(Dv.dp)));
      auto Fm_l = [&](const vec3<real>& x) { return fluctuations(eos, x, qr, gl, gr, opt).dm; };
      auto Fm_r = [&](const vec3<real>& x) { return fluctuations(eos, ql, x, gl, gr, opt).dm; };
      auto Fp_l = [&](const vec3<real>& x) { return fluctuations(eos, x, qr, gl, gr, opt).dp; };
      auto Fp_r = [&](const vec3<real>& x) { return fluctuations(eos, ql, x, gl, gr, opt).dp; };
      worst = std::max({worst, rel_diff(J.dm_dql, fd_jacobian(Fm_l, ql)), rel_diff(J.dm_dqr, fd_jacobian(Fm_r, qr)),
                        rel_diff(J.dp_dql, fd_jacobian(Fp_l, ql)), rel_diff(J.dp_dqr, fd_jacobian(Fp_r, qr))});
    }
  };
  for (int it = 0; it < 10; ++it) {
    run(g, 1.0, 1.0, 1.5, {R(0.5, 2.0), R(-3.0, 3.0)}, {R(0.5, 2.0), R(-3.0, 3.0)});
    run(t, 1.0, 1.0, 1.5, {R(0.5, 2.0), R(-3.0, 3.0)}, {R(0.5, 2.0), R(-3.0, 3.0)});
    run(w, 1000.0, 1e7, 20.0, {R(0.01, 0.1), R(-30.0, 30.0)}, {R(0.01, 0.1), R(-30.0, 30.0)});
    run(g, 1.0, 1.0, 0.01, {1.0, 0.0}, {0.8, 0.0});  // low Mach (z < 1 active)
  }
  std::printf("  max relative Jacobian error vs 4th-order differences: %.2e\n", worst);
  STDG_CHECK(worst < 1e-6);
}

int main() { return stdg::test::run_all(); }
