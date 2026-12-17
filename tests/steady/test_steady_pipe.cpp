// Open pipe with wall friction and a heat source (WP-SS, issue #88): the steady state from a
// uniform start, its balances to round-off, its convergence to the steady ODE solution
// (Fanno-Rayleigh flow, integrated by RK4 with shooting on the inlet pressure), the certificate
// probe and the rank check.

#include <cmath>
#include <cstdio>
#include <vector>

#include "cases.hpp"
#include "rank_checks.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::steady_test;

namespace {

constexpr std::size_t N = 3;
solver::Context& ctx() {
  static solver::Context c;
  return c;
}

using P = Pipe<N>;

// Steady quasi-1D flow at constant area: G = rho u, (G u + p)' = -(kf/2) G u, G H' = qh/A,
// H = gamma/(gamma-1) p u / G + u^2/2; unknowns (u, p).
struct Ode {
  real G = P::mdot / A0;
  std::array<real, 2> rhs(const std::array<real, 2>& y) const {
    const real u = y[0], p = y[1], c = 1.4 / 0.4;
    // [G, 1; c p + G u, c u] (u', p') = (-(kf/2) G u, qh/A), Cramer's rule
    const real a11 = G, a12 = 1, a21 = c * p + G * u, a22 = c * u;
    const real b1 = -0.5 * P::kf * G * u, b2 = P::qh / A0;
    const real det = a11 * a22 - a12 * a21;
    return {(b1 * a22 - a12 * b2) / det, (a11 * b2 - a21 * b1) / det};
  }
  /// (u, p) at s from the inlet state (G / rho_b, p_in), RK4 with steps of at most 1/400 m.
  std::array<real, 2> at(real s, real p_in) const {
    std::array<real, 2> y{G / P::rho_b, p_in};
    const int n = std::max(1, static_cast<int>(std::ceil(s * 400)));
    const real h = s / n;
    for (int i = 0; i < n; ++i) {
      auto add = [](const std::array<real, 2>& a, const std::array<real, 2>& b, real f) {
        return std::array<real, 2>{a[0] + f * b[0], a[1] + f * b[1]};
      };
      const auto k1 = rhs(y), k2 = rhs(add(y, k1, h / 2)), k3 = rhs(add(y, k2, h / 2)), k4 = rhs(add(y, k3, h));
      for (std::size_t j = 0; j < 2; ++j) y[j] += h / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]);
    }
    return y;
  }
  /// Inlet pressure with p(L) = p_b: secant iteration until the iterate stops changing.
  real shoot() const {
    real a = P::p_b, b = P::p_b * 1.001;
    real fa = at(L_loop, a)[1] - P::p_b, fb = at(L_loop, b)[1] - P::p_b;
    for (int it = 0; it < 100 && fb != fa; ++it) {
      const real c = b - fb * (b - a) / (fb - fa);
      if (c == b) break;
      a = b;
      fa = fb;
      b = c;
      fb = at(L_loop, b)[1] - P::p_b;
    }
    return b;
  }
};

struct PipeResult {
  steady::ContinuationReport rep;
  real perr = 0;  // max |p - p_ode| / p_b at the CGL nodes
};

PipeResult solve_pipe(std::size_t K, bool print_balances) {
  P pipe(K);
  std::vector<real> w = pipe.start();
  steady::SteadyDriver drv(ctx(), *pipe.sys);
  steady::ContinuationOptions o;
  o.method = steady::Continuation::algorithm_4_8;
  PipeResult r;
  r.rep = drv.continuation(w, o);
  pipe.sys->load(w);
  const Ode ode;
  const real pin = ode.shoot();
  const auto& x = cheb::cgl_nodes<N>();
  for (std::size_t e = 0; e < K; ++e)
    for (const real xi : x) {
      const real s = pipe.slab->s(static_cast<index_t>(e), xi);
      const real p = pressure(pipe.slab->value(static_cast<index_t>(e), xi), A0);
      r.perr = std::max(r.perr, std::abs(p - ode.at(s, pin)[1]) / P::p_b);
    }
  if (!print_balances) return r;

  // Balances (round-off): per component, Fhat(end) - Fhat(start) - sum_e (ds/2) CC(S) =
  // sum_i omega_i G_i; bounded by sum_i omega_i (|G_i| + gamma_n T_i) + gamma_n (|F_end| +
  // |F_start| + sum |source terms|). Energy: the source is the constant heat source (wall
  // friction does no work), so its quadrature is exact: qh L.
  const auto T = drv.row_magnitudes(w);
  const real g = drv.rounding_bound();
  std::vector<real> G(w.size());
  pipe.sys->residual(w, {}, G);
  const auto& om = cheb::integral_weights<N + 1>();
  const auto& law = pipe.slab->law();
  auto end_flux = [&](int side) {
    const index_t e = side < 0 ? 0 : static_cast<index_t>(K) - 1;
    const auto qi = pipe.slab->value(e, side);
    const auto a = pipe.slab->fields_at(e, side);
    const dg::BoundaryPoint bp{side, 0, -1.0, 0.0};
    const auto qg = (side < 0 ? pipe.in7 : pipe.out7).ghost(bp, qi, a);
    const auto f = law.flux(qi, a);
    svec<3> F{};
    if (side < 0) {
      const auto d = law.fluctuations(qg, qi, a, a);
      for (std::size_t c = 0; c < 3; ++c) F[c] = f[c] - d.dp[c];
    } else {
      const auto d = law.fluctuations(qi, qg, a, a);
      for (std::size_t c = 0; c < 3; ++c) F[c] = f[c] + d.dm[c];
    }
    return F;
  };
  const auto Fs = end_flux(-1), Fe = end_flux(+1);
  for (const std::size_t c : {0u, 2u}) {
    const real Q = c == 2 ? P::qh * L_loop : 0.0;
    real bound = g * (std::abs(Fe[c]) + std::abs(Fs[c]) + std::abs(Q));
    for (std::size_t e = 0; e < K; ++e)
      for (std::size_t a = 0; a <= N; ++a) {
        const std::size_t i = (e * 3 + c) * (N + 1) + a;
        bound += 0.5 * pipe.slab->ds(static_cast<index_t>(e)) * std::abs(om[a]) * (std::abs(G[i]) + g * T[i]);
      }
    const real defect = Fe[c] - Fs[c] - Q;
    std::printf("  K = %2zu  %s balance: out - in - source = %.3e, round-off bound %.3e\n", K,
                c == 0 ? "mass  " : "energy", defect, bound);
    STDG_CHECK(std::abs(defect) <= bound);
  }
  real spread = 0;
  const real m0 = steady::face_flux(*pipe.slab, w, 0).flux[0];
  for (index_t j = 0; j < pipe.slab->interior_faces(); ++j)
    spread = std::max(spread, std::abs(steady::face_flux(*pipe.slab, w, j).flux[0] - m0));
  std::printf("  K = %2zu  interior face mass flow %.15f kg/s, spread %.2e\n", K, m0, spread);

  // Certificate probe and rank check of the open pipe (regular J).
  const auto c0 = drv.probe(w);
  STDG_CHECK(c0.status == steady::Status::certified);
  const auto rk = checked_rank(drv, w);
  std::printf("  K = %2zu  rank check: sigma_min/sigma_max %.3e, deficient %d\n", K, rk.ratio, rk.deficient);
  STDG_CHECK(!rk.deficient);
  return r;
}

}  // namespace

STDG_TEST(pipe_friction_heat_source) {
  const auto r1 = solve_pipe(10, true);
  const auto r2 = solve_pipe(20, true);
  const auto r3 = solve_pipe(40, false);
  for (const auto* r : {&r1, &r2, &r3}) {
    std::printf("  %s: %ld pseudo steps (%ld rejected), %ld Newton, %ld residuals, %ld Krylov, certificate %ld "
                "solve(s), max_scaled_residual %.3e; max |p - p_ode|/p_b = %.3e\n",
                steady::to_string(r->rep.status), r->rep.pseudo_steps, r->rep.rejected_steps, r->rep.counts.newton,
                r->rep.counts.residuals, r->rep.counts.krylov, r->rep.certificate.calls,
                r->rep.certificate.max_scaled_residual, r->perr);
    STDG_CHECK(r->rep.status == steady::Status::certified);
  }
  const real o1 = std::log2(r1.perr / r2.perr), o2 = std::log2(r2.perr / r3.perr);
  std::printf("  observed orders %.2f, %.2f (N = %zu)\n", o1, o2, N);
  // Convergence to the ODE solution (D16 allows order assertions): the error falls with K.
  STDG_CHECK(r2.perr < r1.perr && r3.perr < r2.perr);
}

int main() { return stdg::test::run_all(); }
