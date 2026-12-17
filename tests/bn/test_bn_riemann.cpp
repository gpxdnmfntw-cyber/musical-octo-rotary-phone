// Riemann problems of the Baer-Nunziato kernels with a first-order path-conservative
// finite-volume scheme built from law::fluctuations (WP-BN, issue #80).
//
// Initial data RP1, RP2, RP3, RP5: Table 2 of M. Dumbser, A. Hidalgo, M. Castro, C. Pares,
// E.F. Toro, "FORCE schemes on unstructured meshes II: non-conservative hyperbolic systems",
// Isaac Newton Institute preprint NI09017 (read for this test), which takes them from
// Deledicque & Papalexandris (RP1-RP3) and Schwendeman, Wahle & Kapila (RP5); those two
// papers were not re-read. The exact solutions are computed here (bn_riemann_exact.hpp) from
// the jump relations of T2 Prop. 5.5(b).

#include "bn_riemann_exact.hpp"
#include "bn_test_util.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;

namespace {

/// First-order explicit path-conservative scheme on [-1/2, 1/2] with n_cells cells, constant
/// A = 1, no sources: q_i += -dt/dx (D^+_{i-1/2} + D^-_{i+1/2}); boundary cells are kept.
/// CFL 0.45 on the largest signal speed. Returns false if a state becomes inadmissible.
template <class Law>
bool advance(const Law& L, std::vector<std::array<real, Law::m>>& q, real t_end, real dx) {
  constexpr std::size_t m = Law::m;
  const std::array<real, 2> a{1.0, 0.0};
  const std::size_t N = q.size();
  std::vector<std::array<real, m>> dq(N);
  real t = 0;
  while (t < t_end) {
    real smax = 0;
    for (const auto& qi : q) smax = std::max(smax, L.max_speed(qi, a));
    const real dt = std::min(0.45 * dx / smax, t_end - t);
    for (auto& d : dq) d.fill(0.0);
    for (std::size_t i = 0; i + 1 < N; ++i) {
      if (L.face_status(q[i], q[i + 1], a, a) == eos_status::invalid) return false;
      const auto D = L.fluctuations(q[i], q[i + 1], a, a);
      for (std::size_t c = 0; c < m; ++c) {
        dq[i][c] += D.dm[c];
        dq[i + 1][c] += D.dp[c];
      }
    }
    for (std::size_t i = 1; i + 1 < N; ++i)
      for (std::size_t c = 0; c < m; ++c) q[i][c] -= dt / dx * dq[i][c];
    t += dt;
  }
  return true;
}

struct rp {
  const char* name;
  riemann::data d;
  real t_end;
};

/// Normalized L1 errors (alpha_0, rho_0, u_0, p_0, rho_1, u_1, p_1) of the scheme with N cells.
std::array<real, 7> l1_error(const rp& c, const riemann::solution& ex, std::size_t N, dissipation kind, bool& ok) {
  law2 L(std::tuple{stiffened_gas{c.d.eos0.gamma, c.d.eos0.pi, 1.0, 0.0, 0.0},
                    stiffened_gas{c.d.eos1.gamma, c.d.eos1.pi, 1.0, 0.0, 0.0}});
  L.options.face.kind = kind;
  const real dx = 1.0 / static_cast<real>(N);
  std::vector<std::array<real, law2::m>> q(N);
  for (std::size_t i = 0; i < N; ++i) {
    const bool left = (static_cast<real>(i) + 0.5) * dx < 0.5;
    primitive_data<2> w{};
    w.alpha = {0.0, 1 - (left ? c.d.alpha0_l : c.d.alpha0_r)};
    w.rho = {left ? c.d.l0.rho : c.d.r0.rho, left ? c.d.l1.rho : c.d.r1.rho};
    w.u = {left ? c.d.l0.u : c.d.r0.u, left ? c.d.l1.u : c.d.r1.u};
    w.p = {left ? c.d.l0.p : c.d.r0.p, left ? c.d.l1.p : c.d.r1.p};
    q[i] = to_conservative(L.eos, w, 1.0);
  }
  ok = advance(L, q, c.t_end, dx);
  std::array<real, 7> err{}, lo{}, hi{};
  lo.fill(1e300);
  hi.fill(-1e300);
  if (!ok) return err;
  for (std::size_t i = 0; i < N; ++i) {
    const real x = -0.5 + (static_cast<real>(i) + 0.5) * dx;
    const auto e = ex.sample(x / c.t_end);
    const auto w = to_primitive(L.eos, q[i], 1.0);
    const std::array<real, 7> num{w.ph[0].alpha, w.ph[0].rho, w.ph[0].u, w.ph[0].p, w.ph[1].rho, w.ph[1].u, w.ph[1].p};
    const std::array<real, 7> exa{e.alpha0, e.ph0.rho, e.ph0.u, e.ph0.p, e.ph1.rho, e.ph1.u, e.ph1.p};
    for (std::size_t v = 0; v < 7; ++v) {
      err[v] += std::abs(num[v] - exa[v]) * dx;
      lo[v] = std::min(lo[v], exa[v]);
      hi[v] = std::max(hi[v], exa[v]);
    }
  }
  // normalization: the range of the exact solution; velocities: the gas sound speed
  const real c1 = std::sqrt(c.d.eos1.gamma * (c.d.l1.p + c.d.eos1.pi) / c.d.l1.rho);
  for (std::size_t v = 0; v < 7; ++v) err[v] /= (v == 2 || v == 5) ? c1 : (hi[v] > lo[v] ? hi[v] - lo[v] : std::abs(hi[v]));
  return err;
}

const riemann::gas ideal{1.4, 0.0};

}  // namespace

STDG_TEST(exact_solver_reduces_to_two_euler_problems_without_alpha_jump) {
  // alpha uniform: the phases decouple; the five-equation solve must return the two
  // single-phase star states (Sod data in the gas, a second problem in phase 0).
  riemann::data d{ideal, ideal, {1.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, {0.125, 0.0, 0.1}, {0.125, 0.0, 0.1}, 0.4, 0.4};
  d.l0 = {2.0, 0.3, 3.0};
  d.r0 = {1.0, -0.2, 1.0};
  const auto s = riemann::solve(d);
  STDG_CHECK(s.converged);
  const real p0 = riemann::euler_star_pressure(ideal, d.l0, d.r0), p1 = riemann::euler_star_pressure(ideal, d.l1, d.r1);
  std::printf("  phase 0: p* = %.12f (Euler %.12f); gas: p* = %.12f, %.12f (Euler %.12f; Sod: 0.30313)\n", s.s0l.p, p0,
              s.a.p, s.b.p, p1);
  STDG_CHECK(std::abs(s.s0l.p - p0) < 1e-11 && std::abs(s.s0r.p - p0) < 1e-11);
  STDG_CHECK(std::abs(s.a.p - p1) < 1e-11 && std::abs(s.b.p - p1) < 1e-11);
  STDG_CHECK(std::abs(p1 - 0.30313) < 1e-5);  // Sod's star pressure (Toro, Riemann Solvers, Table 4.2; from memory)
}

STDG_TEST(riemann_problems_converge_to_the_exact_solution) {
  const std::array<rp, 4> cases{{
      {"RP1", {ideal, ideal, {1.0, 0.0, 1.0}, {0.5, 0.0, 1.0}, {2.0, 0.0, 2.0}, {1.5, 0.0, 2.0}, 0.4, 0.8}, 0.10},
      {"RP2", {{3.0, 100.0}, ideal, {800.0, 0.0, 500.0}, {1.5, 0.0, 2.0}, {1000.0, 0.0, 600.0}, {1.0, 0.0, 1.0}, 0.4, 0.3}, 0.10},
      {"RP3", {ideal, ideal, {1.0, 0.9, 2.5}, {1.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, {1.2, 1.0, 2.0}, 0.9, 0.2}, 0.10},
      {"RP5", {ideal, ideal, {1.0, 0.0, 1.0}, {0.2, 0.0, 0.3}, {1.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, 0.8, 0.3}, 0.20},
  }};
  for (const rp& c : cases) {
    const auto ex = riemann::solve(c.d);
    const auto inv = ex.invariants();
    real jump = 0;  // jump relations of T2 Prop. 5.5(b), evaluated independently of the solve
    for (const auto& i : inv) jump = std::max(jump, std::abs(i[0] - i[1]) / std::max(std::abs(i[0]), std::abs(i[1])));
    STDG_CHECK(jump < 1e-10);
    std::printf("  %s: exact solver %s, %s, residual %.1e; V = %.6f, p0* = %.6f | %.6f, gas p = %.6f | %.6f, "
                "gas rho = %.6f | %.6f | %.6f\n", c.name, ex.converged ? "converged" : "NOT converged",
                ex.mirrored ? "gas flows right to left" : "gas flows left to right", ex.residual,
                ex.mirrored ? -ex.V : ex.V, ex.s0l.p, ex.s0r.p, ex.a.p, ex.b.p, ex.a.rho, ex.b.rho, ex.c.rho);
    STDG_CHECK(ex.converged && ex.consistent);
    STDG_CHECK(ex.residual < 1e-10);
    for (auto kind : {dissipation::roe, dissipation::rusanov}) {
      std::array<std::array<real, 7>, 3> e{};
      bool ok = true;
      const std::array<std::size_t, 3> Ns{100, 400, 1600};
      for (std::size_t r = 0; r < 3 && ok; ++r) e[r] = l1_error(c, ex, Ns[r], kind, ok);
      STDG_CHECK(ok);
      if (!ok) continue;
      real worst = 0, min_order = 1e300;
      for (std::size_t v = 0; v < 7; ++v) {
        worst = std::max(worst, e[2][v]);
        if (e[2][v] > 1e-6) min_order = std::min(min_order, 0.5 * std::log2(e[1][v] / e[2][v]));
      }
      std::printf("    %-7s N = 1600: L1 errors alpha %.1e rho0 %.1e u0 %.1e p0 %.1e rho1 %.1e u1 %.1e p1 %.1e; "
                  "smallest order 400 -> 1600: %.2f\n", kind == dissipation::roe ? "Roe" : "Rusanov", e[2][0],
                  e[2][1], e[2][2], e[2][3], e[2][4], e[2][5], e[2][6], min_order);
      // A first-order scheme converges in L1 with order 1/2 at contacts and 1 at shocks; the
      // orders are measured between 400 and 1600 cells. Order > 1/4 (half the contact rate)
      // excludes stagnation, i.e. an O(1) convergence error of the path (T2 Remark 9.5), at
      // this resolution. Measured separately up to 12800 cells for RP5 (docs/bn.md).
      STDG_CHECK(min_order > 0.25);
      for (std::size_t v = 0; v < 7; ++v) STDG_CHECK(e[2][v] <= e[0][v]);
    }
  }
}

int main() { return stdg::test::run_all(); }
