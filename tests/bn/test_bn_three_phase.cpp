// Three-phase cases of the Baer-Nunziato kernels (WP-BN, issue #80): invariance under
// splitting one gas into two phases, and a water / steam / nitrogen shock tube with Dalton
// forces, trace-liquid lock and relaxation. First-order path-conservative finite volumes
// with Strang-free (Lie) splitting: explicit fluctuation step, backward-Euler relaxation.

#include "bn_test_util.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;

namespace {

constexpr real round_tol = 64 * eps;

template <class Law>
using field = std::vector<std::array<real, Law::m>>;

/// One explicit fluctuation step with CFL 0.45 (A = 1, no gravity); returns dt, or -1 if a
/// face state is inadmissible. Boundary cells are kept.
template <class Law>
real hyperbolic_step(const Law& L, field<Law>& q, real dx, real dt_max, real cfl = 0.45) {
  constexpr std::size_t m = Law::m;
  const std::array<real, 2> a{1.0, 0.0};
  real smax = 0;
  for (const auto& qi : q) smax = std::max(smax, L.max_speed(qi, a));
  const real dt = std::min(cfl * dx / smax, dt_max);
  field<Law> dq(q.size());
  for (auto& d : dq) d.fill(0.0);
  for (std::size_t i = 0; i + 1 < q.size(); ++i) {
    if (L.face_status(q[i], q[i + 1], a, a) == eos_status::invalid) return -1;
    const auto D = L.fluctuations(q[i], q[i + 1], a, a);
    for (std::size_t c = 0; c < m; ++c) {
      dq[i][c] += D.dm[c];
      dq[i + 1][c] += D.dp[c];
    }
  }
  for (std::size_t i = 1; i + 1 < q.size(); ++i)
    for (std::size_t c = 0; c < m; ++c) q[i][c] -= dt / dx * dq[i][c];
  return dt;
}

}  // namespace

STDG_TEST(splitting_a_gas_into_two_phases_changes_nothing) {
  // n = 3 with two copies of the same steam at the same state, sharing the gas volume in a
  // fixed proportion theta : 1 - theta, against n = 2. The gas composition is uniform, so the
  // Dalton forces vanish, the interface terms and the dissipation are additive in alpha, and
  // the n = 3 solution must be the n = 2 solution with alpha_1 + alpha_2 = alpha_gas.
  law2 L2(std::tuple{water, steam});
  law3 L3(std::tuple{water, steam, steam}, model_options{}, no_lock<3>());
  const std::size_t N = 100;
  const real dx = 1.0 / static_cast<real>(N), theta = 0.3;
  field<law2> q2(N);
  field<law3> q3(N);
  for (std::size_t i = 0; i < N; ++i) {
    const bool left = i < N / 2;
    const real ag = left ? 0.7 : 0.4, pg = left ? 7.0e6 : 5.0e6, pl = left ? 7.2e6 : 5.0e6;
    primitive_data<2> w2{};
    w2.alpha = {0.0, ag};
    w2.rho = {left ? 740.0 : 760.0, left ? 36.0 : 27.0};
    w2.u = {left ? 2.0 : -1.0, left ? 10.0 : 0.0};
    w2.p = {pl, pg};
    primitive_data<3> w3{};
    w3.alpha = {0.0, theta * ag, (1 - theta) * ag};
    w3.rho = {w2.rho[0], w2.rho[1], w2.rho[1]};
    w3.u = {w2.u[0], w2.u[1], w2.u[1]};
    w3.p = {pl, pg, pg};
    q2[i] = to_conservative(L2.eos, w2, 1.0);
    q3[i] = to_conservative(L3.eos, w3, 1.0);
  }
  for (auto kind : {dissipation::roe, dissipation::roe_lm, dissipation::rusanov}) {
    L2.options.face.kind = L3.options.face.kind = kind;
    auto a2 = q2;
    auto a3 = q3;
    for (int step = 0; step < 40; ++step) {
      const real dt = hyperbolic_step(L2, a2, dx, 1.0);
      STDG_CHECK(dt > 0);
      STDG_CHECK(hyperbolic_step(L3, a3, dx, dt, 0.5) == dt);  // the same dt for both
    }
    real worst = 0, moved = 0;
    for (std::size_t i = 0; i < N; ++i) {
      const auto w2 = to_primitive(L2.eos, a2[i], 1.0);
      const auto w3 = to_primitive(L3.eos, a3[i], 1.0);
      const auto s = flux_magnitude(w2);
      // mass, momentum, energy of the two copies together against the single gas
      for (std::size_t j = 0; j < 3; ++j) {
        worst = std::max(worst, std::abs(a3[i][index_u(3, 0, j)] - a2[i][index_u(2, 0, j)]) / s[index_u(2, 0, j)] *
                                    std::sqrt(w2.ph[0].c2));
        worst = std::max(worst, std::abs(a3[i][index_u(3, 1, j)] + a3[i][index_u(3, 2, j)] - a2[i][index_u(2, 1, j)]) /
                                    s[index_u(2, 1, j)] * std::sqrt(w2.ph[1].c2));
      }
      worst = std::max(worst, std::abs(w3.ph[1].alpha + w3.ph[2].alpha - w2.ph[1].alpha));
      worst = std::max(worst, std::abs(w3.ph[1].alpha - theta * w2.ph[1].alpha));
      moved = std::max(moved, std::abs(w2.ph[1].u - (i < N / 2 ? 10.0 : 0.0)));
    }
    std::printf("  kind %d: n = 3 against n = 2 after 40 steps: %.1e (unknown magnitude); solution moved by %.1f m/s\n",
                static_cast<int>(kind), worst, moved);
    // 40 steps, each amplifying rounding by the condition of the liquid pressure (340)
    STDG_CHECK(worst <= 40 * 340 * round_tol);
    STDG_CHECK(moved > 1.0);
  }
}

STDG_TEST(water_steam_nitrogen_shock_tube) {
  // 7 MPa | 5 MPa at 560 K | 540 K with a jump of the liquid fraction and of the gas
  // composition (steam-rich left, nitrogen-rich right). Dalton forces, trace-liquid lock,
  // pressure / velocity / heat relaxation, Maxwell-Stefan drag and mass transfer are on.
  // Checked: admissibility, conservation (water + steam, nitrogen, total energy; total
  // momentum against the boundary pressure force), entropy growth, gas-gas slip monitor.
  const stiffened_gas st = saturated_steam(7.0e6, 560.0);
  law3 L(std::tuple{water, st, nitrogen()});
  L.relax.kappa_p = relaxation<3>::uniform(1e-4);
  L.relax.kappa_u = relaxation<3>::uniform(3e3);
  L.relax.kappa_t = relaxation<3>::uniform(2e5);
  L.relax.kappa_g = 5.0;
  L.relax.diffusivity = relaxation<3>::uniform(1e-5);
  L.relax.tau_star = 1e-4;
  L.relax.alpha_min = 1e-8;
  for (std::size_t N : {std::size_t{100}, std::size_t{200}}) {
    const real dx = 1.0 / static_cast<real>(N), t_end = 1.0e-4;
    const std::array<real, 2> a{1.0, 0.0};
    field<law3> q(N);
    for (std::size_t i = 0; i < N; ++i) {
      const bool left = i < N / 2;
      const real p = left ? 7.0e6 : 5.0e6, T = left ? 560.0 : 540.0;
      primitive_data<3> w{};
      w.alpha = left ? std::array<real, 3>{0.0, 0.5, 0.2} : std::array<real, 3>{0.0, 0.1, 0.3};
      w.rho = {density(water, p, T), density(st, p, T), density(nitrogen(), p, T)};
      w.u = {0.0, 0.0, 0.0};
      w.p = {p, p, p};
      q[i] = to_conservative(L.eos, w, 1.0);
    }
    // sum_k alpha_k p_k of a cell: the momentum flux at rest
    auto pressure = [&](const std::array<real, law3::m>& qi) {
      const auto w = to_primitive(L.eos, qi, 1.0);
      return w.ph[0].alpha * w.ph[0].p + w.ph[1].alpha * w.ph[1].p + w.ph[2].alpha * w.ph[2].p;
    };
    real impulse = 0;  // time integral of the boundary pressure force
    auto totals = [&](const field<law3>& f) {
      std::array<real, 5> s{};  // water + steam mass, nitrogen mass, momentum, energy, entropy
      for (const auto& qi : f) {
        s[0] += (qi[index_u(3, 0, 0)] + qi[index_u(3, 1, 0)]) * dx;
        s[1] += qi[index_u(3, 2, 0)] * dx;
        for (std::size_t k = 0; k < 3; ++k) {
          s[2] += qi[index_u(3, k, 1)] * dx;
          s[3] += qi[index_u(3, k, 2)] * dx;
        }
        s[4] += entropy(to_primitive(L.eos, qi, 1.0)) * dx;
      }
      return s;
    };
    const auto s0 = totals(q);
    real t = 0, min_dS = 1e300, slip = 0, imbalance = 0, amin = 1;
    int steps = 0, newton = 0;
    bool ok = true;
    real S_prev = s0[4];
    while (t < t_end && ok) {
      const real force = pressure(q.front()) - pressure(q.back());
      const real dt = hyperbolic_step(L, q, dx, t_end - t);
      impulse += dt * force;
      ok = dt > 0;
      if (!ok) {
        std::printf("    inadmissible face state at t = %.3e\n", t);
        break;
      }
      for (std::size_t i = 0; i < N && ok; ++i) {  // all cells: the far field relaxes too
        std::array<real, law3::m> q1 = q[i];
        const int it = backward_euler_continued(L, q[i], 1.0, dt, q1);
        ok = it > 0 && L.admissible(q1, a);
        if (!ok) std::printf("    relaxation step failed: cell %zu, t = %.3e, Newton %d\n", i, t, it);
        newton = std::max(newton, it);
        q[i] = q1;
      }
      t += dt;
      ++steps;
      const real S = totals(q)[4];
      min_dS = std::min(min_dS, S - S_prev);
      S_prev = S;
      for (const auto& qi : q) {
        const auto mo = monitors(to_primitive(L.eos, qi, 1.0));
        slip = std::max(slip, mo.gas_slip);
        imbalance = std::max(imbalance, mo.gas_pressure_imbalance);
        amin = std::min(amin, mo.alpha_min);
      }
    }
    STDG_CHECK(ok);
    if (!ok) continue;
    const auto s1 = totals(q);
    real mom_scale = 0;
    for (const auto& qi : q) mom_scale += std::abs(qi[index_u(3, 0, 1)]) * dx;
    const real e_mass = std::abs(s1[0] - s0[0]) / s0[0], e_n2 = std::abs(s1[1] - s0[1]) / s0[1];
    const real e_en = std::abs(s1[3] - s0[3]) / std::abs(s0[3]);
    const real e_mom = std::abs(s1[2] - s0[2] - impulse) / std::abs(impulse);
    std::printf("  N = %zu, %d steps: water+steam mass %.1e, N2 mass %.1e, energy %.1e, momentum vs pressure force %.1e;\n"
                "    entropy change %.3e J/K (smallest step %.3e); gas-gas slip / c_g,min <= %.2e, gas pressure "
                "imbalance <= %.2e, alpha_min %.2e; Newton iterations <= %d\n", N, steps, e_mass, e_n2, e_en, e_mom,
                s1[4] - s0[4], min_dS, slip, imbalance, amin, newton);
    // conservation: rounding accumulated over the steps, plus the Newton tolerance of the
    // relaxation steps
    const real tol = static_cast<real>(steps) * (round_tol + newton_tol);
    STDG_CHECK(e_mass <= tol && e_n2 <= tol && e_en <= tol);
    STDG_CHECK(e_mom <= tol * std::max(1.0, mom_scale / std::abs(impulse)));
    STDG_CHECK(s1[4] > s0[4] && min_dS >= 0);
    STDG_CHECK(slip < 2.0);  // hyperbolicity monitor: slip below about 2 c_g,min (T2 Prop. 3.7)
  }
}

int main() { return stdg::test::run_all(); }
