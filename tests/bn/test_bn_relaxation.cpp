// Relaxation sources and entropy of the n-phase Baer-Nunziato kernels (WP-BN, issue #80).
// Theory: T2 Def. 4.1, Props. 4.2-4.5, Prop. 3.3, Prop. 3.6, Sect. 9.5, 9.7.

#include "bn_test_util.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;

namespace {

constexpr real round_tol = 64 * eps;  // rounded operations per entry; measured values are printed

template <std::size_t n>
relaxation<n> rates(bool p, bool u, bool t, bool g, bool lock, bool ms) {
  relaxation<n> r{};
  if (p) r.kappa_p = relaxation<n>::uniform(1e-4);
  if (u) r.kappa_u = relaxation<n>::uniform(3e3);
  if (t) r.kappa_t = relaxation<n>::uniform(2e5);
  if (g) r.kappa_g = 5.0;
  if (ms) r.diffusivity = relaxation<n>::uniform(1e-5);
  if (lock) {
    r.tau_star = 1e-4;
    r.alpha_min = 1e-8;
  } else {
    r.lock_off = n >= 3;
  }
  return r;
}

template <class Law>
void check_pointwise(Law L, const char* name, unsigned long long seed) {
  constexpr std::size_t n = Law::n;
  constexpr std::size_t m = Law::m;
  rng r{seed};
  real cons = 0, ident = 0, min_prod = 1e300, min_single = 1e300;
  for (int it = 0; it < 100; ++it) {
    const real A = r(0.5, 2.0);
    const auto q = to_conservative(L.eos, random_state<n>(r), A);
    const state<real, n> w = to_primitive(L.eos, q, A);
    STDG_CHECK(w.valid());
    const auto v = entropy_gradient(w);
    // every process alone, then all together
    for (int proc = 0; proc < 7; ++proc) {
      const auto rel = proc == 6 ? rates<n>(true, true, true, true, true, true)
                                 : rates<n>(proc == 0, proc == 1, proc == 2, proc == 3, proc == 4, proc == 5);
      const auto out = relaxation_source(w, rel);
      const auto& S = out.s;
      real mass = S[index_u(n, 0, 0)], amass = std::abs(S[index_u(n, 0, 0)]);
      real mom = 0, en = 0, amom = 0, aen = 0;
      for (std::size_t k = 0; k < n; ++k) {
        if (k == 1) {
          mass += S[index_u(n, k, 0)];
          amass += std::abs(S[index_u(n, k, 0)]);
        }
        if (k >= 2) STDG_CHECK(S[index_u(n, k, 0)] == 0.0);  // D5: no non-condensable mass transfer
        mom += S[index_u(n, k, 1)];
        en += S[index_u(n, k, 2)];
        amom += std::abs(S[index_u(n, k, 1)]);
        aen += std::abs(S[index_u(n, k, 2)]);
      }
      if (amass > 0) cons = std::max(cons, std::abs(mass) / amass);
      if (amom > 0) cons = std::max(cons, std::abs(mom) / amom);
      if (aen > 0) cons = std::max(cons, std::abs(en) / aen);
      real dot = 0, adot = 0;
      for (std::size_t i = 0; i < m; ++i) {
        dot += v[i] * S[i];
        adot += std::abs(v[i] * S[i]);
      }
      if (adot > 0) ident = std::max(ident, std::abs(dot - out.production) / adot);
      (proc == 6 ? min_prod : min_single) = std::min(proc == 6 ? min_prod : min_single, out.production);
    }
  }
  std::printf("  %s: conservation %.1e, |grad S . S - production| %.1e, min production %.2e (single process %.2e)\n",
              name, cons, ident, min_prod, min_single);
  STDG_CHECK(cons <= round_tol);
  STDG_CHECK(ident <= round_tol);
  STDG_CHECK(min_prod > 0 && min_single >= 0);
}

}  // namespace

STDG_TEST(sources_conserve_and_produce_entropy) {
  // Mass of water + steam, mass of every non-condensable, total momentum and total energy are
  // conserved; the entropy production equals grad S . S and is a sum of non-negative terms.
  check_pointwise(make_law2(), "n = 2", 81);
  check_pointwise(make_law3(), "n = 3", 82);
  check_pointwise(make_law4(), "n = 4", 83);
}

namespace {

template <class Law>
void check_discrete_entropy(Law L, const char* name, unsigned long long seed) {
  constexpr std::size_t n = Law::n;
  constexpr std::size_t m = Law::m;
  L.relax = rates<n>(true, true, true, true, true, true);
  rng r{seed};
  real worst = 1e300, cons = 0, gain = 0;
  int max_it = 0;
  for (int it = 0; it < 20; ++it) {
    const real A = r(0.5, 2.0);
    // Out of equilibrium by 10 % in pressure, 5 % in temperature and 10 m/s, around the
    // saturation point (7 MPa, 560 K) of the calibrated steam.
    primitive_data<n> pd = random_state<n>(r);
    for (std::size_t k = 0; k < n; ++k) {
      pd.p[k] = 7.0e6 * r(0.9, 1.1);
      pd.u[k] = r(-10, 10);
      std::apply([&](const auto&... e) {
        std::size_t i = 0;
        ((i++ == k ? void(pd.rho[k] = density(e, pd.p[k], 560.0 * r(0.95, 1.05))) : void()), ...);
      }, L.eos);
    }
    const auto q0 = to_conservative(L.eos, pd, A);
    const real S0 = entropy(to_primitive(L.eos, q0, A));
    std::array<real, m> q1 = q0;
    // dt from 1e-10 s (every process frozen) to 6.7e-3 s (pressure, velocity and the gas-gas
    // processes equilibrated: rate * dt up to 1e9). Beyond, the undamped Newton iteration of
    // this test stops converging to newton_tol: the rounding floor of the residual grows with
    // rate * dt, and the mass transfer starts to empty the steam phase in most samples.
    for (real dt = 1e-10; dt < 1e-2; dt *= 4) {
      const int iters = backward_euler(L, q0, A, dt, q1);
      if (iters < 0) {
        const auto wf = to_primitive(L.eos, q1, A);
        std::printf("    no convergence: sample %d, dt = %g, alpha_0 = %.3e, alpha_1 = %.3e\n", it, dt,
                    wf.ph[0].alpha, wf.ph[1].alpha);
      }
      STDG_CHECK(iters > 0);
      if (iters < 0) continue;
      max_it = std::max(max_it, iters);
      const state<real, n> w1 = to_primitive(L.eos, q1, A);
      const real S1 = entropy(w1);
      const real prod = relaxation_source(w1, L.relax).production;
      // Concavity of S: S(q1) - S(q0) >= grad S(q1) . (q1 - q0) = dt production(q1) >= 0.
      real sabs = 0;
      for (std::size_t k = 0; k < n; ++k) sabs += std::abs(w1.area * w1.ph[k].m() * w1.ph[k].s);
      worst = std::min(worst, (S1 - S0 - dt * prod) / sabs);
      gain = std::max(gain, (S1 - S0) / sabs);
      STDG_CHECK(prod >= 0);
      real mass = 0, mom = 0, en = 0, amom = 0;
      for (std::size_t k = 0; k < n; ++k) {
        if (k < 2) mass += q1[index_u(n, k, 0)] - q0[index_u(n, k, 0)];
        mom += q1[index_u(n, k, 1)] - q0[index_u(n, k, 1)];
        en += q1[index_u(n, k, 2)] - q0[index_u(n, k, 2)];
        amom += std::abs(q0[index_u(n, k, 0)]) * std::sqrt(w1.ph[k].c2);
      }
      cons = std::max({cons, std::abs(mass) / (q0[index_u(n, 0, 0)] + q0[index_u(n, 1, 0)]), std::abs(mom) / amom,
                       std::abs(en) / std::abs(q0[index_u(n, 0, 2)])});
    }
  }
  std::printf("  %s: min (S1 - S0 - dt production)/|S| = %.1e, max (S1 - S0)/|S| = %.1e, conservation %.1e, "
              "Newton iterations <= %d\n", name, worst, gain, cons, max_it);
  STDG_CHECK(worst >= -newton_tol);
  STDG_CHECK(gain > 1e3 * round_tol);  // not vacuous
  // conservation of the converged step: within the Newton tolerance
  STDG_CHECK(cons <= newton_tol);
  // the inequality holds up to the entropy change of an update of size newton_tol
}

}  // namespace

STDG_TEST(backward_euler_satisfies_the_discrete_entropy_inequality) {
  // q1 = q0 + dt S(q1): S(q1) - S(q0) >= dt production(q1) >= 0 for every dt (T2 Sect. 9.7),
  // because the entropy is concave in q and production = grad S . S >= 0.
  const stiffened_gas st = saturated_steam(7.0e6, 560.0);
  check_discrete_entropy(law2(std::tuple{water, st}), "n = 2", 91);
  check_discrete_entropy(law3(std::tuple{water, st, nitrogen()}), "n = 3", 92);
  check_discrete_entropy(law4(std::tuple{water, st, nitrogen(), gas4}), "n = 4", 93);
}

STDG_TEST(equilibrium_is_partial_pressure_saturation) {
  // T2 Prop. 3.3: with a non-condensable present the water/steam equilibrium is
  // g_0 = g_1 + R_1 T ln x_1 (saturation at the partial pressure of the steam), not g_0 = g_1.
  // The entropy constant of the steam fixes the saturation line of the stiffened-gas pair.
  const real p = 7.0e6, T = 560.0, u = 3.0, A = 1.3;
  for (real x1 : {1.0, 0.6}) {
    stiffened_gas st = steam;
    const stiffened_gas n2 = nitrogen();
    primitive_data<3> pd{};
    const real ag = 0.4;  // gas volume fraction; equal p and T: x_1 = alpha_1 / (alpha_1 + alpha_2)
    pd.alpha = {0.0, ag * x1, ag * (1 - x1)};
    pd.rho = {density(water, p, T), density(st, p, T), density(n2, p, T)};
    pd.u = {u, u, u};
    pd.p = {p, p, p};
    auto run = [&](const stiffened_gas& steam_eos) {
      if (x1 == 1.0) {
        law2 L(std::tuple{water, steam_eos});
        L.relax = rates<2>(true, true, true, true, false, false);
        primitive_data<2> p2{};
        p2.alpha = {0.0, ag};
        p2.rho = {pd.rho[0], pd.rho[1]};
        p2.u = {u, u};
        p2.p = {p, p};
        const auto q = to_conservative(L.eos, p2, A);
        const auto w = to_primitive(L.eos, q, A);
        return std::array<real, 3>{max_abs(L.source(q, {A, 0.0})), w.ph[0].g() - w.ph[1].g(), w.ph[1].temp};
      }
      law3 L(std::tuple{water, steam_eos, n2});
      L.relax = rates<3>(true, true, true, true, true, true);
      const auto q = to_conservative(L.eos, pd, A);
      const auto w = to_primitive(L.eos, q, A);
      const auto c = gas_composition(w);
      STDG_CHECK(std::abs(c.x[1] - x1) <= round_tol);
      return std::array<real, 3>{max_abs(L.source(q, {A, 0.0})),
                                 w.ph[0].g() - w.ph[1].g() - w.ph[1].R * w.ph[1].temp * std::log(c.x[1]),
                                 w.ph[1].temp};
    };
    const auto off = run(st);                 // arbitrary entropy constant: not saturated
    st.s_ref -= off[1] / off[2];              // shift g_1 so that the affinity vanishes
    const auto on = run(st);
    std::printf("  x_1 = %.1f: |S| off saturation %.2e, at saturation %.2e, affinity residual %.1e J/kg\n", x1,
                off[0], on[0], on[1]);
    STDG_CHECK(off[0] > 0);
    // g ~ h - T s is a difference of terms of size 1e6-1e7 J/kg: the source at equilibrium is
    // rounding relative to the off-saturation source.
    STDG_CHECK(on[0] <= 1e3 * round_tol * off[0]);
    if (x1 < 1.0) {
      // The same state with pure-steam saturation (g_0 = g_1) is not an equilibrium.
      stiffened_gas pure = st;
      pure.s_ref += pure.gas_constant() * std::log(x1);
      const auto wrong = run(pure);
      std::printf("            with g_0 = g_1 instead: |S| = %.2e\n", wrong[0]);
      STDG_CHECK(wrong[0] > 1e6 * on[0]);
    }
  }
}

STDG_TEST(maxwell_stefan_drag_has_the_binary_diffusion_rate) {
  // Gas pair only, K^U = (sum_G alpha_k p_k) x_j x_j' / D: the momentum exchange of T2 (M1).
  law3 L = make_law3();
  rng r{95};
  real worst = 0;
  for (int it = 0; it < 20; ++it) {
    relaxation<3> rel = no_lock<3>();
    const real D = r(1e-6, 1e-4);
    rel.diffusivity[1][2] = D;
    const real A = r(0.5, 2.0);
    const auto w = to_primitive(L.eos, to_conservative(L.eos, random_state<3>(r), A), A);
    const auto S = relaxation_source(w, rel).s;
    const auto c = gas_composition(w);
    const real pg = w.ph[1].alpha * w.ph[1].p + w.ph[2].alpha * w.ph[2].p;
    const real f = A * pg * c.x[1] * c.x[2] / D * (w.ph[2].u - w.ph[1].u);
    worst = std::max({worst, std::abs(S[index_u(3, 1, 1)] - f) / std::abs(f), std::abs(S[index_u(3, 2, 1)] + f) / std::abs(f)});
    STDG_CHECK(S[index_u(3, 0, 1)] == 0.0 && S[index_u(3, 0, 2)] == 0.0);  // no liquid reaction
  }
  std::printf("  Maxwell-Stefan momentum exchange: %.1e\n", worst);
  STDG_CHECK(worst <= round_tol);
}

namespace {

/// Residual of the entropy identity grad S . (d_s f + B d_s q) = d_s F_S for smooth fields,
/// relative to sum |terms|. Derivatives in s by central differences of a primitive field with
/// step h (including A and phi); returns the relative residual.
template <class Law>
real entropy_identity(const Law& L, const primitive_data<Law::n>& w0, const primitive_data<Law::n>& dw, real A0,
                      real dA, real dphi, real h) {
  constexpr std::size_t n = Law::n;
  constexpr std::size_t m = Law::m;
  auto at = [&](real t) {
    primitive_data<n> w{};
    for (std::size_t k = 0; k < n; ++k) {
      w.alpha[k] = w0.alpha[k] + t * dw.alpha[k];
      w.rho[k] = w0.rho[k] + t * dw.rho[k];
      w.u[k] = w0.u[k] + t * dw.u[k];
      w.p[k] = w0.p[k] + t * dw.p[k];
    }
    return w;
  };
  auto q_at = [&](real t) { return to_conservative(L.eos, at(t), A0 + t * dA); };
  const auto qp = q_at(h), qm = q_at(-h), q = q_at(0.0);
  const auto wp = to_primitive(L.eos, qp, A0 + h * dA), wm = to_primitive(L.eos, qm, A0 - h * dA);
  const auto w = to_primitive(L.eos, q, A0);
  const auto fp = flux(wp, qp), fm = flux(wm, qm);
  std::array<real, m> dq{};
  for (std::size_t i = 0; i < m; ++i) dq[i] = (qp[i] - qm[i]) / (2 * h);
  const auto B = nonconservative(w, q, dq, dA, dphi, L.options.dalton);
  const auto v = entropy_gradient(w);
  real lhs = 0, mag = 0;
  for (std::size_t i = 0; i < m; ++i) {
    const real term = v[i] * ((fp[i] - fm[i]) / (2 * h) + B[i]);
    lhs += term;
    mag += std::abs(term);
  }
  const real dF = (entropy_flux(wp) - entropy_flux(wm)) / (2 * h);
  return (lhs - dF) / mag;
}

}  // namespace

STDG_TEST(pde_entropy_identity_needs_the_dalton_forces) {
  // T2 Prop. 3.6 (decision M5): for smooth solutions grad S . (d_s f + B d_s (q, A, phi)) equals
  // d_s F_S with the mixing entropy, including area change and gravity, iff the pairwise
  // Dalton forces are present (n >= 3). Measured with central differences in s: the residual
  // is O(h^2) with the forces and O(1) without.
  auto run = [](auto L, const char* name, unsigned long long seed) {
    constexpr std::size_t n = std::remove_cvref_t<decltype(L)>::n;
    rng r{seed};
    real e1 = 0, e2 = 0, off = 1e300;
    for (int it = 0; it < 30; ++it) {
      const primitive_data<n> w0 = random_state<n>(r);
      primitive_data<n> dw{};
      real sum = 0;
      for (std::size_t k = 0; k < n; ++k) {
        dw.alpha[k] = k == 0 ? 0.0 : w0.alpha[k] * r(-1, 1);
        sum += dw.alpha[k];
        dw.rho[k] = w0.rho[k] * r(-1, 1);
        dw.u[k] = 10 * r(-1, 1);
        dw.p[k] = w0.p[k] * r(-1, 1);
      }
      (void)sum;
      const real A0 = r(0.5, 2.0), dA = r(-1, 1), dphi = r(-10, 10);
      L.options.dalton = true;
      e1 = std::max(e1, std::abs(entropy_identity(L, w0, dw, A0, dA, dphi, 2e-4)));
      e2 = std::max(e2, std::abs(entropy_identity(L, w0, dw, A0, dA, dphi, 1e-4)));
      if (n >= 3) {
        L.options.dalton = false;
        off = std::min(off, std::abs(entropy_identity(L, w0, dw, A0, dA, dphi, 1e-4)));
      }
    }
    std::printf("  %s: residual %.2e (h = 2e-4), %.2e (h = 1e-4), order %.2f", name, e1, e2, std::log2(e1 / e2));
    if (n >= 3) std::printf("; without Dalton forces >= %.2e", off);
    std::printf("\n");
    // central differences: error h^2/6 f'''/f with h = 1e-4 and relative third derivatives O(10)
    STDG_CHECK(e2 <= 1e-6);
    STDG_CHECK(e1 / e2 > 3.0 && e1 / e2 < 5.0);
    if (n >= 3) STDG_CHECK(off > 1e3 * e2);
  };
  run(make_law2(), "n = 2", 101);
  run(make_law3(), "n = 3", 102);
  run(make_law4(), "n = 4", 103);
}

int main() { return stdg::test::run_all(); }
