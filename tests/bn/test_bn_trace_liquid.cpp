// Vanishing liquid and the trace-liquid lock (WP-BN, issue #80).
// Theory: T2 Prop. 2.8 (trace-carrier singularity of closure C1), Def. 2.9 (lock), (M4).

#include <limits>

#include "bn_test_util.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;

namespace {

constexpr real round_tol = 64 * eps;

/// n = 3 state of the T2 probe: liquid of 700 kg/m^3 with volume fraction a0, two gases
/// sharing the rest equally, at rest, gas pressures p and p - dp.
primitive_data<3> probe(real a0, real dp, real u0 = 0.0) {
  primitive_data<3> w{};
  w.alpha = {0.0, 0.5 * (1 - a0), 0.5 * (1 - a0)};
  w.rho = {700.0, 36.0, 42.0};
  w.u = {u0, 0.0, 0.0};
  w.p = {7.0e6, 7.0e6, 7.0e6 - dp};
  return w;
}

/// d_s q of a composition front d_s alpha_1 = -d_s alpha_2 = g at uniform rho, u, p (q is
/// linear in the volume fractions at fixed rho, u, p, so the difference quotient is exact).
template <class Law>
std::array<real, Law::m> front_gradient(const Law& L, const primitive_data<3>& w, real A, real g) {
  primitive_data<3> wp = w, wm = w;
  const real h = 1e-3 * std::min(w.alpha[1], w.alpha[2]);
  wp.alpha[1] += h;
  wp.alpha[2] -= h;
  wm.alpha[1] -= h;
  wm.alpha[2] += h;
  const auto qp = to_conservative(L.eos, wp, A), qm = to_conservative(L.eos, wm, A);
  std::array<real, Law::m> dq{};
  for (std::size_t i = 0; i < Law::m; ++i) dq[i] = g * (qp[i] - qm[i]) / (2 * h);
  return dq;
}

/// Rounding of the frozen-gradient rates relative to the liquid acceleration dp g/(alpha_0
/// rho_0): the difference quotient of front_gradient (relative step 1e-3) leaves a spurious
/// liquid gradient of relative size eps/1e-3, which the flux Jacobian multiplies by
/// rho_0 c_0^2 = gamma (p + p_inf) = 2.4e9 Pa instead of dp.
real front_tol(real dp) { return round_tol * (2.35 * 1.007e9 / dp) / 1e-3; }

/// d_t q = -(f'(q) d_s q + B(q) d_s q) at a frozen gradient.
template <class Law>
std::array<real, Law::m> rate(const Law& L, const std::array<real, Law::m>& q, const std::array<real, Law::m>& dq,
                              real A) {
  const auto J = L.flux_jacobian(q, {A, 0.0});
  const auto B = L.nonconservative(q, dq, {A, 0.0}, {0.0, 0.0});
  std::array<real, Law::m> r{};
  for (std::size_t i = 0; i < Law::m; ++i) {
    real s = B[i];
    for (std::size_t j = 0; j < Law::m; ++j) s += J[i][j] * dq[j];
    r[i] = -s;
  }
  return r;
}

/// Time derivative of the primitive variables for d_t q = r (exact, by dual numbers).
template <class Law>
state<euler::dual<1>, 3> primitive_rate(const Law& L, const std::array<real, Law::m>& q,
                                        const std::array<real, Law::m>& r, real A) {
  qvec<euler::dual<1>, 3> x{};
  for (std::size_t i = 0; i < Law::m; ++i) {
    x[i] = euler::dual<1>(q[i]);
    x[i].d[0] = r[i];
  }
  return to_primitive(L.eos, x, A);
}

}  // namespace

STDG_TEST(trace_liquid_acceleration_grows_like_one_over_alpha) {
  // T2 Prop. 2.8(a) and the probe of t2_traceliquid.py Sect. 1: p_2 - p_3 = 1e5 Pa, g = 1/m:
  // the liquid acceleration is -(p_2 - p_3) g / (alpha_0 rho_0) = -1.43e4 ... -1.43e10 m/s^2
  // for alpha_0 = 1e-2 ... 1e-8 with rho_0 = 700 kg/m^3; the gases are not accelerated.
  law3 L = make_law3();
  L.options.dalton = false;  // the probe isolates the C1 term (no composition force)
  const real A = 1.0, g = 1.0, dp = 1.0e5;
  real worst = 0, worst_gas = 0;
  for (real a0 : {1e-2, 1e-4, 1e-6, 1e-8}) {
    const auto w = probe(a0, dp);
    const auto q = to_conservative(L.eos, w, A);
    STDG_CHECK(L.admissible(q, {A, 0.0}));
    const auto r = rate(L, q, front_gradient(L, w, A, g), A);
    const auto dw = primitive_rate(L, q, r, A);
    const real acc = dw.ph[0].u.d[0];
    const real exact = -dp * g / (a0 * 700.0);
    std::printf("  alpha_0 = %.0e: liquid acceleration %.4e m/s^2 (formula %.4e), gases %.1e, %.1e\n", a0, acc,
                exact, dw.ph[1].u.d[0], dw.ph[2].u.d[0]);
    worst = std::max(worst, std::abs(acc / exact - 1));
    worst_gas = std::max({worst_gas, std::abs(dw.ph[1].u.d[0] / exact), std::abs(dw.ph[2].u.d[0] / exact)});
  }
  STDG_CHECK(worst <= front_tol(dp));
  STDG_CHECK(worst_gas <= front_tol(dp));
  // the documented number of the probe
  const auto w = probe(1e-2, dp);
  const auto q = to_conservative(L.eos, w, A);
  const real acc = primitive_rate(L, q, rate(L, q, front_gradient(L, w, A, g), A), A).ph[0].u.d[0];
  STDG_CHECK(std::abs(acc / -1.43e4 - 1) < 5e-3);  // three printed digits of T2
}

STDG_TEST(trace_liquid_mode_frequency) {
  // T2 Prop. 2.8(b): at the front the liquid velocity and p_2 - p_3 form an undamped
  // oscillator, d_t u_0 = -g d(p_2 - p_3)/(alpha_0 rho_0) and
  // d_t (p_2 - p_3) = g (rho_2 c_2^2/alpha_2 + rho_3 c_3^2/alpha_3) u_0; both coefficients are
  // measured from the kernels and their product compared with trace_liquid_frequency.
  law3 L = make_law3();
  L.options.dalton = false;
  const real A = 1.0, g = 1.0 / 0.15;
  real worst = 0;
  for (real a0 : {1e-2, 1e-4, 1e-6}) {
    const real dp = 1.0e3, du = 1e-3;  // both responses are linear
    // coefficient 1: response of u_0 to a gas pressure difference
    const auto w1 = probe(a0, dp);
    const auto q1 = to_conservative(L.eos, w1, A);
    const real c1 = primitive_rate(L, q1, rate(L, q1, front_gradient(L, w1, A, g), A), A).ph[0].u.d[0] / dp;
    // coefficient 2: response of p_2 - p_3 to a liquid velocity
    const auto w2 = probe(a0, 0.0, du);
    const auto q2 = to_conservative(L.eos, w2, A);
    const auto d2 = primitive_rate(L, q2, rate(L, q2, front_gradient(L, w2, A, g), A), A);
    const real c2 = (d2.ph[1].p.d[0] - d2.ph[2].p.d[0]) / du;
    const real omega = std::sqrt(-c1 * c2);
    const real formula = trace_liquid_frequency(to_primitive(L.eos, q2, A), g, a0);
    std::printf("  alpha_0 = %.0e: omega_tl = %.6e 1/s (formula %.6e)\n", a0, omega, formula);
    worst = std::max(worst, std::abs(omega / formula - 1));
  }
  STDG_CHECK(worst <= front_tol(1.0e3));
}

STDG_TEST(lock_weight_is_positive_and_smooth) {
  // omega(alpha_0) of T2 Def. 2.9: positive for every real alpha_0 once alpha_min > 0
  // (Newton iterates may leave [0, 1]), decreasing, about alpha_star/alpha_0 for trace liquid
  // and exponentially small in bulk liquid.
  const real as = 1e-2, am = 1e-8;
  real prev = std::numeric_limits<real>::infinity();
  bool ok = true;
  for (real a0 : {-1e-3, -1e-8, 0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 0.5, 1.0}) {
    const real w = lock_weight(a0, as, am);
    ok = ok && std::isfinite(w) && w > 0 && w < prev;
    prev = w;
  }
  STDG_CHECK(ok);
  STDG_CHECK(std::abs(lock_weight(1e-5, as, am) / (as / 1e-5 * std::exp(-1e-3)) - 1) < 1e-5);  // alpha_min/alpha_0 = 1e-3 squared
  STDG_CHECK(lock_weight(0.5, as, am) < 1e-20);
  // derivative by dual numbers against complex step (smooth through alpha_0 = 0)
  real worst = 0;
  for (real a0 : {-1e-8, 0.0, 1e-8, 1e-4}) {
    euler::dual<1> x(a0);
    x.d[0] = 1.0;
    const real d = lock_weight(x, as, am).d[0];
    const real h = 1e-30;
    const real c = lock_weight(cplx(a0, h), as, am).imag() / h;
    worst = std::max(worst, std::abs(d / c - 1));
  }
  STDG_CHECK(worst <= round_tol);
}

STDG_TEST(lock_equalizes_gas_pressures_and_velocities_at_its_rate) {
  // T2 Def. 2.9: with the lock alone, a gas-gas velocity difference decays exactly at
  // omega/tau_star, and a gas-gas pressure difference at omega/tau_star up to terms of the
  // order of the pressure difference itself (measured order 1).
  law3 L = make_law3();
  const real A = 1.3, tau = 1e-4;
  L.relax.lock_off = false;
  L.relax.tau_star = tau;
  L.relax.alpha_min = 1e-8;
  real worst_u = 0;
  std::array<real, 2> err{};
  for (real a0 : {1e-2, 1e-4, 1e-6}) {
    // omega at the alpha_0 the kernel sees (1 - alpha_1 - alpha_2, rounded)
    const real omega = lock_weight(to_primitive(L.eos, to_conservative(L.eos, probe(a0, 0.0), A), A).ph[0].alpha,
                                   L.relax.alpha_star, L.relax.alpha_min);
    {
      primitive_data<3> w = probe(a0, 0.0);
      w.u = {1.0, 4.0, -3.0};
      const auto q = to_conservative(L.eos, w, A);
      const auto d = primitive_rate(L, q, L.source(q, {A, 0.0}), A);
      const real decay = -(d.ph[1].u.d[0] - d.ph[2].u.d[0]) / (w.u[1] - w.u[2]);
      worst_u = std::max({worst_u, std::abs(decay * tau / omega - 1), std::abs(d.ph[0].u.d[0])});
    }
    std::size_t i = 0;
    for (real dp : {2.0e4, 1.0e4}) {
      const auto q = to_conservative(L.eos, probe(a0, dp), A);
      const auto d = primitive_rate(L, q, L.source(q, {A, 0.0}), A);
      const real decay = -(d.ph[1].p.d[0] - d.ph[2].p.d[0]) / dp;
      err[i] = std::max(err[i], std::abs(decay * tau / omega - 1));
      ++i;
    }
  }
  std::printf("  velocity decay rate vs omega/tau_star: %.1e; pressure: %.2e (dp = 2e4 Pa), %.2e (1e4 Pa), order %.2f\n",
              worst_u, err[0], err[1], std::log2(err[0] / err[1]));
  STDG_CHECK(worst_u <= round_tol);
  STDG_CHECK(err[0] / err[1] > 1.9 && err[0] / err[1] < 2.1);
}

STDG_TEST(lock_bounds_the_trace_liquid_acceleration) {
  // Vanishing liquid: a gas-gas pressure imbalance of 1e5 Pa at a composition front. One
  // backward-Euler relaxation step of length tau_star, then the frozen-gradient liquid
  // acceleration:
  //  * without the lock the imbalance stays and the acceleration grows like 1/alpha_0;
  //  * with the lock the imbalance is reduced by 1/(1 + omega) (linear theory), so the
  //    acceleration is dp g/(rho_0 (alpha_0 + alpha_star exp(-alpha_0/alpha_star)))
  //    <= dp g/(alpha_star rho_0), because x + exp(-x) >= 1.
  // The linear theory holds up to the relative imbalance dp/p.
  law3 L = make_law3();
  L.options.dalton = false;
  const real A = 1.0, g = 1.0, dp = 1.0e5, tau = 1e-4;
  const real bound = dp * g / (1e-2 * 700.0);
  real worst_lock = 0, prev_free = 0, worst_theory = 0;
  bool grows = true;
  for (real a0 : {1e-2, 1e-3, 1e-4, 1e-5, 1e-6}) {
    const auto w = probe(a0, dp);
    const auto q0 = to_conservative(L.eos, w, A);
    std::array<real, 2> acc{}, imb{};
    for (std::size_t lock = 0; lock < 2; ++lock) {
      L.relax = no_lock<3>();
      if (lock == 1) {
        // alpha_min below the D19 default: this test is about the unfloored lock of Def. 2.9
        // (at the default, omega <= alpha_star/alpha_min caps the lock for alpha_0 ~ 1e-5).
        L.relax.lock_off = false;
        L.relax.tau_star = tau;
        L.relax.alpha_min = 1e-8;
      }
      std::array<real, law3::m> q1 = q0;
      STDG_CHECK(backward_euler(L, q0, A, tau, q1) > 0);
      STDG_CHECK(L.admissible(q1, {A, 0.0}));
      const auto w1 = to_primitive(L.eos, q1, A);
      primitive_data<3> pd{};
      for (std::size_t k = 0; k < 3; ++k) {
        pd.alpha[k] = w1.ph[k].alpha;
        pd.rho[k] = w1.ph[k].rho;
        pd.u[k] = w1.ph[k].u;
        pd.p[k] = w1.ph[k].p;
      }
      const auto r = rate(L, q1, front_gradient(L, pd, A, g), A);
      acc[lock] = primitive_rate(L, q1, r, A).ph[0].u.d[0];
      imb[lock] = w1.ph[1].p - w1.ph[2].p;
    }
    const real omega = lock_weight(a0, 1e-2, 1e-8);
    const real theory = -dp * g / (a0 * 700.0 * (1 + omega));
    std::printf("  alpha_0 = %.0e: p_2 - p_3 = %.3e Pa, %.3e m/s^2 without lock; %.3e Pa, %.4e m/s^2 with lock "
                "(linear theory %.4e)\n", a0, imb[0], acc[0], imb[1], acc[1], theory);
    grows = grows && std::abs(acc[0]) > 5 * prev_free;
    prev_free = std::abs(acc[0]);
    worst_lock = std::max(worst_lock, std::abs(acc[1]));
    worst_theory = std::max(worst_theory, std::abs(acc[1] / theory - 1));
  }
  std::printf("  bound dp g/(alpha_star rho_0) = %.4e m/s^2, largest locked acceleration %.4e m/s^2, "
              "deviation from the linear theory %.1e (dp/p = %.1e)\n", bound, worst_lock, worst_theory, dp / 7.0e6);
  STDG_CHECK(grows);
  STDG_CHECK(worst_theory <= dp / 7.0e6);
  STDG_CHECK(worst_lock <= bound * (1 + dp / 7.0e6));
}

STDG_TEST(kernels_stay_usable_for_vanishing_liquid) {
  // alpha_0 down to 1e-10 (and alpha_0 = alpha_min-sized): states admissible, fluxes,
  // products, sources with the lock, fluctuations and their Jacobians finite; the
  // fluctuation identity D^- + D^+ = df + N holds at the same relative accuracy as for bulk
  // liquid.
  law3 L = make_law3();
  L.relax.kappa_p = relaxation<3>::uniform(1e-4);
  L.relax.kappa_u = relaxation<3>::uniform(3e3);
  L.relax.kappa_t = relaxation<3>::uniform(2e5);
  L.relax.kappa_g = 5.0;
  L.relax.lock_off = false;
  L.relax.tau_star = 1e-4;
  L.relax.alpha_min = 1e-8;
  const std::array<real, 2> al{1.0, 0.0}, ar{1.2, 0.5};
  real worst = 0;
  for (real a0 : {1e-4, 1e-6, 1e-8, 1e-10}) {
    primitive_data<3> pl = probe(a0, 2.0e4, 3.0), pr = probe(2 * a0, -1.0e4, 2.0);
    pr.alpha[1] += 0.2;
    pr.alpha[2] -= 0.2;
    const auto ql = to_conservative(L.eos, pl, al[0]), qr = to_conservative(L.eos, pr, ar[0]);
    STDG_CHECK(L.admissible(ql, al) && L.admissible(qr, ar));
    STDG_CHECK(L.face_status(ql, qr, al, ar) != eos_status::invalid);
    const auto J = L.fluctuation_jacobian(ql, qr, al, ar);
    const auto S = L.source(ql, al);
    const auto SJ = L.source_jacobian(ql, al);
    bool finite = std::isfinite(max_abs(J.dm)) && std::isfinite(max_abs(J.dp)) && std::isfinite(max_abs(S));
    for (std::size_t i = 0; i < law3::m; ++i)
      finite = finite && std::isfinite(max_abs(J.dm_dql[i])) && std::isfinite(max_abs(J.dp_dqr[i])) &&
               std::isfinite(max_abs(SJ[i]));
    STDG_CHECK(finite);
    const auto wl = to_primitive(L.eos, ql, al[0]), wr = to_primitive(L.eos, qr, ar[0]);
    const auto N = path_integral(wl, wr, geometry{al[0], al[1]}, geometry{ar[0], ar[1]}, true);
    const auto fl = L.flux(ql, al), fr = L.flux(qr, ar);
    const auto sl = flux_magnitude(wl), sr = flux_magnitude(wr);
    for (std::size_t i = 0; i < law3::m; ++i)
      worst = std::max(worst, std::abs(J.dm[i] + J.dp[i] - (fr[i] - fl[i] + N[i])) / std::max(sl[i], sr[i]));
  }
  std::printf("  alpha_0 = 1e-4 ... 1e-10: |D- + D+ - (df + N)| = %.1e of the phase flux magnitude\n", worst);
  STDG_CHECK(worst <= round_tol);
}

STDG_TEST(scaled_lock_jacobian_norm) {
  // D27 (ADR 0027), "alpha_min as a conditioning parameter": lock rows contain terms
  // kappa = omega dt / tau_star times the others, with omega <= 2 alpha_star / alpha_min.
  // Printed: the scaled norm of the relaxation Jacobian of one backward-Euler step,
  //   || diag(1/U) dt dS/dq diag(U) ||_inf,   U = law::magnitude (the D17 magnitudes),
  // with the lock alone (no other relaxation), dt = tau_star, at the D19 default
  // alpha_min = u^(1/3) and at alpha_min = 1e-12 (the case of the earlier figure 5e11 in
  // docs/bn.md). The norm is kappa times a factor that grows like 1/abar (d omega / d alpha_0
  // ~ omega / abar enters the volume-fraction rows), so it saturates once alpha_0 is below
  // alpha_min. Asserted: omega <= 2 alpha_star/alpha_min for every alpha_0 (also <= 0), and at
  // the D19 default the norm at alpha_0 = 1e-10 equals that at 1e-8 to 1 % (saturated).
  law3 L = make_law3();
  L.options.dalton = false;
  L.relax.lock_off = false;
  const real tau = 1e-4, dt = tau, A = 1.0;
  L.relax.tau_star = tau;
  const real as = L.relax.alpha_star;
  for (real am : {std::cbrt(eps), 1e-12}) {
    L.relax.alpha_min = am;
    real worst_omega = 0;
    std::array<real, 5> norms{};
    std::size_t ia = 0;
    for (real a0 : {1e-2, 1e-4, 1e-6, 1e-8, 1e-10}) {
      primitive_data<3> w = probe(a0, 1.0e4);
      w.u = {0.5, 2.0, -1.0};
      const auto q = to_conservative(L.eos, w, A);
      const std::array<real, 2> a{A, 0.0};
      const auto U = L.magnitude(q, a);
      const auto J = L.source_jacobian(q, a);
      real norm = 0;
      for (std::size_t i = 0; i < law3::m; ++i) {
        real row = 0;
        for (std::size_t j = 0; j < law3::m; ++j) row += std::abs(dt * J[i][j] * U[j] / U[i]);
        norm = std::max(norm, row);
      }
      const real omega = lock_weight(to_primitive(L.eos, q, A).ph[0].alpha, as, am);
      const real kappa = omega * dt / tau;
      std::printf("  alpha_min = %.2e, alpha_0 = %.0e: omega = %.3e (bound 2 alpha_star/alpha_min = %.3e), "
                  "kappa = omega dt/tau_star = %.3e, scaled norm = %.3e, norm/kappa = %.2f\n",
                  am, a0, omega, 2 * as / am, kappa, norm, norm / kappa);
      worst_omega = std::max(worst_omega, omega / (2 * as / am));
      norms[ia++] = norm;
    }
    for (real a0 : {-1.0, -1e-3, 0.0}) worst_omega = std::max(worst_omega, lock_weight(a0, as, am) / (2 * as / am));
    STDG_CHECK(worst_omega <= 1);
    if (am > 1e-8) STDG_CHECK(std::abs(norms[4] / norms[3] - 1) <= 0.01);
  }
}

int main() { return stdg::test::run_all(); }
