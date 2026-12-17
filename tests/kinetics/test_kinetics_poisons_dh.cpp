// Poisons, decay heat and reactivity feedback through the bordered coupling (T4 sections 3, 4,
// 5.4, 7). WP L2b-PK (#57).
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>

#include "pke_common.hpp"
#include "stdg/kinetics/lumped_fuel.hpp"
#include "stdg/kinetics/poison_data.hpp"
#include "test_util.hpp"

using namespace pke;

namespace {
const std::string kDir = std::string(STDG_SOURCE_DIR) + "/data/decay_heat/";

/// March with an explicit list of slab end times.
template <std::size_t N>
bool march_times(PointKineticsMarch<N>& mar, const std::vector<real>& t_end) {
  for (const real t : t_end)
    if (!mar.advance(t - mar.time())) return false;
  return true;
}

std::vector<real> geometric(real t0, real t1, real first, real ratio) {
  std::vector<real> t;
  real h = first, s = t0;
  while (s < t1) {
    s = std::min(t1, s + h);
    t.push_back(s);
    h *= ratio;
  }
  return t;
}

/// Maximum over the slabs of variable v: sampled polynomial plus golden refinement.
template <std::size_t N>
std::pair<real, real> slab_max(const std::vector<SlabRecord>& rec, index_t v) {
  real best = -1e300, tb = 0;
  for (const auto& r : rec) {
    const std::span<const real> c(r.Y.data() + static_cast<std::size_t>(v) * (N + 1), N + 1);
    auto f = [&](real xi) { return cheb::eval(c, xi); };
    int kb = 0;
    real fb = -1e300;
    for (int k = 0; k <= 200; ++k) {
      const real v2 = f(-1 + k / 100.0);
      if (v2 > fb) { fb = v2; kb = k; }
    }
    real a = -1 + std::max(kb - 1, 0) / 100.0, b = -1 + std::min(kb + 1, 200) / 100.0;
    const real g = 0.6180339887498949;
    for (int it = 0; it < 100; ++it) {
      const real x1 = b - g * (b - a), x2 = a + g * (b - a);
      (f(x1) > f(x2) ? b : a) = (f(x1) > f(x2) ? x2 : x1);
    }
    const real xm = 0.5 * (a + b);
    if (f(xm) > best) {
      best = f(xm);
      tb = r.t0 + 0.5 * r.h * (xm + 1);
    }
  }
  return {tb, best};
}

}  // namespace

// Xe-135 after shutdown from equilibrium with the amplitude prescribed as n = 0 (T4 Prop. 4.1(3)):
// slab-end order 2N+1 against the closed form; peak time against the closed form t* and the
// published behaviour. ENDF/B-VIII.0 U-235 constants, one-group flux 5e13 /cm^2/s with the
// 2200 m/s sigma (illustrative).
STDG_TEST(xenon_after_shutdown_closed_form) {
  KineticsModel m;
  m.dn = keepin(2e-5);
  m.poisons = PoisonData::endfb80_u235(5e13, endfb80::sigma_c_2200_Xe135, endfb80::sigma_c_2200_Sm149);
  const PoisonData& P = *m.poisons;
  const auto y0 = m.steady_state(1.0);
  const Layout L = m.layout();
  const real i0 = y0[static_cast<std::size_t>(L.iota())], x0 = y0[static_cast<std::size_t>(L.chi())];
  const real p0 = y0[static_cast<std::size_t>(L.pi())], s0 = y0[static_cast<std::size_t>(L.sigma())];
  auto chi = [&](real t) {
    return x0 * std::exp(-P.lambda_X * t) +
           P.lambda_I * i0 / (P.lambda_I - P.lambda_X) * (std::exp(-P.lambda_X * t) - std::exp(-P.lambda_I * t));
  };
  const real C = P.lambda_I * i0 / (P.lambda_X - P.lambda_I);
  const real tstar = std::log(P.lambda_I * C / (P.lambda_X * (C - x0))) / (P.lambda_I - P.lambda_X);
  const real tlim = std::log(P.lambda_I / P.lambda_X) / (P.lambda_I - P.lambda_X);
  std::printf("  equilibrium Xe worth %.0f pcm, peak/eq %.3f at t* = %.3f h (high-flux limit %.3f h)\n",
              -1e5 * x0, chi(tstar) / x0, tstar / 3600, tlim / 3600);
  // DOE-HDBK-1019/2-93 (Nuclear Physics and Reactor Theory, Vol. 2, Module 3, "Xenon-135 Response
  // to Reactor Shutdown"): the Xe-135 peak occurs about 10 h after shutdown from full power; the
  // peak time grows with the flux towards ln(lambda_I/lambda_X)/(lambda_I - lambda_X).
  STDG_CHECK(tstar > 8 * 3600.0 && tstar < tlim && tlim < 11.2 * 3600);

  const real T = 72 * 3600.0;
  auto run = [&](auto tag, std::initializer_list<int> Ks) {
    constexpr std::size_t N = decltype(tag)::value;
    std::vector<double> err;
    for (const int K : Ks) {
      std::vector<SlabRecord> rec;
      const auto y = march_uniform<N>(m, [](real) { return 0.0; }, y0, T, K, true, &rec, [](real) { return 0.0; });
      STDG_CHECK(!y.empty());
      if (y.empty()) return;
      real e = 0;
      for (const auto& r : rec) e = std::max(e, std::abs(r.y_end[static_cast<std::size_t>(L.chi())] - chi(r.t0 + r.h)) / x0);
      err.push_back(e);
      // Sm-149: sigma -> sigma_0 + pi_0 (1 - e^{-lambda_P t})
      const real se = s0 + p0 * (1 - std::exp(-P.lambda_P * T));
      STDG_CHECK_CLOSE(y[static_cast<std::size_t>(L.sigma())], se, 1e-3 * se);
      if (K == *std::prev(Ks.end())) {
        KineticsSlab<N> s(m, [](real) { return 0.0; });
        const auto [tp, xp] = slab_max<N>(rec, L.chi());
        std::printf("  N=%zu K=%d: DG peak at %.4f h (closed form %.4f h), peak %.6e (closed form %.6e)\n", N, K,
                    tp / 3600, tstar / 3600, xp, chi(tstar));
        // the slab interior is accurate to O(h^{N+1}) only (stage order): N >= 2 locates the
        // peak inside a 1.5 h slab to 1 %; N = 1 (linear in each slab) puts it on a slab end
        if (N >= 2) {
          STDG_CHECK(std::abs(tp - tstar) < 0.01 * tstar);
          STDG_CHECK(std::abs(xp - chi(tstar)) < 1e-4 * xp);
        }
      }
    }
    std::printf("  Xe N=%zu max slab-end error:", N);
    for (std::size_t k = 0; k < err.size(); ++k) std::printf(" %.2e", err[k]);
    std::printf("  rates:");
    for (std::size_t k = 1; k < err.size(); ++k) std::printf(" %.2f", rate(err[k - 1], err[k]));
    std::printf("\n");
    for (std::size_t k = 1; k < err.size(); ++k)
      if (err[k] > 1e-12) STDG_CHECK(rate(err[k - 1], err[k]) > 2.0 * N + 1 - 0.3);
  };
  run(std::integral_constant<std::size_t, 1>{}, {12, 24, 48, 96});
  run(std::integral_constant<std::size_t, 2>{}, {6, 12, 24, 48});
}

// Full scram from Xe/Sm equilibrium with point kinetics solved (nonlinear burn-up terms), against
// a long-double 4-stage Gauss-Legendre IRK of the same ODEs on the same time grid.
STDG_TEST(scram_with_poisons_vs_gauss_irk) {
  KineticsModel m;
  m.dn = keepin(2e-5);
  m.poisons = PoisonData::endfb80_u235(5e13, endfb80::sigma_c_2200_Xe135, endfb80::sigma_c_2200_Sm149);
  const PoisonData& P = *m.poisons;
  const auto y0 = m.steady_state(1.0);
  const Layout L = m.layout();
  const real rho0 = m.critical_rho_ext(y0), beta = m.dn.beta_total();
  auto rho = [=](real) { return rho0 - 10 * beta; };
  std::vector<real> times = geometric(0, 1800.0, 1e-4, 1.25);
  while (times.back() < 40 * 3600.0) times.push_back(times.back() + 1800.0);
  solver::Context ctx;
  PointKineticsMarch<2> mar(ctx, KineticsSlab<2>(m, rho));
  mar.set_state(0, y0);
  STDG_CHECK(march_times(mar, times));
  // reference
  const std::size_t n = y0.size();
  auto f = [&](ref::ld, const ref::Vec& y) {
    ref::Vec r(n, 0);
    ref::ld rt = rho0 - 10 * beta - P.w_X * y[static_cast<std::size_t>(L.chi())] - P.w_S * y[static_cast<std::size_t>(L.sigma())];
    r[0] = (rt - beta) * y[0];
    for (index_t g = 0; g < L.G; ++g) {
      const auto gi = static_cast<std::size_t>(g), d = static_cast<std::size_t>(L.d(g));
      r[0] += m.dn.lambda[gi] * y[d];
      r[d] = m.dn.beta[gi] * y[0] - m.dn.lambda[gi] * y[d];
    }
    r[0] /= m.dn.Lambda;
    const auto I = static_cast<std::size_t>(L.iota()), X = I + 1, Pm = I + 2, S = I + 3;
    r[I] = P.gamma_I / P.nu * P.Phi_X * y[0] - P.lambda_I * y[I];
    r[X] = P.gamma_X / P.nu * P.Phi_X * y[0] + P.lambda_I * y[I] - (P.lambda_X + P.Phi_X * y[0]) * y[X];
    r[Pm] = P.gamma_P / P.nu * P.Phi_S * y[0] - P.lambda_P * y[Pm];
    r[S] = P.lambda_P * y[Pm] - P.Phi_S * y[0] * y[S];
    return r;
  };
  auto jac = [&](ref::ld t, const ref::Vec& y) {  // central differences in long double (h ~ 1e-9)
    ref::Mat J(n * n);
    for (std::size_t c = 0; c < n; ++c) {
      ref::Vec yp = y, ym = y;
      const ref::ld d = 1e-9L * (std::abs(y[c]) + 1e-12L);
      yp[c] += d;
      ym[c] -= d;
      const ref::Vec fp = f(t, yp), fm = f(t, ym);
      for (std::size_t r = 0; r < n; ++r) J[r * n + c] = (fp[r] - fm[r]) / (2 * d);
    }
    return J;
  };
  const ref::GaussIRK irk(4);
  ref::Vec ye(y0.begin(), y0.end());
  real tp = 0;
  const auto& rec = mar.records();
  double emax_chi = 0, emax_sig = 0;
  for (std::size_t k = 0; k < times.size(); ++k) {
    // 4 IRK steps per slab
    for (int q = 0; q < 4; ++q) ye = irk.step(f, jac, tp + (times[k] - tp) * q / 4, ye, (times[k] - tp) / 4);
    tp = times[k];
    const auto& y = rec[k].y_end;
    emax_chi = std::max(emax_chi, static_cast<double>(std::abs(y[static_cast<std::size_t>(L.chi())] - ye[static_cast<std::size_t>(L.chi())]) / ye[static_cast<std::size_t>(L.chi())]));
    emax_sig = std::max(emax_sig, static_cast<double>(std::abs(y[static_cast<std::size_t>(L.sigma())] - ye[static_cast<std::size_t>(L.sigma())]) / ye[static_cast<std::size_t>(L.sigma())]));
  }
  std::printf("  scram -10 beta, %zu slabs (N=2): max rel. error vs IRK: chi %.2e, sigma %.2e; n(40 h) = %.3e\n",
              times.size(), emax_chi, emax_sig, mar.state()[0]);
  STDG_CHECK(emax_chi < 1e-6);
  STDG_CHECK(emax_sig < 1e-6);
  // peak of the coupled transient: slightly later/lower than the n = 0 closed form (burn-out during the
  // delayed-neutron tail), and still within the published window
  KineticsSlab<2> s(m, rho);
  const auto [tpk, xpk] = slab_max<2>(rec, L.chi());
  std::printf("  coupled scram: Xe peak at %.3f h, %.3f x equilibrium\n", tpk / 3600, xpk / y0[static_cast<std::size_t>(L.chi())]);
  STDG_CHECK(tpk > 8 * 3600.0 && tpk < 11.2 * 3600.0);
}

// Decay heat through the DG solver against the ENDF/B-VIII.0 summation table: a 1 ms irradiation
// at n = 1 (prescribed amplitude) followed by cooling. For cooling times t >= 100 s the power is
// F0 tau f(t) to within (tau/2)|f'/f| < 1e-5 relative. f is compared with the exact summation values
// within the per-decade fit error stated in the data file.
STDG_TEST(decay_heat_vs_summation_table) {
  const DecayHeatData d = load_decay_heat(kDir + "endfb80_U235_thermal.txt");
  KineticsModel m;
  m.dn = keepin(2e-5);
  DecayHeatOptions o;
  o.P0 = 1e9;
  o.fission_fractions = {{"U235", 1.0}};
  m.decay_heat = make_decay_heat_model(d, o);
  const real F0_P0 = m.decay_heat->F0 / m.decay_heat->P0;
  std::vector<real> y0(static_cast<std::size_t>(m.layout().size()), 0.0);
  const real tau = 1e-3;
  solver::Context ctx;
  KineticsSlab<3> s(m, [](real) { return 0.0; });
  s.set_prescribed_amplitude([](real) { return 1.0; });
  PointKineticsMarch<3> mar(ctx, std::move(s));
  mar.set_state(0, y0);
  STDG_CHECK(mar.advance(tau));
  mar.slab().set_prescribed_amplitude([](real) { return 0.0; });  // shutdown at a slab boundary
  // cooling slabs ending exactly on the CSV grid t = 0.1 * 2^k (+ tau), 8 slabs per octave
  std::ifstream csv(kDir + "endfb80_pulse_summation.csv");
  std::map<int, real> tab;
  for (std::string line; std::getline(csv, line);) {
    if (line.empty() || line[0] == '#' || line[0] == 't') continue;
    std::stringstream ss(line);
    std::string a, b;
    std::getline(ss, a, ',');
    std::getline(ss, b, ',');
    tab[static_cast<int>(std::lround(std::log2(std::stod(a) / 0.1)))] = std::stod(b);
  }
  const real MeV = 1.602176634e-13;
  const real fit_err_by_decade[10] = {3.2e-5, 4.4e-5, 4.6e-5, 3.1e-5, 8.5e-6, 1.4e-5, 1.6e-4, 2.0e-3, 2.5e-3, 1.1e-3};
  int checked = 0;
  double worst_excess = -1;
  real t = tau;
  for (int k = 1; k <= 33; ++k) {  // 0.2 s ... 8.6e8 s
    const real tk = 0.1 * std::exp2(k) + tau;
    for (int q = 1; q <= 8; ++q) {
      const real tq = t + (tk - t) * q / 8;
      STDG_CHECK(mar.advance(tq - mar.time()));
    }
    t = tk;
    const real tc = 0.1 * std::exp2(k);
    if (tc < 100) continue;
    const real pdh = mar.records().back().power_end - 0.0;  // n = 0: all power is decay power
    const real f_dg = pdh / (F0_P0 * tau) / MeV;
    const real rel = std::abs(f_dg - tab[k]) / tab[k];
    const int dec = static_cast<int>(std::floor(std::log10(tc)));
    const real allow = fit_err_by_decade[dec + 1] + 0.05 * std::pow(10.0, std::floor(std::log10(fit_err_by_decade[dec + 1]))) + 5e-7 + 1e-5;
    worst_excess = std::max(worst_excess, static_cast<double>(rel / allow));
    STDG_CHECK(rel <= allow);
    ++checked;
  }
  std::printf("  decay heat after a 1 ms burst: %d table points (100 s .. 8.6e8 s), worst error / allowance %.2f\n",
              checked, worst_excess);
  STDG_CHECK(checked >= 20);
}

// D39: the total decay power is enforced at the slab end in both modes. A start state whose
// decay-heat groups are negative (single groups are reported, not tested) has a negative total
// decay power at the end of every slab that is too short to repair it: the slab is halved five
// times and the march fails, naming the total decay power. With the sign enforcement off the
// same slab is accepted (the raw DG slab).
STDG_TEST(total_decay_power_is_enforced_in_both_modes) {
  const DecayHeatData d = load_decay_heat(kDir + "endfb80_U235_thermal.txt");
  KineticsModel m;
  m.dn = keepin(2e-5);
  DecayHeatOptions o;
  o.P0 = 1e9;
  o.fission_fractions = {{"U235", 1.0}};
  m.decay_heat = make_decay_heat_model(d, o);
  const Layout L = m.layout();
  auto y0 = m.steady_state(1.0);
  for (index_t j = 0; j < L.J; ++j) y0[static_cast<std::size_t>(L.group(j))] *= -10.0;
  for (const bool presc : {false, true}) {
    for (const bool halving : {true, false}) {
      solver::Context ctx;
      KineticsSlab<2> s(m, [](real) { return 0.0; });
      if (presc) s.set_prescribed_amplitude([](real) { return 1.0; });
      MarchOptions mo;
      mo.sign_halving = halving;
      PointKineticsMarch<2> mar(ctx, std::move(s), mo);
      mar.set_state(0, y0);
      const bool ok = mar.advance(1e-3);
      std::printf("  %s amplitude, sign enforcement %s: %s%s\n", presc ? "prescribed" : "solved", halving ? "on" : "off",
                  ok ? "slab accepted" : "refused: ", ok ? "" : mar.last_failure().c_str());
      if (halving) {
        STDG_CHECK(!ok);
        STDG_CHECK(mar.last_failure_kind() == FailureKind::negative_slab_end);
        STDG_CHECK(mar.last_failure().find("total decay power") != std::string::npos);
      } else {
        STDG_CHECK(ok);
      }
    }
  }
}

// Decay heat after a finite irradiation (T4 3.5): DG with prescribed n against the closed form of
// the fitted groups, slab-end order 2N+1 (geometric slabs, refinement by halving every slab).
STDG_TEST(decay_heat_finite_irradiation_order) {
  const DecayHeatData d = load_decay_heat(kDir + "endfb80_PU239_thermal.txt");
  KineticsModel m;
  m.dn = keepin(2e-5);
  DecayHeatOptions o;
  o.P0 = 1e9;
  o.fission_fractions = {{"PU239", 1.0}};
  m.decay_heat = make_decay_heat_model(d, o);
  const auto& D = *m.decay_heat;
  const real Tirr = 1e5;
  auto exact = [&](real t) {  // P_dh / P0 at cooling time t
    real s = 0;
    for (std::size_t j = 0; j < D.a.size(); ++j)
      s += D.a[j] / D.lambda[j] * std::exp(-D.lambda[j] * t) * (-std::expm1(-D.lambda[j] * Tirr));
    return s;
  };
  auto run = [&](auto tag) {
    constexpr std::size_t N = decltype(tag)::value;
    std::vector<double> err;
    for (const int refine : {1, 2, 4, 8}) {
      solver::Context ctx;
      KineticsSlab<N> s(m, [](real) { return 0.0; });
      s.set_prescribed_amplitude([](real) { return 1.0; });
      PointKineticsMarch<N> mar(ctx, std::move(s));
      mar.set_state(0, std::vector<real>(static_cast<std::size_t>(m.layout().size()), 0.0));
      std::vector<real> grid;
      for (const real x : geometric(0, Tirr, 1e-2, 2.0)) grid.push_back(x);
      for (const real x : geometric(Tirr, Tirr + 1e8, 1e-2, 2.0)) grid.push_back(x);
      double e = 0;
      real t0 = 0;
      for (const real tg : grid) {
        if (t0 == Tirr) mar.slab().set_prescribed_amplitude([](real) { return 0.0; });
        for (int q = 1; q <= refine; ++q) STDG_CHECK(mar.advance(t0 + (tg - t0) * q / refine - mar.time()));
        t0 = tg;
        if (tg > Tirr + 1.0) {
          const real p = mar.records().back().power_end, pe = exact(tg - Tirr);
          e = std::max(e, std::abs(p - pe) / pe);
        }
      }
      err.push_back(e);
    }
    std::printf("  decay heat N=%zu, max rel. error over cooling 1 s..1e8 s:", N);
    for (const double e : err) std::printf(" %.2e", e);
    std::printf("  rates:");
    for (std::size_t k = 1; k < err.size(); ++k) std::printf(" %.2f", rate(err[k - 1], err[k]));
    std::printf("\n");
    for (std::size_t k = 1; k < err.size(); ++k)
      if (err[k] > 1e-11) STDG_CHECK(rate(err[k - 1], err[k]) > 2.0 * N + 1 - 0.4);
  };
  run(std::integral_constant<std::size_t, 1>{});
  run(std::integral_constant<std::size_t, 2>{});
}

// Non-polynomial Doppler feedback through the border (T4 5.4 table): rho = rho_ext - a_D
// (sqrt(1 + theta) - 1), theta' = a (n - 1) - b theta, monolithic KINSOL solve of [theta | kinetics]
// with the dense bordered Jacobian. Padded interpolation at 2N+1 CGL nodes keeps order 2N+1.
STDG_TEST(doppler_feedback_bordered_order) {
  KineticsModel m;
  m.dn = keepin(1e-2);
  const real aD = 0.02, a = 2.0, b = 0.5;
  std::vector<Feedback> fb = {{[aD](real z) { return -aD * (std::sqrt(1 + z) - 1); },
                               [aD](real z) { return -0.5 * aD / std::sqrt(1 + z); }, {}}};
  const auto y0 = m.steady_state(1.0);
  const real rho = 0.004, T = 20.0;
  // reference: Gauss IRK on (n, d, theta)
  const std::size_t n = y0.size() + 1;
  auto f = [&](ref::ld, const ref::Vec& y) {
    ref::Vec r(n, 0);
    const ref::ld th = y[n - 1];
    const ref::ld rt = rho - aD * (std::sqrt(1 + th) - 1);
    r[0] = (rt - m.dn.beta_total()) * y[0];
    for (std::size_t g = 0; g < 6; ++g) {
      r[0] += m.dn.lambda[g] * y[g + 1];
      r[g + 1] = m.dn.beta[g] * y[0] - m.dn.lambda[g] * y[g + 1];
    }
    r[0] /= m.dn.Lambda;
    r[n - 1] = a * (y[0] - 1) - b * th;
    return r;
  };
  auto jac = [&](ref::ld t, const ref::Vec& y) {
    ref::Mat J(n * n);
    for (std::size_t c = 0; c < n; ++c) {
      ref::Vec yp = y, ym = y;
      const ref::ld d = 1e-9L * (std::abs(y[c]) + 1e-6L);
      yp[c] += d;
      ym[c] -= d;
      const ref::Vec fp = f(t, yp), fm = f(t, ym);
      for (std::size_t r = 0; r < n; ++r) J[r * n + c] = (fp[r] - fm[r]) / (2 * d);
    }
    return J;
  };
  const ref::GaussIRK irk(4);
  ref::Vec ye(y0.begin(), y0.end());
  ye.push_back(0);
  // reference n at t_j = j T / 16 (the coarsest grids' slab ends are a subset)
  std::vector<ref::ld> nref(17, 1.0L);
  for (int k = 0; k < 4000; ++k) {
    ye = irk.step(f, jac, T * k / 4000, ye, T / 4000);
    if ((k + 1) % 250 == 0) nref[static_cast<std::size_t>((k + 1) / 250)] = ye[0];
  }
  // max relative error of n over the slab ends at t_j, j = 1..K0 (K0 = coarsest K)
  auto grid_err = [&](int K, int K0, int k, real nv, double& e) {
    if ((k + 1) % (K / K0) != 0) return;
    const ref::ld r = nref[static_cast<std::size_t>((k + 1) / (K / K0) * (16 / K0))];
    e = std::max(e, static_cast<double>(std::abs(nv - r) / r));
  };
  auto run = [&](auto tag, std::initializer_list<int> Ks) {
    constexpr std::size_t N = decltype(tag)::value;
    std::vector<double> err, kin_dev;
    for (const int K : Ks) {
      solver::Context ctx;
      // (a) the discrete DG solution itself: test-side dense Newton on the bordered system, run
      // until the Newton update stops decreasing (no tolerance), so the error is the discretization
      // error alone
      {
        double e = 0;
        LumpedFuel<N> fuel(a, b, 0.0);
        PointKineticsMarch<N> mar(ctx, KineticsSlab<N>(m, [rho](real) { return rho; }, fb), {}, &fuel);
        mar.set_state(0, y0);
        for (int k = 0; k < K; ++k) {
          const real h = T / K, t0 = mar.time();
          mar.prepare_slab(h);
          const std::size_t nx = N + 1, nu = nx + static_cast<std::size_t>(mar.slab().size());
          std::vector<real> u(nu), res(nu);
          fuel.initial_guess(std::span<real>(u).subspan(0, nx));
          mar.slab().initial_guess(std::span<real>(u).subspan(nx));
          real prev = std::numeric_limits<real>::infinity();
          for (int it = 0; it < 60; ++it) {
            mar.residual(u, res);
            const auto J = mar.dense_jacobian(u);
            const ref::Vec du = ref::solve(ref::Mat(J.begin(), J.end()), ref::Vec(res.begin(), res.end()));
            real nrm = 0;
            for (std::size_t i = 0; i < nu; ++i) {
              u[i] -= static_cast<real>(du[i]);
              nrm = std::max(nrm, std::abs(static_cast<real>(du[i])) / (std::abs(u[i]) + 1));
            }
            if (nrm == 0 || (it >= 2 && nrm >= prev)) break;
            prev = nrm;
          }
          fuel.accept(std::span<const real>(u).subspan(0, nx));
          mar.set_state(t0 + h, mar.slab().end_values(std::span<const real>(u).subspan(nx)));
          grid_err(K, *Ks.begin(), k, mar.state()[0], e);
        }
        err.push_back(e);
      }
      // (b) the production path: KINSOL with default tolerances and the exact preconditioner
      LumpedFuel<N> fuel(a, b, 0.0);
      PointKineticsMarch<N> mar(ctx, KineticsSlab<N>(m, [rho](real) { return rho; }, fb), {}, &fuel);
      mar.set_state(0, y0);
      double ek = 0;
      for (int k = 0; k < K; ++k) {
        STDG_CHECK(mar.advance(T / K));
        grid_err(K, *Ks.begin(), k, mar.state()[0], ek);
      }
      kin_dev.push_back(ek);
      if (K == *Ks.begin()) {
        // bordered Jacobian (dense assembly) against central differences of the coupled residual
        mar.prepare_slab(T / K);
        std::vector<real> u(N + 1 + static_cast<std::size_t>(mar.slab().size()), 0.0), f0(u.size()), f1(u.size()), f2(u.size());
        std::mt19937 gen(1);
        std::uniform_real_distribution<real> U(-0.1, 0.1);
        for (std::size_t i = 0; i < u.size(); ++i) u[i] = U(gen) + (i == N + 1 ? 1.0 : 0.0);
        const auto J = mar.dense_jacobian(u);
        real e = 0, sc = 0;
        for (std::size_t c = 0; c < u.size(); ++c) {
          auto up = u, um = u;
          const real dd = 1e-6;
          up[c] += dd;
          um[c] -= dd;
          mar.residual(up, f1);
          mar.residual(um, f2);
          for (std::size_t r = 0; r < u.size(); ++r) {
            e = std::max(e, std::abs((f1[r] - f2[r]) / (2 * dd) - J[r * u.size() + c]));
            sc = std::max(sc, std::abs(J[r * u.size() + c]));
          }
        }
        std::printf("  bordered Jacobian vs central differences: %.2e (max entry %.2e)\n", e, sc);
        STDG_CHECK(e < 1e-8 * sc);
      }
    }
    std::printf("  Doppler N=%zu discrete-solution errors:", N);
    for (const double e : err) std::printf(" %.2e", e);
    std::printf("  rates:");
    for (std::size_t k = 1; k < err.size(); ++k) std::printf(" %.2f", rate(err[k - 1], err[k]));
    std::printf("\n  Doppler N=%zu KINSOL (default tolerances) errors:", N);
    for (const double e : kin_dev) std::printf(" %.2e", e);
    std::printf("\n");
    // the coarsest pair is pre-asymptotic (the prompt jump of the step is under-resolved there)
    for (std::size_t k = 2; k < err.size(); ++k) STDG_CHECK(rate(err[k - 1], err[k]) > 2.0 * N + 1 - 0.3);
    // the default-tolerance solve stays within the discretization error of the coarsest level
    for (const double e : kin_dev) STDG_CHECK(e < 2 * err.front());
  };
  run(std::integral_constant<std::size_t, 1>{}, {16, 32, 64, 128});
  run(std::integral_constant<std::size_t, 2>{}, {8, 16, 32, 64});
}

int main() { return stdg::test::run_all(); }
