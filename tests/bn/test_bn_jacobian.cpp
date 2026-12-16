// WP-BN (issue #80): exact Jacobians (dual numbers with analytic EOS partials) against
// complex-step derivatives of the same kernels evaluated with std::complex and the generic
// EOS evaluation, for n = 2, 3, 4; EOS consistency; entropy gradient (T2 Lemma 9.1).

#include "bn_test_util.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;

namespace {

/// Bound for "complex step equals dual to rounding", relative to the directional
/// derivatives of each row: 1e5 unit round-offs. The factor covers the cancellation in the
/// stiffened-gas liquid (p = (gamma - 1) rho (e - q) - gamma p_inf with gamma p_inf / p of
/// order 300) and in differences of nearly equal face states, times the number of operations.
/// A wrong derivative is wrong by O(1).
constexpr real jac_tol = 1e5 * eps;

template <class Law>
relaxation<Law::n> full_relaxation() {
  constexpr std::size_t n = Law::n;
  relaxation<n> r{};
  r.kappa_p = relaxation<n>::uniform(1e-4);
  r.kappa_u = relaxation<n>::uniform(3e3);
  r.kappa_t = relaxation<n>::uniform(2e5);
  r.kappa_g = 5.0;
  r.diffusivity = relaxation<n>::uniform(1e-5);
  r.tau_star = 1e-4;
  r.alpha_min = 1e-8;
  return r;
}

template <class Law>
void check_law(Law L, const char* name, unsigned long long seed) {
  constexpr std::size_t n = Law::n;
  constexpr std::size_t m = Law::m;
  L.relax = full_relaxation<Law>();
  rng r{seed};
  real e_flux = 0, e_ncp = 0, e_src = 0, e_fl = 0, e_ent = 0;
  for (int it = 0; it < 40; ++it) {
    const std::array<real, 2> al{r(0.5, 2.0), r(-5, 5)}, ar{r(0.5, 2.0), r(-5, 5)};
    const std::array<real, 2> da{r(-1, 1), r(-10, 10)};
    const auto ql = to_conservative(L.eos, random_state<n>(r), al[0]);
    const auto qr = to_conservative(L.eos, random_state<n>(r), ar[0]);
    std::array<real, m> dq{};
    for (std::size_t i = 0; i < m; ++i) dq[i] = ql[i] * r(-1, 1);
    STDG_CHECK(L.admissible(ql, al) && L.admissible(qr, ar));

    // flux
    {
      const auto J = L.flux_jacobian(ql, al);
      const auto C = complex_step<m, m>(
          [&](const std::array<cplx, m>& z) {
            eos_status st{};
            return L.template flux_t<cplx>(z, al, st);
          },
          ql);
      e_flux = std::max(e_flux, jacobian_diff(J, C, ql));
    }
    // non-conservative product: d/dq and d/d(dq)
    {
      const auto J = L.nonconservative_jacobian(ql, dq, al, da);
      const auto C1 = complex_step<m, m>(
          [&](const std::array<cplx, m>& z) {
            std::array<cplx, m> zd{};
            for (std::size_t i = 0; i < m; ++i) zd[i] = dq[i];
            eos_status st{};
            return L.template nonconservative_t<cplx>(z, zd, al, da, st);
          },
          ql);
      const auto C2 = complex_step<m, m>(
          [&](const std::array<cplx, m>& zd) {
            std::array<cplx, m> z{};
            for (std::size_t i = 0; i < m; ++i) z[i] = ql[i];
            eos_status st{};
            return L.template nonconservative_t<cplx>(z, zd, al, da, st);
          },
          dq);
      e_ncp = std::max({e_ncp, jacobian_diff(J.dq, C1, ql), jacobian_diff(J.ddq, C2, dq)});
    }
    // relaxation source
    {
      const auto J = L.source_jacobian(ql, al);
      const auto C = complex_step<m, m>(
          [&](const std::array<cplx, m>& z) {
            eos_status st{};
            return L.template source_t<cplx>(z, al, st);
          },
          ql);
      e_src = std::max(e_src, jacobian_diff(J, C, ql));
    }
    // fluctuations, all dissipation kinds
    for (const auto kind : {dissipation::roe, dissipation::roe_lm, dissipation::rusanov}) {
      L.options.face.kind = kind;
      const auto J = L.fluctuation_jacobian(ql, qr, al, ar);
      for (int side = 0; side < 2; ++side) {
        auto f = [&](const std::array<cplx, m>& z, bool minus) {
          std::array<cplx, m> zl{}, zr{};
          for (std::size_t i = 0; i < m; ++i) {
            zl[i] = ql[i];
            zr[i] = qr[i];
          }
          (side == 0 ? zl : zr) = z;
          const auto res = L.template fluctuations_t<cplx>(zl, zr, al, ar);
          return minus ? res.dm : res.dp;
        };
        const auto& x = side == 0 ? ql : qr;
        const auto Cm = complex_step<m, m>([&](const auto& z) { return f(z, true); }, x);
        const auto Cp = complex_step<m, m>([&](const auto& z) { return f(z, false); }, x);
        // D^- and D^+ are the two upwind parts of one central term: a row of one of them can
        // vanish identically, so both are compared on the scale of the larger.
        auto scale = row_scale(Cm, x);
        const auto sp = row_scale(Cp, x);
        for (std::size_t i = 0; i < m; ++i) scale[i] = std::max(scale[i], sp[i]);
        e_fl = std::max({e_fl, jacobian_diff(side == 0 ? J.dm_dql : J.dm_dqr, Cm, x, scale),
                         jacobian_diff(side == 0 ? J.dp_dql : J.dp_dqr, Cp, x, scale)});
      }
    }
    L.options.face.kind = dissipation::roe;
    // entropy gradient: Lemma 9.1 with the mixing term, against the complex step of S(q)
    {
      const auto v = entropy_gradient(to_primitive(L.eos, ql, al[0]));
      const auto C = complex_step<1, m>(
          [&](const std::array<cplx, m>& z) {
            return std::array<cplx, 1>{entropy(to_primitive(L.eos, z, al[0]))};
          },
          ql);
      real scale = 0;
      for (std::size_t i = 0; i < m; ++i) scale = std::max(scale, std::abs(v[i] * ql[i]));
      for (std::size_t i = 0; i < m; ++i) e_ent = std::max(e_ent, std::abs((v[i] - C[0][i]) * ql[i]) / scale);
    }
  }
  std::printf("  %s: flux %.1e, ncp %.1e, source %.1e, fluctuations %.1e, entropy gradient %.1e\n", name, e_flux,
              e_ncp, e_src, e_fl, e_ent);
  STDG_CHECK(e_flux <= jac_tol);
  STDG_CHECK(e_ncp <= jac_tol);
  STDG_CHECK(e_src <= jac_tol);
  STDG_CHECK(e_fl <= jac_tol);
  STDG_CHECK(e_ent <= jac_tol);
}

}  // namespace

STDG_TEST(eos_is_thermodynamically_consistent) {
  // s_e = 1/T, s_rho = -p/(rho^2 T); analytic partials of p and T; ideal-gas law of N2.
  rng r;
  real worst = 0;
  for (const stiffened_gas& g : {water, steam, nitrogen(), gas4})
    for (int it = 0; it < 50; ++it) {
      const real rho = g.p_inf > 0 ? r(700, 900) : r(5, 60), p = 7e6 * r(0.3, 2);
      const real e = g.internal_energy(rho, p);
      const eos_point P = g.pressure(rho, e);
      const caloric_point c = g.caloric(rho, e);
      STDG_CHECK(P.status == eos_status::in_table && c.status == eos_status::in_table);
      const auto J = complex_step<3, 2>(
          [&](const std::array<cplx, 2>& z) {
            const auto t = g.generic(z[0], z[1]);
            return std::array<cplx, 3>{t.p, t.T, t.s};
          },
          std::array<real, 2>{rho, e});
      const real pr = std::abs(P.p_rho * rho) + std::abs(P.p_e * e);
      worst = std::max({worst, std::abs(J[0][0] - P.p_rho) * rho / pr, std::abs(J[0][1] - P.p_e) * e / pr,
                        std::abs(J[1][0] - c.T_rho) * rho / c.T, std::abs(J[1][1] - c.T_e) * e / (c.T_e * e),
                        std::abs(J[2][1] * c.T - 1.0), std::abs(J[2][0] + P.p / (rho * rho * c.T)) * rho * c.T / g.cv});
      if (g.p_inf == 0) worst = std::max(worst, std::abs(P.p - rho * g.gas_constant() * c.T) / P.p);
    }
  std::printf("  EOS consistency: %.1e\n", worst);
  STDG_CHECK(worst <= jac_tol);
  // Public data of nitrogen: R = R_u / W.
  STDG_CHECK_CLOSE(nitrogen().gas_constant(), 8.31446261815324 / 0.028014, 1e-12);
  STDG_CHECK(nitrogen().gamma == 1.4);
}

STDG_TEST(invalid_states_are_reported) {
  const law3 L = make_law3();
  rng r;
  const std::array<real, 2> a{1.0, 0.0};
  auto q = to_conservative(L.eos, random_state<3>(r), 1.0);
  STDG_CHECK(L.status(q, a) == eos_status::in_table);
  auto bad = q;
  bad[index_alpha(1)] = -0.1;  // negative volume fraction
  STDG_CHECK(L.status(bad, a) == eos_status::invalid);
  bad = q;
  bad[index_alpha(1)] = 0.7;
  bad[index_alpha(2)] = 0.4;  // alpha_0 < 0
  STDG_CHECK(L.status(bad, a) == eos_status::invalid);
  bad = q;
  bad[index_u(3, 2, 0)] = 0.0;  // vacuum
  STDG_CHECK(L.status(bad, a) == eos_status::invalid);
  bad = q;
  bad[index_u(3, 0, 2)] *= 0.5;  // liquid in tension, p_0 < 0: admissible (D19, D27 ruling 4)
  STDG_CHECK(L.status(bad, a) != eos_status::invalid && to_primitive(L.eos, bad, 1.0).ph[0].p < 0);
  {
    const auto w0 = to_primitive(L.eos, q, 1.0);
    bad = q;  // liquid energy below the EOS domain: p_0 + p_inf < 0
    bad[index_u(3, 0, 2)] = q[index_u(3, 0, 0)] *
                            (water.q + 0.9 * water.p_inf / w0.ph[0].rho + 0.5 * w0.ph[0].u * w0.ph[0].u);
    STDG_CHECK(L.status(bad, a) == eos_status::invalid);
  }
  bad = q;
  bad[index_u(3, 1, 1)] = std::numeric_limits<real>::quiet_NaN();
  STDG_CHECK(L.status(bad, a) == eos_status::invalid);
  STDG_CHECK(L.status(q, {-1.0, 0.0}) == eos_status::invalid);
  // Invalid states give zero outputs and an invalid face status.
  STDG_CHECK(max_abs(L.flux(bad, a)) == 0.0);
  const auto f = L.template fluctuations_t<real>(q, bad, a, a);
  STDG_CHECK(f.status == eos_status::invalid && max_abs(f.dm) == 0.0 && max_abs(f.dp) == 0.0);
  STDG_CHECK(L.face_status(q, bad, a, a) == eos_status::invalid);
  // Monitors and D17 magnitudes of a valid state.
  const auto w = to_primitive(L.eos, q, 1.0);
  const monitor mo = monitors(w);
  STDG_CHECK(mo.alpha_min > 0 && mo.interface_resonance > 0 && mo.sonic_resonance > 0);
  // D19 indicators with the relaxation input: declared alpha_min (default u^(1/3)), phases
  // below it, explicit lock-off (make_law3 switches the lock off).
  const monitor mr = monitors(w, L.relax);
  STDG_CHECK(mr.declared_alpha_min == std::cbrt(eps) && mr.phases_below_alpha_min == 0 && mr.lock_off);
  STDG_CHECK(relaxation_source(w, L.relax).lock_off);
  {
    auto wt = w;
    wt.ph[0].alpha = 1e-7;
    STDG_CHECK(monitors(wt, L.relax).phases_below_alpha_min == 1);
  }
  // Input errors (D27): alpha_min <= 0; n >= 3 without tau_star > 0 or lock_off; both set.
  auto throws = [&](relaxation<3> rel) {
    try {
      (void)relaxation_source(w, rel);
    } catch (const contract_violation&) {
      return true;
    }
    return false;
  };
  relaxation<3> rel{};
  STDG_CHECK(rel.alpha_min == std::cbrt(eps) && !rel.lock_off && rel.tau_star == 0);
  STDG_CHECK(throws(rel));  // n = 3, no tau_star, lock not switched off
  rel.tau_star = 1e-4;
  STDG_CHECK(!throws(rel));
  rel.alpha_min = 0;
  STDG_CHECK(throws(rel));
  rel.alpha_min = -1e-6;
  STDG_CHECK(throws(rel));
  rel.alpha_min = 1e-8;
  rel.lock_off = true;
  STDG_CHECK(throws(rel));  // lock_off together with tau_star > 0
  rel.tau_star = 0;
  STDG_CHECK(!throws(rel));
  relaxation<2> r2{};  // n = 2: no lock, tau_star not needed
  r2.alpha_min = 0;
  bool t2 = false;
  try {
    r2.validate();
  } catch (const contract_violation&) {
    t2 = true;
  }
  STDG_CHECK(t2);
  const auto U = L.unknown_magnitude(q, a);
  for (std::size_t k = 0; k < 3; ++k) {
    STDG_CHECK(U[index_u(3, k, 0)] == q[index_u(3, k, 0)]);
    STDG_CHECK_CLOSE(U[index_u(3, k, 2)], q[index_u(3, k, 0)] * w.ph[k].c2, 0.0);
  }
}

STDG_TEST(jacobians_two_phase) { check_law(make_law2(), "n = 2", 11); }
STDG_TEST(jacobians_three_phase) { check_law(make_law3(), "n = 3 (water, steam, N2)", 22); }
STDG_TEST(jacobians_four_phase) { check_law(make_law4(), "n = 4", 33); }

STDG_TEST(element_tangent_is_exact) {
  // volume_tangent against the complex-step-free identity V(U + h dU) - V(U - h dU) = 2 h V'(U) dU
  // up to O(h^2): measured order 2 in h (D16: an order, not a threshold).
  // N = 3 and gentle amplitudes: the stiffened-gas liquid pressure is a small difference of large
  // terms, so a coarse interpolant of the conserved variables can leave the admissible set.
  constexpr std::size_t N = 3;
  using BK = element_kernel<N>;
  law3 L = make_law3();
  L.relax = full_relaxation<law3>();
  element_geometry<N> geo{};
  geo.area[0] = 1.2;
  geo.area[1] = 0.1;
  geo.phi[1] = 2.0;
  geo.phi[2] = 0.5;
  auto field = [&](real amp) {
    return interpolate_element<law3::m, N>([&, amp](real xi, real tau) {
      primitive_data<3> w{};
      w.alpha = {0.0, 0.3 + amp * 0.05 * std::sin(xi + tau), 0.2 + amp * 0.04 * std::cos(2 * xi - tau)};
      w.rho = {800 + amp * 2 * std::sin(xi), 35 + amp * 3 * std::cos(xi + 0.3 * tau), 50 + amp * 4 * std::sin(tau)};
      w.u = {5 + amp * 0.5 * std::sin(xi - tau), 8 + amp * 2 * std::cos(xi), 6 + amp * std::sin(2 * xi)};
      w.p = {7e6 * (1 + amp * 0.02 * std::sin(xi)), 7e6 * (1 + amp * 0.03 * std::cos(tau)), 7.1e6};
      return to_conservative(L.eos, w, cheb::typed::eval(geo.area, xi));
    });
  };
  const std::vector<real> U = field(1.0);
  std::vector<real> dU = field(0.7);
  for (std::size_t i = 0; i < U.size(); ++i) dU[i] -= U[i];
  std::vector<real> T(U.size()), Vp(U.size()), Vm(U.size()), Up(U.size()), Um(U.size());
  STDG_CHECK(BK::volume_tangent(L, U, dU, geo, 0.4, T) != eos_status::invalid);
  std::array<real, 2> err{};
  const std::array<real, 2> hs{1e-2, 5e-3};
  for (std::size_t s = 0; s < 2; ++s) {
    for (std::size_t i = 0; i < U.size(); ++i) {
      Up[i] = U[i] + hs[s] * dU[i];
      Um[i] = U[i] - hs[s] * dU[i];
    }
    (void)BK::volume_term(L, Up, geo, 0.4, Vp);
    (void)BK::volume_term(L, Um, geo, 0.4, Vm);
    real scale = 0;
    for (std::size_t i = 0; i < U.size(); ++i) {
      scale = std::max(scale, std::abs(T[i]));
      err[s] = std::max(err[s], std::abs((Vp[i] - Vm[i]) / (2 * hs[s]) - T[i]));
    }
    err[s] /= scale;
  }
  const real order = std::log2(err[0] / err[1]);
  std::printf("  element tangent vs central differences: %.2e, %.2e, order %.2f\n", err[0], err[1], order);
  STDG_CHECK(order > 1.9 && order < 2.1);
}

int main() { return stdg::test::run_all(); }
