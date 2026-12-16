// WP-BN (issue #80): the n = 1 instance of the Baer-Nunziato kernels is the quasi-1D Euler
// model and must reproduce the stdg::euler kernels to rounding; and for n >= 2 with uniform
// volume fractions every phase is a quasi-1D Euler flow with area A alpha_k (T2 Prop. 6.1(a)).

#include <span>
#include <vector>

#include "bn_test_util.hpp"
#include "stdg/euler/euler.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;

namespace {
const euler::stiffened_gas euler_water{water.gamma, water.p_inf, water.q};
const euler::stiffened_gas euler_steam{steam.gamma, steam.p_inf, steam.q};

/// Round-off bound used for "equal to rounding": c * eps * scale. The kernels differ from
/// stdg::euler only in the order of a few operations (a Simpson mean instead of an average,
/// factors alpha = 1), far fewer than c = 64.
real tol(real scale) { return 64 * eps * scale; }
}  // namespace

STDG_TEST(pointwise_kernels_equal_euler) {
  const law1 L = make_law1();
  rng r;
  real worst = 0;
  for (int it = 0; it < 200; ++it) {
    const real A = r(0.5, 2.0), dA = r(-1, 1), dphi = r(-20, 20);
    const auto q = euler::to_conservative(euler_water, r(700, 900), r(-50, 50), 7e6 * r(0.5, 1.5), A);
    const auto we = euler::to_primitive(euler_water, q, A);
    const auto wb = to_primitive(L.eos, q, A);
    STDG_CHECK(wb.valid());
    STDG_CHECK(wb.ph[0].rho == we.rho && wb.ph[0].u == we.u && wb.ph[0].e == we.e);
    STDG_CHECK(wb.ph[0].p == we.p && wb.ph[0].c2 == we.c2 && wb.ph[0].kappa == we.kappa && wb.ph[0].eps == we.eps);
    const auto fe = euler::flux(q, we, A);
    const auto fb = L.flux(q, {A, 0.0});
    const auto ge = euler::nonconservative(q, we, dA, dphi);
    const auto gb = L.nonconservative(q, {}, {A, 0.0}, {dA, dphi});
    for (std::size_t i = 0; i < 3; ++i) {
      STDG_CHECK(fb[i] == fe[i]);
      STDG_CHECK(gb[i] == ge[i]);
    }
    STDG_CHECK(L.max_speed(q, {A, 0.0}) == euler::max_speed(euler_water, q, A));
    const auto Je = euler::flux_jacobian(euler_water, q, A);
    const auto Jb = L.flux_jacobian(q, {A, 0.0});
    for (std::size_t i = 0; i < 3; ++i)
      for (std::size_t j = 0; j < 3; ++j) worst = std::max(worst, std::abs(Jb[i][j] - Je[i][j]));
  }
  STDG_CHECK(worst == 0.0);
  STDG_CHECK(!law1::has_source && !law1::ncp_uses_dq && law1::m == 3);
}

STDG_TEST(fluctuations_equal_euler) {
  rng r;
  for (const auto kind : {euler::dissipation::roe, euler::dissipation::roe_lm, euler::dissipation::rusanov}) {
    law1 L = make_law1();
    L.options.face.kind = kind;
    L.options.face.mach_cutoff = kind == euler::dissipation::roe_lm ? 0.01 : 0.0;
    real worst = 0, worst_jac = 0;
    for (int it = 0; it < 300; ++it) {
      const euler::geometry gl{r(0.5, 2.0), r(-5, 5)}, gr{r(0.5, 2.0), r(-5, 5)};
      const real um = it % 3 == 0 ? r(-2000, 2000) : r(-50, 50);  // includes supersonic states
      const auto ql = euler::to_conservative(euler_water, r(700, 900), um + r(-5, 5), 7e6 * r(0.5, 1.5), gl.area);
      const auto qr = euler::to_conservative(euler_water, r(700, 900), um + r(-5, 5), 7e6 * r(0.5, 1.5), gr.area);
      const auto e = euler::fluctuation_jacobian(euler_water, ql, qr, gl, gr, L.options.face);
      const auto b = L.fluctuation_jacobian(ql, qr, {gl.area, gl.phi}, {gr.area, gr.phi});
      // Scale: the size of the terms that are summed (flux differences and dissipation).
      const auto fl = euler::flux(euler_water, ql, gl.area), fr = euler::flux(euler_water, qr, gr.area);
      for (std::size_t i = 0; i < 3; ++i) {
        const real scale = std::abs(fl[i]) + std::abs(fr[i]) + std::abs(e.dm[i]) + std::abs(e.dp[i]);
        worst = std::max({worst, std::abs(b.dm[i] - e.dm[i]) / scale, std::abs(b.dp[i] - e.dp[i]) / scale});
        for (std::size_t j = 0; j < 3; ++j) {
          const real sj = scale / std::abs(ql[j] != 0 ? ql[j] : 1.0);
          worst_jac = std::max({worst_jac, std::abs(b.dm_dql[i][j] - e.dm_dql[i][j]) / sj,
                                std::abs(b.dm_dqr[i][j] - e.dm_dqr[i][j]) / sj,
                                std::abs(b.dp_dql[i][j] - e.dp_dql[i][j]) / sj,
                                std::abs(b.dp_dqr[i][j] - e.dp_dqr[i][j]) / sj});
        }
      }
    }
    std::printf("  kind %d: fluctuation difference / scale = %.2e, Jacobian = %.2e (eps = %.2e)\n",
                static_cast<int>(kind), worst, worst_jac, eps);
    STDG_CHECK(worst <= tol(1.0));
    STDG_CHECK(worst_jac <= tol(1.0) * 64);
  }
}

STDG_TEST(element_kernels_equal_euler) {
  constexpr std::size_t N = 3;
  using EK = euler::element_kernel<N>;
  using BK = bn::element_kernel<N>;
  const law1 L = make_law1();
  rng r;
  euler::element_geometry<N> geo{};
  geo.area[0] = 1.3;
  geo.area[1] = 0.2;
  geo.area[2] = -0.05;
  geo.phi[1] = 3.0;
  geo.phi[2] = 0.7;
  geo.phi[3] = -0.2;
  // Smooth state: interpolant of a smooth primitive field (and a smooth direction).
  auto field = [&](real amp) {
    return interpolate_element<3, N>([&, amp](real xi, real tau) {
      const real A = cheb::typed::eval(geo.area, xi);
      return euler::to_conservative(euler_water, 800.0 + amp * 30 * std::sin(1.3 * xi + 0.4 * tau),
                                    20.0 + amp * 5 * std::cos(0.7 * xi - tau),
                                    7e6 * (1 + amp * 0.1 * std::sin(xi * tau + 0.3)), A);
    });
  };
  const std::vector<real> U = field(1.0);
  std::vector<real> dU = field(0.5), Ve(U.size()), Vb(U.size());
  for (std::size_t i = 0; i < U.size(); ++i) dU[i] -= U[i];
  STDG_CHECK(EK::volume_term(euler_water, U, geo, Ve) != eos_status::invalid);
  STDG_CHECK(BK::volume_term(L, U, geo, 0.37, Vb) != eos_status::invalid);
  real scale = 0, diff = 0;
  for (std::size_t i = 0; i < U.size(); ++i) {
    scale = std::max(scale, std::abs(Ve[i]));
    diff = std::max(diff, std::abs(Ve[i] - Vb[i]));
  }
  std::printf("  volume term: max difference %.2e, scale %.2e\n", diff, scale);
  STDG_CHECK(diff <= tol(scale));
  (void)EK::volume_tangent(euler_water, U, dU, geo, Ve);
  (void)BK::volume_tangent(L, U, dU, geo, 0.37, Vb);
  scale = diff = 0;
  for (std::size_t i = 0; i < U.size(); ++i) {
    scale = std::max(scale, std::abs(Ve[i]));
    diff = std::max(diff, std::abs(Ve[i] - Vb[i]));
  }
  std::printf("  volume tangent: max difference %.2e, scale %.2e\n", diff, scale);
  STDG_CHECK(diff <= tol(scale));

  const auto te = euler::xi_trace<N>(U, +1);
  const auto tb = BK::xi_trace<3>(U, +1);
  for (std::size_t c = 0; c < 3; ++c) STDG_CHECK(te[c] == tb[c]);
  // Face between this element (left) and another smooth state (right), with an area jump.
  const std::vector<real> U2 = field(0.8);
  const auto tr_e = euler::xi_trace<N>(U2, -1);
  const auto tr_b = BK::xi_trace<3>(U2, -1);
  const euler::geometry gl = euler::face_geometry(geo, +1), gr{euler::face_geometry(geo, -1).area, gl.phi};
  const auto fe = EK::face_fluctuations(euler_water, te, tr_e, gl, gr);
  const auto fb = BK::face_fluctuations(L, tb, tr_b, gl, gr);
  scale = diff = 0;
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t b = 0; b <= N; ++b) {
      scale = std::max({scale, std::abs(fe.dm[c][b]), std::abs(fe.dp[c][b])});
      diff = std::max({diff, std::abs(fe.dm[c][b] - fb.dm[c][b]), std::abs(fe.dp[c][b] - fb.dp[c][b])});
    }
  std::printf("  face series: max difference %.2e, scale %.2e\n", diff, scale);
  STDG_CHECK(fe.status != eos_status::invalid && fb.status == fe.status && scale > 0);
  STDG_CHECK(diff <= tol(scale));
  std::vector<real> le(U.size(), 0.0), lb(U.size(), 0.0);
  euler::lift_right_face<N>(fe.dm, le);
  BK::lift_face<3>(fe.dm, +1, lb);
  for (std::size_t i = 0; i < U.size(); ++i) STDG_CHECK(le[i] == lb[i]);
}

STDG_TEST(uniform_volume_fractions_decouple_into_euler) {
  // T2 Prop. 6.1(a): with d alpha = 0 and no relaxation, phase k is quasi-1D Euler in the
  // area A alpha_k. Checked for the flux, the non-conservative product and the fluctuations
  // (the face states have equal volume fractions).
  const law2 L = make_law2();
  const std::array<euler::stiffened_gas, 2> ee{euler_water, euler_steam};
  rng r;
  real worst = 0;
  for (int it = 0; it < 200; ++it) {
    const euler::geometry gl{r(0.5, 2.0), r(-5, 5)}, gr{r(0.5, 2.0), r(-5, 5)};
    primitive_data<2> a = random_data<2>(r), b = random_data<2>(r);
    b.alpha = a.alpha;
    const auto ql = to_conservative(L.eos, a, gl.area), qr = to_conservative(L.eos, b, gr.area);
    const auto f = L.fluctuations(ql, qr, {gl.area, gl.phi}, {gr.area, gr.phi});
    const real al[2] = {1.0 - a.alpha[1], a.alpha[1]};
    STDG_CHECK(f.dm[0] == 0.0 && f.dp[0] == 0.0);  // alpha row: no jump
    for (std::size_t k = 0; k < 2; ++k) {
      const euler::geometry el{gl.area * al[k], gl.phi}, er{gr.area * al[k], gr.phi};
      const euler::vec3<real> eql{ql[1 + 3 * k], ql[2 + 3 * k], ql[3 + 3 * k]};
      const euler::vec3<real> eqr{qr[1 + 3 * k], qr[2 + 3 * k], qr[3 + 3 * k]};
      const auto e = euler::fluctuations(ee[k], eql, eqr, el, er);
      const auto fl = euler::flux(ee[k], eql, el.area), fr = euler::flux(ee[k], eqr, er.area);
      for (std::size_t i = 0; i < 3; ++i) {
        const real scale = std::abs(fl[i]) + std::abs(fr[i]) + std::abs(e.dm[i]) + std::abs(e.dp[i]);
        worst = std::max({worst, std::abs(f.dm[1 + 3 * k + i] - e.dm[i]) / scale,
                          std::abs(f.dp[1 + 3 * k + i] - e.dp[i]) / scale});
      }
    }
  }
  std::printf("  two-phase, uniform alpha: fluctuation difference / scale = %.2e\n", worst);
  STDG_CHECK(worst <= tol(1.0));
}

int main() { return stdg::test::run_all(); }
