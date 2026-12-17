// The candidate-(A) water surrogate s(rho, e) (stdg::eos::surrogate_a) as the liquid phase of
// a three-phase Baer-Nunziato law, through stdg::bn::surrogate_phase (WP-BN, issue #80).
// The table is the test-only miniature fit of tests/eos/surrogate_a_fit.hpp (IF97 region 1,
// 10-20 MPa); steam and nitrogen are the stiffened-gas phases of the other tests.

#include <random>

#include "bn_test_util.hpp"
#include "eos/surrogate_a_fit.hpp"
#include "stdg/bn/surrogate_adapter.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;
using namespace stdg::eos::surrogate_a::testing;

namespace {
using law_s = law<surrogate_phase, stiffened_gas, stiffened_gas>;
}

STDG_TEST(surrogate_phase_matches_the_native_state) {
  const auto tb = make_liquid(2);
  const surrogate_phase eos(tb->view());
  std::mt19937 g(4);
  std::uniform_real_distribution<real> u(-0.9, 0.9);
  real worst = 0;
  for (int k = 0; k < 50; ++k) {
    const auto [rho, e] = patch_point(tb->patches[static_cast<std::size_t>(k) % 2], u(g), u(g));
    const auto n = eos.base().state<real>(rho, e);
    const auto t = thermo<real>(eos, rho, e);
    STDG_CHECK(t.status != eos_status::invalid);
    worst = std::max({worst, std::abs(t.temp / n.temperature - 1), std::abs(t.s - n.s) / std::abs(n.s),
                      std::abs(t.p / n.p - 1), std::abs(t.c2 / n.c2 - 1)});
  }
  std::printf("  p, c^2, T, s of the adapter against the native surrogate state: %.1e\n", worst);
  STDG_CHECK(worst <= 1e-9);  // c^2 is recombined from the concept's partials, as in test_surrogate_a_euler
}

STDG_TEST(three_phase_law_with_surrogate_water) {
  // Kernels and exact Jacobians with a tabulated liquid: Jacobians by dual numbers against
  // central differences with two step sizes (measured order 2: an order, not a threshold,
  // D16), and the status channel for a
  // state outside the table.
  const auto tb = make_liquid(2);
  const stiffened_gas st = steam;
  law_s L(std::tuple{surrogate_phase(tb->view()), st, nitrogen()});
  L.relax.kappa_p = relaxation<3>::uniform(1e-4);
  L.relax.kappa_u = relaxation<3>::uniform(3e3);
  L.relax.kappa_t = relaxation<3>::uniform(2e5);
  L.relax.tau_star = 1e-4;
  L.relax.alpha_min = 1e-8;
  constexpr std::size_t m = law_s::m;
  std::mt19937 g(7);
  std::uniform_real_distribution<real> u(-0.5, 0.5);
  auto make = [&](std::size_t patch, real A) {
    const auto [rho, e] = patch_point(tb->patches[patch], u(g), u(g));
    const real p = std::get<0>(L.eos).pressure(rho, e).p;
    primitive_data<3> w{};
    w.alpha = {0.0, 0.3 + 0.2 * u(g), 0.2 + 0.2 * u(g)};
    w.rho = {rho, density(st, p, 620.0), density(nitrogen(), p, 600.0)};
    w.u = {3.0 + 4 * u(g), 8.0 + 10 * u(g), 6.0 + 10 * u(g)};
    w.p = {p, p * (1 + 0.05 * u(g)), p * (1 + 0.05 * u(g))};
    return to_conservative(L.eos, w, A);
  };
  std::array<real, 2> err{};
  for (int it = 0; it < 10; ++it) {
    const std::array<real, 2> al{1.1, 0.0}, ar{1.3, 2.0};
    const auto ql = make(0, al[0]), qr = make(1, ar[0]);
    STDG_CHECK(L.status(ql, al) == eos_status::in_table && L.status(qr, ar) == eos_status::in_table);
    const auto J = L.fluctuation_jacobian(ql, qr, al, ar);
    const auto JS = L.source_jacobian(ql, al);
    const auto U = L.unknown_magnitude(ql, al);
    std::size_t s = 0;
    for (real h : {2e-3, 1e-3}) {
      real worst = 0;
      for (std::size_t j = 0; j < m; ++j) {
        auto qp = ql, qm = ql;
        qp[j] += h * U[j];
        qm[j] -= h * U[j];
        const auto Dp = L.fluctuations(qp, qr, al, ar), Dm = L.fluctuations(qm, qr, al, ar);
        const auto Sp = L.source(qp, al), Sm = L.source(qm, al);
        real scale_d = 0, scale_s = 0, e_d = 0, e_s = 0;
        for (std::size_t i = 0; i < m; ++i) {
          // compare columns in units of the unknown magnitudes
          const real fd = (Dp.dm[i] - Dm.dm[i]) / (2 * h * U[j]), fs = (Sp[i] - Sm[i]) / (2 * h * U[j]);
          e_d = std::max(e_d, std::abs(fd - J.dm_dql[i][j]) * U[j] / U[i]);
          e_s = std::max(e_s, std::abs(fs - JS[i][j]) * U[j] / U[i]);
          scale_d = std::max(scale_d, std::abs(J.dm_dql[i][j]) * U[j] / U[i]);
          scale_s = std::max(scale_s, std::abs(JS[i][j]) * U[j] / U[i]);
        }
        worst = std::max({worst, e_d / scale_d, scale_s > 0 ? e_s / scale_s : 0.0});
      }
      err[s] = std::max(err[s], worst);
      ++s;
    }
  }
  std::printf("  Jacobians (dual) against central differences: %.2e (h = 2e-3), %.2e (h = 1e-3), order %.2f\n", err[0],
              err[1], std::log2(err[0] / err[1]));
  STDG_CHECK(err[0] / err[1] > 3.0 && err[0] / err[1] < 5.0);

  // Outside the table: reported through the status, never thrown, fluctuations zeroed.
  auto q = make(0, 1.0);
  q[index_u(3, 0, 2)] *= 5.0;  // liquid energy far above the table
  const std::array<real, 2> a{1.0, 0.0};
  const eos_status st_out = L.status(q, a);
  std::printf("  liquid energy x 5: status %s\n", st_out == eos_status::invalid ? "invalid" : st_out == eos_status::extended ? "extended" : "in_table");
  STDG_CHECK(st_out != eos_status::in_table);
  STDG_CHECK(L.face_status(q, make(1, 1.0), a, a) == st_out);
}

int main() { return stdg::test::run_all(); }
