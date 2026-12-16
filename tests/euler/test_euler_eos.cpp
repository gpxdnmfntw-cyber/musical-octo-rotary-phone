// EOS consistency (WP L1-A, issue #38).

#include <cmath>
#include <initializer_list>

#include "euler_test_util.hpp"

using namespace stdg;
using namespace stdg::euler;
using stdg::euler::test::nonlinear_test_eos;

namespace {

struct sample {
  real rho, p;
};

template <class E>
void check_eos(const E& eos, std::initializer_list<sample> states) {
  for (const auto& st : states) {
    const real rho = st.rho;
    const real e = eos.internal_energy(rho, st.p);
    const eos_point P = eos.pressure(rho, e);
    // Inverse consistency.
    STDG_CHECK_CLOSE(P.p, st.p, 1e-13 * (std::abs(st.p) + 1));
    // First and second partials vs fourth-order central differences.
    const real hr = 1e-3 * rho, he = 1e-3 * std::abs(e);
    auto pr = [&](real r, real ee) { return eos.pressure(r, ee); };
    auto d1 = [&](auto get, real h, bool wrt_rho) {
      auto at = [&](real s) { return get(wrt_rho ? pr(rho + s * h, e) : pr(rho, e + s * h)); };
      return (8 * (at(1) - at(-1)) - (at(2) - at(-2))) / (12 * h);
    };
    const auto gp = [](const eos_point& q) { return q.p; };
    const auto gpr = [](const eos_point& q) { return q.p_rho; };
    const auto gpe = [](const eos_point& q) { return q.p_e; };
    const real sc = std::abs(P.p) + std::abs(P.p_rho * rho) + std::abs(P.p_e * e);
    STDG_CHECK_CLOSE(d1(gp, hr, true) * rho, P.p_rho * rho, 1e-9 * sc);
    STDG_CHECK_CLOSE(d1(gp, he, false) * e, P.p_e * e, 1e-9 * sc);
    STDG_CHECK_CLOSE(d1(gpr, hr, true) * rho * rho, P.p_rhorho * rho * rho, 1e-9 * sc);
    STDG_CHECK_CLOSE(d1(gpr, he, false) * rho * e, P.p_rhoe * rho * e, 1e-9 * sc);
    STDG_CHECK_CLOSE(d1(gpe, he, false) * e * e, P.p_ee * e * e, 1e-9 * sc);
    // c^2 = (dp/drho)_s: along the isentrope de/drho = p/rho^2 (central differences; the
    // curvature of e(rho) cancels in the symmetric difference).
    const thermo_state<real> t = thermo(eos, rho, e);
    real c2fd = 0;
    {
      const real h = 1e-4 * rho;
      // integrate de/drho = p/rho^2 with RK4 over +-h, +-2h
      auto e_at = [&](real dr) {
        real r = rho, ee = e;
        const int n = 8;
        const real k = dr / n;
        auto f = [&](real rr, real e_) { return eos.pressure(rr, e_).p / (rr * rr); };
        for (int i = 0; i < n; ++i) {
          const real k1 = f(r, ee), k2 = f(r + k / 2, ee + k / 2 * k1), k3 = f(r + k / 2, ee + k / 2 * k2),
                     k4 = f(r + k, ee + k * k3);
          ee += k / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
          r += k;
        }
        return eos.pressure(rho + dr, ee).p;
      };
      c2fd = (8 * (e_at(h) - e_at(-h)) - (e_at(2 * h) - e_at(-2 * h))) / (12 * h);
    }
    STDG_CHECK_CLOSE(t.c2, c2fd, 1e-8 * t.c2);
    STDG_CHECK(t.c2 > 0);
    // kappa = d(rho e)/drho|_p, eps = d(rho e)/dp|_rho from the inverse e(rho, p).
    const real h = 1e-4;
    auto rhoe = [&](real r, real pp) { return r * eos.internal_energy(r, pp); };
    const real hrho = h * rho, hp = 1e-2 * (std::abs(st.p) + 1);
    const real kfd = (8 * (rhoe(rho + hrho, st.p) - rhoe(rho - hrho, st.p)) -
                      (rhoe(rho + 2 * hrho, st.p) - rhoe(rho - 2 * hrho, st.p))) /
                     (12 * hrho);
    const real efd = (8 * (rhoe(rho, st.p + hp) - rhoe(rho, st.p - hp)) -
                      (rhoe(rho, st.p + 2 * hp) - rhoe(rho, st.p - 2 * hp))) /
                     (12 * hp);
    STDG_CHECK_CLOSE(t.kappa, kfd, 1e-8 * (std::abs(e) + std::abs(kfd)));
    STDG_CHECK_CLOSE(t.eps, efd, 1e-8 * std::abs(efd));
  }
}

}  // namespace

STDG_TEST(ideal_gas_closed_forms) {
  const ideal_gas g{1.4};
  for (real rho : {0.1, 1.0, 7.0})
    for (real p : {0.3, 1e5}) {
      const real e = g.internal_energy(rho, p);
      const auto t = thermo(g, rho, e);
      STDG_CHECK_CLOSE(t.c2, 1.4 * p / rho, 1e-14 * t.c2);
      STDG_CHECK_CLOSE(t.kappa, 0.0, 1e-14 * e);  // rho e = p/(gamma-1)
      STDG_CHECK_CLOSE(t.eps, 1 / 0.4, 1e-14);
    }
}

STDG_TEST(stiffened_gas_closed_forms) {
  const stiffened_gas w{4.4, 6e8, -1.2e6};
  for (real rho : {900.0, 1000.0})
    for (real p : {1e5, 1.5e7}) {
      const real e = w.internal_energy(rho, p);
      const auto t = thermo(w, rho, e);
      STDG_CHECK_CLOSE(t.c2, 4.4 * (p + 6e8) / rho, 1e-13 * t.c2);
    }
}

STDG_TEST(eos_derivative_consistency) {
  check_eos(ideal_gas{1.4}, {{1.0, 1.0}, {0.125, 0.1}, {3.0, 2e5}});
  check_eos(stiffened_gas{4.4, 6e8, 0}, {{1000.0, 1e5}, {950.0, 1.6e7}});
  check_eos(nonlinear_test_eos{}, {{1.0, 1.0}, {0.5, 3.0}, {2.0, 0.7}});
}

STDG_TEST(thermo_dual_matches_partials) {
  // thermo with dual numbers: derivatives of c^2, kappa, eps w.r.t. (rho, e) vs differences.
  const nonlinear_test_eos eos{};
  const real rho = 1.3, e = 2.1;
  const auto t = thermo(eos, dual<2>::variable(rho, 0), dual<2>::variable(e, 1));
  const real h = 1e-5;
  auto c2 = [&](real r, real ee) { return thermo(eos, r, ee).c2; };
  auto ka = [&](real r, real ee) { return thermo(eos, r, ee).kappa; };
  STDG_CHECK_CLOSE(t.c2.d[0], (c2(rho + h, e) - c2(rho - h, e)) / (2 * h), 1e-8);
  STDG_CHECK_CLOSE(t.c2.d[1], (c2(rho, e + h) - c2(rho, e - h)) / (2 * h), 1e-8);
  STDG_CHECK_CLOSE(t.kappa.d[0], (ka(rho + h, e) - ka(rho - h, e)) / (2 * h), 1e-8);
  STDG_CHECK_CLOSE(t.kappa.d[1], (ka(rho, e + h) - ka(rho, e - h)) / (2 * h), 1e-8);
}

int main() { return stdg::test::run_all(); }
