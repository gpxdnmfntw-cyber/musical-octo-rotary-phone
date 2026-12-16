// Material property series (WP-HS, issue #96): fit accuracy against the correlations,
// published check values, enthalpy as the exact antiderivative of rho c_p, the inverse
// Theta, and the T5 §7 extension outside the fitted range.

#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <vector>

#include "stdg/heat/materials.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::heat;

namespace {

std::vector<Material> all() {
  return {materials::uo2(), materials::zircaloy(), materials::ss304(), materials::ss316(),
          materials::alloy690()};
}

}  // namespace

// Correlation fits are cut at the rounding level (material.hpp); the measured fit error is
// reported and must be at the level of the evaluation error of the correlation itself.
STDG_TEST(fit_errors_and_provenance) {
  for (const Material& m : all()) {
    std::printf("  %-9s [%7.2f, %7.2f] K: k %2zu terms, err %.1e; rho c_p %2zu terms, err %.1e; k_min %.3f\n",
                m.name().c_str(), m.T_lo(), m.T_hi(), m.k_series().size(), m.fit_error_k(),
                m.rhocp_series().size(), m.fit_error_rhocp(), m.k_min());
    STDG_CHECK(m.fit_error_k() <= 64 * std::numeric_limits<real>::epsilon());
    STDG_CHECK(m.fit_error_rhocp() <= 64 * std::numeric_limits<real>::epsilon());
    STDG_CHECK(!m.provenance().source.empty() && !m.provenance().verified.empty());
  }
  // The plateau cut (material.hpp) keeps the polynomial correlations at their degree:
  // Zircaloy k quadratic and rho c_p linear, stainless steels linear (review N3).
  STDG_CHECK(materials::zircaloy().k_series().size() == 3 && materials::zircaloy().rhocp_series().size() == 2);
  for (const Material& m : {materials::ss304(), materials::ss316()})
    STDG_CHECK(m.k_series().size() == 2 && m.rhocp_series().size() == 2);
}

// Check values printed in the sources (as read; see the provenance strings).
STDG_TEST(published_values) {
  // IAEA-TECDOC-1496 6.2.1.4, Table 1: Zircaloy k(600 K) = 15.67 W/(m K) (4 digits printed)
  STDG_CHECK_CLOSE(materials::zircaloy().k(600.0), 15.67, 0.005);
  // Kim (1975) Table 10: SS304 0.1297 W/(cm K) and SS316 0.1396 W/(cm K) at 300 K
  STDG_CHECK_CLOSE(materials::ss304().k(300.0), 12.97, 0.005);
  STDG_CHECK_CLOSE(materials::ss316().k(300.0), 13.96, 0.005);
  // Fink (2000): k95 at 1000 K from the equation, typed independently here
  const real t = 1.0;
  const real k95 = 100.0 / (7.5408 + 17.692 * t + 3.6142 * t * t) + 6400.0 / std::pow(t, 2.5) * std::exp(-16.35 / t);
  STDG_CHECK_CLOSE(materials::uo2(0.95).k(1000.0), k95, 1e-13 * k95);
  // Alloy 690: only the four fit coefficients are committed (D30 §1.4, the datasheet values
  // are not); the material is exactly the linear Chebyshev series they define.
  const Material a = materials::alloy690();
  STDG_CHECK(a.k_series().size() == 2 && a.rhocp_series().size() == 2);
  STDG_CHECK(a.k_series()[0] == 22.152272727272727 && a.k_series()[1] == 9.9877272727272795);
  STDG_CHECK(a.rhocp_series()[0] == 8190.0 * 594.28304688370010 &&
             a.rhocp_series()[1] == 8190.0 * 143.60521919893088);
  STDG_CHECK_CLOSE(a.k(0.5 * (298.15 + 1373.15)), 22.152272727272727, 1e-14 * 22.2);
  std::printf("  alloy 690: k(298.15 K) = %.3f, k(1373.15 K) = %.3f W/(m K); c_p = %.1f, %.1f J/(kg K)\n",
              a.k(298.15), a.k(1373.15), a.rhocp(298.15) / 8190.0, a.rhocp(1373.15) / 8190.0);
}

// e' = rho c_p (complex step), Theta(e(T)) = T, extension C^1 and monotone.
STDG_TEST(enthalpy_inverse_extension) {
  for (const Material& m : all()) {
    real derr = 0, ierr = 0;
    for (int i = -5; i <= 45; ++i) {
      const real T = m.T_lo() + (m.T_hi() - m.T_lo()) * i / 40.0;
      const real h = 1e-20 * T;
      const real d = m.enthalpy(cplx(T, h)).imag() / h;
      derr = std::max(derr, std::abs(d - m.rhocp(T)) / m.rhocp(T));
      const real H = m.enthalpy(T);
      ierr = std::max(ierr, std::abs(m.temperature_real(H) - T) / T);
      // first-order part of the generic inverse: dT/dH = 1/rho c_p
      const real dT = m.temperature(cplx(H, 1e-20 * std::abs(H) + 1e-20)).imag() /
                      (1e-20 * std::abs(H) + 1e-20);
      derr = std::max(derr, std::abs(dT * m.rhocp(T) - 1));
    }
    std::printf("  %-9s max |e' - rho c_p|/rho c_p = %.1e, max |Theta(e(T)) - T|/T = %.1e\n",
                m.name().c_str(), derr, ierr);
    STDG_CHECK(derr <= 1e-13);
    STDG_CHECK(ierr <= 4 * std::numeric_limits<real>::epsilon());
    // continuity of e at the range ends
    const real d = 1e-9 * m.T_hi();
    STDG_CHECK_CLOSE(m.enthalpy(m.T_hi() - d), m.enthalpy(m.T_hi() + d), 4 * d * m.rhocp(m.T_hi()));
    STDG_CHECK(m.k(m.T_hi() + 500) == m.k(m.T_hi()));
  }
}

int main() { return stdg::test::run_all(); }
