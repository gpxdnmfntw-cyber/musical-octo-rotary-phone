#pragma once
// ADR 0089 §8.1 and §8.4 on the shapes of the steady tests: every rank_check run here also runs
// the Jacobi oracle on the same matrix; the direct enclosure and the oracle agree within the sum
// of their delta, and the Rayleigh-quotient guard holds. Nothing here asserts a time or a count.

#include <cmath>
#include <cstdio>
#include <span>

#include "stdg/steady/driver.hpp"
#include "test_util.hpp"

namespace stdg::steady_test {

inline steady::RankReport checked_rank(steady::SteadyDriver& drv, std::span<const real> w, bool calibration = false) {
  steady::RankOptions opt;
  opt.oracle = true;
  const auto r = drv.rank_check(w, calibration, opt);
  STDG_CHECK(!r.guard_violated);  // §8.4 (and rho is reported when a vector exists)
  if (!r.singular_vector.empty()) STDG_CHECK(std::isfinite(r.rho));
  if (std::isfinite(r.oracle_sigma_min) && std::isfinite(r.delta) && r.method == "bidiagonal-bisection") {  // §8.1
    const real tol = r.delta + r.oracle_delta;
    std::printf("  rank vs oracle: |dsmin| %.2e |dsmax| %.2e <= %.2e\n", std::abs(r.sigma_min - r.oracle_sigma_min),
                std::abs(r.sigma_max - r.oracle_sigma_max), tol);
    STDG_CHECK(std::abs(r.sigma_min - r.oracle_sigma_min) <= tol);
    STDG_CHECK(std::abs(r.sigma_max - r.oracle_sigma_max) <= tol);
  }
  return r;
}

}  // namespace stdg::steady_test
