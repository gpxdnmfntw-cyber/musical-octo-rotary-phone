#pragma once
// Shared helpers of the WP-JCT tests (issue #87).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <array>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "stdg/jct/jct.hpp"
#include "stdg/net/parse.hpp"
#include "stdg/precond/network.hpp"
#include "stdg/solver/scaling.hpp"

namespace jct_test {

using stdg::real;
namespace jct = stdg::jct;
namespace net = stdg::net;

inline net::Network build(const std::string& text) { return net::build_network(net::parse_network(text, "test")); }

/// Exact Jacobian against differences of the residual, column by column. D_h is the
/// fourth-order central difference with step h_j = eps^(1/5) max(|U_j|, s_j) (with
/// `absolute`, h_j = eps^(1/5) s_j: for a liquid, where a relative change of the energy
/// moves the pressure by much more than its own size); its uncertainty
/// per entry is the truncation estimate |D_h - D_2h| (D_2h has 16 times the truncation error)
/// plus the rounding of the stencil, (1 + 8 + 8 + 1) / 12 gamma_n T_i / h with T_i the D17 term
/// size |J| |U| maximized over the residual group of row i (the round-off level of a row,
/// EulerNetwork::residual_groups) and n = Net::operation_count() (solver::rounding_bound). Returns the largest
/// |J_ij - D_ij| / uncertainty_ij; the Jacobian agrees with the residual when it is <= 1.
template <class Net>
real jacobian_error(Net& nt, std::span<const real> U, const std::vector<std::size_t>& cols,
                    std::span<const real> scale, bool absolute = false) {
  const std::size_t n = nt.size();
  stdg::precond::NetworkMatrix J(nt.structure());
  nt.jacobian(U, J);
  std::vector<real> e(n, 0.0), col(n), u(U.begin(), U.end()), T(n), absU(n);
  std::vector<std::vector<real>> r(6, std::vector<real>(n));
  for (std::size_t i = 0; i < n; ++i) absU[i] = std::abs(U[i]);
  J.abs_apply(absU, e);
  stdg::solver::residual_group_max(e, nt.residual_groups(J), T);
  const real gam = stdg::solver::rounding_bound(static_cast<long>(Net::operation_count()));
  real worst = 0;
  for (const std::size_t j : cols) {
    std::fill(e.begin(), e.end(), 0.0);
    e[j] = 1;
    J.apply(e, col);
    const real h = std::pow(std::numeric_limits<real>::epsilon(), 0.2) * (absolute ? scale[j] : std::max(std::abs(U[j]), scale[j]));
    const std::array<real, 6> steps{4, 2, 1, -1, -2, -4};
    for (std::size_t k = 0; k < 6; ++k) {
      u[j] = U[j] + steps[k] * h;
      nt.residual(u, r[k]);
    }
    u[j] = U[j];
    for (std::size_t i = 0; i < n; ++i) {
      const real d1 = (-r[1][i] + 8 * r[2][i] - 8 * r[3][i] + r[4][i]) / (12 * h);
      const real d2 = (-r[0][i] + 8 * r[1][i] - 8 * r[4][i] + r[5][i]) / (24 * h);
      const real bound = std::abs(d1 - d2) + 1.5 * gam * T[i] / h;
      const real err = std::abs(d1 - col[i]);
      if (err == 0) continue;
      const real q = bound > 0 ? err / bound : std::numeric_limits<real>::infinity();
      if (std::getenv("STDG_JCT_DEBUG") && q > 1)
        std::printf("    col %zu row %zu: J %.6e D %.6e D2h %.6e T %.3e\n", j, i, col[i], d1, d2, T[i]);
      worst = std::max(worst, q);
    }
  }
  nt.residual(U, r[0]);  // restore the port fluxes of U
  return worst;
}

}  // namespace jct_test
