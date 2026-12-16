// Self-tests of the manufactured solution (WP L1-V).
//  1. The generated sources equal the residual of the manufactured fields, evaluated here
//     independently by spectral (Chebyshev) differentiation in s and t of the conserved
//     variables and fluxes built from primitive fields (no use of the generated source).
//  2. Chebyshev-native projection of the sources (padded CGL + DCT-I + Pi_N) converges
//     spectrally to the pointwise sources.
//  3. The symbolic check (tools/verification/mms_gen.py check, ctest verify_mms_symbolic)
//     verifies the generator against 50-digit evaluation.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <type_traits>

#include "stdg/cheb/runtime.hpp"
#include "stdg/verify/mms.hpp"
#include "test_util.hpp"

using namespace stdg::verify;

namespace {

/// Residual of the PDE at (s_i, t_j) by tensor Chebyshev differentiation on [sa,sb]x[ta,tb].
struct Resid {
  double max_abs_diff[3] = {0, 0, 0};
  double max_scale[3] = {0, 0, 0};
};

template <std::size_t N>
Resid residual_vs_source(const mms::Case& c, double sa, double sb, double ta, double tb) {
  std::array<double, N + 1> xi{};
  stdg::cheb::cgl_nodes(N, xi);
  using Grid = std::array<std::array<double, N + 1>, N + 1>;  // [i_s][j_t]
  Grid U[3], F[3], B[3];
  for (std::size_t i = 0; i <= N; ++i) {
    for (std::size_t j = 0; j <= N; ++j) {
      const double s = 0.5 * (sa + sb) + 0.5 * (sb - sa) * xi[i];
      const double t = 0.5 * (ta + tb) + 0.5 * (tb - ta) * xi[j];
      const Primitive w = mms::primitive(c, s, t);
      const double A = mms::area(c, s), gt = mms::gravity_tangent(c, s);
      const double rE = total_energy_density(c.eos, w);
      U[0][i][j] = A * w.rho;
      U[1][i][j] = A * w.rho * w.u;
      U[2][i][j] = A * rE;
      F[0][i][j] = A * w.rho * w.u;
      F[1][i][j] = A * (w.rho * w.u * w.u + w.p);
      F[2][i][j] = A * w.u * (rE + w.p);
      B[0][i][j] = 0;
      B[1][i][j] = w.p * mms::darea(c, s) + A * w.rho * gt;
      B[2][i][j] = A * w.rho * w.u * gt;
    }
  }
  auto d1 = [&](const std::array<double, N + 1>& v, double len) {
    std::array<double, N + 1> cf{}, dd{}, r{};
    stdg::cheb::values_to_coeffs(v, cf);
    stdg::cheb::derivative(cf, dd);
    for (std::size_t k = 0; k <= N; ++k) r[k] = stdg::cheb::eval(dd, xi[k]) * 2 / len;
    return r;
  };
  Resid R;
  for (int k = 0; k < 3; ++k) {
    Grid dUt{}, dFs{};
    for (std::size_t i = 0; i <= N; ++i) {
      const auto r = d1(U[k][i], tb - ta);
      for (std::size_t j = 0; j <= N; ++j) dUt[i][j] = r[j];
    }
    for (std::size_t j = 0; j <= N; ++j) {
      std::array<double, N + 1> col{};
      for (std::size_t i = 0; i <= N; ++i) col[i] = F[k][i][j];
      const auto r = d1(col, sb - sa);
      for (std::size_t i = 0; i <= N; ++i) dFs[i][j] = r[i];
    }
    for (std::size_t i = 0; i <= N; ++i) {
      for (std::size_t j = 0; j <= N; ++j) {
        const double s = 0.5 * (sa + sb) + 0.5 * (sb - sa) * xi[i];
        const double t = 0.5 * (ta + tb) + 0.5 * (tb - ta) * xi[j];
        const double res = dUt[i][j] + dFs[i][j] - B[k][i][j];
        const double S = mms::source(c, s, t)[static_cast<std::size_t>(k)];
        R.max_abs_diff[k] = std::max(R.max_abs_diff[k], std::abs(res - S));
        R.max_scale[k] = std::max({R.max_scale[k], std::abs(dUt[i][j]), std::abs(dFs[i][j]),
                                   std::abs(B[k][i][j])});
      }
    }
  }
  return R;
}

void check_case(const char* name, const mms::Case& c, double ta, double tb) {
  const auto R = residual_vs_source<44>(c, 0.1, 0.9 * c.length(), ta, tb);
  for (int k = 0; k < 3; ++k) {
    const double rel = R.max_abs_diff[k] / R.max_scale[k];
    std::printf("  %s component %d: max|resid - S| / scale = %.3e\n", name, k, rel);
    STDG_CHECK(rel < 5e-9);
  }
}

}  // namespace

STDG_TEST(sources_equal_pde_residual_spectral) {
  check_case("ideal+gravity", mms::ideal_gas_case(), 0.0, 0.05);
  check_case("ideal no gravity", mms::ideal_gas_no_gravity_case(), 0.0, 0.05);
  check_case("water", mms::stiffened_water_case(), 0.0, 0.05);
  const auto lm = mms::low_mach_case(1e-3);
  check_case("low Mach 1e-3", lm, 0.0, 2.0 * lm.length() / lm.P.u0 * 0.1);
}

STDG_TEST(manufactured_state_is_admissible) {
  for (const auto& c : {mms::ideal_gas_case(), mms::stiffened_water_case(), mms::low_mach_case(1e-3)}) {
    for (int i = 0; i <= 20; ++i) {
      for (int j = 0; j <= 10; ++j) {
        const auto w = mms::primitive(c, c.length() * i / 20.0, 0.01 * j);
        STDG_CHECK(w.rho > 0 && w.p + c.eos.pinf > 0);
        STDG_CHECK(mms::area(c, c.length() * i / 20.0) > 0);
      }
    }
  }
  const auto lm = mms::low_mach_case(1e-3);
  const double cs = std::sqrt(lm.eos.gamma * lm.P.p0 / lm.P.rho0);
  STDG_CHECK_CLOSE(lm.P.u0 / cs, 1e-3, 1e-15);
}

STDG_TEST(projected_sources_converge_spectrally) {
  const auto c = mms::ideal_gas_case();
  // element [0.3, 0.5] x [0, 0.002]: error of Pi_N S vs S at the padded nodes
  auto err = [&](auto tag_n) {
    constexpr std::size_t N = decltype(tag_n)::value;
    const auto P = mms::project_source<N, N, 16, 16>(c, 0.3, 0.5, 0.0, 0.002);
    double e = 0, sc = 0;
    for (std::size_t kk = 0; kk <= 8; ++kk) {
      for (std::size_t ll = 0; ll <= 8; ++ll) {
        const double xi = -1 + 2.0 * static_cast<double>(kk) / 8, ta = -1 + 2.0 * static_cast<double>(ll) / 8;
        const double s = 0.4 + 0.1 * xi, t = 0.001 + 0.001 * ta;
        const auto S = mms::source(c, s, t);
        for (std::size_t k = 0; k < 3; ++k) {
          // evaluate the tensor series by Clenshaw in each axis
          std::array<double, N + 1> col{};
          for (std::size_t jj = 0; jj <= N; ++jj) {
            std::array<double, N + 1> row{};
            for (std::size_t ii = 0; ii <= N; ++ii) row[ii] = P[k](ii, jj);
            col[jj] = stdg::cheb::eval(row, xi);
          }
          e = std::max(e, std::abs(stdg::cheb::eval(col, ta) - S[k]));
          sc = std::max(sc, std::abs(S[k]));
        }
      }
    }
    return e / sc;
  };
  const double e2 = err(std::integral_constant<std::size_t, 2>{});
  const double e4 = err(std::integral_constant<std::size_t, 4>{});
  const double e6 = err(std::integral_constant<std::size_t, 6>{});
  const double e8 = err(std::integral_constant<std::size_t, 8>{});
  std::printf("  projection error N=2,4,6,8: %.3e %.3e %.3e %.3e\n", e2, e4, e6, e8);
  STDG_CHECK(e4 < e2 && e6 < e4 && e8 < e6);
  STDG_CHECK(e8 < 1e-8);
  // 1D variant agrees with the 2D one on a time-frozen slice in the sense of the same operator
  const auto P1 = mms::project_source_space<6, 16>(c, 0.3, 0.5, 0.001);
  const auto S = mms::source(c, 0.4, 0.001);
  for (std::size_t k = 0; k < 3; ++k)
    STDG_CHECK_CLOSE(stdg::cheb::typed::eval(P1[k], 0.0), S[k], 1e-6 * std::abs(S[k]) + 1e-9);
}

int main() { return stdg::test::run_all(); }
