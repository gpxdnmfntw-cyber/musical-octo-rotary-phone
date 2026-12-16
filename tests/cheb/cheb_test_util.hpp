#pragma once
// Shared helpers for the Chebyshev tests (WP L0-A).
//
// Tolerance policy. Every exactness check compares a computed quantity with an
// independent reference and uses a rounding-error bound of the form
//     |computed - reference| <= c * n * eps * S,
// where n is the number of floating-point operations along the longest accumulation
// chain (the size of the sum), S is the sum of the absolute values of the terms that
// are added (so S already contains any growth with N of the data, e.g. ||l^+||_1 ~ N^2),
// and c is a small constant (2-4) covering the reference computation and the rounding of
// tabulated coefficients. This is the standard bound |fl(sum x_i) - sum x_i| <=
// gamma_n sum |x_i| with gamma_n = n eps / (1 - n eps) (N.J. Higham, "Accuracy and
// Stability of Numerical Algorithms", 2nd ed., SIAM 2002, Sect. 3.1 and 4.2). Fixed
// absolute tolerances are not used.

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <utility>

#include "stdg/core.hpp"

namespace stdg::cheb::testing {

inline constexpr double eps = std::numeric_limits<double>::epsilon();

/// Calls f.template operator()<N>() for N = Lo..Hi.
template <std::size_t Lo, std::size_t Hi, class F>
void for_each_degree(F&& f) {
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (f.template operator()<Lo + I>(), ...);
  }(std::make_index_sequence<Hi - Lo + 1>{});
}

// Degree range of this translation unit. Test sources that loop over N <= 16 are compiled
// twice (tests/cheb/CMakeLists.txt, stdg_cheb_split_test) with STDG_CHEB_TEST_NMIN/NMAX set
// to 1..8 and 9..16 to keep per-TU compile time low; standalone builds cover 1..16.
#ifndef STDG_CHEB_TEST_NMIN
#define STDG_CHEB_TEST_NMIN 1
#endif
#ifndef STDG_CHEB_TEST_NMAX
#define STDG_CHEB_TEST_NMAX 16
#endif
inline constexpr std::size_t test_nmin = STDG_CHEB_TEST_NMIN;
inline constexpr std::size_t test_nmax = STDG_CHEB_TEST_NMAX;
static_assert(1 <= test_nmin && test_nmin <= test_nmax);

/// True if degree N belongs to this translation unit's range.
template <std::size_t N>
inline constexpr bool in_test_range = test_nmin <= N && N <= test_nmax;

/// for_each_degree over [Lo, Hi] intersected with this translation unit's range.
template <std::size_t Lo = 1, std::size_t Hi = 16, class F>
void for_each_test_degree(F&& f) {
  constexpr std::size_t lo = Lo > test_nmin ? Lo : test_nmin;
  constexpr std::size_t hi = Hi < test_nmax ? Hi : test_nmax;
  if constexpr (lo <= hi) for_each_degree<lo, hi>(std::forward<F>(f));
}

/// Reproducible coefficients uniformly distributed in [-1, 1].
template <std::size_t M>
std::array<real, M> random_coeffs(std::mt19937_64& rng) {
  std::uniform_real_distribution<real> u(-1.0, 1.0);
  std::array<real, M> c{};
  for (auto& v : c) v = u(rng);
  return c;
}

/// T_n(x) by the three-term recurrence in long double (reference).
inline long double cheb_T(std::size_t n, long double x) {
  long double t0 = 1, t1 = x;
  if (n == 0) return t0;
  for (std::size_t k = 1; k < n; ++k) {
    const long double t2 = 2 * x * t1 - t0;
    t0 = t1;
    t1 = t2;
  }
  return t1;
}

/// U_n(x) (second kind) by the three-term recurrence in long double (reference).
inline long double cheb_U(std::size_t n, long double x) {
  long double u0 = 1, u1 = 2 * x;
  if (n == 0) return u0;
  for (std::size_t k = 1; k < n; ++k) {
    const long double u2 = 2 * x * u1 - u0;
    u0 = u1;
    u1 = u2;
  }
  return u1;
}

/// Legendre P_j(x) by Bonnet's recurrence in long double (reference).
inline long double legendre_P(std::size_t j, long double x) {
  long double p0 = 1, p1 = x;
  if (j == 0) return p0;
  for (std::size_t k = 1; k < j; ++k) {
    const long double kr = static_cast<long double>(k);
    const long double p2 = ((2 * kr + 1) * x * p1 - kr * p0) / (kr + 1);
    p0 = p1;
    p1 = p2;
  }
  return p1;
}

/// Sum of |c_n|.
template <std::size_t M>
double abs_sum(const std::array<real, M>& c) {
  double s = 0;
  for (double v : c) s += std::abs(v);
  return s;
}

/// Test points: interior points (short decimals, some close to CGL nodes) plus the endpoints.
inline constexpr std::array<double, 9> test_points{-1.0, -0.9876, -0.7071, -0.3333, 0.0,
                                                   0.1234,  0.5,     0.95,    1.0};

}  // namespace stdg::cheb::testing
