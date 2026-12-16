// Verification of the runtime-degree Chebyshev helpers and the QR / constrained
// least-squares kernels in stdg::geom::detail. The Chebyshev helpers are cross-checked
// against the compile-time stdg::cheb implementation (L0-A).

#include <algorithm>
#include <cmath>
#include <random>

#include "stdg/cheb/cheb.hpp"
#include "stdg/geom/detail.hpp"
#include "stdg/la/la.hpp"
#include "test_util.hpp"

using namespace stdg::geom::detail;
using namespace stdg::la;
using stdg::real;

STDG_TEST(detail_cgl_and_transform_match_cheb_library) {
  constexpr std::size_t N = 16;
  const auto xr = cgl_nodes(N);
  const auto& xc = stdg::cheb::cgl_nodes<N>();
  std::array<real, N + 1> f{};
  for (std::size_t k = 0; k <= N; ++k) {
    STDG_CHECK_CLOSE(xr[k], xc[k], 1e-16);
    f[k] = std::exp(xc[k]) * std::cos(3.0 * xc[k]);
  }
  const auto c_lib = stdg::cheb::values_to_coeffs<N>(f);
  const auto c_run = values_to_coeffs(std::span<const real>(f));
  for (std::size_t n = 0; n <= N; ++n) STDG_CHECK_CLOSE(c_run[n], c_lib[n], 1e-14);
  // derivative and antiderivative against the library (same series length)
  const auto d_lib = stdg::cheb::derivative(c_lib);
  const auto d_run = derivative_coeffs(c_run);
  STDG_CHECK(d_run.size() == N);
  for (std::size_t n = 0; n < N; ++n) STDG_CHECK_CLOSE(d_run[n], d_lib[n], 1e-12);
  const auto a_run = antiderivative_coeffs(c_run);
  STDG_CHECK(a_run.size() == N + 2);
  // the antiderivative of the library derivative-free check: A(x) - A(-1) = int_{-1}^x f
  STDG_CHECK_CLOSE(clenshaw(a_run.data(), a_run.size(), -1.0), 0.0, 1e-15);
  const auto a_lib = stdg::cheb::antiderivative(c_lib);
  real a_lib_m1 = stdg::cheb::eval(a_lib, -1.0);
  for (real x : {-0.7, 0.0, 0.3, 0.99})
    STDG_CHECK_CLOSE(clenshaw(a_run.data(), a_run.size(), x), stdg::cheb::eval(a_lib, x) - a_lib_m1,
                     1e-13);
}

STDG_TEST(detail_calculus_of_smooth_function) {
  const std::size_t N = 40;
  const auto x = cgl_nodes(N);
  std::vector<real> f(N + 1);
  for (std::size_t k = 0; k <= N; ++k) f[k] = std::sin(2.0 * x[k]);
  const auto c = values_to_coeffs(f);
  const auto d = derivative_coeffs(c);
  const auto a = antiderivative_coeffs(c);
  for (real xv : {-0.95, -0.2, 0.0, 0.4, 0.9}) {
    STDG_CHECK_CLOSE(clenshaw(c.data(), c.size(), xv), std::sin(2.0 * xv), 1e-14);
    STDG_CHECK_CLOSE(clenshaw(d.data(), d.size(), xv), 2.0 * std::cos(2.0 * xv), 1e-12);
    STDG_CHECK_CLOSE(clenshaw(a.data(), a.size(), xv), -0.5 * (std::cos(2.0 * xv) - std::cos(-2.0)),
                     1e-14);
  }
}

namespace {
struct Rand {
  std::mt19937_64 rng{12345};
  std::normal_distribution<real> n{0.0, 1.0};
  real operator()() { return n(rng); }
};
}  // namespace

STDG_TEST(detail_householder_least_squares_normal_equations) {
  Rand r;
  const std::size_t m = 40, n = 6;
  Dense A(m, n);
  for (auto& v : A.a) v = r();
  std::vector<real> b(m);
  for (auto& v : b) v = r();
  const HouseholderQR qr(A);
  const auto x = qr.solve_ls(b);
  // optimality: A^T (A x - b) = 0
  for (std::size_t j = 0; j < n; ++j) {
    real g = 0;
    for (std::size_t i = 0; i < m; ++i) {
      real ax = 0;
      for (std::size_t l = 0; l < n; ++l) ax += A(i, l) * x[l];
      g += A(i, j) * (ax - b[i]);
    }
    STDG_CHECK_CLOSE(g, 0.0, 1e-12);
  }
  // Q is orthogonal: |Q^T y| = |y|
  std::vector<real> y(m);
  for (auto& v : y) v = r();
  real n0 = 0;
  for (real v : y) n0 += v * v;
  auto z = y;
  qr.apply_qt(z);
  real n1 = 0;
  for (real v : z) n1 += v * v;
  STDG_CHECK_CLOSE(n0, n1, 1e-12);
  qr.apply_q(z);
  for (std::size_t i = 0; i < m; ++i) STDG_CHECK_CLOSE(z[i], y[i], 1e-13);
}

STDG_TEST(detail_constrained_lsq_exact_and_kkt) {
  Rand r;
  const std::size_t m = 30, n = 8, k = 3;
  Dense A(m, n), C(k, n);
  for (auto& v : A.a) v = r();
  for (auto& v : C.a) v = r();
  std::vector<real> ct(n);
  for (auto& v : ct) v = r();
  std::vector<real> b(m, 0.0), e(k, 0.0);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) b[i] += A(i, j) * ct[j];
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = 0; j < n; ++j) e[i] += C(i, j) * ct[j];
  // consistent data: the constrained minimiser is the generating vector
  const auto sol = constrained_lsq(A, C, {b}, {e});
  for (std::size_t j = 0; j < n; ++j) STDG_CHECK_CLOSE(sol.c[0][j], ct[j], 1e-12);
  // perturbed data: constraint holds to rounding, and A^T(Ac-b) lies in range(C^T) (KKT)
  for (auto& v : b) v += 0.1 * r();
  const auto s2 = constrained_lsq(A, C, {b}, {e});
  for (std::size_t i = 0; i < k; ++i) {
    real q = 0;
    for (std::size_t j = 0; j < n; ++j) q += C(i, j) * s2.c[0][j];
    STDG_CHECK_CLOSE(q, e[i], 1e-13);
  }
  std::vector<real> g(n, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    real res = -b[i];
    for (std::size_t j = 0; j < n; ++j) res += A(i, j) * s2.c[0][j];
    for (std::size_t j = 0; j < n; ++j) g[j] += A(i, j) * res;
  }
  Dense Ct(n, k);
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = 0; j < n; ++j) Ct(j, i) = C(i, j);
  const HouseholderQR q(Ct);
  const auto y = q.solve_ls(g);
  for (std::size_t j = 0; j < n; ++j) {
    real t = -g[j];
    for (std::size_t i = 0; i < k; ++i) t += Ct(j, i) * y[i];
    STDG_CHECK_CLOSE(t, 0.0, 1e-11);
  }
}

STDG_TEST(detail_constrained_lsq_fully_determined) {
  // as many constraints as unknowns: the solution is the constraint solution
  Rand r;
  const std::size_t n = 5;
  Dense A(2, n), C(n, n);
  for (auto& v : A.a) v = r();
  for (auto& v : C.a) v = r();
  std::vector<real> ct(n), e(n, 0.0);
  for (auto& v : ct) v = r();
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) e[i] += C(i, j) * ct[j];
  const auto sol = constrained_lsq(A, C, {std::vector<real>(2, 1.0)}, {e});
  for (std::size_t j = 0; j < n; ++j) STDG_CHECK_CLOSE(sol.c[0][j], ct[j], 1e-11);
}

int main() { return stdg::test::run_all(); }
