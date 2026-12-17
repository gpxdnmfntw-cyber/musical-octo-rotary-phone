// Direct two-sided enclosure of sigma_min, sigma_max (SS-RANK, issue #189, ADR 0089):
// Householder bidiagonalization and Sturm-count bisection against the one-sided Jacobi oracle
// and against matrices with known singular values (U Sigma V^T with products of reflections).
// Sizes n <= 200: the tests assert enclosure and table, never a time or a count (ADR 0089 §8.5).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "stdg/steady/driver.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::steady;

namespace {

struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed) {}
  double uniform() {  // (0, 1)
    s += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (static_cast<double>(z >> 11) + 0.5) * 0x1.0p-53;
  }
  double gauss() {
    const double a = uniform(), b = uniform();
    return std::sqrt(-2 * std::log(a)) * std::cos(6.283185307179586 * b);
  }
};

using Mat = std::vector<double>;  // row-major

Mat gaussian(Rng& r, std::size_t m, std::size_t n) {
  Mat a(m * n);
  for (auto& x : a) x = r.gauss();
  return a;
}

/// A <- (I - 2 w w^T) A (left) with a random unit w.
void reflect_left(Rng& r, Mat& a, std::size_t m, std::size_t n) {
  std::vector<double> w(m);
  double s = 0;
  for (auto& x : w) {
    x = r.gauss();
    s += x * x;
  }
  s = std::sqrt(s);
  for (auto& x : w) x /= s;
  for (std::size_t j = 0; j < n; ++j) {
    double d = 0;
    for (std::size_t i = 0; i < m; ++i) d += w[i] * a[i * n + j];
    for (std::size_t i = 0; i < m; ++i) a[i * n + j] -= 2 * w[i] * d;
  }
}
void reflect_right(Rng& r, Mat& a, std::size_t m, std::size_t n) {
  std::vector<double> w(n);
  double s = 0;
  for (auto& x : w) {
    x = r.gauss();
    s += x * x;
  }
  s = std::sqrt(s);
  for (auto& x : w) x /= s;
  for (std::size_t i = 0; i < m; ++i) {
    double d = 0;
    for (std::size_t j = 0; j < n; ++j) d += a[i * n + j] * w[j];
    for (std::size_t j = 0; j < n; ++j) a[i * n + j] -= 2 * w[j] * d;
  }
}

/// U diag(sigma) V^T, m x n, with U, V products of `k` random reflections.
Mat known(Rng& r, std::size_t m, std::size_t n, const std::vector<double>& sigma, int k = 8) {
  Mat a(m * n, 0.0);
  for (std::size_t i = 0; i < std::min(m, n); ++i) a[i * n + i] = sigma[i];
  for (int t = 0; t < k; ++t) reflect_left(r, a, m, n);
  for (int t = 0; t < k; ++t) reflect_right(r, a, m, n);
  return a;
}

std::vector<double> geometric(std::size_t n, double hi, double lo) {
  std::vector<double> s(n);
  for (std::size_t i = 0; i < n; ++i)
    s[i] = n == 1 ? hi : hi * std::pow(lo / hi, static_cast<double>(i) / static_cast<double>(n - 1));
  return s;
}

/// Jacobi oracle: its sigma_min, sigma_max and delta_J.
struct Oracle {
  bool ok = false;
  double smin = 0, smax = 0, delta = 0;
};
Oracle jacobi_oracle(const Mat& a, std::size_t m, std::size_t n) {
  Oracle o;
  std::vector<double> sv, V;
  int sweeps = 0;
  Mat t;
  if (m < n) {  // jacobi_svd is for m >= n: the transpose has the same values
    t.resize(m * n);
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t j = 0; j < n; ++j) t[j * m + i] = a[i * n + j];
  }
  o.ok = m < n ? jacobi_svd(t, static_cast<index_t>(n), static_cast<index_t>(m), sv, V, &sweeps)
               : jacobi_svd(a, static_cast<index_t>(m), static_cast<index_t>(n), sv, V, &sweeps);
  if (!o.ok) return o;
  o.smax = sv.front();
  o.smin = sv.back();
  o.delta = jacobi_delta(static_cast<index_t>(m), static_cast<index_t>(n), sweeps, frobenius_upper_bound(a), o.smax);
  return o;
}

/// The enclosure contains the oracle value: |sigma~ - oracle| <= delta + delta_oracle.
void check_against_oracle(const char* what, const Mat& a, std::size_t m, std::size_t n) {
  const auto enc = svd_enclosure(a, static_cast<index_t>(m), static_cast<index_t>(n));
  const auto o = jacobi_oracle(a, m, n);
  STDG_CHECK(enc.ok);
  STDG_CHECK(o.ok);
  if (!enc.ok || !o.ok) return;
  const double tol = enc.delta + o.delta;
  const double e1 = std::abs(enc.sigma_min - o.smin), e2 = std::abs(enc.sigma_max - o.smax);
  std::printf("  %-34s %3zux%-3zu smax %.4e smin %.4e  |err| %.2e %.2e  delta %.2e (red %.2e) oracle delta %.2e\n", what, m,
              n, enc.sigma_max, enc.sigma_min, e1, e2, enc.delta, enc.delta_reduction, o.delta);
  STDG_CHECK(e1 <= tol);
  STDG_CHECK(e2 <= tol);
  STDG_CHECK(enc.sigma_min <= enc.sigma_max);
  STDG_CHECK(enc.delta > 0 && std::isfinite(enc.delta));
}

}  // namespace

STDG_TEST(bidiagonal_extremes_exact_cases) {
  // Diagonal: the singular values are |d_i|.
  {
    const std::vector<double> d = {3.0, -0.5, 7.0, 0.125}, e = {0, 0, 0};
    const auto r = bidiagonal_extremes(d, e);
    STDG_CHECK(r.ok);
    STDG_CHECK(std::abs(r.sigma_max - 7.0) <= r.abs_error);
    STDG_CHECK(std::abs(r.sigma_min - 0.125) <= r.abs_error);
    STDG_CHECK(r.abs_error < 1e-14);
  }
  // 2 x 2 [[a, b], [0, c]]: sigma_{1,2} from the closed form.
  {
    const double a = 1.5, b = 2.0, c = 0.75;
    const double f = a * a + b * b + c * c, det = a * c;
    const double disc = std::sqrt(f * f - 4 * det * det);
    const double smax = std::sqrt((f + disc) / 2), smin = det / smax;
    const auto r = bidiagonal_extremes(std::vector<double>{a, c}, std::vector<double>{b});
    STDG_CHECK(r.ok);
    STDG_CHECK(std::abs(r.sigma_max - smax) <= r.abs_error);
    STDG_CHECK(std::abs(r.sigma_min - smin) <= r.abs_error);
  }
  // One value, a zero matrix, a zero singular value.
  {
    const auto r = bidiagonal_extremes(std::vector<double>{-4.0}, std::vector<double>{});
    STDG_CHECK(std::abs(r.sigma_min - 4.0) <= r.abs_error && std::abs(r.sigma_max - 4.0) <= r.abs_error);
    const auto z = bidiagonal_extremes(std::vector<double>{0.0, 0.0}, std::vector<double>{0.0});
    STDG_CHECK(z.ok && z.sigma_min == 0 && z.sigma_max == 0);
    const auto s = bidiagonal_extremes(std::vector<double>{1.0, 0.0, 2.0}, std::vector<double>{0.5, 0.25});
    STDG_CHECK(s.ok && s.sigma_min <= s.abs_error);  // d_2 = 0: singular
  }
  // Non-finite input gives no values.
  STDG_CHECK(!bidiagonal_extremes(std::vector<double>{1.0, std::numeric_limits<double>::quiet_NaN()},
                                  std::vector<double>{1.0}).ok);
}

STDG_TEST(enclosure_known_singular_values) {
  Rng r(20260101);
  for (const std::size_t n : {2u, 7u, 40u, 100u}) {
    for (const double cond : {1e2, 1e8, 1e14}) {
      const auto sigma = geometric(n, 1.0, 1.0 / cond);
      const Mat a = known(r, n, n, sigma);
      const auto enc = svd_enclosure(a, static_cast<index_t>(n), static_cast<index_t>(n));
      STDG_CHECK(enc.ok);
      // The known values are exact up to the formation of the matrix (about 16 u ||A||_F).
      const double form = 1e-14 * std::sqrt(static_cast<double>(n));
      const double e1 = std::abs(enc.sigma_min - sigma.back()), e2 = std::abs(enc.sigma_max - sigma.front());
      std::printf("  known n %3zu cond %.0e: |err| smin %.2e smax %.2e, delta %.2e\n", n, cond, e1, e2, enc.delta);
      STDG_CHECK(e1 <= enc.delta + form);
      STDG_CHECK(e2 <= enc.delta + form);
    }
  }
}

STDG_TEST(enclosure_against_jacobi_oracle) {
  Rng r(7);
  for (const std::size_t n : {1u, 2u, 3u, 5u, 16u, 50u, 120u, 200u}) check_against_oracle("gaussian", gaussian(r, n, n), n, n);
  // Graded: rows and columns scaled over many decades.
  for (const std::size_t n : {10u, 60u, 150u}) {
    Mat a = gaussian(r, n, n);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j)
        a[i * n + j] *= std::pow(10.0, -6.0 * static_cast<double>(i) / static_cast<double>(n)) *
                        std::pow(10.0, -4.0 * static_cast<double>(j) / static_cast<double>(n));
    check_against_oracle("graded", a, n, n);
  }
  // Rectangular, tall and wide.
  check_against_oracle("tall", gaussian(r, 120, 40), 120, 40);
  check_against_oracle("wide", gaussian(r, 40, 120), 40, 120);
  check_against_oracle("one column", gaussian(r, 9, 1), 9, 1);
  check_against_oracle("one row", gaussian(r, 1, 9), 1, 9);
  {
    const auto sigma = geometric(30, 3.0, 1e-9);
    check_against_oracle("known tall cond 3e9", known(r, 80, 30, sigma), 80, 30);
  }
  // Sparse and banded (tridiagonal-like), as the steady Jacobians are.
  {
    const std::size_t n = 100;
    Mat a(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      a[i * n + i] = 2 + r.uniform();
      if (i + 1 < n) a[i * n + i + 1] = -1 - r.uniform();
      if (i > 0) a[i * n + i - 1] = -0.5 * r.uniform();
    }
    check_against_oracle("banded", a, n, n);
  }
}

STDG_TEST(enclosure_rank_deficient) {
  Rng r(99);
  // Exactly singular by a zero column, and by a repeated column.
  for (int kind = 0; kind < 3; ++kind) {
    const std::size_t n = 60;
    Mat a = gaussian(r, n, n);
    for (std::size_t i = 0; i < n; ++i) {
      if (kind == 0) a[i * n + 17] = 0;
      if (kind == 1) a[i * n + 40] = a[i * n + 3];
      if (kind == 2) a[i * n + 9] = 0.5 * a[i * n + 8] - 2 * a[i * n + 30];
    }
    const auto enc = svd_enclosure(a, static_cast<index_t>(n), static_cast<index_t>(n));
    const auto o = jacobi_oracle(a, n, n);
    STDG_CHECK(enc.ok && o.ok);
    // The true sigma_min is 0 (kind 2 up to 1 rounding of the combination): the enclosure holds it.
    std::printf("  deficient kind %d: sigma~_min %.2e, delta %.2e, oracle %.2e\n", kind, enc.sigma_min, enc.delta, o.smin);
    STDG_CHECK(enc.sigma_min <= enc.delta);
    STDG_CHECK(std::abs(enc.sigma_min - o.smin) <= enc.delta + o.delta);
    // Deficient by the rule of ADR 0026 on the computed values, whatever the band.
    const double gamma_n = 1e-12;
    STDG_CHECK(classify_rank(enc.sigma_min, enc.sigma_max, enc.delta, gamma_n, false) != RankOutcome::regular);
  }
}

STDG_TEST(table_regular_deficient_not_evaluated) {
  Rng r(2026);
  const std::size_t n = 40;
  const double gamma_n = 1e-9;
  auto enclose = [&](double smin) {
    std::vector<double> sigma = geometric(n, 1.0, 0.5);
    sigma.back() = smin;
    return svd_enclosure(known(r, n, n, sigma), static_cast<index_t>(n), static_cast<index_t>(n));
  };
  const auto probe = enclose(1e-3);  // for delta of this size
  STDG_CHECK(probe.ok);
  const double delta = probe.delta;
  STDG_CHECK(delta < 1e-10);  // far below gamma_n sigma_max: the table has a band
  // Far above the band: regular.
  {
    const auto e = enclose(1e-3);
    STDG_CHECK(classify_rank(e.sigma_min, e.sigma_max, e.delta, gamma_n, false) == RankOutcome::regular);
    STDG_CHECK(classify_rank(e.sigma_min, e.sigma_max, e.delta, gamma_n, true) == RankOutcome::deficient);  // pivot
  }
  // Inside the band: sigma_min = gamma_n sigma_max + delta / 2: not deficient (sigma~_min >
  // gamma_n sigma~_max) and not regular (sigma~_min - delta < gamma_n (sigma~_max + delta)).
  {
    const auto e = enclose(gamma_n * 1.0 + 0.5 * delta);
    std::printf("  band: sigma~_min %.4e, gamma_n sigma~_max %.4e, delta %.2e\n", e.sigma_min, gamma_n * e.sigma_max, e.delta);
    STDG_CHECK(classify_rank(e.sigma_min, e.sigma_max, e.delta, gamma_n, false) == RankOutcome::not_evaluated);
  }
  // Below: deficient.
  {
    const auto e = enclose(0.5 * gamma_n);
    STDG_CHECK(classify_rank(e.sigma_min, e.sigma_max, e.delta, gamma_n, false) == RankOutcome::deficient);
  }
  // Non-finite values and an infinite delta are never regular.
  const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  STDG_CHECK(classify_rank(nan, 1, 0, gamma_n, false) == RankOutcome::not_evaluated);
  STDG_CHECK(classify_rank(0.5, 1, inf, gamma_n, false) == RankOutcome::not_evaluated);
  STDG_CHECK(classify_rank(0.5, 1, 0, gamma_n, false) == RankOutcome::regular);
}

STDG_TEST(verdicts_agree_with_oracle_on_decided_cases) {
  Rng r(31337);
  const double gamma_n = 40 * 1.1102230246251565e-16;
  for (const double smin : {1e-1, 1e-6, 1e-11, 1e-14, 1e-15, 0.0}) {
    const std::size_t n = 30;
    std::vector<double> sigma = geometric(n, 1.0, 0.3);
    sigma.back() = smin;
    const Mat a = known(r, n, n, sigma);
    const auto enc = svd_enclosure(a, static_cast<index_t>(n), static_cast<index_t>(n));
    const auto o = jacobi_oracle(a, n, n);
    STDG_CHECK(enc.ok && o.ok);
    const auto ve = classify_rank(enc.sigma_min, enc.sigma_max, enc.delta, gamma_n, false);
    const auto vj = classify_rank(o.smin, o.smax, o.delta, gamma_n, false);
    std::printf("  smin %.0e: direct %s (delta %.1e), jacobi %s (delta %.1e)\n", smin, to_string(ve), enc.delta,
                to_string(vj), o.delta);
    // Where both decide they agree; neither ever says regular where the other says deficient.
    if (ve != RankOutcome::not_evaluated && vj != RankOutcome::not_evaluated) STDG_CHECK(ve == vj);
    STDG_CHECK(!(ve == RankOutcome::regular && vj == RankOutcome::deficient));
    STDG_CHECK(!(ve == RankOutcome::deficient && vj == RankOutcome::regular));
  }
}

STDG_TEST(enclosure_input_conventions) {
  Rng r(5);
  // The transpose has the same values.
  const Mat a = gaussian(r, 25, 60);
  Mat at(60 * 25);
  for (std::size_t i = 0; i < 25; ++i)
    for (std::size_t j = 0; j < 60; ++j) at[j * 25 + i] = a[i * 60 + j];
  const auto e1 = svd_enclosure(a, 25, 60), e2 = svd_enclosure(at, 60, 25);
  STDG_CHECK(e1.ok && e2.ok);
  STDG_CHECK(std::abs(e1.sigma_min - e2.sigma_min) <= e1.delta + e2.delta);
  STDG_CHECK(std::abs(e1.sigma_max - e2.sigma_max) <= e1.delta + e2.delta);
  STDG_CHECK(e1.d.size() == 25 && e1.e.size() == 24);
  // Non-finite and out-of-range entries give no values, not a wrong enclosure.
  Mat b = gaussian(r, 10, 10);
  b[13] = std::numeric_limits<double>::infinity();
  STDG_CHECK(!svd_enclosure(b, 10, 10).ok);
  b[13] = std::numeric_limits<double>::quiet_NaN();
  STDG_CHECK(!svd_enclosure(b, 10, 10).ok);
  b[13] = 1e200;
  STDG_CHECK(!svd_enclosure(b, 10, 10).ok);
  // The zero matrix.
  const auto z = svd_enclosure(Mat(36, 0.0), 6, 6);
  STDG_CHECK(z.ok && z.sigma_min == 0 && z.sigma_max == 0);
  // delta scales with ||A||_F (D16: derived from the matrix): doubling A doubles delta.
  const Mat c = gaussian(r, 30, 30);
  Mat c2 = c;
  for (auto& x : c2) x *= 2;
  const auto d1 = svd_enclosure(c, 30, 30), d2 = svd_enclosure(c2, 30, 30);
  STDG_CHECK(std::abs(d2.delta_reduction - 2 * d1.delta_reduction) <= 1e-12 * d2.delta_reduction);
  STDG_CHECK(std::abs(d2.sigma_max - 2 * d1.sigma_max) <= 4 * d2.delta);
}

STDG_TEST(jacobi_delta_conventions) {
  // Valid for moderate sweeps, +Inf where its validity limit is exceeded.
  STDG_CHECK(std::isfinite(jacobi_delta(200, 200, 12, 14.0, 5.0)));
  STDG_CHECK(jacobi_delta(200, 200, 12, 14.0, 5.0) > 0);
  STDG_CHECK(std::isinf(jacobi_delta(2000000000, 2000000000, 100, 1.0, 1.0)));
  // The sweep counter of jacobi_svd.
  Rng r(3);
  const Mat a = gaussian(r, 8, 8);
  std::vector<double> sv, V;
  int sweeps = 0;
  STDG_CHECK(jacobi_svd(a, 8, 8, sv, V, &sweeps));
  STDG_CHECK(sweeps >= 1 && sweeps <= jacobi_max_sweeps);
}

int main() { return stdg::test::run_all(); }
