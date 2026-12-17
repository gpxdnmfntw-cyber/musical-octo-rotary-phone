#pragma once
// Independent long-double references for the kinetics tests (WP L2b-PK): Gauss-Legendre
// quadrature, the matrix exponential (scaling and squaring), and a Gauss-Legendre implicit
// Runge-Kutta integrator (s stages, order 2s) with Newton iteration. They share no code with
// the DG implementation.
#include <cmath>
#include <functional>
#include <vector>

namespace ref {

using ld = long double;
using Vec = std::vector<ld>;
using Mat = std::vector<ld>;  // row-major

/// Gauss-Legendre nodes/weights on [-1, 1] (Newton on P_n).
inline void gauss_legendre(int n, Vec& x, Vec& w) {
  x.assign(static_cast<std::size_t>(n), 0);
  w.assign(static_cast<std::size_t>(n), 0);
  const ld pi = 3.141592653589793238462643383279502884L;
  for (int i = 0; i < n; ++i) {
    ld z = std::cos(pi * (i + 0.75L) / (n + 0.5L)), dp = 0;
    for (int it = 0; it < 100; ++it) {
      ld p0 = 1, p1 = z;
      for (int k = 2; k <= n; ++k) {
        const ld p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
        p0 = p1;
        p1 = p2;
      }
      dp = n * (z * p1 - p0) / (z * z - 1);
      const ld dz = p1 / dp;
      z -= dz;
      if (std::abs(dz) < 1e-30L) break;
    }
    x[static_cast<std::size_t>(i)] = z;
    w[static_cast<std::size_t>(i)] = 2 / ((1 - z * z) * dp * dp);
  }
}

inline Vec solve(Mat A, Vec b) {
  const std::size_t n = b.size();
  for (std::size_t c = 0; c < n; ++c) {
    std::size_t p = c;
    for (std::size_t r = c + 1; r < n; ++r)
      if (std::abs(A[r * n + c]) > std::abs(A[p * n + c])) p = r;
    for (std::size_t k = 0; k < n; ++k) std::swap(A[c * n + k], A[p * n + k]);
    std::swap(b[c], b[p]);
    for (std::size_t r = c + 1; r < n; ++r) {
      const ld f = A[r * n + c] / A[c * n + c];
      if (f == 0) continue;
      for (std::size_t k = c; k < n; ++k) A[r * n + k] -= f * A[c * n + k];
      b[r] -= f * b[c];
    }
  }
  Vec x(n);
  for (std::size_t i = n; i-- > 0;) {
    ld s = b[i];
    for (std::size_t k = i + 1; k < n; ++k) s -= A[i * n + k] * x[k];
    x[i] = s / A[i * n + i];
  }
  return x;
}

inline Mat matmul(const Mat& A, const Mat& B, std::size_t n) {
  Mat C(n * n, 0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t k = 0; k < n; ++k)
      for (std::size_t j = 0; j < n; ++j) C[i * n + j] += A[i * n + k] * B[k * n + j];
  return C;
}

/// exp(A t) by scaling and squaring with a degree-30 Taylor polynomial.
inline Mat expm(const Mat& A, std::size_t n, ld t) {
  ld nrm = 0;
  for (std::size_t i = 0; i < n; ++i) {
    ld s = 0;
    for (std::size_t j = 0; j < n; ++j) s += std::abs(A[i * n + j]);
    nrm = std::max(nrm, s);
  }
  int sq = 0;
  ld sc = t;
  while (std::abs(sc) * nrm > 0.25L) {
    sc /= 2;
    ++sq;
  }
  Mat B(n * n), E(n * n, 0), T(n * n, 0);
  for (std::size_t i = 0; i < n * n; ++i) B[i] = A[i] * sc;
  for (std::size_t i = 0; i < n; ++i) E[i * n + i] = T[i * n + i] = 1;
  for (int k = 1; k <= 30; ++k) {
    T = matmul(T, B, n);
    for (auto& v : T) v /= k;
    for (std::size_t i = 0; i < n * n; ++i) E[i] += T[i];
  }
  for (int k = 0; k < sq; ++k) E = matmul(E, E, n);
  return E;
}

/// Gauss-Legendre IRK (s stages, order 2s) for y' = f(t, y) with Jacobian J(t, y), constant
/// step; Newton on the stage equations until the update is at round-off.
struct GaussIRK {
  int s;
  Vec c, b;
  Mat a;
  explicit GaussIRK(int stages) : s(stages) {
    Vec x, w;
    gauss_legendre(s, x, w);
    c.resize(static_cast<std::size_t>(s));
    b.resize(static_cast<std::size_t>(s));
    for (int i = 0; i < s; ++i) {
      c[static_cast<std::size_t>(i)] = (x[static_cast<std::size_t>(i)] + 1) / 2;
      b[static_cast<std::size_t>(i)] = w[static_cast<std::size_t>(i)] / 2;
    }
    // a_ij = int_0^{c_i} l_j(t) dt (Lagrange basis on c), via exact integration of monomials:
    // solve V^T alpha = e for the monomial coefficients of l_j.
    const std::size_t S = static_cast<std::size_t>(s);
    a.assign(S * S, 0);
    for (std::size_t j = 0; j < S; ++j) {
      Mat V(S * S);
      for (std::size_t i = 0; i < S; ++i)
        for (std::size_t k = 0; k < S; ++k) V[i * S + k] = std::pow(c[i], static_cast<ld>(k));
      Vec e(S, 0);
      e[j] = 1;
      const Vec coef = solve(V, e);
      for (std::size_t i = 0; i < S; ++i) {
        ld v = 0;
        for (std::size_t k = 0; k < S; ++k) v += coef[k] * std::pow(c[i], static_cast<ld>(k + 1)) / static_cast<ld>(k + 1);
        a[i * S + j] = v;
      }
    }
  }
  using F = std::function<Vec(ld, const Vec&)>;
  using J = std::function<Mat(ld, const Vec&)>;
  Vec step(const F& f, const J& jac, ld t, const Vec& y, ld h) const {
    const std::size_t m = y.size(), S = static_cast<std::size_t>(s);
    std::vector<Vec> K(S, f(t, y));
    for (int it = 0; it < 60; ++it) {
      // G(K)_i = K_i - f(t + c_i h, y + h sum_j a_ij K_j)
      std::vector<Vec> Y(S, y);
      for (std::size_t i = 0; i < S; ++i)
        for (std::size_t j = 0; j < S; ++j)
          for (std::size_t q = 0; q < m; ++q) Y[i][q] += h * a[i * S + j] * K[j][q];
      Vec G(S * m), Big(S * m * S * m, 0);
      for (std::size_t i = 0; i < S; ++i) {
        const Vec fi = f(t + c[i] * h, Y[i]);
        const Mat Ji = jac(t + c[i] * h, Y[i]);
        for (std::size_t q = 0; q < m; ++q) G[i * m + q] = K[i][q] - fi[q];
        for (std::size_t j = 0; j < S; ++j)
          for (std::size_t q = 0; q < m; ++q)
            for (std::size_t r = 0; r < m; ++r)
              Big[(i * m + q) * S * m + j * m + r] = (i == j && q == r ? 1 : 0) - h * a[i * S + j] * Ji[q * m + r];
      }
      const Vec d = solve(Big, G);
      ld dn = 0, kn = 0;
      for (std::size_t i = 0; i < S; ++i)
        for (std::size_t q = 0; q < m; ++q) {
          K[i][q] -= d[i * m + q];
          dn = std::max(dn, std::abs(d[i * m + q]));
          kn = std::max(kn, std::abs(K[i][q]));
        }
      if (dn <= 1e-17L * (kn + 1e-300L)) break;
    }
    Vec yn = y;
    for (std::size_t i = 0; i < S; ++i)
      for (std::size_t q = 0; q < m; ++q) yn[q] += h * b[i] * K[i][q];
    return yn;
  }
};

}  // namespace ref
