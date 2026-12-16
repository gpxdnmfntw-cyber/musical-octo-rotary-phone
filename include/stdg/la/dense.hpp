#pragma once
// Small dense linear-algebra kernels: row-major Dense matrix, Householder QR and
// equality-constrained least squares (moved from stdg::geom::detail, issue #32; shared by
// the geometry fitter and, later, heat-structure and property fits).
//
// References: G.H. Golub & C.F. Van Loan, "Matrix Computations", 4th ed. (2013),
// Sect. 5.2 (Householder QR) and 6.2 (equality-constrained least squares by the
// null-space method).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "stdg/core.hpp"

namespace stdg::la {

/// Row-major dense matrix.
struct Dense {
  std::size_t rows = 0, cols = 0;
  std::vector<real> a;
  Dense() = default;
  Dense(std::size_t r, std::size_t c) : rows(r), cols(c), a(r * c, 0.0) {}
  real& operator()(std::size_t i, std::size_t j) { return a[i * cols + j]; }
  real operator()(std::size_t i, std::size_t j) const { return a[i * cols + j]; }
};

/// Householder QR of an m x n matrix (m >= n), stored compactly. Q is applied through
/// the reflectors, never formed unless requested.
class HouseholderQR {
public:
  explicit HouseholderQR(Dense A) : qr_(std::move(A)), beta_(qr_.cols, 0.0) {
    const std::size_t m = qr_.rows, n = qr_.cols;
    expects(m >= n, "HouseholderQR needs rows >= cols");
    for (std::size_t k = 0; k < n; ++k) {
      real nrm = 0.0;
      for (std::size_t i = k; i < m; ++i) nrm = std::hypot(nrm, qr_(i, k));
      if (nrm == 0.0) continue;  // zero column: reflector is the identity
      const real alpha = qr_(k, k) >= 0.0 ? -nrm : nrm;
      const real v0 = qr_(k, k) - alpha;
      // v = (1, qr(k+1:,k)/v0); beta = -v0/alpha  (so H = I - beta v v^T)
      for (std::size_t i = k + 1; i < m; ++i) qr_(i, k) /= v0;
      beta_[k] = -v0 / alpha;
      qr_(k, k) = alpha;
      for (std::size_t j = k + 1; j < n; ++j) {
        real s = qr_(k, j);
        for (std::size_t i = k + 1; i < m; ++i) s += qr_(i, k) * qr_(i, j);
        s *= beta_[k];
        qr_(k, j) -= s;
        for (std::size_t i = k + 1; i < m; ++i) qr_(i, j) -= s * qr_(i, k);
      }
    }
  }

  [[nodiscard]] std::size_t rows() const { return qr_.rows; }
  [[nodiscard]] std::size_t cols() const { return qr_.cols; }
  [[nodiscard]] real r(std::size_t i, std::size_t j) const { return qr_(i, j); }

  /// y <- Q^T y
  void apply_qt(std::vector<real>& y) const {
    for (std::size_t k = 0; k < qr_.cols; ++k) reflect(k, y);
  }
  /// y <- Q y
  void apply_q(std::vector<real>& y) const {
    for (std::size_t k = qr_.cols; k-- > 0;) reflect(k, y);
  }

  /// Smallest and largest |R_kk| ratio: a cheap rank/conditioning indicator.
  [[nodiscard]] real diag_ratio() const {
    real lo = std::abs(qr_(0, 0)), hi = lo;
    for (std::size_t k = 1; k < qr_.cols; ++k) {
      lo = std::min(lo, std::abs(qr_(k, k)));
      hi = std::max(hi, std::abs(qr_(k, k)));
    }
    return hi == 0.0 ? 0.0 : lo / hi;
  }

  /// Least-squares solution of min |A x - b| (b has `rows()` entries).
  [[nodiscard]] std::vector<real> solve_ls(std::vector<real> b) const {
    apply_qt(b);
    const std::size_t n = qr_.cols;
    std::vector<real> x(n, 0.0);
    for (std::size_t i = n; i-- > 0;) {
      real s = b[i];
      for (std::size_t j = i + 1; j < n; ++j) s -= qr_(i, j) * x[j];
      x[i] = s / qr_(i, i);
    }
    return x;
  }

private:
  void reflect(std::size_t k, std::vector<real>& y) const {
    if (beta_[k] == 0.0) return;
    real s = y[k];
    for (std::size_t i = k + 1; i < qr_.rows; ++i) s += qr_(i, k) * y[i];
    s *= beta_[k];
    y[k] -= s;
    for (std::size_t i = k + 1; i < qr_.rows; ++i) y[i] -= s * qr_(i, k);
  }

  Dense qr_;
  std::vector<real> beta_;
};

/// Equality-constrained least squares  min |A c - b|  s.t.  C c = e  for several
/// right-hand sides sharing A and C (null-space method, Golub & Van Loan Sect. 6.2.3).
///  A: m x n, C: k x n with full row rank k <= n, m >= n - k.
/// b[r], e[r]: right-hand sides. Returns the n-vectors c[r].
struct ConstrainedLS {
  std::vector<std::vector<real>> c;
  real min_diag_ratio = 1.0;  ///< conditioning indicator of the two QR factorizations
  /// Rank deficiency detected (min_diag_ratio below 1e3 eps): the solution is not computed
  /// (c is all zeros) so that no division by a vanishing R_ii occurs.
  bool singular = false;
};

[[nodiscard]] inline ConstrainedLS constrained_lsq(const Dense& A, const Dense& C,
                                                   const std::vector<std::vector<real>>& b,
                                                   const std::vector<std::vector<real>>& e) {
  const std::size_t n = A.cols, k = C.rows, m = A.rows, nrhs = b.size();
  expects(k <= n && m + k >= n, "constrained_lsq: bad dimensions");
  ConstrainedLS out;
  out.c.assign(nrhs, std::vector<real>(n, 0.0));

  // Q (n x n) of C^T = Q [R; 0], formed explicitly (n is small).
  std::vector<std::vector<real>> Qcols(n, std::vector<real>(n, 0.0));
  std::optional<HouseholderQR> cqr;
  if (k > 0) {
    Dense Ct(n, k);
    for (std::size_t i = 0; i < k; ++i)
      for (std::size_t j = 0; j < n; ++j) Ct(j, i) = C(i, j);
    cqr.emplace(std::move(Ct));
    out.min_diag_ratio = std::min(out.min_diag_ratio, cqr->diag_ratio());
    if (out.min_diag_ratio < 1e3 * std::numeric_limits<real>::epsilon()) {
      out.singular = true;
      return out;
    }
    for (std::size_t j = 0; j < n; ++j) {
      Qcols[j][j] = 1.0;
      cqr->apply_q(Qcols[j]);
    }
  } else {
    for (std::size_t j = 0; j < n; ++j) Qcols[j][j] = 1.0;
  }

  // particular solution: R^T y1 = e (forward substitution), c_p = Q1 y1
  std::vector<std::vector<real>> cp(nrhs, std::vector<real>(n, 0.0));
  for (std::size_t r = 0; r < nrhs; ++r) {
    std::vector<real> y1(k, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
      real s = e[r][i];
      for (std::size_t j = 0; j < i; ++j) s -= cqr->r(j, i) * y1[j];
      y1[i] = s / cqr->r(i, i);
    }
    for (std::size_t j = 0; j < k; ++j)
      for (std::size_t i = 0; i < n; ++i) cp[r][i] += Qcols[j][i] * y1[j];
  }

  const std::size_t nf = n - k;  // dimension of the null space
  std::optional<HouseholderQR> aqr;
  if (nf > 0) {
    Dense AZ(m, nf);  // A Q2
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t j = 0; j < nf; ++j) {
        real s = 0.0;
        for (std::size_t l = 0; l < n; ++l) s += A(i, l) * Qcols[k + j][l];
        AZ(i, j) = s;
      }
    aqr.emplace(std::move(AZ));
    out.min_diag_ratio = std::min(out.min_diag_ratio, aqr->diag_ratio());
    if (out.min_diag_ratio < 1e3 * std::numeric_limits<real>::epsilon()) {
      out.singular = true;
      return out;
    }
  }
  for (std::size_t r = 0; r < nrhs; ++r) {
    out.c[r] = cp[r];
    if (nf == 0) continue;
    std::vector<real> rhs = b[r];
    for (std::size_t i = 0; i < m; ++i) {
      real s = 0.0;
      for (std::size_t l = 0; l < n; ++l) s += A(i, l) * cp[r][l];
      rhs[i] -= s;
    }
    const std::vector<real> y2 = aqr->solve_ls(std::move(rhs));
    for (std::size_t j = 0; j < nf; ++j)
      for (std::size_t i = 0; i < n; ++i) out.c[r][i] += Qcols[k + j][i] * y2[j];
  }
  return out;
}

}  // namespace stdg::la
