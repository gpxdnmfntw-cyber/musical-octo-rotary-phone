#pragma once
// Low-rank factored matrices M = L R (L: rows x rank, R: rank x cols). WP L1-E (#44).
//
// The inter-element coupling blocks of the slab Jacobian depend on the neighbour only through
// its face trace and map into the face lifting: rank <= m(N+1) for an element block of size
// b = m(N+1)^2 (T1 Prop. 5.2b). Storing them as L R makes the block-tridiagonal elimination cost
// (2/3) b^3 + O(b^2 r) per element instead of about 2 b^3 (T1 Rem. 5.5: flop model 1 + 6r/b
// relative to block-Jacobi).

#include <span>
#include <vector>

#include "stdg/core.hpp"

namespace stdg::precond {

/// M = L R with L (rows x rank) and R (rank x cols), both row-major. rank = 0 is the zero matrix.
class LowRank {
public:
  LowRank() = default;
  LowRank(index_t rows, index_t cols, index_t rank)
      : rows_(rows), cols_(cols), rank_(rank),
        left_(static_cast<std::size_t>(rows * rank), 0.0),
        right_(static_cast<std::size_t>(rank * cols), 0.0) {
    expects(rows >= 0 && cols >= 0 && rank >= 0, "LowRank: negative dimension");
  }

  [[nodiscard]] index_t rows() const noexcept { return rows_; }
  [[nodiscard]] index_t cols() const noexcept { return cols_; }
  [[nodiscard]] index_t rank() const noexcept { return rank_; }
  /// Row-major rows x rank factor.
  [[nodiscard]] std::span<real> left() noexcept { return left_; }
  [[nodiscard]] std::span<const real> left() const noexcept { return left_; }
  /// Row-major rank x cols factor.
  [[nodiscard]] std::span<real> right() noexcept { return right_; }
  [[nodiscard]] std::span<const real> right() const noexcept { return right_; }

  void set_zero() noexcept;
  /// y += alpha M x. `work` needs rank() entries (no allocation).
  void apply_add(std::span<const real> x, std::span<real> y, std::span<real> work,
                 real alpha = 1.0) const;
  /// out(i, j) += alpha M(i, j); `out` is row-major with leading dimension ld >= cols().
  void add_to_dense(std::span<real> out, index_t ld, real alpha = 1.0) const;
  /// Row and column scaling in place: M <- diag(row) M diag(col) (row: rows(), col: cols()).
  void scale(std::span<const real> row, std::span<const real> col) noexcept;

private:
  index_t rows_ = 0, cols_ = 0, rank_ = 0;
  std::vector<real> left_, right_;
};

/// Numerical-rank factorization of a dense row-major rows x cols matrix by modified Gram-Schmidt
/// with column pivoting and reorthogonalization (rank-revealing QR, Golub & Van Loan 2013,
/// Sect. 5.4.2): M Pi = Q R, truncated where the largest remaining column norm drops below
/// rtol times the first one. Returns L = Q_k (rows x k), R_k Pi^T (k x cols).
[[nodiscard]] LowRank compress(std::span<const real> m, index_t rows, index_t cols, real rtol);

}  // namespace stdg::precond
