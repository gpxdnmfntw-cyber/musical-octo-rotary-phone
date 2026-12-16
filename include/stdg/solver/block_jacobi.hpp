#pragma once
// Block-Jacobi preconditioner storage with dense LU per block. Owner: WP L0-C.

#include <span>
#include <vector>

#include "stdg/core.hpp"

namespace stdg::solver {

/// Block-diagonal matrix P = diag(P_0, ..., P_{m-1}) acting on a vector whose
/// unknowns are stored block-contiguously (block e occupies entries
/// [offset(e), offset(e) + block_size(e))). Block sizes may differ (pipes of
/// different degree, heat structures, kinetics), storage is one contiguous
/// array of row-major dense blocks.
///
/// Usage: set_zero(); fill block(e) for all e; factorize(); then
/// solve_in_place(v) computes v <- P^{-1} v.
class BlockJacobi {
public:
  BlockJacobi() = default;
  explicit BlockJacobi(std::vector<index_t> block_sizes);
  BlockJacobi(index_t num_blocks, index_t block_size);

  [[nodiscard]] index_t num_blocks() const noexcept { return static_cast<index_t>(sizes_.size()); }
  /// Total number of unknowns (sum of block sizes).
  [[nodiscard]] index_t size() const noexcept { return n_; }
  [[nodiscard]] index_t block_size(index_t e) const { return sizes_[check(e)]; }
  /// First unknown of block e.
  [[nodiscard]] index_t offset(index_t e) const { return row_off_[check(e)]; }

  /// Row-major block_size(e)^2 entries of block e. Writing to it after
  /// factorize() invalidates the factorization until factorize() is called again.
  [[nodiscard]] std::span<real> block(index_t e);
  [[nodiscard]] std::span<const real> block(index_t e) const;

  void set_zero() noexcept;

  /// LU-factorize all blocks in place. Returns true on success; on failure
  /// failed_block() is the first block with a zero/non-finite pivot.
  bool factorize();
  [[nodiscard]] bool factorized() const noexcept { return factorized_; }
  [[nodiscard]] index_t failed_block() const noexcept { return failed_; }

  /// v <- P^{-1} v. Requires factorized(); v.size() == size().
  void solve_in_place(std::span<real> v) const;

  /// y <- P x using the (unfactorized) blocks. Requires !factorized().
  void apply(std::span<const real> x, std::span<real> y) const;

private:
  [[nodiscard]] std::size_t check(index_t e) const;
  void build();

  std::vector<index_t> sizes_;
  std::vector<index_t> row_off_;  // unknown offset per block
  std::vector<index_t> mat_off_;  // offset of block in data_
  std::vector<real> data_;
  std::vector<index_t> piv_;      // pivots, indexed like unknowns
  index_t n_ = 0;
  index_t failed_ = -1;
  bool factorized_ = false;
};

}  // namespace stdg::solver
