#pragma once
// Block-Jacobi preconditioner storage with dense LU per block. Owner: WP L0-C.

#include <span>
#include <vector>

#include "stdg/core.hpp"

namespace stdg::solver {

/// Conditioning safeguards applied by BlockJacobi::factorize().
struct BlockLuOptions {
  /// Optional: reject a block if max|U_ii| / min|U_ii| exceeds this value.
  /// Default 0 = report only (PLAN.md D16: no hand-picked solver thresholds;
  /// only exactly singular / non-finite factors and non-finite P^{-1}v are rejected).
  real max_pivot_ratio = 0;
  /// Also compute the Hager/Higham reciprocal 1-norm condition estimate of
  /// every block (O(b^2) extra per block; for diagnostics, see
  /// BlockReport::rcond) and reject blocks with rcond < min_rcond.
  bool estimate_condition = false;
  real min_rcond = 0;  ///< <= 0: report only (needs estimate_condition)
};

/// Why a block was rejected (or `ok`).
enum class BlockHealth {
  ok,
  singular,          ///< exactly zero or non-finite pivot
  nonfinite,         ///< NaN/Inf in the factors (e.g. in the strictly upper triangle)
  ill_conditioned,   ///< pivot ratio above max_pivot_ratio or rcond below min_rcond
};

[[nodiscard]] const char* to_string(BlockHealth h) noexcept;

/// Per-block result of the last factorize().
struct BlockReport {
  BlockHealth health = BlockHealth::ok;
  real pivot_ratio = 1;  ///< max|U_ii| / min|U_ii|
  real rcond = -1;       ///< reciprocal 1-norm condition estimate; -1 if not computed
};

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

  /// LU-factorize all blocks in place and check their conditioning (see
  /// BlockLuOptions). All blocks are processed; returns true if every block is
  /// healthy. On failure failed_block() is the first rejected block and
  /// reports() tells why. After a failure the object is not usable for solves.
  bool factorize(const BlockLuOptions& options = {});
  [[nodiscard]] bool factorized() const noexcept { return factorized_; }
  [[nodiscard]] index_t failed_block() const noexcept { return failed_; }
  /// Per-block report of the last factorize() (empty before the first call).
  [[nodiscard]] std::span<const BlockReport> reports() const noexcept { return reports_; }
  /// Worst pivot ratio over all blocks of the last factorize().
  [[nodiscard]] real max_pivot_ratio() const noexcept { return max_ratio_; }
  /// Smallest rcond estimate over all blocks (-1 if not estimated).
  [[nodiscard]] real min_rcond() const noexcept { return min_rcond_; }

  /// v <- P^{-1} v. Requires factorized(); v.size() == size().
  void solve_in_place(std::span<real> v) const;
  /// Like solve_in_place, and returns false if the result contains NaN/Inf
  /// (a cheap O(size) check; the KINSOL wrapper reports this as a recoverable
  /// preconditioner failure so that KINSOL rebuilds the preconditioner).
  [[nodiscard]] bool solve_checked(std::span<real> v) const;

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
  std::vector<BlockReport> reports_;
  real max_ratio_ = 1;
  real min_rcond_ = -1;
  index_t n_ = 0;
  index_t failed_ = -1;
  bool factorized_ = false;
};

}  // namespace stdg::solver
