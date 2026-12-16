#pragma once
// Block-tridiagonal ("line") factorization with low-rank couplings for one pipe. WP L1-E (#44).
//
// Row i of the pipe Jacobian couples x_{i-1}, x_i, x_{i+1}:
//     L_i x_{i-1} + B_i x_i + U_i x_{i+1} = r_i,     i = 0..K-1,
// with dense element blocks B_i (b x b, b = m(N+1)^2) and couplings L_i, U_i stored as LowRank of
// rank r <= m(N+1) (T1 Prop. 5.2). Periodic pipes also have the wrap couplings L_0 (to x_{K-1})
// and U_{K-1} (to x_0); their cyclic correction is a border of one element, handled by
// NetworkSolver (a periodic line is factored here only on its leading K-1 elements).
//
// Algorithm: block LU in natural order, partial pivoting inside each eliminated block,
//     D_0 = B_0,   W_i = D_i^{-1} U_i^L,   D_{i+1} = B_{i+1} - L_{i+1}^L [(L_{i+1}^R W_i) U_i^R],
// (superscripts L/R: left/right factor). Flops per element: (2/3) b^3 + 2 b^2 (r_L + r_U)
// + 4 b r_L r_U; the dense-coupling variant costs (2/3) b^3 + 4 b^3. Solve: 2 b^2 + 4 b r per
// element and sweep. Memory: K (b^2 + b r).
//
// Block growth: no pivoting between blocks (exchanging block rows i and i+1 would create fill in
// the second block superdiagonal and destroy the low-rank structure). The growth
// max|D_i| / max|B_i| and the LU pivot ratio are recorded per factorization. Iterative
// refinement against the unfactored blocks (NetworkSolverOptions::refine_steps) restores
// backward stability where growth occurs (L0-D: backward error 1.3e-13 at N = 6 without it).

#include <span>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/precond/low_rank.hpp"

namespace stdg::precond {

/// Diagnostics of a line (or network) factorization.
struct FactorStats {
  real max_growth = 0.0;       ///< max_i max|D_i| / max|B_i + shift_i| (1 without fill)
  real max_pivot_ratio = 0.0;  ///< max over blocks of max|U_kk| / min|U_kk| of the block LU
  double flops = 0.0;          ///< floating-point operations of the factorization (model count)
  index_t failed_block = -1;   ///< first block with a zero/non-finite pivot, or -1
};

class BlockLine {
public:
  BlockLine() = default;
  /// K elements of size b, all couplings of rank face_rank (< 0: dense, rank b).
  BlockLine(index_t K, index_t b, index_t face_rank, bool periodic = false);
  /// lower_rank[i] = rank of L_i, upper_rank[i] = rank of U_i (i = 0..K-1). Non-periodic lines
  /// need lower_rank[0] = upper_rank[K-1] = 0.
  BlockLine(index_t K, index_t b, std::vector<index_t> lower_rank,
            std::vector<index_t> upper_rank, bool periodic = false);

  [[nodiscard]] index_t elements() const noexcept { return K_; }
  [[nodiscard]] index_t block_size() const noexcept { return b_; }
  [[nodiscard]] index_t size() const noexcept { return K_ * b_; }
  [[nodiscard]] bool periodic() const noexcept { return periodic_; }

  /// Row-major b x b element block B_i.
  [[nodiscard]] std::span<real> diag(index_t i);
  [[nodiscard]] std::span<const real> diag(index_t i) const;
  /// Coupling of row i to x_{i-1} (to x_{K-1} for i = 0, periodic only).
  [[nodiscard]] LowRank& lower(index_t i);
  [[nodiscard]] const LowRank& lower(index_t i) const;
  /// Coupling of row i to x_{i+1} (to x_0 for i = K-1, periodic only).
  [[nodiscard]] LowRank& upper(index_t i);
  [[nodiscard]] const LowRank& upper(index_t i) const;

  void set_zero() noexcept;
  /// y += M x over all K elements (wrap couplings included if periodic).
  void apply_add(std::span<const real> x, std::span<real> y) const;
  /// In-place scaling M <- diag(row) M diag(col) (both of size()).
  void scale(std::span<const real> row, std::span<const real> col);

  /// Factorize the leading `active` elements (default: all; a periodic line needs active <= K-1)
  /// of M + diag(shift). `shift` is empty or has size() entries (only the leading active*b are
  /// read). Returns false on a zero/non-finite pivot (stats().failed_block).
  bool factorize(std::span<const real> shift = {}, index_t active = -1);
  [[nodiscard]] bool factorized() const noexcept { return factorized_; }
  [[nodiscard]] index_t active() const noexcept { return n_; }
  /// v <- M_active^{-1} v, v.size() == active() * b. Uses internal workspace: not thread-safe.
  void solve_in_place(std::span<real> v) const;
  [[nodiscard]] const FactorStats& stats() const noexcept { return stats_; }

private:
  [[nodiscard]] std::size_t idx(index_t i) const;
  index_t K_ = 0, b_ = 0, n_ = 0;
  bool periodic_ = false, factorized_ = false;
  std::vector<real> B_;
  std::vector<LowRank> lower_, upper_;
  std::vector<real> D_;                // LU of the eliminated blocks
  std::vector<index_t> piv_;
  std::vector<std::vector<real>> W_;   // W_i = D_i^{-1} U_i^L, row-major b x r_U(i)
  mutable std::vector<real> work_;
  FactorStats stats_;
};

}  // namespace stdg::precond
