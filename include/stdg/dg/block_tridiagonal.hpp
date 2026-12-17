#pragma once
// (Cyclic) block-tridiagonal matrices and their direct solve: the "line" preconditioner
// of T1 Rem. 5.5 / contract C10. Owner: WP L0-D.
//
// Row i of the system couples x_{i-1}, x_i, x_{i+1}:
//     A_i x_{i-1} + B_i x_i + C_i x_{i+1} = r_i,   i = 0..K-1,
// with indices taken modulo K if periodic (A_0 and C_{K-1} are then the corner blocks)
// and A_0 = C_{K-1} = 0 otherwise. In 1D the slab Jacobian has exactly this structure
// (T1 Prop. 5.2), so the factorization is an exact Jacobian solve for one pipe.
//
// Algorithm: block Gaussian elimination in natural order, without pivoting between blocks
// (dense LU with partial pivoting inside each diagonal block). For the periodic case the
// fill of the corner blocks is carried in a last block column E_i (rows 0..K-2) and in a
// last block row F_i (columns 0..K-2), the standard bordered elimination of a cyclic
// tridiagonal system (e.g. G.H. Golub & C.F. Van Loan, "Matrix Computations", 4th ed.,
// JHU Press 2013, Sect. 4.5, for block tridiagonal LU). Cost: about 4 K b^3 flops
// (b = block size) for the factorization, versus K b^3 * 2/3 for element-block Jacobi.
// Stability: there is no pivoting between blocks, so the elimination is not
// unconditionally stable. The slab Jacobian is NOT block diagonally dominant in general
// (at large nu the face couplings exceed the element blocks), and the multipliers
// X_i = D_i^{-1} C_i can grow: about 1e1 for smooth advection, up to 1e5-1e6 for Burgers
// with Godunov fluxes at nu = 100 and large data. The normwise backward error grows with
// them (N.J. Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed., SIAM 2002,
// Ch. 13). factorize() therefore records the growth estimate
//   growth() = max_i max(||D_i^{-1} C_i||_inf, ||D_i^{-1} E_i||_inf),
// which users can monitor. As a preconditioner this is harmless (GMRES corrects it). As a
// direct solver, large growth calls for block pivoting or one step of iterative refinement
// (not implemented). A zero pivot is reported by factorize().

#include <span>
#include <vector>

#include "stdg/core.hpp"

namespace stdg::dg {

class BlockTridiagonal {
public:
  BlockTridiagonal() = default;
  /// K block rows of size b; periodic adds the corner couplings. Requires K >= 3.
  BlockTridiagonal(index_t K, index_t b, bool periodic);

  [[nodiscard]] index_t rows() const noexcept { return K_; }
  [[nodiscard]] index_t block_size() const noexcept { return b_; }
  [[nodiscard]] bool periodic() const noexcept { return periodic_; }

  /// Row-major b x b blocks of row i: lower (coupling to i-1), diagonal, upper (to i+1).
  /// Writing invalidates a previous factorization.
  [[nodiscard]] std::span<real> lower(index_t i);
  [[nodiscard]] std::span<real> diag(index_t i);
  [[nodiscard]] std::span<real> upper(index_t i);
  /// Read-only views of the (unfactorized) input blocks; a factorization stays valid.
  [[nodiscard]] std::span<const real> lower(index_t i) const;
  [[nodiscard]] std::span<const real> diag(index_t i) const;
  [[nodiscard]] std::span<const real> upper(index_t i) const;
  /// True after a successful factorize() with no write to the blocks since.
  [[nodiscard]] bool factorized() const noexcept { return factorized_; }

  void set_zero() noexcept;
  /// y <- M x with the (unfactorized) blocks.
  void apply(std::span<const real> x, std::span<real> y) const;
  /// Factorize; false on a zero/non-finite pivot.
  bool factorize();
  /// Growth estimate of the last factorization (see header comment); 0 before.
  [[nodiscard]] real growth() const noexcept { return growth_; }
  /// v <- M^{-1} v. Requires a successful factorize().
  void solve_in_place(std::span<real> v) const;

private:
  [[nodiscard]] std::size_t blk(index_t i) const;
  index_t K_ = 0, b_ = 0;
  bool periodic_ = false;
  bool factorized_ = false;
  real growth_ = 0;
  std::vector<real> A_, B_, C_;  // input blocks
  // factorization
  std::vector<real> D_;          // LU of the eliminated diagonal blocks D_0..D_{K-1}
  std::vector<index_t> piv_;
  std::vector<real> E_;          // last-column fill, rows 0..K-2
  std::vector<real> F_;          // last-row multipliers' sources, columns 0..K-2
  std::vector<real> U_;          // upper blocks used in elimination (C_i, 0 for i = K-2 if periodic)
};

}  // namespace stdg::dg
