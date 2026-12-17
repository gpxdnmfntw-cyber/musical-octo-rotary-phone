// (Cyclic) block-tridiagonal factorization. Owner: WP L0-D.

#include "stdg/dg/block_tridiagonal.hpp"

#include <algorithm>
#include <cmath>

#include "stdg/solver/dense_lu.hpp"

namespace stdg::dg {

namespace {

// C -= A B (b x b row-major).
void gemm_sub(std::span<const real> A, std::span<const real> B, std::span<real> C, std::size_t b) {
  for (std::size_t i = 0; i < b; ++i)
    for (std::size_t k = 0; k < b; ++k) {
      const real a = A[i * b + k];
      for (std::size_t j = 0; j < b; ++j) C[i * b + j] -= a * B[k * b + j];
    }
}

// y -= A x.
void gemv_sub(std::span<const real> A, std::span<const real> x, std::span<real> y, std::size_t b) {
  for (std::size_t i = 0; i < b; ++i) {
    real s = 0;
    for (std::size_t j = 0; j < b; ++j) s += A[i * b + j] * x[j];
    y[i] -= s;
  }
}

real norm_inf(std::span<const real> A, std::size_t b) {
  real m = 0;
  for (std::size_t i = 0; i < b; ++i) {
    real r = 0;
    for (std::size_t j = 0; j < b; ++j) r += std::abs(A[i * b + j]);
    m = std::max(m, r);
  }
  return m;
}

// X <- D^{-1} X column by column (D given by its LU).
void lu_solve_matrix(std::span<const real> lu, std::span<const index_t> piv, std::span<real> X,
                     std::size_t b, std::vector<real>& col) {
  col.resize(b);
  for (std::size_t j = 0; j < b; ++j) {
    for (std::size_t i = 0; i < b; ++i) col[i] = X[i * b + j];
    solver::lu_solve(lu, static_cast<index_t>(b), piv, col);
    for (std::size_t i = 0; i < b; ++i) X[i * b + j] = col[i];
  }
}

}  // namespace

BlockTridiagonal::BlockTridiagonal(index_t K, index_t b, bool periodic)
    : K_(K), b_(b), periodic_(periodic) {
  expects(K >= 3 && b >= 1, "BlockTridiagonal: K >= 3, b >= 1");
  const auto n = static_cast<std::size_t>(K) * static_cast<std::size_t>(b * b);
  A_.assign(n, 0.0);
  B_.assign(n, 0.0);
  C_.assign(n, 0.0);
}

std::size_t BlockTridiagonal::blk(index_t i) const {
  expects(i >= 0 && i < K_, "BlockTridiagonal: block row out of range");
  return static_cast<std::size_t>(i) * static_cast<std::size_t>(b_ * b_);
}

std::span<real> BlockTridiagonal::lower(index_t i) {
  factorized_ = false;
  return std::span<real>(A_).subspan(blk(i), static_cast<std::size_t>(b_ * b_));
}
std::span<real> BlockTridiagonal::diag(index_t i) {
  factorized_ = false;
  return std::span<real>(B_).subspan(blk(i), static_cast<std::size_t>(b_ * b_));
}
std::span<real> BlockTridiagonal::upper(index_t i) {
  factorized_ = false;
  return std::span<real>(C_).subspan(blk(i), static_cast<std::size_t>(b_ * b_));
}

std::span<const real> BlockTridiagonal::lower(index_t i) const {
  return std::span<const real>(A_).subspan(blk(i), static_cast<std::size_t>(b_ * b_));
}
std::span<const real> BlockTridiagonal::diag(index_t i) const {
  return std::span<const real>(B_).subspan(blk(i), static_cast<std::size_t>(b_ * b_));
}
std::span<const real> BlockTridiagonal::upper(index_t i) const {
  return std::span<const real>(C_).subspan(blk(i), static_cast<std::size_t>(b_ * b_));
}

void BlockTridiagonal::set_zero() noexcept {
  std::fill(A_.begin(), A_.end(), 0.0);
  std::fill(B_.begin(), B_.end(), 0.0);
  std::fill(C_.begin(), C_.end(), 0.0);
  factorized_ = false;
}

void BlockTridiagonal::apply(std::span<const real> x, std::span<real> y) const {
  const auto b = static_cast<std::size_t>(b_);
  const auto K = static_cast<std::size_t>(K_);
  expects(x.size() == K * b && y.size() == K * b, "BlockTridiagonal::apply: sizes");
  std::fill(y.begin(), y.end(), 0.0);
  for (std::size_t i = 0; i < K; ++i) {
    auto yi = y.subspan(i * b, b);
    auto acc = [&](const std::vector<real>& M, std::size_t j) {
      const std::span<const real> Mi(M.data() + i * b * b, b * b);
      for (std::size_t r = 0; r < b; ++r)
        for (std::size_t c = 0; c < b; ++c) yi[r] += Mi[r * b + c] * x[j * b + c];
    };
    acc(B_, i);
    if (i > 0 || periodic_) acc(A_, (i + K - 1) % K);
    if (i + 1 < K || periodic_) acc(C_, (i + 1) % K);
  }
}

bool BlockTridiagonal::factorize() {
  const auto b = static_cast<std::size_t>(b_);
  const auto K = static_cast<std::size_t>(K_);
  const std::size_t bb = b * b;
  growth_ = 0;
  D_ = B_;  // D_i initialised with B_i; modified in place
  piv_.assign(K * b, 0);
  E_.assign((K - 1) * bb, 0.0);  // last-column fill of rows 0..K-2; holds Y_i = D_i^{-1} E_i after
  F_.assign((K - 1) * bb, 0.0);  // last-row couplings F_i at columns 0..K-2
  U_.assign((K - 1) * bb, 0.0);  // X_i = D_i^{-1} U_i
  auto sub = [&](std::vector<real>& v, std::size_t i) { return std::span<real>(v).subspan(i * bb, bb); };
  for (std::size_t i = 0; i + 1 < K; ++i) {
    auto Ui = sub(U_, i);
    if (i + 2 < K) std::copy_n(C_.begin() + static_cast<std::ptrdiff_t>(i * bb), bb, Ui.begin());
  }
  if (periodic_) std::copy_n(A_.begin(), bb, E_.begin());  // A_0 couples row 0 to x_{K-1}
  {
    auto EK2 = sub(E_, K - 2);  // C_{K-2} couples row K-2 to x_{K-1}
    for (std::size_t k = 0; k < bb; ++k) EK2[k] += C_[(K - 2) * bb + k];
  }
  std::vector<real> Fcur(bb, 0.0), tmp(bb), col;
  if (periodic_) std::copy_n(C_.begin() + static_cast<std::ptrdiff_t>((K - 1) * bb), bb, Fcur.begin());
  auto G = sub(D_, K - 1);
  for (std::size_t i = 0; i + 1 < K; ++i) {
    auto Di = sub(D_, i);
    auto pi = std::span<index_t>(piv_).subspan(i * b, b);
    if (solver::lu_factor(Di, b_, pi) != 0) return false;
    if (i + 2 == K) {  // bottom row couples to column K-2 through A_{K-1}
      for (std::size_t k = 0; k < bb; ++k) Fcur[k] += A_[(K - 1) * bb + k];
    }
    auto X = sub(U_, i);
    auto Y = sub(E_, i);
    lu_solve_matrix(Di, pi, X, b, col);
    lu_solve_matrix(Di, pi, Y, b, col);
    growth_ = std::max({growth_, norm_inf(X, b), norm_inf(Y, b)});
    std::copy(Fcur.begin(), Fcur.end(), sub(F_, i).begin());
    if (i + 2 < K) {
      // Row i+1: D_{i+1} -= A_{i+1} X_i ; E_{i+1} -= A_{i+1} Y_i.
      const std::span<const real> Ai1(A_.data() + (i + 1) * bb, bb);
      gemm_sub(Ai1, X, sub(D_, i + 1), b);
      gemm_sub(Ai1, Y, sub(E_, i + 1), b);
    }
    // Bottom row: next column coupling -F_i X_i, diagonal G -= F_i Y_i.
    std::fill(tmp.begin(), tmp.end(), 0.0);
    gemm_sub(Fcur, X, tmp, b);
    gemm_sub(Fcur, Y, G, b);
    Fcur = tmp;
  }
  if (solver::lu_factor(G, b_, std::span<index_t>(piv_).subspan((K - 1) * b, b)) != 0) return false;
  factorized_ = true;
  return true;
}

void BlockTridiagonal::solve_in_place(std::span<real> v) const {
  expects(factorized_, "BlockTridiagonal::solve_in_place: not factorized");
  const auto b = static_cast<std::size_t>(b_);
  const auto K = static_cast<std::size_t>(K_);
  const std::size_t bb = b * b;
  expects(v.size() == K * b, "BlockTridiagonal::solve_in_place: size");
  auto blkc = [&](const std::vector<real>& m, std::size_t i) {
    return std::span<const real>(m).subspan(i * bb, bb);
  };
  auto piv = [&](std::size_t i) { return std::span<const index_t>(piv_).subspan(i * b, b); };
  // Forward: z_i = D_i^{-1} r'_i, r'_{i+1} -= A_{i+1} z_i, r'_{K-1} -= F_i z_i.
  auto last = v.subspan((K - 1) * b, b);
  for (std::size_t i = 0; i + 1 < K; ++i) {
    auto zi = v.subspan(i * b, b);
    solver::lu_solve(blkc(D_, i), b_, piv(i), zi);
    if (i + 2 < K) gemv_sub(blkc(A_, i + 1), zi, v.subspan((i + 1) * b, b), b);
    gemv_sub(blkc(F_, i), zi, last, b);
  }
  solver::lu_solve(blkc(D_, K - 1), b_, piv(K - 1), last);
  // Back: x_i = z_i - X_i x_{i+1} - Y_i x_{K-1}.
  for (std::size_t i = K - 1; i-- > 0;) {
    auto xi = v.subspan(i * b, b);
    if (i + 2 < K) gemv_sub(blkc(U_, i), v.subspan((i + 1) * b, b), xi, b);
    gemv_sub(blkc(E_, i), last, xi, b);
  }
}

}  // namespace stdg::dg
