// Block-tridiagonal line factorization with low-rank couplings. WP L1-E (#44).

#include "stdg/precond/block_line.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "kernels.hpp"
#include "stdg/solver/dense_lu.hpp"

namespace stdg::precond {

using detail::sz;

namespace {
// Uniform face ranks; the wrap couplings (lower 0, upper K-1) only for periodic lines.
std::vector<index_t> uniform(index_t K, index_t r, bool periodic, bool lower) {
  std::vector<index_t> v(static_cast<std::size_t>(std::max<index_t>(K, 0)), r);
  if (!periodic && K > 0) v[lower ? 0 : static_cast<std::size_t>(K - 1)] = 0;
  return v;
}
}  // namespace

BlockLine::BlockLine(index_t K, index_t b, index_t face_rank, bool periodic)
    : BlockLine(K, b, uniform(K, face_rank < 0 ? b : face_rank, periodic, true),
                uniform(K, face_rank < 0 ? b : face_rank, periodic, false), periodic) {}

BlockLine::BlockLine(index_t K, index_t b, std::vector<index_t> lower_rank,
                     std::vector<index_t> upper_rank, bool periodic)
    : K_(K), b_(b), periodic_(periodic) {
  expects(K >= 1 && b >= 1, "BlockLine: K >= 1, b >= 1");
  expects(lower_rank.size() == sz(K) && upper_rank.size() == sz(K), "BlockLine: rank vectors");
  expects(!periodic || K >= 2, "BlockLine: a periodic line needs K >= 2");
  expects(periodic || (lower_rank[0] == 0 && upper_rank[sz(K - 1)] == 0),
          "BlockLine: non-periodic line has no wrap couplings");
  B_.assign(sz(K * b * b), 0.0);
  index_t rmax = 0;
  for (index_t i = 0; i < K; ++i) {
    const index_t rl = lower_rank[sz(i)], ru = upper_rank[sz(i)];
    expects(rl >= 0 && ru >= 0, "BlockLine: negative rank");
    lower_.emplace_back(b, b, rl);
    upper_.emplace_back(b, b, ru);
    rmax = std::max({rmax, rl, ru});
  }
  work_.assign(sz(std::max(rmax, b)), 0.0);
}

std::size_t BlockLine::idx(index_t i) const {
  expects(i >= 0 && i < K_, "BlockLine: element index out of range");
  return sz(i);
}

std::span<real> BlockLine::diag(index_t i) {
  factorized_ = false;
  return std::span<real>(B_).subspan(idx(i) * sz(b_ * b_), sz(b_ * b_));
}
std::span<const real> BlockLine::diag(index_t i) const {
  return std::span<const real>(B_).subspan(idx(i) * sz(b_ * b_), sz(b_ * b_));
}
LowRank& BlockLine::lower(index_t i) {
  factorized_ = false;
  return lower_[idx(i)];
}
const LowRank& BlockLine::lower(index_t i) const { return lower_[idx(i)]; }
LowRank& BlockLine::upper(index_t i) {
  factorized_ = false;
  return upper_[idx(i)];
}
const LowRank& BlockLine::upper(index_t i) const { return upper_[idx(i)]; }

void BlockLine::set_zero() noexcept {
  std::fill(B_.begin(), B_.end(), 0.0);
  for (auto& l : lower_) l.set_zero();
  for (auto& u : upper_) u.set_zero();
  factorized_ = false;
}

void BlockLine::apply_add(std::span<const real> x, std::span<real> y) const {
  expects(x.size() == sz(size()) && y.size() == sz(size()), "BlockLine::apply_add: sizes");
  const std::size_t b = sz(b_), K = sz(K_);
  for (std::size_t i = 0; i < K; ++i) {
    auto yi = y.subspan(i * b, b);
    detail::gemv_add(b, b, 1.0, B_.data() + i * b * b, b, x.data() + i * b, yi.data());
    if (i > 0 || periodic_) lower_[i].apply_add(x.subspan(((i + K - 1) % K) * b, b), yi, work_);
    if (i + 1 < K || periodic_) upper_[i].apply_add(x.subspan(((i + 1) % K) * b, b), yi, work_);
  }
}

void BlockLine::scale(std::span<const real> row, std::span<const real> col) {
  expects(row.size() == sz(size()) && col.size() == sz(size()), "BlockLine::scale: sizes");
  const std::size_t b = sz(b_), K = sz(K_);
  for (std::size_t i = 0; i < K; ++i) {
    real* Bi = B_.data() + i * b * b;
    for (std::size_t r = 0; r < b; ++r)
      for (std::size_t c = 0; c < b; ++c) Bi[r * b + c] *= row[i * b + r] * col[i * b + c];
    const auto ri = row.subspan(i * b, b);
    lower_[i].scale(ri, col.subspan(((i + K - 1) % K) * b, b));
    upper_[i].scale(ri, col.subspan(((i + 1) % K) * b, b));
  }
  factorized_ = false;
}

bool BlockLine::factorize(std::span<const real> shift, index_t active) {
  const index_t n = active < 0 ? K_ : active;
  expects(n >= 1 && n <= K_, "BlockLine::factorize: active count");
  expects(!periodic_ || n < K_,
          "BlockLine::factorize: the cyclic correction of a periodic line is done by "
          "NetworkSolver (factorize at most K-1 elements here)");
  expects(shift.empty() || shift.size() >= sz(n * b_), "BlockLine::factorize: shift size");
  const std::size_t b = sz(b_), bb = b * b;
  factorized_ = false;
  n_ = n;
  stats_ = FactorStats{};
  D_.assign(sz(n) * bb, 0.0);
  piv_.assign(sz(n) * b, 0);
  W_.assign(sz(n), {});
  std::vector<real> S, T, col(b);
  const double db = static_cast<double>(b);
  for (std::size_t i = 0; i < sz(n); ++i) {
    real* Di = D_.data() + i * bb;
    std::copy_n(B_.data() + i * bb, bb, Di);
    if (!shift.empty())
      for (std::size_t k = 0; k < b; ++k) Di[k * b + k] += shift[i * b + k];
    const real bmax = detail::max_abs(Di, bb);
    if (i > 0) {
      const LowRank& L = lower_[i];
      const LowRank& U = upper_[i - 1];
      const std::size_t rl = sz(L.rank()), ru = sz(U.rank());
      if (rl > 0 && ru > 0) {
        S.assign(rl * ru, 0.0);  // S = L^R W_{i-1}
        detail::gemm_add(rl, ru, b, 1.0, L.right().data(), b, W_[i - 1].data(), ru, S.data(), ru);
        T.assign(rl * b, 0.0);   // T = S U^R
        detail::gemm_add(rl, b, ru, 1.0, S.data(), ru, U.right().data(), b, T.data(), b);
        detail::gemm_add(b, b, rl, -1.0, L.left().data(), rl, T.data(), b, Di, b);
        const double drl = static_cast<double>(rl), dru = static_cast<double>(ru);
        stats_.flops += 4.0 * drl * dru * db + 2.0 * db * db * drl;
      }
    }
    const real dmax = detail::max_abs(Di, bb);
    stats_.max_growth = std::max(stats_.max_growth, bmax > 0.0 ? dmax / bmax : 1.0);
    const auto rep = solver::lu_factor_checked(std::span<real>(Di, bb), b_,
                                               std::span<index_t>(piv_).subspan(i * b, b));
    stats_.flops += 2.0 / 3.0 * db * db * db;
    if (!rep.ok()) {
      stats_.failed_block = static_cast<index_t>(i);
      stats_.max_pivot_ratio = INFINITY;
      return false;
    }
    stats_.max_pivot_ratio = std::max(stats_.max_pivot_ratio, rep.pivot_ratio());
    if (i + 1 < sz(n)) {  // W_i = D_i^{-1} U_i^L
      const LowRank& U = upper_[i];
      const std::size_t ru = sz(U.rank());
      W_[i].assign(b * ru, 0.0);
      const auto pi = std::span<const index_t>(piv_).subspan(i * b, b);
      for (std::size_t q = 0; q < ru; ++q) {
        for (std::size_t r = 0; r < b; ++r) col[r] = U.left()[r * ru + q];
        solver::lu_solve(std::span<const real>(Di, bb), b_, pi, col);
        for (std::size_t r = 0; r < b; ++r) W_[i][r * ru + q] = col[r];
      }
      stats_.flops += 2.0 * db * db * static_cast<double>(ru);
    }
  }
  factorized_ = true;
  return true;
}

void BlockLine::solve_in_place(std::span<real> v) const {
  expects(factorized_, "BlockLine::solve_in_place: not factorized");
  expects(v.size() == sz(n_ * b_), "BlockLine::solve_in_place: size");
  const std::size_t b = sz(b_), bb = b * b, n = sz(n_);
  for (std::size_t i = 0; i < n; ++i) {
    real* vi = v.data() + i * b;
    if (i > 0) {
      const LowRank& L = lower_[i];
      const std::size_t rl = sz(L.rank());
      if (rl > 0) {
        std::fill_n(work_.begin(), rl, 0.0);
        detail::gemv_add(rl, b, 1.0, L.right().data(), b, vi - b, work_.data());
        detail::gemv_add(b, rl, -1.0, L.left().data(), rl, work_.data(), vi);
      }
    }
    solver::lu_solve(std::span<const real>(D_).subspan(i * bb, bb), b_,
                     std::span<const index_t>(piv_).subspan(i * b, b), std::span<real>(vi, b));
  }
  for (std::size_t i = n - 1; i-- > 0;) {
    const LowRank& U = upper_[i];
    const std::size_t ru = sz(U.rank());
    if (ru == 0) continue;
    std::fill_n(work_.begin(), ru, 0.0);
    detail::gemv_add(ru, b, 1.0, U.right().data(), b, v.data() + (i + 1) * b, work_.data());
    detail::gemv_add(b, ru, -1.0, W_[i].data(), ru, work_.data(), v.data() + i * b);
  }
}

}  // namespace stdg::precond
