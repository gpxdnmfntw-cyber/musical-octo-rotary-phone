// Low-rank factored matrices and rank-revealing compression. WP L1-E (#44).

#include "stdg/precond/low_rank.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "kernels.hpp"

namespace stdg::precond {

using detail::sz;

void LowRank::set_zero() noexcept {
  std::fill(left_.begin(), left_.end(), 0.0);
  std::fill(right_.begin(), right_.end(), 0.0);
}

void LowRank::apply_add(std::span<const real> x, std::span<real> y, std::span<real> work,
                        real alpha) const {
  expects(x.size() == sz(cols_) && y.size() == sz(rows_) && work.size() >= sz(rank_),
          "LowRank::apply_add: sizes");
  if (rank_ == 0) return;
  std::fill_n(work.begin(), sz(rank_), 0.0);
  detail::gemv_add(sz(rank_), sz(cols_), 1.0, right_.data(), sz(cols_), x.data(), work.data());
  detail::gemv_add(sz(rows_), sz(rank_), alpha, left_.data(), sz(rank_), work.data(), y.data());
}

void LowRank::add_to_dense(std::span<real> out, index_t ld, real alpha) const {
  expects(ld >= cols_ && (rows_ == 0 || out.size() >= sz((rows_ - 1) * ld + cols_)),
          "LowRank::add_to_dense: sizes");
  detail::gemm_add(sz(rows_), sz(cols_), sz(rank_), alpha, left_.data(), sz(rank_), right_.data(),
                   sz(cols_), out.data(), sz(ld));
}

void LowRank::scale(std::span<const real> row, std::span<const real> col) noexcept {
  for (std::size_t i = 0; i < sz(rows_); ++i)
    for (std::size_t k = 0; k < sz(rank_); ++k) left_[i * sz(rank_) + k] *= row[i];
  for (std::size_t k = 0; k < sz(rank_); ++k)
    for (std::size_t j = 0; j < sz(cols_); ++j) right_[k * sz(cols_) + j] *= col[j];
}

LowRank compress(std::span<const real> m, index_t rows, index_t cols, real rtol) {
  expects(rows >= 0 && cols >= 0 && m.size() == sz(rows * cols), "compress: sizes");
  const std::size_t r = sz(rows), c = sz(cols);
  // Columns of M stored contiguously (column-major copy).
  std::vector<real> a(r * c);
  for (std::size_t i = 0; i < r; ++i)
    for (std::size_t j = 0; j < c; ++j) a[j * r + i] = m[i * c + j];
  std::vector<std::size_t> perm(c);
  std::iota(perm.begin(), perm.end(), std::size_t{0});
  auto colnorm2 = [&](std::size_t j) {
    real s = 0.0;
    for (std::size_t i = 0; i < r; ++i) s += a[j * r + i] * a[j * r + i];
    return s;
  };
  const std::size_t kmax = std::min(r, c);
  std::vector<real> R(kmax * c, 0.0);  // row-major kmax x c, columns in pivoted order
  real first = -1.0;
  std::size_t k = 0;
  for (; k < kmax; ++k) {
    std::size_t best = k;
    real bn = -1.0;
    for (std::size_t j = k; j < c; ++j) {
      const real nj = colnorm2(j);
      if (nj > bn) { bn = nj; best = j; }
    }
    const real nrm = std::sqrt(std::max(bn, 0.0));
    if (first < 0.0) first = nrm;
    if (nrm == 0.0 || nrm <= rtol * first) break;
    if (best != k) {
      std::swap_ranges(a.begin() + static_cast<std::ptrdiff_t>(best * r),
                       a.begin() + static_cast<std::ptrdiff_t>((best + 1) * r),
                       a.begin() + static_cast<std::ptrdiff_t>(k * r));
      std::swap(perm[best], perm[k]);
      for (std::size_t q = 0; q < k; ++q) std::swap(R[q * c + best], R[q * c + k]);
    }
    real* qk = a.data() + k * r;
    // Reorthogonalize against the previous q's (twice is enough, Giraud et al. 2005).
    for (int pass = 0; pass < 2; ++pass)
      for (std::size_t q = 0; q < k; ++q) {
        const real* qq = a.data() + q * r;
        real s = 0.0;
        for (std::size_t i = 0; i < r; ++i) s += qq[i] * qk[i];
        R[q * c + k] += s;
        for (std::size_t i = 0; i < r; ++i) qk[i] -= s * qq[i];
      }
    real nk = 0.0;
    for (std::size_t i = 0; i < r; ++i) nk += qk[i] * qk[i];
    nk = std::sqrt(nk);
    if (nk == 0.0) break;
    R[k * c + k] = nk;
    for (std::size_t i = 0; i < r; ++i) qk[i] /= nk;
    for (std::size_t j = k + 1; j < c; ++j) {  // MGS update of the remaining columns
      real* aj = a.data() + j * r;
      real s = 0.0;
      for (std::size_t i = 0; i < r; ++i) s += qk[i] * aj[i];
      R[k * c + j] = s;
      for (std::size_t i = 0; i < r; ++i) aj[i] -= s * qk[i];
    }
  }
  LowRank out(rows, cols, static_cast<index_t>(k));
  auto L = out.left();
  auto Rt = out.right();
  for (std::size_t i = 0; i < r; ++i)
    for (std::size_t q = 0; q < k; ++q) L[i * k + q] = a[q * r + i];
  for (std::size_t q = 0; q < k; ++q)
    for (std::size_t j = 0; j < c; ++j) Rt[q * c + perm[j]] = R[q * c + j];
  return out;
}

}  // namespace stdg::precond
