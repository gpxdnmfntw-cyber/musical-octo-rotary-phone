// Block-Jacobi preconditioner storage. Owner: WP L0-C.

#include "stdg/solver/block_jacobi.hpp"

#include <algorithm>
#include <utility>

#include "stdg/solver/dense_lu.hpp"

namespace stdg::solver {

BlockJacobi::BlockJacobi(std::vector<index_t> block_sizes) : sizes_(std::move(block_sizes)) {
  build();
}

BlockJacobi::BlockJacobi(index_t num_blocks, index_t block_size) {
  expects(num_blocks >= 0, "BlockJacobi: num_blocks >= 0");
  sizes_.assign(static_cast<std::size_t>(num_blocks), block_size);
  build();
}

void BlockJacobi::build() {
  const std::size_t m = sizes_.size();
  row_off_.resize(m);
  mat_off_.resize(m);
  index_t rows = 0;
  index_t entries = 0;
  for (std::size_t e = 0; e < m; ++e) {
    expects(sizes_[e] > 0, "BlockJacobi: block sizes must be positive");
    row_off_[e] = rows;
    mat_off_[e] = entries;
    rows += sizes_[e];
    entries += sizes_[e] * sizes_[e];
  }
  n_ = rows;
  data_.assign(static_cast<std::size_t>(entries), real{0});
  piv_.assign(static_cast<std::size_t>(rows), 0);
  factorized_ = false;
  failed_ = -1;
}

std::size_t BlockJacobi::check(index_t e) const {
  expects(e >= 0 && e < num_blocks(), "BlockJacobi: block index in range");
  return static_cast<std::size_t>(e);
}

std::span<real> BlockJacobi::block(index_t e) {
  const std::size_t i = check(e);
  factorized_ = false;
  return std::span<real>(data_).subspan(static_cast<std::size_t>(mat_off_[i]),
                                        static_cast<std::size_t>(sizes_[i] * sizes_[i]));
}

std::span<const real> BlockJacobi::block(index_t e) const {
  const std::size_t i = check(e);
  return std::span<const real>(data_).subspan(static_cast<std::size_t>(mat_off_[i]),
                                              static_cast<std::size_t>(sizes_[i] * sizes_[i]));
}

void BlockJacobi::set_zero() noexcept {
  std::fill(data_.begin(), data_.end(), real{0});
  factorized_ = false;
  failed_ = -1;
}

bool BlockJacobi::factorize() {
  failed_ = -1;
  std::span<real> all(data_);
  std::span<index_t> piv(piv_);
  for (std::size_t e = 0; e < sizes_.size(); ++e) {
    const index_t b = sizes_[e];
    const auto mo = static_cast<std::size_t>(mat_off_[e]);
    const auto ro = static_cast<std::size_t>(row_off_[e]);
    const index_t info = lu_factor(all.subspan(mo, static_cast<std::size_t>(b * b)), b,
                                   piv.subspan(ro, static_cast<std::size_t>(b)));
    if (info != 0 && failed_ < 0) failed_ = static_cast<index_t>(e);
  }
  factorized_ = failed_ < 0;
  return factorized_;
}

void BlockJacobi::solve_in_place(std::span<real> v) const {
  expects(factorized_, "BlockJacobi::solve_in_place: factorize() first");
  expects(v.size() == static_cast<std::size_t>(n_), "BlockJacobi::solve_in_place: size");
  std::span<const real> all(data_);
  std::span<const index_t> piv(piv_);
  for (std::size_t e = 0; e < sizes_.size(); ++e) {
    const index_t b = sizes_[e];
    const auto mo = static_cast<std::size_t>(mat_off_[e]);
    const auto ro = static_cast<std::size_t>(row_off_[e]);
    const auto bs = static_cast<std::size_t>(b);
    lu_solve(all.subspan(mo, bs * bs), b, piv.subspan(ro, bs), v.subspan(ro, bs));
  }
}

void BlockJacobi::apply(std::span<const real> x, std::span<real> y) const {
  expects(!factorized_, "BlockJacobi::apply: blocks already factorized");
  expects(x.size() == static_cast<std::size_t>(n_) && y.size() == x.size(),
          "BlockJacobi::apply: size");
  for (std::size_t e = 0; e < sizes_.size(); ++e) {
    const index_t b = sizes_[e];
    const real* B = data_.data() + mat_off_[e];
    const real* xe = x.data() + row_off_[e];
    real* ye = y.data() + row_off_[e];
    for (index_t i = 0; i < b; ++i) {
      real s = 0;
      for (index_t j = 0; j < b; ++j) s += B[i * b + j] * xe[j];
      ye[i] = s;
    }
  }
}

}  // namespace stdg::solver
