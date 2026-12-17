// Per-slab D17 scaling of network slabs. WP L1-E (PLAN.md D17, ADR 0017 amended by ADR 0054).

#include "stdg/precond/slab_scaling.hpp"

#include <algorithm>
#include <cmath>

#include "stdg/solver/scaling.hpp"

namespace stdg::precond {

namespace {
real pow2_round(real x) { return std::exp2(std::round(std::log2(x))); }
}  // namespace

void SlabScaling::compute(const NetworkMatrix& J, std::span<const real> U,
                          std::span<const real> r0, std::span<const index_t> group, long n_ops) {
  const auto n = static_cast<std::size_t>(J.size());
  expects(U.size() == n && r0.size() == n && group.size() == n, "SlabScaling::compute: sizes");
  U_.assign(U.begin(), U.end());
  for (real& u : U_)
    if (!(std::isfinite(u) && u > 0)) u = 1.0;
  T_.assign(n, 0.0);
  J.abs_apply(U_, T_);
  B_.assign(n, 0.0);
  solver::field_predictor_scale(r0, T_, group, B_);  // T_i B_f / T_f (ADR 0054)
  us_.assign(n, 1.0);
  fs_.assign(n, 1.0);
  mass_.assign(n, 1.0);
  solver::d17_scales(U_, T_, B_, n_ops, us_, fs_, mass_);
  floor_rows_ = 0;
  for (std::size_t i = 0; i < n; ++i)
    if (B_[i] < solver::d17_floor(T_[i], n_ops)) ++floor_rows_;
}

void SlabScaling::apply(std::span<real> u_scale, std::span<real> f_scale) const {
  expects(u_scale.size() == us_.size() && f_scale.size() == fs_.size(), "SlabScaling::apply: sizes");
  std::copy(us_.begin(), us_.end(), u_scale.begin());
  std::copy(fs_.begin(), fs_.end(), f_scale.begin());
}

void SlabScaling::equilibration(std::span<real> row, std::span<real> col) const {
  expects(row.size() == T_.size() && col.size() == U_.size(), "SlabScaling::equilibration: sizes");
  for (std::size_t i = 0; i < T_.size(); ++i) {
    row[i] = T_[i] > 0 ? pow2_round(1 / T_[i]) : 1.0;
    col[i] = pow2_round(U_[i]);
  }
}

std::vector<index_t> network_residual_groups(const NetworkMatrix& J, index_t fields) {
  expects(fields > 0, "network_residual_groups: fields > 0");
  const auto& st = J.structure();
  std::vector<index_t> g(static_cast<std::size_t>(J.size()), 0);
  // ADR 0054: field k of every pipe is one residual field of the solve.
  for (index_t p = 0; p < static_cast<index_t>(st.pipes.size()); ++p) {
    const index_t b = st.pipes[static_cast<std::size_t>(p)].block_size;
    expects(b % fields == 0, "network_residual_groups: block size must be a multiple of fields");
    const index_t per = b / fields, o = J.pipe_offset(p);
    const index_t len = st.pipes[static_cast<std::size_t>(p)].elements * b;
    for (index_t i = 0; i < len; ++i) g[static_cast<std::size_t>(o + i)] = (i % b) / per;
  }
  index_t k = fields;
  for (index_t i = J.size() - J.border_size(); i < J.size(); ++i) g[static_cast<std::size_t>(i)] = k++;
  return g;
}

}  // namespace stdg::precond
