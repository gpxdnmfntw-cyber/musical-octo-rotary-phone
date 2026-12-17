// Network matrix and Schur-complement solver. WP L1-E (#44).

#include "stdg/precond/network.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "kernels.hpp"
#include "stdg/solver/dense_lu.hpp"

namespace stdg::precond {

using detail::sz;

// ---------------------------------------------------------------------------------------------
// NetworkMatrix

NetworkMatrix::NetworkMatrix(NetworkStructure s) : s_(std::move(s)) {
  expects(s_.globals >= 0, "NetworkMatrix: globals >= 0");
  index_t off = 0;
  for (const auto& p : s_.pipes) {
    expects(p.elements >= 1 && p.block_size >= 1, "NetworkMatrix: pipe needs K >= 1, b >= 1");
    pipe_off_.push_back(off);
    pipes_.emplace_back(p.elements, p.block_size, p.face_rank, p.periodic);
    off += p.elements * p.block_size;
    gcol_.emplace_back(sz(p.elements * p.block_size * s_.globals), 0.0);
    grow_.emplace_back(sz(p.elements * p.block_size * s_.globals), 0.0);
  }
  for (const auto& nd : s_.nodes) {
    expects(nd.size >= 1, "NetworkMatrix: node size >= 1");
    node_off_.push_back(off);
    off += nd.size;
  }
  n_ = off + s_.globals;
  nb_ = n_ - (s_.nodes.empty() ? off : node_off_.front());
  for (const auto& a : s_.attachments) {
    expects(a.pipe >= 0 && sz(a.pipe) < s_.pipes.size(), "NetworkMatrix: attachment pipe");
    expects(a.node >= 0 && sz(a.node) < s_.nodes.size(), "NetworkMatrix: attachment node");
    expects(!s_.pipes[sz(a.pipe)].periodic, "NetworkMatrix: periodic pipes have no ends");
    const index_t b = s_.pipes[sz(a.pipe)].block_size, nj = s_.nodes[sz(a.node)].size;
    ain_.emplace_back(sz(b * nj), 0.0);
    aout_.emplace_back(sz(b * nj), 0.0);
  }
  border_.assign(sz(nb_ * nb_), 0.0);
}

index_t NetworkMatrix::pipe_offset(index_t p) const {
  expects(p >= 0 && sz(p) < pipes_.size(), "NetworkMatrix: pipe index");
  return pipe_off_[sz(p)];
}
index_t NetworkMatrix::node_offset(index_t j) const {
  expects(j >= 0 && sz(j) < node_off_.size(), "NetworkMatrix: node index");
  return node_off_[sz(j)];
}
index_t NetworkMatrix::attachment_element(index_t a) const {
  expects(a >= 0 && sz(a) < s_.attachments.size(), "NetworkMatrix: attachment index");
  const auto& at = s_.attachments[sz(a)];
  return at.end == PipeEnd::left ? 0 : s_.pipes[sz(at.pipe)].elements - 1;
}
BlockLine& NetworkMatrix::pipe(index_t p) { return pipes_[sz(pipe_offset(p) >= 0 ? p : 0)]; }
const BlockLine& NetworkMatrix::pipe(index_t p) const {
  return pipes_[sz(pipe_offset(p) >= 0 ? p : 0)];
}
std::span<real> NetworkMatrix::attach_in(index_t a) {
  (void)attachment_element(a);
  return ain_[sz(a)];
}
std::span<const real> NetworkMatrix::attach_in(index_t a) const {
  (void)attachment_element(a);
  return ain_[sz(a)];
}
std::span<real> NetworkMatrix::attach_out(index_t a) {
  (void)attachment_element(a);
  return aout_[sz(a)];
}
std::span<const real> NetworkMatrix::attach_out(index_t a) const {
  (void)attachment_element(a);
  return aout_[sz(a)];
}
std::span<real> NetworkMatrix::global_col(index_t p) { return gcol_[sz(pipe_offset(p) >= 0 ? p : 0)]; }
std::span<const real> NetworkMatrix::global_col(index_t p) const {
  return gcol_[sz(pipe_offset(p) >= 0 ? p : 0)];
}
std::span<real> NetworkMatrix::global_row(index_t p) { return grow_[sz(pipe_offset(p) >= 0 ? p : 0)]; }
std::span<const real> NetworkMatrix::global_row(index_t p) const {
  return grow_[sz(pipe_offset(p) >= 0 ? p : 0)];
}

void NetworkMatrix::set_zero() noexcept {
  for (auto& l : pipes_) l.set_zero();
  for (auto* vv : {&ain_, &aout_, &gcol_, &grow_})
    for (auto& v : *vv) std::fill(v.begin(), v.end(), 0.0);
  std::fill(border_.begin(), border_.end(), 0.0);
}

void NetworkMatrix::apply(std::span<const real> x, std::span<real> y) const {
  expects(x.size() == sz(n_) && y.size() == sz(n_), "NetworkMatrix::apply: sizes");
  std::fill(y.begin(), y.end(), 0.0);
  const std::size_t g = sz(s_.globals), b0 = sz(n_ - nb_), gofs = sz(global_offset());
  for (std::size_t p = 0; p < pipes_.size(); ++p) {
    const std::size_t len = sz(pipes_[p].size()), o = sz(pipe_off_[p]);
    pipes_[p].apply_add(x.subspan(o, len), y.subspan(o, len));
    if (g > 0) {
      detail::gemv_add(len, g, 1.0, gcol_[p].data(), g, x.data() + gofs, y.data() + o);
      detail::gemv_add(g, len, 1.0, grow_[p].data(), len, x.data() + o, y.data() + gofs);
    }
  }
  for (std::size_t a = 0; a < s_.attachments.size(); ++a) {
    const auto& at = s_.attachments[a];
    const std::size_t b = sz(s_.pipes[sz(at.pipe)].block_size), nj = sz(s_.nodes[sz(at.node)].size);
    const std::size_t eo = sz(pipe_off_[sz(at.pipe)] + attachment_element(static_cast<index_t>(a)) *
                                                          static_cast<index_t>(b));
    const std::size_t no = sz(node_off_[sz(at.node)]);
    detail::gemv_add(b, nj, 1.0, ain_[a].data(), nj, x.data() + no, y.data() + eo);
    detail::gemv_add(nj, b, 1.0, aout_[a].data(), b, x.data() + eo, y.data() + no);
  }
  detail::gemv_add(sz(nb_), sz(nb_), 1.0, border_.data(), sz(nb_), x.data() + b0, y.data() + b0);
}

void NetworkMatrix::scale(std::span<const real> row, std::span<const real> col) {
  expects(row.size() == sz(n_) && col.size() == sz(n_), "NetworkMatrix::scale: sizes");
  const std::size_t g = sz(s_.globals), b0 = sz(n_ - nb_), gofs = sz(global_offset());
  for (std::size_t p = 0; p < pipes_.size(); ++p) {
    const std::size_t len = sz(pipes_[p].size()), o = sz(pipe_off_[p]);
    pipes_[p].scale(row.subspan(o, len), col.subspan(o, len));
    for (std::size_t i = 0; i < len; ++i)
      for (std::size_t k = 0; k < g; ++k) {
        gcol_[p][i * g + k] *= row[o + i] * col[gofs + k];
        grow_[p][k * len + i] *= row[gofs + k] * col[o + i];
      }
  }
  for (std::size_t a = 0; a < s_.attachments.size(); ++a) {
    const auto& at = s_.attachments[a];
    const std::size_t b = sz(s_.pipes[sz(at.pipe)].block_size), nj = sz(s_.nodes[sz(at.node)].size);
    const std::size_t eo = sz(pipe_off_[sz(at.pipe)] + attachment_element(static_cast<index_t>(a)) *
                                                          static_cast<index_t>(b));
    const std::size_t no = sz(node_off_[sz(at.node)]);
    for (std::size_t r = 0; r < b; ++r)
      for (std::size_t c = 0; c < nj; ++c) {
        ain_[a][r * nj + c] *= row[eo + r] * col[no + c];
        aout_[a][c * b + r] *= row[no + c] * col[eo + r];
      }
  }
  for (std::size_t r = 0; r < sz(nb_); ++r)
    for (std::size_t c = 0; c < sz(nb_); ++c) border_[r * sz(nb_) + c] *= row[b0 + r] * col[b0 + c];
}

template <class F>
void NetworkMatrix::for_each_entry(F&& upd) const {
  const std::size_t g = sz(s_.globals), b0 = sz(n_ - nb_), gofs = sz(global_offset());
  std::vector<real> tmp;
  for (std::size_t p = 0; p < pipes_.size(); ++p) {
    const BlockLine& L = pipes_[p];
    const std::size_t b = sz(L.block_size()), K = sz(L.elements()), o = sz(pipe_off_[p]);
    const std::size_t len = K * b;
    for (std::size_t i = 0; i < K; ++i) {
      const auto Bi = L.diag(static_cast<index_t>(i));
      for (std::size_t r = 0; r < b; ++r)
        for (std::size_t c = 0; c < b; ++c) upd(o + i * b + r, o + i * b + c, Bi[r * b + c]);
      for (int side = 0; side < 2; ++side) {
        const LowRank& C = side == 0 ? L.lower(static_cast<index_t>(i)) : L.upper(static_cast<index_t>(i));
        if (C.rank() == 0) continue;
        const std::size_t j = side == 0 ? (i + K - 1) % K : (i + 1) % K;
        tmp.assign(b * b, 0.0);
        C.add_to_dense(tmp, static_cast<index_t>(b));
        for (std::size_t r = 0; r < b; ++r)
          for (std::size_t c = 0; c < b; ++c) upd(o + i * b + r, o + j * b + c, tmp[r * b + c]);
      }
    }
    for (std::size_t i = 0; i < len; ++i)
      for (std::size_t k = 0; k < g; ++k) {
        upd(o + i, gofs + k, gcol_[p][i * g + k]);
        upd(gofs + k, o + i, grow_[p][k * len + i]);
      }
  }
  for (std::size_t a = 0; a < s_.attachments.size(); ++a) {
    const auto& at = s_.attachments[a];
    const std::size_t b = sz(s_.pipes[sz(at.pipe)].block_size), nj = sz(s_.nodes[sz(at.node)].size);
    const std::size_t eo = sz(pipe_off_[sz(at.pipe)] + attachment_element(static_cast<index_t>(a)) *
                                                          static_cast<index_t>(b));
    const std::size_t no = sz(node_off_[sz(at.node)]);
    for (std::size_t r = 0; r < b; ++r)
      for (std::size_t c = 0; c < nj; ++c) {
        upd(eo + r, no + c, ain_[a][r * nj + c]);
        upd(no + c, eo + r, aout_[a][c * b + r]);
      }
  }
  for (std::size_t r = 0; r < sz(nb_); ++r)
    for (std::size_t c = 0; c < sz(nb_); ++c) upd(b0 + r, b0 + c, border_[r * sz(nb_) + c]);
}

void NetworkMatrix::row_col_max(std::span<real> rowmax, std::span<real> colmax) const {
  expects(rowmax.size() == sz(n_) && colmax.size() == sz(n_), "NetworkMatrix::row_col_max: sizes");
  std::fill(rowmax.begin(), rowmax.end(), 0.0);
  std::fill(colmax.begin(), colmax.end(), 0.0);
  for_each_entry([&](std::size_t r, std::size_t c, real v) {
    const real a = std::abs(v);
    rowmax[r] = std::max(rowmax[r], a);
    colmax[c] = std::max(colmax[c], a);
  });
}

void NetworkMatrix::abs_apply(std::span<const real> x, std::span<real> y) const {
  expects(x.size() == sz(n_) && y.size() == sz(n_), "NetworkMatrix::abs_apply: sizes");
  std::fill(y.begin(), y.end(), 0.0);
  for_each_entry([&](std::size_t r, std::size_t c, real v) { y[r] += std::abs(v) * x[c]; });
}

std::vector<real> NetworkMatrix::to_dense() const {
  const std::size_t n = sz(n_);
  std::vector<real> A(n * n, 0.0), e(n, 0.0), y(n);
  for (std::size_t j = 0; j < n; ++j) {
    e[j] = 1.0;
    apply(e, y);
    e[j] = 0.0;
    for (std::size_t i = 0; i < n; ++i) A[i * n + j] = y[i];
  }
  return A;
}

Scaling equilibrate_ruiz(NetworkMatrix& M, int iterations) {
  const std::size_t n = sz(M.size());
  Scaling s{std::vector<real>(n, 1.0), std::vector<real>(n, 1.0)};
  std::vector<real> rmax(n), cmax(n), dr(n), dc(n);
  auto pow2 = [](real v) {  // nearest power of two of 1/sqrt(v); 1 for empty rows/columns
    if (!(v > 0.0) || !std::isfinite(v)) return 1.0;
    return std::exp2(std::round(-0.5 * std::log2(v)));
  };
  for (int it = 0; it < iterations; ++it) {
    M.row_col_max(rmax, cmax);
    for (std::size_t i = 0; i < n; ++i) {
      dr[i] = pow2(rmax[i]);
      dc[i] = pow2(cmax[i]);
      s.row[i] *= dr[i];
      s.col[i] *= dc[i];
    }
    M.scale(dr, dc);
  }
  return s;
}

// ---------------------------------------------------------------------------------------------
// NetworkSolver

NetworkSolver::NetworkSolver(NetworkMatrix& M, NetworkSolverOptions opt) : M_(&M), opt_(opt) {
  const auto& st = M.structure();
  const index_t nnode = M.border_size() - st.globals;
  ns_ = M.border_size();
  for (index_t i = 0; i < M.border_size(); ++i)
    border_to_global_.push_back(M.size() - M.border_size() + i);
  (void)nnode;
  periodic_border_.assign(st.pipes.size(), -1);
  for (std::size_t p = 0; p < st.pipes.size(); ++p) {
    if (!st.pipes[p].periodic) continue;
    periodic_border_[p] = ns_;
    const index_t b = st.pipes[p].block_size;
    const index_t o = M.pipe_offset(static_cast<index_t>(p)) + (st.pipes[p].elements - 1) * b;
    for (index_t k = 0; k < b; ++k) border_to_global_.push_back(o + k);
    ns_ += b;
  }
  cols_.resize(st.pipes.size());
  rows_.resize(st.pipes.size());
  stats_.schur_size = ns_;
}

bool NetworkSolver::factorize(std::span<const real> shift) {
  expects(M_ != nullptr, "NetworkSolver: no matrix");
  NetworkMatrix& M = *M_;
  const auto& st = M.structure();
  expects(shift.empty() || shift.size() == sz(M.size()), "NetworkSolver::factorize: shift size");
  factorized_ = false;
  stats_ = NetworkStats{};
  stats_.schur_size = ns_;
  shift_.assign(shift.begin(), shift.end());
  const std::size_t ns = sz(ns_), g = sz(st.globals), nb = sz(M.border_size());
  const std::size_t gb = nb - g;  // border offset of the globals

  // 1. Line factorizations.
  for (std::size_t p = 0; p < st.pipes.size(); ++p) {
    BlockLine& L = M.pipe(static_cast<index_t>(p));
    const index_t nact = L.periodic() ? L.elements() - 1 : L.elements();
    const auto sh = shift.empty() ? std::span<const real>{}
                                  : shift.subspan(sz(M.pipe_offset(static_cast<index_t>(p))),
                                                  sz(L.size()));
    if (!L.factorize(sh, nact)) {
      stats_.failed_pipe = static_cast<index_t>(p);
      stats_.lines.failed_block = L.stats().failed_block;
      return false;
    }
    stats_.lines.max_growth = std::max(stats_.lines.max_growth, L.stats().max_growth);
    stats_.lines.max_pivot_ratio = std::max(stats_.lines.max_pivot_ratio, L.stats().max_pivot_ratio);
    stats_.lines.flops += L.stats().flops;
  }

  // 2. Border block A_BB.
  S_.assign(ns * ns, 0.0);
  for (std::size_t r = 0; r < nb; ++r)
    std::copy_n(M.border().data() + r * nb, nb, S_.data() + r * ns);
  for (std::size_t p = 0; p < st.pipes.size(); ++p) {
    if (periodic_border_[p] < 0) continue;
    const BlockLine& L = M.pipe(static_cast<index_t>(p));
    const std::size_t b = sz(L.block_size()), ob = sz(periodic_border_[p]), len = sz(L.size());
    const std::size_t e = sz(L.elements() - 1);
    const auto Bl = L.diag(static_cast<index_t>(e));
    for (std::size_t r = 0; r < b; ++r)
      for (std::size_t c = 0; c < b; ++c) S_[(ob + r) * ns + ob + c] = Bl[r * b + c];
    const auto gc = M.global_col(static_cast<index_t>(p));
    const auto gr = M.global_row(static_cast<index_t>(p));
    for (std::size_t r = 0; r < b; ++r)
      for (std::size_t k = 0; k < g; ++k) {
        S_[(ob + r) * ns + gb + k] = gc[(e * b + r) * g + k];
        S_[(gb + k) * ns + ob + r] = gr[k * len + e * b + r];
      }
  }
  if (!shift.empty())
    for (std::size_t i = 0; i < ns; ++i) S_[i * ns + i] += shift[sz(border_to_global_[i])];

  // 3. Couplings in factored form, and the Schur update S -= R T^{-1} C per pipe.
  for (std::size_t p = 0; p < st.pipes.size(); ++p) {
    const BlockLine& L = M.pipe(static_cast<index_t>(p));
    const std::size_t b = sz(L.block_size()), K = sz(L.elements()), len = sz(L.size());
    const std::size_t nact = sz(L.active()), alen = nact * b;
    auto& cc = cols_[p];
    auto& rc = rows_[p];
    cc.clear();
    rc.clear();
    for (std::size_t a = 0; a < st.attachments.size(); ++a) {
      const auto& at = st.attachments[a];
      if (sz(at.pipe) != p) continue;
      const std::size_t nj = sz(st.nodes[sz(at.node)].size);
      const std::size_t e = sz(M.attachment_element(static_cast<index_t>(a)));
      const std::size_t nbo = sz(M.node_offset(at.node) - (M.size() - M.border_size()));
      ColCoupling c{static_cast<index_t>(nbo), static_cast<index_t>(nj), static_cast<index_t>(nj),
                    std::vector<real>(nj * alen, 0.0), {}, {}};
      const auto ain = M.attach_in(static_cast<index_t>(a));
      for (std::size_t q = 0; q < nj; ++q)
        for (std::size_t r = 0; r < b; ++r) c.P[q * alen + e * b + r] = ain[r * nj + q];
      cc.push_back(std::move(c));
      RowCoupling rr{static_cast<index_t>(nbo), static_cast<index_t>(nj), static_cast<index_t>(nj),
                     {}, std::vector<real>(nj * alen, 0.0), static_cast<index_t>(e * b),
                     static_cast<index_t>((e + 1) * b)};
      const auto aout = M.attach_out(static_cast<index_t>(a));
      for (std::size_t q = 0; q < nj; ++q)
        std::copy_n(aout.data() + q * b, b, rr.Q.data() + q * alen + e * b);
      rc.push_back(std::move(rr));
    }
    if (g > 0) {
      ColCoupling c{static_cast<index_t>(gb), static_cast<index_t>(g), static_cast<index_t>(g),
                    std::vector<real>(g * alen, 0.0), {}, {}};
      const auto gc = M.global_col(static_cast<index_t>(p));
      for (std::size_t q = 0; q < g; ++q)
        for (std::size_t r = 0; r < alen; ++r) c.P[q * alen + r] = gc[r * g + q];
      cc.push_back(std::move(c));
      RowCoupling rr{static_cast<index_t>(gb), static_cast<index_t>(g), static_cast<index_t>(g),
                     {}, std::vector<real>(g * alen, 0.0), 0, static_cast<index_t>(alen)};
      const auto gr = M.global_row(static_cast<index_t>(p));
      for (std::size_t q = 0; q < g; ++q) std::copy_n(gr.data() + q * len, alen, rr.Q.data() + q * alen);
      rc.push_back(std::move(rr));
    }
    if (periodic_border_[p] >= 0) {
      // Columns of the last element: row 0 through L_0 (wrap), row K-2 through U_{K-2}.
      const LowRank& L0 = L.lower(0);
      const LowRank& Uk = L.upper(static_cast<index_t>(K - 2));
      const std::size_t r1 = sz(L0.rank()), r2 = sz(Uk.rank());
      ColCoupling c{periodic_border_[p], static_cast<index_t>(b), static_cast<index_t>(r1 + r2),
                    std::vector<real>((r1 + r2) * alen, 0.0), std::vector<real>((r1 + r2) * b), {}};
      for (std::size_t q = 0; q < r1; ++q)
        for (std::size_t r = 0; r < b; ++r) c.P[q * alen + r] = L0.left()[r * r1 + q];
      for (std::size_t q = 0; q < r2; ++q)
        for (std::size_t r = 0; r < b; ++r) c.P[(r1 + q) * alen + (K - 2) * b + r] = Uk.left()[r * r2 + q];
      std::copy_n(L0.right().data(), r1 * b, c.Q.data());
      std::copy_n(Uk.right().data(), r2 * b, c.Q.data() + r1 * b);
      cc.push_back(std::move(c));
      // Rows of the last element: L_{K-1} to element K-2, U_{K-1} (wrap) to element 0.
      const LowRank& Ll = L.lower(static_cast<index_t>(K - 1));
      const LowRank& Uw = L.upper(static_cast<index_t>(K - 1));
      const std::size_t s1 = sz(Ll.rank()), s2 = sz(Uw.rank());
      RowCoupling rr{periodic_border_[p], static_cast<index_t>(b), static_cast<index_t>(s1 + s2),
                     std::vector<real>(b * (s1 + s2), 0.0), std::vector<real>((s1 + s2) * alen, 0.0),
                     0, static_cast<index_t>(alen)};
      for (std::size_t r = 0; r < b; ++r) {
        for (std::size_t q = 0; q < s1; ++q) rr.P[r * (s1 + s2) + q] = Ll.left()[r * s1 + q];
        for (std::size_t q = 0; q < s2; ++q) rr.P[r * (s1 + s2) + s1 + q] = Uw.left()[r * s2 + q];
      }
      for (std::size_t q = 0; q < s1; ++q)
        std::copy_n(Ll.right().data() + q * b, b, rr.Q.data() + q * alen + (K - 2) * b);
      for (std::size_t q = 0; q < s2; ++q)
        std::copy_n(Uw.right().data() + q * b, b, rr.Q.data() + (s1 + q) * alen);
      rc.push_back(std::move(rr));
    }

    // W = T^{-1} P (one line solve per rank column).
    const double db = static_cast<double>(b), dn = static_cast<double>(nact);
    for (auto& c : cc) {
      c.W = c.P;
      for (std::size_t q = 0; q < sz(c.rank); ++q)
        L.solve_in_place(std::span<real>(c.W).subspan(q * alen, alen));
      stats_.schur_flops += static_cast<double>(c.rank) * dn * 2.0 * db * db;
    }
    // S[rows, cols] -= P_r (Q_r W_c) Q_c
    std::vector<real> G, H;
    for (const auto& r : rc)
      for (const auto& c : cc) {
        const std::size_t rr_ = sz(r.rank), cr = sz(c.rank);
        G.assign(rr_ * cr, 0.0);
        for (std::size_t a = 0; a < rr_; ++a)
          for (std::size_t q = 0; q < cr; ++q) {
            real s = 0.0;
            const real* qa = r.Q.data() + a * alen;
            const real* wq = c.W.data() + q * alen;
            for (std::size_t t = sz(r.q_begin); t < sz(r.q_end); ++t) s += qa[t] * wq[t];
            G[a * cr + q] = s;
          }
        stats_.schur_flops += 2.0 * static_cast<double>(rr_ * cr * sz(r.q_end - r.q_begin));
        const std::size_t nr = sz(r.nrows);
        if (r.P.empty()) {
          H = G;
        } else {
          H.assign(nr * cr, 0.0);
          detail::gemm_add(nr, cr, rr_, 1.0, r.P.data(), rr_, G.data(), cr, H.data(), cr);
        }
        real* Sblk = S_.data() + sz(r.row0) * ns + sz(c.col0);
        if (c.Q.empty()) {
          for (std::size_t i = 0; i < nr; ++i)
            for (std::size_t j = 0; j < cr; ++j) Sblk[i * ns + j] -= H[i * cr + j];
        } else {
          detail::gemm_add(nr, sz(c.ncols), cr, -1.0, H.data(), cr, c.Q.data(), sz(c.ncols), Sblk, ns);
        }
      }
  }

  // 4. LU of the Schur complement.
  spiv_.assign(ns, 0);
  if (ns > 0) {
    const auto rep = solver::lu_factor_checked(S_, ns_, spiv_);
    stats_.schur_flops += 2.0 / 3.0 * static_cast<double>(ns * ns * ns);
    stats_.schur_pivot_ratio = rep.pivot_ratio();
    if (!rep.ok()) {
      stats_.schur_failed = true;
      return false;
    }
  }
  xs_.assign(ns, 0.0);
  factorized_ = true;
  return true;
}

void NetworkSolver::solve_once(std::span<real> v) const {
  const NetworkMatrix& M = *M_;
  const auto& st = M.structure();
  const std::size_t ns = sz(ns_);
  for (std::size_t i = 0; i < ns; ++i) xs_[i] = v[sz(border_to_global_[i])];
  for (std::size_t p = 0; p < st.pipes.size(); ++p) {
    const BlockLine& L = M.pipe(static_cast<index_t>(p));
    const std::size_t alen = sz(L.active() * L.block_size());
    auto y = v.subspan(sz(M.pipe_offset(static_cast<index_t>(p))), alen);
    L.solve_in_place(y);
    for (const auto& r : rows_[p]) {  // xs[rows] -= P (Q y)
      const std::size_t rk = sz(r.rank);
      tmp_.assign(rk, 0.0);
      for (std::size_t a = 0; a < rk; ++a) {
        real s = 0.0;
        const real* qa = r.Q.data() + a * alen;
        for (std::size_t t = sz(r.q_begin); t < sz(r.q_end); ++t) s += qa[t] * y[t];
        tmp_[a] = s;
      }
      if (r.P.empty()) {
        for (std::size_t i = 0; i < rk; ++i) xs_[sz(r.row0) + i] -= tmp_[i];
      } else {
        detail::gemv_add(sz(r.nrows), rk, -1.0, r.P.data(), rk, tmp_.data(), xs_.data() + r.row0);
      }
    }
  }
  if (ns > 0) solver::lu_solve(S_, ns_, spiv_, xs_);
  for (std::size_t p = 0; p < st.pipes.size(); ++p) {
    const BlockLine& L = M.pipe(static_cast<index_t>(p));
    const std::size_t alen = sz(L.active() * L.block_size());
    real* y = v.data() + M.pipe_offset(static_cast<index_t>(p));
    for (const auto& c : cols_[p]) {  // y -= W (Q xs[cols])
      const std::size_t rk = sz(c.rank);
      const real* xc = xs_.data() + c.col0;
      const real* t = xc;
      if (!c.Q.empty()) {
        tmp_.assign(rk, 0.0);
        detail::gemv_add(rk, sz(c.ncols), 1.0, c.Q.data(), sz(c.ncols), xc, tmp_.data());
        t = tmp_.data();
      }
      for (std::size_t q = 0; q < rk; ++q) {
        const real tq = t[q];
        if (tq == 0.0) continue;
        const real* wq = c.W.data() + q * alen;
        for (std::size_t i = 0; i < alen; ++i) y[i] -= tq * wq[i];
      }
    }
  }
  for (std::size_t i = 0; i < ns; ++i) v[sz(border_to_global_[i])] = xs_[i];
}

void NetworkSolver::solve_in_place(std::span<real> v) const {
  expects(factorized_, "NetworkSolver::solve_in_place: not factorized");
  expects(v.size() == sz(M_->size()), "NetworkSolver::solve_in_place: size");
  if (opt_.refine_steps <= 0) {
    solve_once(v);
    return;
  }
  v0_.assign(v.begin(), v.end());
  solve_once(v);
  res_.resize(v.size());
  for (int it = 0; it < opt_.refine_steps; ++it) {
    M_->apply(v, res_);
    for (std::size_t i = 0; i < v.size(); ++i)
      res_[i] = v0_[i] - res_[i] - (shift_.empty() ? 0.0 : shift_[i] * v[i]);
    solve_once(res_);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] += res_[i];
  }
}

}  // namespace stdg::precond
