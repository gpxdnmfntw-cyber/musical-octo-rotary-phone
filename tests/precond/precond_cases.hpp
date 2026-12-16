#pragma once
// Synthetic DG-like block systems for the stdg::precond tests and studies. WP L1-E (#44).
//
// Element blocks of size b = m (N+1)^2, face couplings of rank r = m (N+1) (T1 Prop. 5.2b), random
// entries from a deterministic generator. Diagonal blocks are I * d + noise, couplings have norm
// O(coupling) relative to that, so the systems are nonsymmetric and not block diagonally
// dominant for coupling ~ d.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "stdg/precond/network.hpp"
#include "stdg/solver/dense_lu.hpp"

namespace stdg::precond::testing {

/// Deterministic pseudo-random numbers in [-1, 1) (64-bit LCG, Knuth MMIX constants).
struct Lcg {
  std::uint64_t s = 12345;
  real next() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<real>(s >> 11) * 0x1.0p-52 - 1.0;
  }
};

inline std::size_t sz(index_t i) { return static_cast<std::size_t>(i); }

inline void fill_random(std::span<real> a, Lcg& g, real scale) {
  for (auto& x : a) x = scale * g.next();
}

/// Element block I*d + noise/sqrt(b), couplings P Q with entries ~ coupling / sqrt(b r).
inline void fill_pipe(BlockLine& L, Lcg& g, real d = 2.0, real coupling = 1.0) {
  const index_t b = L.block_size();
  const real sb = std::sqrt(static_cast<real>(b));
  for (index_t i = 0; i < L.elements(); ++i) {
    auto B = L.diag(i);
    fill_random(B, g, 1.0 / sb);
    for (index_t k = 0; k < b; ++k) B[sz(k * b + k)] += d;
    for (LowRank* C : {&L.lower(i), &L.upper(i)}) {
      if (C->rank() == 0) continue;
      const real s = std::sqrt(coupling / std::sqrt(static_cast<real>(b * C->rank())));
      fill_random(C->left(), g, s);
      fill_random(C->right(), g, s);
    }
  }
}

/// Fill every block of a network matrix.
inline void fill_network(NetworkMatrix& M, Lcg& g, real d = 2.0, real coupling = 1.0) {
  const auto& st = M.structure();
  for (index_t p = 0; p < static_cast<index_t>(st.pipes.size()); ++p) {
    fill_pipe(M.pipe(p), g, d, coupling);
    fill_random(M.global_col(p), g, 0.05);
    fill_random(M.global_row(p), g, 0.05);
  }
  for (index_t a = 0; a < static_cast<index_t>(st.attachments.size()); ++a) {
    fill_random(M.attach_in(a), g, 0.3);
    fill_random(M.attach_out(a), g, 0.3);
  }
  const index_t nb = M.border_size();
  auto Bd = M.border();
  fill_random(Bd, g, 0.2);
  for (index_t k = 0; k < nb; ++k) Bd[sz(k * nb + k)] += d;
}

inline real norm_inf(const std::vector<real>& v) {
  real m = 0;
  for (real x : v) m = std::max(m, std::abs(x));
  return m;
}

inline real dense_norm_inf(const std::vector<real>& A, std::size_t n) {
  real m = 0;
  for (std::size_t i = 0; i < n; ++i) {
    real s = 0;
    for (std::size_t j = 0; j < n; ++j) s += std::abs(A[i * n + j]);
    m = std::max(m, s);
  }
  return m;
}

/// Normwise backward error ||A x - v|| / (||A|| ||x|| + ||v||) (inf-norms; Rigal & Gaches 1967).
inline real backward_error(const std::vector<real>& A, const std::vector<real>& x,
                           const std::vector<real>& v) {
  const std::size_t n = v.size();
  std::vector<real> r(v);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) r[i] -= A[i * n + j] * x[j];
  return norm_inf(r) / (dense_norm_inf(A, n) * norm_inf(x) + norm_inf(v));
}

/// Dense LU solve (partial pivoting) of A x = v.
inline std::vector<real> dense_solve(std::vector<real> A, std::vector<real> v) {
  const auto n = static_cast<index_t>(v.size());
  std::vector<index_t> piv(v.size());
  (void)solver::lu_factor(A, n, piv);
  solver::lu_solve(A, n, piv, v);
  return v;
}

inline std::vector<real> random_vector(std::size_t n, Lcg& g) {
  std::vector<real> v(n);
  fill_random(v, g, 1.0);
  return v;
}

}  // namespace stdg::precond::testing
