#pragma once
// Helpers for the heat-structure tests (WP-HS, issue #96).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <span>
#include <vector>

#include "stdg/heat/heat.hpp"

namespace stdg::heat::testing {

/// x <- A^{-1} b by Gaussian elimination with partial pivoting (A n x n row-major, copied).
inline std::vector<real> dense_solve(std::vector<real> A, std::vector<real> b) {
  const std::size_t n = b.size();
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < n; ++i)
      if (std::abs(A[i * n + k]) > std::abs(A[p * n + k])) p = i;
    if (p != k) {
      for (std::size_t j = 0; j < n; ++j) std::swap(A[k * n + j], A[p * n + j]);
      std::swap(b[k], b[p]);
    }
    for (std::size_t i = k + 1; i < n; ++i) {
      const real f = A[i * n + k] / A[k * n + k];
      if (f == 0) continue;
      for (std::size_t j = k; j < n; ++j) A[i * n + j] -= f * A[k * n + j];
      b[i] -= f * b[k];
    }
  }
  for (std::size_t i = n; i-- > 0;) {
    real s = b[i];
    for (std::size_t j = i + 1; j < n; ++j) s -= A[i * n + j] * b[j];
    b[i] = s / A[i * n + i];
  }
  return b;
}

/// Stations of a stand-alone structure (ADR 0051 §5 (a): stand-alone tests use a straight
/// curve): one element of length 1 m and degree n - 1, i.e. n >= 2 stations with measures
/// summing to 1 m.
inline AxialMesh straight_stations(std::size_t n) {
  expects(n >= 2, "straight_stations: an element of degree >= 1 has >= 2 stations");
  return AxialMesh::straight(1.0, 1, n - 1);
}

/// Single-component slab state view.
struct OneComponent {
  std::vector<index_t> off;
  explicit OneComponent(std::size_t n) : off{0, static_cast<index_t>(n)} {}
  [[nodiscard]] dg::SlabState of(std::span<const real> u) const { return {u, off}; }
};

/// Newton with the exact station blocks for a structure without fluid ports (stations are
/// independent). Iterates until the Newton correction is at rounding level of the state
/// (|dW|_inf <= 8 eps |W|_inf) or 60 steps; returns the number of steps.
inline int newton(const HeatStructure& hs, std::vector<real>& W) {
  const std::size_t nb = hs.block_size();
  OneComponent oc(W.size());
  std::vector<real> R(W.size()), J(nb * nb);
  for (int it = 1; it <= 60; ++it) {
    hs.residual(oc.of(W), 0, R);
    real dmax = 0, wmax = 0;
    for (std::size_t s = 0; s < hs.stations(); ++s) {
      const auto Ws = std::span<const real>(W).subspan(s * nb, nb);
      hs.station_jacobian(oc.of(W), Ws, s, J);
      std::vector<real> b(R.begin() + static_cast<std::ptrdiff_t>(s * nb),
                          R.begin() + static_cast<std::ptrdiff_t>((s + 1) * nb));
      const auto d = dense_solve(J, b);
      for (std::size_t k = 0; k < nb; ++k) {
        W[s * nb + k] -= d[k];
        dmax = std::max(dmax, std::abs(d[k]));
        wmax = std::max(wmax, std::abs(W[s * nb + k]));
      }
    }
    if (dmax <= 8 * std::numeric_limits<real>::epsilon() * wmax) return it;
  }
  return -1;
}

}  // namespace stdg::heat::testing
