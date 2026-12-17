#pragma once
// N = 0 member of the space-time slab for quasi-1D Euler in a nozzle (test helper for the
// D17 gates LM-1 and LM-3; PLAN.md D17, issue #76). One cell per element, piecewise-constant
// area, backward-Euler slab (degree 0 in time), path-conservative fluctuations of stdg::euler
// (the same face kernel as the DG slab):
//
//   R_i = (q_i - q_i^n) + nu (D^+_{i-1/2} + D^-_{i+1/2}),   nu = dt / h,   q = A (rho, rho u, rho E),
//
// in SI units. Inlet (left): rho_in and u_in(t) given, pressure from the first cell; outlet
// (right): p_out given, rho and u from the last cell; ghost states have the area of the
// adjacent cell. Exact Jacobian blocks by forward-mode dual numbers (stdg::euler::dual).
// This is the setting of the D17 prototype (issue #76) and of the docs/precond.md study,
// solved with real KINSOL instead of an emulation.

#include <array>
#include <cmath>
#include <numbers>
#include <span>
#include <vector>

#include "stdg/euler/dual.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/euler/fluctuation.hpp"
#include "stdg/euler/state.hpp"
#include "stdg/precond/network.hpp"

namespace stdg::testing {

struct FvNozzle {
  euler::stiffened_gas eos{4.4, 1.436e8, 0.0};  // water-like: c ~ 1000 m/s at 15.5 MPa, 700 kg/m^3
  euler::fluctuation_options flux{};
  index_t K = 48;
  real length = 1.0;
  real bump = 0.3;      ///< A(x) = 1 - bump sin^2(pi x / L)
  real rho_in = 700.0;  ///< inlet density
  real u_in = 0.0;      ///< inlet velocity of the slab being solved (new boundary data)
  real p_out = 15.5e6;  ///< outlet pressure
  real nu = 0.0;        ///< dt / h
  std::vector<real> area;  ///< cell areas (mean of the face areas)
  std::vector<real> qn;    ///< slab-start state (3 per cell)

  FvNozzle(index_t cells, real bump_amplitude) : K(cells), bump(bump_amplitude) {
    area.resize(static_cast<std::size_t>(K));
    for (index_t i = 0; i < K; ++i) {
      auto af = [&](real x) {
        const real s = std::sin(std::numbers::pi * x / length);
        return 1.0 - bump * s * s;
      };
      area[static_cast<std::size_t>(i)] =
          0.5 * (af(static_cast<real>(i) * h()) + af(static_cast<real>(i + 1) * h()));
    }
  }

  [[nodiscard]] real h() const { return length / static_cast<real>(K); }
  [[nodiscard]] index_t size() const { return 3 * K; }
  [[nodiscard]] real sound_speed() const {
    return std::sqrt(eos.gamma * (p_out + eos.p_inf) / rho_in);
  }
  [[nodiscard]] real ai(index_t i) const { return area[static_cast<std::size_t>(i)]; }

  /// Uniform state (rho_in, u, p_out) in every cell.
  [[nodiscard]] std::vector<real> uniform(real u) const {
    std::vector<real> q(static_cast<std::size_t>(size()));
    for (index_t i = 0; i < K; ++i) {
      const auto c = euler::to_conservative(eos, rho_in, u, p_out, ai(i));
      for (std::size_t k = 0; k < 3; ++k) q[static_cast<std::size_t>(3 * i) + k] = c[k];
    }
    return q;
  }

  template <class T>
  [[nodiscard]] euler::vec3<T> volume_energy(const T& rho, const T& u, const T& p, real A) const {
    const T rhoE = (p + eos.gamma * eos.p_inf) / (eos.gamma - 1) + rho * eos.q + 0.5 * rho * u * u;
    return {A * rho, A * rho * u, A * rhoE};
  }

  /// Residual of cell i from (left neighbour, own, right neighbour) states; ghosts at the ends.
  template <class T>
  [[nodiscard]] euler::vec3<T> cell_residual(index_t i, const euler::vec3<T>& qm,
                                             const euler::vec3<T>& q, const euler::vec3<T>& qp,
                                             euler::eos_status& st) const {
    const euler::geometry g{ai(i), 0.0};
    euler::vec3<T> ql = qm, qr = qp;
    euler::geometry gl{i > 0 ? ai(i - 1) : ai(i), 0.0}, gr{i + 1 < K ? ai(i + 1) : ai(i), 0.0};
    if (i == 0 || i + 1 == K) {
      const auto w = euler::to_primitive(eos, q, ai(i));
      st = euler::worst(st, w.status);
      if (!w.valid()) return {T(0.0), T(0.0), T(0.0)};
      if (i == 0) ql = volume_energy(T(rho_in), T(u_in), w.p, ai(i));
      if (i + 1 == K) qr = volume_energy(w.rho, w.u, T(p_out), ai(i));
    }
    const auto fl = euler::fluctuations(eos, ql, q, gl, g, flux);
    const auto fr = euler::fluctuations(eos, q, qr, g, gr, flux);
    st = euler::worst(st, euler::worst(fl.status, fr.status));
    euler::vec3<T> r{};
    for (std::size_t k = 0; k < 3; ++k)
      r[k] = (q[k] - qn[static_cast<std::size_t>(3 * i) + k]) + nu * (fl.dp[k] + fr.dm[k]);
    return r;
  }

  [[nodiscard]] euler::vec3<real> at(std::span<const real> q, index_t i) const {
    const auto o = static_cast<std::size_t>(3 * i);
    return {q[o], q[o + 1], q[o + 2]};
  }

  /// r <- R(q). Returns false if a state is inadmissible.
  bool residual(std::span<const real> q, std::span<real> r) const {
    euler::eos_status st = euler::eos_status::in_table;
    for (index_t i = 0; i < K; ++i) {
      const auto qm = i > 0 ? at(q, i - 1) : at(q, i);
      const auto qp = i + 1 < K ? at(q, i + 1) : at(q, i);
      const auto ri = cell_residual<real>(i, qm, at(q, i), qp, st);
      for (std::size_t k = 0; k < 3; ++k) r[static_cast<std::size_t>(3 * i) + k] = ri[k];
    }
    return st != euler::eos_status::invalid;
  }

  /// Network structure: one pipe, K elements of block size 3, dense face couplings.
  [[nodiscard]] precond::NetworkStructure structure() const {
    precond::NetworkStructure s;
    s.pipes = {{K, 3, 3, false}};
    return s;
  }

  /// Blocks of row i: lower (d R_i / d q_{i-1}), diagonal, upper (d R_i / d q_{i+1}).
  struct RowBlocks {
    std::array<real, 9> lower{}, diag{}, upper{};
  };
  bool row_jacobian(std::span<const real> q, index_t i, RowBlocks& b) const {
    using D = euler::dual<9>;
    auto seed = [&](index_t cell, std::size_t off) {
      const auto v = at(q, cell);
      return euler::vec3<D>{D::variable(v[0], off), D::variable(v[1], off + 1), D::variable(v[2], off + 2)};
    };
    euler::eos_status st = euler::eos_status::in_table;
    const auto qm = i > 0 ? seed(i - 1, 0) : euler::vec3<D>{D(0.0), D(0.0), D(0.0)};
    const auto qc = seed(i, 3);
    const auto qp = i + 1 < K ? seed(i + 1, 6) : euler::vec3<D>{D(0.0), D(0.0), D(0.0)};
    const auto r = cell_residual<D>(i, qm, qc, qp, st);
    for (std::size_t a = 0; a < 3; ++a)
      for (std::size_t c = 0; c < 3; ++c) {
        b.lower[3 * a + c] = r[a].d[c];
        b.diag[3 * a + c] = r[a].d[3 + c];
        b.upper[3 * a + c] = r[a].d[6 + c];
      }
    return st != euler::eos_status::invalid;
  }

  /// J <- dR/dq (J must have structure(); it is overwritten).
  bool jacobian(std::span<const real> q, precond::NetworkMatrix& J) const {
    J.set_zero();
    auto& L = J.pipe(0);
    RowBlocks b;
    for (index_t i = 0; i < K; ++i) {
      if (!row_jacobian(q, i, b)) return false;
      auto Dg = L.diag(i);
      for (std::size_t k = 0; k < 9; ++k) Dg[k] = b.diag[k];
      if (i > 0) set_coupling(L.lower(i), b.lower);
      if (i + 1 < K) set_coupling(L.upper(i), b.upper);
    }
    return true;
  }
  static void set_coupling(precond::LowRank& C, const std::array<real, 9>& B) {
    auto l = C.left();
    auto rr = C.right();
    for (std::size_t k = 0; k < 9; ++k) {
      l[k] = (k % 4 == 0) ? 1.0 : 0.0;
      rr[k] = B[k];
    }
  }

  /// U <- D17 magnitude A rho (1, c, c^2) per cell (stdg::euler::magnitude).
  void magnitude(std::span<const real> q, std::span<real> U) const {
    for (index_t i = 0; i < K; ++i) {
      const auto m = euler::magnitude(eos, at(q, i), ai(i));
      for (std::size_t k = 0; k < 3; ++k) U[static_cast<std::size_t>(3 * i) + k] = m[k];
    }
  }

  /// Primitive (rho, u, p) of cell i.
  [[nodiscard]] euler::primitive<real> primitive(std::span<const real> q, index_t i) const {
    return euler::to_primitive(eos, at(q, i), ai(i));
  }
};

}  // namespace stdg::testing
