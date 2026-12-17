#pragma once
// Test laws for the systems slab (WP L1-B): constant-coefficient linear acoustics with exact
// upwind fluctuations, and a toy system with a non-conservative product in the dynamic
// variables, a source and a conserved combination (T1 Sect. 9 test 12).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "stdg/dg/system_law.hpp"

namespace stdg::test_laws {

using dg::FluctuationJacobian;
using dg::FluctuationPair;
using dg::NcpJacobian;
using dg::smat;
using dg::svec;

/// p_t + u0 p_s + rho0 c^2 v_s = 0,  v_t + u0 v_s + p_s / rho0 = 0;  q = (p, v).
/// Upwind fluctuations D^-+ = A^-+ (q_R - q_L).
struct LinearAcoustics {
  static constexpr std::size_t m = 2;
  static constexpr std::size_t n_aux = 0;
  static constexpr bool ncp_uses_dq = false;
  static constexpr bool has_source = false;
  real rho0 = 1, c = 1, u0 = 0.5;

  [[nodiscard]] smat<2> A() const { return {{{u0, rho0 * c * c}, {1 / rho0, u0}}}; }
  /// A^+ (sign = +1) or A^- (sign = -1): sum over fields of max/min(lambda, 0) r l^T.
  [[nodiscard]] smat<2> A_part(int sign) const {
    const real z = rho0 * c;
    const std::array<real, 2> lam{u0 + c, u0 - c};
    // r+ = (z, 1), r- = (-z, 1); l+ = (1/(2z), 1/2), l- = (-1/(2z), 1/2).
    const std::array<std::array<real, 2>, 2> r{{{z, 1}, {-z, 1}}};
    const std::array<std::array<real, 2>, 2> l{{{0.5 / z, 0.5}, {-0.5 / z, 0.5}}};
    smat<2> M{};
    for (std::size_t k = 0; k < 2; ++k) {
      const real lk = sign > 0 ? std::max(lam[k], real{0}) : std::min(lam[k], real{0});
      for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j) M[i][j] += lk * r[k][i] * l[k][j];
    }
    return M;
  }
  static svec<2> mv(const smat<2>& M, const svec<2>& x) {
    return {M[0][0] * x[0] + M[0][1] * x[1], M[1][0] * x[0] + M[1][1] * x[1]};
  }

  [[nodiscard]] svec<2> flux(const svec<2>& q, const svec<0>&) const { return mv(A(), q); }
  [[nodiscard]] smat<2> flux_jacobian(const svec<2>&, const svec<0>&) const { return A(); }
  [[nodiscard]] svec<2> nonconservative(const svec<2>&, const svec<2>&, const svec<0>&, const svec<0>&) const {
    return {};
  }
  [[nodiscard]] NcpJacobian<2> nonconservative_jacobian(const svec<2>&, const svec<2>&, const svec<0>&,
                                                        const svec<0>&) const {
    return {};
  }
  [[nodiscard]] FluctuationPair<2> fluctuations(const svec<2>& ql, const svec<2>& qr, const svec<0>&,
                                                const svec<0>&) const {
    const svec<2> d{qr[0] - ql[0], qr[1] - ql[1]};
    return {mv(A_part(-1), d), mv(A_part(+1), d)};
  }
  [[nodiscard]] FluctuationJacobian<2> fluctuation_jacobian(const svec<2>& ql, const svec<2>& qr,
                                                            const svec<0>& a, const svec<0>& b) const {
    FluctuationJacobian<2> j{};
    const auto f = fluctuations(ql, qr, a, b);
    j.dm = f.dm;
    j.dp = f.dp;
    j.dm_dqr = A_part(-1);
    j.dp_dqr = A_part(+1);
    for (std::size_t i = 0; i < 2; ++i)
      for (std::size_t k = 0; k < 2; ++k) {
        j.dm_dql[i][k] = -j.dm_dqr[i][k];
        j.dp_dql[i][k] = -j.dp_dqr[i][k];
      }
    return j;
  }
  [[nodiscard]] real max_speed(const svec<2>&, const svec<0>&) const { return std::abs(u0) + c; }
  [[nodiscard]] eos_status status(const svec<2>&, const svec<0>&) const { return eos_status::in_table; }
  /// D17 magnitude: the background acoustic scales (rho0 c^2, c).
  [[nodiscard]] svec<2> magnitude(const svec<2>&, const svec<0>&) const { return {rho0 * c * c, c}; }

  /// Exact solution of the periodic Cauchy problem with initial data (p0, v0).
  template <class P, class V>
  [[nodiscard]] svec<2> exact(const P& p0, const V& v0, real s, real t) const {
    const real z = rho0 * c;
    auto wp = [&](real x) { return 0.5 * (v0(x) + p0(x) / z); };
    auto wm = [&](real x) { return 0.5 * (v0(x) - p0(x) / z); };
    const real a = wp(s - (u0 + c) * t), b = wm(s - (u0 - c) * t);
    return {z * (a - b), a + b};
  }
};

/// Toy system q = (a, b), stationary field kappa(s):
///   a_t + (a^2/2)_s + b a_s = kappa a b,   b_t + (b^2/2)_s - b a_s = -kappa a b.
/// B = [[b, 0], [-b, 0]] acts on d_s q (ncp_uses_dq); c = (1, 1) has c^T B = 0, c^T S = 0, so
/// a + b is conserved while a and b are not (T1 Prop 3.4). Path linear in q:
/// N = (bbar da, -bbar da), bbar = (b_L + b_R)/2 (exact); fluctuations Rusanov with a fixed
/// speed s (smooth, path-consistent). Kernels are templates in the scalar type so the
/// hand-written Jacobians can be checked by complex step.
struct ToyNcp {
  static constexpr std::size_t m = 2;
  static constexpr std::size_t n_aux = 1;
  static constexpr bool ncp_uses_dq = true;
  static constexpr bool has_source = true;
  real speed = 3;

  template <class T>
  static std::array<T, 2> flux_t(const std::array<T, 2>& q) {
    return {0.5 * q[0] * q[0], 0.5 * q[1] * q[1]};
  }
  template <class T>
  static std::array<T, 2> ncp_t(const std::array<T, 2>& q, const std::array<T, 2>& dq) {
    return {q[1] * dq[0], -q[1] * dq[0]};
  }
  template <class T>
  static std::array<T, 2> source_t(const std::array<T, 2>& q, real kappa) {
    const T s = kappa * q[0] * q[1];
    return {s, -s};
  }
  template <class T>
  std::array<std::array<T, 2>, 2> fluct_t(const std::array<T, 2>& ql, const std::array<T, 2>& qr) const {
    const auto fl = flux_t(ql), fr = flux_t(qr);
    const T bbar = 0.5 * (ql[1] + qr[1]);
    const T da = qr[0] - ql[0];
    const std::array<T, 2> n{bbar * da, -(bbar * da)};
    std::array<std::array<T, 2>, 2> r{};
    for (std::size_t i = 0; i < 2; ++i) {
      const T central = 0.5 * (fr[i] - fl[i] + n[i]);
      const T diss = 0.5 * speed * (qr[i] - ql[i]);
      r[0][i] = central - diss;
      r[1][i] = central + diss;
    }
    return r;
  }

  [[nodiscard]] svec<2> flux(const svec<2>& q, const svec<1>&) const { return flux_t(q); }
  [[nodiscard]] smat<2> flux_jacobian(const svec<2>& q, const svec<1>&) const {
    return {{{q[0], 0}, {0, q[1]}}};
  }
  [[nodiscard]] svec<2> nonconservative(const svec<2>& q, const svec<2>& dq, const svec<1>&, const svec<1>&) const {
    return ncp_t(q, dq);
  }
  [[nodiscard]] NcpJacobian<2> nonconservative_jacobian(const svec<2>& q, const svec<2>& dq, const svec<1>&,
                                                        const svec<1>&) const {
    NcpJacobian<2> j{};
    j.dq = {{{0, dq[0]}, {0, -dq[0]}}};
    j.ddq = {{{q[1], 0}, {-q[1], 0}}};
    return j;
  }
  [[nodiscard]] svec<2> source(const svec<2>& q, const svec<1>& a) const { return source_t(q, a[0]); }
  [[nodiscard]] smat<2> source_jacobian(const svec<2>& q, const svec<1>& a) const {
    const real k = a[0];
    return {{{k * q[1], k * q[0]}, {-k * q[1], -k * q[0]}}};
  }
  [[nodiscard]] FluctuationPair<2> fluctuations(const svec<2>& ql, const svec<2>& qr, const svec<1>&,
                                                const svec<1>&) const {
    const auto r = fluct_t(ql, qr);
    return {r[0], r[1]};
  }
  [[nodiscard]] FluctuationJacobian<2> fluctuation_jacobian(const svec<2>& ql, const svec<2>& qr,
                                                            const svec<1>& al, const svec<1>& ar) const {
    FluctuationJacobian<2> j{};
    const auto f = fluctuations(ql, qr, al, ar);
    j.dm = f.dm;
    j.dp = f.dp;
    const real bbar = 0.5 * (ql[1] + qr[1]), da = qr[0] - ql[0], h = 0.5 * speed;
    // central part C = 1/2 (f_R - f_L + N)
    const smat<2> dC_dql{{{0.5 * (-ql[0] - bbar), 0.25 * da}, {0.5 * bbar, 0.5 * (-ql[1]) - 0.25 * da}}};
    const smat<2> dC_dqr{{{0.5 * (qr[0] + bbar), 0.25 * da}, {-0.5 * bbar, 0.5 * qr[1] - 0.25 * da}}};
    for (std::size_t i = 0; i < 2; ++i)
      for (std::size_t k = 0; k < 2; ++k) {
        const real d = i == k ? h : 0;
        j.dm_dql[i][k] = dC_dql[i][k] + d;
        j.dm_dqr[i][k] = dC_dqr[i][k] - d;
        j.dp_dql[i][k] = dC_dql[i][k] - d;
        j.dp_dqr[i][k] = dC_dqr[i][k] + d;
      }
    return j;
  }
  [[nodiscard]] real max_speed(const svec<2>& q, const svec<1>&) const {
    return std::max(std::abs(q[0] + q[1]), std::abs(q[1]));
  }
  [[nodiscard]] eos_status status(const svec<2>&, const svec<1>&) const { return eos_status::in_table; }
  [[nodiscard]] svec<2> magnitude(const svec<2>& q, const svec<1>&) const { return {std::abs(q[0]), std::abs(q[1])}; }
};

static_assert(dg::SystemLaw<LinearAcoustics>);
static_assert(dg::SystemLaw<ToyNcp>);

}  // namespace stdg::test_laws
