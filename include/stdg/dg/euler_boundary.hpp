#pragma once
// Open-end boundary conditions of quasi-1D Euler for SystemSlab (WP L1-B, issue #46).
//
// The boundary components of the network format (L1-C, docs/net-format.md: wall, outflow,
// massflow, reservoir) as ghost states for SystemSlab with Ends::open. A ghost is evaluated
// at every padded tau-node of the end face with that node's physical time (BoundaryPoint),
// so time-dependent data are sampled where the fluctuations are; the face itself is the
// law's DLM fluctuation between the ghost and the interior trace (Roe by default), which
// takes the characteristic decision.
//
// Data are functions of time (e.g. wrap a stdg::net::TimeSeries: [&s](real t){ return
// s.value(t); }). The EOS concept of L1-A has no temperature, so the temperature of the
// network format is given here as a density (rho_b for massflow, rho_0 for reservoir); the
// conversion T -> rho belongs to the EOS layer (L2).
//
//   EulerWall             (A rho, -A rho u, A rho E): zero mass and energy flux exactly
//                          (Roe and Rusanov: the averaged velocity is zero)
//   EulerPressureOutlet   (rho, u, p_b(t)): static back pressure, interior rho and u
//   EulerMassFlowInlet    (rho_b(t), u_b, p) with A rho_b u_b = mdot(t) into the pipe
//   EulerReservoirInlet   (rho_0(t), u, p_0(t) - rho_0 u^2 / 2): total pressure in the
//                          incompressible (Bernoulli) form, exact to O(M^2); the isentropic
//                          compressible form needs the entropy of the EOS (L2)
//
// Each condition has the exact Jacobian d ghost / d q_in (branches frozen).

#include <array>
#include <cmath>
#include <functional>
#include <utility>

#include "stdg/core.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/dg/system_law.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/euler/state.hpp"

namespace stdg::dg {

/// Wall (closed end): mirror state. Exact and EOS-free.
class EulerWall final : public BoundaryCondition<3, 2> {
public:
  [[nodiscard]] svec<3> ghost(const BoundaryPoint& /*p*/, const svec<3>& q, const svec<2>& /*a*/) const override {
    return {q[0], -q[1], q[2]};
  }
  [[nodiscard]] smat<3> ghost_jacobian(const BoundaryPoint& /*p*/, const svec<3>& /*q*/,
                                       const svec<2>& /*a*/) const override {
    return {{{1, 0, 0}, {0, -1, 0}, {0, 0, 1}}};
  }
};

/// Ghost from primitive data: the subclass gives w_g = (rho, u, p)_g as a function of the
/// interior primitives w = (rho, u, p), the area and the time, with d w_g / d w.
template <euler::Eos E>
class EulerPrimitiveBoundary : public BoundaryCondition<3, 2> {
public:
  explicit EulerPrimitiveBoundary(E eos) : eos_(std::move(eos)) {}

  [[nodiscard]] svec<3> ghost(const BoundaryPoint& p, const svec<3>& q, const svec<2>& a) const override {
    const auto w = interior(q, a[0]);
    smat<3> dwg{};
    const auto wg = ghost_primitive(p, {w.rho, w.u, w.p}, a[0], dwg);
    return euler::to_conservative(eos_, wg[0], wg[1], wg[2], a[0]);
  }

  [[nodiscard]] smat<3> ghost_jacobian(const BoundaryPoint& p, const svec<3>& q, const svec<2>& a) const override {
    const real A = a[0];
    const auto w = interior(q, A);
    smat<3> dwg{};
    const auto wg = ghost_primitive(p, {w.rho, w.u, w.p}, A, dwg);
    // d w / d q at fixed A (d(rho e) = kappa d rho + eps d p).
    const real u = w.u;
    const smat<3> dw{{{1 / A, 0, 0},
                      {-u / q[0], 1 / q[0], 0},
                      {(0.5 * u * u - w.kappa) / (A * w.eps), -u / (A * w.eps), 1 / (A * w.eps)}}};
    // d q_g / d w_g.
    const real e = eos_.internal_energy(wg[0], wg[2]);
    const auto t = euler::thermo(eos_, wg[0], e);
    if (t.status == euler::eos_status::invalid) throw InadmissibleState("Euler boundary: invalid ghost state");
    const real rg = wg[0], ug = wg[1];
    const smat<3> dq{{{A, 0, 0}, {A * ug, A * rg, 0}, {A * (t.kappa + 0.5 * ug * ug), A * rg * ug, A * t.eps}}};
    smat<3> G{};
    for (std::size_t i = 0; i < 3; ++i)
      for (std::size_t j = 0; j < 3; ++j)
        for (std::size_t k = 0; k < 3; ++k)
          for (std::size_t l = 0; l < 3; ++l) G[i][l] += dq[i][j] * dwg[j][k] * dw[k][l];
    return G;
  }

protected:
  /// w_g from w = (rho, u, p); dwg = d w_g / d w.
  [[nodiscard]] virtual svec<3> ghost_primitive(const BoundaryPoint& p, const svec<3>& w, real area,
                                                smat<3>& dwg) const = 0;

private:
  [[nodiscard]] euler::primitive<real> interior(const svec<3>& q, real A) const {
    const auto w = euler::to_primitive(eos_, q, A);
    if (!w.valid()) throw InadmissibleState("Euler boundary: inadmissible interior trace");
    return w;
  }
  E eos_;
};

/// Outflow with static back pressure p_b(t) (network `outflow p=`).
template <euler::Eos E>
class EulerPressureOutlet final : public EulerPrimitiveBoundary<E> {
public:
  EulerPressureOutlet(E eos, std::function<real(real)> p_b)
      : EulerPrimitiveBoundary<E>(std::move(eos)), p_b_(std::move(p_b)) {}

protected:
  [[nodiscard]] svec<3> ghost_primitive(const BoundaryPoint& p, const svec<3>& w, real /*area*/,
                                        smat<3>& dwg) const override {
    dwg = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 0}}};
    return {w[0], w[1], p_b_(p.t)};
  }

private:
  std::function<real(real)> p_b_;
};

/// Prescribed mass flow mdot(t) into the pipe (positive: from the boundary into the pipe)
/// at density rho_b(t) (network `massflow mdot= T=`, with T given as a density).
template <euler::Eos E>
class EulerMassFlowInlet final : public EulerPrimitiveBoundary<E> {
public:
  EulerMassFlowInlet(E eos, std::function<real(real)> mdot, std::function<real(real)> rho_b)
      : EulerPrimitiveBoundary<E>(std::move(eos)), mdot_(std::move(mdot)), rho_b_(std::move(rho_b)) {}

protected:
  [[nodiscard]] svec<3> ghost_primitive(const BoundaryPoint& p, const svec<3>& w, real area,
                                        smat<3>& dwg) const override {
    dwg = {{{0, 0, 0}, {0, 0, 0}, {0, 0, 1}}};
    const real rb = rho_b_(p.t);
    // Into the pipe: +s at the start (side -1), -s at the end (side +1).
    const real ub = -static_cast<real>(p.side) * mdot_(p.t) / (area * rb);
    return {rb, ub, w[2]};
  }

private:
  std::function<real(real)> mdot_, rho_b_;
};

/// Reservoir with total pressure p_0(t) and density rho_0(t) (network `reservoir p= T=`,
/// with T given as a density), incompressible total-pressure form.
template <euler::Eos E>
class EulerReservoirInlet final : public EulerPrimitiveBoundary<E> {
public:
  EulerReservoirInlet(E eos, std::function<real(real)> p0, std::function<real(real)> rho0)
      : EulerPrimitiveBoundary<E>(std::move(eos)), p0_(std::move(p0)), rho0_(std::move(rho0)) {}

protected:
  [[nodiscard]] svec<3> ghost_primitive(const BoundaryPoint& p, const svec<3>& w, real /*area*/,
                                        smat<3>& dwg) const override {
    const real r0 = rho0_(p.t);
    const real u = w[1];
    dwg = {{{0, 0, 0}, {0, 1, 0}, {0, -r0 * u, 0}}};
    return {r0, u, p0_(p.t) - 0.5 * r0 * u * u};
  }

private:
  std::function<real(real)> p0_, rho0_;
};

}  // namespace stdg::dg
