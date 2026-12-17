#pragma once
// Interface between a heat structure and the fluid component it is wetted by. Owner: WP-HS
// (issue #96). Theory: T5 §9 (conjugate coupling), Prop. 9.1 and 9.2.
//
// Stations. A heat structure has one radial wall per station; the stations are the fluid
// collocation nodes of the channel (every CGL node of every axial element, including the
// duplicated nodes of shared element faces, T5 §9 "Station placement"). The fluid owns the
// numbering; the heat structure uses station s of the port as its own station s.
//
// Direction wall <- fluid. The surface closure reads, at every padded time node of the slab,
// the fluid variables it needs (closure-defined layout; liquid convection: rho, rho u, rho E of
// the liquid phase) through FluidPort::trace, and their directional derivative through
// FluidPort::trace_tangent (exact J v).
//
// Direction wall -> fluid. The fluid source per unit length at station s and time node q is
// P_s q''_s,q (P_s = 2 pi r_s the wetted perimeter), with q'' from
// HeatStructure::surface_flux. The same closure value enters the wall residual, so wall +
// fluid enthalpy is conserved exactly when the fluid integrates the nodal source with the
// station weights and projects it in time with the same P = Pi_N V_M^{-1}
// (HeatStructure::time_ops(); Prop. 9.1 with padded nodes, T6 Prop. 4.2, D32 §8). The wall needs no access to the fluid unknowns beyond the
// port, and the fluid needs no access to the wall unknowns beyond surface_flux,
// surface_flux_tangent and surface_flux_partials.
//
// Time nodes (D32 §8). Data, closures and fluxes live at the M_t + 1 padded CGL nodes tau_q of
// the slab (M_t >= 2 N_t + 1), not at the N_t + 1 nodes of the unknowns: trace() receives the
// node set, and surface_flux* return one value per padded node. Both components use the same
// tau_q, so node q is the same instant for wall and fluid. This is the interface the boiling
// closures (L5b) and the system slab (WP-HSI) implement.
//
// D17 magnitudes (D32 §9). In the coupled assembly the row magnitude T of a wall row includes
// its fluid columns. input_magnitudes() returns, for each closure input y_k at each padded
// node, sum_j |d y_k / d U_j| U_j over the fluid unknowns U_j it depends on, with the fluid's
// own D17 magnitudes U_j; the heat structure multiplies by |dR / d y_k| (exact, dual numbers)
// and adds the result to its row magnitudes. A port that returns false leaves the own-block
// value, which is allowed only for a stand-alone structure.

#include <cstddef>
#include <span>

#include "stdg/core.hpp"
#include "stdg/dg/slab_system.hpp"

namespace stdg::heat {

class FluidPort {
public:
  FluidPort() = default;
  FluidPort(const FluidPort&) = default;
  FluidPort& operator=(const FluidPort&) = default;
  FluidPort(FluidPort&&) = default;
  FluidPort& operator=(FluidPort&&) = default;
  virtual ~FluidPort() = default;

  /// Number of stations (wall copies) along the channel.
  [[nodiscard]] virtual std::size_t num_stations() const = 0;
  /// Axial measure of station s (m): its weight in the fluid's element integral, so that
  /// sum_s length(s) g(z_s) is the fluid's integral of g over the channel.
  [[nodiscard]] virtual real station_length(std::size_t s) const = 0;
  /// Closure inputs at the padded time nodes tau (in [-1, 1], tau.size() = nq):
  /// y[q * nv + k], q = 0..nq-1.
  virtual void trace(const dg::SlabState& u, std::size_t s, std::size_t nv, std::span<const real> tau,
                     std::span<real> y) const = 0;
  /// Directional derivative of trace() at u in the direction v.
  virtual void trace_tangent(const dg::SlabState& u, const dg::SlabState& v, std::size_t s,
                             std::size_t nv, std::span<const real> tau, std::span<real> ydot) const = 0;
  /// D17 magnitude of the fluid columns behind each closure input (see header):
  /// mag[q * nv + k] = sum_j |d y_k(tau_q) / d U_j| U_j. Returns false if not provided.
  virtual bool input_magnitudes(const dg::SlabState& /*u0*/, std::size_t /*s*/, std::size_t /*nv*/,
                                std::span<const real> /*tau*/, std::span<real> /*mag*/) const {
    return false;
  }
};

}  // namespace stdg::heat
