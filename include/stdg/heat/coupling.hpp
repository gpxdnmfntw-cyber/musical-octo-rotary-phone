#pragma once
// Interface between a heat structure and the fluid component it is wetted by. Owner: WP-HS
// (issue #96). Theory: T5 §9 (conjugate coupling), Prop. 9.1 and 9.2.
//
// Stations. A heat structure has one radial wall per station; the stations are the fluid
// collocation nodes of the channel (every CGL node of every axial element, including the
// duplicated nodes of shared element faces, T5 §9 "Station placement"). The fluid owns the
// numbering; the heat structure uses station s of the port as its own station s.
//
// Direction wall <- fluid. The surface closure reads, at every time node of the slab, the
// fluid variables it needs (closure-defined layout; liquid convection: rho, rho u, rho E of
// the liquid phase) through FluidPort::trace, and their directional derivative through
// FluidPort::trace_tangent (exact J v).
//
// Direction wall -> fluid. The fluid source per unit length at station s and time node q is
// P_s q''_s,q (P_s = 2 pi r_s the wetted perimeter), with q'' from
// HeatStructure::surface_flux. The same closure value enters the wall residual, so wall +
// fluid enthalpy is conserved exactly when the fluid integrates the nodal source with the
// station weights (Prop. 9.1). The wall needs no access to the fluid unknowns beyond the
// port, and the fluid needs no access to the wall unknowns beyond surface_flux,
// surface_flux_tangent and surface_flux_partials.
//
// Time nodes. Both components use the CGL nodes of the same slab degree (the slab system
// has one time degree), so node q is the same instant for wall and fluid.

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
  /// Closure inputs at the time nodes of the slab: y[q * nv + k], q = 0..nq-1.
  virtual void trace(const dg::SlabState& u, std::size_t s, std::size_t nv,
                     std::span<real> y) const = 0;
  /// Directional derivative of trace() at u in the direction v.
  virtual void trace_tangent(const dg::SlabState& u, const dg::SlabState& v, std::size_t s,
                             std::size_t nv, std::span<real> ydot) const = 0;
};

}  // namespace stdg::heat
