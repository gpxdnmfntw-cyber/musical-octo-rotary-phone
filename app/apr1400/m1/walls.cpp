// Fuel rods and steam generator tube wall of gate M1 in their steady limit (WP-S1, issue
// #89; ADR 0069). See walls.hpp.

#include "walls.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numbers>
#include <sstream>

#include "stdg/heat/axial.hpp"
#include "stdg/heat/slab.hpp"
#include "stdg/heat/structure.hpp"

namespace stdg::apr1400 {

namespace {

/// x <- A^{-1} b, Gaussian elimination with partial pivoting (A n x n row-major, copied).
std::vector<real> dense_solve(std::vector<real> A, std::vector<real> b) {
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

/// Steady solve of a structure without fluid ports: the stations are uncoupled, so Newton
/// takes the exact station blocks, at most 60 steps, stopped when |dW|_inf <= 8 u |W|_inf
/// (the correction is at the rounding level of the state). Returns the step count, -1 if the
/// count is reached.
int steady_newton(heat::HeatStructure& hs, std::vector<real>& W) {
  const std::size_t nb = hs.block_size(), ns = hs.stations();
  const std::vector<index_t> off{0, static_cast<index_t>(W.size())};
  std::vector<real> R(W.size()), J(nb * nb), Rs(nb);
  hs.set_component_index(0);
  for (int it = 1; it <= 60; ++it) {
    const dg::SlabState u{W, off};
    hs.residual(u, 0, R);
    std::vector<real> W0 = W;
    real dmax = 0, wmax = 0;
    for (std::size_t st = 0; st < ns; ++st) {
      const std::span<const real> Ws(W0.data() + st * nb, nb);
      hs.station_jacobian(u, Ws, st, J);
      std::copy_n(R.begin() + static_cast<std::ptrdiff_t>(st * nb), nb, Rs.begin());
      const auto d = dense_solve(J, Rs);
      for (std::size_t k = 0; k < nb; ++k) {
        W[st * nb + k] -= d[k];
        dmax = std::max(dmax, std::abs(d[k]));
        wmax = std::max(wmax, std::abs(W[st * nb + k]));
      }
    }
    if (!std::isfinite(dmax)) return -1;
    if (dmax <= 8 * std::numeric_limits<real>::epsilon() * wmax) return it;
  }
  return -1;
}

// One linear axial element of unit length (two identical stations, the fewest an AxialMesh
// holds, D51): every station carries the same data, so station 0 is the per-unit-length wall.
heat::HeatStructure steady_structure(heat::Geometry g) {
  return heat::HeatStructure(heat::RadialModel(std::move(g)), heat::AxialMesh::straight(1.0, 1, 1),
                             {.time_degree = 1, .steady = true});
}

}  // namespace

// ------------------------------------------------------------------------- core

CoreHeat::CoreHeat(real power, real active_length, real shape_argument)
    : power_(power), length_(active_length), c_(shape_argument) {
  expects(power > 0 && active_length > 0, "CoreHeat: power and active length > 0");
  expects(shape_argument > 0 && shape_argument < std::numbers::pi, "CoreHeat: 0 < c < pi (positive shape)");
  peak_ = c_ / (2 * std::sin(c_ / 2));
}

real CoreHeat::linear_rate(real s) const {
  if (!(s >= 0 && s <= length_)) return 0;
  return power_ / length_ * peak_ * std::cos(c_ * (s / length_ - 0.5));
}

// ------------------------------------------------------------------------- tube wall

SgTubeWall::SgTubeWall(TubeBundle bundle, heat::Material wall, real T_sat)
    : b_(bundle), wall_(std::move(wall)), T_sat_(T_sat) {
  expects(b_.r_inner > 0 && b_.r_outer > b_.r_inner && b_.tubes > 0, "SgTubeWall: 0 < r_i < r_o, tubes > 0");
  expects(b_.heated_end > b_.heated_begin, "SgTubeWall: heated_begin < heated_end");
  const auto kc = wall_.k_series();
  expects(!kc.empty() && kc.size() <= 2,
          "SgTubeWall: the closed form needs a conductivity linear in T (Chebyshev degree <= 1)");
  // k = k0 + k1 x, x = (2T - T_lo - T_hi) / (T_hi - T_lo)  =>  k = alpha + beta T.
  const real a = wall_.T_lo(), b = wall_.T_hi();
  const real k0 = kc[0], k1 = kc.size() > 1 ? kc[1] : 0.0;
  beta_ = 2 * k1 / (b - a);
  alpha_ = k0 - k1 * (a + b) / (b - a);
}

// ------------------------------------------------------------------------- stand-alone rod

std::vector<RodStation> solve_rod(const RodData& rod, std::span<const CoolantStation> stations) {
  heat::Geometry g;
  g.layers.push_back({rod.fuel, rod.r_pellet, rod.fuel_elements, rod.fuel_degree});
  g.layers.push_back({rod.clad, rod.r_clad_outer, rod.clad_elements, rod.clad_degree});
  heat::Gap gap;
  gap.width = rod.r_clad_inner - rod.r_pellet;
  gap.h_contact = rod.gap_conductance;
  g.gaps.push_back(gap);
  std::vector<RodStation> out;
  for (const CoolantStation& c : stations) {
    auto hs = steady_structure(g);
    hs.set_surface(heat::Side::outer, std::make_shared<heat::Robin>(c.h, c.T));
    const real q = c.q_lin;
    hs.set_power({{0, 1.0}}, [q](std::size_t, real) { return q; });
    // stored energy of the rod at the coolant temperature
    hs.set_uniform_temperature(c.T);
    const real E_c = hs.energy(0);
    std::vector<real> W(static_cast<std::size_t>(hs.size()));
    hs.initial_guess(W);
    RodStation r;
    r.s = c.s;
    r.q_lin = q;
    r.T_coolant = c.T;
    r.h = c.h;
    r.newton = steady_newton(hs, W);
    hs.accept(W);
    r.T_center = hs.temperature(0, 0.0);
    r.T_fuel_surface = hs.temperature(0, rod.r_pellet);
    r.T_clad_inner = hs.temperature(0, rod.r_clad_inner);
    r.T_clad_outer = hs.surface_temperature(0, heat::Side::outer);
    heat::WallFlux<real> f[1];
    const std::vector<index_t> off{0, static_cast<index_t>(W.size())};
    hs.surface_flux(dg::SlabState{W, off}, 0, heat::Side::outer, f);
    r.q_surface = hs.wetted_perimeter(heat::Side::outer) * f[0].total();
    r.time_constant = q > 0 ? 2 * std::numbers::pi * (hs.energy(0) - E_c) / q : 0.0;
    out.push_back(r);
  }
  return out;
}

// ------------------------------------------------------------------------- stand-alone wall

std::vector<WallStation> check_wall(const SgTubeWall& wall, real H, std::span<const CoolantStation> stations,
                                    std::size_t elements, std::size_t degree) {
  heat::Geometry g;
  g.r_inner = wall.bundle().r_inner;
  g.layers.push_back({wall.material(), wall.bundle().r_outer, elements, degree});
  std::vector<WallStation> out;
  for (const CoolantStation& c : stations) {
    WallStation w;
    w.s = c.s;
    w.T_coolant = c.T;
    w.h_inner = c.h;
    const auto ser = wall.series(c.T, c.h, H);
    w.q_series = ser.q_tube;
    w.T_wall_inner_series = ser.T_wall_inner;
    auto hs = steady_structure(g);
    hs.set_surface(heat::Side::inner, std::make_shared<heat::Robin>(c.h, c.T));
    hs.set_surface(heat::Side::outer, std::make_shared<heat::Robin>(H, wall.sink_temperature()));
    hs.set_uniform_temperature(0.5 * (c.T + wall.sink_temperature()));
    std::vector<real> W(static_cast<std::size_t>(hs.size()));
    hs.initial_guess(W);
    w.newton = steady_newton(hs, W);
    hs.accept(W);
    heat::WallFlux<real> f[1];
    const std::vector<index_t> off{0, static_cast<index_t>(W.size())};
    hs.surface_flux(dg::SlabState{W, off}, 0, heat::Side::inner, f);
    // q'' is out of the wall; the heat flow into the wall from the coolant is -q'' 2 pi r_i.
    w.q_structure = -hs.wetted_perimeter(heat::Side::inner) * f[0].total();
    w.T_wall_inner_structure = hs.surface_temperature(0, heat::Side::inner);
    w.relative = (w.q_structure - w.q_series) / w.q_series;
    out.push_back(w);
  }
  return out;
}

// ------------------------------------------------------------------------- report

std::string format_rod(const std::vector<RodStation>& r) {
  std::ostringstream o;
  char buf[256];
  o << "      s (m)   q' (W/m)   T_cool (K)  h (W/m2K)  T_center  T_fuel_s  T_clad_i  T_clad_o (K)  q_surf/q'-1  tau (s)  Newton\n";
  for (const auto& x : r) {
    std::snprintf(buf, sizeof buf, "  %9.4f %10.2f %11.3f %10.1f %9.2f %9.2f %9.2f %9.2f %13.2e %8.3f %5d\n", x.s,
                  x.q_lin, x.T_coolant, x.h, x.T_center, x.T_fuel_surface, x.T_clad_inner, x.T_clad_outer,
                  x.q_lin > 0 ? x.q_surface / x.q_lin - 1 : 0.0, x.time_constant, x.newton);
    o << buf;
  }
  return o.str();
}

std::string format_wall(const std::vector<WallStation>& w) {
  std::ostringstream o;
  char buf[256];
  o << "      s (m)  T_cool (K)  h_i (W/m2K)  q_series (W/m)  q_structure (W/m)  relative   T_wi series/structure (K)  Newton\n";
  real worst = 0;
  for (const auto& x : w) {
    std::snprintf(buf, sizeof buf, "  %9.4f %11.3f %12.1f %15.6f %18.6f %10.2e   %10.4f %10.4f %6d\n", x.s, x.T_coolant,
                  x.h_inner, x.q_series, x.q_structure, x.relative, x.T_wall_inner_series, x.T_wall_inner_structure,
                  x.newton);
    o << buf;
    worst = std::max(worst, std::abs(x.relative));
  }
  std::snprintf(buf, sizeof buf, "  largest |relative| %.2e (reported, not judged; ADR 0069 s4)\n", worst);
  o << buf;
  return o.str();
}

}  // namespace stdg::apr1400
