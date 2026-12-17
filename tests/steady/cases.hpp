#pragma once
// The two cases of the WP-SS tests (issue #88) on the test network of loop_case.hpp.
//
// Loop: closed ring of 10 m, A = 0.01 m^2, wall friction kf = 0.2 1/m everywhere, pump force
// 1.74 N/m on [0, 1), heater 1 kW/m on [2, 4), cooler hc = 50 W/(m K) to Ts = 280 K on [6, 8),
// calibrated form loss theta ktheta with ktheta = 1 1/m on [8, 9). Pressure level by the level
// border of T8 Prop. 3.2 (mass source on element 0 carrying the start enthalpy; level row the
// total mass). Start: rest at 300 K, 1e5 Pa.
// Pipe: open, 10 m, A = 0.01 m^2, kf = 0.2 1/m, heat source 500 W/m, mass-flow inlet
// 0.116 kg/s at 1.1614 kg/m^3, outlet pressure 1e5 Pa.

#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include "loop_case.hpp"
#include "stdg/steady/steady.hpp"

namespace stdg::steady_test {

inline constexpr real L_loop = 10, A0 = 0.01, p0 = 1e5, T0 = 300;
inline const real rho0 = p0 / (R_gas * T0);

template <std::size_t N>
struct Loop {
  using Slab = dg::SystemSlab<LoopLaw, N>;
  using DSlab = dg::SystemSlab<LoopLawDTheta, N>;
  static constexpr std::size_t n1 = N + 1;

  std::unique_ptr<real> theta = std::make_unique<real>(1.0);
  std::unique_ptr<Slab> slab;
  std::unique_ptr<DSlab> dslab;
  std::unique_ptr<steady::SlabSteady<Slab>> sys;
  std::size_t K;

  /// `form_loss` = false: ktheta = 0 everywhere (a target independent of its parameter).
  explicit Loop(std::size_t K_, real pump = 1.74, bool form_loss = true) : K(K_) {
    auto f = [&](std::size_t e) {
      const real sm = (static_cast<real>(e) + 0.5) * L_loop / static_cast<real>(K);
      const int seg = static_cast<int>(std::floor(sm));
      svec<n_aux> a{};
      a[A_] = A0;
      a[KF] = 0.2;
      a[QH] = (seg == 2 || seg == 3) ? 1000.0 : 0.0;
      a[HC] = (seg == 6 || seg == 7) ? 50.0 : 0.0;
      a[KTH] = (form_loss && seg == 8) ? 1.0 : 0.0;
      a[PUMP] = seg == 0 ? pump : 0.0;
      return a;
    };
    LoopLaw law;
    law.theta = theta.get();
    slab = std::make_unique<Slab>(law, uniform_breaks(K, L_loop), element_fields<N>(K, f), dg::Ends::periodic);
    dslab = std::make_unique<DSlab>(LoopLawDTheta{}, uniform_breaks(K, L_loop), element_fields<N>(K, f),
                                    dg::Ends::periodic);
    real* th = theta.get();
    sys = std::make_unique<steady::SlabSteady<Slab>>(
        *slab, [th](std::span<const real> t) { *th = t[0]; },
        std::vector<steady::ParameterColumn>{steady::slab_parameter_column(*dslab)});
    slab->set_initial_interpolate([](index_t, real, const svec<n_aux>&) { return state(A0, rho0, 0, T0); });
  }

  [[nodiscard]] std::vector<real> start() const {
    auto t = slab->trace();
    return {t.begin(), t.end()};
  }
  [[nodiscard]] std::size_t size() const { return static_cast<std::size_t>(sys->size()); }

  /// Level border: mass source in element 0 with the start enthalpy; level = mass of w.
  [[nodiscard]] steady::Border border(std::span<const real> w) const {
    steady::Border b;
    b.id = "mass";
    b.column.assign(size(), 0.0);
    b.row.assign(size(), 0.0);
    b.column[0] = 1.0;                         // mass, element 0, T_0
    b.column[2 * n1] = (717.5 + R_gas) * T0;   // energy: total enthalpy at the start state
    const auto& om = cheb::integral_weights<n1>();
    for (std::size_t e = 0; e < K; ++e)
      for (std::size_t a = 0; a < n1; ++a) b.row[e * 3 * n1 + a] = 0.5 * slab->ds(static_cast<index_t>(e)) * om[a];
    for (std::size_t i = 0; i < size(); ++i) b.level += b.row[i] * w[i];
    b.invariant = b.row;  // D46: l = c' for the total-mass row
    return b;
  }

  [[nodiscard]] steady::Parameter parameter(real value) const {
    steady::Parameter p;
    p.id = "K_FORM";
    p.value = value;
    p.magnitude = 1.0;  // D40: magnitude of a form loss K = 1
    p.lower = 0;
    p.expected_sign = -1;
    return p;
  }

  /// Mass flow at face j (numerical face flux, T8 R8).
  [[nodiscard]] steady::Target flow_target(index_t j, real target) const {
    steady::Target t;
    t.id = "MDOT";
    const Slab* s = slab.get();
    t.value = [s, j](std::span<const real> w, std::span<const real>) { return steady::face_flux(*s, w, j).flux[0]; };
    t.gradient = [s, j](std::span<const real> w, std::span<const real>, std::span<real> dw, std::span<real>) {
      const auto F = steady::face_flux(*s, w, j);
      constexpr std::size_t bs = 3 * n1;
      for (std::size_t i = 0; i < bs; ++i) {
        dw[static_cast<std::size_t>(F.left) * bs + i] += F.d_left[i];
        dw[static_cast<std::size_t>(F.right) * bs + i] += F.d_right[i];
      }
    };
    t.target = target;
    t.scale = std::abs(target);
    return t;
  }
};

template <std::size_t N>
struct Pipe {
  using Slab = dg::SystemSlab<LoopLaw, N>;
  static constexpr real mdot = 0.116, rho_b = 1.1614, p_b = 1e5, qh = 500, kf = 0.2;
  dg::EulerMassFlowInlet<IG> in{IG{}, [](real) { return mdot; }, [](real) { return rho_b; }};
  dg::EulerPressureOutlet<IG> out{IG{}, [](real) { return p_b; }};
  AuxSlice in7{in}, out7{out};
  std::unique_ptr<Slab> slab;
  std::unique_ptr<steady::SlabSteady<Slab>> sys;
  std::size_t K;

  explicit Pipe(std::size_t K_) : K(K_) {
    auto f = [](std::size_t) {
      svec<n_aux> a{};
      a[A_] = A0;
      a[KF] = kf;
      a[QH] = qh;
      return a;
    };
    slab = std::make_unique<Slab>(LoopLaw{}, uniform_breaks(K, L_loop), element_fields<N>(K, f), dg::Ends::open);
    slab->set_boundary(-1, &in7);
    slab->set_boundary(+1, &out7);
    sys = std::make_unique<steady::SlabSteady<Slab>>(*slab);
    const real u = mdot / (rho_b * A0);
    const real T = p_b / (R_gas * rho_b);
    slab->set_initial_interpolate([u, T](index_t, real, const svec<n_aux>&) { return state(A0, rho_b, u, T); });
  }
  [[nodiscard]] std::vector<real> start() const {
    auto t = slab->trace();
    return {t.begin(), t.end()};
  }
};

/// Pressure from a conservative state of area A (ideal gas, gamma = 1.4).
inline real pressure(const svec<3>& q, real A) { return 0.4 * (q[2] - 0.5 * q[1] * q[1] / q[0]) / A; }

}  // namespace stdg::steady_test
