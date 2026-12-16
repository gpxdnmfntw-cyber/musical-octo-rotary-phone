// Transient radial conduction (WP-HS, issue #96; T5 §6, §7, §10 (ii), (v)): Bessel-series
// cylinder (space and time convergence), manufactured solution with temperature-dependent
// properties, and the discrete enthalpy balance of T5 Prop. 7.2 with gap, SIP faces,
// nonlinear surface closures and a non-polynomial rho c_p.

#include <cmath>
#include <cstdio>
#include <memory>
#include <numbers>
#include <vector>

#include "heat/heat_test_util.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::heat;

namespace {

/// March n slabs of length dt with Newton on the exact station blocks.
void march(HeatStructure& hs, int n, real dt) {
  hs.set_dt(dt);
  std::vector<real> W(static_cast<std::size_t>(hs.size()));
  for (int i = 0; i < n; ++i) {
    hs.initial_guess(W);
    STDG_CHECK(testing::newton(hs, W) > 0);
    hs.accept(W);
  }
}

/// Solid cylinder R = 1, k = rho c_p = 1, Robin h = Bi to T_f = 300 (Carslaw & Jaeger):
/// T = 300 + sum_n C_n J_0(b_n r) exp(-b_n^2 t), b J_1(b) = Bi J_0(b),
/// C_n = 2 J_1(b_n) / (b_n (J_0(b_n)^2 + J_1(b_n)^2)) for the initial value 1.
struct Bessel {
  real Bi;
  std::vector<real> b, C;
  explicit Bessel(real bi) : Bi(bi) {
    auto f = [&](real x) { return x * std::cyl_bessel_j(1.0, x) - Bi * std::cyl_bessel_j(0.0, x); };
    real x0 = 1e-9, f0 = f(x0);
    for (real x = 0.01; b.size() < 60; x += 0.01) {
      const real fx = f(x);
      if ((fx > 0) != (f0 > 0)) {
        real lo = x0, hi = x;
        for (int i = 0; i < 200 && hi - lo > 4e-16 * hi; ++i) {
          const real m = 0.5 * (lo + hi);
          if ((f(m) > 0) == (f(lo) > 0)) lo = m; else hi = m;
        }
        const real r = 0.5 * (lo + hi), J0 = std::cyl_bessel_j(0.0, r), J1 = std::cyl_bessel_j(1.0, r);
        b.push_back(r);
        C.push_back(2 * J1 / (r * (J0 * J0 + J1 * J1)));
      }
      x0 = x;
      f0 = fx;
    }
  }
  [[nodiscard]] real T(real r, real t) const {
    real s = 0;
    for (std::size_t n = 0; n < b.size(); ++n) s += C[n] * std::cyl_bessel_j(0.0, b[n] * r) * std::exp(-b[n] * b[n] * t);
    return 300 + s;
  }
};

real bessel_error(const Bessel& ex, std::size_t N, std::size_t Nt, int slabs) {
  Geometry g;
  g.layers.push_back({materials::constant(1.0, 1.0), 1.0, 1, N});
  HeatStructure hs(RadialModel(g), 1, {.time_degree = Nt, .steady = false});
  hs.set_surface(Side::outer, std::make_shared<Robin>(ex.Bi, 300.0));
  const real t0 = 0.02, t1 = 0.2;
  hs.set_temperature_projected([&](std::size_t, real r) { return ex.T(r, t0); });
  hs.set_time(t0);
  march(hs, slabs, (t1 - t0) / slabs);
  real err = 0;
  for (int i = 0; i <= 40; ++i) {
    const real r = i / 40.0;
    err = std::max(err, std::abs(hs.temperature(0, r) - ex.T(r, t1)));
  }
  return err;
}

}  // namespace

// Space convergence at N_t = 8, 4 slabs (T5 §6 table); one axis element.
STDG_TEST(bessel_cylinder_space) {
  for (const real Bi : {1.0, 100.0}) {
    const Bessel ex(Bi);
    real prev = 1e300;
    for (std::size_t N : {3u, 5u, 7u, 9u, 11u}) {
      const real err = bessel_error(ex, N, 8, 4);
      std::printf("  Bi = %5.0f, N = %2zu: max |T - T_series| at t = 0.2: %.2e\n", Bi, N, err);
      if (N <= 9) STDG_CHECK(err < prev);
      prev = std::min(prev, err);
    }
    STDG_CHECK(prev <= 1e-12);
  }
}

// Slab-end order 2 N_t + 1 (T5 Prop. 6.2): N = 14, 2/4/8 slabs.
STDG_TEST(bessel_cylinder_time_order) {
  const Bessel ex(1.0);
  for (std::size_t Nt : {1u, 2u, 3u}) {
    const real e2 = bessel_error(ex, 14, Nt, 2), e4 = bessel_error(ex, 14, Nt, 4),
               e8 = bessel_error(ex, 14, Nt, 8);
    const real p1 = std::log2(e2 / e4), p2 = std::log2(e4 / e8);
    std::printf("  N_t = %zu: errors %.2e %.2e %.2e, observed orders %.2f %.2f (expected %zu)\n", Nt, e2,
                e4, e8, p1, p2, 2 * Nt + 1);
    if (e8 > 1e-12) STDG_CHECK(p2 >= static_cast<real>(2 * Nt + 1) - 0.5);
  }
}

namespace {

// Manufactured solution with k(T) = 2 + 2e-3 T, rho c_p(T) = 1 + 1e-3 T on a rod R = 1
// (axis element + r-form element, SIP face), Robin surface with h = 10 and the matching
// fluid temperature T_f(t) = T_s + k T_r / h:
//   T = 600 + A(t) cos(kappa r),  A = 100 (1 + sin(3 t)/2),  kappa = 1.2.
struct Mms {
  static constexpr real kappa = 1.2, h = 10;
  static real A(real t) { return 100 * (1 + 0.5 * std::sin(3 * t)); }
  static real dA(real t) { return 150 * std::cos(3 * t); }
  static real k(real T) { return 2 + 2e-3 * T; }
  static real c(real T) { return 1 + 1e-3 * T; }
  static real T(real r, real t) { return 600 + A(t) * std::cos(kappa * r); }
  static real source(real r, real t) {
    const real a = A(t), Tv = T(r, t);
    const real Tr = -a * kappa * std::sin(kappa * r), Trr = -a * kappa * kappa * std::cos(kappa * r);
    const real Tr_r = r > 0 ? Tr / r : -a * kappa * kappa;
    return c(Tv) * dA(t) * std::cos(kappa * r) - 2e-3 * Tr * Tr - k(Tv) * (Trr + Tr_r);
  }
  static real Tf(real t) {
    const real Tr = -A(t) * kappa * std::sin(kappa);
    return T(1.0, t) + k(T(1.0, t)) * Tr / h;
  }
};

real mms_error(std::size_t N, std::size_t Nt, int slabs) {
  const Material m("mms", 200, 1000, Mms::k, Mms::c);
  Geometry g;
  g.layers.push_back({m, 1.0, 2, N});
  HeatStructure hs(RadialModel(g), 1, {.time_degree = Nt, .steady = false});
  hs.set_surface(Side::outer, std::make_shared<Robin>([](real) { return Mms::h; }, Mms::Tf));
  hs.set_volumetric_source([](std::size_t, std::size_t, real r, real t) { return Mms::source(r, t); });
  hs.set_temperature([](std::size_t, real r) { return Mms::T(r, 0.0); });
  hs.set_time(0.0);
  march(hs, slabs, 1.0 / slabs);
  real err = 0;
  for (int i = 0; i <= 40; ++i) {
    const real r = i / 40.0;
    err = std::max(err, std::abs(hs.temperature(0, r) - Mms::T(r, 1.0)));
  }
  return err;
}

}  // namespace

STDG_TEST(manufactured_space_and_time) {
  real prev = 1e300;
  for (std::size_t N : {2u, 4u, 6u, 8u, 10u, 12u}) {
    const real err = mms_error(N, 8, 8);
    std::printf("  MMS space: N = %2zu (2 elements), N_t = 8, 8 slabs: max error %.2e K\n", N, err);
    if (err > 1e-10) STDG_CHECK(err < prev);
    prev = err;
  }
  STDG_CHECK(prev <= 1e-9);
  for (std::size_t Nt : {1u, 2u, 3u}) {
    const real e1 = mms_error(14, Nt, 8), e2 = mms_error(14, Nt, 16), e3 = mms_error(14, Nt, 32);
    const real p1 = std::log2(e1 / e2), p2 = std::log2(e2 / e3);
    std::printf("  MMS time: N_t = %zu: errors %.2e %.2e %.2e, observed orders %.2f %.2f\n", Nt, e1, e2, e3, p1, p2);
    if (e3 > 1e-10) STDG_CHECK(p2 >= static_cast<real>(Nt + 1) - 0.3);
  }
}

namespace {

/// Nonlinear surface closure q'' = h (1 + 0.002 T_s)(T_s - T_f) (T5 §9 check).
class NonlinearRobin final : public ClosureT<NonlinearRobin> {
public:
  [[nodiscard]] std::size_t num_inputs() const override { return 0; }
  template <class S>
  [[nodiscard]] WallFlux<S> flux(const S& Ts, std::span<const S>, real) const {
    WallFlux<S> f;
    f.to_liquid = (Ts * 0.002 + 1.0) * (Ts - 560.0) * 3e3;
    return f;
  }
};

HeatStructure fuel_rod(std::size_t Nt, std::size_t stations) {
  Geometry g;
  g.layers.push_back({materials::uo2(), 4.1e-3, 2, 6});
  g.layers.push_back({materials::zircaloy(), 4.75e-3, 1, 4});
  Gap gap;
  gap.width = 8e-5;
  gap.h_contact = 2000;
  gap.gas = materials::constant(0.3, 1.0);
  gap.emissivity_inner = 0.8;
  gap.emissivity_outer = 0.75;
  g.gaps.push_back(gap);
  HeatStructure hs(RadialModel(g), stations, {.time_degree = Nt, .steady = false});
  hs.set_surface(Side::outer, std::make_shared<NonlinearRobin>());
  hs.set_power({{0, 0.97, [](real r) { return std::cosh(200 * r); }}, {1, 0.03}},
               [](std::size_t s, real t) { return 2e4 * (1 + 0.1 * static_cast<real>(s)) * (1 + 0.5 * std::sin(10 * t)); });
  hs.set_temperature([](std::size_t, real r) { return 900 - 3e7 * r * r; });
  return hs;
}

}  // namespace

// T5 Prop. 7.2: E^{n+1} - E^n + (dt/2) int (sum_s r_s q''_s - int f)_interp dtau equals
// the weighted residual sum_a w_a R[a] (rows 0 of all elements), at any state, to rounding.
STDG_TEST(enthalpy_balance_identity) {
  for (std::size_t Nt : {1u, 2u, 3u}) {
    HeatStructure hs = fuel_rod(Nt, 2);
    hs.set_dt(0.3);
    hs.set_time(0.1);
    const std::size_t nb = hs.block_size(), nw = hs.wall_dofs(), n1 = hs.time_levels();
    std::vector<real> W(static_cast<std::size_t>(hs.size()));
    hs.initial_guess(W);
    for (std::size_t k = 0; k < W.size(); ++k) W[k] *= 1 + 1e-3 * std::sin(static_cast<real>(k));  // not converged
    testing::OneComponent oc(W.size());
    hs.set_component_index(0);
    for (int pass = 0; pass < 2; ++pass) {
      std::vector<real> R(W.size());
      hs.residual(oc.of(W), 0, R);
      const auto& to = hs.time_ops();
      real worst = 0;
      for (std::size_t s = 0; s < hs.stations(); ++s) {
        real lhs = 0, scale = 0;
        for (std::size_t a = 0; a < n1; ++a)
          for (const Element& e : hs.model().elements()) {
            lhs += to.weights[a] * R[s * nb + a * nw + e.offset];
            scale = std::max(scale, std::abs(R[s * nb + a * nw + e.offset]));
          }
        std::vector<real> Hend(nw);
        hs.end_state(W, s, Hend);
        const real dE = hs.model().energy(Hend) - hs.energy(s);
        std::vector<WallFlux<real>> f(n1);
        std::array<std::vector<real>, 2> y;
        hs.surface_eval<real>(s, std::span<const real>(W).subspan(s * nb, nb), y, Side::outer, f);
        real flow = 0;
        for (std::size_t q = 0; q < n1; ++q) {
          real wq = 0;
          for (std::size_t a = 0; a < n1; ++a) wq += to.weights[a] * to.Vinv[a * n1 + q];
          std::vector<real> load;
          hs.load_vector(s, hs.node_time(q), load);
          real src = 0;
          for (const Element& e : hs.model().elements()) src += load[e.offset];
          flow += wq * (hs.model().r_outer() * f[q].total() - src);
        }
        const real rhs = dE + 0.5 * hs.dt() * flow;
        const real ref = std::abs(hs.energy(s));
        worst = std::max(worst, std::abs(lhs - rhs) / ref);
        (void)scale;
      }
      std::printf("  N_t = %zu, %s: max |sum_a w_a R_a[0] - (dE + dt/2 int flow)| / E = %.1e\n", Nt,
                  pass == 0 ? "perturbed state" : "converged slab ", worst);
      STDG_CHECK(worst <= 1e-14);
      hs.initial_guess(W);
      STDG_CHECK(testing::newton(hs, W) > 0);
    }
  }
}

// Deposited power: the discrete normalisation of the radial shape makes the source integral
// equal to sum_l fraction_l P exactly (T5 §8).
STDG_TEST(power_normalisation) {
  HeatStructure hs = fuel_rod(2, 3);
  for (std::size_t s = 0; s < 3; ++s) {
    std::vector<real> load;
    hs.load_vector(s, 0.7, load);
    real src = 0;
    for (const Element& e : hs.model().elements()) src += load[e.offset];
    const real P = 2e4 * (1 + 0.1 * static_cast<real>(s)) * (1 + 0.5 * std::sin(7.0));
    STDG_CHECK_CLOSE(2 * std::numbers::pi * src, P, 8 * std::numeric_limits<real>::epsilon() * P);
  }
}

int main() { return stdg::test::run_all(); }
