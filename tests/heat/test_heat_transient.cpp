// Transient radial conduction (WP-HS, issue #96; T5 §6, §7, §10 (ii), (v); D32 §8, review
// B2): Bessel-series cylinder (space and time convergence), the eigenfunction manufactured
// solution with time-dependent data (order 2 N_t + 1, two-sided), a nonlinear autonomous case
// against a fine reference (order 2 N_t + 1, two-sided), the stiff-reduction case with
// temperature-dependent properties and a time-dependent source, the discrete enthalpy balance
// of T5 Prop. 7.2 at the padded time nodes, non-finite enthalpy (D19) and element_at.

#include <cmath>
#include <cstdio>
#include <limits>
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
  HeatStructure hs(RadialModel(g), testing::straight_stations(2), {.time_degree = Nt, .steady = false});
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

/// Eigenfunction manufactured solution (review B2): rod R = 1, k = 2, rho c_p = 1, Robin
/// h = 10 to T_f = 600, T = 600 + A(t) J_0(beta r) with beta J_1(beta) = (h/k) J_0(beta) (first
/// root), so the boundary condition holds for every A(t); source f = (A' + k beta^2 A) J_0(beta r)
/// with A = 100 (1 + sin(3 t)/2). The spatial operator applied to the solution has the single
/// eigenvalue k beta^2 (no stiff modes are forced), so the slab-end error is of order 2 N_t + 1
/// (T5 Prop. 6.2) once the time-dependent source is integrated at the padded nodes (D32 §8).
struct Eigen {
  static constexpr real k = 2, h = 10;
  real beta = 0;
  Eigen() {
    auto f = [](real x) { return x * std::cyl_bessel_j(1.0, x) - h / k * std::cyl_bessel_j(0.0, x); };
    real lo = 1e-6, hi = 2.404825557695773;
    for (int i = 0; i < 200 && hi - lo > 2e-16 * hi; ++i) {
      const real m = 0.5 * (lo + hi);
      if ((f(m) > 0) == (f(lo) > 0)) lo = m; else hi = m;
    }
    beta = 0.5 * (lo + hi);
  }
  static real A(real t) { return 100 * (1 + 0.5 * std::sin(3 * t)); }
  static real dA(real t) { return 150 * std::cos(3 * t); }
  [[nodiscard]] real T(real r, real t) const { return 600 + A(t) * std::cyl_bessel_j(0.0, beta * r); }
  [[nodiscard]] real source(real r, real t) const {
    return (dA(t) + k * beta * beta * A(t)) * std::cyl_bessel_j(0.0, beta * r);
  }
};

real eigen_error(const Eigen& ex, std::size_t N, std::size_t Nt, int slabs) {
  Geometry g;
  g.layers.push_back({materials::constant(Eigen::k, 1.0), 1.0, 2, N});
  HeatStructure hs(RadialModel(g), testing::straight_stations(2), {.time_degree = Nt, .steady = false});
  hs.set_surface(Side::outer, std::make_shared<Robin>(Eigen::h, 600.0));
  hs.set_volumetric_source([&](std::size_t, std::size_t, real r, real t) { return ex.source(r, t); });
  hs.set_temperature_projected([&](std::size_t, real r) { return ex.T(r, 0.0); });
  hs.set_time(0.0);
  march(hs, slabs, 1.0 / slabs);
  real err = 0;
  for (int i = 0; i <= 40; ++i) {
    const real r = i / 40.0;
    err = std::max(err, std::abs(hs.temperature(0, r) - ex.T(r, 1.0)));
  }
  return err;
}

/// Nonlinear autonomous case (review B2): k(T) = 2 + 2e-3 T, rho c_p(T) = 1 + 1e-3 T, rod R = 1
/// (axis + r-form element), constant Robin h = 10 to T_f = 500, no source, to t = 1, from
/// T(r, 0) = 756.25 - 156.25 r^2, which satisfies the Robin condition -k(T) T_r = h (T - T_f)
/// at r = 1 (T_s = 600 K); initial data that violate it excite the stiff modes and reduce the
/// slab-end order (measured: N_t = 3 drops to order 2 below 1e-6 K). The reference is the
/// same spatial discretisation with N_t = 7 (order 15) on 64 slabs, so the difference is the
/// time error alone.
HeatStructure autonomous(std::size_t Nt) {
  const Material m("nonlinear", 200, 1000, [](real T) { return 2 + 2e-3 * T; }, [](real T) { return 1 + 1e-3 * T; });
  Geometry g;
  g.layers.push_back({m, 1.0, 2, 14});
  HeatStructure hs(RadialModel(g), testing::straight_stations(2), {.time_degree = Nt, .steady = false});
  hs.set_surface(Side::outer, std::make_shared<Robin>(10.0, 500.0));
  hs.set_temperature_projected([](std::size_t, real r) { return 756.25 - 156.25 * r * r; });
  hs.set_time(0.0);
  return hs;
}

std::vector<real> autonomous_end(std::size_t Nt, int slabs) {
  HeatStructure hs = autonomous(Nt);
  march(hs, slabs, 1.0 / slabs);
  std::vector<real> T;
  for (int i = 0; i <= 40; ++i) T.push_back(hs.temperature(0, i / 40.0));
  return T;
}

/// Two-sided gate on the observed orders of successive halvings: every pair whose finer error
/// is above `floor` must have |p - (2 N_t + 1)| <= 0.5 (the last such pair at least must exist).
bool two_sided(const std::vector<real>& e, std::size_t Nt, real floor, const char* label) {
  const real p0 = static_cast<real>(2 * Nt + 1);
  bool ok = true;
  int gated = 0;
  std::printf("  %s, N_t = %zu: errors", label, Nt);
  for (const real x : e) std::printf(" %.2e", x);
  std::printf(", orders");
  for (std::size_t i = 0; i + 1 < e.size(); ++i) {
    const real p = std::log2(e[i] / e[i + 1]);
    std::printf(" %.2f", p);
    if (e[i + 1] > floor) {
      ++gated;
      ok = ok && std::abs(p - p0) <= 0.5;
    }
  }
  std::printf(" (expected %.0f, %d pairs gated)\n", p0, gated);
  return ok && gated >= 1;
}

}  // namespace

// Eigenfunction manufactured solution: slab-end order 2 N_t + 1, gated from both sides
// (N = 14, 2 elements, 4/8/16/32 slabs to t = 1).
STDG_TEST(eigenfunction_time_order) {
  const Eigen ex;
  std::printf("  beta = %.15f (beta J_1(beta) = 5 J_0(beta))\n", ex.beta);
  for (std::size_t Nt : {1u, 2u, 3u}) {
    std::vector<real> e;
    for (const int n : {4, 8, 16, 32}) e.push_back(eigen_error(ex, 14, Nt, n));
    STDG_CHECK(two_sided(e, Nt, 1e-10, "eigenfunction MMS"));
  }
}

// Nonlinear autonomous problem against the fine reference: slab-end order 2 N_t + 1, gated
// from both sides on pairs whose finer error exceeds 1e-9 K. The initial data satisfy the
// Robin condition but not its time derivative (second compatibility condition); below about
// 1e-9 K the N_t = 3 order drops (measured 5.3 between 16 and 32 slabs at 1.2e-10 K), which is
// reported and not gated.
STDG_TEST(nonlinear_autonomous_time_order) {
  const auto ref = autonomous_end(7, 64);
  for (std::size_t Nt : {1u, 2u, 3u}) {
    std::vector<real> e;
    for (const int n : {4, 8, 16, 32}) {
      const auto T = autonomous_end(Nt, n);
      real err = 0;
      for (std::size_t i = 0; i < T.size(); ++i) err = std::max(err, std::abs(T[i] - ref[i]));
      e.push_back(err);
    }
    STDG_CHECK(two_sided(e, Nt, 1e-9, "nonlinear autonomous"));
  }
}

namespace {

// Stiff-reduction case (kept from the first version of WP-HS, review B2): manufactured
// solution with k(T) = 2 + 2e-3 T, rho c_p(T) = 1 + 1e-3 T on a rod R = 1 (axis element +
// r-form element, SIP face), Robin surface with h = 10 and the matching fluid temperature
// T_f(t) = T_s + k T_r / h:
//   T = 600 + A(t) cos(kappa r),  A = 100 (1 + sin(3 t)/2),  kappa = 1.2.
// The forced solution is not an eigenfunction: the spatially resolved operator has modes
// with lambda dt >> 1, and the slab-end order of the forced response drops from 2 N_t + 1
// towards the stage order N_t + 1 (order reduction of collocation/DG time stepping on stiff
// forced problems). The orders are reported; the gate is the stage order N_t + 1.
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
  HeatStructure hs(RadialModel(g), testing::straight_stations(2), {.time_degree = Nt, .steady = false});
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

STDG_TEST(stiff_reduction_manufactured) {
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
    std::printf("  stiff-reduction MMS time: N_t = %zu: errors %.2e %.2e %.2e, observed orders %.2f %.2f "
                "(2 N_t + 1 = %zu, stage order %zu)\n",
                Nt, e1, e2, e3, p1, p2, 2 * Nt + 1, Nt + 1);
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
  HeatStructure hs(RadialModel(g), testing::straight_stations(stations), {.time_degree = Nt, .steady = false});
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
    const std::size_t nb = hs.block_size(), nw = hs.wall_dofs(), n1 = hs.time_levels(), nq = hs.time_nodes();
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
        // fluxes and sources at the padded nodes, integrated with the padded quadrature
        // weights qw[q] = sum_a w_a P[a][q] (D32 §8)
        std::vector<WallFlux<real>> f(nq);
        std::array<std::vector<real>, 2> y;
        hs.surface_eval<real>(s, std::span<const real>(W).subspan(s * nb, nb), y, Side::outer, f);
        real flow = 0;
        for (std::size_t q = 0; q < nq; ++q) {
          const real wq = to.qw[q];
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

// D19 (review N6): a non-finite enthalpy gives a non-finite residual (inadmissible state,
// recoverable for the solver), not an exception.
STDG_TEST(non_finite_enthalpy_is_inadmissible) {
  HeatStructure hs = fuel_rod(2, 2);
  hs.set_dt(0.1);
  hs.set_component_index(0);
  std::vector<real> W(static_cast<std::size_t>(hs.size()));
  hs.initial_guess(W);
  for (const real bad : {std::numeric_limits<real>::quiet_NaN(), std::numeric_limits<real>::infinity()}) {
    std::vector<real> Wb(W);
    Wb[3] = bad;
    testing::OneComponent oc(Wb.size());
    std::vector<real> R(Wb.size(), 0.0);
    bool threw = false;
    try {
      hs.residual(oc.of(Wb), 0, R);
    } catch (...) {
      threw = true;
    }
    bool finite = true;
    for (std::size_t k = 0; k < hs.block_size(); ++k) finite = finite && std::isfinite(R[k]);
    std::printf("  H = %g: exception %s, station 0 residual finite: %s\n", bad, threw ? "yes" : "no",
                finite ? "yes" : "no");
    STDG_CHECK(!threw && !finite);
    STDG_CHECK(std::isnan(materials::uo2().temperature_real(bad)));
  }
}

// element_at matches element ends to rounding (review N6): a radius computed differently
// from the mesh finds its element; gaps and outside radii give nullptr.
STDG_TEST(element_at_tolerance) {
  Geometry g;
  g.layers.push_back({materials::uo2(), 4.1e-3, 2, 6});
  g.layers.push_back({materials::zircaloy(), 4.75e-3, 1, 4});
  Gap gap;
  gap.width = 8e-5;
  g.gaps.push_back(gap);
  const RadialModel m(g);
  const real r_ci = 4.1e-3 + 8e-5;  // clad inner radius typed as a sum
  const Element* e = m.element_at(r_ci * (1 + std::numeric_limits<real>::epsilon()));
  const Element* e2 = m.element_at(r_ci * (1 - std::numeric_limits<real>::epsilon()));
  STDG_CHECK(e != nullptr && e2 != nullptr && e->layer == 1 && e2->layer == 1);
  STDG_CHECK(m.element_at(4.1e-3 + 4e-5) == nullptr);       // inside the gap
  STDG_CHECK(m.element_at(4.75e-3 * (1 + 1e-12)) == nullptr);  // outside
  STDG_CHECK(m.element_at(4.75e-3 * (1 + 1e-16)) != nullptr);
}

int main() { return stdg::test::run_all(); }
