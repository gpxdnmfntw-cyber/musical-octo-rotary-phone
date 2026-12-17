// Port thermodynamics for an EOS without closed forms (P1, issue #166; ADR 0068 §4):
// jct::GenericThermo over a forward EOS with a temperature and an entropy. The generic model does
// not know the closed forms; it is checked against them on the stiffened gas (water-like and
// ideal-gas parameters), whose forward EOS is given to it with its temperature and entropy:
//  * every map against the closed forms of jct::Thermo, values and exact first derivatives
//    (dual numbers), and the port kernel with each model;
//  * the counted loops: iteration counts reported, a map at its bound returns NaN and the port
//    is inadmissible (no exception), invalid inputs likewise;
//  * a KINSOL march of a network with the generic model reproduces the closed-form march;
//  * review of #178: a reference far from the states (B1, also with an inexact
//    internal_energy), a NaN of any map is inadmissible in the kernels and the network (B2),
//    set_slab_start keeps the counters of the model (B3).

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include "jct_cases.hpp"
#include "stdg/jct/critical_flow.hpp"
#include "stdg/jct/generic_thermo.hpp"
#include "stdg/jct/port.hpp"
#include "stdg/jct/solve.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace jct_test;
using jct::dual;

namespace {

/// The stiffened gas as a forward EOS with T = (e - q - p_inf/rho)/cv and
/// s = cv ln((p + p_inf)/rho^gamma) (consistent: T ds = de - p/rho^2 drho).
struct ThermalStiffened {
  euler::stiffened_gas g{};
  real cv = 416.0;
  [[nodiscard]] euler::eos_point pressure(real rho, real e) const noexcept { return g.pressure(rho, e); }
  [[nodiscard]] real internal_energy(real rho, real p) const noexcept { return g.internal_energy(rho, p); }
  [[nodiscard]] real temperature(real rho, real e) const noexcept { return (e - g.q - g.p_inf / rho) / cv; }
  [[nodiscard]] real entropy(real rho, real e) const noexcept {
    const real pi = (g.gamma - 1) * (rho * (e - g.q) - g.p_inf);
    return cv * std::log(pi / std::pow(rho, g.gamma));
  }
};
static_assert(jct::ThermalEos<ThermalStiffened>);
using Gen = jct::GenericThermo<ThermalStiffened>;
static_assert(jct::PortThermo<Gen>);
// The fast path of port_point (ADR 0088 §2.2) must not silently fall back to the plain maps.
static_assert(jct::StaticStateThermo<Gen, real> && jct::StaticStateThermo<Gen, dual<2>> &&
              jct::StaticStateThermo<Gen, dual<7>> && jct::StaticStateThermo<Gen, std::complex<real>>);

const ThermalStiffened water{{4.4, 6.0e8, -1.0e5}, 416.0};  // a nonzero reference energy q
const ThermalStiffened gas{{1.4, 0.0, 0.0}, 717.5};

/// The same EOS with an inexact inverse internal_energy(rho, p) (10 % high), as an EOS whose
/// inverse is only approximate: the starts of GenericThermo come from it, the accepted values
/// from the forward EOS alone.
struct RoughStiffened : ThermalStiffened {
  [[nodiscard]] real internal_energy(real rho, real p) const noexcept {
    const real e = g.internal_energy(rho, p);
    return e + 0.1 * std::abs(e);
  }
};
static_assert(jct::ThermalEos<RoughStiffened>);
using GenR = jct::GenericThermo<RoughStiffened>;

/// The same EOS with a deterministic relative noise of 1e-15 in p (a function of (rho, e) only): an
/// EOS whose evaluation is itself iterated to round-off. The residual of a local iteration on it
/// rarely reaches exact zero, so a loop that runs on `best > 0` ends in a failed line search.
struct NoisyStiffened : ThermalStiffened {
  mutable long calls = 0;  ///< forward points evaluated (diagnostics only; no map reads it)
  [[nodiscard]] euler::eos_point pressure(real rho, real e) const noexcept {
    ++calls;
    euler::eos_point P = g.pressure(rho, e);
    std::uint64_t a, b;
    std::memcpy(&a, &rho, sizeof a);
    std::memcpy(&b, &e, sizeof b);
    std::uint64_t h = a * 0x9E3779B97F4A7C15ull ^ (b + 0x7F4A7C15ull) * 0xC2B2AE3D27D4EB4Full;
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    P.p *= 1 + 1e-15 * (static_cast<real>(h >> 11) / static_cast<real>(1ull << 52) - 1.0);
    return P;
  }
};
static_assert(jct::ThermalEos<NoisyStiffened>);
using GenN = jct::GenericThermo<NoisyStiffened>;

/// Density of the stiffened gas at (p, T) with T = (e - q - p_inf/rho)/cv.
real rho_pT(const ThermalStiffened& w, real p, real T) {
  return (p + w.g.p_inf) / ((w.g.gamma - 1) * w.cv * T);
}

/// Relative difference with the scale of both values (and a floor: the round-off scale).
real rel(real a, real b, real floor = 0) {
  const real s = std::abs(a) + std::abs(b) + floor;
  return s > 0 ? std::abs(a - b) / s : 0.0;
}

}  // namespace

STDG_TEST(maps_and_derivatives_match_closed_forms) {
  // Round-off level of the generic maps: an accepted inverse is at gamma_n (n the EOS count)
  // times the magnitude of its row; derivatives are lifted at that point. Allow the node count.
  const real tol = solver::rounding_bound(Gen::node_operation_count);
  struct S {
    const char* what;
    ThermalStiffened eos;
    real rho, p, u;
  };
  const S cases[] = {{"water 15.5 MPa", water, 740.0, 15.5e6, 3.0},
                     {"water 0.1 MPa", water, 990.0, 1.0e5, 0.5},
                     {"water p < 0 (D19)", water, 1000.0, -2.0e6, 0.5},
                     {"gas", gas, 1.2, 1.0e5, 80.0}};
  real worst_v = 0, worst_d = 0;  // worst_d in units of the conditioned bound below
  for (const auto& c : cases) {
    // A stiffened-gas state loses (|p| + gamma p_inf)/|p| digits in p (D19, T3): a partial that
    // is a difference of terms of the size (p + gamma p_inf)/rho is accurate to gamma_n times that.
    const real cond = (std::abs(c.p) + c.eos.g.gamma * c.eos.g.p_inf) / std::abs(c.p);
    const real tol_d = tol * cond;
    const jct::Thermo cf = jct::thermo_of(c.eos.g);
    const Gen gt(c.eos, c.rho * 1.01, c.p * 1.02 + (c.p < 0 ? 0 : 1e3));
    using D = dual<3>;
    const D rho = D::variable(c.rho, 0), p = D::variable(c.p, 1);
    const real h0 = cf.enthalpy(c.rho, c.p), H0 = h0 + 0.5 * c.u * c.u;
    const D h = D::variable(h0, 1), H = D::variable(H0, 2);
    // Pressures are compared on the round-off scale of a stiffened-gas pressure, p + p_inf. A
    // partial d_i is compared as d_i x_i (x_i the size of input i) on the scale of the value: a
    // partial that vanishes analytically is a difference of terms of that size.
    auto cmp = [&](const char* name, const D& a, const D& b, std::array<real, 3> xs, bool pressure = false) {
      const real floor = pressure ? c.eos.g.p_inf : 0.0;
      const real ev = rel(a.v, b.v, floor);
      real ed = 0;
      for (std::size_t i = 0; i < 3; ++i)
        ed = std::max(ed, std::abs(a.d[i] - b.d[i]) * xs[i] / (std::abs(a.v) + std::abs(b.v) + floor));
      worst_v = std::max(worst_v, ev);
      worst_d = std::max(worst_d, ed / tol_d);
      if (ev > tol || ed > tol_d) std::printf("    %s %s: value %.2e, derivative %.2e\n", c.what, name, ev, ed);
    };
    const real ap = std::abs(c.p) + c.eos.g.p_inf;
    const D rhoE = cf.rho_e(rho, p);
    cmp("pressure", gt.pressure(rho, rhoE), cf.pressure(rho, rhoE), {c.rho, ap, 0}, true);
    cmp("rho_e", gt.rho_e(rho, p), cf.rho_e(rho, p), {c.rho, ap, 0});
    cmp("enthalpy", gt.enthalpy(rho, p), cf.enthalpy(rho, p), {c.rho, ap, 0});
    cmp("density_ph", gt.density_ph(D::variable(c.p, 0), h), cf.density_ph(D::variable(c.p, 0), h), {ap, std::abs(h0), 0});
    cmp("sound_speed2", gt.sound_speed2(rho, p), cf.sound_speed2(rho, p), {c.rho, ap, 0});
    // The isentrope labels differ (s against k); rho on the isentrope through (rho, p) does not.
    const D p2 = D::variable(c.p * 0.97 + (c.p < 0 ? -1e5 : 0), 2);
    cmp("density on isentrope", gt.density_pk(p2, gt.isentrope(rho, p)), cf.density_pk(p2, cf.isentrope(rho, p)),
        {c.rho, ap, ap});
    cmp("stagnation_pressure", gt.stagnation_pressure(D::variable(c.p, 0), h, H),
        cf.stagnation_pressure(D::variable(c.p, 0), h, H), {ap, std::abs(h0), std::abs(H0)}, true);
    std::printf("  %s: stats calls %llu, iterations max %d mean %.2f, failures %llu\n", c.what,
                static_cast<unsigned long long>(gt.stats().calls), gt.stats().max_iterations, gt.stats().mean(),
                static_cast<unsigned long long>(gt.stats().failures));
    STDG_CHECK(gt.stats().failures == 0);
    STDG_CHECK(gt.stats().max_iterations <= gt.limits().newton);
  }
  std::printf("  generic vs closed forms: values %.2e (gamma_n %.2e); derivatives %.2e of gamma_n cond\n", worst_v,
              tol, worst_d);
  STDG_CHECK(worst_v <= tol);
  // Derivatives come from the identities at the accepted point.
  STDG_CHECK(worst_d <= 1);
}

STDG_TEST(port_kernel_with_both_models) {
  const jct::Thermo cf = jct::thermo_of(water.g);
  const Gen gt(water, 745.0, 15.5e6);
  const real tol = solver::rounding_bound(Gen::node_operation_count);
  using D = dual<7>;
  real worst_v = 0, worst_d = 0;
  for (const real us : {2.5, -2.5}) {  // node -> pipe and pipe -> node
    for (const bool open : {false, true}) {
      jct::PortData pd;
      pd.area = 0.03;
      pd.outward_sign = 1;
      pd.loss = {0.4, 0.7, 0.0, 0.0};
      pd.dphi = 3.0;
      const real rhoJ = 742.0, pJ = 15.51e6;
      const auto qv = euler::to_conservative(water.g, 741.0, 2.4, 15.49e6, pd.area);
      auto run = [&](const auto& th) {
        const D r = D::variable(rhoJ, 0), E = D::variable(cf.rho_e(rhoJ, pJ), 1);
        jct::NodeSide<D> J{};
        J.rho = r;
        J.p = th.pressure(r, E);
        J.h = th.enthalpy(r, J.p);
        const std::array<D, 3> q{D::variable(qv[0], 4), D::variable(qv[1], 5), D::variable(qv[2], 6)};
        return jct::port_point<D>(th, pd, J, D::variable(us, 2), D::variable(15.5e6, 3), q, 0.0, open);
      };
      const auto a = run(gt), b = run(cf);
      STDG_CHECK(a.valid && b.valid);
      // Partials as d_i x_i on the scale of the value (x_i the size of input i), as in the test
      // of the maps; inputs (rho_J, rho_J e_J, u*, p* + p_inf, q).
      const std::array<real, 7> xs{rhoJ, std::abs(cf.rho_e(rhoJ, pJ)), std::abs(us), 15.5e6 + water.g.p_inf,
                                   std::abs(qv[0]), std::abs(qv[1]), std::abs(qv[2])};
      auto cmp = [&](const D& x, const D& y, real scale) {
        worst_v = std::max(worst_v, std::abs(x.v - y.v) / scale);
        for (std::size_t i = 0; i < 7; ++i) worst_d = std::max(worst_d, std::abs(x.d[i] - y.d[i]) * xs[i] / scale);
      };
      const real pscale = 15.5e6 + water.g.p_inf;  // round-off scale of a stiffened-gas pressure
      cmp(a.C, b.C, pscale);
      cmp(a.M, b.M, pscale);
      // Flux scales: the mass flux, the momentum flux with p + p_inf, the energy flux.
      const std::array<real, 3> fs{std::abs(b.flux[0].v), std::abs(b.flux[1].v) + pd.area * water.g.p_inf,
                                   std::abs(b.flux[2].v)};
      for (std::size_t c = 0; c < 3; ++c) cmp(a.flux[c], b.flux[c], fs[c]);
    }
  }
  std::printf("  port rows and flux, generic vs closed forms: values %.2e, derivatives %.2e\n", worst_v, worst_d);
  // (|p| + gamma p_inf)/|p| digits are lost in a stiffened-gas pressure (D19, T3).
  const real cond = (15.5e6 + water.g.gamma * water.g.p_inf) / 15.5e6;
  STDG_CHECK(worst_v <= tol);
  STDG_CHECK(worst_d <= tol * cond);
}

STDG_TEST(counted_bound_and_invalid_inputs_return_nan) {
  // One Newton step without halving from the start of an inexact internal_energy: the map cannot
  // reach its round-off level, returns NaN and counts a failure; the port is inadmissible (no
  // exception).
  jct::InverseLimits lim;
  lim.newton = 1;
  lim.halvings = 0;
  const GenR gt(RoughStiffened{gas}, 0.2, 1.0e4, lim);
  const real rho = gt.density_pk(1.0e5, gt.isentrope(1.2, 1.0e5));
  std::printf("  density on an isentrope with one Newton step from an inexact start: %g (failures %llu)\n", rho,
              static_cast<unsigned long long>(gt.stats().failures));
  STDG_CHECK(std::isnan(rho));
  STDG_CHECK(gt.stats().failures >= 1);
  jct::PortData pd;
  pd.area = 0.01;
  const jct::NodeSide<real> J{1.0e5, 1.4 / 0.4 * 1.0e5 / 1.2, 1.2};
  const auto q = euler::to_conservative(gas.g, 1.1, 10.0, 0.9e5, pd.area);
  const auto r = jct::port_point<real>(gt, pd, J, -10.0, 0.95e5, {q[0], q[1], q[2]});
  STDG_CHECK(!r.valid);
  // Default limits: the same evaluations succeed; invalid inputs give NaN.
  const GenR ok(RoughStiffened{gas}, 0.2, 1.0e4);
  STDG_CHECK(rel(ok.density_pk(1.0e5, ok.isentrope(1.2, 1.0e5)), 1.2) <= solver::rounding_bound(Gen::node_operation_count));
  STDG_CHECK(std::isnan(ok.pressure(-1.0, 1.0e5)));
  STDG_CHECK(std::isnan(ok.rho_e(1.2, std::numeric_limits<real>::infinity())));
  STDG_CHECK(std::isnan(ok.sound_speed2(1.2, -2.0e5)));  // ideal gas: p < 0 is outside the EOS (e < 0)
  const auto r2 = jct::port_point<real>(ok, pd, J, -10.0, 0.95e5, {q[0], q[1], q[2]});
  STDG_CHECK(r2.valid);
}

namespace {

const char* pipe_net = R"(stdg-net 1
gravity 0 0 -9.80665
pipe A
  point 0 0 0
  point 4 0 1
  area const 0.03
  degree 2
  elements 3
endpipe
pipe B
  point 4 0 1
  point 8 0 1
  area const 0.02
  degree 2
  elements 3
endpipe
reservoir R A:start p=15.6e6 T=560
volume J V=0.01 z=1 A:end k_out=0.5 B:start
outflow O B:end p=15.5e6 T=560
)";

real rho_of_T(real p, real T) { return (p + water.g.p_inf) / ((water.g.gamma - 1) * water.cv * T); }

template <class Net>
std::vector<real> march(Net& nt, int slabs, real dt, long& newton) {
  const ThermalStiffened& w = water;
  nt.set_initial(
      [&](std::size_t, real, const dg::svec<2>& a) {
        return euler::to_conservative(w.g, 745.0, 0.0, 15.55e6 - 745.0 * a[1], a[0]);
      },
      [&](std::size_t j) { return std::array<real, 2>{745.0, 15.55e6 - 745.0 * nt.node(j).phi}; });
  solver::Context ctx;
  jct::NetworkStepper<Net> st(ctx, nt);
  std::vector<real> U;
  newton = 0;
  for (int k = 0; k < slabs; ++k) {
    const auto r = st.step(dt, U);
    STDG_CHECK(r.converged());
    if (!r.converged()) return {};
    newton += r.stats.nonlinear_iterations;
  }
  return U;
}

}  // namespace

STDG_TEST(network_march_with_generic_thermo) {
  constexpr std::size_t N = 2;
  using Law = dg::EulerLaw<ThermalStiffened>;
  using NetC = jct::EulerNetwork<ThermalStiffened, N, Law, jct::Thermo>;
  using NetG = jct::EulerNetwork<ThermalStiffened, N, Law, Gen>;
  const auto nw = build(pipe_net);
  jct::NetworkOptions opt;
  opt.density_from_temperature = rho_of_T;
  NetC nc(nw, water, jct::thermo_of(water.g), {}, opt);
  NetG ng(nw, water, Gen(water, 745.0, 15.55e6), {}, opt);
  long nnc = 0, nng = 0;
  const int slabs = 10;
  const auto Uc = march(nc, slabs, 2e-3, nnc);
  ng.thermo().reset_stats();
  const auto Ug = march(ng, slabs, 2e-3, nng);
  STDG_CHECK(!Uc.empty() && Uc.size() == Ug.size());
  if (Uc.empty() || Ug.size() != Uc.size()) return;
  std::vector<real> M(nc.size());
  nc.magnitude(M);
  real d = 0;
  for (std::size_t i = 0; i < Uc.size(); ++i) d = std::max(d, std::abs(Uc[i] - Ug[i]) / M[i]);
  const auto& st = ng.thermo().stats();
  std::printf("  %d slabs of 2 ms from rest: Newton %ld (closed forms) and %ld (generic); max |U_c - U_g| / U %.2e\n",
              slabs, nnc, nng, d);
  std::printf("  generic inverse maps: %llu iterated calls, mean %.2f, max %d iterations (limit %d), %llu failures\n",
              static_cast<unsigned long long>(st.calls), st.mean(), st.max_iterations, ng.thermo().limits().newton,
              static_cast<unsigned long long>(st.failures));
  // Both marches solve the same equations with KINSOL's default tolerance on the D17-scaled
  // residual (u^(1/3)): their states agree to that tolerance in units of the magnitudes U.
  STDG_CHECK(d <= solver::kinsol_default_fnormtol());
  STDG_CHECK(st.failures == 0);
  // The flow accelerates from the reservoir towards the outflow.
  const auto q = ng.pipe(1).value(1, 0.0);
  STDG_CHECK(q[1] > 0);
}

// Review of #178, B1: the start of every map depends on its own arguments, not on the reference
// state. References at 300 K and at 620 K (15.5 MPa); states from 300 to 620 K at 15.5 MPa and
// at 0.1 MPa, both directions; the EOS with its exact inverse internal_energy and with an inexact
// one. Every map is accepted and equals the closed form to the round-off level.
STDG_TEST(far_reference_states_are_admissible) {
  const jct::Thermo cf = jct::thermo_of(water.g);
  const real tol = solver::rounding_bound(Gen::node_operation_count);
  real worst = 0;
  auto run = [&](const auto& gt, const char* what) {
    for (const real p : {15.5e6, 1.0e5})
      for (real T = 300; T <= 620; T += 40) {
        const real rho = rho_pT(water, p, T), u = 3.0;
        const real cond = (std::abs(p) + water.g.gamma * water.g.p_inf) / std::abs(p);
        const real h = cf.enthalpy(rho, p), H = h + 0.5 * u * u, p2 = 0.97 * p;
        const std::array<std::array<real, 3>, 5> v{{
            {gt.enthalpy(rho, p), cf.enthalpy(rho, p), 0.0},
            {gt.sound_speed2(rho, p), cf.sound_speed2(rho, p), 0.0},
            {gt.density_ph(p, h), rho, 0.0},
            {gt.density_pk(p2, gt.isentrope(rho, p)), cf.density_pk(p2, cf.isentrope(rho, p)), 0.0},
            {gt.stagnation_pressure(p, h, H), cf.stagnation_pressure(p, h, H), water.g.p_inf},
        }};
        for (const auto& x : v) {
          const real e = rel(x[0], x[1], x[2]) / (tol * cond);
          if (!(e <= 1)) std::printf("    %s p %.3g T %.0f: %.17g vs %.17g\n", what, p, T, x[0], x[1]);
          worst = std::max(worst, std::isfinite(e) ? e : std::numeric_limits<real>::infinity());
        }
      }
    std::printf("  %s: %llu iterated calls, mean %.2f, max %d iterations, %llu failures\n", what,
                static_cast<unsigned long long>(gt.stats().calls), gt.stats().mean(), gt.stats().max_iterations,
                static_cast<unsigned long long>(gt.stats().failures));
    STDG_CHECK(gt.stats().failures == 0);
  };
  for (const real Tref : {300.0, 620.0}) {
    const real rr = rho_pT(water, 15.5e6, Tref);
    run(Gen(water, rr, 15.5e6), Tref < 400 ? "reference 300 K, exact inverse" : "reference 620 K, exact inverse");
    run(GenR(RoughStiffened{water}, rr, 15.5e6),
        Tref < 400 ? "reference 300 K, inexact inverse" : "reference 620 K, inexact inverse");
  }
  std::printf("  300 to 620 K at 15.5 and 0.1 MPa: max difference to the closed forms %.2e of gamma_n cond\n", worst);
  STDG_CHECK(worst <= 1);
}

namespace {

/// jct::Thermo with injected failures (NaN) of chosen maps, for the D19 paths (review of #178,
/// B2): `enthalpy_above` NaN enthalpy for rho above it; `sound_nan_call` NaN sound speed at that
/// call (0-based) of the real or one scalar type; `sound_nan_dual7`/`_dual3` NaN sound speed for
/// those scalar types.
struct FaultyThermo {
  jct::Thermo th{1.4, 0.0, 0.0};
  real enthalpy_above = std::numeric_limits<real>::infinity();
  int sound_nan_call = -1;
  bool sound_nan_dual7 = false, sound_nan_dual3 = false;
  mutable int sound_calls = 0;
  template <class T>
  static T nan() {
    return T(std::numeric_limits<real>::quiet_NaN());
  }
  template <class T>
  T pressure(const T& r, const T& re) const { return th.pressure(r, re); }
  template <class T>
  T rho_e(const T& r, const T& p) const { return th.rho_e(r, p); }
  template <class T>
  T enthalpy(const T& r, const T& p) const {
    return jct::val(r) > enthalpy_above ? nan<T>() : th.enthalpy(r, p);
  }
  template <class T>
  T density_ph(const T& p, const T& h) const { return th.density_ph(p, h); }
  template <class T>
  T isentrope(const T& r, const T& p) const { return th.isentrope(r, p); }
  template <class T>
  T density_pk(const T& p, const T& k) const { return th.density_pk(p, k); }
  template <class T>
  T sound_speed2(const T& r, const T& p) const {
    if (sound_calls++ == sound_nan_call) return nan<T>();
    if constexpr (std::is_same_v<T, dual<7>>)
      if (sound_nan_dual7) return nan<T>();
    if constexpr (std::is_same_v<T, dual<3>>)
      if (sound_nan_dual3) return nan<T>();
    return th.sound_speed2(r, p);
  }
  template <class T>
  T stagnation_pressure(const T& p, const T& h, const T& H) const { return th.stagnation_pressure(p, h, H); }
  template <class T>
  bool admissible(const T& r, const T& p) const { return th.admissible(r, p); }
  template <class T>
  bool pressure_admissible(const T& p) const { return th.pressure_admissible(p); }
  template <class T>
  bool enthalpy_admissible(const T& h) const { return th.enthalpy_admissible(h); }
};
static_assert(jct::PortThermo<FaultyThermo>);

}  // namespace

// B2, kernels: a NaN of a map makes the critical-flow row (node enthalpy, reservoir enthalpy,
// sound speed of the orifice term) and the open-end row (B) (sound speed at the star state, the
// min of the row) inadmissible; min/max/mid propagate NaN.
STDG_TEST(nan_from_a_map_is_inadmissible_in_the_kernels) {
  const real qn = std::numeric_limits<real>::quiet_NaN();
  STDG_CHECK(std::isnan(jct::min_t(1.0, qn)) && std::isnan(jct::min_t(qn, 1.0)));
  STDG_CHECK(std::isnan(jct::max_t(1.0, qn)) && std::isnan(jct::max_t(qn, 1.0)));
  STDG_CHECK(std::isnan(jct::mid_t(1.0, qn, 0.0)) && std::isnan(jct::mid_t(qn, 1.0, 0.0)));
  const FaultyThermo ok{};
  const auto gc = jct::ChebyshevSurface::interpolate([](real p0, real) { return 1e-3 * p0; }, 5e4, 2e5, 2e5, 5e5, 4, 4);
  const jct::CriticalFlowData d{0.01, 0.8, &gc};
  const real rhoJ = 1.2, pJ = 1.0e5, hJ = ok.enthalpy(rhoJ, pJ);
  const jct::NodeSide<real> J{pJ, hJ, rhoJ}, R{0.5e5, ok.enthalpy(0.7, 0.5e5), 0.7};
  STDG_CHECK(jct::critical_flow_point<real>(ok, d, J, R, 5.0).valid);
  STDG_CHECK(jct::critical_flow_point<real>(ok, d, J, R, -5.0).valid);
  int rejected = 0;
  for (const real g : {5.0, -5.0}) {
    rejected += !jct::critical_flow_point<real>(ok, d, {pJ, qn, rhoJ}, R, g).valid;                // node h
    rejected += !jct::critical_flow_point<real>(ok, d, J, {R.p, qn, R.rho}, g).valid;             // reservoir h
    FaultyThermo fs{};
    fs.sound_nan_call = 0;
    rejected += !jct::critical_flow_point<real>(fs, d, J, R, g).valid;  // orifice term (mid)
  }
  // Open end, flow out of the pipe (u* <= 0): row (B) = min(p* - p_R, rho c (c + u*)), with the
  // sound speed at the star state failing (the second sound-speed call of port_point).
  jct::PortData pd;
  pd.area = 0.01;
  const auto q = euler::to_conservative(gas.g, 1.1, -10.0, 0.95e5, pd.area);
  const jct::NodeSide<real> Rs{0.9e5, ok.enthalpy(1.05, 0.9e5), 1.05};
  const auto good = jct::port_point<real>(ok, pd, Rs, -10.0, 0.95e5, {q[0], q[1], q[2]}, 0.0, true);
  FaultyThermo fs{};
  fs.sound_nan_call = 1;
  const auto bad = jct::port_point<real>(fs, pd, Rs, -10.0, 0.95e5, {q[0], q[1], q[2]}, 0.0, true);
  STDG_CHECK(fs.sound_calls == 2);
  std::printf("  critical-flow row: %d of 6 NaN paths inadmissible; open-end row (B): valid %d, with NaN c %d\n",
              rejected, good.valid, bad.valid);
  STDG_CHECK(rejected == 6);
  STDG_CHECK(good.valid && !bad.valid);
}

namespace {

const char* cf_net = R"(stdg-net 1
pipe A
  point 0 0 0
  point 1 0 0
  area const 0.1
  degree 2
  elements 2
endpipe
reservoir R A:start p=1.02e5 T=300
volume V V=0.2 A:end
)";

}  // namespace

// B2, network: a NaN of a map is an InadmissibleState of the residual on each path: the node
// enthalpy of a volume whose only port flows in (no port reads h_J) with a critical-flow
// junction, the open-end row with a failing sound speed, the critical-flow row with a failing
// sound speed. The same state without the fault is admissible.
STDG_TEST(nan_from_a_map_is_inadmissible_in_the_network) {
  constexpr std::size_t N = 2;
  using Law = dg::EulerLaw<euler::ideal_gas>;
  using NetF = jct::EulerNetwork<euler::ideal_gas, N, Law, FaultyThermo>;
  const auto nw = build(cf_net);
  auto run = [&](FaultyThermo th, real u) {
    jct::NetworkOptions opt;
    opt.density_from_temperature = [](real p, real T) { return p / (287.0 * T); };
    auto gc = std::make_shared<jct::ChebyshevSurface>(
        jct::ChebyshevSurface::interpolate([](real p0, real) { return 1e-3 * p0; }, 5e4, 2e5, 2e5, 5e5, 4, 4));
    opt.critical_flow.push_back({"V", 0.01, 0.7, gc, [](real) { return 0.5e5; }, [](real) { return 1.0; }});
    NetF nt(nw, euler::ideal_gas{1.4}, th, {}, opt);
    nt.set_initial([&](std::size_t, real, const dg::svec<2>& a) {
      return euler::to_conservative(euler::ideal_gas{1.4}, 1.2, u, 1.0e5, a[0]);
    }, [](std::size_t) { return std::array<real, 2>{1.5, 1.0e5}; });
    nt.set_dt(1e-3);
    std::vector<real> X(nt.size()), R(nt.size());
    nt.initial_guess(X);
    try {
      nt.residual(X, R);
    } catch (const dg::InadmissibleState&) {
      return 1;
    }
    for (const real r : R)
      if (!std::isfinite(r)) return 2;  // a NaN reached the residual
    return 0;
  };
  FaultyThermo h{};
  h.enthalpy_above = 1.4;  // the node (1.5) only
  FaultyThermo c7{};
  c7.sound_nan_dual7 = true;
  FaultyThermo c3{};
  c3.sound_nan_dual3 = true;
  const int none_in = run(FaultyThermo{}, 5.0), none_out = run(FaultyThermo{}, -5.0);
  const int node_h = run(h, 5.0), open_end = run(c7, -5.0), cfj = run(c3, 5.0);
  std::printf("  no fault %d %d; node enthalpy %d, open-end sound speed %d, critical-flow sound speed %d "
              "(1 = InadmissibleState)\n", none_in, none_out, node_h, open_end, cfj);
  STDG_CHECK(none_in == 0 && none_out == 0);
  STDG_CHECK(node_h == 1 && open_end == 1 && cfj == 1);
}

// B3 (ADR 0083 §1): set_slab_start leaves the counters of GenericThermo unchanged (accept, which
// evaluates the same nodes, advances them).
STDG_TEST(set_slab_start_keeps_generic_thermo_statistics) {
  constexpr std::size_t N = 2;
  using Law = dg::EulerLaw<ThermalStiffened>;
  using NetG = jct::EulerNetwork<ThermalStiffened, N, Law, GenR>;
  const auto nw = build(pipe_net);
  jct::NetworkOptions opt;
  opt.density_from_temperature = rho_of_T;
  // The inexact inverse makes every map iterate, so the node evaluation moves the counters.
  NetG ng(nw, RoughStiffened{water}, GenR(RoughStiffened{water}, 745.0, 15.55e6), {}, opt);
  long newton = 0;
  const auto U = march(ng, 2, 2e-3, newton);
  STDG_CHECK(!U.empty());
  if (U.empty()) return;
  const auto s0 = ng.thermo().stats();
  const auto star0 = ng.star_statistics();
  const real t0 = ng.time();
  ng.set_slab_start(U);
  const auto s1 = ng.thermo().stats();
  STDG_CHECK(s1.calls == s0.calls && s1.iterations == s0.iterations && s1.max_iterations == s0.max_iterations &&
             s1.failures == s0.failures);
  STDG_CHECK(ng.star_statistics().solves == star0.solves && ng.time() == t0);
  ng.accept(U);
  const auto s2 = ng.thermo().stats();
  std::printf("  GenericThermo calls: %llu before and after set_slab_start, %llu after accept\n",
              static_cast<unsigned long long>(s1.calls), static_cast<unsigned long long>(s2.calls));
  STDG_CHECK(s2.calls > s0.calls);
}

// J1 (#186, ADR 0088 §2.1): every local iteration stops at the first iterate that passes its own
// round-off test. With an EOS whose pressure carries noise of 1e-15 the residual of a loop never
// settles at exact zero; the loops used to run on until a failed line search of up to 64 / 30
// halvings. Counters: no port kernel evaluation after an accepted iterate (after_accept), and
// evaluations = accepted steps + rejected trials + one start per solve; a map whose start is
// accepted takes no step and one forward point.
STDG_TEST(local_iterations_stop_at_first_accepted_iterate) {
  constexpr std::size_t N = 2;
  using Law = dg::EulerLaw<ThermalStiffened>;
  using NetN = jct::EulerNetwork<ThermalStiffened, N, Law, GenN>;
  const auto nw = build(pipe_net);
  jct::NetworkOptions opt;
  opt.density_from_temperature = rho_of_T;
  NoisyStiffened eos;
  eos.g = water.g;
  NetN nn(nw, water, GenN(eos, 745.0, 15.55e6), {}, opt);
  long newton = 0;
  const auto U = march(nn, 4, 2e-3, newton);
  STDG_CHECK(!U.empty());
  if (U.empty()) return;
  nn.reset_star_statistics();
  nn.thermo().reset_stats();
  std::vector<real> R(nn.size());
  nn.residual(U, R);
  const auto s = nn.star_statistics();
  std::printf("  star solves %ld: %ld steps, %ld port evaluations, %ld rejected trials, %ld after an accepted iterate, "
              "%ld at a limit\n",
              s.solves, s.iterations, s.evaluations, s.rejected, s.after_accept, s.at_limit);
  STDG_CHECK(s.solves > 0 && s.failed == 0 && s.at_limit == 0);
  STDG_CHECK(s.after_accept == 0);
  // One evaluation at the start of every solve, one for each accepted step, one for each rejected trial
  // (a start that is not admissible would add a second start: none here).
  STDG_CHECK(s.evaluations == s.solves + s.iterations + s.rejected);
  STDG_CHECK(nn.thermo().stats().failures == 0);

  // A map whose start is accepted: no step, one forward point (no failed line search behind it). The
  // noise makes the residual at the start nonzero for most states: count those.
  const GenN gn(eos, 745.0, 15.55e6);
  int nonzero = 0, cases = 0;
  bool one_point = true;
  for (int k = 0; k < 40; ++k) {
    const real rho = 700.0 + 1.37 * k, pk = 15.0e6 + 1.1e4 * k;
    const long before = gn.eos().calls;
    const auto S = gn.energy(rho, pk);
    one_point = one_point && S.ok && gn.eos().calls - before == 1;
    nonzero += S.ok && S.P.p != pk ? 1 : 0;
    ++cases;
  }
  std::printf("  energy(rho, p) from an accurate start: %d of %d cases one forward point (%d with a nonzero residual), "
              "%llu iterating calls\n",
              one_point ? cases : -1, cases, nonzero, static_cast<unsigned long long>(gn.stats().calls));
  STDG_CHECK(one_point && nonzero >= cases / 2 && gn.stats().calls == 0);
}

// J1 (#186, ADR 0053 §4.5, ADR 0063 §5): the residual is a function of its argument. Two evaluations
// at the same state give the same bits whatever was evaluated before: no start or cache is carried
// from one evaluation to the next (the thermodynamic maps start from the pipe trace and the node
// density of their own argument). Bitwise, with the noisy EOS; the order A B A, B B A and a Jacobian
// in between.
STDG_TEST(residual_is_a_function_of_its_argument) {
  constexpr std::size_t N = 2;
  using Law = dg::EulerLaw<ThermalStiffened>;
  using NetN = jct::EulerNetwork<ThermalStiffened, N, Law, GenN>;
  const auto nw = build(pipe_net);
  jct::NetworkOptions opt;
  opt.density_from_temperature = rho_of_T;
  NoisyStiffened eos;
  eos.g = water.g;
  NetN nn(nw, water, GenN(eos, 745.0, 15.55e6), {}, opt);
  long newton = 0;
  const auto Ua = march(nn, 3, 2e-3, newton);
  STDG_CHECK(!Ua.empty());
  if (Ua.empty()) return;
  auto Ub = Ua;
  for (std::size_t i = 0; i < Ub.size(); ++i) Ub[i] *= 1 + 1e-4 * std::sin(1.0 + static_cast<real>(i));
  const std::size_t n = nn.size();
  auto bits_equal = [](const std::vector<real>& x, const std::vector<real>& y) {
    return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(real)) == 0;
  };
  std::vector<real> A1(n), B1(n), A2(n), B2(n), A3(n);
  nn.residual(Ua, A1);
  nn.residual(Ub, B1);
  nn.residual(Ub, B2);
  nn.residual(Ua, A2);
  precond::NetworkMatrix J(nn.structure());
  nn.jacobian(Ub, J);  // a Jacobian (the other instantiation of the kernels) in between
  nn.residual(Ua, A3);
  std::printf("  residual at A, B: A twice %d, A after a Jacobian %d, B twice %d (bitwise)\n", bits_equal(A1, A2),
              bits_equal(A1, A3), bits_equal(B1, B2));
  STDG_CHECK(bits_equal(A1, A2) && bits_equal(A1, A3) && bits_equal(B1, B2));
  STDG_CHECK(!bits_equal(A1, B1));
}

// J1 (ADR 0088 §2.2 to §2.4): the fast path of port_point for the complex scalar (complex step against the
// dual number, both flow directions), the hints (a far hint or an invalid one gives the no-hint result
// within the acceptance level) and the counters of the maps (by kind, forward EOS points).
STDG_TEST(fast_path_complex_step_hints_and_map_counters) {
  const Gen gt(water, 745.0, 15.5e6);
  using D = dual<7>;
  using C = std::complex<real>;
  real worst = 0;
  for (const real us : {2.5, -2.5}) {
    jct::PortData pd;
    pd.area = 0.03;
    pd.outward_sign = 1;
    pd.loss = {0.4, 0.7, 0.0, 0.0};
    pd.dphi = 3.0;
    const real rhoJ = 742.0, pJ = 15.51e6, ps0 = 15.5e6;
    const auto qv = euler::to_conservative(water.g, 741.0, 2.4, 15.49e6, pd.area);
    const real EJ = gt.rho_e(rhoJ, pJ), hJ = gt.enthalpy(rhoJ, pJ);
    for (const int var : {0, 1}) {  // d/du*, d/dp*
      const D rd = D(rhoJ), pd_ = D(pJ), hd = D(hJ);
      const jct::NodeSide<D> J{pd_, hd, rd};
      const std::array<D, 3> q{D(qv[0]), D(qv[1]), D(qv[2])};
      const auto a = jct::port_point<D>(gt, pd, J, var == 0 ? D::variable(us, 2) : D(us),
                                        var == 1 ? D::variable(ps0, 3) : D(ps0), q, 0.0, false);
      const real h = 1e-30;
      const jct::NodeSide<C> Jc{C(pJ), C(hJ), C(rhoJ)};
      const std::array<C, 3> qc{C(qv[0]), C(qv[1]), C(qv[2])};
      const auto b = jct::port_point<C>(gt, pd, Jc, var == 0 ? C(us, h) : C(us), var == 1 ? C(ps0, h) : C(ps0), qc,
                                        0.0, false);
      (void)EJ;
      STDG_CHECK(a.valid && b.valid);
      const std::size_t idx = var == 0 ? 2 : 3;
      for (const auto& pr : {std::pair<real, real>{a.C.d[idx], b.C.imag() / h}, {a.M.d[idx], b.M.imag() / h},
                             {a.flux[0].d[idx], b.flux[0].imag() / h}}) {
        const real scale = std::max({std::abs(a.C.d[idx]), std::abs(a.M.d[idx]), std::abs(a.flux[0].d[idx]) * 1e-3});
        worst = std::max(worst, std::abs(pr.first - pr.second) / scale);
      }
    }
  }
  std::printf("  fast path, complex step against dual<7>: worst relative difference %.2e\n", worst);
  STDG_CHECK(worst <= 1e-8);

  // Hints: far, invalid and good starts give the no-hint result within the acceptance level.
  const jct::Thermo cf = jct::thermo_of(water.g);
  const real tol = solver::rounding_bound(Gen::node_operation_count);
  const real p = 15.5e6, rho = 740.0, h = cf.enthalpy(rho, p);
  const real s = gt.isentrope(rho, p);
  const auto ref = gt.state_ph(p, h);
  const auto refs = gt.state_ps(0.97 * p, s);
  real dh = 0, ds = 0;
  for (const real hint : {-1.0, 1e-6, 50.0, 700.0, 745.0, 3000.0, 1e9}) {
    const auto S = gt.state_ph(p, h, hint);
    STDG_CHECK(S.ok);
    dh = std::max(dh, std::abs(S.rho - ref.rho) / ref.rho);
    const auto Q = gt.state_ps(0.97 * p, s, hint, hint > 0 ? gt.energy(hint, p).e : 0.0);
    STDG_CHECK(Q.ok);
    ds = std::max(ds, std::abs(Q.rho - refs.rho) / refs.rho);
  }
  std::printf("  hints: rho(p, h) %.2e, rho(p, s) %.2e from the no-hint result (gamma_n %.2e)\n", dh, ds, tol);
  STDG_CHECK(dh <= tol && ds <= tol);

  // Counters of the maps (ADR 0088 §2.4): by kind, and the forward points against the EOS's own count.
  NoisyStiffened eos;
  eos.g = water.g;
  const GenN gn(eos, 745.0, 15.55e6);
  const long c0 = gn.eos().calls;
  gn.reset_stats();
  (void)gn.energy(740.0, 15.5e6);
  (void)gn.state_ph(15.5e6, h);
  (void)gn.state_ps(15.5e6, s);
  (void)gn.stagnation(15.5e6, h, h + 4.0);
  const auto& m = gn.stats();
  std::printf("  maps by kind e/ph/ps/stagnation: %llu %llu %llu %llu; %llu forward points (EOS counted %ld)\n",
              static_cast<unsigned long long>(m.by_kind[0]), static_cast<unsigned long long>(m.by_kind[1]),
              static_cast<unsigned long long>(m.by_kind[2]), static_cast<unsigned long long>(m.by_kind[3]),
              static_cast<unsigned long long>(m.eos_points), gn.eos().calls - c0);
  STDG_CHECK(m.by_kind[0] == 1 && m.by_kind[1] == 2 && m.by_kind[2] == 1 && m.by_kind[3] == 1);  // stagnation solves rho(p, h)
  STDG_CHECK(static_cast<long>(m.eos_points) == gn.eos().calls - c0);
}

int main() { return stdg::test::run_all(); }
