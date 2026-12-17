// Steady residual of a pipe network, steady::NetworkSteady (WP-NSS, issue #168; ADR 0068 §5,
// ADR 0070). Ideal-gas Euler pipes (dg::EulerLaw, no sources: the sources of P1 are not there
// yet), volume nodes, the pump placeholder with a constant pressure rise, port form losses.
//
//  (a) Ring PU -> P1 -> J -> P2 -> PU, closed, no gravity: the mass and energy borders of T8
//      Prop. 3.2 (both invariants verified), the exact steady Jacobian against differences,
//      Algorithm 4.8 from a state with flow to a certified state, and the junction relations of
//      that state (uniform pipes, stagnation enthalpy uniform, pump rise = the two port losses).
//  (b) The test shape of ADR 0070 (not M1 as such, ADR 0084), with gravity: the ring with a feed
//      (massflow in) and a bleed (massflow out), a vertical dead-end stub UHP to the volume UH,
//      and a surge line SURGE to a reservoir. The rank of the D17-scaled steady Jacobian is
//      MEASURED with and without the replacement of the stagnant energy rows; the four tests of
//      ADR 0082 at the state (certificate of the unmodified and of the solved system, rank of
//      the solved system, stagnation bound); the null transient (jct::NetworkStepper) returns at
//      the initial guess in every slab.
//  (b') A state at the wrong branch temperature is not_certified (ADR 0082 §8, review B1).
//  (b'') The closed shape (ADR 0084 §1): the ring without feed and bleed, the surge line the
//      only pressure boundary, both branches replaced: rank of the solved system MEASURED at a
//      root to rounding, and the mode of its kernel named.
//  (c) not_certified: a perturbed state, and a flowing pipe declared stagnant (ADR 0070 §6).
//      null: a run without a certificate solve writes max_scaled_residual null (D48).
//  (d) The T-junction of test_jct_split with a volume node (ADR 0085 §1): solved and certified
//      through NetworkSteady, against the closed form of the junction relations within the
//      first-order bound, rank regular, null transient.
//  Cost per residual and per Jacobian is reported (ADR 0068 §1). The comparison of a network
//  loop with SlabSteady (the loop of test_steady_loop) and the closed shape with the heat terms
//  of P1 are in test_network_loop.cpp (ADR 0084 §2, ADR 0085 §4, #179).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/tee_closed_form.hpp"
#include "stdg/jct/jct.hpp"
#include "stdg/net/parse.hpp"
#include "stdg/solver/scaling.hpp"
#include "stdg/steady/evidence.hpp"
#include "stdg/steady/network_steady.hpp"
#include "rank_checks.hpp"
#include "test_util.hpp"

using namespace stdg;

namespace {

constexpr std::size_t N = 2;
using Net = jct::EulerNetwork<euler::ideal_gas, N>;
using Sys = steady::NetworkSteady<Net>;
constexpr real gam_gas = 1.4, R_gas = 287.0, cv = R_gas / (gam_gas - 1), cp = gam_gas * cv;
constexpr real p0 = 1e5, T0 = 300, dp = 500;

solver::Context& ctx() {
  static solver::Context c;
  return c;
}

net::Network build(const std::string& text) { return net::build_network(net::parse_network(text, "test")); }

// Ideal gas: T = rho e / (rho cv).
std::array<real, 3> temperature(real rho, real rhoe) {
  return {rhoe / (rho * cv), -rhoe / (rho * rho * cv), 1 / (rho * cv)};
}
constexpr long temperature_ops = 4;

const char* ring_net = R"(stdg-net 1
gravity 0 0 0
pipe P1
  point 0 0 0
  point 2 0 0
  area const 0.02
  degree 2
  elements 4
endpipe
pipe P2
  point 2 0 0
  point 1 1 0
  point 0 0 0
  corner 1
  area const 0.02
  degree 2
  elements 4
endpipe
pump PU V=0.01 P2:end P1:start dp=500
junction J V=0.01 P1:end k=0.6 P2:start k=0.4
)";

// ADR 0070 shape, with gravity: the ring; a feed line from a mass-flow inlet (T = 320 K) and a
// bleed line to an outflow at 1 bar into J, so that the throughflow sets the enthalpy of the
// ring (without the heat terms of P1 nothing else would: the temperature of a ring without heat
// exchange is itself undetermined); the vertical dead-end stub UHP to the volume UH; and, with
// `surge`, the surge line SURGE from J to a reservoir at pressure p_R and 300 K.
std::string m1_shape_net(bool surge, real pR) {
  std::string s = R"(stdg-net 1
gravity 0 0 -9.80665
pipe P1
  point 0 0 0
  point 2 0 0
  area const 0.02
  degree 2
  elements 3
endpipe
pipe P2
  point 2 0 0
  point 1 1 0
  point 0 0 0
  corner 1
  area const 0.02
  degree 2
  elements 3
endpipe
pipe FEED
  point 2 -1 0
  point 2 0 0
  area const 0.01
  degree 2
  elements 3
endpipe
pipe BLEED
  point 2 0 0
  point 3 -1 0
  area const 0.01
  degree 2
  elements 3
endpipe
pipe UHP
  point 2 0 0
  point 2 0 1.5
  area const 0.005
  degree 2
  elements 3
endpipe
)";
  if (surge) s += "pipe SURGE\n  point 2 0 0\n  point 3 1 0\n  area const 0.005\n  degree 2\n  elements 3\nendpipe\n";
  s += "pump PU V=0.01 P2:end P1:start dp=500\n";
  s += "junction J V=0.01 P1:end k=0.6 P2:start k=0.4 FEED:end BLEED:start UHP:start";
  s += surge ? " SURGE:start\n" : "\n";
  s += "volume UH V=0.004 z=1.5 UHP:end\nmassflow MF FEED:start mdot=0.2 T=320\noutflow OB BLEED:end p=1e5 T=300\n";
  if (surge) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", pR);
    s += std::string("reservoir R SURGE:end p=") + buf + " T=300\n";
  }
  return s;
}

jct::NetworkOptions gas_options() {
  jct::NetworkOptions o;
  o.density_from_temperature = [](real p, real T) { return p / (R_gas * T); };
  o.massflow_density = [](real T) { return p0 / (R_gas * T); };
  return o;
}

/// Uniform start state: u along +s in the pipes of `flowing` (else u_rest), p0, T0.
void start_state(Net& nt, const std::vector<real>& u_pipe) {
  const euler::ideal_gas eos{gam_gas};
  const real rho = p0 / (R_gas * T0);
  nt.set_initial(
      [&](std::size_t pipe, real, const dg::svec<2>& a) {
        return euler::to_conservative(eos, rho, u_pipe.at(pipe), p0, a[0]);
      },
      [&](std::size_t) { return std::array<real, 2>{rho, p0}; });
}

std::vector<real> start_w(Net& nt, const Sys& sys) {
  std::vector<real> U(nt.size()), w(static_cast<std::size_t>(sys.size()));
  nt.set_dt(2.0);
  nt.initial_guess(U);
  sys.restrict(U, w);
  return w;
}

/// Total mass (field 0) or energy (field 2) of the network as a row over w; pipes by their
/// coefficient integrals, volume nodes V rho_J and V E_J.
std::vector<real> total_row(const Net& nt, const Sys& sys, std::size_t field) {
  std::vector<real> row(static_cast<std::size_t>(sys.size()), 0.0);
  const auto& om = cheb::integral_weights<N + 1>();
  for (std::size_t p = 0; p < nt.num_pipes(); ++p)
    for (index_t e = 0; e < nt.pipe(p).elements(); ++e)
      for (std::size_t a = 0; a <= N; ++a)
        row[sys.pipe_offset(p) + (static_cast<std::size_t>(e) * 3 + field) * (N + 1) + a] =
            nt.multiplicity(p) * 0.5 * nt.pipe(p).ds(e) * om[a];
  for (std::size_t j = 0; j < nt.nodes().size(); ++j)
    if (sys.node_offset(j) != Sys::npos) row[sys.node_offset(j) + (field == 0 ? 0 : 1)] = nt.node(j).volume;
  return row;
}

/// Mass and energy borders of the closed ring (T8 Prop. 3.2): a mass, resp. energy, source in
/// node J; level rows the totals of w; invariants the same rows (D46).
std::vector<steady::Border> ring_borders(const Net& nt, const Sys& sys, std::span<const real> w) {
  std::vector<steady::Border> b(2);
  const std::size_t oJ = sys.node_offset(nt.node_index("J"));
  for (std::size_t k = 0; k < 2; ++k) {
    b[k].id = k == 0 ? "mass" : "energy";
    b[k].row = total_row(nt, sys, k == 0 ? 0 : 2);
    b[k].column.assign(w.size(), 0.0);
    b[k].column[oJ + k] = 1.0;
    for (std::size_t i = 0; i < w.size(); ++i) b[k].level += b[k].row[i] * w[i];
    b[k].invariant = b[k].row;
  }
  return b;
}

/// D17 term size T_i = |J| U of each row on its own (the round-off level of row i is
/// gamma_n T_i). Deliberately NOT maximized over the solver's residual fields: since D79 a
/// field spans the whole network, and a field maximum would let the largest pipe set the
/// allowance of a quiet pipe or a node row (review B1 on #181). Row-wise is at least as strict
/// as any grouping.
std::vector<real> term_sizes(const steady::SteadySystem& sys, std::span<const real> w) {
  const auto n = static_cast<std::size_t>(sys.size());
  precond::NetworkMatrix J(sys.structure());
  sys.jacobian(w, {}, J);
  std::vector<real> Um(n), T(n);
  sys.magnitude(w, Um);
  J.abs_apply(Um, T);
  return T;
}

/// max_i |J_ij - D_ij| / uncertainty_ij over all columns: D the fourth-order central difference
/// of the steady residual with step h_j = eps^(1/5) max(|w_j|, U_j), uncertainty its truncation
/// estimate |D_h - D_2h| plus the rounding of the stencil 1.5 gamma_n T_i / h (T_i = |J| U
/// of row i alone, see term_sizes). The Jacobian agrees when the result is <= 1.
real jacobian_error(const steady::SteadySystem& sys, std::span<const real> w) {
  const auto n = static_cast<std::size_t>(sys.size());
  precond::NetworkMatrix J(sys.structure());
  sys.jacobian(w, {}, J);
  std::vector<real> Um(n), e(n, 0.0), col(n), u(w.begin(), w.end());
  sys.magnitude(w, Um);
  const auto Tg = term_sizes(sys, w);
  const real g = solver::rounding_bound(sys.operation_count());
  std::vector<std::vector<real>> r(6, std::vector<real>(n));
  real worst = 0;
  for (std::size_t j = 0; j < n; ++j) {
    std::fill(e.begin(), e.end(), 0.0);
    e[j] = 1;
    J.apply(e, col);
    const real h = std::pow(std::numeric_limits<real>::epsilon(), 0.2) * std::max(std::abs(w[j]), Um[j]);
    const std::array<real, 6> steps{4, 2, 1, -1, -2, -4};
    for (std::size_t k = 0; k < 6; ++k) {
      u[j] = w[j] + steps[k] * h;
      sys.residual(u, {}, r[k]);
    }
    u[j] = w[j];
    for (std::size_t i = 0; i < n; ++i) {
      const real d1 = (-r[1][i] + 8 * r[2][i] - 8 * r[3][i] + r[4][i]) / (12 * h);
      const real d2 = (-r[0][i] + 8 * r[1][i] - 8 * r[4][i] + r[5][i]) / (24 * h);
      const real err = std::abs(d1 - col[i]);
      if (err == 0) continue;
      const real bound = std::abs(d1 - d2) + 1.5 * g * Tg[i] / h;
      worst = std::max(worst, bound > 0 ? err / bound : std::numeric_limits<real>::infinity());
    }
  }
  return worst;
}

/// Wall-clock cost of one residual and one Jacobian of `sys` at w (reported, ADR 0068 §1).
void report_cost(const char* what, const Sys& sys, std::span<const real> w) {
  const auto n = static_cast<std::size_t>(sys.size());
  std::vector<real> G(n);
  precond::NetworkMatrix M(sys.structure());
  using clock = std::chrono::steady_clock;
  constexpr int reps = 20;
  const auto t0 = clock::now();
  for (int k = 0; k < reps; ++k) sys.residual(w, {}, G);
  const auto t1 = clock::now();
  for (int k = 0; k < reps; ++k) {
    M.set_zero();
    sys.jacobian(w, {}, M);
  }
  const auto t2 = clock::now();
  const auto us = [](auto d) { return std::chrono::duration<double, std::micro>(d).count() / reps; };
  std::printf("  cost (%s, %zu unknowns, %zu network slab unknowns): residual %.0f us, Jacobian %.0f us\n", what, n,
              sys.network().size(), us(t1 - t0), us(t2 - t1));
}

void print_rank(const char* what, const steady::RankReport& r) {
  std::printf("  rank check %-26s sigma_min/sigma_max %.3e, gamma_n %.3e, evaluated %d, deficient %d, pivot failure %d\n",
              what, r.ratio, r.gamma_n, r.evaluated, r.deficient, r.pivot_failure);
}

struct Ring {
  net::Network nw = build(ring_net);
  Net nt{nw, euler::ideal_gas{gam_gas}};
  Sys sys{nt};
  std::vector<real> w;
  Ring() {
    start_state(nt, {25.0, 25.0});
    w = start_w(nt, sys);
  }
};

}  // namespace

// The borders are exact invariants of the closed ring: l^T G(w) = 0 to round-off at states
// away from the root (T8 Prop. 3.2; D46).
STDG_TEST(ring_invariants) {
  Ring r;
  const auto b = ring_borders(r.nt, r.sys, r.w);
  std::vector<real> w = r.w, G(w.size());
  for (std::size_t i = 0; i < w.size(); ++i) w[i] *= 1 + 1e-3 * std::sin(static_cast<real>(i));  // off the root
  r.sys.residual(w, {}, G);
  const real g = solver::rounding_bound(r.sys.operation_count());
  for (const auto& bb : b) {
    real s = 0, a = 0, gmax = 0;
    for (std::size_t i = 0; i < w.size(); ++i) {
      s += bb.invariant[i] * G[i];
      a += std::abs(bb.invariant[i] * G[i]);
      gmax = std::max(gmax, std::abs(G[i]));
    }
    std::printf("  %s: l^T G %.3e, sum |l_i G_i| %.3e (max |G| %.3e)\n", bb.id.c_str(), s, a, gmax);
    STDG_CHECK(a > 0);
    STDG_CHECK(std::abs(s) <= g * a);
  }
}

STDG_TEST(ring_jacobian_against_differences) {
  Ring r;
  const real err = jacobian_error(r.sys, r.w);
  std::printf("  max |J - D| / uncertainty %.3e\n", err);
  STDG_CHECK(err <= 1);
  report_cost("ring", r.sys, r.w);
  // ADR 0088 §2.4: the steady system reports the junction counters of its evaluations.
  std::printf("  junction counters: %s\n", r.sys.junction_report().c_str());
  STDG_CHECK(r.sys.star_statistics().solves > 0 && r.sys.star_statistics().after_accept == 0);
}

// (a) Algorithm 4.8 (the default, D45) with KINSOL defaults (D16) to a certified state.
STDG_TEST(ring_certified_steady_state) {
  Ring r;
  auto b = ring_borders(r.nt, r.sys, r.w);
  steady::SteadyDriver drv(ctx(), r.sys, b);
  std::vector<real> w = r.w;
  const auto rep = drv.continuation(w);
  std::printf("  continuation: %s, %ld pseudo steps (%ld rejected), Newton %ld, Krylov %ld; certificate %s in %ld "
              "solves, max |G|/(gamma_n T) %.3f; lambda %.2e %.2e\n",
              steady::to_string(rep.status), rep.pseudo_steps, rep.rejected_steps, rep.counts.newton,
              rep.counts.krylov, steady::to_string(rep.certificate.status), rep.certificate.calls,
              rep.certificate.max_scaled_residual, drv.multipliers()[0], drv.multipliers()[1]);
  STDG_CHECK(rep.status == steady::Status::certified);
  // The same state through NetworkSteady::certify (no stagnant branch: the driver's certificate).
  const auto nc = r.sys.certify(ctx(), w, b, {}, drv.multipliers());
  STDG_CHECK(nc.certificate.status == steady::Status::certified);
  const auto rk = steady_test::checked_rank(drv, w);
  print_rank("(bordered ring)", rk);
  STDG_CHECK(rk.evaluated && !rk.deficient);

  // Junction relations of the root: uniform frictionless pipes, H uniform, and the pump rise
  // equal to the two port losses at J, K rho u^2 / 2 with the pipe states (the stagnation
  // pressures of the two pipes differ by dp at the pump, by the losses at J).
  struct S {
    real rho, u, p, H, p0;
  };
  auto state = [&](std::size_t p, std::size_t e, real xi) {
    const auto q = r.sys.point(w, p, e, xi);
    const real A = 0.02, rho = q[0] / A, u = q[1] / q[0], rhoe = q[2] / A - 0.5 * rho * u * u;
    const real pr = (gam_gas - 1) * rhoe, h = cp * rhoe / (rho * cv), H = h + 0.5 * u * u;
    return S{rho, u, pr, H, pr * std::pow(H / h, gam_gas / (gam_gas - 1))};
  };
  real spread_rel = 0;
  std::array<S, 2> s{state(0, 0, 0.0), state(1, 0, 0.0)};
  for (std::size_t p = 0; p < 2; ++p)
    for (std::size_t e = 0; e < 4; ++e)
      for (const real xi : {-1.0, 0.0, 1.0}) {
        const auto t = state(p, e, xi);
        spread_rel = std::max({spread_rel, std::abs(t.p - s[p].p) / s[p].p, std::abs(t.u - s[p].u) / 340.0,
                               std::abs(t.H - s[0].H) / s[0].H});
      }
  const real loss = 0.6 * 0.5 * s[0].rho * s[0].u * s[0].u + 0.4 * 0.5 * s[1].rho * s[1].u * s[1].u;
  const real rise = s[0].p0 - s[1].p0;
  const real g = solver::rounding_bound(r.sys.operation_count());
  std::printf("  root: u %.6f m/s, mdot %.6f kg/s, p %.2f Pa; stagnation pressure rise %.9f Pa, J losses %.9f Pa, "
              "dp %.1f; largest relative non-uniformity %.2e (gamma_n %.2e)\n",
              s[0].u, s[0].rho * s[0].u * 0.02, s[0].p, rise, loss, dp, spread_rel, g);
  STDG_CHECK(s[0].u > 1);
  // Bound: the certified state is a root to max_i |G_i| / (gamma_n T_i) <= 1, so its scaled
  // distance from the exact discrete root is at most sqrt(n) gamma_n / sigma_min of the
  // D17-scaled Jacobian (rank check above). The relations are sums of four port terms of
  // magnitude p + rho c^2 = (1 + gamma) p.
  const real rel = std::sqrt(static_cast<real>(w.size())) * g / rk.sigma_min;
  const real tol = 4 * rel * (1 + gam_gas) * p0;
  std::printf("  bound on the relations %.3e Pa (relative distance %.3e)\n", tol, rel);
  STDG_CHECK(std::abs(rise - dp) <= tol);
  STDG_CHECK(std::abs(loss - dp) <= tol);
  STDG_CHECK(spread_rel <= 4 * rel);
}

// (b) The ADR 0070 test shape (not M1 as such, ADR 0084). MEASURED: the rank of the D17-scaled
// steady Jacobian at the certified state with the replacement (must be regular, ADR 0070 §5)
// and without it (T8 Prop. 3.4).
//
// The surge line joins J horizontally, so at rest it holds the node pressure p_J; its
// reservoir pressure is p_J of the certified state of the network without it (stage 1), so the
// surge line is stagnant at the root of the full network (stage 2) and SURGE and UHP/UH are both
// declared stagnant there, at 300 K and 315 K (the ring is at the feed temperature, 320 K).
struct M1Shape {
  net::Network nw;
  Net nt;
  Sys sys, plain;
  std::vector<real> w;
  steady::ContinuationReport rep;
  static steady::NetworkSteadyOptions options(const Net& nt, bool surge, real T_surge = 300.0) {
    steady::NetworkSteadyOptions opt;
    opt.temperature = temperature;
    opt.temperature_operation_count = temperature_ops;
    opt.stagnant = {{"UHP/UH", {4}, {nt.node_index("UH")}, 315.0}};
    if (surge) opt.stagnant.push_back({"SURGE", {5}, {}, T_surge});
    return opt;
  }
  M1Shape(bool surge, real pR, real T_surge = 300.0)
      : nw(build(m1_shape_net(surge, pR))), nt(nw, euler::ideal_gas{gam_gas}, gas_options()),
        sys(nt, options(nt, surge, T_surge)), plain(nt) {
    const real rho = p0 / (R_gas * T0), u_fb = 0.2 / (rho * 0.01);
    std::vector<real> u{25.0, 25.0, u_fb, u_fb, 0.0, 0.0};
    u.resize(nw.pipes.size());
    start_state(nt, u);
    w = start_w(nt, sys);
  }
  void solve() {
    steady::SteadyDriver drv(ctx(), sys);
    rep = drv.continuation(w);
    std::printf("  continuation (%zu pipes): %s, %ld pseudo steps (%ld rejected), Newton %ld, Krylov %ld, residuals "
                "%ld; certificate of the solved system %s, max |G|/(gamma_n T) %.3e\n",
                nt.num_pipes(), steady::to_string(rep.status), rep.pseudo_steps, rep.rejected_steps, rep.counts.newton,
                rep.counts.krylov, rep.counts.residuals, steady::to_string(rep.certificate.status),
                rep.certificate.max_scaled_residual);
  }
  [[nodiscard]] real p_J() const { return (gam_gas - 1) * w[sys.node_offset(nt.node_index("J")) + 1]; }
};

/// Stage 1 and stage 2 of the test shape, solved once for the tests that use its root.
M1Shape& m1_root() {
  static std::unique_ptr<M1Shape> m = [] {
    M1Shape s1(false, 0);
    s1.solve();
    STDG_CHECK(s1.rep.status == steady::Status::certified);
    const real pR = s1.p_J();
    std::printf("  stage 1: p_J %.17g Pa\n", pR);
    auto r = std::make_unique<M1Shape>(true, pR);
    r->solve();
    STDG_CHECK(r->rep.status == steady::Status::certified);
    return r;
  }();
  return *m;
}

std::size_t pipe_index(const net::Network& nw, const std::string& name) {
  for (std::size_t p = 0; p < nw.pipes.size(); ++p)
    if (nw.pipes[p].name == name) return p;
  throw std::runtime_error("no pipe " + name);
}

/// Name of unknown i of `sys` (pipe element component coefficient, or node rho / E).
std::string unknown_name(const net::Network& nw, const Net& nt, const Sys& sys, std::size_t i) {
  for (std::size_t p = 0; p < nt.num_pipes(); ++p) {
    const std::size_t o = sys.pipe_offset(p), len = static_cast<std::size_t>(nt.pipe(p).elements()) * 3 * (N + 1);
    if (i >= o && i < o + len) {
      const std::size_t rel = i - o;
      return nw.pipes[p].name + " e" + std::to_string(rel / (3 * (N + 1))) + " c" + std::to_string((rel / (N + 1)) % 3) +
             " a" + std::to_string(rel % (N + 1));
    }
  }
  for (std::size_t j = 0; j < nt.nodes().size(); ++j)
    if (sys.node_offset(j) != Sys::npos && (i == sys.node_offset(j) || i == sys.node_offset(j) + 1))
      return nt.node(j).name + (i == sys.node_offset(j) ? " rho" : " E");
  return "border " + std::to_string(i);
}

void print_mode(const char* what, const net::Network& nw, const Net& nt, const Sys& sys, const steady::RankReport& r) {
  std::printf("  v_min %s, largest components:", what);
  for (const auto i : r.largest_components) {
    const auto iu = static_cast<std::size_t>(i);
    std::printf(" %s (%.3f)", unknown_name(nw, nt, sys, iu).c_str(), r.singular_vector[iu]);
  }
  std::printf("\n");
}

/// The four tests of ADR 0082 and the per-branch report of ADR 0082 §7.
void print_replaced(const steady::NetworkCertificate& nc) {
  std::printf("  (a) ADR 0091: rows not replaced max s_u %.3e (bound 1); %zu replaced rows\n", nc.unreplaced_max,
              nc.replaced.size());
  for (const auto& q : nc.replaced)
    std::printf("    row %zu (%s): s_u %.3e, b_i %.3e, ratio %.3e%s\n", q.row, q.branch_id.c_str(), q.scaled_residual,
                q.bound, q.ratio, q.available ? "" : " (bound not available)");
}

void print_branches(const steady::NetworkCertificate& nc) {
  for (const auto& b : nc.branches) {
    std::printf("  ADR 0091 §3 %s: max s_u %.3e (row %zu, b_i %.3e, ratio %.3e); max ratio %.3e (row %zu); "
                "estimate %.3e; mass flow %.3e kg/s\n",
                b.id.c_str(), b.max_scaled_residual, b.row, b.bound, b.ratio, b.max_ratio, b.max_ratio_row,
                b.estimate, b.mass_flow);
    for (const auto& f : b.ports)
      std::printf("    port %s %s / %s: mdot in %.3e kg/s, T pipe %.4f K, T node %.4f K, power %.3e W\n",
                  f.pipe.c_str(), f.pipe_start ? "start" : "end", f.node.c_str(), f.mass_flow, f.T_pipe, f.T_node,
                  f.power);
  }
}

void print_certificate(const steady::NetworkCertificate& nc) {
  std::printf("  (a) unmodified: %s, max |G|/(gamma_n T) %.3e; (b) solved: %s, s = %.3e; (c) rank: evaluated %d, "
              "deficient %d, sigma_min %.3e (ratio %.3e); (d) B %.3e, available %d, stagnant %d => %s\n",
              steady::to_string(nc.unmodified.status), nc.unmodified.max_scaled_residual,
              steady::to_string(nc.solved.status), nc.solved.max_scaled_residual, nc.rank.evaluated, nc.rank.deficient,
              nc.rank.sigma_min, nc.rank.ratio, nc.stagnation.factor, nc.stagnation.available(),
              nc.stagnation.stagnant(), steady::to_string(nc.certificate.status));
  for (const auto& b : nc.stagnation.branches)
    std::printf("  stagnation %-12s max |u| %.3e m/s, bound %.3e m/s, ratio %.3e; s %.3e, sigma_min %.3e, gamma_n "
                "%.3e (n %zu)\n",
                b.id.c_str(), b.max_velocity, b.bound_velocity, b.ratio, nc.stagnation.scaled_residual,
                nc.stagnation.sigma_min, nc.stagnation.gamma_n, nc.stagnation.dimension);
  std::printf("  message: %s\n", nc.certificate.message.c_str());
}

STDG_TEST(stagnant_branches_regular_after_replacement) {
  {
    // Steady Jacobian with the replaced rows against differences, at a state with flow in the
    // stubs (off the switch at u* = 0 of the port rows).
    M1Shape m(true, p0);
    const real rho = p0 / (R_gas * T0), u_fb = 0.2 / (rho * 0.01);
    start_state(m.nt, {25.0, 25.0, u_fb, u_fb, 2.0, 2.0});
    const auto w2 = start_w(m.nt, m.sys);
    const real jerr = jacobian_error(m.sys, w2);
    std::printf("  steady Jacobian with replaced rows: max |J - D| / uncertainty %.3e\n", jerr);
    STDG_CHECK(jerr <= 1);
    report_cost("test shape, 6 pipes", m.sys, w2);
  }
  auto& m = m1_root();
  auto& w = m.w;

  // ADR 0070 §5: measured.
  steady::SteadyDriver drv(ctx(), m.sys);
  const auto r1 = steady_test::checked_rank(drv, w);
  print_rank("with the replacement", r1);
  steady::SteadyDriver drv0(ctx(), m.plain);
  const auto r0 = steady_test::checked_rank(drv0, w);
  print_rank("without it (as drawn)", r0);
  print_mode("without the replacement", m.nw, m.nt, m.sys, r0);
  STDG_CHECK(r1.evaluated && !r1.deficient && !r1.pivot_failure);
  STDG_CHECK(r0.evaluated && r0.deficient);
  // Each branch on its own: with only one of the two replaced the system is still singular.
  for (const std::size_t only : {0u, 1u}) {
    auto o = M1Shape::options(m.nt, true);
    o.stagnant = {o.stagnant[only]};
    const Sys part(m.nt, o);
    steady::SteadyDriver dp_(ctx(), part);
    const auto rp = steady_test::checked_rank(dp_, w);
    const std::string what = "with only " + o.stagnant[0].id + " replaced";
    print_rank(what.c_str(), rp);
    STDG_CHECK(rp.evaluated && rp.deficient);
  }

  // ADR 0082 §1: the four tests at w, by probe; w is not changed.
  const std::vector<real> before = w;
  const auto nc = m.sys.certify(ctx(), w);
  print_certificate(nc);
  STDG_CHECK(w == before);
  STDG_CHECK(nc.unmodified.status == steady::Status::certified);
  STDG_CHECK(nc.solved.status == steady::Status::certified);
  STDG_CHECK(nc.rank_regular);
  STDG_CHECK(nc.stagnation.available() && nc.stagnation.stagnant());
  STDG_CHECK(nc.certificate.status == steady::Status::certified);
  STDG_CHECK(nc.certificate.calls == 1);
  // ADR 0091 §4, first test: the replaced rows of both branches pass at their b_i.
  print_replaced(nc);
  print_branches(nc);
  STDG_CHECK(nc.branches.size() == 2);
  for (const auto& b : nc.branches) {
    STDG_CHECK(b.ratio <= 1 && b.max_ratio <= 1 && std::isfinite(b.estimate) && b.estimate >= b.bound);
    STDG_CHECK(!b.ports.empty() && std::isfinite(b.mass_flow));
    for (const auto& f : b.ports) STDG_CHECK(std::isfinite(f.T_pipe) && std::isfinite(f.T_node));
  }
  STDG_CHECK(nc.test_a && nc.unreplaced_max <= 1);
  STDG_CHECK(nc.replaced.size() == 19);
  for (const auto& q : nc.replaced) STDG_CHECK(q.passes() && q.bound >= 1 && q.ratio <= 1);
  // After (b), s <= 1 at the certified state up to the rows below the largest of their group
  // (ADR 0082 §5): reported.
  {
    // The declared temperatures hold in the branches; the ring carries flow at the feed
    // temperature.
    const auto q = m.sys.point(w, 4, 1, 0.3);
    const real A = 0.005, rho_b = q[0] / A, rhoe = q[2] / A - 0.5 * q[1] * q[1] / (q[0] * A);
    const auto qr = m.sys.point(w, 0, 1, 0.0);
    const real rho_r = qr[0] / 0.02, rhoe_r = qr[2] / 0.02 - 0.5 * qr[1] * qr[1] / (qr[0] * 0.02);
    std::printf("  UHP temperature %.9f K (declared 315); ring velocity %.4f m/s, temperature %.4f K\n",
                temperature(rho_b, rhoe)[0], qr[1] / qr[0], temperature(rho_r, rhoe_r)[0]);
    STDG_CHECK(std::abs(temperature(rho_b, rhoe)[0] - 315.0) <= 1e-9 * 315.0);
    STDG_CHECK(qr[1] / qr[0] > 1);
    // ADR 0082 §7: the bound of every branch lies below the smallest of the largest |u| of
    // the pipes not declared stagnant (else the test cannot tell a stagnant pipe from a
    // flowing one in this shape).
    real flowing = std::numeric_limits<real>::infinity();
    const auto& x = cheb::cgl_nodes<N>();
    for (const std::size_t p : {0u, 1u, 2u, 3u}) {
      real mx = 0;
      for (index_t e = 0; e < m.nt.pipe(p).elements(); ++e)
        for (const real xi : x) {
          const auto qq = m.sys.point(w, p, static_cast<std::size_t>(e), xi);
          mx = std::max(mx, std::abs(qq[1] / qq[0]));
        }
      flowing = std::min(flowing, mx);
    }
    std::printf("  smallest largest |u| of the flowing pipes %.4f m/s\n", flowing);
    for (const auto& b : nc.stagnation.branches) STDG_CHECK(b.bound_velocity < flowing);
  }

  // Null transient (ADR 0070 §4: the unmodified transient model): every slab returns at the
  // initial guess (T8 Prop. 5.3). The evaluations above left the slab start at the last
  // evaluated state (docs/steady.md §10): load(w) first.
  m.sys.load(w);
  jct::NetworkStepper<Net> st(ctx(), m.nt);
  std::vector<real> U;
  long slabs = 0, returns = 0;
  for (int k = 0; k < 10; ++k) {
    const auto rr = st.step(0.01, U);
    STDG_CHECK(rr.converged());
    if (!rr.converged()) break;
    ++slabs;
    returns += rr.stats.initial_guess_returns;
  }
  std::printf("  null transient: %ld slabs of 0.01 s, %ld returns at the initial guess\n", slabs, returns);
  STDG_CHECK(slabs == 10 && returns == slabs);
}

// ADR 0091 §2.2 pinned: b_i comes from J^T y = j^T, the transpose system. If row i of the
// unmodified system is row i of the solved system (here: the same system, any row, replaced or
// not), then j_i^T = J^T e_i, so y_i = e_i and sum_j |y_ij| (1 + s_j) = 1 + s_i, b_i = 2 + s_i.
// A solve with J instead of J^T, a constant bound, or a wrong scaling of j_i all miss that.
STDG_TEST(bound_solves_the_transpose_system) {
  auto& m = m1_root();
  steady::SteadyDriver drv(ctx(), m.sys);
  steady::RankOptions o;
  o.unmodified = &drv;
  const auto rows = m.sys.replaced_rows();
  for (const std::size_t row : {std::size_t{0}, std::size_t{37}, std::size_t{120}, rows.front().first, rows.back().first})
    o.replaced_rows.push_back(row);
  const auto rk = drv.rank_check(m.w, false, o);
  const auto s = drv.scaled_residual_rows(m.w);
  STDG_CHECK(rk.regular() && rk.replaced.size() == o.replaced_rows.size());
  for (std::size_t k = 0; k < rk.replaced.size(); ++k) {
    const auto& q = rk.replaced[k];
    std::printf("  row %zu: y_max %.15g at %zu, backward error %.2e, sum %.15g (1 + s_i %.15g), b_i %.15g\n", q.row,
                q.y_max, q.y_max_index, q.y_residual, q.sum, 1 + s[q.row], q.bound);
    STDG_CHECK(q.y_residual <= 1e-9);
    STDG_CHECK(q.y_max_index == q.row && std::abs(q.y_max - 1) <= 1e-6);
    STDG_CHECK(std::abs(q.sum - (1 + s[q.row])) <= 1e-6 * (1 + s[q.row]));
    STDG_CHECK(std::abs(q.bound - (2 + s[q.row])) <= 1e-6 * (2 + s[q.row]));
  }
}

// ADR 0091 §4, third test: SURGE declared at 330 K, 30 K above the reservoir it ends in and
// above the ring at J (about 320 K), so the held branch has a temperature jump at
// both ports. The state is the root of the solved system (stage 1 of that declaration).
STDG_TEST(replaced_rows_with_temperature_jump) {
  auto& root = m1_root();
  M1Shape m(true, root.p_J(), 330.0);
  m.solve();
  STDG_CHECK(m.rep.status == steady::Status::certified);
  const auto nc = m.sys.certify(ctx(), m.w);
  print_certificate(nc);
  print_replaced(nc);
  print_branches(nc);
  STDG_CHECK(nc.rank_regular);
  STDG_CHECK(nc.certificate.status == steady::Status::certified);
  STDG_CHECK(nc.test_a);
  // The jump: SURGE at 330 K meets the reservoir at 300 K and J at the ring temperature.
  for (const auto& b : nc.branches)
    if (b.id == "SURGE") {
      bool jump = false;
      for (const auto& f : b.ports) jump = jump || std::abs(f.T_pipe - f.T_node) > 1;
      STDG_CHECK(jump);
    }
  STDG_CHECK(!nc.replaced.empty());
  bool surge = false;
  for (const auto& q : nc.replaced) {
    STDG_CHECK(q.available && std::isfinite(q.bound) && q.bound >= 1);
    STDG_CHECK(q.scaled_residual <= q.bound);
    STDG_CHECK(q.ratio == q.scaled_residual / q.bound);
    surge = surge || q.branch_id == "SURGE";
  }
  STDG_CHECK(surge);
}

// (b') ADR 0082 §8 (review B1): a state at the wrong branch temperature is not_certified, by
// test (b). The reviewer's probe: rho_UH times 1.05 at fixed E_UH (the same pressure), i.e.
// 300 K in UH against the declared 315 K. There s of the solved system is so large that B >= 1
// as well, so (d) fails too (bound not available). A small temperature error (rho_UH times
// 1 + 1e-9, 3.2e-7 K) is rejected by (b) alone.
STDG_TEST(wrong_branch_temperature_not_certified) {
  auto& m = m1_root();
  const std::size_t oUH = m.sys.node_offset(m.nt.node_index("UH"));
  for (const real f : {1.05, 1 + 1e-9}) {
    std::vector<real> wx = m.w;
    wx[oUH] *= f;
    const real T_UH = temperature(wx[oUH], wx[oUH + 1])[0];
    const auto nc = m.sys.certify(ctx(), wx);
    std::printf("  rho_UH x %.9f: T_UH %.9f K (declared 315)\n", f, T_UH);
    print_certificate(nc);
    STDG_CHECK(nc.certificate.status == steady::Status::not_certified);
    STDG_CHECK(nc.solved.status == steady::Status::not_certified && nc.solved.max_scaled_residual > 1);
    STDG_CHECK(nc.unmodified.status == steady::Status::certified);
    STDG_CHECK(nc.rank_regular);
    if (f < 1.01) STDG_CHECK(nc.stagnation.stagnant());  // (b) alone
    else STDG_CHECK(!nc.stagnation.available());
  }
}

// (b'') ADR 0084 §1: the closed shape. The ring without feed and bleed, the surge line to the
// reservoir the only pressure boundary, both branches replaced. The state is the root of the
// test shape with the feed and bleed lines removed: at that root the feed and bleed fluxes at J
// cancel (the same mass flow, the enthalpy of the ring), the pump placeholder does no work, so
// it is a root of the closed shape to rounding (its scaled residual is reported). Argued
// (PR #173): the temperature of the ring is undetermined without heat terms (a ring at another
// temperature at the same p_J carries the flow that balances dp), so the solved system is
// deficient, and its kernel is the ring temperature: the kernel the heat terms of P1 must
// remove (ADR 0084 §2).
std::string closed_shape_net(real pR) {
  std::string s = R"(stdg-net 1
gravity 0 0 -9.80665
pipe P1
  point 0 0 0
  point 2 0 0
  area const 0.02
  degree 2
  elements 3
endpipe
pipe P2
  point 2 0 0
  point 1 1 0
  point 0 0 0
  corner 1
  area const 0.02
  degree 2
  elements 3
endpipe
pipe UHP
  point 2 0 0
  point 2 0 1.5
  area const 0.005
  degree 2
  elements 3
endpipe
pipe SURGE
  point 2 0 0
  point 3 1 0
  area const 0.005
  degree 2
  elements 3
endpipe
pump PU V=0.01 P2:end P1:start dp=500
junction J V=0.01 P1:end k=0.6 P2:start k=0.4 UHP:start SURGE:start
volume UH V=0.004 z=1.5 UHP:end
)";
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.17g", pR);
  return s + "reservoir R SURGE:end p=" + buf + " T=300\n";
}

STDG_TEST(closed_shape_rank) {
  auto& m = m1_root();
  const auto nw = build(closed_shape_net(m.p_J()));
  Net nt(nw, euler::ideal_gas{gam_gas}, gas_options());
  steady::NetworkSteadyOptions opt;
  opt.temperature = temperature;
  opt.temperature_operation_count = temperature_ops;
  opt.stagnant = {{"UHP/UH", {pipe_index(nw, "UHP")}, {nt.node_index("UH")}, 315.0},
                  {"SURGE", {pipe_index(nw, "SURGE")}, {}, 300.0}};
  const Sys sys(nt, opt);
  // The state: every pipe and node of the closed shape from the root of the test shape.
  std::vector<real> w(static_cast<std::size_t>(sys.size()));
  for (std::size_t p = 0; p < nt.num_pipes(); ++p) {
    const std::size_t q = pipe_index(m.nw, nw.pipes[p].name);
    const std::size_t len = static_cast<std::size_t>(nt.pipe(p).elements()) * 3 * (N + 1);
    std::copy_n(m.w.begin() + static_cast<std::ptrdiff_t>(m.sys.pipe_offset(q)), len,
                w.begin() + static_cast<std::ptrdiff_t>(sys.pipe_offset(p)));
  }
  for (std::size_t j = 0; j < nt.nodes().size(); ++j)
    if (sys.node_offset(j) != Sys::npos) {
      const std::size_t k = m.nt.node_index(nt.node(j).name);
      w[sys.node_offset(j)] = m.w[m.sys.node_offset(k)];
      w[sys.node_offset(j) + 1] = m.w[m.sys.node_offset(k) + 1];
    }
  steady::SteadyDriver drv(ctx(), sys);
  const real s = drv.scaled_residual(w);
  const auto rk = steady_test::checked_rank(drv, w);
  std::printf("  closed shape (%td unknowns): solved-system max |G|/(gamma_n T) at the state %.3e\n", sys.size(), s);
  print_rank("closed shape, both replaced", rk);
  print_mode("of the closed shape", nw, nt, sys, rk);
  STDG_CHECK(s <= 1);  // a root to rounding
  STDG_CHECK(rk.evaluated);
  if (rk.deficient) {
    // The mode, by its share of |v_min|^2 (D17-scaled unknowns): the ring (P1, P2, PU, J) by
    // component, and the branches.
    std::array<real, 3> ring{};
    real branches = 0, total = 0;
    for (std::size_t i = 0; i < w.size(); ++i) {
      const real v2 = rk.singular_vector[i] * rk.singular_vector[i];
      total += v2;
      const std::string nm = unknown_name(nw, nt, sys, i);
      const bool ring_pipe = nm.rfind("P1 ", 0) == 0 || nm.rfind("P2 ", 0) == 0;
      const bool ring_node = nm.rfind("PU ", 0) == 0 || nm.rfind("J ", 0) == 0;
      if (ring_pipe) ring[static_cast<std::size_t>(nm[nm.find(" c") + 2] - '0')] += v2;
      else if (ring_node) ring[nm.back() == 'o' ? 0 : 2] += v2;  // "rho" or "E"
      else branches += v2;
    }
    std::printf("  deficient; share of |v_min|^2: ring mass %.6f, ring momentum %.6f, ring energy %.6f, branches "
                "%.3e\n",
                ring[0] / total, ring[1] / total, ring[2] / total, branches / total);
    // The mode: the density of the ring at fixed energy per volume, i.e. at fixed pressure, so
    // the temperature of the ring (with the momentum that keeps rho u^2, the loss balance of
    // dp, fixed); the branches do not take part.
    STDG_CHECK((ring[0] + ring[1]) / total > 0.99);
    STDG_CHECK(ring[0] > ring[1]);
    STDG_CHECK(branches / total < 1e-6);
  } else {
    // Regular: the argument is wrong, and test (b) runs on the closed shape (ADR 0084 §1).
    const auto c = drv.probe(w);
    std::printf("  regular: test (b) on the closed shape %s, s %.3e\n", steady::to_string(c.status),
                c.max_scaled_residual);
    STDG_CHECK(c.status == steady::Status::certified);
  }
}

// (c) not_certified: a perturbed state (probe), and a flowing pipe declared stagnant: the
// replaced system has a certified root, the unmodified residual is at round-off there, and only
// the stagnation bound rejects the state (ADR 0070 §6, ADR 0082 §8).
STDG_TEST(not_certified_paths) {
  Ring r;
  auto b = ring_borders(r.nt, r.sys, r.w);
  std::vector<real> w = r.w;
  {
    steady::SteadyDriver drv(ctx(), r.sys, b);
    const auto rep = drv.continuation(w);
    STDG_CHECK(rep.status == steady::Status::certified);
    std::vector<real> wp = w;
    for (std::size_t i = 0; i < wp.size(); i += 5) wp[i] *= 1 + 1e-6;
    const auto c = drv.probe(wp);
    std::printf("  perturbed state: %s, max |G|/(gamma_n T) %.3e\n", steady::to_string(c.status), c.max_scaled_residual);
    STDG_CHECK(c.status == steady::Status::not_certified);
  }
  {
    // P2 declared stagnant at the temperature it has at the certified root: the replaced
    // system has (to round-off) the same root, the unmodified residual is at round-off there,
    // and only the stagnation check of ADR 0070 §6 rejects the state.
    const auto q = r.sys.point(w, 1, 1, 0.0);
    const real A = 0.02, rhoP = q[0] / A, rhoe = q[2] / A - 0.5 * q[1] * q[1] / (q[0] * A);
    steady::NetworkSteadyOptions opt;
    opt.temperature = temperature;
    opt.temperature_operation_count = temperature_ops;
    opt.stagnant = {{"P2 (flowing)", {1}, {}, temperature(rhoP, rhoe)[0]}};
    Sys wrong(r.nt, opt);
    std::vector<real> v = w;
    // The energy total is not an invariant of the replaced system (P2 fixes the enthalpy); the
    // mass border stays.
    std::vector<steady::Border> bm{b[0]};
    steady::SteadyDriver drv(ctx(), wrong, bm);
    const auto rep = drv.continuation(v);
    std::printf("  P2 declared stagnant at %.6f K: replaced system %s\n", opt.stagnant[0].temperature,
                steady::to_string(rep.status));
    STDG_CHECK(rep.status == steady::Status::certified);
    // (a) on the unmodified residual with both borders; (b) to (d) on the solved system with
    // its own border and multiplier.
    // The energy total at v is set by the declared P2 temperature, not by the level of the
    // start: the unmodified system's borders are taken at v (the closed ring has a root for
    // every mass and energy total, T8 Prop. 3.2).
    const auto bv = ring_borders(r.nt, r.sys, v);
    const auto nc = wrong.certify(ctx(), v, bv, {}, {}, bm, drv.multipliers());
    print_certificate(nc);
    STDG_CHECK(nc.certificate.status == steady::Status::not_certified);
    STDG_CHECK(nc.certificate.calls == 1);
    // ADR 0082 §8: by test (d) alone.
    STDG_CHECK(nc.unmodified.status == steady::Status::certified);
    STDG_CHECK(nc.solved.status == steady::Status::certified);
    STDG_CHECK(nc.rank_regular);
    STDG_CHECK(nc.stagnation.available() && !nc.stagnation.stagnant());
  }
}

// null (D48): "not available". A state at which the network residual is not defined (a
// negative node density, D19) has no scaled residual: the certificate is not_certified and the
// results file writes max_scaled_residual null; a run without a null transient writes
// null_transient null.
STDG_TEST(null_path) {
  Ring r;
  auto b = ring_borders(r.nt, r.sys, r.w);
  std::vector<real> w = r.w;
  w[r.sys.node_offset(r.nt.node_index("J"))] = -1.0;  // test input: rho_J < 0
  const auto c = r.sys.certify(ctx(), w, b).certificate;
  std::printf("  inadmissible state: %s, calls %ld, max_scaled_residual %g; %s\n", steady::to_string(c.status), c.calls,
              c.max_scaled_residual, c.message.c_str());
  STDG_CHECK(c.status == steady::Status::not_certified && c.calls == 0);
  steady::Evidence ev;
  ev.gate = "M1";
  ev.certificate = c;
  ev.outcome = c.status;
  const std::string js = steady::to_json(ev);
  STDG_CHECK(js.find("\"status\": \"not_certified\"") != std::string::npos);
  STDG_CHECK(js.find("\"max_scaled_residual\": null") != std::string::npos);
  STDG_CHECK(js.find("\"null_transient\": null") != std::string::npos);
}

// Parameter column of a port loss coefficient (EulerNetwork::loss_derivative, T_0 rows) against
// the difference of residuals at neighbouring K, all on one network: K is set by
// EulerNetwork::set_port_loss through network_loss_setter (D83, ADR 0083 §4). The evaluations
// change neither the network clock nor its star statistics (set_slab_start, ADR 0083 §1).
STDG_TEST(loss_parameter_column) {
  Ring r;
  // Connection of P1:end at J.
  std::size_t conn = 0;
  for (const auto& pt : r.nt.node(r.nt.node_index("J")).ports)
    if (pt.pipe == 0) conn = pt.connection;
  const auto k_file = r.nt.port_loss(conn);
  STDG_CHECK(k_file[0] == 0.6 && k_file[1] == 0.6);
  steady::NetworkSteadyOptions opt;
  opt.set_parameters = steady::network_loss_setter(r.nt, {conn});
  // Both K of "k=": column of k_in (P1 flows into J) plus k_out (zero here).
  opt.columns = {steady::network_loss_column(r.nt, conn)};
  const Sys sys(r.nt, opt);
  const std::vector<real> w = r.w;
  const auto n = w.size();
  const real k0 = 0.6, h = 1e-4;
  const real t0 = r.nt.time();
  const auto st0 = r.nt.star_statistics();
  std::vector<real> c(n);
  const std::vector<real> th0{k0};
  sys.parameter_jacobian(w, th0, 0, c);
  std::vector<std::vector<real>> G(4, std::vector<real>(n));
  const std::array<real, 4> ks{k0 - 2 * h, k0 - h, k0 + h, k0 + 2 * h};
  for (std::size_t i = 0; i < 4; ++i) {
    const std::vector<real> th{ks[i]};
    sys.residual(w, th, G[i]);
    STDG_CHECK(r.nt.port_loss(conn)[0] == ks[i] && r.nt.port_loss(conn)[1] == ks[i]);
  }
  std::printf("  clock %.3g -> %.3g; star sign changes %ld -> %ld\n", t0, r.nt.time(), st0.sign_changes,
              r.nt.star_statistics().sign_changes);
  STDG_CHECK(r.nt.time() == t0);
  STDG_CHECK(r.nt.star_statistics().sign_changes == st0.sign_changes);
  r.nt.set_port_loss(conn, k0, k0);
  const Sys plain(r.nt);
  // Uncertainty of the fourth-order difference D4: its difference from the second-order one
  // (truncation) plus the rounding of the stencil, (1 + 8 + 8 + 1) / 12 gamma_n T_i / h.
  const auto Tg = term_sizes(plain, w);
  const real g = solver::rounding_bound(plain.operation_count());
  real worst = 0, mag = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const real d4 = (G[0][i] - 8 * G[1][i] + 8 * G[2][i] - G[3][i]) / (12 * h);
    const real d2 = (G[2][i] - G[1][i]) / (2 * h);
    const real bound = std::abs(d4 - d2) + 1.5 * g * Tg[i] / h;
    const real err = std::abs(d4 - c[i]);
    if (err > 0) worst = std::max(worst, bound > 0 ? err / bound : std::numeric_limits<real>::infinity());
    mag = std::max(mag, std::abs(c[i]));
  }
  std::printf("  loss column: max |dG/dk| %.3e, max |column - difference| / uncertainty %.3e\n", mag, worst);
  STDG_CHECK(mag > 0);
  STDG_CHECK(worst <= 1);
}

// The constructor rejects time-dependent boundary data and unsupported nodes.
STDG_TEST(rejected_inputs) {
  std::string s(ring_net);
  s.replace(s.find("dp=500"), 6, "dp=ramp(0,1,0,500)");
  bool threw = false;
  try {
    const auto nw = build(s);
    Net nt(nw, euler::ideal_gas{gam_gas});
    Sys sys(nt);
  } catch (const std::exception& e) {
    threw = true;
    std::printf("  time-dependent dp: %s\n", e.what());
  }
  STDG_CHECK(threw);
}

// (d) ADR 0085 §1: the T-junction of test_jct_split (PR #150) with a volume node J (V = 0.01),
// solved by the continuation of NetworkSteady and certified, against the closed form of the
// junction relations in tests/common/tee_closed_form.hpp (ADR 0085 §3: one header with
// tests/jct/test_jct_split.cpp, #179), solved independently of the junction code.
// test_jct_split states them for direct junctions (V = 0); with a volume node at rest the same
// relations hold at the root (h_J = H, p_J the node pressure).
namespace tee {

using tee_closed_form::ex;
using tee_closed_form::Uniform;

struct ClosedForm {
  std::map<std::string, Uniform> pipe;
  real pJ = 0, H = 0;
};

ClosedForm closed_form() {
  const auto c = tee_closed_form::tee();
  return {c.pipe, c.pJ.at("J"), c.H};
}

// The network of test_jct_split with J a volume node (V=0.01).
const char* net_text = R"(stdg-net 1
gravity 0 0 0
pipe A
  point 0 0 0
  point 1 0 0
  area const 0.1
  degree 2
  elements 2
endpipe
pipe B
  point 1 0 0
  point 2 0 0
  area const 0.06
  degree 2
  elements 2
endpipe
pipe C
  point 1 0 0
  point 1 1 0
  area const 0.05
  degree 2
  elements 2
endpipe
reservoir R A:start p=1.05e5 T=300
junction J V=0.01 A:end k_in=0.5 B:start k_out=1.0 C:start k_out=2.0
outflow OB B:end p=1.0e5 T=300
outflow OC C:end p=1.01e5 T=300
)";

}  // namespace tee

STDG_TEST(tee_junction_against_closed_form) {
  const auto cf = tee::closed_form();
  const auto nw = build(tee::net_text);
  Net nt(nw, euler::ideal_gas{gam_gas}, gas_options());
  const Sys sys(nt);
  const euler::ideal_gas eos{gam_gas};
  // Closed-form state in the unknowns of sys.
  nt.set_initial(
      [&](std::size_t p, real, const dg::svec<2>& a) {
        const auto& s = cf.pipe.at(nw.pipes[p].name);
        return euler::to_conservative(eos, s.rho, s.u, s.p, a[0]);
      },
      [&](std::size_t) { return std::array<real, 2>{tee::ex * cf.pJ / cf.H, cf.pJ}; });
  const std::vector<real> wcf = start_w(nt, sys);
  // Start: uniform 1 bar, 300 K, every pipe at half its closed-form velocity.
  {
    const real rho = p0 / (R_gas * 300);
    nt.set_initial(
        [&](std::size_t p, real, const dg::svec<2>& a) {
          return euler::to_conservative(eos, rho, 0.5 * cf.pipe.at(nw.pipes[p].name).u, p0, a[0]);
        },
        [&](std::size_t) { return std::array<real, 2>{rho, p0}; });
  }
  std::vector<real> w = start_w(nt, sys);
  steady::SteadyDriver drv(ctx(), sys);
  const auto rep = drv.continuation(w);
  std::printf("  continuation: %s, %ld pseudo steps (%ld rejected), Newton %ld, Krylov %ld; certificate %s in %ld "
              "solves, max |G|/(gamma_n T) %.3f\n",
              steady::to_string(rep.status), rep.pseudo_steps, rep.rejected_steps, rep.counts.newton, rep.counts.krylov,
              steady::to_string(rep.certificate.status), rep.certificate.calls, rep.certificate.max_scaled_residual);
  STDG_CHECK(rep.status == steady::Status::certified);
  const auto nc = sys.certify(ctx(), w);
  STDG_CHECK(nc.certificate.status == steady::Status::certified);
  const auto rk = steady_test::checked_rank(drv, w);
  print_rank("(T-junction)", rk);
  STDG_CHECK(rk.evaluated && !rk.deficient && !rk.pivot_failure);
  // The first-order bound of ADR 0082 §4 / ADR 0085 §1: every D17-scaled unknown within
  // sqrt(n) gamma_n (1 + s) / sigma_min of the exact root, s the scaled residual at w.
  const real s = drv.scaled_residual(w);
  const auto n = w.size();
  const real rel = std::sqrt(static_cast<real>(n)) * rk.gamma_n * (1 + s) / rk.sigma_min;
  std::vector<real> Um(n);
  sys.magnitude(w, Um);
  real worst = 0;
  std::size_t at = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const real d = std::abs(w[i] - wcf[i]) / (rel * Um[i]);
    if (d > worst) {
      worst = d;
      at = i;
    }
  }
  std::printf("  bound: sqrt(n) gamma_n (1 + s) / sigma_min = %.3e (n %zu, s %.3e, sigma_min %.3e, gamma_n %.3e)\n", rel,
              n, s, rk.sigma_min, rk.gamma_n);
  std::printf("  max |w - w_closed form| / (bound U) %.3e at %s (|dw| %.3e, U %.3e)\n", worst,
              unknown_name(nw, nt, sys, at).c_str(), std::abs(w[at] - wcf[at]), Um[at]);
  // Per quantity: mid-element mass flux of every pipe and p_J.
  for (std::size_t p = 0; p < nt.num_pipes(); ++p) {
    const auto& c = cf.pipe.at(nw.pipes[p].name);
    const auto q = sys.point(w, p, 0, 0.0);
    const real A = nw.pipes[p].mesh.area.front();
    std::printf("  %s: rho u closed form %.12e, NetworkSteady %.12e (relative %.2e)\n", nw.pipes[p].name.c_str(),
                c.rho * c.u, q[1] / A, std::abs(q[1] / A - c.rho * c.u) / (c.rho * c.u));
  }
  const real pJ = (gam_gas - 1) * w[sys.node_offset(nt.node_index("J")) + 1];
  std::printf("  p_J closed form %.9f Pa, NetworkSteady %.9f Pa (relative %.2e)\n", cf.pJ, pJ,
              std::abs(pJ - cf.pJ) / cf.pJ);
  STDG_CHECK(worst <= 1);

  // Null transient at the initial guess (T8 Prop. 5.3).
  sys.load(w);
  jct::NetworkStepper<Net> st(ctx(), nt);
  std::vector<real> U;
  long slabs = 0, returns = 0;
  for (int k = 0; k < 10; ++k) {
    const auto rr = st.step(0.01, U);
    STDG_CHECK(rr.converged());
    if (!rr.converged()) break;
    ++slabs;
    returns += rr.stats.initial_guess_returns;
  }
  std::printf("  null transient: %ld slabs of 0.01 s, %ld returns at the initial guess\n", slabs, returns);
  STDG_CHECK(slabs == 10 && returns == slabs);
}

int main() { return stdg::test::run_all(); }
