// Steady residual of a pipe network, steady::NetworkSteady (WP-NSS, issue #168; ADR 0068 §5,
// ADR 0070). Ideal-gas Euler pipes (dg::EulerLaw, no sources: the sources of P1 are not there
// yet), volume nodes, the pump placeholder with a constant pressure rise, port form losses.
//
//  (a) Ring PU -> P1 -> J -> P2 -> PU, closed, no gravity: the mass and energy borders of T8
//      Prop. 3.2 (both invariants verified), the exact steady Jacobian against differences,
//      Algorithm 4.8 from a state with flow to a certified state, and the junction relations of
//      that state (uniform pipes, stagnation enthalpy uniform, pump rise = the two port losses).
//  (b) The M1 shape of ADR 0070, with gravity: the ring with a feed (massflow in) and a bleed
//      (massflow out), a vertical dead-end stub UHP to the volume UH, and a surge line SURGE to
//      a reservoir, the only pressure boundary. The rank of the D17-scaled steady Jacobian is
//      MEASURED with and without the replacement of the stagnant energy rows; the state is
//      certified on the unmodified residual; the stagnation check of §6; the null transient
//      (jct::NetworkStepper) returns at the initial guess in every slab.
//  (c) not_certified: a perturbed state, and a flowing pipe declared stagnant (ADR 0070 §6).
//      null: a run without a certificate solve writes max_scaled_residual null (D48).
//  Cost per residual and per Jacobian is reported (ADR 0068 §1).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "stdg/jct/jct.hpp"
#include "stdg/net/parse.hpp"
#include "stdg/solver/scaling.hpp"
#include "stdg/steady/evidence.hpp"
#include "stdg/steady/network_steady.hpp"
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

/// D17 term size T_i = |J| U of every row, maximized over its residual field (the round-off
/// level of row i is gamma_n T_i).
std::vector<real> term_sizes(const steady::SteadySystem& sys, std::span<const real> w) {
  const auto n = static_cast<std::size_t>(sys.size());
  precond::NetworkMatrix J(sys.structure());
  sys.jacobian(w, {}, J);
  std::vector<real> Um(n), T(n), Tg(n);
  sys.magnitude(w, Um);
  J.abs_apply(Um, T);
  std::vector<index_t> fld(n);
  sys.residual_fields(fld);
  solver::residual_group_max(T, fld, Tg);
  return Tg;
}

/// max_i |J_ij - D_ij| / uncertainty_ij over all columns: D the fourth-order central difference
/// of the steady residual with step h_j = eps^(1/5) max(|w_j|, U_j), uncertainty its truncation
/// estimate |D_h - D_2h| plus the rounding of the stencil 1.5 gamma_n T_i / h (T_i = |J| U
/// maximized over the residual field of row i). The Jacobian agrees when the result is <= 1.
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
  const auto rk = drv.rank_check(w);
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

// (b) The ADR 0070 shape. MEASURED: the rank of the D17-scaled steady Jacobian at the certified
// state with the replacement (must be regular, ADR 0070 §5) and without it (T8 Prop. 3.4).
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
  static steady::NetworkSteadyOptions options(const Net& nt, bool surge) {
    steady::NetworkSteadyOptions opt;
    opt.temperature = temperature;
    opt.temperature_operation_count = temperature_ops;
    opt.stagnant = {{"UHP/UH", {4}, {nt.node_index("UH")}, 315.0}};
    if (surge) opt.stagnant.push_back({"SURGE", {5}, {}, 300.0});
    return opt;
  }
  M1Shape(bool surge, real pR)
      : nw(build(m1_shape_net(surge, pR))), nt(nw, euler::ideal_gas{gam_gas}, gas_options()),
        sys(nt, options(nt, surge)), plain(nt) {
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
                "%ld; certificate of the solved system %s\n",
                nt.num_pipes(), steady::to_string(rep.status), rep.pseudo_steps, rep.rejected_steps, rep.counts.newton,
                rep.counts.krylov, rep.counts.residuals, steady::to_string(rep.certificate.status));
  }
  [[nodiscard]] real p_J() const { return (gam_gas - 1) * w[sys.node_offset(nt.node_index("J")) + 1]; }
};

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
    report_cost("M1 shape, 6 pipes", m.sys, w2);
  }
  M1Shape s1(false, 0);
  s1.solve();
  STDG_CHECK(s1.rep.status == steady::Status::certified);
  const real pR = s1.p_J();
  std::printf("  stage 1: p_J %.17g Pa\n", pR);
  M1Shape m(true, pR);
  m.solve();
  STDG_CHECK(m.rep.status == steady::Status::certified);
  auto& w = m.w;

  // ADR 0070 §5: measured.
  steady::SteadyDriver drv(ctx(), m.sys);
  const auto r1 = drv.rank_check(w);
  print_rank("with the replacement", r1);
  steady::SteadyDriver drv0(ctx(), m.plain);
  const auto r0 = drv0.rank_check(w);
  print_rank("without it (as drawn)", r0);
  std::printf("  v_min without the replacement, largest components:");
  for (const auto i : r0.largest_components) {
    const auto iu = static_cast<std::size_t>(i);
    std::string where = "?";
    for (std::size_t p = 0; p < m.nt.num_pipes(); ++p) {
      const std::size_t o = m.sys.pipe_offset(p), len = static_cast<std::size_t>(m.nt.pipe(p).elements()) * 3 * (N + 1);
      if (iu >= o && iu < o + len) {
        const std::size_t rel = iu - o;
        where = m.nw.pipes[p].name + " e" + std::to_string(rel / (3 * (N + 1))) + " c" +
                std::to_string((rel / (N + 1)) % 3) + " a" + std::to_string(rel % (N + 1));
      }
    }
    for (std::size_t j = 0; j < m.nt.nodes().size(); ++j)
      if (m.sys.node_offset(j) != Sys::npos && (iu == m.sys.node_offset(j) || iu == m.sys.node_offset(j) + 1))
        where = m.nt.node(j).name + (iu == m.sys.node_offset(j) ? " rho" : " E");
    std::printf(" %s (%.3f)", where.c_str(), r0.singular_vector[iu]);
  }
  std::printf("\n");
  STDG_CHECK(r1.evaluated && !r1.deficient && !r1.pivot_failure);
  STDG_CHECK(r0.evaluated && r0.deficient);
  // Each branch on its own: with only one of the two replaced the system is still singular.
  for (const std::size_t only : {0u, 1u}) {
    auto o = M1Shape::options(m.nt, true);
    o.stagnant = {o.stagnant[only]};
    const Sys part(m.nt, o);
    steady::SteadyDriver dp_(ctx(), part);
    const auto rp = dp_.rank_check(w);
    const std::string what = "with only " + o.stagnant[0].id + " replaced";
    print_rank(what.c_str(), rp);
    STDG_CHECK(rp.evaluated && rp.deficient);
  }

  // ADR 0070 §4 to §6: certificate on the unmodified residual, rank of the solved system,
  // stagnation.
  const auto nc = m.sys.certify(ctx(), w);
  std::printf("  certificate on the unmodified residual: %s in %ld solves, max |G|/(gamma_n T) %.3f; %s\n",
              steady::to_string(nc.certificate.status), nc.certificate.calls, nc.certificate.max_scaled_residual,
              nc.certificate.message.c_str());
  std::printf("  stagnation bound factor %.3e (gamma_n %.3e, sigma_min %.3e)\n", nc.stagnation.factor,
              nc.stagnation.gamma_n, nc.rank.sigma_min);
  for (const auto& b : nc.stagnation.branches)
    std::printf("  stagnation %-7s max |u| %.3e m/s, max |q1| / bound %.3e\n", b.id.c_str(), b.max_velocity,
                b.max_scaled_velocity);
  STDG_CHECK(nc.certificate.status == steady::Status::certified);
  STDG_CHECK(nc.stagnation.stagnant());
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
  }

  // Null transient (ADR 0070 §4: the unmodified transient model): every slab returns at the
  // initial guess (T8 Prop. 5.3).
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

// (c) not_certified: a perturbed state (probe), and a flowing pipe declared stagnant: the
// replaced system has a certified root, the unmodified residual there is not at round-off or
// the branch carries flow, and the state is not_certified (ADR 0070 §4, §6).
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
    const auto nc = wrong.certify(ctx(), v, b, {}, {});
    std::printf("  certificate: %s (%s); P2 max |u| %.3e m/s, scaled %.3e\n", steady::to_string(nc.certificate.status),
                nc.certificate.message.c_str(), nc.stagnation.branches[0].max_velocity,
                nc.stagnation.branches[0].max_scaled_velocity);
    STDG_CHECK(nc.certificate.status == steady::Status::not_certified);
    STDG_CHECK(nc.certificate.calls >= 1);
    STDG_CHECK(!nc.stagnation.stagnant());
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
// the difference of two networks whose files differ only in that coefficient.
STDG_TEST(loss_parameter_column) {
  auto text_k = [](real k) {
    std::string s(ring_net);
    const auto at = s.find("k=0.6");
    s.replace(at, 5, "k=" + std::to_string(k));
    return s;
  };
  const real k0 = 0.6, h = 1e-4;
  std::vector<std::unique_ptr<net::Network>> nws;
  std::vector<std::unique_ptr<Net>> nets;
  std::vector<std::unique_ptr<Sys>> syss;
  for (const real k : {k0 - 2 * h, k0 - h, k0 + h, k0 + 2 * h, k0}) {
    nws.push_back(std::make_unique<net::Network>(build(text_k(k))));
    nets.push_back(std::make_unique<Net>(*nws.back(), euler::ideal_gas{gam_gas}));
    start_state(*nets.back(), {25.0, 25.0});
  }
  // Connection of P1:end at J.
  std::size_t conn = 0;
  const auto& J = nets.back()->node(nets.back()->node_index("J"));
  for (const auto& pt : J.ports)
    if (pt.pipe == 0) conn = pt.connection;
  steady::NetworkSteadyOptions opt;
  // Both K of "k=": column of k_in (P1 flows into J) plus k_out (zero here).
  opt.columns = {steady::network_loss_column(*nets.back(), conn, false),
                 steady::network_loss_column(*nets.back(), conn, true)};
  for (std::size_t i = 0; i < 4; ++i) syss.push_back(std::make_unique<Sys>(*nets[i]));
  syss.push_back(std::make_unique<Sys>(*nets.back(), opt));
  const std::vector<real> w = start_w(*nets.back(), *syss.back());
  const auto n = w.size();
  std::vector<real> c_in(n), c_out(n);
  syss.back()->parameter_jacobian(w, {}, 0, c_in);
  syss.back()->parameter_jacobian(w, {}, 1, c_out);
  std::vector<std::vector<real>> G(4, std::vector<real>(n));
  for (std::size_t i = 0; i < 4; ++i) syss[i]->residual(w, {}, G[i]);
  // Uncertainty of the fourth-order difference D4: its difference from the second-order one
  // (truncation) plus the rounding of the stencil, (1 + 8 + 8 + 1) / 12 gamma_n T_i / h.
  const auto Tg = term_sizes(*syss.back(), w);
  const real g = solver::rounding_bound(syss.back()->operation_count());
  real worst = 0, mag = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const real d4 = (G[0][i] - 8 * G[1][i] + 8 * G[2][i] - G[3][i]) / (12 * h);
    const real d2 = (G[2][i] - G[1][i]) / (2 * h);
    const real bound = std::abs(d4 - d2) + 1.5 * g * Tg[i] / h;
    const real err = std::abs(d4 - (c_in[i] + c_out[i]));
    if (err > 0) worst = std::max(worst, bound > 0 ? err / bound : std::numeric_limits<real>::infinity());
    mag = std::max(mag, std::abs(c_in[i]));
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

int main() { return stdg::test::run_all(); }
