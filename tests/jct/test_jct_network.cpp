// Network residual of SystemSlab pipes with junctions and volume nodes (WP-JCT, issue #87):
// exact Jacobian blocks against differences of the residual, conservation of mass and energy
// over the network to round-off at every state (T6 Prop 4.2), the status channel (D19), the
// multiplicity identity (n tubes by multiplicity = n explicit tubes), the D33 loss derivative,
// the D83 accessors set_slab_start and set_port_loss.

#include <algorithm>
#include <bit>
#include <cstdint>
#include <memory>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "jct_cases.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace jct_test;

namespace {

constexpr std::size_t N = 2;
using Net = jct::EulerNetwork<euler::ideal_gas, N>;

// Closed network without gravity: loop V1 -> P1 -> J (junction, V=) -> P2 -> V2 -> P4 -> V3 -> P5 ->
// V1, branch J -> P3 -> V3, closed stub P6 at V2. Area changes at every node, form losses.
const char* closed_net = R"(stdg-net 1
gravity 0 0 0
pipe P1
  point 0 0 0
  point 1 0 0
  area const 0.5
  degree 2
  elements 3
endpipe
pipe P2
  point 1 0 0
  point 2 0 0
  area linear 0.3 0.25
  degree 2
  elements 2
endpipe
pipe P3
  point 1 0 0
  point 1 1 0
  area const 0.2
  degree 2
  elements 2
endpipe
pipe P4
  point 2 0 0
  point 2 1 0
  area const 0.4
  degree 2
  elements 3
endpipe
pipe P5
  point 2 1 0
  point 0 1 0
  point 0 0 0
  corner 1
  area const 0.35
  degree 2
  elements 4
endpipe
pipe P6
  point 2 0 0
  point 2.5 0 0
  area const 0.1
  degree 2
  elements 2
endpipe
volume V1 V=0.2 P5:end k_in=0.3 P1:start k_out=0.5
junction J V=0.1 P1:end P2:start k=0.2 P3:start k_in=0.4 k_out=0.7
volume V2 V=0.3 P2:end P4:start P6:start
volume V3 V=0.25 P3:end P4:end k=1.1 P5:start
wall W P6:end
)";

// Open network with gravity and every component: reservoir open end, massflow inlet, pump
// placeholder (a volume node), direct junction (V = 0, NetworkOptions::direct_junctions), volume
// nodes at offset elevations, critical-flow junction.
const char* open_net = R"(stdg-net 1
gravity 0 0 -9.80665
pipe A
  point 0 0 0
  point 1 0 0.5
  area const 0.5
  degree 2
  elements 2
endpipe
pipe B
  point 1 0 0.5
  point 2 0 0.5
  area const 0.3
  degree 2
  elements 2
endpipe
pipe C
  point 2 0 0.5
  point 3 0 0.5
  area const 0.3
  degree 2
  elements 2
endpipe
pipe D
  point 3 0 0.5
  point 3 0 -0.5
  area const 0.25
  degree 2
  elements 2
endpipe
pipe F
  point 3 0 0.5
  point 4 0 0.5
  area const 0.2
  degree 2
  elements 2
endpipe
pipe G
  point 0 1 0
  point 0 0 0
  area const 0.15
  degree 2
  elements 2
endpipe
reservoir R A:start p=1.02e5 T=300
volume V1 V=0.2 z=0.6 A:end k_in=0.3 B:start k_out=0.5 G:end
pump PU V=0.05 B:end C:start dp=2000
junction J C:end D:start k=0.2 F:start
massflow M D:end mdot=-0.3 T=290
volume V2 V=0.3 z=0.4 F:end
massflow M2 G:start mdot=3 T=310
)";

real rho_of_T(real p, real T) { return p / (287.0 * T); }

/// A smooth state with flow, plus random coefficient noise; node and star unknowns near it.
std::vector<real> random_state(Net& nt, unsigned seed, real noise, bool vary_by_pipe = true) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<real> U(-1, 1);
  const euler::ideal_gas eos{1.4};
  nt.set_initial(
      [&](std::size_t pipe, real s, const dg::svec<2>& a) {
        const real p = vary_by_pipe ? static_cast<real>(pipe) : 0;
        const real rho = 1.2 * (1 + 0.05 * std::sin(2 * s + p));
        // Flow along +s everywhere, |u| >= 17 m/s: no port velocity near the upwind switch
        // u* = 0 within the difference steps of jacobian_error (the residual has a kink there).
        const real u = 25 + 8 * std::cos(s + 0.3 * p);
        const real pr = 1e5 * (1 + 0.02 * std::cos(3 * s + p));
        return euler::to_conservative(eos, rho, u, pr, a[0]);
      },
      [&](std::size_t j) { return std::array<real, 2>{1.18 + 0.01 * static_cast<real>(j), 1.01e5}; });
  std::vector<real> X(nt.size()), M(nt.size());
  nt.set_dt(2e-3);
  nt.initial_guess(X);
  nt.magnitude(M);
  for (std::size_t i = 0; i < X.size(); ++i) X[i] += noise * U(gen) * (std::abs(X[i]) > 0 ? std::abs(X[i]) : M[i]) * 0.1;
  return X;
}

std::vector<std::size_t> all_columns(std::size_t n) {
  std::vector<std::size_t> c(n);
  for (std::size_t i = 0; i < n; ++i) c[i] = i;
  return c;
}

}  // namespace

STDG_TEST(jacobian_closed_network) {
  const auto net = build(closed_net);
  Net nt(net, euler::ideal_gas{1.4});
  const auto X = random_state(nt, 1, 0.05);
  std::vector<real> M(nt.size());
  nt.magnitude(M);
  const real e = jacobian_error(nt, X, all_columns(nt.size()), M);
  std::printf("  closed network (%zu unknowns): |J - D| / uncertainty(D) %.2e\n", nt.size(), e);
  STDG_CHECK(e <= 1);
}

STDG_TEST(jacobian_open_network_all_components) {
  const auto net = build(open_net);
  jct::NetworkOptions opt;
  opt.density_from_temperature = rho_of_T;
  opt.massflow_density = [](real T) { return rho_of_T(1e5, T); };
  auto gc = std::make_shared<jct::ChebyshevSurface>(jct::ChebyshevSurface::interpolate(
      [](real p0, real h0) {
        const real g = 1.4, rho0 = g * p0 / ((g - 1) * h0), c0 = std::sqrt((g - 1) * h0);
        return rho0 * c0 * std::pow(2 / (g + 1), (g + 1) / (2 * (g - 1)));
      },
      5e4, 2e5, 2e5, 5e5, 10, 10));
  opt.critical_flow.push_back({"V2", 0.01, 0.7, gc, [](real) { return 0.5e5; }, [](real) { return 1.0; }});
  opt.direct_junctions = true;
  Net nt(net, euler::ideal_gas{1.4}, opt);
  STDG_CHECK(nt.node(nt.node_index("PU")).model == jct::NodeModel::pump);
  STDG_CHECK(nt.node(nt.node_index("J")).model == jct::NodeModel::direct);
  STDG_CHECK(nt.node(nt.node_index("R")).model == jct::NodeModel::open_end);
  auto X = random_state(nt, 2, 0.05);
  // Mass flux of the critical-flow junction away from its donor switch at g = 0.
  const auto& v2 = nt.node(nt.node_index("V2"));
  for (std::size_t k = 0; k < Net::n1; ++k) X[v2.offset + v2.cfj[0].off + k] = 100.0 + 10.0 * static_cast<real>(k);
  std::vector<real> M(nt.size());
  nt.magnitude(M);
  const real e = jacobian_error(nt, X, all_columns(nt.size()), M);
  std::printf("  open network (%zu unknowns, gravity, pump, open end, massflow, critical flow): %.2e\n", nt.size(), e);
  STDG_CHECK(e <= 1);
  // Open-end sonic branch and reverse flow: reservoir far below and above.
}

STDG_TEST(conservation_closed_network) {
  const auto net = build(closed_net);
  Net nt(net, euler::ideal_gas{1.4});
  // Round-off bound of the totals (D17): gamma_n with n the operation count of a residual entry.
  const real gamma = solver::rounding_bound(static_cast<long>(Net::operation_count()));
  for (unsigned seed = 3; seed < 6; ++seed) {
    const auto X = random_state(nt, seed, 0.1);
    std::vector<real> R(nt.size());
    nt.residual(X, R);
    const auto rt = nt.residual_totals(X, R);
    const auto before = nt.totals();
    nt.accept(X);
    const auto after = nt.totals();
    const real dm = after[0] - before[0] - rt[0], de = after[1] - before[1] - rt[1];
    std::printf("  seed %u: mass defect %.2e (of %.3e), energy defect %.2e (of %.3e); dmass %.2e\n", seed, dm,
                before[0], de, before[1], after[0] - before[0]);
    STDG_CHECK(std::abs(dm) <= gamma * before[0]);
    STDG_CHECK(std::abs(de) <= gamma * before[1]);
  }
}

STDG_TEST(conservation_open_network_mass) {
  const auto net = build(open_net);
  jct::NetworkOptions opt;
  opt.density_from_temperature = rho_of_T;
  opt.massflow_density = [](real T) { return rho_of_T(1e5, T); };
  auto gc = std::make_shared<jct::ChebyshevSurface>(
      jct::ChebyshevSurface::interpolate([](real p0, real) { return 1e-3 * p0; }, 5e4, 2e5, 2e5, 5e5, 4, 4));
  opt.critical_flow.push_back({"V2", 0.01, 0.7, gc, [](real) { return 0.5e5; }, [](real) { return 1.0; }});
  opt.direct_junctions = true;
  Net nt(net, euler::ideal_gas{1.4}, opt);
  const real gamma = solver::rounding_bound(static_cast<long>(Net::operation_count()));
  const auto X = random_state(nt, 7, 0.1);
  std::vector<real> R(nt.size());
  nt.residual(X, R);
  const auto rt = nt.residual_totals(X, R);
  const auto before = nt.totals();
  nt.accept(X);
  const auto after = nt.totals();
  const real dm = after[0] - before[0] - rt[0];
  std::printf("  open network with gravity: mass defect %.2e (of %.3e; change %.2e)\n", dm, before[0], after[0] - before[0]);
  STDG_CHECK(std::abs(dm) <= gamma * before[0]);
}

STDG_TEST(inadmissible_state_is_reported) {
  const auto net = build(closed_net);
  Net nt(net, euler::ideal_gas{1.4});
  auto X = random_state(nt, 8, 0.0);
  const auto& v1 = nt.node(nt.node_index("V1"));
  X[v1.offset] = -1.0;  // negative node density (D19)
  std::vector<real> R(nt.size());
  bool thrown = false;
  try {
    nt.residual(X, R);
  } catch (const dg::InadmissibleState&) {
    thrown = true;
  }
  STDG_CHECK(thrown);
}

// D33: exact d R / d K of a port loss coefficient against a difference in K.
STDG_TEST(loss_coefficient_derivative) {
  const auto net = build(closed_net);
  Net nt(net, euler::ideal_gas{1.4});
  const auto X = random_state(nt, 9, 0.05);
  const auto& jn = nt.node(nt.node_index("J"));
  const std::size_t conn = jn.ports[2].connection;  // P3:start k_in=0.4 k_out=0.7
  std::vector<real> dkin(nt.size()), dkout(nt.size());
  nt.loss_derivative(X, conn, dkin, dkout);
  // Difference: rebuild with k_in and k_out moved by +-h.
  auto with_k = [&](real ki, real ko) {
    auto spec = net::parse_network(closed_net, "test");
    for (auto& n : spec.nodes)
      if (n.name == "J") {
        n.connections[2].k_in = ki;
        n.connections[2].k_out = ko;
      }
    const auto nw = net::build_network(spec);
    Net n2(nw, euler::ideal_gas{1.4});
    random_state(n2, 9, 0.05);
    std::vector<real> R(n2.size());
    n2.residual(X, R);
    return R;
  };
  // Fourth-order difference in K with its uncertainty, as in jacobian_error: truncation
  // estimate |D_h - D_2h| plus the stencil rounding 1.5 gamma_n T_i / h, T = |J| |U|.
  const real h = std::pow(std::numeric_limits<real>::epsilon(), 0.2);
  const auto r1 = with_k(0.4 + 2 * h, 0.7 + 2 * h), r2 = with_k(0.4 + h, 0.7 + h), r3 = with_k(0.4 - h, 0.7 - h),
             r4 = with_k(0.4 - 2 * h, 0.7 - 2 * h), r0 = with_k(0.4 + 4 * h, 0.7 + 4 * h),
             r5 = with_k(0.4 - 4 * h, 0.7 - 4 * h);
  precond::NetworkMatrix J(nt.structure());
  nt.jacobian(X, J);
  std::vector<real> aX(X.size()), T(X.size());
  for (std::size_t i = 0; i < X.size(); ++i) aX[i] = std::abs(X[i]);
  J.abs_apply(aX, T);
  const real gam = solver::rounding_bound(static_cast<long>(Net::operation_count()));
  real worst = 0, ref = 0, nz = 0;
  for (std::size_t i = 0; i < X.size(); ++i) {
    const real d1 = (-r1[i] + 8 * r2[i] - 8 * r3[i] + r4[i]) / (12 * h);
    const real d2 = (-r0[i] + 8 * r1[i] - 8 * r4[i] + r5[i]) / (24 * h);
    const real exact = dkin[i] + dkout[i];
    ref = std::max(ref, std::abs(exact));
    if (exact != 0) ++nz;
    const real err = std::abs(d1 - exact);
    if (err > 0) worst = std::max(worst, err / (std::abs(d1 - d2) + 1.5 * gam * T[i] / h));
  }
  std::printf("  dR/dK: max |exact - D| / uncertainty(D) %.2e, max |dR/dK| %.2e, %g nonzero rows\n", worst, ref, nz);
  STDG_CHECK(ref > 0 && worst <= 1);
}

// Issue #87: a bundle of n tubes by multiplicity gives the same residual as n explicit tubes
// at the replicated state, row by row.
STDG_TEST(multiplicity_equals_explicit_tubes) {
  auto text = [](bool mult) {
    std::string s = "stdg-net 1\ngravity 0 0 -9.80665\n";
    const int n = mult ? 1 : 3;
    for (int k = 0; k < n; ++k) {
      s += "pipe T" + std::to_string(k) + "\n  point 0 0 0\n  point 0 0 2\n  point 1 0 2\n  corner 1\n";
      s += "  area const 0.1\n  degree 2\n  elements 4\n";
      if (mult) s += "  multiplicity 3\n";
      s += "endpipe\n";
    }
    s += "pipe RET\n  point 1 0 2\n  point 1 0 0\n  point 0 0 0\n  corner 1\n  area const 0.4\n  degree 2\n  elements 3\nendpipe\n";
    s += "volume VA V=0.3 z=0";
    for (int k = 0; k < n; ++k) s += " T" + std::to_string(k) + ":start k_out=0.4";
    s += " RET:end\nvolume VB V=0.2 z=2";
    for (int k = 0; k < n; ++k) s += " T" + std::to_string(k) + ":end k_in=0.9";
    s += " RET:start\n";
    return s;
  };
  const auto nm = build(text(true)), ne = build(text(false));
  Net M(nm, euler::ideal_gas{1.4}), E(ne, euler::ideal_gas{1.4});
  auto XM = random_state(M, 11, 0.05, false);
  random_state(E, 11, 0.0, false);
  // Replicate: tube state x3, node states as they are.
  std::vector<real> XE(E.size());
  auto copy = [](std::span<const real> a, std::span<real> b) { std::copy(a.begin(), a.end(), b.begin()); };
  for (std::size_t k = 0; k < 3; ++k) copy(M.of_pipe(XM, 0), std::span<real>(XE).subspan(E.pipe_offset(k), M.of_pipe(XM, 0).size()));
  copy(M.of_pipe(XM, 1), std::span<real>(XE).subspan(E.pipe_offset(3), M.of_pipe(XM, 1).size()));
  for (std::size_t j = 0; j < 2; ++j) {
    const auto um = M.of_node(XM, j);
    std::copy(um.begin(), um.end(), XE.begin() + static_cast<std::ptrdiff_t>(E.node(j).offset));
  }
  std::vector<real> RM(M.size()), RE(E.size());
  M.residual(XM, RM);
  E.residual(XE, RE);
  real err = 0, ref = 0;
  auto cmp = [&](std::span<const real> a, std::span<const real> b) {
    for (std::size_t i = 0; i < a.size(); ++i) {
      err = std::max(err, std::abs(a[i] - b[i]));
      ref = std::max(ref, std::abs(a[i]));
    }
  };
  for (std::size_t k = 0; k < 3; ++k) cmp(std::span<const real>(RM).subspan(M.pipe_offset(0), M.of_pipe(XM, 0).size()), std::span<const real>(RE).subspan(E.pipe_offset(k), M.of_pipe(XM, 0).size()));
  for (std::size_t j = 0; j < 2; ++j)
    cmp(std::span<const real>(RM).subspan(M.node(j).offset, M.node(j).size),
        std::span<const real>(RE).subspan(E.node(j).offset, E.node(j).size));
  std::printf("  multiplicity 3 vs 3 explicit tubes: max row difference %.2e (rows up to %.2e)\n", err, ref);
  STDG_CHECK(err <= solver::rounding_bound(4) * ref);  // node sums over <= 4 ports
}

// D17 (ADR 0017): the node energy magnitude is rho_J c_J^2, independent of the zero of the
// internal energy (PR #150 review B1). Stiffened water at 15.5 MPa with q = 0 and with q at
// 0.999 of -(p + gamma p_inf)/((gamma - 1) rho), where |rho e| is 3500 times smaller.
STDG_TEST(node_energy_magnitude_is_rho_c2) {
  using W = jct::EulerNetwork<euler::stiffened_gas, N>;
  const auto net = build(closed_net);
  const real rho = 745, p = 15.5e6;
  euler::stiffened_gas a{}, b{};
  b.q = -0.999 * (p + b.gamma * b.p_inf) / ((b.gamma - 1) * rho);
  const real rc2 = a.gamma * (p + a.p_inf);  // rho c^2
  std::vector<std::vector<real>> M;
  for (const auto& eos : {a, b}) {
    W nt(net, eos);
    nt.set_initial([&](std::size_t, real, const dg::svec<2>& f) { return euler::to_conservative(eos, rho, 0.0, p, f[0]); },
                   [&](std::size_t) { return std::array<real, 2>{rho, p}; });
    nt.set_dt(0.01);
    M.emplace_back(nt.size());
    nt.magnitude(M.back());
    real worst = 0;
    std::size_t rows = 0;
    for (const auto& nd : nt.nodes())
      for (std::size_t k = 0; k < nd.s1 && nd.size > 0; ++k, ++rows)
        worst = std::max(worst, std::abs(M.back()[nd.offset + nd.s1 + k] - rc2) / rc2);
    std::printf("  q = %.4e J/kg: node energy magnitude vs rho c^2 = %.4e: max relative difference %.1e (%zu rows)\n",
                eos.q, rc2, worst, rows);
    STDG_CHECK(rows > 0 && worst <= 1e-12);
  }
  // No magnitude contains e or h (D64): the whole vector is unchanged by the shift of q.
  STDG_CHECK(M[0].size() == M[1].size());
  real dmax = 0;
  for (std::size_t i = 0; i < M[0].size(); ++i) dmax = std::max(dmax, std::abs(M[0][i] - M[1][i]) / M[0][i]);
  std::printf("  all %zu magnitudes, q = 0 vs shifted: max relative difference %.1e\n", M[0].size(), dmax);
  STDG_CHECK(dmax <= 1e-12);
}

// One degree per network solve (ruling on #87, item 6): pipes that disagree are an error naming
// both; the network degree as a run input overrides the degree keys.
STDG_TEST(network_degree_is_one_per_solve) {
  const std::string text = R"(stdg-net 1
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
  area const 0.1
  degree 3
  elements 2
endpipe
volume V1 V=0.1 A:start
junction J V=0.05 A:end B:start
volume V2 V=0.1 B:end
)";
  std::string msg;
  try {
    Net nt(build(text), euler::ideal_gas{1.4});
  } catch (const contract_violation& e) {
    msg = e.what();
  }
  std::printf("  mixed degrees: %s\n", msg.c_str());
  STDG_CHECK(msg.find("pipes 'A' (degree 2) and 'B' (degree 3) disagree") != std::string::npos);
  const auto nw = net::build_network(net::parse_network(text, "test"), net::BuildOptions{.degree = static_cast<int>(N)});
  STDG_CHECK(nw.notes.size() == 1);
  Net nt(nw, euler::ideal_gas{1.4});
  STDG_CHECK(nt.pipe(1).elements() >= 1);
}

// A junction or pump without V= is an input error (D65); the V = 0 junction only through the
// explicit test option NetworkOptions::direct_junctions.
STDG_TEST(junction_and_pump_need_a_volume) {
  const std::string pipes = "stdg-net 1\ngravity 0 0 0\npipe A\n point 0 0 0\n point 1 0 0\n area const 0.1\n degree 2\n elements 2\nendpipe\n"
                            "pipe B\n point 1 0 0\n point 2 0 0\n area const 0.1\n degree 2\n elements 2\nendpipe\n"
                            "volume V1 V=0.1 A:start\nvolume V2 V=0.1 B:end\n";
  auto error = [](const std::string& t, jct::NetworkOptions o = {}) {
    try {
      Net nt(build(t), euler::ideal_gas{1.4}, std::move(o));
    } catch (const contract_violation& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  STDG_CHECK(error(pipes + "junction J A:end B:start\n").find("junction 'J' needs V=") != std::string::npos);
  STDG_CHECK(error(pipes + "pump P A:end B:start dp=100\n").find("pump 'P' needs V=") != std::string::npos);
  STDG_CHECK(error(pipes + "junction J V=0.05 A:end B:start\n").empty());
  STDG_CHECK(error(pipes + "pump P V=0.05 A:end B:start dp=100\n").empty());
  jct::NetworkOptions o;
  o.direct_junctions = true;
  STDG_CHECK(error(pipes + "junction J A:end B:start\n", o).empty());
}

STDG_TEST(face_area_jump_is_rejected) {
  const char* text = R"(stdg-net 1
pipe P
  point 0 0 0
  point 2 0 0
  area piece 0 1 const 0.5
  area piece 1 end const 0.25
  degree 2
endpipe
volume A V=0.1 P:start
volume B V=0.1 P:end
)";
  const auto nw = build(text);
  bool thrown = false;
  try {
    Net nt(nw, euler::ideal_gas{1.4});
  } catch (const contract_violation&) {
    thrown = true;
  }
  STDG_CHECK(thrown);
  jct::NetworkOptions opt;
  opt.allow_face_area_jumps = true;
  Net nt(nw, euler::ideal_gas{1.4}, opt);
  STDG_CHECK(nt.size() > 0);
}

namespace {

jct::NetworkOptions open_options() {
  jct::NetworkOptions opt;
  opt.density_from_temperature = rho_of_T;
  opt.massflow_density = [](real T) { return rho_of_T(1e5, T); };
  auto gc = std::make_shared<jct::ChebyshevSurface>(
      jct::ChebyshevSurface::interpolate([](real p0, real) { return 1e-3 * p0; }, 5e4, 2e5, 2e5, 5e5, 4, 4));
  opt.critical_flow.push_back({"V2", 0.01, 0.7, gc, [](real) { return 0.5e5; }, [](real) { return 1.0; }});
  opt.direct_junctions = true;
  return opt;
}

/// Everything accept() writes, read back through the public interface: the predictor (pipe
/// slab starts, node states, critical-flow unknowns), the totals, the star start values.
std::vector<real> start_image(Net& nt) {
  std::vector<real> v(nt.size());
  nt.initial_guess(v);
  const auto t = nt.totals();
  v.insert(v.end(), t.begin(), t.end());
  for (std::size_t j = 0; j < nt.nodes().size(); ++j)
    for (std::size_t i = 0; i < nt.node(j).ports.size(); ++i) {
      const auto s = nt.star(j, i);
      v.insert(v.end(), s.begin(), s.end());
    }
  return v;
}

bool same_bits(const std::vector<real>& a, const std::vector<real>& b) {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](real x, real y) {
           return std::bit_cast<std::uint64_t>(x) == std::bit_cast<std::uint64_t>(y);
         });
}

bool same_stats(const jct::StarStatistics& a, const jct::StarStatistics& b) {
  return a.solves == b.solves && a.iterations == b.iterations && a.max_iterations == b.max_iterations &&
         a.at_limit == b.at_limit && a.failed == b.failed && a.sign_changes == b.sign_changes;
}

}  // namespace

// D83: set_slab_start(U) writes what accept(U) writes, bit for bit, and leaves the clock, dt
// and the star-solve statistics alone; an inadmissible U throws as in accept and writes nothing.
STDG_TEST(set_slab_start_writes_what_accept_writes) {
  for (const bool open : {false, true}) {
    const auto net = build(open ? open_net : closed_net);
    const auto opt = open ? open_options() : jct::NetworkOptions{};
    Net a(net, euler::ideal_gas{1.4}, opt), b(net, euler::ideal_gas{1.4}, opt);
    const auto X = random_state(a, 21, 0.05);
    random_state(b, 21, 0.05);
    std::vector<real> R(a.size());
    b.residual(X, R);  // some star solves to count
    const auto stats = b.star_statistics();
    const real t0 = b.time(), dt0 = b.dt();
    a.accept(X);
    b.set_slab_start(X);
    STDG_CHECK(b.time() == t0 && b.dt() == dt0 && a.time() == t0 + dt0);
    STDG_CHECK(same_stats(b.star_statistics(), stats));
    STDG_CHECK(same_bits(start_image(a), start_image(b)));
    // The next residual (data of these networks do not depend on t) is the same.
    std::vector<real> Y(X), Ra(a.size()), Rb(b.size());
    for (std::size_t i = 0; i < Y.size(); ++i) Y[i] *= 1 + 1e-4 * std::sin(static_cast<real>(i));
    a.residual(Y, Ra);
    b.residual(Y, Rb);
    STDG_CHECK(same_bits(Ra, Rb));
    std::printf("  %s network: start image and next residual identical to accept (%zu unknowns)\n",
                open ? "open" : "closed", X.size());
  }
  // Inadmissible U: the same exception as accept, nothing written.
  const auto net = build(closed_net);
  Net nt(net, euler::ideal_gas{1.4});
  auto X = random_state(nt, 22, 0.05);
  X[nt.node(nt.node_index("V1")).offset] = -1.0;
  const auto before = start_image(nt);
  const auto stats = nt.star_statistics();
  int thrown = 0;
  try {
    nt.set_slab_start(X);
  } catch (const dg::InadmissibleState&) {
    ++thrown;
  }
  STDG_CHECK(same_bits(start_image(nt), before) && same_stats(nt.star_statistics(), stats));
  try {
    nt.accept(X);
  } catch (const dg::InadmissibleState&) {
    ++thrown;
  }
  STDG_CHECK(thrown == 2);
  STDG_CHECK(same_bits(start_image(nt), before) && nt.time() == 0);
}

// D83: set_port_loss sets the K that loss_derivative differentiates: the residual equals that of
// a network built with those K (bit for bit), its change matches dR/dK, the reference areas stay.
STDG_TEST(set_port_loss_is_the_differentiated_k) {
  const auto net = build(closed_net);
  Net nt(net, euler::ideal_gas{1.4});
  const auto X = random_state(nt, 9, 0.05);
  const std::size_t jn = nt.node_index("J");
  const std::size_t conn = nt.node(jn).ports[2].connection;  // P3:start k_in=0.4 k_out=0.7
  const auto k0 = nt.port_loss(conn);
  STDG_CHECK(k0[0] == 0.4 && k0[1] == 0.7);
  const auto ref0 = nt.node(jn).ports[2].data.loss;
  auto rebuilt = [&](real ki, real ko) {
    auto spec = net::parse_network(closed_net, "test");
    for (auto& n : spec.nodes)
      if (n.name == "J") {
        n.connections[2].k_in = ki;
        n.connections[2].k_out = ko;
      }
    const auto nw = net::build_network(spec);
    Net n2(nw, euler::ideal_gas{1.4});
    random_state(n2, 9, 0.05);
    std::vector<real> R(n2.size());
    n2.residual(X, R);
    return R;
  };
  auto with_k = [&](real ki, real ko) {
    nt.set_port_loss(conn, ki, ko);
    std::vector<real> R(nt.size());
    nt.residual(X, R);
    return R;
  };
  STDG_CHECK(same_bits(with_k(1.3, 0.25), rebuilt(1.3, 0.25)));
  const auto k1 = nt.port_loss(conn);
  const auto ref1 = nt.node(jn).ports[2].data.loss;
  STDG_CHECK(k1[0] == 1.3 && k1[1] == 0.25);
  STDG_CHECK(ref1.area_ref_in == ref0.area_ref_in && ref1.area_ref_out == ref0.area_ref_out);
  // dR/dk_out alone (the flow at this port is from the node into the pipe) against a
  // fourth-order difference through the setter (uncertainty as in loss_coefficient_derivative).
  nt.set_port_loss(conn, 0.4, 0.7);
  std::vector<real> dkin(nt.size()), dkout(nt.size());
  nt.loss_derivative(X, conn, dkin, dkout);
  const real h = std::pow(std::numeric_limits<real>::epsilon(), 0.2);
  const auto r1 = with_k(0.4, 0.7 + 2 * h), r2 = with_k(0.4, 0.7 + h), r3 = with_k(0.4, 0.7 - h),
             r4 = with_k(0.4, 0.7 - 2 * h), r0 = with_k(0.4, 0.7 + 4 * h), r5 = with_k(0.4, 0.7 - 4 * h);
  nt.set_port_loss(conn, 0.4, 0.7);
  precond::NetworkMatrix J(nt.structure());
  nt.jacobian(X, J);
  std::vector<real> aX(X.size()), T(X.size());
  for (std::size_t i = 0; i < X.size(); ++i) aX[i] = std::abs(X[i]);
  J.abs_apply(aX, T);
  const real gam = solver::rounding_bound(static_cast<long>(Net::operation_count()));
  real worst = 0, ref = 0;
  for (std::size_t i = 0; i < X.size(); ++i) {
    const real d1 = (-r1[i] + 8 * r2[i] - 8 * r3[i] + r4[i]) / (12 * h);
    const real d2 = (-r0[i] + 8 * r1[i] - 8 * r4[i] + r5[i]) / (24 * h);
    ref = std::max(ref, std::abs(dkout[i]));
    const real err = std::abs(d1 - dkout[i]);
    if (err > 0) worst = std::max(worst, err / (std::abs(d1 - d2) + 1.5 * gam * T[i] / h));
  }
  std::printf("  setter = rebuilt network bit for bit; dR/dk_out vs difference through the setter: %.2e of the "
              "uncertainty (max |dR/dk_out| %.2e)\n", worst, ref);
  STDG_CHECK(ref > 0 && worst <= 1);
  bool rejected = false;
  try {
    nt.set_port_loss(conn, -0.1, 0.7);
  } catch (const contract_violation&) {
    rejected = true;
  }
  STDG_CHECK(rejected && nt.port_loss(conn)[0] == 0.4);
}

int main() { return stdg::test::run_all(); }
