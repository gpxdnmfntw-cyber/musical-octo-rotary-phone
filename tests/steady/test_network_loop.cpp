// Network steady residual with the pipe sources of P1 (WP-NSS follow-up, issue #179; ADR 0084
// §2, ADR 0085 §4). Pipes of dg::EulerSourceLaw (ideal gas) with distributed losses (D33), a
// prescribed heat rate and a temperature-dependent sink in the wall slot.
//
//  (a) The loop of test_steady_loop (tests/steady/cases.hpp, one periodic SlabSteady pipe) as a
//      network of two pipes and two volume nodes (ADR 0085 §4): wall friction kf and the
//      calibrated form loss as distributed losses, the heater as q', the cooler hc (Ts - T) in
//      the wall slot, the pump as the pump node PU with a flat curve (constant rise
//      F L_pump / A and its hydraulic power, the lumped form of the pump force and its work).
//      The level by the total-mass border. Solved, certified, rank regular, compared with the
//      SlabSteady root; the calibrated K recovered through the parameter column
//      (EulerNetwork::parameter_derivative); null transient at the initial guess.
//  (b) The reduced M1 shape (ADR 0084 §2): the closed ring of test_network_steady (b'') with the
//      surge line to the reservoir as the only pressure boundary and both stagnant branches
//      replaced, with a heater in P1 and a sink hc (Ts - T) in P2. The rank of the solved
//      system MEASURED (D49) and, if regular, the four tests of ADR 0082 and the null transient;
//      each branch alone and the system as drawn reported.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "cases.hpp"
#include "stdg/jct/jct.hpp"
#include "stdg/jct/pipe_sources.hpp"
#include "stdg/net/parse.hpp"
#include "stdg/solver/scaling.hpp"
#include "stdg/steady/network_steady.hpp"
#include "rank_checks.hpp"
#include "test_util.hpp"

using namespace stdg;

namespace {

constexpr real gam = 1.4, Rg = 287.0, cv = Rg / (gam - 1);

solver::Context& ctx() {
  static solver::Context c;
  return c;
}

net::Network build(const std::string& text) { return net::build_network(net::parse_network(text, "test")); }

/// Wall slot: q'_w = hc (Ts - T), T = e / cv; fields (hc [W/(m K)], Ts [K]).
struct Sink {
  static constexpr std::size_t n_fields = 2;
  static constexpr std::size_t n_params = 0;
  static constexpr long operation_count = 10;
  template <class E, class X>
  [[nodiscard]] X heat(const E&, const std::array<X, 3>& q, const dg::PipePoint&, const dg::svec<2>& f,
                       const std::array<X, 0>&) const {
    const X u = q[1] / q[0];
    const X T = (q[2] / q[0] - 0.5 * u * u) / cv;
    return f[0] * (X(f[1]) - T);
  }
};
static_assert(dg::WallHeat<Sink, euler::ideal_gas>);

using Law = dg::EulerSourceLaw<euler::ideal_gas, euler::constant_viscosity, Sink>;

/// Pump node with a flat curve: rise dp at every flow, hydraulic power dp Q = dp mdot / rho_J.
class FlatPump final : public jct::PumpWork {
public:
  explicit FlatPump(real dp) : dp_(dp) {}
  [[nodiscard]] real speed(real) const override { return 1.0; }
  [[nodiscard]] jct::WorkJet pressure_rise(real, real, real) const override { return {dp_, 0, 0, 0}; }
  [[nodiscard]] jct::WorkJet power(real mdot, real rho, real) const override {
    return {dp_ * mdot / rho, dp_ / rho, -dp_ * mdot / (rho * rho), 0};
  }
  [[nodiscard]] long operation_count() const override { return 4; }

private:
  real dp_;
};

std::array<real, 3> temperature(real rho, real rhoe) { return {rhoe / (rho * cv), -rhoe / (rho * rho * cv), 1 / (rho * cv)}; }

template <class Sys>
void print_rank(const char* what, const steady::RankReport& r) {
  std::printf("  rank %-28s sigma_min/sigma_max %.3e, gamma_n %.3e, evaluated %d, deficient %d\n", what, r.ratio,
              r.gamma_n, r.evaluated, r.deficient);
}

/// Name of unknown i of a NetworkSteady: "pipe e<e> c<c> a<a>" or "node rho|E".
template <class Net, class Sys>
std::string unknown_name(const net::Network& nw, const Net& nt, const Sys& sys, std::size_t i) {
  constexpr std::size_t n1 = Net::n1;
  for (std::size_t p = 0; p < nt.num_pipes(); ++p) {
    const std::size_t o = sys.pipe_offset(p), len = static_cast<std::size_t>(nt.pipe(p).elements()) * 3 * n1;
    if (i >= o && i < o + len) {
      const std::size_t r = i - o;
      return nw.pipes[p].name + " e" + std::to_string(r / (3 * n1)) + " c" + std::to_string((r / n1) % 3) + " a" +
             std::to_string(r % n1);
    }
  }
  for (std::size_t j = 0; j < nt.nodes().size(); ++j)
    if (sys.node_offset(j) != Sys::npos && (i == sys.node_offset(j) || i == sys.node_offset(j) + 1))
      return nt.node(j).name + (i == sys.node_offset(j) ? " rho" : " E");
  return i < static_cast<std::size_t>(sys.size()) ? "?" : "border " + std::to_string(i - static_cast<std::size_t>(sys.size()));
}

template <class Net, class Sys>
void print_mode(const net::Network& nw, const Net& nt, const Sys& sys, const steady::RankReport& r) {
  std::printf("    largest components of v_min:");
  for (std::size_t k = 0; k < std::min<std::size_t>(8, r.largest_components.size()); ++k) {
    const auto i = static_cast<std::size_t>(r.largest_components[k]);
    std::printf(" [%s] %.3e", unknown_name(nw, nt, sys, i).c_str(), r.singular_vector[i]);
  }
  std::printf("\n");
}

/// Null transient (T8 Prop. 5.3): from the loaded state every slab returns at the initial guess.
template <class Net>
std::pair<long, long> null_transient(Net& nt, int slabs, real dt) {
  jct::NetworkStepper<Net> st(ctx(), nt);
  std::vector<real> U;
  long n = 0, returns = 0;
  for (int k = 0; k < slabs; ++k) {
    const auto rr = st.step(dt, U);
    if (!rr.converged()) break;
    ++n;
    returns += rr.stats.initial_guess_returns;
  }
  return {n, returns};
}

// ---------------------------------------------------------------------------------------------
// (a) The loop of test_steady_loop as a network.

constexpr std::size_t NL = 3;  // the degree of test_steady_loop
using LNet = jct::EulerNetwork<euler::ideal_gas, NL, Law>;
using LSys = steady::NetworkSteady<LNet>;
using steady_test::A0;
using steady_test::L_loop;
using steady_test::Loop;
using steady_test::rho0;
using steady_test::T0;
constexpr real kf = 0.2, k_theta = 1.0, q_heat = 1000.0, hc = 50.0, Ts = 280.0, pump_force = 1.74;
constexpr real dp_pump = pump_force * 1.0 / A0;  // F over [0, 1) as a rise, Pa
constexpr real V_node = 1e-4;                    // m^3, small against the pipe volume 0.1 m^3

/// Global arc length s of the loop of cases.hpp: J at s = 8, PU at s = 9. P2 = [8, 9) (the
/// calibrated form loss with the friction there), P1 = [9, 18) = [9, 10) + [0, 8) from PU to J.
/// m elements per metre in P1, 2m in P2; P1 polyline (0,0) -> (0,4) -> (1,4) -> (1,0), P2 back to (0,0).
std::string loop_net(std::size_t m) {
  const std::string e1 = std::to_string(9 * m), e2 = std::to_string(2 * m);  // a SystemSlab has at least 2 elements
  return "stdg-net 1\ngravity 0 0 0\n"
         "pipe P1\n  point 0 0 0\n  point 0 4 0\n  point 1 4 0\n  point 1 0 0\n  corner 1\n  corner 2\n"
         "  area const 0.01\n  degree 3\n  elements " + e1 + "\nendpipe\n"
         "pipe P2\n  point 1 0 0\n  point 0 0 0\n  area const 0.01\n  degree 3\n  elements " + e2 + "\nendpipe\n"
         "pump PU V=1e-4 curves=flat H_R=1 Q_R=1 omega_R=1 rho_R=1 eta_R=0.8 speed=1 P2:end P1:start\n"
         "junction J V=1e-4 P1:end P2:start\n";
}

struct NetLoop {
  std::size_t m;
  net::Network nw;
  std::vector<real> theta{1.0};
  std::unique_ptr<LNet> nt;
  std::unique_ptr<LSys> sys;
  explicit NetLoop(std::size_t m_) : m(m_), nw(build(loop_net(m_))) {
    const real L1 = 9.0;
    std::vector<jct::PipeSources<2>> src(2);
    src[0].losses.push_back({kf * L1, 0.0, 0.0, -1.0});
    // P2 = [8, 9): friction and the form loss together, multiplied by theta[0]: at theta = 1
    // the loss density kf + k_theta of the one-pipe loop there.
    src[1].losses.push_back({kf + k_theta, 0.0, 0.0, -1.0});
    const real mm = static_cast<real>(m_);
    auto seg = [mm](std::size_t e) {  // the segment of the loop (cases.hpp) of element e of P1
      return (9 + static_cast<int>(std::floor((static_cast<real>(e) + 0.5) / mm))) % 10;
    };
    src[0].heat_rate = [seg](std::size_t e, real) { return (seg(e) == 2 || seg(e) == 3) ? q_heat : 0.0; };
    src[0].wall = [seg](std::size_t e, real) {
      return std::array<real, 2>{(seg(e) == 6 || seg(e) == 7) ? hc : 0.0, Ts};
    };
    src[1].wall = [](std::size_t, real) { return std::array<real, 2>{0.0, Ts}; };
    jct::PipeModel<Law, NL> pm;
    pm.law = [this](std::size_t p) {
      Law l;
      l.base.eos = euler::ideal_gas{gam};
      l.wall_friction = false;  // the friction of cases.hpp is a loss density kf
      l.theta = theta.data();
      if (p == 1) l.parameters.loss = 0;
      return l;
    };
    pm.fields = jct::source_field_model<Law, NL>(nw, src);
    jct::NetworkOptions o;
    o.pump_model = [](const net::Node&) { return std::make_shared<const FlatPump>(dp_pump); };
    nt = std::make_unique<LNet>(nw, euler::ideal_gas{gam}, jct::thermo_of(euler::ideal_gas{gam}), pm, o);
    steady::NetworkSteadyOptions opt;
    opt.set_parameters = [this](std::span<const real> t) { theta[0] = t[0]; };
    opt.columns = {steady::network_source_column(*nt, 0)};
    sys = std::make_unique<LSys>(*nt, opt);
    // Start: rest at 300 K, 1e5 Pa (as the one-pipe loop).
    const euler::ideal_gas eos{gam};
    nt->set_initial([&](std::size_t, real, const dg::svec<2>& a) { return euler::to_conservative(eos, rho0, 0.0, 1e5, a[0]); },
                    [&](std::size_t) { return std::array<real, 2>{rho0, 1e5}; });
  }
  [[nodiscard]] std::vector<real> start() const {
    std::vector<real> U(nt->size()), w(static_cast<std::size_t>(sys->size()));
    nt->set_dt(2.0);
    nt->initial_guess(U);
    sys->restrict(U, w);
    return w;
  }
  /// Total-mass border (T8 Prop. 3.2): mass source in J, level row the total mass.
  [[nodiscard]] steady::Border border(real level) const {
    steady::Border b;
    b.id = "mass";
    const auto n = static_cast<std::size_t>(sys->size());
    b.row.assign(n, 0.0);
    b.column.assign(n, 0.0);
    const auto& om = cheb::integral_weights<NL + 1>();
    for (std::size_t p = 0; p < 2; ++p)
      for (index_t e = 0; e < nt->pipe(p).elements(); ++e)
        for (std::size_t a = 0; a <= NL; ++a)
          b.row[sys->pipe_offset(p) + static_cast<std::size_t>(e) * 3 * (NL + 1) + a] = 0.5 * nt->pipe(p).ds(e) * om[a];
    for (std::size_t j = 0; j < nt->nodes().size(); ++j)
      if (sys->node_offset(j) != LSys::npos) b.row[sys->node_offset(j)] = nt->node(j).volume;
    b.column[sys->node_offset(nt->node_index("J"))] = 1.0;
    b.level = level;
    b.invariant = b.row;
    return b;
  }
  [[nodiscard]] steady::Parameter parameter(real v) const {
    steady::Parameter p;
    p.id = "K_FORM";
    p.value = v;
    p.magnitude = 1.0;
    p.lower = 0;
    p.expected_sign = -1;
    return p;
  }
  /// Mass flow q_1 at local s of P1 (element of s, linear in w).
  [[nodiscard]] std::pair<std::size_t, real> at(real s_global) const {
    const real sl = std::fmod(s_global - 9 + 10, 10.0);  // local arc length in P1
    const real mm = static_cast<real>(m);
    auto e = static_cast<std::size_t>(std::floor(sl * mm));
    if (e >= 9 * m) e = 9 * m - 1;
    const real xi = 2 * (sl * mm - static_cast<real>(e)) - 1;
    return {e, std::clamp(xi, -1.0, 1.0)};
  }
  [[nodiscard]] std::array<real, 3> q(std::span<const real> w, real s) const {
    const auto [e, xi] = at(s);
    return sys->point(w, 0, e, xi);
  }
  [[nodiscard]] steady::Target flow_target(real s, real target) const {
    steady::Target t;
    t.id = "MDOT";
    t.value = [this, s](std::span<const real> w, std::span<const real>) { return q(w, s)[1]; };
    t.gradient = [this, s](std::span<const real>, std::span<const real>, std::span<real> dw, std::span<real>) {
      const auto [e, xi] = at(s);
      std::array<real, NL + 1> T{1, xi};
      for (std::size_t a = 2; a <= NL; ++a) T[a] = 2 * xi * T[a - 1] - T[a - 2];
      for (std::size_t a = 0; a <= NL; ++a) dw[sys->pipe_offset(0) + (e * 3 + 1) * (NL + 1) + a] += T[a];
    };
    t.target = target;
    t.scale = std::abs(target);
    return t;
  }
};

real temp_of(const std::array<real, 3>& q) {
  const real u = q[1] / q[0];
  return (q[2] / q[0] - 0.5 * u * u) / cv;
}
real pres_of(const std::array<real, 3>& q) { return (gam - 1) * (q[2] - 0.5 * q[1] * q[1] / q[0]) / A0; }

struct Compared {
  real mdot, T_heater_out, T_cooler_out, p_heater_out;
};

/// The one-pipe root (Algorithm 4.8 from rest, theta = 1), as in test_steady_loop.
Compared slab_root(std::size_t K, real& rho_J, real& rho_PU, real& mass) {
  Loop<NL> loop(K);
  std::vector<real> w = loop.start();
  steady::SteadyDriver drv(ctx(), *loop.sys, {loop.border(w)}, {loop.parameter(1.0)});
  steady::ContinuationOptions o;
  o.method = steady::Continuation::algorithm_4_8;
  const auto rep = drv.continuation(w, o);
  STDG_CHECK(rep.status == steady::Status::certified);
  loop.sys->load(w);
  const std::size_t per = K / 10;
  auto val = [&](real s) {
    const auto e = static_cast<index_t>(std::min<real>(std::floor(s * static_cast<real>(per)), static_cast<real>(K - 1)));
    const real xi = 2 * (s * static_cast<real>(per) - static_cast<real>(e)) - 1;
    const auto v = loop.slab->value(e, xi);
    return std::array<real, 3>{v[0], v[1], v[2]};
  };
  rho_J = val(8.0)[0] / A0;
  rho_PU = val(9.0)[0] / A0;
  mass = loop.border(loop.start()).level;
  return {steady::face_flux(*loop.slab, w, 0).flux[0], temp_of(val(4.0)), temp_of(val(8.0)), pres_of(val(4.0))};
}

}  // namespace

// (a) ADR 0085 §4. The same root as the one-pipe SlabSteady loop, within the bound stated
// below; the calibrated K recovered; rank regular; null transient at the initial guess.
//
// The two discrete problems are not identical, so the rounding bound of ADR 0082 §4 does not
// apply to the comparison: the pump force over [0, 1) and its work are a rise dp = F/A with its
// hydraulic power dp mdot / rho_J at s = 9, and the faces at s = 8 and 9 are ports of volume
// nodes instead of interior faces. The bound (stated before the run): the lumped pump moves the
// pressure over at most 2 m of the 10 m loop by dp, so the densities there by dp/p, which
// changes the friction and loss there and the pump work by at most that fraction; per quantity
//   |x_net - x_slab| / |x| <= dp / p0 + |x_slab(K) - x_slab(2K)| / |x|,
// the second term the discretization difference of the one-pipe loop itself (the nodes and
// ports are a change of the discretization at two faces). Both resolutions are run.
STDG_TEST(loop_as_network_against_slab) {
  const real b_lump = dp_pump / 1e5;
  std::array<Compared, 2> sl{}, nw{};
  std::array<real, 2> rJ{}, rPU{}, mass{};
  for (std::size_t r = 0; r < 2; ++r) sl[r] = slab_root(10 * (r + 1), rJ[r], rPU[r], mass[r]);
  for (std::size_t r = 0; r < 2; ++r) {
    NetLoop L(r + 1);
    std::vector<real> w = L.start();
    // The level: the slab's mass plus the nodes at the slab densities there.
    const real level = mass[r] + V_node * (rJ[r] + rPU[r]);
    steady::SteadyDriver drv(ctx(), *L.sys, {L.border(level)}, {L.parameter(1.0)});
    const auto rep = drv.continuation(w);
    std::printf("  network m = %zu (%td unknowns): %s, %ld pseudo steps (%ld rejected), Newton %ld; certificate %s, "
                "max |G|/(gamma_n T) %.3e\n",
                L.m, L.sys->size(), steady::to_string(rep.status), rep.pseudo_steps, rep.rejected_steps,
                rep.counts.newton, steady::to_string(rep.certificate.status), rep.certificate.max_scaled_residual);
    STDG_CHECK(rep.status == steady::Status::certified);
    const auto rk = steady_test::checked_rank(drv, w);
    print_rank<LSys>("(bordered network loop)", rk);
    STDG_CHECK(rk.evaluated && !rk.deficient);
    nw[r] = {L.q(w, 0.5)[1], temp_of(L.q(w, 4.0)), temp_of(L.q(w, 8.0 - 1e-12)), pres_of(L.q(w, 4.0))};
    if (r == 0) {
      // Null transient from the certified state (the unmodified transient network).
      L.sys->load(w);
      const auto [n, ret] = null_transient(*L.nt, 10, 0.01);
      std::printf("  null transient: %ld slabs of 0.01 s, %ld returns at the initial guess\n", n, ret);
      STDG_CHECK(n == 10 && ret == n);
    }
  }
  // The comparison, with the discretization difference of the one-pipe loop (K = 10, 20).
  const std::array<const char*, 4> nm{"mdot [kg/s]", "T heater out [K]", "T cooler out [K]", "p heater out [Pa]"};
  auto v = [](const Compared& c) { return std::array<real, 4>{c.mdot, c.T_heater_out, c.T_cooler_out, c.p_heater_out}; };
  for (std::size_t r = 0; r < 2; ++r)
    for (std::size_t k = 0; k < 4; ++k) {
      const real a = v(nw[r])[k], s = v(sl[r])[k];
      const real d = std::abs(a - s) / std::abs(s);
      const real bound = b_lump + std::abs(v(sl[0])[k] - v(sl[1])[k]) / std::abs(s);
      std::printf("    %-18s network %.9g, SlabSteady (K = %zu) %.9g: relative difference %.3e, bound %.3e\n", nm[k], a,
                  10 * (r + 1), s, d, bound);
      STDG_CHECK(d <= bound);
    }
}

// (a) Calibration (T8 Alg. 8.7, as loop_calibration_recovers_K): the flow of the network root at
// K* = 1 is the target; from K0 = 0.5 the staged calibration recovers K* within the bound
// sqrt(n) gamma_n (msr_c + msr_*) / sigma_min of the stage 2 Jacobian. The column is
// EulerNetwork::parameter_derivative of the law's loss multiplier (P1).
STDG_TEST(loop_as_network_calibration_recovers_K) {
  NetLoop L(1);
  real rJ = 0, rPU = 0, mass = 0;
  (void)slab_root(10, rJ, rPU, mass);
  const real level = mass + V_node * (rJ + rPU);
  std::vector<real> ws = L.start();
  steady::SteadyDriver ds(ctx(), *L.sys, {L.border(level)}, {L.parameter(1.0)});
  STDG_CHECK(ds.continuation(ws).status == steady::Status::certified);
  const real mstar = L.q(ws, 0.5)[1];
  std::vector<real> lam(ds.multipliers().begin(), ds.multipliers().end());
  std::vector<real> w = L.start();
  L.theta[0] = 0.5;
  steady::SteadyDriver d1(ctx(), *L.sys, {L.border(level)}, {L.parameter(0.5)});
  STDG_CHECK(d1.continuation(w).status == steady::Status::certified);
  steady::SteadyDriver drv(ctx(), *L.sys, {L.border(level)}, {L.parameter(0.5)}, {L.flow_target(0.5, mstar)});
  drv.set_multipliers(d1.multipliers());
  const auto rep = drv.calibrate(w);
  const real Kc = rep.theta[0];
  const real msr_c = drv.scaled_residual(w, true);
  L.theta[0] = 1.0;
  steady::SteadyDriver dstar(ctx(), *L.sys, {L.border(level)}, {L.parameter(1.0)}, {L.flow_target(0.5, mstar)});
  dstar.set_multipliers(lam);
  const real msr_s = dstar.scaled_residual(ws, true);
  L.theta[0] = Kc;
  const auto rk = steady_test::checked_rank(drv, w, true);
  const real bound = std::sqrt(static_cast<real>(rk.singular_vector.size())) * drv.rounding_bound() * (msr_c + msr_s) /
                     rk.sigma_min;
  std::printf("  calibration: %s; K %.15f (manufactured 1); Sigma %.4e (sign as declared %d); |K - K*| %.3e, bound %.3e "
              "(msr %.3f, %.3f; stage 2 sigma_min %.3e, deficient %d)\n",
              steady::to_string(rep.status), Kc, rep.sensitivity.sigma[0], static_cast<int>(rep.sensitivity.sign_as_declared[0]),
              std::abs(Kc - 1), bound, msr_c, msr_s, rk.sigma_min, rk.deficient);
  STDG_CHECK(rep.status == steady::Status::certified);
  STDG_CHECK(rep.admissible[0] && rep.sensitivity.sign_as_declared[0]);
  STDG_CHECK(!rk.deficient);
  STDG_CHECK(std::abs(Kc - 1) <= bound);
}

// ---------------------------------------------------------------------------------------------
// (b) ADR 0084 §2: the reduced M1 shape with the heat terms of P1.

namespace {

constexpr std::size_t NM = 2;
using MNet = jct::EulerNetwork<euler::ideal_gas, NM, Law>;
using MSys = steady::NetworkSteady<MNet>;
constexpr real q_ring = 500.0, hc_ring = 20.0, Ts_ring = 290.0, p_res = 1e5;

// The closed shape of test_network_steady (b''): ring PU -> P1 -> J -> P2 -> PU (pump rise 500 Pa,
// port losses), the vertical dead-end stub UHP to UH, the surge line SURGE to the reservoir R,
// the only pressure boundary. No feed, no bleed.
const char* closed_net = R"(stdg-net 1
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
reservoir R SURGE:end p=1e5 T=300
)";

struct Closed {
  net::Network nw = build(closed_net);
  std::unique_ptr<MNet> nt;
  /// `q_surge` W/m: a heat source in the wall slot of SURGE (a declared stagnant pipe).
  explicit Closed(real q_surge = 0) {
    std::vector<jct::PipeSources<2>> src(nw.pipes.size());
    for (auto& s : src) s.wall = [](std::size_t, real) { return std::array<real, 2>{0.0, Ts_ring}; };
    src[0].heat_rate = [](std::size_t, real) { return q_ring; };                                   // heater in P1
    src[1].wall = [](std::size_t, real) { return std::array<real, 2>{hc_ring, Ts_ring}; };        // sink in P2
    if (q_surge != 0) src[3].heat_rate = [q_surge](std::size_t, real) { return q_surge; };         // SURGE
    jct::PipeModel<Law, NM> pm;
    pm.law = [](std::size_t) {
      Law l;
      l.base.eos = euler::ideal_gas{gam};
      l.wall_friction = false;
      return l;
    };
    pm.fields = jct::source_field_model<Law, NM>(nw, src);
    jct::NetworkOptions o;
    o.density_from_temperature = [](real p, real T) { return p / (Rg * T); };
    nt = std::make_unique<MNet>(nw, euler::ideal_gas{gam}, jct::thermo_of(euler::ideal_gas{gam}), pm, o);
    const euler::ideal_gas eos{gam};
    const real rho = p_res / (Rg * 300.0);
    nt->set_initial(
        [&](std::size_t p, real, const dg::svec<2>& a) {
          return euler::to_conservative(eos, rho, p < 2 ? 25.0 : 0.0, p_res - rho * a[1], a[0]);
        },
        [&](std::size_t j) { return std::array<real, 2>{rho, p_res - rho * nt->node(j).phi}; });
  }
  [[nodiscard]] std::size_t pipe(const char* name) const {
    for (std::size_t p = 0; p < nw.pipes.size(); ++p)
      if (nw.pipes[p].name == name) return p;
    return static_cast<std::size_t>(-1);
  }
  [[nodiscard]] steady::NetworkSteadyOptions options(bool uhp, bool surge) const {
    steady::NetworkSteadyOptions opt;
    opt.temperature = temperature;
    opt.temperature_operation_count = 4;
    if (uhp) opt.stagnant.push_back({"UHP/UH", {pipe("UHP")}, {nt->node_index("UH")}, 315.0});
    if (surge) opt.stagnant.push_back({"SURGE", {pipe("SURGE")}, {}, 300.0});
    return opt;
  }
};

}  // namespace

STDG_TEST(closed_shape_with_heat_terms) {
  Closed c;
  const MSys sys(*c.nt, c.options(true, true));
  std::vector<real> U(c.nt->size()), w(static_cast<std::size_t>(sys.size()));
  c.nt->set_dt(2.0);
  c.nt->initial_guess(U);
  sys.restrict(U, w);
  steady::SteadyDriver drv(ctx(), sys);
  const auto rep = drv.continuation(w);
  std::printf("  closed shape with heat terms (%td unknowns): %s, %ld pseudo steps (%ld rejected), Newton %ld; "
              "solved-system certificate %s, max |G|/(gamma_n T) %.3e\n",
              sys.size(), steady::to_string(rep.status), rep.pseudo_steps, rep.rejected_steps, rep.counts.newton,
              steady::to_string(rep.certificate.status), rep.certificate.max_scaled_residual);
  STDG_CHECK(rep.status == steady::Status::certified);
  // D84 measurement: rank of the solved system (both branches replaced), then the variants.
  const auto rk = steady_test::checked_rank(drv, w);
  print_rank<MSys>("solved (both replaced)", rk);
  print_mode(c.nw, *c.nt, sys, rk);
  for (const auto& [uhp, surge, what] : {std::tuple{false, false, "as drawn"}, std::tuple{true, false, "only UHP/UH"},
                                         std::tuple{false, true, "only SURGE"}}) {
    const MSys v(*c.nt, c.options(uhp, surge));
    steady::SteadyDriver dv(ctx(), v);
    const auto r = steady_test::checked_rank(dv, w);
    print_rank<MSys>(what, r);
    print_mode(c.nw, *c.nt, v, r);
  }
  STDG_CHECK(rk.evaluated);
  STDG_CHECK(!rk.deficient);  // ADR 0084 §2; deficient: returns to the decision authority
  // The root: ring temperatures, flow, branch temperatures.
  const auto q1 = sys.point(w, 0, 1, 0.0), q2 = sys.point(w, 1, 1, 0.0);
  std::printf("  ring: mdot %.6f kg/s, T(P1 mid) %.4f K, T(P2 mid) %.4f K; heat in %.1f W\n", q1[1],
              temp_of(q1) , temp_of(q2), q_ring * 2.0);
  // The four tests of ADR 0082 at the state (certificate of the unmodified and of the solved
  // system, rank of the solved system, stagnation bound).
  const auto nc = sys.certify(ctx(), w);
  std::printf("  certify: %s; %s\n", steady::to_string(nc.certificate.status), nc.certificate.message.c_str());
  std::printf("  stagnation: n %zu, gamma_n %.3e, sigma_min %.3e, s %.3e, B %.3e\n", nc.stagnation.dimension,
              nc.stagnation.gamma_n, nc.stagnation.sigma_min, nc.stagnation.scaled_residual, nc.stagnation.factor);
  for (const auto& b : nc.stagnation.branches)
    std::printf("    %-7s max |u| %.3e m/s, bound %.3e m/s, ratio %.3e\n", b.id.c_str(), b.max_velocity,
                b.bound_velocity, b.ratio);
  STDG_CHECK(nc.certificate.status == steady::Status::certified);
  STDG_CHECK(nc.rank_regular && nc.stagnation.stagnant());
  // Null transient at the initial guess (the unmodified transient model).
  sys.load(w);
  const auto [n, ret] = null_transient(*c.nt, 10, 0.01);
  std::printf("  null transient: %ld slabs of 0.01 s, %ld returns at the initial guess\n", n, ret);
  STDG_CHECK(n == 10 && ret == n);
}

// ADR 0091 §4, second test: a heat source in a declared stagnant pipe. The state is the root
// of the closed shape without it. The source enters the energy rows of SURGE only, which are
// replaced, so (b), (c) and (d) are unchanged and test (a) alone rejects the state: the
// unmodified energy rows of SURGE do not vanish, and no b_i explains a residual of that size.
STDG_TEST(heat_source_in_declared_branch_fails_test_a) {
  Closed c;
  const MSys sys(*c.nt, c.options(true, true));
  std::vector<real> U(c.nt->size()), w(static_cast<std::size_t>(sys.size()));
  c.nt->set_dt(2.0);
  c.nt->initial_guess(U);
  sys.restrict(U, w);
  steady::SteadyDriver drv(ctx(), sys);
  STDG_CHECK(drv.continuation(w).status == steady::Status::certified);
  const auto nc0 = sys.certify(ctx(), w);
  STDG_CHECK(nc0.certificate.status == steady::Status::certified && nc0.test_a);
  for (const auto& q : nc0.replaced) STDG_CHECK(q.passes());

  Closed hot(5.0);
  const MSys sys_hot(*hot.nt, hot.options(true, true));
  const auto nc = sys_hot.certify(ctx(), w);
  real worst = 0;
  std::string row_branch;
  for (const auto& q : nc.replaced)
    if (q.available && q.scaled_residual / q.bound > worst) {
      worst = q.scaled_residual / q.bound;
      row_branch = q.branch_id;
    }
  std::printf("  SURGE heated by 5 W/m: certify %s; (a) %d, (b) %s, (c) regular %d, (d) stagnant %d; largest "
              "s_u/b_i %.3e in %s\n    %s\n",
              steady::to_string(nc.certificate.status), nc.test_a, steady::to_string(nc.solved.status),
              nc.rank_regular, nc.stagnation.stagnant(), worst, row_branch.c_str(), nc.certificate.message.c_str());
  STDG_CHECK(nc.certificate.status == steady::Status::not_certified);
  STDG_CHECK(!nc.test_a);
  STDG_CHECK(nc.solved.status == steady::Status::certified);
  STDG_CHECK(nc.rank_regular && nc.stagnation.stagnant());
  STDG_CHECK(worst > 1 && row_branch == "SURGE");
  for (const auto& b : nc.branches)
    std::printf("    %s: max s_u %.3e (row %zu, b_i %.3e), max ratio %.3e, estimate %.3e, mass flow %.3e kg/s\n",
                b.id.c_str(), b.max_scaled_residual, b.row, b.bound, b.max_ratio, b.estimate, b.mass_flow);
}

// ADR 0091 §2.2: the bound itself decides. The heat of SURGE is a constant source, so it adds a
// multiple of its own to the unmodified energy rows of SURGE and changes neither the solved
// system nor the unmodified Jacobian: the b_i of the state are the same for every q. The
// source is scaled from the worst ratio s_u,i / b_i measured at 5 W/m to 0.9 of the bound (the
// row exceeds 1, so the bound 1 of the old test would fail it, and it is below b_i: certified)
// and to 1.1 of it (above b_i: not certified).
STDG_TEST(bound_decides_between_one_and_above) {
  Closed c;
  const MSys sys(*c.nt, c.options(true, true));
  std::vector<real> U(c.nt->size()), w(static_cast<std::size_t>(sys.size()));
  c.nt->set_dt(2.0);
  c.nt->initial_guess(U);
  sys.restrict(U, w);
  steady::SteadyDriver drv(ctx(), sys);
  STDG_CHECK(drv.continuation(w).status == steady::Status::certified);
  auto worst = [](const steady::NetworkCertificate& nc) {
    real r = 0;
    for (const auto& q : nc.replaced) r = std::max(r, q.ratio);
    return r;
  };
  auto at = [&](real q) {
    Closed h(q);
    const MSys sh(*h.nt, h.options(true, true));
    return sh.certify(ctx(), w);
  };
  const real r5 = worst(at(5.0));
  STDG_CHECK(r5 > 1e3);
  for (const real target : {0.9, 1.1}) {
    const auto nc = at(5.0 * target / r5);
    real smax = 0;
    for (const auto& q : nc.replaced) smax = std::max(smax, q.scaled_residual);
    const real r = worst(nc);
    std::printf("  heat scaled to %.1f of the bound: worst s_u/b_i %.4f, largest s_u %.4f; (a) %d, (b) %s\n", target, r,
                smax, nc.test_a, steady::to_string(nc.solved.status));
    STDG_CHECK(nc.solved.status == steady::Status::certified && nc.rank_regular);
    STDG_CHECK(std::abs(r - target) <= 0.05);
    if (target < 1) {
      STDG_CHECK(smax > 1);  // the bound 1 would reject it
      STDG_CHECK(nc.test_a && nc.certificate.status == steady::Status::certified);
    } else {
      STDG_CHECK(!nc.test_a && nc.certificate.status == steady::Status::not_certified);
    }
  }
}

int main() { return stdg::test::run_all(); }
