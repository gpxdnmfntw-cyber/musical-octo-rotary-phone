// The pump in the network (P2, issue #167; ADR 0068 §3, ADR 0031 §5 to §7, ADR 0063): the
// homologous pump of stdg::pump as the model of a pump volume node of jct::EulerNetwork, head in
// row (M) of the discharge port, hydraulic power in the node energy, prescribed speed.
// Synthetic characteristic only (D30; the user's table is P7): tests/pump/pump_cases.hpp.
//
//  (a) The jets of pump::NetworkPump (value and d/d(mdot, rho, omega) of rho g H and tau_hyd
//      omega) against an independent closed form of the synthetic characteristic, differentiated
//      by complex steps, in all four quadrants.
//  (b) The port kernel with the pump head: dual against complex step.
//  (c) The exact network Jacobian against differences on every column (pump, volume, open ends,
//      gravity, time-dependent speed).
//  (d) Mass and energy: the change of the totals equals the residual totals including the pump
//      work, at arbitrary states.
//  (e) Head against flow at steady state in a small loop: KINSOL with its defaults (D16),
//      marched to steady state at several back pressures; p0(D) - p0(S) = rho_J g H(Q) of the
//      characteristic.
//  (f) The net format: the pump statement of #68 item 3 and its errors.

#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "pump_network_cases.hpp"
#include "stdg/net/error.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::pump;
namespace tc = stdg::pump::test_cases;
namespace nc = stdg::pump::network_cases;
using cplx = std::complex<real>;

namespace {

/// The synthetic characteristic in closed form, independent of HomologousCurve: from its
/// trigonometric coefficients, cos n theta = T_n(c) and sin n theta = s U_{n-1}(c), so W is a
/// polynomial in (c, s) and analytic in (a, v) away from the origin (complex steps apply).
template <class T>
T w_closed(const HomologousCurve& w, const T& c, const T& s) {
  const auto& e = w.cosine();
  const auto& o = w.sine();  // o[n-1] = o_n
  T Tm(1.0), Tn = c, Um(0.0), Un(1.0);  // T_0, T_1, U_{-1}, U_0
  T sum = T(e[0]);
  for (std::size_t n = 1; n < e.size(); ++n) {
    sum += e[n] * Tn;
    if (n - 1 < o.size()) sum += o[n - 1] * s * Un;
    const T Tp = 2.0 * c * Tn - Tm, Up = 2.0 * c * Un - Um;
    Tm = Tn;
    Tn = Tp;
    Um = Un;
    Un = Up;
  }
  return sum;
}
template <class T>
T rise_closed(const RatedData& r, const T& mdot, const T& rho, const T& omega) {
  const T a = omega / r.speed, v = mdot / (rho * r.flow), r2 = a * a + v * v, rr = std::sqrt(r2);
  return standard_gravity * rho * r.head * r2 * w_closed(tc::synthetic_head(), a / rr, v / rr);
}
template <class T>
T power_closed(const RatedData& r, const T& mdot, const T& rho, const T& omega) {
  const T a = omega / r.speed, v = mdot / (rho * r.flow), r2 = a * a + v * v, rr = std::sqrt(r2);
  return (r.torque / r.density) * rho * r2 * w_closed(tc::synthetic_torque(), a / rr, v / rr) * omega;
}
real sum_abs_weighted(const HomologousCurve& w) {
  real s = 0;
  for (std::size_t n = 0; n < w.cosine().size(); ++n) s += static_cast<real>((n + 1) * (n + 1)) * std::abs(w.cosine()[n]);
  for (std::size_t n = 0; n < w.sine().size(); ++n) s += static_cast<real>((n + 2) * (n + 2)) * std::abs(w.sine()[n]);
  return s;
}

/// The synthetic curves under one key (the exact characteristic, no table fit).
std::map<std::string, PumpCurves> exact_curves() { return {{"syn", {tc::synthetic_head(), tc::synthetic_torque()}}}; }

/// A gas pump for the ideal-gas networks of (b) to (d): rated 10 m3/s at 400 m, 100 rad/s.
const char* gas_pump_keys = "curves=syn H_R=400 Q_R=10 omega_R=100 rho_R=1.2 eta_R=0.8";

// Open network with gravity: reservoir, volume at an offset elevation, homologous pump with a
// time-dependent speed, open end.
std::string open_net() {
  return std::string(R"(stdg-net 1
gravity 0 0 -9.80665
pipe A
  point 0 0 0
  point 1 0 0.5
  area const 0.4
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
  point 3 0 0.2
  area const 0.3
  degree 2
  elements 2
endpipe
reservoir R A:start p=1.02e5 T=300
volume V1 V=0.2 z=0.6 A:end k_in=0.3 B:start k_out=0.5
pump PU V=0.05 )") + gas_pump_keys + R"( speed=ramp(0,1e-2,90,110) B:end k_in=0.4 C:start k_out=0.2
outflow O C:end p=1.0e5 T=300
)";
}

// Closed loop: volume V1 -> pipe A -> pump -> pipe B -> V1, no gravity (energy conserved).
std::string closed_net() {
  return std::string(R"(stdg-net 1
gravity 0 0 0
pipe A
  point 0 0 0
  point 2 0 0
  area const 0.3
  degree 2
  elements 3
endpipe
pipe B
  point 2 0 0
  point 0 0 0
  area const 0.3
  degree 2
  elements 3
endpipe
volume V1 V=0.3 B:end k_in=0.6 A:start
pump PU V=0.05 )") + gas_pump_keys + R"( speed=cgl(0,2e-3,95,100,104) A:end B:start
)";
}

real rho_of_T(real p, real T) { return p / (287.0 * T); }

template <class Net>
std::vector<real> random_state(Net& nt, unsigned seed, real noise) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<real> U(-1, 1);
  const euler::ideal_gas eos{1.4};
  nt.set_initial(
      [&](std::size_t pipe, real s, const dg::svec<2>& a) {
        const real p = static_cast<real>(pipe);
        const real rho = 1.2 * (1 + 0.05 * std::sin(2 * s + p));
        // Flow along +s, |u| >= 17 m/s: no port near the upwind switch u* = 0 within the
        // difference steps (the residual has a kink there, docs/jct.md §5).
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

using GasNet = jct::EulerNetwork<euler::ideal_gas, 2>;

jct::NetworkOptions gas_options(std::map<std::string, PumpCurves> curves = exact_curves()) {
  jct::NetworkOptions o;
  o.density_from_temperature = rho_of_T;
  o.pump_model = network_pump_model(std::move(curves));
  return o;
}

}  // namespace

// ---------------------------------------------------------------------------------- (a)
STDG_TEST(pump_jets_against_closed_form) {
  const RatedData r = tc::rated();
  PumpModel m;
  m.rated = r;
  m.head_curve = tc::synthetic_head();
  m.torque_curve = tc::synthetic_torque();
  const NetworkPump pw(m, net::TimeSeries::constant(r.speed));
  const real gam = solver::rounding_bound(pw.operation_count());
  const real Sh = sum_abs_weighted(tc::synthetic_head()), Sb = sum_abs_weighted(tc::synthetic_torque());
  real worst = 0;
  // Four quadrants of (a, v), the rated point and a point near v = 0.
  for (const auto& av : std::vector<std::array<real, 2>>{
           {1.0, 1.0}, {1.0, 0.6}, {0.9, 1.3}, {1.0, 1e-3}, {0.8, -0.4}, {-0.5, -0.9}, {-0.7, 0.3}, {0.05, 1.1}}) {
    const real rho = 740.0, omega = av[0] * r.speed, mdot = av[1] * r.flow * rho;
    const real r2 = av[0] * av[0] + av[1] * av[1];
    const std::array<real, 3> x{mdot, rho, omega};
    for (int q = 0; q < 2; ++q) {
      const jct::WorkJet j = q == 0 ? pw.pressure_rise(mdot, rho, omega) : pw.power(mdot, rho, omega);
      // Term size: the sum of |terms| of the series times the factors in front, with the
      // derivative weights (n+1)^2 (a derivative of cos n theta in c or s is O(n^2)).
      const real scale = q == 0 ? standard_gravity * rho * r.head * r2 * Sh
                                : (r.torque / r.density) * rho * r2 * Sb * std::abs(omega);
      const real f0 = q == 0 ? rise_closed<real>(r, mdot, rho, omega) : power_closed<real>(r, mdot, rho, omega);
      const real ev = std::abs(j.value - f0) / (gam * scale);
      worst = std::max(worst, ev);
      const std::array<real, 3> d{j.d_mdot, j.d_rho, j.d_omega};
      for (std::size_t k = 0; k < 3; ++k) {
        std::array<cplx, 3> xc{x[0], x[1], x[2]};
        const real h = 1e-30 * std::abs(x[k]);
        xc[k] += cplx(0, h);
        const cplx y = q == 0 ? rise_closed<cplx>(r, xc[0], xc[1], xc[2]) : power_closed<cplx>(r, xc[0], xc[1], xc[2]);
        const real ed = std::abs(y.imag() / h - d[k]) * std::abs(x[k]) / (gam * scale);
        worst = std::max(worst, ed);
      }
    }
  }
  std::printf("  pump jets vs closed form (value and d/d(mdot, rho, omega)): max error / (gamma_n term size) %.2e\n",
              worst);
  STDG_CHECK(worst <= 1);
}

// ---------------------------------------------------------------------------------- (b)
STDG_TEST(port_kernel_with_pump_vs_complex_step) {
  using D = euler::dual<7>;
  real worst = 0;
  for (const jct::Thermo th : {jct::Thermo{1.4, 0.0, 0.0}, jct::Thermo{4.4, 6.0e8, 0.0}}) {
    const bool liq = th.p_inf > 0;
    RatedData r = tc::rated();
    if (!liq) r = {400.0, 10.0, 100.0, 1.2, 1.2 * standard_gravity * 400 * 10 / (0.8 * 100), 0.0};
    PumpModel m;
    m.rated = r;
    m.head_curve = tc::synthetic_head();
    m.torque_curve = tc::synthetic_torque();
    const NetworkPump pw(m, net::TimeSeries::constant(r.speed));
    const real rho = liq ? 750.0 : 1.2, p = liq ? 1.55e7 : 1.0e5, E = th.rho_e(rho, p);
    const real gam = solver::rounding_bound(nc::Net::operation_count() + pw.operation_count());
    for (const int sigma : {-1, 1})
      for (const real vv : {0.9, -0.3}) {  // normal pumping and reverse flow through the pump
        jct::PortData pd;
        pd.area = 0.4;
        pd.outward_sign = sigma;
        pd.loss = {0.4, 0.2, 0.0, 0.0};
        pd.multiplicity = 1;
        const real ustar = vv * r.flow / pd.area;
        const real us = -sigma * ustar * 0.95;
        const real A = pd.area;
        const std::array<real, 3> q{A * rho * 1.01, A * rho * 1.01 * us, A * (th.rho_e(rho * 1.01, p) + 0.5 * rho * 1.01 * us * us)};
        const std::array<real, 7> x0{rho, E, ustar, p * 1.002, q[0], q[1], q[2]};
        auto outputs = [&](const auto& x) {
          using T = std::decay_t<decltype(x[0])>;
          jct::NodeSide<T> J;
          J.rho = x[0];
          J.p = th.pressure(x[0], x[1]);
          J.h = th.enthalpy(x[0], J.p);
          const auto rr = jct::port_point<T>(th, pd, J, x[2], x[3], {x[4], x[5], x[6]}, 0.0, false, &pw, r.speed);
          STDG_CHECK(rr.valid);
          return std::array<T, 5>{rr.C, rr.M, rr.flux[0], rr.flux[2], rr.rise};
        };
        std::array<D, 7> xd{};
        for (std::size_t j = 0; j < 7; ++j) xd[j] = D::variable(x0[j], j);
        const auto yd = outputs(xd);
        for (std::size_t j = 0; j < 7; ++j) {
          std::array<cplx, 7> xc{};
          const real hj = 1e-30 * std::max(1.0, std::abs(x0[j]));
          for (std::size_t i = 0; i < 7; ++i) xc[i] = cplx(x0[i], i == j ? hj : 0.0);
          const auto yc = outputs(xc);
          for (std::size_t i = 0; i < yd.size(); ++i) {
            real ref = 0;
            for (std::size_t k = 0; k < 7; ++k) ref = std::max(ref, std::abs(yd[i].d[k]) * std::max(1.0, std::abs(x0[k])));
            ref /= std::max(1.0, std::abs(x0[j]));
            if (ref > 0) worst = std::max(worst, std::abs(yc[i].imag() / hj - yd[i].d[j]) / (gam * ref));
          }
        }
        STDG_CHECK(yd[4].v != 0);  // the discharge row carries the pump's rise
      }
  }
  std::printf("  port kernel with pump head: max |dual - complex step| / (gamma_n scale) %.2e\n", worst);
  STDG_CHECK(worst <= 1);
}

// ---------------------------------------------------------------------------------- (c)
STDG_TEST(network_jacobian_with_pump) {
  const auto nw = jct_test::build(open_net());
  GasNet nt(nw, euler::ideal_gas{1.4}, gas_options());
  const auto& pu = nt.node(nt.node_index("PU"));
  STDG_CHECK(pu.model == jct::NodeModel::pump && pu.work != nullptr);
  const auto X = random_state(nt, 11, 0.05);
  std::vector<real> M(nt.size());
  nt.magnitude(M);
  std::vector<std::size_t> cols(nt.size());
  for (std::size_t i = 0; i < cols.size(); ++i) cols[i] = i;
  const real e = jct_test::jacobian_error(nt, X, cols, M);
  // The pump acts: discharge row (M) carries a rise, the node receives work.
  const auto rep = nt.port_report(X, nt.node_index("PU"), 0);
  std::printf("  open network with a homologous pump (%zu unknowns): |J - D| / uncertainty %.2e; "
              "discharge u* %.2f m/s, work %.3e W\n",
              nt.size(), e, rep[1].u, rep[1].work);
  STDG_CHECK(rep[1].work > 0);
  STDG_CHECK(e <= 1);
}

STDG_TEST(cost_per_residual_and_jacobian) {
  // ADR 0068 §6: the cost a piece adds per residual and per Jacobian, reported (wall time on
  // this machine; not asserted). The same network with the dp= placeholder is the reference.
  std::string placeholder = open_net();
  const auto at = placeholder.find(gas_pump_keys);
  placeholder.replace(at, std::string(gas_pump_keys).size(), "dp=5000");
  const auto speed = placeholder.find("speed=ramp(0,1e-2,90,110) ");
  placeholder.erase(speed, std::string("speed=ramp(0,1e-2,90,110) ").size());
  const auto nw_h = jct_test::build(open_net()), nw_p = jct_test::build(placeholder);
  // Curves at the degree of a run, M = 128 (the synthetic table fitted as test_pump_curves does).
  static const HomologousData d = tc::synthetic_tables();
  const std::map<std::string, PumpCurves> c128{{"syn", {fit_table(d.head, 128).curve, fit_table(d.torque, 128).curve}}};
  GasNet nh(nw_h, euler::ideal_gas{1.4}, gas_options(c128)), np(nw_p, euler::ideal_gas{1.4}, gas_options());
  const auto Xh = random_state(nh, 11, 0.05), Xp = random_state(np, 11, 0.05);
  auto time = [](auto&& f, int reps) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
  };
  std::vector<real> R(nh.size());
  precond::NetworkMatrix Jh(nh.structure()), Jp(np.structure());
  const double rh = time([&] { nh.residual(Xh, R); }, 200), rp = time([&] { np.residual(Xp, R); }, 200);
  const double jh = time([&] { nh.jacobian(Xh, Jh); }, 50), jp = time([&] { np.jacobian(Xp, Jp); }, 50);
  std::printf("  residual %.1f us (placeholder %.1f us), Jacobian %.1f us (placeholder %.1f us); "
              "pump evaluation: %ld operations declared (M = %zu)\n",
              rh, rp, jh, jp, nh.node(nh.node_index("PU")).work->operation_count(),
              c128.at("syn").head.degree());
}

// ---------------------------------------------------------------------------------- (d)
STDG_TEST(conservation_with_pump_work) {
  const auto nw = jct_test::build(closed_net());
  GasNet nt(nw, euler::ideal_gas{1.4}, gas_options());
  const real gamma = solver::rounding_bound(GasNet::operation_count());
  for (unsigned seed = 3; seed < 6; ++seed) {
    const auto X = random_state(nt, seed, 0.1);
    std::vector<real> R(nt.size());
    nt.residual(X, R);
    const auto rt = nt.residual_totals(X, R);
    // Pump work of the slab, (dt/2) int tau_hyd omega dtau (Clenshaw-Curtis on the padded nodes).
    real work = 0;
    for (std::size_t k = 0; k < GasNet::gt; ++k)
      work += 0.5 * nt.dt() * GasNet::cc_weights()[k] * nt.port_report(X, nt.node_index("PU"), k)[1].work;
    const auto before = nt.totals();
    nt.accept(X);
    const auto after = nt.totals();
    const real dm = after[0] - before[0] - rt[0], de = after[1] - before[1] - rt[1];
    std::printf("  seed %u: mass defect %.2e (of %.3e), energy defect %.2e (of %.3e); pump work %.3e J\n", seed, dm,
                before[0], de, before[1], work);
    STDG_CHECK(std::abs(dm) <= gamma * before[0]);
    STDG_CHECK(std::abs(de) <= gamma * before[1]);
    STDG_CHECK(work > 0);
  }
}

// ---------------------------------------------------------------------------------- (e)
STDG_TEST(steady_head_against_flow) {
  const RatedData r = nc::rated();
  const auto curves = exact_curves();
  auto w_ref = [](real c, real s) { return w_closed(tc::synthetic_head(), c, s); };
  std::printf("  %6s %8s %14s %14s %10s %10s %6s %7s\n", "v0", "v", "p0(D)-p0(S)", "rho g H(Q)", "defect", "bound",
              "slabs", "Newton");
  real prev_h = std::numeric_limits<real>::infinity();
  for (const real v0 : {0.6, 0.8, 1.0, 1.2}) {
    // Back pressure from the incompressible estimate rho g H(v0) = p_RB + rho u^2/2 - p_RA.
    const real rho = nc::rho_of_T(nc::p_suction, nc::T_res), u = v0 * r.flow / nc::area, r2 = 1 + v0 * v0;
    const real h = r2 * w_ref(1 / std::sqrt(r2), v0 / std::sqrt(r2));
    const real p_back = nc::p_suction + rho * standard_gravity * r.head * h - 0.5 * rho * u * u;
    const auto op = nc::operating_point(curves, "syn", p_back, v0, w_ref);
    STDG_CHECK(op.converged && op.stationary);
    const real defect = op.dp0 - op.rise;
    std::printf("  %6.2f %8.6f %14.6e %14.6e %10.2e %10.2e %6d %7ld\n", v0, op.v, op.dp0, op.rise, defect, op.bound,
                op.slabs, op.newton);
    STDG_CHECK(std::abs(defect) <= op.bound);
    // The head falls with flow at speed omega_R (the synthetic characteristic, pump_cases.hpp).
    const real hm = op.dp0 / (op.rho * standard_gravity * r.head);
    STDG_CHECK(hm < prev_h);
    prev_h = hm;
  }
}

STDG_TEST(steady_head_synthetic_table) {
  // The run's path: the synthetic eight-octant table (kinks at every table point, as tabulated
  // data have), fitted at M = 128 (ADR 0031 §8). The steady relation holds for the fitted
  // curve; its distance from the table interpolant at the operating point is the fit error
  // there, reported with the fit error at the table points (not judged, ADR 0031 §8).
  const RatedData r = nc::rated();
  static const HomologousData d = tc::synthetic_tables();
  const TableFit fh = fit_table(d.head, 128), fb = fit_table(d.torque, 128);
  const std::map<std::string, PumpCurves> curves{{"table", {fh.curve, fb.curve}}};
  auto w_fit = [&](real c, real s) { return fh.curve.w(c, s); };
  const real v0 = 0.9, rho = nc::rho_of_T(nc::p_suction, nc::T_res), u = v0 * r.flow / nc::area, r2 = 1 + v0 * v0;
  const real p_back =
      nc::p_suction + rho * standard_gravity * r.head * r2 * w_fit(1 / std::sqrt(r2), v0 / std::sqrt(r2)) - 0.5 * rho * u * u;
  const auto op = nc::operating_point(curves, "table", p_back, v0, w_fit);
  STDG_CHECK(op.converged && op.stationary);
  const real rr = std::sqrt(1 + op.v * op.v);
  const real h_meas = op.dp0 / (op.rho * standard_gravity * r.head);
  const real h_table = (1 + op.v * op.v) * d.head.w(1 / rr, op.v / rr);
  std::printf("  v = %.6f: h measured %.7f, table %.7f, difference %.2e (fit error at the table points %.2e); "
              "defect %.2e Pa, bound %.2e Pa\n",
              op.v, h_meas, h_table, h_meas - h_table, fh.max_error, op.dp0 - op.rise, op.bound);
  STDG_CHECK(std::abs(op.dp0 - op.rise) <= op.bound);
}

// ---------------------------------------------------------------------------------- (f)
STDG_TEST(pump_statement_format) {
  // A homologous pump builds; its data reach net::Node.
  const auto nw = jct_test::build(closed_net());
  const auto& n = nw.nodes[nw.node_index("PU")];
  STDG_CHECK(n.curves == "syn");
  STDG_CHECK(n.params.count("speed") == 1 && n.params.count("eta_R") == 1);
  const RatedData r = rated_from_node(n);
  STDG_CHECK_CLOSE(r.torque, 1.2 * standard_gravity * 400 * 10 / (0.8 * 100), 1e-12 * r.torque);
  // Errors: both or neither of dp/curves; missing rated data; non-constant rated data; both
  // tau_R and eta_R; rated data on a placeholder; unknown key at the network.
  auto fails = [](const std::string& pump_line, const char* what) {
    const std::string t = std::string("stdg-net 1\npipe A\n  point 0 0 0\n  point 1 0 0\n  area const 0.1\nendpipe\n"
                                      "pipe B\n  point 1 0 0\n  point 2 0 0\n  area const 0.1\nendpipe\n"
                                      "wall W1 A:start\nwall W2 B:end\n") + pump_line + "\n";
    try {
      (void)jct_test::build(t);
    } catch (const std::exception& e) {
      const bool ok = std::string(e.what()).find(what) != std::string::npos;
      if (!ok) std::printf("    unexpected message: %s\n", e.what());
      return ok;
    }
    return false;
  };
  STDG_CHECK(fails("pump P V=1 A:end B:start", "exactly one of curves"));
  STDG_CHECK(fails("pump P V=1 dp=1 curves=k H_R=1 Q_R=1 omega_R=1 rho_R=1 eta_R=0.8 speed=1 A:end B:start",
                   "exactly one of curves"));
  STDG_CHECK(fails("pump P V=1 curves=k Q_R=1 omega_R=1 rho_R=1 eta_R=0.8 speed=1 A:end B:start", "needs H_R"));
  STDG_CHECK(fails("pump P V=1 curves=k H_R=ramp(0,1,1,2) Q_R=1 omega_R=1 rho_R=1 eta_R=0.8 speed=1 A:end B:start",
                   "H_R must be a positive constant"));
  STDG_CHECK(fails("pump P V=1 curves=k H_R=1 Q_R=1 omega_R=1 rho_R=1 eta_R=0.8 tau_R=3 speed=1 A:end B:start",
                   "exactly one of tau_R"));
  STDG_CHECK(fails("pump P V=1 curves=k H_R=1 Q_R=1 omega_R=1 rho_R=1 eta_R=0.8 A:end B:start", "needs speed"));
  STDG_CHECK(fails("pump P V=1 dp=1 H_R=1 A:end B:start", "belongs to a homologous pump"));
  // The network needs a model for a curves= pump, and the factory needs the key.
  bool thrown = false;
  try {
    GasNet nt(nw, euler::ideal_gas{1.4}, jct::NetworkOptions{});
  } catch (const contract_violation& e) {
    thrown = std::string(e.what()).find("pump_model is required") != std::string::npos;
  }
  STDG_CHECK(thrown);
  thrown = false;
  try {
    jct::NetworkOptions o;
    o.pump_model = network_pump_model({{"other", {tc::synthetic_head(), tc::synthetic_torque()}}});
    GasNet nt(nw, euler::ideal_gas{1.4}, o);
  } catch (const contract_violation& e) {
    thrown = std::string(e.what()).find("no curves for key 'syn'") != std::string::npos;
  }
  STDG_CHECK(thrown);
}

int main() { return stdg::test::run_all(); }
