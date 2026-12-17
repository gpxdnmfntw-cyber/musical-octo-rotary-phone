// WP-PERF benchmark harness, the APR1400 primary network (issue #154; ADR 0052 E3). From
// docs/decisions/evidence/0052_rt_bench_network.cpp of ADR 0052.
//
// app/apr1400/primary.net as a jct::EulerNetwork with one degree N for every pipe, stiffened-gas
// water, no wall friction, no heat structures, pumps as placeholders (the limits of
// test_jct_apr1400). Start state: hydrostatic water at 5 m/s in every pipe. It is not a steady state
// of the network, so the march starts with a jump at every node (a proxy for an operator action)
// followed by its decay. For each N: unit costs (residual, Jacobian assembly, assembled J v), then
// marches through jct::NetworkStepper at 50, 100 and 200 ms in the three profiles of
// perf_util.hpp.
//
// Run: bench_perf_network [--quick] [--json FILE] [N...]
// The output reports; nothing is asserted about a number (ADR 0052 §7, D42).

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "jct_cases.hpp"
#include "perf_util.hpp"
#include "stdg/jct/solve.hpp"

using namespace stdg;
namespace {

bool quick = false;
perf::Report report;

/// One slab, kept out of line: inlined into run<N>(), GCC 13 at -O3 reports a false
/// -Wstringop-overflow in the std::fill of SystemSlab::initial_guess.
template <class Stepper>
[[gnu::noinline]] solver::SolveResult step_once(Stepper& st, real dt, std::vector<real>& U) {
  return st.step(dt, U);
}

template <std::size_t N>
void run() {
  using Net = jct::EulerNetwork<euler::stiffened_gas, N>;
  std::ifstream f(std::string(STDG_SOURCE_DIR) + "/app/apr1400/primary.net");
  std::stringstream ss;
  ss << f.rdbuf();
  auto spec = net::parse_network(ss.str(), "primary.net");
  for (auto& p : spec.pipes) p.degree = static_cast<int>(N);
  const auto nw = net::build_network(spec);
  const euler::stiffened_gas water{};
  const real rho = 745, p0 = 15.5e6;
  auto make = [&](Net& nt) {
    nt.set_initial(
        [&](std::size_t, real s, const dg::svec<2>& a) {
          return euler::to_conservative(water, rho * (1 + 1e-3 * std::sin(s)), 5.0, p0 - rho * a[1], a[0]);
        },
        [&](std::size_t j) { return std::array<real, 2>{rho, p0 - rho * nt.node(j).phi}; });
  };
  long elems = 0;
  {
    Net nt(nw, water);
    make(nt);
    for (std::size_t p = 0; p < nt.num_pipes(); ++p) elems += nt.pipe(p).elements();
    nt.set_dt(0.1);
    std::vector<real> U(nt.size()), R(nt.size()), V(nt.size(), 1.0), JV(nt.size());
    nt.initial_guess(U);
    precond::NetworkMatrix J(nt.structure());
    const real mt = quick ? 0.1 : 0.5;
    const real t_res = perf::time_of([&] { nt.residual(U, R); }, mt);
    const real t_jac = perf::time_of([&] { nt.jacobian(U, J); }, mt);
    // Factorization and solve of the network preconditioner (line/Schur, D17-equilibrated as in
    // the stepper is not needed for the cost).
    precond::NetworkSolver sol(J, {});
    const real t_fac = perf::time_of([&] { (void)sol.factorize(); }, mt);
    (void)sol.factorize();
    const real t_sol = perf::time_of([&] {
      JV = V;
      sol.solve_in_place(JV);
    }, mt);
    // Matrix-free J v (JvMode::tangent): the product at a linearized iterate, and the
    // linearization of a new iterate (ports and pipe linearizations) with its first product.
    nt.linearize_ports(U);
    const real t_tan = perf::time_of([&] { nt.jacobian_times_vector(U, V, JV); }, mt);
    std::vector<real> U2 = U;
    for (std::size_t i = 0; i < U2.size(); ++i) U2[i] *= 1 + 1e-9;
    bool flip = false;
    const real t_lin = perf::time_of([&] {
      const auto& Ux = flip ? U2 : U;
      flip = !flip;
      nt.linearize_ports(Ux);
      nt.jacobian_times_vector(Ux, V, JV);
    }, mt) - t_tan;
    const real e = static_cast<real>(elems);
    std::printf("KERNEL primary.net N=%zu: matrix-free J v %.3g us/elem, linearization of a new iterate %.3g us/elem "
                "(assembly %.3g us/elem)\n",
                N, 1e6 * t_tan / e, 1e6 * t_lin / e, 1e6 * t_jac / e);
    // "jv" is the matrix-free product of the stepper (JvMode::tangent) at a linearized iterate.
    perf::KernelRow row{"primary.net", static_cast<int>(N), elems, static_cast<long>(Net::nb),
                        static_cast<long>(nt.size()), t_res / e, t_tan / e, t_jac / e, t_fac / e, t_sol / e};
    report.kernels.push_back(row);
  }
  const index_t ns = quick ? 5 : 10;
  const std::vector<std::pair<real, const char*>> steps =
      quick ? std::vector<std::pair<real, const char*>>{{0.1, "100 ms"}}
            : std::vector<std::pair<real, const char*>>{{0.05, "50 ms"}, {0.1, "100 ms"}, {0.2, "200 ms"}};
  for (const auto& [dt, label] : steps) {
    std::vector<real> ref, Umag;
    for (const perf::Profile& pr : perf::profiles()) {
      Net nt(nw, water);
      make(nt);
      solver::Context ctx;
      solver::KinsolOptions ko;
      ko.reuse = pr.reuse();
      jct::NetworkStepper<Net> st(ctx, nt, ko, {pr.source});
      std::vector<real> U;
      perf::MarchCounter mc;
      mc.row.model = "primary.net";
      mc.row.profile = pr.name;
      mc.row.step = label;
      mc.row.N = static_cast<int>(N);
      mc.row.elements = elems;
      mc.row.dt = dt;
      mc.row.slabs = ns;
      long attempts = 0;
      for (index_t k = 0; k < ns; ++k) {
        const auto t0 = perf::clk::now();
        const auto r = step_once(st, dt, U);
        mc.add(r, perf::secs(t0));
        ++attempts;
        if (!r.converged()) {
          mc.row.failure = r.message;
          break;
        }
        ++mc.row.done;
      }
      mc.finish(attempts, st.stats().assemblies);
      if (mc.row.failure.empty()) {
        if (ref.empty()) {
          ref = U;
          Umag.assign(U.size(), 1.0);
          nt.magnitude(Umag);
        } else {
          real d = 0;
          for (std::size_t i = 0; i < U.size(); ++i) d = std::max(d, std::abs(U[i] - ref[i]) / Umag[i]);
          mc.row.diff = d;
        }
      }
      report.marches.push_back(mc.row);
      report.print_march(mc.row);
    }
  }
}

std::string machine() {
  std::string cpu = "unknown CPU";
  std::ifstream f("/proc/cpuinfo");
  for (std::string line; std::getline(f, line);) {
    if (line.rfind("model name", 0) == 0) {
      cpu = line.substr(line.find(':') + 2);
      break;
    }
  }
#ifdef __VERSION__
  return cpu + "; compiler " + __VERSION__;
#else
  return cpu;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  std::string json = "perf_network.json";
  std::vector<int> degrees;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--quick") == 0) quick = true;
    else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json = argv[++i];
    else degrees.push_back(std::atoi(argv[i]));
  }
  if (degrees.empty()) degrees = {1, 2, 3, 4};
  report.machine = machine();
  std::printf("# WP-PERF harness, APR1400 primary network\n\nMachine: %s. One thread.\n", report.machine.c_str());
  std::printf("Profiles: reference = no reuse, T at every predictor (verification profile); held-P = factorization "
              "held across slabs, Krylov budget 10; held-P+T = held-P with T from the held linearization (#91).\n");
  perf::Report::march_header();
  for (const int N : degrees) {
    if (N == 1) run<1>();
    if (N == 2) run<2>();
    if (N == 3) run<3>();
    if (N == 4) run<4>();
  }
  perf::Report::kernel_header();
  for (const auto& k : report.kernels) report.print_kernel(k);
  std::printf("(network kernels per element: Exact J v = matrix-free product at a linearized iterate; Factorization "
              "and Solve = network line/Schur preconditioner)\n");
  report.write_json(json);
  std::printf("\nMachine-readable: %s\n", json.c_str());
  return 0;
}
