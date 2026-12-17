// WP-PERF benchmark harness, single pipe (issue #154; ADR 0052 E1 and E2). From
// docs/decisions/evidence/0052_rt_bench.cpp of ADR 0052.
//
// Cases
//   W   SystemSlab<EulerLaw<stiffened_gas>, N>, periodic pipe of K = 40 elements, water at
//       15.5 MPa and 5 m/s with a smooth wave, h = 0.5 m (E1, E2)
//   B   SystemSlab<bn::law (water, steam, N2), N>, K = 8 periodic elements, pressure and velocity
//       relaxation, the lock and Dalton forces (the case of tests/bn/test_bn_system_slab.cpp)
// For each: unit costs per element (residual, exact J v, line Jacobian assembly, block-tridiagonal
// factorization, solve), then marches with KINSOL defaults (D16), the D17 scaling, exact J v and
// the line preconditioner in the three profiles of perf_util.hpp: wall time per slab, Newton,
// Krylov, set-ups and assemblies per slab, and the difference of the final state to the
// reference profile in the D17 magnitudes U.
//
// Run: bench_perf [--quick] [--json FILE] [water|bn]...
// The output reports; nothing is asserted about a number (ADR 0052 §7, D42).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numbers>
#include <string>
#include <vector>

#include "bn_test_util.hpp"
#include "perf_util.hpp"
#include "stdg/dg/dg.hpp"
#include "stdg/dg/euler_law.hpp"

using namespace stdg;
namespace {

constexpr real pi = std::numbers::pi;
bool quick = false;
perf::Report report;

std::vector<real> uniform_breaks(std::size_t K, real L) {
  std::vector<real> b(K + 1);
  for (std::size_t i = 0; i <= K; ++i) b[i] = L * static_cast<real>(i) / static_cast<real>(K);
  return b;
}

template <class Slab, std::size_t N>
std::vector<typename Slab::aux_series> unit_fields(std::size_t K) {
  std::vector<typename Slab::aux_series> f(K);
  for (auto& fe : f) {
    std::array<real, N + 1> va{}, vp{};
    va.fill(1.0);
    fe[0] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(va));
    fe[1] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(vp));
  }
  return f;
}

template <class Slab>
void kernels(const char* model, int N, Slab& s, real dt) {
  s.set_dt(dt);
  const auto n = static_cast<std::size_t>(s.size());
  const index_t K = s.elements();
  std::vector<real> U(n), R(n), V(n, 1.0), JV(n);
  s.initial_guess(U);
  const std::vector<index_t> off{0, static_cast<index_t>(n)};
  const dg::SlabState st(U, off);
  const real mt = quick ? 0.1 : 0.3;
  const real t_res = perf::time_of([&] { s.residual(U, R); }, mt);
  const real t_jv = perf::time_of([&] { s.tangent(U, V, JV); }, mt);
  dg::BlockTridiagonal T(K, static_cast<index_t>(Slab::nb), s.periodic());
  const real t_jac = perf::time_of([&] {
    T.set_zero();
    s.line_jacobian(st, 0, T);
  }, mt);
  const real t_fac = std::max(real{0}, perf::time_of([&] {
    T.set_zero();
    s.line_jacobian(st, 0, T);
    (void)T.factorize();
  }, mt) - t_jac);
  T.set_zero();
  s.line_jacobian(st, 0, T);
  (void)T.factorize();
  const real t_sol = perf::time_of([&] {
    JV = V;
    T.solve_in_place(JV);
  }, mt);
  const real k = static_cast<real>(K);
  perf::KernelRow row{model, N, K, static_cast<long>(Slab::nb), static_cast<long>(n),
                      t_res / k, t_jv / k, t_jac / k, t_fac / k, t_sol / k};
  report.print_kernel(row);
  report.kernels.push_back(row);
}

/// One march per profile from the same start state; the first profile is the reference.
template <class MakeSlab>
void marches(const char* model, int N, MakeSlab make, real dt, const char* step, index_t nslabs) {
  std::vector<real> ref, Umag;
  for (const perf::Profile& pr : perf::profiles()) {
    auto s = make();
    s.set_dt(dt);
    dg::SlabSystem sys;
    sys.add(s);
    solver::KinsolOptions ko;
    ko.reuse = pr.reuse();
    solver::Context ctx;
    solver::KinsolSolver kin(ctx, sys.problem({dg::SlabSystem::Preconditioner::line, true, pr.source}), ko);
    const auto n = static_cast<std::size_t>(sys.size());
    std::vector<real> U(n);
    perf::MarchCounter mc;
    mc.row.model = model;
    mc.row.profile = pr.name;
    mc.row.step = step;
    mc.row.N = N;
    mc.row.elements = s.elements();
    mc.row.dt = dt;
    mc.row.slabs = nslabs;
    long attempts = 0;
    for (index_t k = 0; k < nslabs; ++k) {
      s.initial_guess(U);
      const auto t0 = perf::clk::now();
      const solver::SolveResult r = kin.solve(U);
      mc.add(r, perf::secs(t0));
      ++attempts;
      if (!r.converged()) {
        mc.row.failure = r.message;
        break;
      }
      ++mc.row.done;
      s.accept(U);
    }
    mc.finish(attempts, sys.linearization_stats().assemblies);
    if (mc.row.failure.empty()) {
      if (ref.empty()) {
        ref = U;
        Umag.assign(n, 1.0);
        const std::vector<index_t> off{0, static_cast<index_t>(n)};
        (void)s.magnitude(dg::SlabState(ref, off), 0, Umag);
      } else {
        real d = 0;
        for (std::size_t i = 0; i < n; ++i) d = std::max(d, std::abs(U[i] - ref[i]) / Umag[i]);
        mc.row.diff = d;
      }
    }
    report.print_march(mc.row);
    report.marches.push_back(mc.row);
  }
}

// ------------------------------------------------------------------ single-phase water
template <std::size_t N>
dg::SystemSlab<dg::EulerLaw<euler::stiffened_gas>, N> water_slab(std::size_t K) {
  using Eos = euler::stiffened_gas;
  using Slab = dg::SystemSlab<dg::EulerLaw<Eos>, N>;
  const Eos eos{bn::test::water.gamma, bn::test::water.p_inf};
  const real L = 0.5 * static_cast<real>(K), rho0 = 720.0, u0 = 5.0, p0 = 15.5e6;
  Slab s(dg::EulerLaw<Eos>{eos}, uniform_breaks(K, L), unit_fields<Slab, N>(K));
  s.set_initial_project([=](real x) {
    const real w = std::sin(2 * pi * x / L);
    return euler::to_conservative(eos, rho0 * (1 + 1e-3 * w), u0 * (1 + 0.1 * w), p0 * (1 + 1e-4 * w), 1.0);
  });
  return s;
}

template <std::size_t N>
void water_kernels() {
  constexpr std::size_t K = 40;
  auto s = water_slab<N>(K);
  kernels("W water", static_cast<int>(N), s, 0.1);
}

template <std::size_t N>
void water_marches() {
  constexpr std::size_t K = 40;
  const index_t ns = quick ? 8 : 20;
  marches("W water", static_cast<int>(N), [] { return water_slab<N>(K); }, 0.1, "100 ms", ns);
}

// ------------------------------------------------------------------ BN n = 3
template <std::size_t N>
dg::SystemSlab<bn::test::law3, N> bn_slab(std::size_t K, real L) {
  using namespace stdg::bn;
  using namespace stdg::bn::test;
  using Slab = dg::SystemSlab<law3, N>;
  law3 Lw(std::tuple{water, steam, nitrogen()});
  Lw.relax.tau_star = 1e-4;
  Lw.relax.kappa_p = relaxation<3>::uniform(1e-4);
  Lw.relax.kappa_u = relaxation<3>::uniform(3e3);
  Slab s(Lw, uniform_breaks(K, L), unit_fields<Slab, N>(K));
  const auto eos = s.law().eos;
  s.set_initial_project([eos, L](real x) {
    const real sn = std::sin(2 * pi * x / L), cs = std::cos(2 * pi * x / L);
    primitive_data<3> w{};
    const real a0 = 0.4 + 0.1 * sn;
    const real x1 = 0.6 + 0.05 * cs;
    w.alpha = {0.0, x1 * (1 - a0), (1 - x1) * (1 - a0)};
    w.rho = {780.0 + 10.0 * cs, 36.0 + 2.0 * sn, 40.0 - 1.5 * sn};
    w.u = {1.0 + 0.5 * sn, 2.0 + 0.3 * cs, 1.5 - 0.4 * sn};
    w.p = {7.0e6 * (1 + 0.01 * sn), 7.0e6 * (1 + 0.012 * sn + 0.001), 7.0e6 * (1 + 0.012 * sn)};
    return to_conservative(eos, w, 1.0);
  });
  return s;
}

template <std::size_t N>
real bn_step() {
  constexpr std::size_t K = 8;
  const real L = 1.0, h = L / static_cast<real>(K);
  real smax = 0;
  auto s = bn_slab<N>(K, L);
  for (std::size_t e = 0; e < K; ++e)
    smax = std::max(smax, s.law().max_speed(s.value(static_cast<index_t>(e), 0.0), {1.0, 0.0}));
  return 50 * h / smax;  // acoustic CFL 50
}

template <std::size_t N>
void bn_kernels() {
  auto s = bn_slab<N>(8, 1.0);
  kernels("B BN n=3", static_cast<int>(N), s, bn_step<N>());
}

template <std::size_t N>
void bn_marches() {
  const index_t ns = quick ? 4 : 10;
  marches("B BN n=3", static_cast<int>(N), [] { return bn_slab<N>(8, 1.0); }, bn_step<N>(), "acoustic CFL 50", ns);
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
  std::string json = "perf_single_pipe.json";
  std::vector<std::string> what;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--quick") == 0) quick = true;
    else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json = argv[++i];
    else what.emplace_back(argv[i]);
  }
  auto want = [&](const char* w) { return what.empty() || std::find(what.begin(), what.end(), w) != what.end(); };
  report.machine = machine();
  std::printf("# WP-PERF harness, single pipe\n\nMachine: %s. One thread. Unit costs in microseconds per element.\n",
              report.machine.c_str());
  std::printf("Profiles: reference = no reuse, T at every predictor (verification profile); held-P = factorization "
              "held across slabs, Krylov budget 10; held-P+T = held-P with T from the held linearization (#91).\n");
  if (want("water")) {
    perf::Report::kernel_header();
    water_kernels<1>();
    water_kernels<2>();
    water_kernels<3>();
    water_kernels<4>();
    perf::Report::march_header();
    water_marches<1>();
    water_marches<2>();
    water_marches<3>();
    water_marches<4>();
  }
  if (want("bn")) {
    perf::Report::kernel_header();
    bn_kernels<1>();
    bn_kernels<2>();
    bn_kernels<3>();
    perf::Report::march_header();
    bn_marches<1>();
    bn_marches<2>();
    if (!quick) bn_marches<3>();
  }
  report.write_json(json);
  std::printf("\nMachine-readable: %s\n", json.c_str());
  return 0;
}
