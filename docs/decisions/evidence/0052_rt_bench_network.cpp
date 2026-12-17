// Evidence for ADR 0052 (real time and robustness): the APR1400 primary network
// (app/apr1400/primary.net) as a jct::EulerNetwork, measured on the head of PR #150 (WP-JCT,
// 08818f1), because the integration tip has no network residual yet. Not part of the build, not
// a test: it reports, it asserts nothing.
//
// Build: as tests/jct/test_jct_apr1400.cpp of that branch (same include paths, libraries and
// -DSTDG_SOURCE_DIR), Release. Run: ./rt_bench_network [N = 1..4]
//
// Model limits are those of test_jct_apr1400: one degree N for every pipe, stiffened-gas water,
// no wall friction, no heat structures, pumps as placeholders with constant dp. The start state
// is hydrostatic water flowing at 5 m/s in every pipe; it is not a steady state of the network,
// so the march is a transient that starts with a jump at every node (an operator-action-like
// disturbance), followed by its decay.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "jct_cases.hpp"

using namespace stdg;
namespace {
using clk = std::chrono::steady_clock;
real secs(clk::time_point a) { return std::chrono::duration<real>(clk::now() - a).count(); }

template <class F>
real time_of(F&& f) {
  real best = 1e300, total = 0;
  int reps = 1;
  while (total < 0.5) {
    const auto t0 = clk::now();
    for (int i = 0; i < reps; ++i) f();
    const real t = secs(t0);
    total += t;
    best = std::min(best, t / reps);
    if (t < 0.02) reps *= 4;
  }
  return best;
}

template <std::size_t N>
void run(const std::vector<real>& dts, int nslabs) {
  using Net = jct::EulerNetwork<euler::stiffened_gas, N>;
  std::ifstream f(std::string(STDG_SOURCE_DIR) + "/app/apr1400/primary.net");
  std::stringstream ss;
  ss << f.rdbuf();
  auto spec = net::parse_network(ss.str(), "primary.net");
  std::printf("declared degrees:");
  for (auto& p : spec.pipes) {
    std::printf(" %s=%d", p.name.c_str(), p.degree);
    p.degree = static_cast<int>(N);
  }
  std::printf("\n");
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
  {
    Net nt(nw, water);
    make(nt);
    std::size_t elems = 0;
    real hmin = 1e300, hmax = 0;
    std::printf("elements per pipe:");
    for (std::size_t p = 0; p < nt.num_pipes(); ++p) {
      const auto ne = static_cast<std::size_t>(nt.pipe(p).elements());
      elems += ne;
      std::printf(" %s=%zu", nw.pipes[p].name.c_str(), ne);
      for (index_t e = 0; e < nt.pipe(p).elements(); ++e) {
        hmin = std::min(hmin, nt.pipe(p).ds(e));
        hmax = std::max(hmax, nt.pipe(p).ds(e));
      }
    }
    const real c = std::sqrt(water.gamma * (p0 + water.p_inf) / rho);
    std::printf("\nNETWORK N=%zu: %zu pipes, %zu nodes, %zu elements, %zu unknowns (block %zu); h in [%.3f, %.3f] m; "
                "c = %.0f m/s: acoustic CFL 1 at dt = %.2e s, material CFL 1 (5 m/s) at dt = %.2e s\n",
                N, nt.num_pipes(), nt.nodes().size(), elems, nt.size(), static_cast<std::size_t>(Net::nb), hmin, hmax,
                c, hmin / c, hmin / 5.0);
    nt.set_dt(0.01);
    std::vector<real> U(nt.size()), R(nt.size()), V(nt.size(), 1.0), JV(nt.size());
    nt.initial_guess(U);
    precond::NetworkMatrix J(nt.structure());
    const real t_res = time_of([&] { nt.residual(U, R); });
    const real t_jac = time_of([&] { nt.jacobian(U, J); });
    const real t_jv = time_of([&] { J.apply(V, JV); });
    std::printf("KERNEL N=%zu: residual %.3e s (%.2f us/elem) | Jacobian assembly %.3e s (%.1f us/elem) | assembled J v %.3e s\n",
                N, t_res, 1e6 * t_res / static_cast<real>(elems), t_jac, 1e6 * t_jac / static_cast<real>(elems), t_jv);
    std::fflush(stdout);
  }
  for (const real dt : dts) {
    Net nt(nw, water);
    make(nt);
    solver::Context ctx;
    jct::NetworkStepper<Net> st(ctx, nt);
    std::vector<real> U;
    long newton = 0, krylov = 0, res = 0, setups = 0, maxn = 0, backtracks = 0;
    int done = 0;
    real worst = 0, first = 0;
    std::string msg;
    const auto t0 = clk::now();
    for (int k = 0; k < nslabs; ++k) {
      const auto ts = clk::now();
      const auto r = st.step(dt, U);
      const real w = secs(ts);
      if (k == 0) first = w;
      worst = std::max(worst, w);
      newton += r.stats.nonlinear_iterations;
      krylov += r.stats.linear_iterations;
      res += r.stats.residual_evaluations;
      setups += r.stats.preconditioner_setups;
      backtracks += r.stats.backtracks;
      maxn = std::max(maxn, r.stats.nonlinear_iterations);
      if (!r.converged()) {
        msg = std::string(solver::to_string(r.status)) + ": " + r.message;
        break;
      }
      ++done;
    }
    const real wall = secs(t0);
    const real attempts = static_cast<real>(done + (msg.empty() ? 0 : 1));
    std::printf("MARCH  N=%zu dt %.3e s | %d/%d slabs | wall/slab %.3e s (first %.3e, worst %.3e) | Newton/slab %.2f (max %ld) | "
                "Krylov/Newton %.2f | residuals/slab %.1f | setups/slab %.2f | backtracks %ld | real-time factor (wall/simulated) %.3e%s%s\n",
                N, dt, done, nslabs, wall / attempts, first, worst, static_cast<real>(newton) / attempts, maxn,
                newton > 0 ? static_cast<real>(krylov) / static_cast<real>(newton) : 0.0, static_cast<real>(res) / attempts,
                static_cast<real>(setups) / attempts, backtracks, wall / attempts / dt, msg.empty() ? "" : " | FAILED ",
                msg.c_str());
    std::fflush(stdout);
  }
}
}  // namespace

int main(int argc, char** argv) {
  const int N = argc > 1 ? std::atoi(argv[1]) : 0;
  const int ns = argc > 2 ? std::atoi(argv[2]) : 10;
  const std::vector<real> dts{0.001, 0.01, 0.05, 0.1, 0.2};
  if (N == 0 || N == 1) run<1>(dts, ns);
  if (N == 0 || N == 2) run<2>(dts, ns);
  if (N == 0 || N == 3) run<3>(dts, ns);
  if (N == 0 || N == 4) run<4>(dts, ns);
  return 0;
}
