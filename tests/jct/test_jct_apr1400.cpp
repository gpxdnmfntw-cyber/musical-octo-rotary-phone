// The APR1400 primary system net (app/apr1400/primary.net, WP-DATA) as an EulerNetwork
// (WP-JCT, issue #87): every node statement of the file gets a junction model (volume
// nodes, including the junction JSURGE and the four RCPs as pump placeholders with their
// volumes, T6 §8.4; the pump model of PR #114 is not coupled yet), the residual is finite at
// a flowing hydrostatic water state, the network conserves mass to round-off (T6 Prop 4.2),
// the exact Jacobian agrees with differences of the residual on all node columns and on
// sampled pipe columns, and the first slab from rest converges in a few Krylov iterations
// (PR #150 review, B2). The pressurizer is the pressure boundary of gate M1, a reservoir at the
// upper end of the surge line (ADR 0070, PR #153); the stiffened gas takes its density from
// NetworkOptions::density_from_temperature, here the constant 745 kg/m3 of the test water.
//
// Model limits of this test (see docs/jct.md): the file declares degree 4 for every pipe
// (ADR 0071 s3); one degree per network solve, so the network degree N = 4 is given as a run
// input (net::BuildOptions::degree) and the degree keys are ignored. Water is
// the stiffened gas of L1-A (IF97 enters with L2); pipe friction (`dh`, `roughness`) is not
// part of the L1-B Euler law and is ignored.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>

#include "jct_cases.hpp"
#include "stdg/jct/solve.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace jct_test;

namespace {

constexpr std::size_t N = 4;
using Net = jct::EulerNetwork<euler::stiffened_gas, N>;

/// The stiffened gas has no temperature: the reservoir PZR gets the density of the test water.
jct::NetworkOptions options() {
  jct::NetworkOptions o;
  o.density_from_temperature = [](real, real) { return 745.0; };
  return o;
}

net::Network load_primary(bool pumps_off = false) {
  std::ifstream f(std::string(STDG_SOURCE_DIR) + "/app/apr1400/primary.net");
  std::stringstream ss;
  ss << f.rdbuf();
  auto spec = net::parse_network(ss.str(), "primary.net");
  if (pumps_off)
    for (auto& n : spec.nodes)
      if (n.kind == net::NodeKind::pump) n.params["dp"] = net::TimeSeries::constant(0.0);
  // The network degree is a run input (ruling on #87, item 6). Every pipe of primary.net is
  // written at degree 4 (ADR 0071 s3), so a degree-4 run ignores no degree key and has no notes.
  return net::build_network(spec, net::BuildOptions{.degree = static_cast<int>(N)});
}

}  // namespace

STDG_TEST(apr1400_primary_network) {
  const auto nw = load_primary();
  STDG_CHECK(nw.degree == static_cast<int>(N) && nw.notes.empty());
  const euler::stiffened_gas water{};
  Net nt(nw, water, options());
  std::size_t vol = 0, direct = 0, pump = 0;
  for (const auto& nd : nt.nodes()) {
    vol += nd.model == jct::NodeModel::volume;
    direct += nd.model == jct::NodeModel::direct;
    pump += nd.model == jct::NodeModel::pump;
  }
  std::printf("  %zu pipes, %zu nodes (%zu volume, %zu direct, %zu pump placeholder), %zu unknowns\n", nt.num_pipes(),
              nt.nodes().size(), vol, direct, pump, nt.size());
  STDG_CHECK(vol == 9 && direct == 0 && pump == 4);  // JSURGE is a volume node; PZR a reservoir
  STDG_CHECK_CLOSE(nt.node(nt.node_index("P1A")).volume, 3.26, 0.0);
  // Hydrostatic water at 745 kg/m3 about 15.5 MPa, flowing at 5 m/s along every pipe.
  const real rho = 745, p0 = 15.5e6;
  nt.set_initial(
      [&](std::size_t, real s, const dg::svec<2>& a) {
        return euler::to_conservative(water, rho * (1 + 1e-3 * std::sin(s)), 5.0, p0 - rho * a[1], a[0]);
      },
      [&](std::size_t j) { return std::array<real, 2>{rho, p0 - rho * nt.node(j).phi}; });
  nt.set_dt(0.01);
  std::vector<real> U(nt.size()), R(nt.size()), M(nt.size());
  nt.initial_guess(U);
  nt.magnitude(M);
  nt.residual(U, R);
  real rmax = 0;
  bool finite = true;
  for (const real r : R) {
    finite = finite && std::isfinite(r);
    rmax = std::max(rmax, std::abs(r));
  }
  STDG_CHECK(finite);
  // Mass through the nodes and pumps: totals change = residual totals, to round-off.
  const auto rt = nt.residual_totals(U, R);
  const auto before = nt.totals();
  nt.accept(U);
  const auto after = nt.totals();
  const real dm = after[0] - before[0] - rt[0];
  std::printf("  |R|_inf %.3e; mass %.6e kg, defect %.2e\n", rmax, before[0], dm);
  STDG_CHECK(std::abs(dm) <= solver::rounding_bound(static_cast<long>(Net::operation_count())) * before[0]);
  // Exact Jacobian: all node columns, and every 5th column of the end elements of each pipe.
  Net nt2(nw, water, options());
  nt2.set_initial(
      [&](std::size_t, real s, const dg::svec<2>& a) {
        return euler::to_conservative(water, rho * (1 + 1e-3 * std::sin(s)), 5.0, p0 - rho * a[1], a[0]);
      },
      [&](std::size_t j) { return std::array<real, 2>{rho, p0 - rho * nt2.node(j).phi}; });
  nt2.set_dt(0.01);
  nt2.initial_guess(U);
  std::vector<std::size_t> cols;
  for (std::size_t p = 0; p < nt2.num_pipes(); ++p) {
    const std::size_t off = nt2.pipe_offset(p), ne = static_cast<std::size_t>(nt2.pipe(p).elements());
    for (std::size_t i = 0; i < Net::nb; i += 5) {
      cols.push_back(off + i);
      cols.push_back(off + (ne - 1) * Net::nb + i);
    }
  }
  for (std::size_t j = 0; j < nt2.nodes().size(); ++j)
    for (std::size_t i = 0; i < nt2.node(j).size; ++i) cols.push_back(nt2.node(j).offset + i);
  // Difference steps: the D17 magnitudes scaled so that a step moves the pressure by about
  // eps^(1/5) p (rho c^2 is the bulk modulus of the stiffened gas at the state).
  const real c2 = water.gamma * (p0 + water.p_inf) / rho;
  std::vector<real> S(M.size());
  for (std::size_t i = 0; i < M.size(); ++i) S[i] = M[i] * p0 / (rho * c2);
  const real e = jacobian_error(nt2, U, cols, S, true);
  std::printf("  exact Jacobian on %zu columns: max |J - D| / uncertainty(D) %.2e\n", cols.size(), e);
  STDG_CHECK(e <= 1);
}

// Start-up from rest (PR #150 review, B2): water at hydrostatic rest, pumps off (dp = 0), the
// pressurizer reservoir of primary.net (15.56 MPa at z = 6.08 m) about 1 bar above the
// hydrostatic pressure there, one slab of 0.05 s. A simulator meets zero throughput
// at every start-up, pump trip and coast-down. With the RCPs and JSURGE as V = 0 nodes the
// Schur block was nearly singular at rest and this slab took 6 Newton and 902 Krylov
// iterations; as volume nodes (T6 §8.4) it takes a few.
STDG_TEST(apr1400_first_slab_from_rest) {
  const auto nw = load_primary(true);
  const euler::stiffened_gas water{};
  Net nt(nw, water, options());
  const real rho = 745, p0 = 15.5e6;
  nt.set_initial(
      [&](std::size_t, real, const dg::svec<2>& a) { return euler::to_conservative(water, rho, 0.0, p0 - rho * a[1], a[0]); },
      [&](std::size_t j) {
        return std::array<real, 2>{rho, p0 - rho * nt.node(j).phi};
      });
  solver::Context ctx;
  jct::NetworkStepper<Net> st(ctx, nt);
  std::vector<real> U;
  long newton = 0, krylov = 0;
  for (int k = 0; k < 2; ++k) {
    const auto r = st.step(0.05, U);
    std::printf("  slab %d from rest (%zu unknowns): %s, %ld Newton, %ld Krylov, %ld F evaluations\n", k, nt.size(),
                r.converged() ? "converged" : r.message.c_str(), r.stats.nonlinear_iterations,
                r.stats.linear_iterations, r.stats.residual_evaluations);
    STDG_CHECK(r.converged());
    if (!r.converged()) return;
    const auto& ss = st.star_statistics();
    std::printf("    star solves %ld: mean %.2f, max %ld iterations, %ld at the limit, %ld failed, %ld sign changes\n",
                ss.solves, ss.mean_iterations(), ss.max_iterations, ss.at_limit, ss.failed, ss.sign_changes);
    newton += r.stats.nonlinear_iterations;
    krylov += r.stats.linear_iterations;
  }
  STDG_CHECK(newton <= 10);
  STDG_CHECK(krylov <= 20);
}

int main() { return stdg::test::run_all(); }
