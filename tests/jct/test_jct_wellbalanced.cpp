// Well-balancing of the network residual (WP-JCT, issue #87; T6 §2.3, Prop 3.6): a closed
// network at hydrostatic rest under gravity, with area changes at every node, volume nodes
// above and below their pipe ends, a junction (a volume node, V=), a dead-end volume and a
// stub of another density closed by a wall, is discretely steady: every residual row is at its
// D17 round-off level (gamma_n times the term size of its group), and a KINSOL march keeps it
// at rest.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "jct_cases.hpp"
#include "stdg/jct/solve.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace jct_test;

namespace {

constexpr std::size_t N = 3;
using Net = jct::EulerNetwork<euler::ideal_gas, N>;

const char* rest_net = R"(stdg-net 1
gravity 0 0 -9.80665
pipe L1
  point 0 0 0
  point 0 0 2
  area const 0.3
  degree 3
  elements 3
endpipe
pipe L2
  point 0 0 2
  point 1 0 2
  point 1 0 1
  corner 1
  area const 0.2
  degree 3
  elements 3
endpipe
pipe L3
  point 1 0 1
  point 1 0 0
  point 0 0 0
  corner 1
  area const 0.4
  degree 3
  elements 3
endpipe
pipe B
  point 0 0 2
  point -1 0 2.5
  area const 0.1
  degree 3
  elements 2
endpipe
pipe S
  point 1 0 1
  point 2 0 0
  area const 0.15
  degree 3
  elements 2
endpipe
volume V1 V=0.2 z=-0.3 L3:end k_in=0.5 L1:start k_out=0.3
junction J V=0.05 L1:end L2:start k=0.4 B:start
volume V2 V=0.3 L2:end L3:start S:start k=2
volume V3 V=0.05 z=3 B:end
wall W S:end
)";

constexpr real rho_loop = 1.2, rho_stub = 0.8, p0 = 1e5;

/// Hydrostatic rest: p = p0 - rho_loop phi in the loop and at the nodes; the stub S starts
/// at V2's elevation (dphi = 0 there) and carries its own density.
void set_rest(Net& nt) {
  const euler::ideal_gas eos{1.4};
  const std::size_t stub = nt.network().pipes.size() - 1;
  real phi_v2 = 0;
  for (const auto& nd : nt.nodes())
    if (nd.name == "V2") phi_v2 = nd.phi;
  nt.set_initial(
      [&](std::size_t p, real, const dg::svec<2>& a) {
        const real phi = a[1];
        if (p == stub) return euler::to_conservative(eos, rho_stub, 0.0, p0 - rho_loop * phi_v2 - rho_stub * (phi - phi_v2), a[0]);
        return euler::to_conservative(eos, rho_loop, 0.0, p0 - rho_loop * phi, a[0]);
      },
      [&](std::size_t j) { return std::array<real, 2>{rho_loop, p0 - rho_loop * nt.node(j).phi}; });
}

}  // namespace

STDG_TEST(network_rest_state_is_discretely_steady) {
  const auto nw = build(rest_net);
  Net nt(nw, euler::ideal_gas{1.4});
  STDG_CHECK(nt.network().pipes.back().name == "S");
  set_rest(nt);
  real dphi_max = 0;
  for (const auto& nd : nt.nodes())
    for (const auto& pt : nd.ports) dphi_max = std::max(dphi_max, std::abs(pt.data.dphi));
  STDG_CHECK(dphi_max > 1);  // volume nodes off their pipe ends
  for (const real dt : {1e-3, 1.0}) {
    nt.set_dt(dt);
    std::vector<real> U(nt.size()), R(nt.size()), T(nt.size()), aU(nt.size());
    nt.initial_guess(U);
    nt.residual(U, R);
    precond::NetworkMatrix J(nt.structure());
    nt.jacobian(U, J);
    for (std::size_t i = 0; i < U.size(); ++i) aU[i] = std::abs(U[i]);
    J.abs_apply(aU, T);
    // D17 groups: the round-off level of a row is gamma_n times the largest term size T of
    // its group (component and field of a pipe; every node row is its own group).
    const auto groups = precond::network_residual_groups(J, 3);
    std::vector<real> Tg(T.size());
    solver::residual_group_max(T, groups, Tg);
    const real gam = solver::rounding_bound(static_cast<long>(Net::operation_count()));
    real worst = 0, rmax = 0;
    for (std::size_t i = 0; i < R.size(); ++i) {
      rmax = std::max(rmax, std::abs(R[i]));
      if (R[i] != 0) worst = std::max(worst, std::abs(R[i]) / (gam * Tg[i]));
    }
    std::printf("  dt %.0e: |R|_inf %.2e, max |R_i| / (gamma_n T_group(i)) %.2e (max |dphi| at a port %.2f)\n", dt, rmax,
                worst, dphi_max);
    STDG_CHECK(worst <= 1);
  }
}

STDG_TEST(network_rest_state_kinsol_march) {
  const auto nw = build(rest_net);
  Net nt(nw, euler::ideal_gas{1.4});
  set_rest(nt);
  const auto t0 = nt.totals();
  solver::Context ctx;
  jct::NetworkStepper<Net> st(ctx, nt);
  std::vector<real> U;
  long newton = 0;
  for (int k = 0; k < 10; ++k) {
    const auto r = st.step(0.05, U);
    STDG_CHECK(r.converged());
    if (!r.converged()) {
      std::printf("  slab %d: %s\n", k, r.message.c_str());
      return;
    }
    newton += r.stats.nonlinear_iterations;
  }
  // Largest velocity anywhere: pipe values at sample points and the port u*.
  real umax = 0;
  for (std::size_t p = 0; p < nt.num_pipes(); ++p)
    for (index_t e = 0; e < nt.pipe(p).elements(); ++e)
      for (const real xi : {-1.0, 0.0, 1.0}) {
        const auto q = nt.pipe(p).value(e, xi);
        umax = std::max(umax, std::abs(q[1] / q[0]));
      }
  for (std::size_t j = 0; j < nt.nodes().size(); ++j)
    for (std::size_t k = 0; k < Net::gt; ++k)
      for (const auto& r : nt.port_report(U, j, k)) umax = std::max(umax, std::abs(r.u));
  const auto t1 = nt.totals();
  const real c0 = std::sqrt(1.4 * p0 / rho_loop);
  std::printf("  10 slabs of 0.05: Newton iterations %ld, max |u| %.2e (c0 %.0f), mass drift %.2e\n", newton, umax, c0,
              (t1[0] - t0[0]) / t0[0]);
  // At rest the D17 floor stops KINSOL at the predictor: the march must not create flow
  // beyond the velocity the round-off level of the momentum rows allows.
  const real gam = solver::rounding_bound(static_cast<long>(Net::operation_count()));
  STDG_CHECK(umax <= gam * c0);
  STDG_CHECK(std::abs(t1[0] - t0[0]) <= gam * t0[0]);
}

int main() { return stdg::test::run_all(); }
