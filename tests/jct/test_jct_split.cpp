// Steady branching flow (WP-JCT, issue #87; T6 §3, §6.4, Prop 3.3): a T-junction and a
// two-junction manifold fed from a reservoir and discharging into outlets at different
// pressures. Frictionless pipes of constant area carry uniform states, so the steady state
// of the network is the solution of the junction relations alone: isentropic inflow from
// the reservoir stagnation state (D18 open end), stagnation pressure minus the form loss on
// each port (T6 Def 3.1 (M)), adiabatic mixing (H continuous), mass balance, and subsonic
// outlets at their static pressure. The test solves those relations by nested bisection with
// closed-form ideal-gas thermodynamics, independent of the junction code, and checks
//  (a) the network residual at that state vanishes to its D17 round-off level, and
//  (b) a KINSOL march from a uniform-pressure state with flow converges to it.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "jct_cases.hpp"
#include "stdg/jct/solve.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace jct_test;

namespace {

constexpr std::size_t N = 2;
using Net = jct::EulerNetwork<euler::ideal_gas, N>;
constexpr real gam = 1.4, Rgas = 287.0, cp_ = gam / (gam - 1) * Rgas;
constexpr real ex = gam / (gam - 1);

real rho_of_T(real p, real T) { return p / (Rgas * T); }

/// Root of a monotone f on [a, b] (f(a), f(b) of opposite signs) to the last bit.
real bisect(const std::function<real(real)>& f, real a, real b) {
  real fa = f(a);
  for (int it = 0; it < 400; ++it) {
    const real m = 0.5 * (a + b);
    if (m <= a || m >= b) break;
    const real fm = f(m);
    if ((fm > 0) == (fa > 0)) {
      a = m;
      fa = fm;
    } else {
      b = m;
    }
  }
  return 0.5 * (a + b);
}

struct Uniform {
  real rho, u, p;
};

/// Outflow from a node (p_J, H) through a port with loss k into a pipe that discharges at
/// static pressure p_out: p_out (H/h)^ex = p_J - k rho u^2/2, h = H - u^2/2.
Uniform branch_to_outlet(real pJ, real H, real k, real p_out) {
  auto f = [&](real u) {
    const real h = H - 0.5 * u * u, rho = ex * p_out / h;
    return p_out * std::pow(H / h, ex) - pJ + 0.5 * k * rho * u * u;
  };
  const real us = std::sqrt(2 * (gam - 1) * H / (gam + 1));
  const real u = bisect(f, 0.0, us);
  const real h = H - 0.5 * u * u;
  return {ex * p_out / h, u, p_out};
}

/// Outflow from a node (p_J, H) through a port with loss k into a pipe of area A carrying
/// the mass flow m (subsonic): A rho u = m and p (H/h)^ex = p_J - k rho u^2/2.
Uniform branch_with_mass(real pJ, real H, real k, real A, real m) {
  auto state = [&](real u) {
    const real h = H - 0.5 * u * u, rho = m / (A * u);
    return Uniform{rho, u, rho * h / ex};
  };
  auto f = [&](real u) {
    const auto s = state(u);
    const real h = H - 0.5 * u * u;
    return s.p * std::pow(H / h, ex) - pJ + 0.5 * k * s.rho * u * u;
  };
  const real us = std::sqrt(2 * (gam - 1) * H / (gam + 1));
  return state(bisect(f, 1e-9 * us, us));
}

/// Isentropic inflow from the reservoir stagnation state (p_R, H) at velocity u.
Uniform from_reservoir(real pR, real H, real u) {
  const real h = H - 0.5 * u * u, p = pR * std::pow(h / H, ex);
  return {ex * p / h, u, p};
}

real p0_of(const Uniform& s, real H) {
  const real h = H - 0.5 * s.u * s.u;
  return s.p * std::pow(H / h, ex);
}

// T-junction: R -> A -> J -> {B, C} -> outlets.
const char* tee_net = R"(stdg-net 1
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
junction J A:end k_in=0.5 B:start k_out=1.0 C:start k_out=2.0
outflow OB B:end p=1.0e5 T=300
outflow OC C:end p=1.01e5 T=300
)";

// Manifold: R -> A -> J1 -> {B1 -> outlet, H -> J2 -> {B2, B3} -> outlets}.
const char* manifold_net = R"(stdg-net 1
gravity 0 0 0
pipe A
  point 0 0 0
  point 1 0 0
  area const 0.12
  degree 2
  elements 2
endpipe
pipe B1
  point 1 0 0
  point 1 1 0
  area const 0.04
  degree 2
  elements 2
endpipe
pipe H
  point 1 0 0
  point 2 0 0
  area const 0.09
  degree 2
  elements 2
endpipe
pipe B2
  point 2 0 0
  point 2 1 0
  area const 0.04
  degree 2
  elements 2
endpipe
pipe B3
  point 2 0 0
  point 3 0 0
  area const 0.05
  degree 2
  elements 2
endpipe
reservoir R A:start p=1.05e5 T=300
junction J1 A:end k_in=0.3 B1:start k_out=1.2 H:start k_out=0.2
junction J2 H:end k_in=0.4 B2:start k_out=1.5 B3:start k_out=0.8
outflow O1 B1:end p=1.0e5 T=300
outflow O2 B2:end p=1.0e5 T=300
outflow O3 B3:end p=1.005e5 T=300
)";

struct ClosedForm {
  std::map<std::string, Uniform> pipe;
  std::map<std::string, real> pJ;
  real H = 0;
};

ClosedForm tee_closed_form() {
  const real pR = 1.05e5, H = cp_ * 300;
  ClosedForm cf;
  cf.H = H;
  auto solve_for = [&](real ua, bool fill) {
    const auto a = from_reservoir(pR, H, ua);
    const real pJ = p0_of(a, H) - 0.5 * a.rho * ua * ua * 0.5;  // inflow port loss k_in = 0.5
    const auto b = branch_to_outlet(pJ, H, 1.0, 1.0e5);
    const auto c = branch_to_outlet(pJ, H, 2.0, 1.01e5);
    if (fill) cf = {{{"A", a}, {"B", b}, {"C", c}}, {{"J", pJ}}, H};
    return 0.1 * a.rho * a.u - 0.06 * b.rho * b.u - 0.05 * c.rho * c.u;
  };
  const real ua = bisect([&](real u) { return solve_for(u, false); }, 1.0, 150.0);
  solve_for(ua, true);
  return cf;
}

ClosedForm manifold_closed_form() {
  const real pR = 1.05e5, H = cp_ * 300;
  ClosedForm cf;
  auto solve_for = [&](real ua, bool fill) {
    const auto a = from_reservoir(pR, H, ua);
    const real pJ1 = p0_of(a, H) - 0.3 * 0.5 * a.rho * ua * ua;
    const auto b1 = branch_to_outlet(pJ1, H, 1.2, 1.0e5);
    const real mh = 0.12 * a.rho * a.u - 0.04 * b1.rho * b1.u;
    if (mh <= 0) return -1.0;
    const auto h = branch_with_mass(pJ1, H, 0.2, 0.09, mh);
    const real pJ2 = p0_of(h, H) - 0.4 * 0.5 * h.rho * h.u * h.u;
    const auto b2 = branch_to_outlet(pJ2, H, 1.5, 1.0e5);
    const auto b3 = branch_to_outlet(pJ2, H, 0.8, 1.005e5);
    if (fill) cf = {{{"A", a}, {"B1", b1}, {"H", h}, {"B2", b2}, {"B3", b3}}, {{"J1", pJ1}, {"J2", pJ2}}, H};
    return mh - 0.04 * b2.rho * b2.u - 0.05 * b3.rho * b3.u;
  };
  const real ua = bisect([&](real u) { return solve_for(u, false); }, 1.0, 150.0);
  solve_for(ua, true);
  return cf;
}

jct::NetworkOptions options() {
  jct::NetworkOptions o;
  o.density_from_temperature = rho_of_T;
  // The closed forms are those of direct junctions (V = 0, T6 §3) at flow; a junction is a
  // volume node by default (T6 decision 1, §8.4).
  o.direct_junctions = true;
  return o;
}

void set_state(Net& nt, const ClosedForm& cf) {
  const euler::ideal_gas eos{gam};
  nt.set_initial(
      [&](std::size_t p, real, const dg::svec<2>& a) {
        const auto& s = cf.pipe.at(nt.network().pipes[p].name);
        return euler::to_conservative(eos, s.rho, s.u, s.p, a[0]);
      },
      [&](std::size_t j) {
        const real pJ = cf.pJ.at(nt.node(j).name);
        return std::array<real, 2>{ex * pJ / cf.H, pJ};
      });
}

/// Uniform pressure p and density at 300 K, every pipe flowing at half its closed-form
/// velocity (a direct junction is singular at zero throughput, T6 Prop 3.7 (b): the march
/// starts with flow through it).
void set_start(Net& nt, const ClosedForm& cf, real p) {
  const euler::ideal_gas eos{gam};
  const real rho = rho_of_T(p, 300);
  nt.set_initial(
      [&](std::size_t q, real, const dg::svec<2>& a) {
        return euler::to_conservative(eos, rho, 0.5 * cf.pipe.at(nt.network().pipes[q].name).u, p, a[0]);
      },
      [&](std::size_t) { return std::array<real, 2>{rho, p}; });
}

/// max |R_i| / (gamma_n T_group(i)) at the canonical predictor of the current state.
real rest_level(Net& nt) {
  std::vector<real> U(nt.size()), R(nt.size()), T(nt.size()), aU(nt.size()), Tg(nt.size());
  nt.initial_guess(U);
  nt.residual(U, R);
  precond::NetworkMatrix J(nt.structure());
  nt.jacobian(U, J);
  for (std::size_t i = 0; i < U.size(); ++i) aU[i] = std::abs(U[i]);
  J.abs_apply(aU, T);
  solver::residual_group_max(T, precond::network_residual_groups(J, 3), Tg);
  const real g = solver::rounding_bound(static_cast<long>(Net::operation_count()));
  real worst = 0;
  for (std::size_t i = 0; i < R.size(); ++i)
    if (R[i] != 0) worst = std::max(worst, std::abs(R[i]) / (g * Tg[i]));
  return worst;
}

/// Mid-pipe velocity and mass flow of every pipe.
std::map<std::string, Uniform> pipe_states(Net& nt) {
  std::map<std::string, Uniform> r;
  const euler::ideal_gas eos{gam};
  for (std::size_t p = 0; p < nt.num_pipes(); ++p) {
    const auto& s = nt.pipe(p);
    const auto q = s.value(s.elements() / 2, 0.0);
    const real A = nt.network().pipes[p].mesh.area.front();
    const auto w = euler::to_primitive(eos, q, A);
    r[nt.network().pipes[p].name] = {w.rho, w.u, w.p};
  }
  return r;
}

/// March from set_start(p_rest) with growing dt until KINSOL accepts the predictor (the slab
/// changes nothing at the D17 level), then compare every pipe's mass flux with the closed
/// form. Returns the largest relative mass-flux difference and the number of slabs.
std::pair<real, int> march_to_steady(Net& nt, const ClosedForm& cf, real p_rest) {
  set_start(nt, cf, p_rest);
  solver::Context ctx;
  jct::NetworkStepper<Net> st(ctx, nt);
  std::vector<real> U;
  real dt = 1e-3;
  int slabs = 0;
  for (; slabs < 400; ++slabs) {
    const auto r = st.step(dt, U);
    if (!r.converged()) {
      std::printf("    slab %d (dt %.1e): %s; newton %ld krylov %ld lin fails %ld backtracks %ld\n", slabs, dt,
                  r.message.c_str(), r.stats.nonlinear_iterations, r.stats.linear_iterations,
                  r.stats.linear_convergence_failures, r.stats.backtracks);
      return {1.0, slabs};
    }
    if (std::getenv("STDG_JCT_DEBUG"))
      std::printf("    slab %d dt %.1e: newton %ld krylov %ld lin fails %ld backtracks %ld setups %ld\n", slabs, dt,
                  r.stats.nonlinear_iterations, r.stats.linear_iterations, r.stats.linear_convergence_failures,
                  r.stats.backtracks, r.stats.preconditioner_setups);
    if (r.stats.nonlinear_iterations == 0) break;
    dt = std::min(2 * dt, 10.0);
  }
  const auto ps = pipe_states(nt);
  real err = 0;
  for (const auto& [name, s] : cf.pipe) {
    const auto& d = ps.at(name);
    err = std::max(err, std::abs(d.rho * d.u - s.rho * s.u) / (s.rho * s.u));
    std::printf("    %-3s closed form rho u %.10e, march %.10e\n", name.c_str(), s.rho * s.u, d.rho * d.u);
  }
  return {err, slabs};
}

}  // namespace

STDG_TEST(tee_closed_form_is_discrete_steady_state) {
  const auto cf = tee_closed_form();
  const real mA = 0.1 * cf.pipe.at("A").rho * cf.pipe.at("A").u;
  std::printf("  tee: p_J %.6e, mdot A %.6e, B %.6e, C %.6e (split %.4f)\n", cf.pJ.at("J"), mA,
              0.06 * cf.pipe.at("B").rho * cf.pipe.at("B").u, 0.05 * cf.pipe.at("C").rho * cf.pipe.at("C").u,
              0.06 * cf.pipe.at("B").rho * cf.pipe.at("B").u / mA);
  const auto nw = build(tee_net);
  Net nt(nw, euler::ideal_gas{gam}, options());
  set_state(nt, cf);
  for (const real dt : {1e-3, 1.0}) {
    nt.set_dt(dt);
    const real w = rest_level(nt);
    std::printf("  dt %.0e: max |R_i| / (gamma_n T_group(i)) at the closed form %.2e\n", dt, w);
    STDG_CHECK(w <= 1);
  }
}

STDG_TEST(manifold_closed_form_is_discrete_steady_state) {
  const auto cf = manifold_closed_form();
  for (const auto& [n, s] : cf.pipe) std::printf("  manifold %-3s u %.4f m/s, p %.6e\n", n.c_str(), s.u, s.p);
  const auto nw = build(manifold_net);
  Net nt(nw, euler::ideal_gas{gam}, options());
  set_state(nt, cf);
  for (const real dt : {1e-3, 1.0}) {
    nt.set_dt(dt);
    const real w = rest_level(nt);
    std::printf("  dt %.0e: max |R_i| / (gamma_n T_group(i)) at the closed form %.2e\n", dt, w);
    STDG_CHECK(w <= 1);
  }
}

STDG_TEST(tee_march_converges_to_closed_form) {
  const auto cf = tee_closed_form();
  const auto nw = build(tee_net);
  Net nt(nw, euler::ideal_gas{gam}, options());
  const auto [err, slabs] = march_to_steady(nt, cf, 1.0e5);
  std::printf("  tee march: %d slabs, max relative mass-flux difference %.2e\n", slabs, err);
  STDG_CHECK(err < 1);
}

STDG_TEST(manifold_march_converges_to_closed_form) {
  const auto cf = manifold_closed_form();
  const auto nw = build(manifold_net);
  Net nt(nw, euler::ideal_gas{gam}, options());
  const auto [err, slabs] = march_to_steady(nt, cf, 1.0e5);
  std::printf("  manifold march: %d slabs, max relative mass-flux difference %.2e\n", slabs, err);
  STDG_CHECK(err < 1);
}

int main() { return stdg::test::run_all(); }
