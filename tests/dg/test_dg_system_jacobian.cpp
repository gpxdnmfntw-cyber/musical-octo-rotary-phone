// Exact linearization of the systems slab (WP L1-B): pointwise Jacobians vs complex step,
// slab tangent vs central differences, element blocks and neighbour couplings vs tangent
// columns, assembled line Jacobian vs J v, coupling rank (periodic and open pipes with the
// Euler boundary conditions); boundary ghost Jacobians vs differences; tau-mean
// linearization; inadmissible states; volume term vs the L1-A element kernel.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <random>
#include <utility>
#include <vector>

#include "stdg/dg/dg.hpp"
#include "stdg/dg/euler_boundary.hpp"
#include "stdg/dg/euler_law.hpp"
#include "stdg/euler/element.hpp"
#include "system_laws.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::dg;

namespace {

std::mt19937 rng(4711);
real rnd(real a = 1) { return std::uniform_real_distribution<real>(-a, a)(rng); }
constexpr real pi = std::numbers::pi;

real max_abs(const std::vector<real>& v) {
  real m = 0;
  for (const real x : v) m = std::max(m, std::abs(x));
  return m;
}

/// Non-uniform periodic breaks on [0, 1].
std::vector<real> breaks(index_t K) {
  std::vector<real> b(static_cast<std::size_t>(K) + 1);
  for (index_t i = 0; i <= K; ++i) {
    const real x = static_cast<real>(i) / static_cast<real>(K);
    b[static_cast<std::size_t>(i)] = x + 0.03 * std::sin(2 * pi * x);
  }
  return b;
}

/// Interpolated fields from functions of s.
template <std::size_t N, std::size_t na>
std::vector<std::array<cheb::typed::coeffs<N>, na>> fields(const std::vector<real>& b,
                                                           const std::array<real (*)(real), na>& f) {
  std::vector<std::array<cheb::typed::coeffs<N>, na>> r(b.size() - 1);
  const auto& x = cheb::cgl_nodes<N>();
  for (std::size_t e = 0; e + 1 < b.size(); ++e)
    for (std::size_t k = 0; k < na; ++k) {
      std::array<real, N + 1> v{};
      for (std::size_t j = 0; j <= N; ++j) v[j] = f[k](b[e] + 0.5 * (b[e + 1] - b[e]) * (1 + x[j]));
      r[e][k] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(v));
    }
  return r;
}

real area_fn(real s) { return 1.0 + 0.3 * std::sin(2 * pi * s); }
real phi_fn(real s) { return 0.4 * std::cos(2 * pi * s); }
real kappa_fn(real s) { return 0.7 + 0.2 * std::sin(2 * pi * s); }

/// Checks (1) tangent vs central differences, (2) element/coupling blocks vs tangent columns,
/// (3) line Jacobian vs J v, (4) coupling rank <= m (N+1).
template <class Slab>
void check_linearization(Slab& s, real perturb, real fd_tol) {
  constexpr std::size_t nb = Slab::nb;
  const index_t K = s.elements();
  const auto n = static_cast<std::size_t>(s.size());
  std::vector<real> U(n), V(n), Rp(n), Rm(n), Rp2(n), Rm2(n), J(n);
  s.initial_guess(U);
  for (auto& x : U) x *= 1 + rnd(perturb);
  for (auto& x : V) x = rnd();
  for (std::size_t i = 0; i < n; ++i) V[i] *= std::max(std::abs(U[i]), real{0.1});

  // (1) fourth-order central differences
  const real h = 1e-3;
  std::vector<real> W(U);
  auto eval = [&](real t, std::vector<real>& R) {
    for (std::size_t i = 0; i < n; ++i) W[i] = U[i] + t * V[i];
    s.residual(W, R);
  };
  eval(h, Rp);
  eval(-h, Rm);
  eval(2 * h, Rp2);
  eval(-2 * h, Rm2);
  s.tangent(U, V, J);
  real err = 0;
  for (std::size_t i = 0; i < n; ++i)
    err = std::max(err, std::abs((8 * (Rp[i] - Rm[i]) - (Rp2[i] - Rm2[i])) / (12 * h) - J[i]));
  const real rel = err / max_abs(J);
  std::printf("    tangent vs FD: rel %.2e\n", rel);
  STDG_CHECK(rel <= fd_tol);

  // (2) blocks vs tangent columns (interior element and, if open, both end elements);
  // (3) line Jacobian
  BlockTridiagonal T(K, static_cast<index_t>(nb), s.periodic());
  s.line_jacobian(SlabState(U, std::vector<index_t>{0, static_cast<index_t>(n)}), 0, T);
  std::vector<real> B(nb * nb), E(n), C(nb * nb);
  real berr = 0, cerr = 0, bmax = 0, cmax = 0;
  for (const index_t e : {index_t{0}, index_t{1}, K - 1}) {
    s.element_jacobian(U, e, B);
    bmax = std::max(bmax, max_abs(B));
    for (std::size_t c = 0; c < nb; ++c) {
      std::fill(E.begin(), E.end(), 0.0);
      E[static_cast<std::size_t>(e) * nb + c] = 1;
      s.tangent(U, E, J);
      for (std::size_t r = 0; r < nb; ++r)
        berr = std::max(berr, std::abs(J[static_cast<std::size_t>(e) * nb + r] - B[r * nb + c]));
    }
    for (const int side : {-1, 1}) {
      s.element_coupling(U, e, side, C);
      if (!s.periodic() && (e + side < 0 || e + side >= K)) {
        STDG_CHECK(max_abs(C) == 0);  // open end: no neighbour
        continue;
      }
      const index_t nbr = (e + side + K) % K;
      cmax = std::max(cmax, max_abs(C));
      for (std::size_t c = 0; c < nb; ++c) {
        std::fill(E.begin(), E.end(), 0.0);
        E[static_cast<std::size_t>(nbr) * nb + c] = 1;
        s.tangent(U, E, J);
        for (std::size_t r = 0; r < nb; ++r)
          cerr = std::max(cerr, std::abs(J[static_cast<std::size_t>(e) * nb + r] - C[r * nb + c]));
      }
    }
  }
  const index_t e = 1;
  std::printf("    block vs tangent columns: diag %.2e, coupling %.2e\n", berr, cerr);
  STDG_CHECK(berr <= 1e-12 * std::max(real{1}, bmax));
  STDG_CHECK(cerr <= 1e-12 * std::max(real{1}, cmax));
  std::vector<real> TV(n);
  T.apply(V, TV);
  s.tangent(U, V, J);
  real lerr = 0;
  for (std::size_t i = 0; i < n; ++i) lerr = std::max(lerr, std::abs(TV[i] - J[i]));
  STDG_CHECK(lerr <= 1e-12 * max_abs(J));

  // (4) coupling block rank <= m (N+1): every column lies in span(l^+ (x) P_N) per
  // component, i.e. the block has at most m (N+1) nonzero xi-structure; check that its
  // columns are combinations of the trace functionals: columns with the same neighbour
  // trace give identical columns (the block factors through the trace).
  s.element_coupling(U, e, +1, C);
  // Columns c and c' of the right coupling differ only via xi_trace(-1): coefficient a and
  // a+2 have the same trace at xi = -1, so their columns must coincide.
  real ferr = 0;
  constexpr std::size_t n1 = Slab::n1;
  for (std::size_t c = 0; c + 2 < nb; ++c)
    if ((c % n1) + 2 < n1)
      for (std::size_t r = 0; r < nb; ++r) ferr = std::max(ferr, std::abs(C[r * nb + c] - C[r * nb + c + 2]));
  STDG_CHECK(ferr <= 1e-13 * std::max(real{1}, max_abs(C)));
}

}  // namespace

STDG_TEST(toy_law_jacobians_vs_complex_step) {
  using test_laws::ToyNcp;
  using cx = std::complex<real>;
  const ToyNcp law{};
  const real h = 1e-30;
  real err = 0;
  for (int trial = 0; trial < 20; ++trial) {
    const svec<2> ql{rnd(), rnd()}, qr{rnd(), rnd()}, dq{rnd(), rnd()};
    const svec<1> a{0.8};
    const auto J = law.fluctuation_jacobian(ql, qr, a, a);
    const auto F = law.flux_jacobian(ql, a);
    const auto G = law.nonconservative_jacobian(ql, dq, a, a);
    const auto S = law.source_jacobian(ql, a);
    for (std::size_t k = 0; k < 2; ++k) {
      std::array<cx, 2> zl{ql[0], ql[1]}, zr{qr[0], qr[1]}, zd{dq[0], dq[1]};
      zl[k] += cx(0, h);
      const auto fl = law.fluct_t(zl, std::array<cx, 2>{qr[0], qr[1]});
      const auto fx = ToyNcp::flux_t(zl);
      const auto gx = ToyNcp::ncp_t(zl, std::array<cx, 2>{dq[0], dq[1]});
      const auto sx = ToyNcp::source_t(zl, a[0]);
      zr[k] += cx(0, h);
      const auto fr = law.fluct_t(std::array<cx, 2>{ql[0], ql[1]}, zr);
      zd[k] += cx(0, h);
      const auto gd = ToyNcp::ncp_t(std::array<cx, 2>{ql[0], ql[1]}, zd);
      for (std::size_t i = 0; i < 2; ++i) {
        err = std::max(err, std::abs(fl[0][i].imag() / h - J.dm_dql[i][k]));
        err = std::max(err, std::abs(fl[1][i].imag() / h - J.dp_dql[i][k]));
        err = std::max(err, std::abs(fr[0][i].imag() / h - J.dm_dqr[i][k]));
        err = std::max(err, std::abs(fr[1][i].imag() / h - J.dp_dqr[i][k]));
        err = std::max(err, std::abs(fx[i].imag() / h - F[i][k]));
        err = std::max(err, std::abs(gx[i].imag() / h - G.dq[i][k]));
        err = std::max(err, std::abs(gd[i].imag() / h - G.ddq[i][k]));
        err = std::max(err, std::abs(sx[i].imag() / h - S[i][k]));
      }
    }
  }
  std::printf("    toy law Jacobians vs complex step: %.2e\n", err);
  STDG_CHECK(err <= 1e-14);
}

STDG_TEST(euler_slab_linearization) {
  using Law = EulerLaw<euler::ideal_gas>;
  for (const auto kind : {euler::dissipation::roe, euler::dissipation::rusanov}) {
    constexpr std::size_t N = 3;
    const auto b = breaks(5);
    Law law{};
    law.options.kind = kind;
    SystemSlab<Law, N> s(law, b, fields<N, 2>(b, {area_fn, phi_fn}));
    s.set_initial_project([](real x) {
      const real A = area_fn(x), rho = 1 + 0.2 * std::sin(2 * pi * x), u = 0.3 + 0.1 * std::cos(2 * pi * x);
      return euler::to_conservative(euler::ideal_gas{}, rho, u, 1 + 0.1 * std::sin(4 * pi * x), A);
    });
    s.set_dt(0.07);
    check_linearization(s, 0.02, 1e-8);
  }
}

namespace {
using IG = euler::ideal_gas;
svec<3> smooth_state(real x) {
  // u varies so that Rusanov's max(|u_L| + c_L, |u_R| + c_R) is away from its kink
  return euler::to_conservative(IG{}, 1 + 0.2 * std::sin(2 * pi * x), 0.3 + 0.2 * std::cos(2 * pi * x),
                                1.0 + 0.1 * std::sin(4 * pi * x), area_fn(x));
}
}  // namespace

STDG_TEST(euler_boundary_ghost_jacobians) {
  // d ghost / d q_in of every Euler boundary condition vs fourth-order central differences.
  const IG eos{};
  const EulerWall wall;
  const EulerPressureOutlet<IG> outlet(eos, [](real t) { return 0.9 + 0.1 * t; });
  const EulerMassFlowInlet<IG> massflow(eos, [](real t) { return 0.4 + 0.2 * t; }, [](real) { return 1.1; });
  const EulerReservoirInlet<IG> reservoir(eos, [](real t) { return 1.2 + 0.1 * t; }, [](real) { return 1.05; });
  const std::array<const BoundaryCondition<3, 2>*, 4> bcs{&wall, &outlet, &massflow, &reservoir};
  real err = 0;
  for (const auto* bc : bcs)
    for (const int side : {-1, 1}) {
      const BoundaryPoint p{side, 3, 0.2, 0.7};
      const svec<2> a{1.3, 0.1};
      const svec<3> q = euler::to_conservative(eos, 0.9, 0.25 * side, 1.1, a[0]);
      const auto G = bc->ghost_jacobian(p, q, a);
      for (std::size_t k = 0; k < 3; ++k) {
        const real h = 1e-4 * std::abs(q[k]) + 1e-6;
        auto at = [&](real t) {
          svec<3> z = q;
          z[k] += t;
          return bc->ghost(p, z, a);
        };
        const auto p1 = at(h), m1 = at(-h), p2 = at(2 * h), m2 = at(-2 * h);
        for (std::size_t i = 0; i < 3; ++i) {
          const real fd = (8 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12 * h);
          err = std::max(err, std::abs(fd - G[i][k]) / std::max(real{1}, std::abs(G[i][k])));
        }
      }
    }
  std::printf("    ghost Jacobians vs FD: %.2e\n", err);
  STDG_CHECK(err <= 1e-9);
}

STDG_TEST(euler_open_pipe_linearization) {
  // Open pipe: end element blocks include the ghost through the face (chain rule), no
  // corner couplings; time-dependent data sampled at the tau-nodes.
  using Law = EulerLaw<IG>;
  constexpr std::size_t N = 2;
  const auto b = breaks(5);
  const IG eos{};
  const EulerWall wall;
  const EulerPressureOutlet<IG> outlet(eos, [](real t) { return 0.95 + 0.3 * t; });
  const EulerMassFlowInlet<IG> massflow(eos, [](real t) { return 0.3 + 0.5 * t; }, [](real) { return 1.1; });
  const EulerReservoirInlet<IG> reservoir(eos, [](real t) { return 1.1 + 0.2 * t; }, [](real) { return 1.05; });
  using P = std::pair<const BoundaryCondition<3, 2>*, const BoundaryCondition<3, 2>*>;
  for (const auto& [start, end] : {P{&reservoir, &outlet}, P{&massflow, &wall}, P{&wall, &outlet}}) {
    for (const auto kind : {euler::dissipation::roe, euler::dissipation::rusanov}) {
      Law law{};
      law.options.kind = kind;
      SystemSlab<Law, N> s(law, b, fields<N, 2>(b, {area_fn, phi_fn}), Ends::open);
      s.set_boundary(-1, start);
      s.set_boundary(+1, end);
      s.set_initial_project(smooth_state, 0.3);
      s.set_dt(0.07);
      check_linearization(s, 0.02, 1e-8);
    }
  }
}

STDG_TEST(boundary_hook_receives_tau_node_and_time) {
  // The ghost hook is called at every padded tau-node of both end faces with t = t^n +
  // (dt/2)(1 + tau), and the end face uses exactly the law's fluctuation with the ghost.
  using Law = test_laws::LinearAcoustics;
  constexpr std::size_t N = 3;
  using Slab = SystemSlab<Law, N>;
  struct Recorder final : BoundaryCondition<2, 0> {
    mutable std::vector<BoundaryPoint> seen;
    [[nodiscard]] svec<2> ghost(const BoundaryPoint& p, const svec<2>&, const svec<0>&) const override {
      seen.push_back(p);
      return {std::sin(p.t), std::cos(p.t)};
    }
    [[nodiscard]] smat<2> ghost_jacobian(const BoundaryPoint&, const svec<2>&, const svec<0>&) const override {
      return {};
    }
  } rec;
  const auto b = breaks(4);
  Slab s(Law{}, b, std::vector<Slab::aux_series>(4), Ends::open);
  s.set_boundary(-1, &rec);
  s.set_boundary(+1, &rec);
  s.set_initial_project([](real x) { return svec<2>{std::sin(2 * pi * x), 0.0}; }, 1.5);
  s.set_dt(0.25);
  std::vector<real> U(static_cast<std::size_t>(s.size())), R(U.size());
  s.initial_guess(U);
  s.residual(U, R);
  STDG_CHECK(rec.seen.size() == 2 * (Slab::gt));
  real terr = 0;
  for (std::size_t k = 0; k < rec.seen.size(); ++k) {
    const auto& p = rec.seen[k];
    STDG_CHECK(p.node == k % Slab::gt);
    STDG_CHECK(p.side == (k < Slab::gt ? -1 : 1));
    terr = std::max(terr, std::abs(p.tau - cheb::cgl_nodes<2 * N + 1>()[p.node]));
    terr = std::max(terr, std::abs(p.t - (1.5 + 0.125 * (1 + p.tau))));
  }
  STDG_CHECK(terr <= 4 * std::numeric_limits<real>::epsilon());
}

STDG_TEST(tau_mean_linearization) {
  // At a tau-constant state the tau-mean is exact: the volume operator equals the
  // derivative of volume_term on the tau-degree-0 coefficients, and the face means equal the
  // law's Jacobians at the face trace. The linearization is cached per state.
  using Law = EulerLaw<IG>;
  constexpr std::size_t N = 3;
  using Slab = SystemSlab<Law, N>;
  const auto b = breaks(4);
  Slab s(Law{}, b, fields<N, 2>(b, {area_fn, phi_fn}));
  s.set_initial_project(smooth_state);
  s.set_dt(0.1);
  std::vector<real> U(static_cast<std::size_t>(s.size()));
  s.initial_guess(U);
  const auto& L1 = s.linearization(U);
  const auto& L2 = s.linearization(U);
  STDG_CHECK(&L1 == &L2);
  const auto T = s.tau_mean_linearization(U);
  constexpr std::size_t nb = Slab::nb, n1 = Slab::n1, nc = Slab::nc, r = 3 * n1;
  real verr = 0, vmax = 0;
  const index_t e = 2;
  std::vector<real> Ue(U.begin() + 2 * nb, U.begin() + 3 * nb), W(Ue), Vp(nb), Vm(nb);
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t a = 0; a < n1; ++a) {
      const real h = 1e-6 * std::max(real{1}, std::abs(Ue[c * nc + a]));
      W = Ue;
      W[c * nc + a] += h;
      s.volume_term(e, W, Vp);
      W[c * nc + a] -= 2 * h;
      s.volume_term(e, W, Vm);
      for (std::size_t q = 0; q < 3; ++q)
        for (std::size_t i = 0; i < n1; ++i) {
          const real fd = (Vp[q * nc + i] - Vm[q * nc + i]) / (2 * h);
          const real M = T.volume[2][(q * n1 + i) * r + c * n1 + a];
          verr = std::max(verr, std::abs(fd - M));
          vmax = std::max(vmax, std::abs(M));
        }
    }
  std::printf("    tau-mean volume operator vs FD: %.2e (|M| %.2e)\n", verr, vmax);
  STDG_CHECK(verr <= 1e-7 * vmax);
  // face 1: the trace values at xi = +1 of element 1 and -1 of element 2
  const auto ql = s.value(1, 1.0), qr = s.value(2, -1.0);
  const auto J = s.law().fluctuation_jacobian(ql, qr, s.fields_at(1, 1.0), s.fields_at(2, -1.0));
  real ferr = 0;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t k = 0; k < 3; ++k)
      ferr = std::max({ferr, std::abs(J.dm_dql[i][k] - T.face[1].dm_dql[i][k]),
                       std::abs(J.dp_dqr[i][k] - T.face[1].dp_dqr[i][k])});
  std::printf("    tau-mean face Jacobian vs law: %.2e\n", ferr);
  STDG_CHECK(ferr <= 1e-13 * std::max(real{1}, std::abs(J.dm_dql[1][0])));
}

STDG_TEST(inadmissible_state_is_recoverable) {
  // A negative density makes the residual throw InadmissibleState (never D = 0 silently),
  // which SlabSystem::problem() reports as CallbackStatus::inadmissible.
  using Law = EulerLaw<IG>;
  constexpr std::size_t N = 2;
  const auto b = breaks(4);
  SystemSlab<Law, N> s(Law{}, b, fields<N, 2>(b, {area_fn, phi_fn}));
  s.set_initial_project(smooth_state);
  s.set_dt(0.1);
  std::vector<real> U(static_cast<std::size_t>(s.size())), R(U.size());
  s.initial_guess(U);
  U[0] = -1;  // A rho < 0 in element 0
  bool thrown = false;
  try {
    s.residual(U, R);
  } catch (const InadmissibleState&) {
    thrown = true;
  }
  STDG_CHECK(thrown);
  SlabSystem sys;
  sys.add(s);
  const auto prob = sys.problem({});
  STDG_CHECK(prob.residual(U, R) == solver::CallbackStatus::inadmissible);
  s.initial_guess(U);
  STDG_CHECK(prob.residual(U, R) == solver::CallbackStatus::ok);
}

STDG_TEST(toy_ncp_slab_linearization) {
  using Law = test_laws::ToyNcp;
  for (const auto Nsel : {1, 2}) {
    const auto b = breaks(4);
    auto run = [&]<std::size_t N>() {
      SystemSlab<Law, N> s(Law{}, b, fields<N, 1>(b, {kappa_fn}));
      s.set_initial_project([](real x) { return svec<2>{0.5 + 0.3 * std::sin(2 * pi * x), 0.4 * std::cos(2 * pi * x)}; });
      s.set_dt(0.1);
      check_linearization(s, 0.1, 1e-9);
    };
    if (Nsel == 1) run.template operator()<1>();
    else run.template operator()<4>();
  }
}

STDG_TEST(volume_term_equals_l1a_element_kernel) {
  // The slab volume term with EulerLaw must reproduce stdg::euler::volume_term (L1-A, #41).
  constexpr std::size_t N = 4;
  using Law = EulerLaw<euler::stiffened_gas>;
  const euler::stiffened_gas eos{};
  const auto b = breaks(3);
  const auto fl = fields<N, 2>(b, {area_fn, phi_fn});
  SystemSlab<Law, N> s(Law{eos, {}}, b, fl);  // L1-A default dissipation (roe)
  constexpr std::size_t nb = SystemSlab<Law, N>::nb;
  std::vector<real> U(nb), V(nb), W(nb);
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t i = 0; i < 25; ++i) U[c * 25 + i] = (i == 0 ? 1.0 : 0.05 * rnd());
  U[0] = 1000.0;          // A rho
  U[25] = 50.0;           // A rho u
  U[50] = euler::to_conservative(eos, 1000.0, 0.05, 1.0e10, 1.0)[2];  // A rho E (p > 0 over the varying A)
  euler::element_geometry<N> geo{};
  for (std::size_t k = 0; k <= N; ++k) {
    geo.area[k] = fl[1][0][k];
    geo.phi[k] = fl[1][1][k];
  }
  STDG_CHECK(euler::element_kernel<N>::volume_term(eos, U, geo, W) != euler::eos_status::invalid);
  s.volume_term(1, U, V);
  real err = 0, scale = 0;
  for (std::size_t i = 0; i < nb; ++i) {
    err = std::max(err, std::abs(V[i] - W[i]));
    scale = std::max(scale, std::abs(W[i]));
  }
  std::printf("    |V_slab - V_L1A| / |V| = %.2e\n", err / scale);
  STDG_CHECK(err <= 1e-13 * scale);
}

int main() { return stdg::test::run_all(); }
