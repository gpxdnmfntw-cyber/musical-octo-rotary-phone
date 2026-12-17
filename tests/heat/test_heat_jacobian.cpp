// Exact Jacobian of the heat-structure slab (WP-HS, issue #96; T5 §7, §9, §5.2): station
// blocks and J v against the complex step, including the fluid direction through the port,
// the safeguarded conductivity, and symmetry/definiteness of the SIP operator.

#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>
#include <vector>

#include "eos/surrogate_a_fit.hpp"
#include "heat/heat_test_util.hpp"
#include "stdg/eos/if97/if97.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::heat;
namespace sa = stdg::eos::surrogate_a;

namespace {

class NonlinearRobin final : public ClosureT<NonlinearRobin> {
public:
  [[nodiscard]] std::size_t num_inputs() const override { return 0; }
  template <class S>
  [[nodiscard]] WallFlux<S> flux(const S& Ts, std::span<const S>, real t) const {
    WallFlux<S> f;
    f.to_liquid = (Ts * 0.002 + 1.0) * (Ts - 560.0) * 3e3 * (1 + t);
    return f;
  }
};

/// Max over the block of |J - J_cs| / max |J| for station s, J_cs by the complex step.
real block_error(const HeatStructure& hs, std::span<const real> W, std::size_t s,
                 const std::array<std::vector<real>, 2>& y) {
  const std::size_t nb = hs.block_size();
  testing::OneComponent oc(W.size());
  std::vector<real> J(nb * nb);
  hs.station_jacobian(oc.of(W), W.subspan(s * nb, nb), s, J);
  std::array<std::vector<cplx>, 2> yc;
  for (std::size_t k = 0; k < 2; ++k) yc[k].assign(y[k].begin(), y[k].end());
  std::vector<cplx> Wc(nb), Rc(nb);
  real err = 0, nrm = 0;
  for (std::size_t c = 0; c < nb; ++c) {
    for (std::size_t k = 0; k < nb; ++k) Wc[k] = W[s * nb + k];
    const real h = 1e-30 * std::max(std::abs(W[s * nb + c]), 1.0);
    Wc[c] += cplx(0, h);
    hs.station_residual<cplx>(s, Wc, yc, Rc);
    for (std::size_t r = 0; r < nb; ++r) {
      err = std::max(err, std::abs(Rc[r].imag() / h - J[r * nb + c]));
      nrm = std::max(nrm, std::abs(J[r * nb + c]));
    }
  }
  return err / nrm;
}

HeatStructure fuel_rod(std::size_t Nt, bool steady) {
  Geometry g;
  g.layers.push_back({materials::uo2(), 4.1e-3, 2, 6});
  g.layers.push_back({materials::zircaloy(), 4.75e-3, 1, 4});
  Gap gap;
  gap.width = 8e-5;
  gap.h_contact = 2000;
  gap.gas = materials::constant(0.3, 1.0);
  gap.emissivity_inner = 0.8;
  gap.emissivity_outer = 0.75;
  g.gaps.push_back(gap);
  HeatStructure hs(RadialModel(g), testing::straight_stations(2), {.time_degree = Nt, .steady = steady});
  hs.set_surface(Side::outer, std::make_shared<NonlinearRobin>());
  hs.set_power({{0, 1.0}}, [](std::size_t, real t) { return 2e4 * (1 + t); });
  hs.set_temperature([](std::size_t s, real r) { return 900 + 50.0 * static_cast<real>(s) - 2e7 * r * r; });
  hs.set_dt(0.2);
  return hs;
}

}  // namespace

// Fuel (axis + r-form element, SIP), gap with gas conduction and radiation, clad, nonlinear
// surface closure, temperature-dependent k and non-polynomial rho c_p of UO2.
STDG_TEST(station_blocks_complex_step) {
  for (const bool steady : {true, false})
    for (std::size_t Nt : {1u, 2u, 3u}) {
      if (steady && Nt > 1) continue;
      HeatStructure hs = fuel_rod(Nt, steady);
      std::vector<real> W(static_cast<std::size_t>(hs.size()));
      hs.initial_guess(W);
      for (std::size_t k = 0; k < W.size(); ++k) W[k] += 1e6 * std::sin(0.7 * static_cast<real>(k));
      const std::array<std::vector<real>, 2> y;
      real err = 0;
      for (std::size_t s = 0; s < hs.stations(); ++s) err = std::max(err, block_error(hs, W, s, y));
      std::printf("  %s: block size %zu, max |J - J_cs| / max |J| = %.1e\n",
                  steady ? "steady       " : (Nt == 1 ? "N_t = 1      " : Nt == 2 ? "N_t = 2      " : "N_t = 3      "),
                  hs.block_size(), err);
      STDG_CHECK(err <= 1e-13);
    }
}

namespace {

/// Fluid data component: unknowns y[s][q][k] at the padded time nodes q, read by the port
/// (residual u - data).
class FluidData final : public dg::SlabComponent, public FluidPort {
public:
  FluidData(std::size_t stations, std::size_t n1, std::vector<real> data)
      : nst_(stations), n1_(n1), data_(std::move(data)) {}
  index_t self = 0;
  [[nodiscard]] index_t size() const override { return static_cast<index_t>(data_.size()); }
  [[nodiscard]] std::vector<index_t> block_sizes() const override { return {size()}; }
  void residual(const dg::SlabState& u, index_t c, std::span<real> r) const override {
    const auto U = u.of(c);
    for (std::size_t k = 0; k < data_.size(); ++k) r[k] = U[k] - data_[k];
  }
  void block_jacobian(const dg::SlabState&, index_t, solver::BlockJacobi& P, index_t b) const override {
    auto B = P.block(b);
    for (std::size_t k = 0; k < data_.size(); ++k) B[k * data_.size() + k] = 1;
  }
  bool jacobian_times_vector(const dg::SlabState&, const dg::SlabState& v, index_t c,
                             std::span<real> jv) const override {
    const auto V = v.of(c);
    std::copy(V.begin(), V.end(), jv.begin());
    return true;
  }
  [[nodiscard]] std::size_t num_stations() const override { return nst_; }
  void trace(const dg::SlabState& u, std::size_t s, std::size_t nv, std::span<const real> tau,
             std::span<real> y) const override {
    expects(tau.size() == n1_, "FluidData: data at the padded time nodes");
    const auto U = u.of(self);
    for (std::size_t k = 0; k < n1_ * nv; ++k) y[k] = U[s * n1_ * nv + k];
  }
  void trace_tangent(const dg::SlabState&, const dg::SlabState& v, std::size_t s, std::size_t nv,
                     std::span<const real> tau, std::span<real> yd) const override {
    expects(tau.size() == n1_, "FluidData: data at the padded time nodes");
    const auto V = v.of(self);
    for (std::size_t k = 0; k < n1_ * nv; ++k) yd[k] = V[s * n1_ * nv + k];
  }

private:
  std::size_t nst_, n1_;
  std::vector<real> data_;
};

}  // namespace

// Pipe wall wetted inside by liquid (LiquidConvection on the EOS surrogate) and Robin outside:
// J v of the wall rows in a direction that moves both the wall and the fluid inputs.
STDG_TEST(jv_with_fluid_inputs) {
  const auto tb = sa::testing::make_liquid(2, 14e6, 17e6, 540, 615);
  const sa::entropy_eos eos(tb->view());
  const std::size_t Nt = 2, n1 = 2 * Nt + 2, nst = 3;  // n1: padded time nodes (D32 §8)
  std::vector<real> data;
  for (std::size_t s = 0; s < nst; ++s)
    for (std::size_t q = 0; q < n1; ++q) {
      const auto st = eos::if97::evaluate_pT(eos::if97::Equation::region1, 15.5e6, 570.0 + 3.0 * static_cast<real>(s + q))->props;
      const real u = 4.0 + 0.5 * static_cast<real>(q);
      data.insert(data.end(), {st.rho, st.rho * u, st.rho * (st.u + 0.5 * u * u)});
    }
  FluidData fluid(nst, n1, data);
  Geometry g;
  g.r_inner = 0.35;
  g.layers.push_back({materials::ss316(), 0.36, 1, 3});
  g.layers.push_back({materials::alloy690(), 0.40, 2, 4});
  HeatStructure hs(RadialModel(g), testing::straight_stations(nst), {.time_degree = Nt, .steady = false});
  STDG_CHECK(hs.time_nodes() == n1);
  hs.set_surface(Side::inner, std::make_shared<LiquidConvection>(eos, LiquidConvection::Options{
                                    .hydraulic_diameter = 0.7,
                                    .nusselt = {.correlation = TurbulentCorrelation::dittus_boelter, .prandtl_exponent = 0.3}}), &fluid);
  hs.set_surface(Side::outer, std::make_shared<Robin>(10.0, 300.0));
  hs.set_dt(0.5);
  hs.set_temperature([](std::size_t, real r) { return 580 - 100 * (r - 0.35); });
  dg::SlabSystem sys;
  fluid.self = sys.add(fluid);
  hs.set_component_index(sys.add(hs));
  std::vector<real> U(static_cast<std::size_t>(sys.size()));
  std::copy(data.begin(), data.end(), U.begin());
  hs.initial_guess(sys.slice(std::span<real>(U), hs.component_index()));
  std::vector<real> v(U.size()), jv(U.size());
  for (std::size_t k = 0; k < U.size(); ++k) v[k] = 1e-3 * std::cos(0.37 * static_cast<real>(k)) * std::max(std::abs(U[k]), 1.0);
  auto prob = sys.problem({dg::SlabSystem::Preconditioner::block_jacobi, true});
  STDG_CHECK(prob.jac_times_vec(U, v, jv, true) == solver::CallbackStatus::ok);
  // complex step on the wall rows: W + i h vW, y + i h vy
  const auto Wv = sys.slice(std::span<const real>(U), hs.component_index());
  const auto dW = sys.slice(std::span<const real>(v), hs.component_index());
  const auto jw = sys.slice(std::span<const real>(jv), hs.component_index());
  const std::size_t nb = hs.block_size();
  real err = 0, nrm = 0;
  const real h = 1e-30;
  for (std::size_t s = 0; s < nst; ++s) {
    std::array<std::vector<cplx>, 2> yc;
    for (std::size_t k = 0; k < n1 * 3; ++k) yc[0].push_back(cplx(U[s * n1 * 3 + k], h * v[s * n1 * 3 + k]));
    std::vector<cplx> Wc(nb), Rc(nb);
    for (std::size_t k = 0; k < nb; ++k) Wc[k] = cplx(Wv[s * nb + k], h * dW[s * nb + k]);
    hs.station_residual<cplx>(s, Wc, yc, Rc);
    for (std::size_t k = 0; k < nb; ++k) {
      err = std::max(err, std::abs(Rc[k].imag() / h - jw[s * nb + k]));
      nrm = std::max(nrm, std::abs(jw[s * nb + k]));
    }
  }
  std::printf("  wall rows: max |J v - complex step| / max |J v| = %.1e\n", err / nrm);
  STDG_CHECK(err <= 1e-12 * nrm);
  // station blocks of the same structure
  std::array<std::vector<real>, 2> y;
  real berr = 0;
  testing::OneComponent oc(U.size());
  for (std::size_t s = 0; s < nst; ++s) {
    hs.gather_inputs(dg::SlabState(U, std::vector<index_t>{0, static_cast<index_t>(data.size()), static_cast<index_t>(U.size())}), s, y);
    std::vector<real> Wcopy(Wv.begin(), Wv.end());
    std::vector<real> J(nb * nb);
    // block via the system view (fluid inputs from the data component)
    const std::vector<index_t> off{0, static_cast<index_t>(data.size()), static_cast<index_t>(U.size())};
    hs.station_jacobian(dg::SlabState(U, off), std::span<const real>(Wcopy).subspan(s * nb, nb), s, J);
    std::array<std::vector<cplx>, 2> yc;
    yc[0].assign(y[0].begin(), y[0].end());
    std::vector<cplx> Wc(nb), Rc(nb);
    real nJ = 0, e = 0;
    for (std::size_t c = 0; c < nb; ++c) {
      for (std::size_t k = 0; k < nb; ++k) Wc[k] = Wcopy[s * nb + k];
      Wc[c] += cplx(0, 1e-30 * std::abs(Wcopy[s * nb + c]) + 1e-30);
      hs.station_residual<cplx>(s, Wc, yc, Rc);
      for (std::size_t r = 0; r < nb; ++r) {
        e = std::max(e, std::abs(Rc[r].imag() / (1e-30 * std::abs(Wcopy[s * nb + c]) + 1e-30) - J[r * nb + c]));
        nJ = std::max(nJ, std::abs(J[r * nb + c]));
      }
    }
    berr = std::max(berr, e / nJ);
  }
  (void)oc;
  std::printf("  station blocks with liquid convection: max |J - J_cs| / max |J| = %.1e\n", berr);
  STDG_CHECK(berr <= 1e-12);
  // fluid-side partials d q''/d y against the complex step
  std::vector<WallFlux<real>> d(3);
  const std::vector<index_t> off{0, static_cast<index_t>(data.size()), static_cast<index_t>(U.size())};
  hs.surface_flux_partials(dg::SlabState(U, off), 1, Side::inner, 2, d);
  real perr = 0;
  for (std::size_t k = 0; k < 3; ++k) {
    std::array<std::vector<cplx>, 2> yc;
    for (std::size_t i = 0; i < n1 * 3; ++i) yc[0].push_back(U[1 * n1 * 3 + i]);
    const real hk = 1e-30 * std::abs(U[1 * n1 * 3 + 2 * 3 + k]);
    yc[0][2 * 3 + k] += cplx(0, hk);
    std::vector<cplx> Wc(Wv.begin() + static_cast<std::ptrdiff_t>(nb), Wv.begin() + static_cast<std::ptrdiff_t>(2 * nb));
    std::vector<WallFlux<cplx>> f(n1);
    hs.surface_eval<cplx>(1, Wc, yc, Side::inner, f);
    perr = std::max(perr, std::abs(f[2].total().imag() / hk - d[k].total()) / std::abs(d[k].total()));
  }
  std::printf("  surface_flux_partials: max relative error vs complex step = %.1e\n", perr);
  STDG_CHECK(perr <= 1e-10);
}

// T5 §5.2 safeguard: steep-front probes (T5 t5_kbound.py) give s < 1 and min k_s >= min k_j/2;
// resolved profiles keep s = 1. The station block with an active safeguard (s frozen) still
// equals the complex step (which takes the same branch).
STDG_TEST(safeguard) {
  struct Probe {
    std::size_t N;
    real w, ratio;
  };
  for (const Probe p : {Probe{8, 0.05, 10}, Probe{6, 0.05, 30}, Probe{10, 0.02, 100}, Probe{8, 0.3, 10}}) {
    std::vector<real> x(p.N + 1), kn(p.N + 1), kc(p.N + 1);
    cheb::cgl_nodes(p.N, x);
    real kmin = 1e300;
    for (std::size_t j = 0; j <= p.N; ++j) {
      kn[j] = 1 + 0.5 * (p.ratio - 1) * (1 + std::tanh((x[j] - 0.1) / p.w));
      kmin = std::min(kmin, kn[j]);
    }
    cheb::values_to_coeffs(kn, kc);
    const real s = RadialModel::safeguard_factor(kc, 0.5 * kmin);
    real mins = 1e300, min0 = 1e300;
    for (int i = 0; i <= 20000; ++i) {
      const real xi = -1 + i / 10000.0;
      std::vector<real> ks(kc);
      for (std::size_t m = 1; m < ks.size(); ++m) ks[m] *= s;
      mins = std::min(mins, cheb::eval(ks, xi));
      min0 = std::min(min0, cheb::eval(kc, xi));
    }
    std::printf("  N = %2zu, w = %.2f, ratio %3.0f: min k_h = %8.3f, s = %.4f, min k_s = %.4f (bound %.4f)\n",
                p.N, p.w, p.ratio, min0, s, mins, 0.5 * kmin);
    STDG_CHECK(mins >= 0.5 * kmin * (1 - 1e-12));
    if (p.w >= 0.3) STDG_CHECK(s == 1.0);
    if (min0 < 0.5 * kmin) STDG_CHECK(s < 1.0);
  }
  // slab with an active safeguard: steep k(T) and a steep initial profile
  const Material steep("steep", 200, 2000, [](real T) { return 1 + 14.5 * (1 + std::tanh((T - 700) / 10)); },
                       [](real) { return 2e6; });
  Geometry g;
  g.r_inner = 0.01;
  g.layers.push_back({steep, 0.02, 1, 8});
  HeatStructure hs(RadialModel(g), testing::straight_stations(2), {.time_degree = 2, .steady = false});
  hs.set_surface(Side::outer, std::make_shared<Robin>(1e3, 600.0));
  hs.set_dt(1.0);
  hs.set_temperature([](std::size_t, real r) { return 700 + 200 * std::tanh((r - 0.0155) / 2e-4); });
  std::vector<real> W(static_cast<std::size_t>(hs.size()));
  hs.initial_guess(W);
  testing::OneComponent oc(W.size());
  hs.set_component_index(0);
  const std::size_t damped = hs.damped_elements(oc.of(W));
  const real err = block_error(hs, W, 0, {});
  std::printf("  steep slab: %zu damped (time node, element) evaluations, max |J - J_cs| / max |J| = %.1e\n", damped, err);
  STDG_CHECK(damped > 0);
  STDG_CHECK(err <= 1e-13);
}

// Constant k per layer, rho c_p = 1, gap with constant conductance, Robin surface: the steady
// Jacobian is the SIP operator B_h of T5 Defn. 5.1 (sigma = mu_L + mu_R): symmetric and
// positive definite (Prop. 5.1).
STDG_TEST(sip_operator_spd) {
  for (std::size_t N : {2u, 3u, 4u, 6u, 8u, 12u}) {
    Geometry g;
    g.layers.push_back({materials::constant(3.0, 1.0), 4.1e-3, 2, N});
    g.layers.push_back({materials::constant(17.0, 1.0), 4.75e-3, 2, N});
    g.layers.push_back({materials::constant(0.3, 1.0), 5.5e-3, 1, N});
    Gap gap;
    gap.width = 8e-5;
    gap.h_contact = 5000;
    g.gaps.push_back(gap);
    g.gaps.push_back(std::nullopt);
    HeatStructure hs(RadialModel(g), testing::straight_stations(2), {.time_degree = 1, .steady = true});
    hs.set_surface(Side::outer, std::make_shared<Robin>(1e4, 300.0));
    hs.set_uniform_temperature(600.0);
    std::vector<real> W(static_cast<std::size_t>(hs.size()));
    hs.initial_guess(W);
    testing::OneComponent oc(W.size());
    const std::size_t n = hs.block_size();
    std::vector<real> K(n * n);
    hs.station_jacobian(oc.of(W), W, 0, K);
    real asym = 0, nrm = 0;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        asym = std::max(asym, std::abs(K[i * n + j] - K[j * n + i]));
        nrm = std::max(nrm, std::abs(K[i * n + j]));
      }
    // Cholesky: all pivots positive
    std::vector<real> L(K);
    real minpiv = 1e300;
    bool ok = true;
    for (std::size_t j = 0; j < n && ok; ++j) {
      real d = L[j * n + j];
      for (std::size_t k = 0; k < j; ++k) d -= L[j * n + k] * L[j * n + k];
      if (!(d > 0)) { ok = false; break; }
      minpiv = std::min(minpiv, d);
      const real ljj = std::sqrt(d);
      L[j * n + j] = ljj;
      for (std::size_t i = j + 1; i < n; ++i) {
        real v = L[i * n + j];
        for (std::size_t k = 0; k < j; ++k) v -= L[i * n + k] * L[j * n + k];
        L[i * n + j] = v / ljj;
      }
    }
    std::printf("  N = %2zu: n = %3zu, max |K - K^T| / max |K| = %.1e, Cholesky %s (min pivot %.2e)\n", N, n,
                asym / nrm, ok ? "succeeds" : "FAILS", minpiv);
    STDG_CHECK(asym <= 1e-14 * nrm);
    STDG_CHECK(ok);
  }
}

int main() { return stdg::test::run_all(); }
