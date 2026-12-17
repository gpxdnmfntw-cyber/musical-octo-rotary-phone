// Exact Jacobian blocks of the kinetics slab against complex-step differentiation of the
// residual (T4 6.2E): J_KK (all couplings: reactivity, poisons, decay heat, actinide chain),
// dR/dz (padded non-polynomial feedback), the heat-source block, the structured exact solve.
// WP L2b-PK (#57).
#include <cmath>
#include <complex>
#include <random>

#include "stdg/kinetics/decay_heat_data.hpp"
#include "stdg/kinetics/slab.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::kinetics;
using cplx = std::complex<real>;

namespace {

KineticsModel make_model(bool poisons, bool decay_heat, real Lambda = 2e-5) {
  KineticsModel m;
  // Illustrative six-group data (T4 section 7; test data only)
  m.dn = {Lambda, {2.15e-4, 14.24e-4, 12.74e-4, 25.68e-4, 7.48e-4, 2.73e-4}, {0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01}};
  m.q = 1e3;
  if (poisons) {
    PoisonData p = PoisonData::endfb80_u235(3e13, 2.6e-18, 4.0e-20);
    p.Phi_X *= 50;  // strong burn-up term so that the bilinear blocks matter
    p.Phi_S *= 50;
    p.w_X = 1.3;
    p.w_S = 0.7;
    m.poisons = p;
  }
  if (decay_heat) {
    DecayHeatData d = load_decay_heat(std::string(STDG_SOURCE_DIR) + "/data/decay_heat/endfb80_U235_thermal.txt");
    d.capture_correction = {{0, 1.0}, {50, 1.03}, {500, 1.05}};  // synthetic G(t) to exercise the term
    DecayHeatOptions o;
    o.P0 = 3.983e9;
    o.fission_fractions = {{"U235", 1.0}};
    o.capture_per_fission = 0.6;  // synthetic r_c: actinide chain active
    o.t_irr = 3e7;
    m.decay_heat = make_decay_heat_model(d, o);
  }
  return m;
}

std::vector<Feedback> make_feedback() {
  // Doppler-like sqrt and a cubic moderator term (two observables)
  Feedback dop{[](real z) { return -0.003 * (std::sqrt(1 + z) - 1); },
               [](real z) { return -0.0015 / std::sqrt(1 + z); },
               [](cplx z) { return -0.003 * (std::sqrt(1.0 + z) - 1.0); }};
  Feedback mod{[](real z) { return -0.002 * z + 0.0004 * z * z * z; },
               [](real z) { return -0.002 + 0.0012 * z * z; },
               [](cplx z) { return -0.002 * z + 0.0004 * z * z * z; }};
  return {dop, mod};
}

template <std::size_t N>
void check_slab(KineticsSlab<N>& s, std::mt19937& gen, const char* label) {
  std::uniform_real_distribution<real> U(-1, 1);
  const auto S = static_cast<std::size_t>(s.size());
  const auto Z = static_cast<std::size_t>(s.observable_size());
  const auto mag = s.unknown_magnitudes();
  std::vector<real> Y(S), z(Z), R(S);
  for (std::size_t i = 0; i < S; ++i) Y[i] = mag[i] * ((i % (N + 1) == 0) ? 1 + 0.3 * U(gen) : 0.2 * U(gen));
  for (std::size_t i = 0; i < Z; ++i) z[i] = (i % (N + 1) == 0) ? 0.4 + 0.1 * U(gen) : 0.05 * U(gen);
  std::vector<real> J(S * S), Jz(S * Z);
  s.jacobian(Y, z, J);
  s.jacobian_observables(Y, z, Jz);
  s.residual(Y, z, R);

  const real eps = 1e-30;
  std::vector<cplx> Yc(Y.begin(), Y.end()), zc(z.begin(), z.end()), Rc(S);
  real errK = 0, errZ = 0, errR = 0;
  // residual consistency (real vs complex path)
  s.residual_complex(Yc, zc, Rc);
  for (std::size_t r = 0; r < S; ++r) errR = std::max(errR, std::abs(Rc[r].real() - R[r]));
  std::vector<real> rowmax(S, 0);
  for (std::size_t r = 0; r < S; ++r)
    for (std::size_t c = 0; c < S; ++c) rowmax[r] = std::max(rowmax[r], std::abs(J[r * S + c]) * mag[c]);
  for (std::size_t c = 0; c < S; ++c) {
    Yc[c] += cplx(0, eps);
    s.residual_complex(Yc, zc, Rc);
    Yc[c] = Y[c];
    for (std::size_t r = 0; r < S; ++r) {
      const real d = std::abs(Rc[r].imag() / eps - J[r * S + c]) * mag[c];
      errK = std::max(errK, d / std::max(rowmax[r], 1e-300));
    }
  }
  for (std::size_t c = 0; c < Z; ++c) {
    zc[c] += cplx(0, eps);
    s.residual_complex(Yc, zc, Rc);
    zc[c] = z[c];
    for (std::size_t r = 0; r < S; ++r) {
      const real d = std::abs(Rc[r].imag() / eps - Jz[r * Z + c]);
      errZ = std::max(errZ, d / std::max(rowmax[r], 1e-300));
    }
  }
  std::printf("  %s N=%zu: size %zu, |J_KK - CS| %.2e, |J_Kz - CS| %.2e (relative to row scale)\n", label, N, S, errK, errZ);
  STDG_CHECK(errR == 0);
  STDG_CHECK(errK < 1e-13);
  STDG_CHECK(errZ < 1e-13);

  // structured factorization: apply == dense J, solve(J v) == v
  typename KineticsSlab<N>::Factorization F(s);
  F.assemble(Y, z);
  STDG_CHECK(F.info() == 0);
  std::vector<real> v(S), Jv(S), Jv2(S);
  for (auto& x : v) x = U(gen);
  F.apply(v, Jv);
  real e1 = 0, nrm = 0;
  for (std::size_t r = 0; r < S; ++r) {
    real t = 0;
    for (std::size_t c = 0; c < S; ++c) t += J[r * S + c] * v[c];
    e1 = std::max(e1, std::abs(t - Jv[r]));
    nrm = std::max(nrm, std::abs(t));
  }
  STDG_CHECK(e1 <= 1e-14 * nrm);
  Jv2 = Jv;
  F.solve_in_place(Jv2);
  real e2 = 0;
  for (std::size_t r = 0; r < S; ++r) e2 = std::max(e2, std::abs(Jv2[r] - v[r]));
  STDG_CHECK(e2 < 1e-9);

  // heat source: linear, power() = Jp Y
  std::vector<real> Jp(2 * (N + 1) * S), pf(N + 1), pd(N + 1);
  s.power_jacobian(Jp);
  s.power(Y, pf, pd);
  for (std::size_t r = 0; r < 2 * (N + 1); ++r) {
    real t = 0;
    for (std::size_t c = 0; c < S; ++c) t += Jp[r * S + c] * Y[c];
    STDG_CHECK_CLOSE(t, r <= N ? pf[r] : pd[r - N - 1], 1e-14 * (std::abs(t) + 1));
  }
}

}  // namespace

STDG_TEST(jacobian_vs_complex_step_full_model) {
  std::mt19937 gen(11);
  auto rho_ext = [](real t) { return 0.002 + 0.001 * std::sin(3 * t) + 0.0005 * std::exp(-t); };
  const KineticsModel m = make_model(true, true);
  const auto y0 = m.steady_state(1.0, 3e7);
  {
    KineticsSlab<1> s(m, rho_ext, make_feedback());
    s.set_slab(0.3, 0.7, y0);
    check_slab(s, gen, "full");
  }
  {
    KineticsSlab<3> s(m, rho_ext, make_feedback());
    s.set_slab(0.3, 0.7, y0);
    check_slab(s, gen, "full");
  }
}

STDG_TEST(jacobian_vs_complex_step_variants) {
  std::mt19937 gen(5);
  auto rho_ext = [](real t) { return -0.01 * t * t; };
  // prompt-jump limit Lambda = 0, no feedback
  {
    const KineticsModel m = make_model(true, false, 0.0);
    KineticsSlab<2> s(m, rho_ext);
    s.set_slab(0.0, 1.5, m.steady_state(1.0));
    check_slab(s, gen, "Lambda=0");
  }
  // prescribed amplitude (poisons and decay heat driven by n(t))
  {
    const KineticsModel m = make_model(true, true);
    KineticsSlab<2> s(m, rho_ext, make_feedback());
    s.set_prescribed_amplitude([](real t) { return std::exp(-0.1 * t); });
    s.set_slab(10.0, 100.0, m.steady_state(1.0));
    check_slab(s, gen, "prescribed n");
  }
  // kinetics only, N = 4
  {
    const KineticsModel m = make_model(false, false);
    KineticsSlab<4> s(m, rho_ext, make_feedback());
    s.set_slab(1.0, 0.01, m.steady_state(2.0));
    check_slab(s, gen, "PKE only");
  }
}

int main() { return stdg::test::run_all(); }
