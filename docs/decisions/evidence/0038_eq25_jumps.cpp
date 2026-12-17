// Evidence for ADR 0038 (D38): jumps of the thermal conductivity at the density-range boundaries
// of IAPWS R15-11 Eq. (25), on the liquid side (as measured in PR #119) and on the vapour side.
//
// At each boundary rho_b (100, 250, 400, 600 kg/m^3) both coefficient pieces are evaluated at the
// same state (rho_b, T) with IF97 inputs, T in steps of 0.05 K. Reported: the jump of lambda
// relative to lambda, the jumps of d lambda/d rho|_T and d lambda/d T|_rho relative to the
// derivative and scaled by lambda/rho and lambda/T, and the share of lambda_2 in lambda.
// The method follows the test zeta_range_boundary_jumps of tests/eos/test_transport.cpp.
//
// Needs the headers and IF97 sources of PR #119 (stdg::eos::transport). Not built by CMake.
// Build, from the repository root (one command):
//   g++-13 -std=c++23 -O2 -Iinclude -Isrc docs/decisions/evidence/0038_eq25_jumps.cpp
//     src/eos/if97_basic.cpp src/eos/if97_solve.cpp src/eos/potential.cpp -o eq25_jumps
// Run at PR #119 head 58b03f2 with GCC 13.3; the output is quoted in ADR 0038, E2 to E4.
#include <array>
#include <cmath>
#include <cstdio>
#include "stdg/eos/if97/if97.hpp"
#include "stdg/eos/transport/transport.hpp"
#include "stdg/euler/dual.hpp"
using namespace stdg;
namespace ia = stdg::eos::transport::iapws;
namespace f = stdg::eos::if97;
using d6 = euler::dual<6>;
struct pt { bool ok = false; ia::thermo_inputs in{}; real p = 0; };
static pt inputs(f::Equation eq, real rho, real T) {
  pt o; const auto st = f::evaluate_rhoT(eq, rho, T); if (!st) return o;
  const auto& pr = st->props; if (!(pr.dpdrho_T > 0) || !(pr.cv > 0)) return o;
  o.ok = true; o.in = {rho, T, pr.cp, pr.cv, 1.0 / pr.dpdrho_T, ia::viscosity(rho, T)}; o.p = pr.p; return o;
}
static ia::basic_thermo_inputs<d6> seeded(const ia::thermo_inputs& in) {
  const std::array<real, 6> v = {in.rho, in.T, in.cp, in.cv, in.drho_dp_T, in.mu};
  std::array<d6, 6> x{}; for (std::size_t i = 0; i < 6; ++i) { x[i] = d6(v[i]); x[i].d[i] = 1.0; }
  return {x[0], x[1], x[2], x[3], x[4], x[5]};
}
int main() {
  for (int side = 0; side < 2; ++side) {   // 0: liquid side (as PR #119), 1: vapour side
    std::printf("%s side\n", side ? "vapour/supercritical-low-density" : "liquid");
    for (int j = 0; j < 4; ++j) {
      const real rho = ia::zeta_range_upper[static_cast<std::size_t>(j)] * ia::rho_star;
      real Tlo = 0, Thi = 0, wv = 0, wr = 0, wt = 0, Tv = 0, l2max = 0, sr = 0, sT = 0; std::size_t n = 0;
      for (int k = 0; k <= 12000; ++k) {
        const real T = 273.15 + 0.05 * k; if (T > (side ? 800.0 : 650.0)) break;
        f::Equation eq;
        if (side == 0) {
          if (T < f::Tc) { const auto s = f::saturation_T(T); if (!s || !(rho >= s->liquid.props.rho)) continue; }
          else if (!(rho > f::rhoc)) continue;
          eq = T <= f::T_13 ? f::Equation::region1 : f::Equation::region3;
        } else {
          if (T < f::Tc) { const auto s = f::saturation_T(T); if (!s || !(rho <= s->vapour.props.rho)) continue; }
          else if (!(rho < f::rhoc)) continue;
          // region 2 or 3: take the one that evaluate_pT confirms
          bool found = false;
          for (auto c : {f::Equation::region2, f::Equation::region3}) {
            const auto e = inputs(c, rho, T); if (!e.ok) continue;
            const auto chk = f::evaluate_pT(e.p, T);
            if (chk && std::abs(chk->props.rho - rho) < 1e-6 * rho) { eq = c; found = true; break; }
          }
          if (!found) continue;
        }
        const auto e = inputs(eq, rho, T); if (!e.ok) continue;
        const real hr = 1e-6 * rho, hT = 1e-6 * T;
        const auto rp = inputs(eq, rho + hr, T), rm = inputs(eq, rho - hr, T), tp = inputs(eq, rho, T + hT), tm = inputs(eq, rho, T - hT);
        if (!(rp.ok && rm.ok && tp.ok && tm.ok)) continue;
        auto vec = [](const ia::thermo_inputs& a) { return std::array<real, 6>{a.rho, a.T, a.cp, a.cv, a.drho_dp_T, a.mu}; };
        std::array<real, 6> drho{}, dT{};
        for (std::size_t i = 0; i < 6; ++i) { drho[i] = (vec(rp.in)[i] - vec(rm.in)[i]) / (2 * hr); dT[i] = (vec(tp.in)[i] - vec(tm.in)[i]) / (2 * hT); }
        drho[0] = 1; drho[1] = 0; dT[0] = 0; dT[1] = 1;
        euler::dual<2> r2(rho), T2(T); r2.d[0] = 1; T2.d[1] = 1;
        const auto bg = ia::conductivity_background(r2, T2);
        const auto lo = ia::critical_enhancement(seeded(e.in), j), hi = ia::critical_enhancement(seeded(e.in), j + 1);
        auto total = [&](const d6& l, const std::array<real, 6>& dir) { real s = 0; for (std::size_t i = 0; i < 6; ++i) s += l.d[i] * dir[i]; return s; };
        const real lam = bg.v + lo.lambda2.v;
        const real dlr = bg.d[0] + total(lo.lambda2, drho), dlt = bg.d[1] + total(lo.lambda2, dT);
        const real jv = std::abs(hi.lambda2.v - lo.lambda2.v) / lam;
        const real jr = std::abs(total(hi.lambda2, drho) - total(lo.lambda2, drho)) / std::abs(dlr);
        const real jt = std::abs(total(hi.lambda2, dT) - total(lo.lambda2, dT)) / std::abs(dlt);
        ++n; if (Tlo == 0) Tlo = T; Thi = T;
        const real qr = std::abs(total(hi.lambda2, drho) - total(lo.lambda2, drho)) * rho / lam, qT = std::abs(total(hi.lambda2, dT) - total(lo.lambda2, dT)) * T / lam;
        sr = std::max(sr, qr); sT = std::max(sT, qT);
        if (k % 20 == 0 && ((side == 1 && j == 0 && T < 626) || (side == 0 && j == 3 && T < 622))) std::printf("    T=%.2f p=%.3f MPa  dlam/lam=%.2e  rho*d(dlam/drho)/lam=%.2e  T*d(dlam/dT)/lam=%.2e lam2/lam=%.4f\n", T, e.p/1e6, jv, qr, qT, lo.lambda2.v/lam);
        if (jv > wv) { wv = jv; Tv = T; }
        wr = std::max(wr, jr); wt = std::max(wt, jt); l2max = std::max(l2max, lo.lambda2.v / lam);
      }
      if (!n) { std::printf("  %d|%d rho_b=%6.1f  no state\n", j, j + 1, rho); continue; }
      std::printf("  %d|%d rho_b=%6.1f  T=%.2f-%.2f (%zu)  max|dlam|/lam=%.2e (at %.2f K)  drho: %.2e  dT: %.2e  max lam2/lam=%.3f  scaled: rho[dlam_rho]/lam=%.2e T[dlam_T]/lam=%.2e\n",
                  j, j + 1, rho, Tlo, Thi, n, wv, Tv, wr, wt, l2max, sr, sT);
    }
  }
  // pressurizer saturation state of D35
  const auto s = f::saturation_T(618.01);
  if (s) std::printf("sat 618.01 K: p=%.4f MPa rho'=%.2f rho''=%.2f\n", s->liquid.props.p / 1e6, s->liquid.props.rho, s->vapour.props.rho);
  for (real T : {560.0, 597.0, 610.0, 616.0}) { const auto st = f::evaluate_pT(15.513e6, T); if (st) std::printf("15.513 MPa, %.0f K: rho=%.2f\n", T, st->props.rho); }
}
