// Thermodynamic potentials: dimensional scaling, Legendre transform, properties.
// Owner: WP L2-R.

#include "stdg/eos/if97/potential.hpp"

#include <cmath>
#include <limits>

namespace stdg::eos {

Partials dimensional_partials(const Partials& P, double R, double T, double x_star,
                              double T_star) {
  // F(x,T) = R T phi(pi,tau), pi = x/x_star, tau = T_star/T. With T d/dT = -tau d/dtau:
  //   F_T   = R (phi - tau phi_tau)
  //   F_TT  = (R/T) tau^2 phi_tautau
  //   F_TTT = -(R/T^2) (3 tau^2 phi_tautau + tau^3 phi_tautautau)
  // and each x-derivative contributes a factor 1/x_star.
  const double tau = T_star / T;
  Partials F;
  double sx = 1.0;  // x_star^-i
  for (int i = 0; i <= 3; ++i) {
    const double q0 = P(i, 0) * sx;
    F(i, 0) = R * T * q0;
    if (i <= 2) F(i, 1) = R * (q0 - tau * P(i, 1) * sx);
    if (i <= 1) F(i, 2) = (R / T) * tau * tau * P(i, 2) * sx;
    if (i == 0)
      F(i, 3) = -(R / (T * T)) * (3.0 * tau * tau * P(i, 2) + tau * tau * tau * P(i, 3)) * sx;
    sx /= x_star;
  }
  return F;
}

HelmholtzState to_helmholtz(const GibbsState& gs) {
  // f(v,T) = g(p,T) - p v with v = g_p. With p_v = 1/g_pp and p_T|_v = -g_pT/g_pp:
  //   f_v = -p, f_T = g_T, f_vv = -1/g_pp, f_vT = g_pT/g_pp, f_TT = g_TT - g_pT^2/g_pp,
  //   f_vvv = g_ppp/g_pp^3, f_vvT = (g_ppT + g_ppp p_T)/g_pp^2,
  //   f_vTT = [(g_pTT + g_ppT p_T) g_pp - g_pT (g_ppT + g_ppp p_T)] / g_pp^2,
  //   f_TTT = g_TTT + g_pTT p_T - [2 g_pT (g_pTT + g_ppT p_T) g_pp
  //                                - g_pT^2 (g_ppT + g_ppp p_T)] / g_pp^2.
  // Then rho = 1/v.
  const auto& g = gs.g;
  const double p = gs.p;
  const double v = g(1, 0);
  const double gpp = g(2, 0), gpT = g(1, 1), gTT = g(0, 2);
  const double gppp = g(3, 0), gppT = g(2, 1), gpTT = g(1, 2), gTTT = g(0, 3);
  const double pT = -gpT / gpp;
  const double a = gppT + gppp * pT;  // d(g_pp)/dT at constant v
  const double b = gpTT + gppT * pT;  // d(g_pT)/dT at constant v
  const double gpp2 = gpp * gpp;

  const double fv = -p;
  const double fT = g(0, 1);
  const double fvv = -1.0 / gpp;
  const double fvT = gpT / gpp;
  const double fTT = gTT - gpT * gpT / gpp;
  const double fvvv = gppp / (gpp2 * gpp);
  const double fvvT = a / gpp2;
  const double fvTT = (b * gpp - gpT * a) / gpp2;
  const double fTTT = gTTT + gpTT * pT - (2.0 * gpT * b * gpp - gpT * gpT * a) / gpp2;

  HelmholtzState hs;
  hs.T = gs.T;
  const double rho = 1.0 / v;
  hs.rho = rho;
  const double r2 = rho * rho, r3 = r2 * rho, r4 = r2 * r2;
  auto& f = hs.f;
  f(0, 0) = g(0, 0) - p * v;
  f(1, 0) = -fv / r2;
  f(0, 1) = fT;
  f(2, 0) = fvv / r4 + 2.0 * fv / r3;
  f(1, 1) = -fvT / r2;
  f(0, 2) = fTT;
  f(3, 0) = -fvvv / (r4 * r2) - 6.0 * fvv / (r4 * rho) - 6.0 * fv / r4;
  f(2, 1) = fvvT / r4 + 2.0 * fvT / r3;
  f(1, 2) = -fvTT / r2;
  f(0, 3) = fTTT;
  return hs;
}

namespace {
double sqrt_or_nan(double x) {
  return x > 0.0 ? std::sqrt(x) : std::numeric_limits<double>::quiet_NaN();
}
}  // namespace

Properties properties(const GibbsState& gs) {
  const auto& g = gs.g;
  Properties pr;
  pr.p = gs.p;
  pr.T = gs.T;
  pr.v = g(1, 0);
  pr.rho = 1.0 / pr.v;
  pr.g = g(0, 0);
  pr.s = -g(0, 1);
  pr.h = g(0, 0) + gs.T * pr.s;
  pr.u = pr.h - gs.p * pr.v;
  pr.f = pr.g - gs.p * pr.v;
  const double gpp = g(2, 0), gpT = g(1, 1), gTT = g(0, 2);
  pr.cp = -gs.T * gTT;
  pr.cv = pr.cp + gs.T * gpT * gpT / gpp;
  pr.w2 = pr.v * pr.v * gTT / (gpT * gpT - gpp * gTT);
  pr.w = sqrt_or_nan(pr.w2);
  pr.dpdrho_T = -pr.v * pr.v / gpp;
  pr.dpdT_rho = -gpT / gpp;
  return pr;
}

Properties properties(const HelmholtzState& hs) {
  const auto& f = hs.f;
  const double rho = hs.rho, T = hs.T;
  Properties pr;
  pr.rho = rho;
  pr.T = T;
  pr.v = 1.0 / rho;
  pr.p = rho * rho * f(1, 0);
  pr.f = f(0, 0);
  pr.s = -f(0, 1);
  pr.u = f(0, 0) + T * pr.s;
  pr.h = pr.u + pr.p / rho;
  pr.g = pr.f + pr.p / rho;
  pr.cv = -T * f(0, 2);
  pr.dpdrho_T = 2.0 * rho * f(1, 0) + rho * rho * f(2, 0);
  pr.dpdT_rho = rho * rho * f(1, 1);
  const double pT2 = pr.dpdT_rho * pr.dpdT_rho;
  pr.cp = pr.cv + T * pT2 / (rho * rho * pr.dpdrho_T);
  pr.w2 = pr.dpdrho_T + T * pT2 / (rho * rho * pr.cv);
  pr.w = sqrt_or_nan(pr.w2);
  return pr;
}

EntropyRhoE entropy_rho_e(const HelmholtzState& hs) {
  const auto& f = hs.f;
  const double rho = hs.rho, T = hs.T;
  EntropyRhoE r;
  r.rho = rho;
  r.T = T;
  r.p = rho * rho * f(1, 0);
  r.s = -f(0, 1);
  r.e = f(0, 0) + T * r.s;
  const double cv = -T * f(0, 2);
  const double e_rho = f(1, 0) - T * f(1, 1);  // (de/drho)_T
  const double p_rhoT = 2.0 * rho * f(1, 0) + rho * rho * f(2, 0);
  const double p_Trho = rho * rho * f(1, 1);
  r.T_e = 1.0 / cv;
  r.T_rho = -e_rho / cv;
  r.p_e = p_Trho / cv;
  r.p_rho = p_rhoT + p_Trho * r.T_rho;
  r.s_e = 1.0 / T;
  r.s_rho = -r.p / (rho * rho * T);
  r.s_ee = -r.T_e / (T * T);
  r.s_re = -r.T_rho / (T * T);
  r.s_rr = -r.p_rho / (rho * rho * T) + 2.0 * r.p / (rho * rho * rho * T) +
           r.p * r.T_rho / (rho * rho * T * T);
  return r;
}

}  // namespace stdg::eos
