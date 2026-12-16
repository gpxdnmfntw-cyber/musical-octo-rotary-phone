// Derivative verification for the IF97 reference implementation:
//  * every analytic partial up to third order of g(p,T) (regions 1, 2, 2-meta, 5) and
//    f(rho,T) (region 3) against 4th-order central differences of the next-lower
//    analytic partial;
//  * Legendre transform g(p,T) -> f(rho,T): analytic f-partials against finite
//    differences of f evaluated through the inner Newton iteration p(rho,T);
//  * properties from g and from the transformed f agree;
//  * derivatives of s(rho,e) and of T(rho,e), p(rho,e) against finite differences
//    through the inverse T(rho,e); symmetry of the Hessian;
//  * region 4: dp_s/dT against finite differences, T_s(p_s(T)) = T, B23 inverse.
// Finite differences: D_h q = [-q(x+2h) + 8 q(x+h) - 8 q(x-h) + q(x-2h)] / (12 h),
// truncation O(h^4). Tolerance: 1e-6 relative plus a round-off allowance
// 1e3 eps max|q| / h.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <limits>

#include "stdg/eos/if97/if97.hpp"
#include "test_util.hpp"

using namespace stdg::eos;
using namespace stdg::eos::if97;

namespace {

constexpr double eps = std::numeric_limits<double>::epsilon();

struct FD {
  double d;      // finite-difference derivative
  double qmax;   // max |q| over the stencil
};

FD central(const std::function<double(double)>& q, double x, double h) {
  const double a = q(x + 2 * h), b = q(x + h), c = q(x - h), d = q(x - 2 * h);
  const double qmax = std::max({std::abs(a), std::abs(b), std::abs(c), std::abs(d)});
  return {(-a + 8 * b - 8 * c + d) / (12 * h), qmax};
}

double worst = 0.0;  // largest (error / tolerance) seen, for the log

void check_fd(const char* what, double analytic, const FD& fd, double h) {
  const double tol = 1e-6 * std::abs(analytic) + 1e3 * eps * fd.qmax / h;
  const double err = std::abs(analytic - fd.d);
  worst = std::max(worst, err / tol);
  if (!(err <= tol)) {
    char buf[256];
    std::snprintf(buf, sizeof buf, "%s: analytic %.15g fd %.15g (tol %.3g)", what, analytic,
                  fd.d, tol);
    stdg::test::report(__FILE__, __LINE__, buf);
  }
}

/// All (i,j) with i+j <= 2: d/dx of P(i,j) vs P(i+1,j), d/dy of P(i,j) vs P(i,j+1).
void check_partials(const char* label, const std::function<Partials(double, double)>& P,
                    double x, double y, double hx, double hy) {
  const Partials p0 = P(x, y);
  for (int i = 0; i <= 2; ++i) {
    for (int j = 0; i + j <= 2; ++j) {
      char what[128];
      std::snprintf(what, sizeof what, "%s d/dx P(%d,%d) at (%g,%g)", label, i, j, x, y);
      check_fd(what, p0(i + 1, j), central([&](double s) { return P(s, y)(i, j); }, x, hx), hx);
      std::snprintf(what, sizeof what, "%s d/dy P(%d,%d) at (%g,%g)", label, i, j, x, y);
      check_fd(what, p0(i, j + 1), central([&](double s) { return P(x, s)(i, j); }, y, hy), hy);
    }
  }
}

struct PT {
  Equation eq;
  double p, T;
};

const PT gibbs_points[] = {
    {Equation::region1, 3e6, 300},      {Equation::region1, 80e6, 300},
    {Equation::region1, 3e6, 500},      {Equation::region1, 50e6, 600},
    {Equation::region1, 20e6, 620},     {Equation::region2, 3.5e3, 300},
    {Equation::region2, 3.5e3, 700},    {Equation::region2, 30e6, 700},
    {Equation::region2, 10e6, 900},     {Equation::region2, 1e6, 460},
    {Equation::region2, 80e6, 1050},    {Equation::region2_meta, 1e6, 450},
    {Equation::region2_meta, 1.5e6, 450}, {Equation::region2_meta, 5e6, 530},
    {Equation::region5, 0.5e6, 1500},   {Equation::region5, 30e6, 1500},
    {Equation::region5, 30e6, 2000},
};

struct RT {
  double rho, T;
};
const RT r3_points[] = {{500, 650},  {200, 650},  {500, 750}, {322, 647.2},
                        {100, 700},  {700, 630},  {150, 640}, {400, 860}};

}  // namespace

STDG_TEST(gibbs_partials_fd) {
  for (const auto& pt : gibbs_points) {
    check_partials(
        std::string(to_string(pt.eq)).c_str(),
        [&](double p, double T) { return gibbs(pt.eq, p, T).g; }, pt.p, pt.T, 1e-3 * pt.p,
        1e-4 * pt.T);
  }
}

STDG_TEST(region3_partials_fd) {
  for (const auto& r : r3_points) {
    check_partials(
        "region3", [&](double rho, double T) { return region3_helmholtz(rho, T).f; }, r.rho,
        r.T, 1e-4 * r.rho, 1e-4 * r.T);
  }
}

STDG_TEST(dimensional_scaling_matches_release_formulas) {
  // Region-1 property relations of the release: v = (R T / p) pi gamma_pi, h = R T tau gamma_tau,
  // cp = -R tau^2 gamma_tautau at the Table 5 point (3 MPa, 300 K).
  const double p = 3e6, T = 300, pi = p / 16.53e6, tau = 1386.0 / T;
  const Partials d = dimensionless(Equation::region1, pi, tau);
  const Properties pr = properties(region1_gibbs(p, T));
  STDG_CHECK_CLOSE(pr.v, R * T / p * pi * d(1, 0), 1e-15 * pr.v);
  STDG_CHECK_CLOSE(pr.h, R * T * tau * d(0, 1), 1e-13 * pr.h);
  STDG_CHECK_CLOSE(pr.cp, -R * tau * tau * d(0, 2), 1e-14 * pr.cp);
}

STDG_TEST(legendre_transform_fd) {
  for (const auto& pt : gibbs_points) {
    const GibbsState gs = gibbs(pt.eq, pt.p, pt.T);
    const HelmholtzState hs = to_helmholtz(gs);
    // f itself through the inner Newton iteration
    const auto st = evaluate_rhoT(pt.eq, hs.rho, pt.T, pt.p);
    STDG_CHECK(st.has_value());
    if (!st) continue;
    STDG_CHECK_CLOSE(st->helmholtz.f(0, 0), hs.f(0, 0),
                     1e-12 * (std::abs(hs.f(0, 0)) + pt.p / hs.rho));
    // p is recovered up to the conditioning of p(rho): dp = rho (dp/drho)_T drho/rho.
    STDG_CHECK_CLOSE(st->props.p, pt.p, 1e-12 * pt.p + 10 * eps * hs.rho * st->props.dpdrho_T);
    // f-partials by finite differences of the Newton-based f(rho,T)
    auto F = [&](double rho, double T) {
      const auto s = evaluate_rhoT(pt.eq, rho, T, pt.p);
      return s ? s->helmholtz.f : Partials{};
    };
    check_partials((std::string("legendre ") + std::string(to_string(pt.eq))).c_str(), F,
                   hs.rho, pt.T, 1e-4 * hs.rho, 1e-4 * pt.T);
  }
}

STDG_TEST(properties_gibbs_vs_helmholtz) {
  for (const auto& pt : gibbs_points) {
    const GibbsState gs = gibbs(pt.eq, pt.p, pt.T);
    const Properties a = properties(gs);
    const Properties b = properties(to_helmholtz(gs));
    const double tol = 1e-12;
    STDG_CHECK_CLOSE(a.p, b.p, tol * a.p);
    STDG_CHECK_CLOSE(a.rho, b.rho, tol * a.rho);
    STDG_CHECK_CLOSE(a.u, b.u, tol * std::abs(a.h));
    STDG_CHECK_CLOSE(a.h, b.h, tol * std::abs(a.h));
    STDG_CHECK_CLOSE(a.s, b.s, tol * std::abs(a.s) + 1e-9);
    STDG_CHECK_CLOSE(a.cp, b.cp, tol * a.cp);
    STDG_CHECK_CLOSE(a.cv, b.cv, tol * a.cp);
    STDG_CHECK_CLOSE(a.w, b.w, tol * a.w);
    STDG_CHECK_CLOSE(a.dpdrho_T, b.dpdrho_T, tol * a.dpdrho_T);
    STDG_CHECK_CLOSE(a.dpdT_rho, b.dpdT_rho, tol * std::abs(a.dpdT_rho));
  }
}

STDG_TEST(entropy_rho_e_fd) {
  struct Case {
    Equation eq;
    double rho, T;
  };
  const Case cases[] = {
      {Equation::region1, 996.5, 300}, {Equation::region1, 850, 500},
      {Equation::region2, 0.5, 500},   {Equation::region2, 50, 700},
      {Equation::region2_meta, 5, 450}, {Equation::region3, 500, 650},
      {Equation::region3, 200, 650},   {Equation::region3, 322, 700},
      {Equation::region5, 1.0, 1500},
  };
  for (const auto& c : cases) {
    const auto st = evaluate_rhoT(c.eq, c.rho, c.T);
    STDG_CHECK(st.has_value());
    if (!st) continue;
    const EntropyRhoE es = entropy_rho_e(st->helmholtz);
    STDG_CHECK_CLOSE(es.s_e, 1.0 / c.T, 1e-15 / c.T);
    // s(rho,e), T(rho,e), p(rho,e) through the inverse T(rho,e)
    auto at = [&](double rho, double e) {
      const auto s = evaluate_rho_e(c.eq, rho, e, c.T);
      return s ? entropy_rho_e(s->helmholtz) : EntropyRhoE{};
    };
    const double hr = 1e-4 * c.rho;
    const double he = 1e-4 * (std::abs(es.e) + st->props.cv * c.T);
    auto fr = [&](auto get) {
      return central([&](double r) { return get(at(r, es.e)); }, c.rho, hr);
    };
    auto fe = [&](auto get) {
      return central([&](double e) { return get(at(c.rho, e)); }, es.e, he);
    };
    check_fd("s_rho", es.s_rho, fr([](const EntropyRhoE& x) { return x.s; }), hr);
    check_fd("s_e", es.s_e, fe([](const EntropyRhoE& x) { return x.s; }), he);
    check_fd("s_rr", es.s_rr, fr([](const EntropyRhoE& x) { return x.s_rho; }), hr);
    check_fd("s_re (d/de s_rho)", es.s_re, fe([](const EntropyRhoE& x) { return x.s_rho; }),
             he);
    check_fd("s_re (d/drho s_e)", es.s_re, fr([](const EntropyRhoE& x) { return x.s_e; }), hr);
    check_fd("s_ee", es.s_ee, fe([](const EntropyRhoE& x) { return x.s_e; }), he);
    check_fd("T_rho", es.T_rho, fr([](const EntropyRhoE& x) { return x.T; }), hr);
    check_fd("T_e", es.T_e, fe([](const EntropyRhoE& x) { return x.T; }), he);
    check_fd("p_rho", es.p_rho, fr([](const EntropyRhoE& x) { return x.p; }), hr);
    check_fd("p_e", es.p_e, fe([](const EntropyRhoE& x) { return x.p; }), he);
    // Stability <=> concavity of s(v,e), v = 1/rho (not of s(rho,e): the map rho -> v
    // is nonlinear). s_v = -rho^2 s_rho, s_vv = rho^4 s_rr + 2 rho^3 s_rho,
    // s_ve = -rho^2 s_re. All cases here are stable states.
    const double r = c.rho;
    const double s_vv = r * r * r * r * es.s_rr + 2 * r * r * r * es.s_rho;
    const double s_ve = -r * r * es.s_re;
    STDG_CHECK(es.s_ee < 0.0);
    STDG_CHECK(s_vv * es.s_ee - s_ve * s_ve > 0.0);
    // s_ee < 0 and det > 0 are equivalent to c_v > 0 and (dp/dv)_T < 0 (Callen 1985,
    // Sec. 8.1), which the Validity flag checks.
    STDG_CHECK(st->validity != Validity::unstable);
  }
}

STDG_TEST(region4_derivative_and_inverse) {
  for (double T = 273.15; T <= 647.0; T += 3.7) {
    const double h = 1e-3;
    check_fd("dpsat_dT", dpsat_dT(T), central([](double t) { return psat(t); }, T, h), h);
    // Eqs. (30) and (31) are exact inverses of the implicit Eq. (29).
    STDG_CHECK_CLOSE(Tsat(psat(T)), T, 1e-13 * T);
  }
  for (double p = 0.62e3; p <= 22.06e6; p *= 1.37) {
    STDG_CHECK_CLOSE(psat(Tsat(p)), p, 1e-12 * p);
  }
}

STDG_TEST(b23_inverse) {
  for (double T = 623.15; T <= 863.15; T += 10.0) {
    STDG_CHECK_CLOSE(T_b23(p_b23(T)), T, 1e-10 * T);
  }
  std::printf("  worst FD error / tolerance: %.3g\n", worst);
}

int main() { return stdg::test::run_all(); }
