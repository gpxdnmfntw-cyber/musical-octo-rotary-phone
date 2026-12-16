// if97_eval: evaluate the reference IAPWS-IF97 implementation on tensor grids
// (Chebyshev-Lobatto, Chebyshev-Gauss or uniform, optionally in log variables) or on
// a list of points, and print CSV. Used to generate fitting/validation data for the
// L2 Chebyshev surrogates and for cross-checks against independent implementations
// (tools/if97/compare_reference.py). Owner: WP L2-R.
//
// Usage:
//   if97_eval EQ INPUT --x A B N --y A B N [--grid lobatto|gauss|uniform] [--logx] [--logy]
//   if97_eval EQ INPUT --stdin          (reads "x y" pairs, one per line)
//   if97_eval sat --stdin               (reads T: p_s, dp_s/dT, saturated liquid/vapour)
//   if97_eval tsat --stdin              (reads p: T_s)
//   EQ    : 1 | 2 | 2m | 3 | 5 | auto   (auto: stable region from (p,T); INPUT must be pT)
//   INPUT : pT | rhoT | rhoe            (x = p [Pa] or rho [kg/m^3]; y = T [K] or e [J/kg])
// Output columns (SI units): see `header` below. status is "ok" or the error name;
// validity is the Validity flag of the state. f_* are derivatives of f(rho,T),
// s_* of s(rho,e). Failed points print NaN in all value columns.
// Filter on the `validity` column: `unstable` rows hold finite but meaningless values.
// Performance: region 3 with INPUT pT solves rho(p,T) by a 3000-point scan per point
// (~10 ms); for region-3 fitting data use INPUT rhoT (native variables, no iteration).

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

#include "stdg/eos/if97/if97.hpp"

using namespace stdg::eos;
using namespace stdg::eos::if97;

namespace {

constexpr const char* header =
    "x,y,status,validity,equation,rho,T,p,u,s,h,g,f,cp,cv,w2,w,dpdrho_T,dpdT_rho,"
    "f_r,f_T,f_rr,f_rT,f_TT,f_rrr,f_rrT,f_rTT,f_TTT,s_r,s_e,s_rr,s_re,s_ee,"
    "T_r_e,T_e,p_r_e,p_e,iterations";
constexpr int n_values = 32;

[[noreturn]] void usage() {
  std::fputs(
      "usage: if97_eval EQ INPUT (--x A B N --y A B N [--grid lobatto|gauss|uniform]\n"
      "                 [--logx] [--logy] | --stdin)\n"
      "  EQ = 1|2|2m|3|5|auto, INPUT = pT|rhoT|rhoe\n"
      "       if97_eval sat|tsat --stdin\n",
      stderr);
  std::exit(2);
}

std::vector<double> grid(double a, double b, int n, std::string_view kind, bool logscale) {
  std::vector<double> g;
  if (n < 1) usage();
  const double la = logscale ? std::log(a) : a;
  const double lb = logscale ? std::log(b) : b;
  const double mid = 0.5 * (la + lb), half = 0.5 * (lb - la);
  for (int k = 0; k < n; ++k) {
    double t = 0.0;  // in [-1, 1], ascending
    if (n == 1) {
      t = 0.0;
    } else if (kind == "lobatto") {
      t = -std::cos(std::numbers::pi * k / (n - 1));
    } else if (kind == "gauss") {
      t = -std::cos(std::numbers::pi * (2 * k + 1) / (2 * n));
    } else if (kind == "uniform") {
      t = -1.0 + 2.0 * k / (n - 1);
    } else {
      usage();
    }
    const double z = mid + half * t;
    g.push_back(logscale ? std::exp(z) : z);
  }
  return g;
}

void print_point(double x, double y, const Expected<State, Error>& st) {
  std::printf("%.17g,%.17g,", x, y);
  if (!st) {
    std::printf("%s,,,", std::string(to_string(st.error())).c_str());
    for (int i = 0; i < n_values; ++i) std::printf("nan,");
    std::printf("0\n");
    return;
  }
  const Properties& p = st->props;
  const auto& f = st->helmholtz.f;
  const EntropyRhoE se = entropy_rho_e(st->helmholtz);
  std::printf("ok,%s,%s,", std::string(to_string(st->validity)).c_str(),
              std::string(to_string(st->equation)).c_str());
  const double vals[n_values] = {
      p.rho,   p.T,     p.p,     p.u,      p.s,     p.h,      p.g,      p.f,
      p.cp,    p.cv,    p.w2,    p.w,      p.dpdrho_T, p.dpdT_rho, f(1, 0), f(0, 1),
      f(2, 0), f(1, 1), f(0, 2), f(3, 0),  f(2, 1), f(1, 2),  f(0, 3),  se.s_rho,
      se.s_e,  se.s_rr, se.s_re, se.s_ee,  se.T_rho, se.T_e,  se.p_rho, se.p_e};
  for (double v : vals) std::printf("%.17g,", v);
  std::printf("%d\n", st->iterations);
}

}  // namespace

/// "sat": reads T values, prints p_s(T), dp_s/dT and the saturated states.
/// "tsat": reads p values, prints T_s(p).
int saturation_mode(bool by_pressure) {
  double x = 0.0;
  if (by_pressure) {
    std::puts("p,Tsat");
    while (std::scanf("%lf", &x) == 1) std::printf("%.17g,%.17g\n", x, Tsat(x));
    return 0;
  }
  std::puts("T,psat,dpsat_dT,status,rho_l,rho_v,u_l,u_v,s_l,s_v,h_l,h_v");
  while (std::scanf("%lf", &x) == 1) {
    std::printf("%.17g,%.17g,%.17g,", x, psat(x), dpsat_dT(x));
    const auto s = saturation_T(x);
    if (!s) {
      std::printf("%s,nan,nan,nan,nan,nan,nan,nan,nan\n",
                  std::string(to_string(s.error())).c_str());
      continue;
    }
    const Properties &l = s->liquid.props, &v = s->vapour.props;
    std::printf("ok,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", l.rho, v.rho, l.u, v.u,
                l.s, v.s, l.h, v.h);
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc >= 2 && std::string_view(argv[1]) == "sat") return saturation_mode(false);
  if (argc >= 2 && std::string_view(argv[1]) == "tsat") return saturation_mode(true);
  if (argc < 4) usage();
  const std::string_view eqs = argv[1], input = argv[2];
  bool automatic = false;
  Equation eq = Equation::region1;
  if (eqs == "1") {
    eq = Equation::region1;
  } else if (eqs == "2") {
    eq = Equation::region2;
  } else if (eqs == "2m") {
    eq = Equation::region2_meta;
  } else if (eqs == "3") {
    eq = Equation::region3;
  } else if (eqs == "5") {
    eq = Equation::region5;
  } else if (eqs == "auto") {
    automatic = true;
  } else {
    usage();
  }
  if (input != "pT" && input != "rhoT" && input != "rhoe") usage();
  if (automatic && input != "pT") usage();

  auto eval = [&](double x, double y) -> Expected<State, Error> {
    if (automatic) return evaluate_pT(x, y);
    if (input == "pT") return evaluate_pT(eq, x, y);
    if (input == "rhoT") return evaluate_rhoT(eq, x, y);
    return evaluate_rho_e(eq, x, y);
  };

  std::vector<double> xs, ys;
  std::string kind = "lobatto";
  bool logx = false, logy = false, from_stdin = false;
  for (int i = 3; i < argc; ++i) {
    const std::string_view a = argv[i];
    auto need = [&](int k) {
      if (i + k >= argc) usage();
    };
    if (a == "--x" || a == "--y") {
      need(3);
      const double lo = std::atof(argv[i + 1]), hi = std::atof(argv[i + 2]);
      const int n = std::atoi(argv[i + 3]);
      (a == "--x" ? xs : ys) = {lo, hi, static_cast<double>(n)};
      i += 3;
    } else if (a == "--grid") {
      need(1);
      kind = argv[++i];
    } else if (a == "--logx") {
      logx = true;
    } else if (a == "--logy") {
      logy = true;
    } else if (a == "--stdin") {
      from_stdin = true;
    } else {
      usage();
    }
  }
  std::puts(header);
  if (from_stdin) {
    double x = 0.0, y = 0.0;
    while (std::scanf("%lf %lf", &x, &y) == 2) print_point(x, y, eval(x, y));
    return 0;
  }
  if (xs.size() != 3 || ys.size() != 3) usage();
  const auto gx = grid(xs[0], xs[1], static_cast<int>(xs[2]), kind, logx);
  const auto gy = grid(ys[0], ys[1], static_cast<int>(ys[2]), kind, logy);
  for (double y : gy)
    for (double x : gx) print_point(x, y, eval(x, y));
  return 0;
}
