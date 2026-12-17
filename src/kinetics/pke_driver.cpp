// stdg_pke: standalone point-kinetics driver (WP L2b-PK, #57). Marches the kinetics block over
// time slabs with KINSOL and prints the slab-end values as CSV.
//
//   stdg_pke key=value ...
//     beta=b1,b2,...  lambda=l1,l2,...  Lambda=<s>         delayed-neutron data (required, user data)
//     N=1..4          t_end=<s>   h=<s>                    DG degree, end time, requested slab size
//     rho=<value>     rho_rate=<1/s>   rho_t0=<s>          rho_ext(t) = (t >= rho_t0) (rho + rho_rate (t - rho_t0))
//     q=<1/s>                                              external source
//     poisons=<phi0 [1/(cm^2 s)]>                          Xe/Sm with ENDF/B-VIII.0 U-235 constants and
//                                                          2200 m/s cross sections (illustrative one-group)
//     decay_heat=<file> nuclide=<name> P0=<W> r_c=<captures/fission>
//     guard=0|1                                            step guard (default 1)
// The initial state is the steady state at n = 1; rho_ext is offset so that it is critical.
#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "stdg/kinetics/kinetics.hpp"
#include "stdg/kinetics/march.hpp"
#include "stdg/kinetics/poison_data.hpp"
#include "stdg/solver/context.hpp"

using namespace stdg;
using namespace stdg::kinetics;

namespace {

std::vector<real> list(const std::string& s) {
  std::vector<real> v;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) v.push_back(std::stod(tok));
  return v;
}

template <std::size_t N>
int run(std::map<std::string, std::string>& kv) {
  auto get = [&](const std::string& k, const std::string& d) { return kv.count(k) ? kv[k] : d; };
  KineticsModel m;
  m.dn.beta = list(get("beta", ""));
  m.dn.lambda = list(get("lambda", ""));
  m.dn.Lambda = std::stod(get("Lambda", "-1"));
  m.q = std::stod(get("q", "0"));
  if (kv.count("poisons"))
    m.poisons = PoisonData::endfb80_u235(std::stod(kv["poisons"]), endfb80::sigma_c_2200_Xe135,
                                         endfb80::sigma_c_2200_Sm149);
  if (kv.count("decay_heat")) {
    const DecayHeatData d = load_decay_heat(kv["decay_heat"]);
    DecayHeatOptions o;
    o.P0 = std::stod(get("P0", "1"));
    o.fission_fractions = {{get("nuclide", d.nuclides.front().name), 1.0}};
    if (kv.count("r_c")) o.capture_per_fission = std::stod(kv["r_c"]);
    m.decay_heat = make_decay_heat_model(d, o);
  }
  m.validate();
  const auto y0 = m.steady_state(1.0);
  const real rho0 = m.critical_rho_ext(y0);
  const real rho = std::stod(get("rho", "0")), rate = std::stod(get("rho_rate", "0")),
             ts = std::stod(get("rho_t0", "0"));
  auto rho_ext = [=](real t) { return rho0 + (t >= ts ? rho + rate * (t - ts) : 0.0); };
  solver::Context ctx;
  MarchOptions mo;
  mo.step_guard = get("guard", "1") != "0";
  PointKineticsMarch<N> mar(ctx, KineticsSlab<N>(m, rho_ext), mo);
  mar.keep_records(false);
  mar.set_state(0.0, y0);
  const real t_end = std::stod(get("t_end", "1")), h = std::stod(get("h", "0.1"));
  const Layout L = m.layout();
  std::printf("t,n,P_over_P0,d1%s,h_omega,bernstein_ratio,newton\n", L.poisons ? ",chi,sigma" : "");
  while (mar.time() < t_end * (1 - 1e-14)) {
    if (!mar.advance(std::min(h, t_end - mar.time()))) {
      std::fprintf(stderr, "slab failed at t = %g: %s\n", mar.time(), mar.last_failure().c_str());
      return 2;
    }
    const auto& r = mar.records().back();
    const auto& y = mar.state();
    std::printf("%.9g,%.12g,%.12g,%.12g", mar.time(), y[0], r.power_end, y[1]);
    if (L.poisons) std::printf(",%.12g,%.12g", y[static_cast<std::size_t>(L.chi())], y[static_cast<std::size_t>(L.sigma())]);
    std::printf(",%.6g,%.6g,%ld\n", r.omega > 0 ? r.omega * r.h : 0.0, r.bernstein_ratio, r.newton);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> kv;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto e = a.find('=');
    if (e == std::string::npos) {
      std::fprintf(stderr, "usage: stdg_pke key=value ... (see the header of pke_driver.cpp)\n");
      return 1;
    }
    kv[a.substr(0, e)] = a.substr(e + 1);
  }
  try {
    switch (std::stoi(kv.count("N") ? kv["N"] : "2")) {
      case 1: return run<1>(kv);
      case 2: return run<2>(kv);
      case 3: return run<3>(kv);
      case 4: return run<4>(kv);
      default: std::fprintf(stderr, "N must be 1..4\n"); return 1;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
