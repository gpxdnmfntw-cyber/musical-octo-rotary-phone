// The pump in the network with the user's homologous table (P2, issue #167; P7 of ADR 0068;
// D30, ADR 0031 §1). The INAC 2015 table is not in the repository: configure with
// -DSTDG_PUMP_INAC_FILE=/path/to/file (data/pump/README.md) to run this test; without it the
// test reports itself as skipped (exit code 77).
//
// The table is fitted at M = 128 (the degree of test_pump_inac; M is an input of the run, ADR
// 0031 §8), the loop of pump_network_cases.hpp is marched to steady state at two back
// pressures, and the measured p0(D) - p0(S) is compared with rho_J g H of the fitted curve at
// the measured flow (the relation of the discrete steady state). The difference between that
// head and the table's own interpolant at the same angle is the fit error there; it is
// reported with the fit error at the table points (ADR 0031 §8: reported, not judged).

#include <cmath>
#include <cstdio>
#include <string>

#include "pump_network_cases.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::pump;
namespace nc = stdg::pump::network_cases;

namespace {
const std::string& inac_file() {
  static const std::string f = STDG_PUMP_INAC_FILE;
  return f;
}
}  // namespace

STDG_TEST(steady_head_against_flow_inac) {
  const HomologousData d = read_homologous_tables(inac_file());
  constexpr std::size_t M = 128;
  const TableFit fh = fit_table(d.head, M), fb = fit_table(d.torque, M);
  std::printf("  INAC table fitted at M = %zu: head max |W_fit - W_table| at the table points %.2e\n", M,
              fh.max_error);
  const std::map<std::string, PumpCurves> curves{{"inac", {fh.curve, fb.curve}}};
  const RatedData r = nc::rated();
  auto w_fit = [&](real c, real s) { return fh.curve.w(c, s); };
  for (const real v0 : {0.8, 1.0}) {
    const real rho = nc::rho_of_T(nc::p_suction, nc::T_res), u = v0 * r.flow / nc::area, r2 = 1 + v0 * v0;
    const real h = r2 * w_fit(1 / std::sqrt(r2), v0 / std::sqrt(r2));
    const real p_back = nc::p_suction + rho * standard_gravity * r.head * h - 0.5 * rho * u * u;
    const auto op = nc::operating_point(curves, "inac", p_back, v0, w_fit);
    STDG_CHECK(op.converged && op.stationary);
    const real defect = op.dp0 - op.rise, bound = op.bound;
    const real rr = std::sqrt(1 + op.v * op.v);
    const real h_table = (1 + op.v * op.v) * d.head.w(1 / rr, op.v / rr);
    const real h_meas = op.dp0 / (op.rho * standard_gravity * r.head);
    std::printf("  v = %.4f: h measured %.6f, fitted curve %.6f (defect %.2e Pa, bound %.2e Pa), table %.6f "
                "(difference %.2e)\n",
                op.v, h_meas, op.rise / (op.rho * standard_gravity * r.head), defect, bound, h_table,
                h_meas - h_table);
    STDG_CHECK(std::abs(defect) <= bound);
  }
}

int main() {
  if (inac_file().empty()) {
    std::printf("STDG_PUMP_INAC_FILE not set: the pump in the network with the user's table is skipped "
                "(data/pump/README.md)\n");
    return 77;
  }
  return stdg::test::run_all();
}
