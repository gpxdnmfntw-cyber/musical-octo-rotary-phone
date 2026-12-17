// Input report of a homologous data set (WP-PUMP; ADR 0031 sections 2, 8 and 9).

#include "stdg/pump/input_report.hpp"

#include <cmath>
#include <cstdio>

namespace stdg::pump {

namespace {

FitDiagnostics diagnostics(const HomologousData& data, std::size_t M, real a_op, real v_op) {
  const TableFit fh = fit_table(data.head, M);
  const TableFit fb = fit_table(data.torque, M);
  FitDiagnostics d;
  d.M = M;
  const real r = std::sqrt(0.5);  // (c, s) of theta = pi/4
  d.head_rated_residual = fh.curve.w(r, r) - 0.5;
  d.torque_rated_residual = fb.curve.w(r, r) - 0.5;
  d.head_max_error = fh.max_error;
  d.torque_max_error = fb.max_error;
  using D = dual<1>;
  const D a(a_op), v = D::variable(v_op, 0);
  const D h = PumpModel::suter(fh.curve, a, v);
  const D b = PumpModel::suter(fb.curve, a, v);
  d.head_ratio = h.v;
  d.head_slope = h.d[0];
  d.torque_ratio = b.v;
  d.torque_slope = b.d[0];
  return d;
}

}  // namespace

InputReport input_report(const HomologousData& data, std::size_t M, const RatedData& rated,
                         real a_op, real v_op, real gravity) {
  expects(M >= 4 && M % 4 == 0, "input_report: M must be a positive multiple of 4");
  InputReport rep;
  rep.provenance = data.head.provenance;
  rep.a = a_op;
  rep.v = v_op;
  rep.efficiency = rated.efficiency(gravity);
  rep.fits[0] = diagnostics(data, M, a_op, v_op);
  rep.fits[1] = diagnostics(data, 2 * M, a_op, v_op);
  PumpModel pm;
  pm.rated = rated;
  pm.gravity = gravity;
  pm.head_curve = fit_table(data.head, M).curve;
  pm.torque_curve = fit_table(data.torque, M).curve;
  rep.admissibility = pm.admissibility();
  return rep;
}

std::string InputReport::format() const {
  std::string s;
  char buf[256];
  s += "homologous data:" + provenance + "\n";
  for (const FitDiagnostics& f : fits) {
    std::snprintf(buf, sizeof buf,
                  "  M = %zu: W_H(pi/4) - 1/2 = %.2e, W_B(pi/4) - 1/2 = %.2e; "
                  "max table deviation head %.3e, torque %.3e\n",
                  f.M, f.head_rated_residual, f.torque_rated_residual, f.head_max_error,
                  f.torque_max_error);
    s += buf;
    std::snprintf(buf, sizeof buf,
                  "  M = %zu: at a = %.4f, v = %.4f: h = %.6f, dh/dv = %.6f; beta = %.6f, "
                  "dbeta/dv = %.6f\n",
                  f.M, a, v, f.head_ratio, f.head_slope, f.torque_ratio, f.torque_slope);
    s += buf;
  }
  std::snprintf(buf, sizeof buf,
                "  admissibility (T6 Prop. 8.2(b)) at M = %zu, eta_R = %.4f: "
                "min(W_B cos - eta_R W_H sin) = %.4e at theta = %.4f (%s)\n",
                fits[0].M, efficiency, admissibility.min_value, admissibility.theta_min,
                admissibility.admissible() ? "admissible" : "NOT admissible; reported only");
  s += buf;
  return s;
}

}  // namespace stdg::pump
