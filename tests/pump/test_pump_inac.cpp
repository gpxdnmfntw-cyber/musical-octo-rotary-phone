// Characterization of the INAC 2015 homologous set (Veloso & de Mattos), read from a
// user-supplied file (WP-PUMP; D30, D31, ADR 0031 section 1). The file is not in the
// repository; data/pump/README.md says how to transcribe it and gives the SHA-256 of the
// normalized file. Configure with -DSTDG_PUMP_INAC_FILE=/path/to/file to run this test;
// without it the test reports itself as skipped (exit code 77, SKIP_RETURN_CODE).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

#include "pump_cases.hpp"
#include "stdg/pump/homologous.hpp"
#include "stdg/pump/input_report.hpp"
#include "stdg/pump/pump.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::pump;
namespace tc = stdg::pump::test_cases;
constexpr real eps = std::numeric_limits<real>::epsilon();

namespace {
const std::string& inac_file() {
  static const std::string f = STDG_PUMP_INAC_FILE;
  return f;
}
}  // namespace

STDG_TEST(inac_table_reads_and_octant_boundaries_agree) {
  const auto d = read_homologous_tables(inac_file());
  STDG_CHECK(d.head.points().size() == 88);
  STDG_CHECK(d.torque.points().size() == 88);
  std::printf("  boundary mismatch head %.1e, torque %.1e\n", d.head.boundary_mismatch(),
              d.torque.boundary_mismatch());
  // The source carries identical values at the shared octant boundaries.
  STDG_CHECK(d.head.boundary_mismatch() == 0.0);
  STDG_CHECK(d.torque.boundary_mismatch() == 0.0);
  STDG_CHECK(d.head.w(std::sqrt(0.5), std::sqrt(0.5)) == 0.5);
  STDG_CHECK(d.torque.w(std::sqrt(0.5), std::sqrt(0.5)) == 0.5);
}

STDG_TEST(inac_fit_error_and_order) {
  const auto d = read_homologous_tables(inac_file());
  std::printf("  M     head max/rms        torque max/rms\n");
  real eh16 = 0, eb16 = 0, eh256 = 0, eb256 = 0;
  for (std::size_t M : {16ul, 32ul, 64ul, 128ul, 256ul}) {
    const auto fh = fit_table(d.head, M), fb = fit_table(d.torque, M);
    std::printf("  %-4zu  %.3e %.3e   %.3e %.3e\n", M, fh.max_error, fh.rms_error, fb.max_error,
                fb.rms_error);
    if (M == 16) { eh16 = fh.max_error; eb16 = fb.max_error; }
    if (M == 256) { eh256 = fh.max_error; eb256 = fb.max_error; }
  }
  const real oh = std::log(eh16 / eh256) / std::log(16.0), ob = std::log(eb16 / eb256) / std::log(16.0);
  std::printf("  observed order M=16..256: head %.2f, torque %.2f\n", oh, ob);
  STDG_CHECK(oh >= 1.0);
  STDG_CHECK(ob >= 1.0);
}

STDG_TEST(inac_input_report_and_admissibility_range) {
  const auto d = read_homologous_tables(inac_file());
  // DCD operating point: 91.7 % flow at rated speed (ADR 0031 E3).
  const InputReport rep = input_report(d, 128, tc::rated(), 1.0, 0.917);
  std::printf("%s", rep.format().c_str());
  for (const auto& f : rep.fits) {
    STDG_CHECK(std::abs(f.head_rated_residual) <= static_cast<real>(f.M) * eps);
    STDG_CHECK(std::abs(f.torque_rated_residual) <= static_cast<real>(f.M) * eps);
  }
  STDG_CHECK(rep.fits[0].head_slope < 0);  // head falls with flow (ADR 0023 section 3)
  // Admissible range in eta_R (reported in data/pump/README.md and ADR 0031 E5).
  PumpModel m = tc::model();
  m.head_curve = fit_table(d.head, 128).curve;
  m.torque_curve = fit_table(d.torque, 128).curve;
  real lo = 2, hi = 0;
  for (int k = 40; k <= 110; ++k) {
    const real eta = k / 100.0;
    m.rated.torque = m.rated.density * m.gravity * m.rated.head * m.rated.flow / (eta * m.rated.speed);
    if (m.admissibility().admissible()) {
      lo = std::min(lo, eta);
      hi = std::max(hi, eta);
    }
  }
  std::printf("  admissible for eta_R in [%.2f, %.2f] (step 0.01, M = 128)\n", lo, hi);
  STDG_CHECK(lo <= 0.8 && hi >= 0.8);
  STDG_CHECK(hi < 1.0);
}

int main() {
  if (inac_file().empty()) {
    std::printf("STDG_PUMP_INAC_FILE not set: INAC 2015 characterization skipped "
                "(data/pump/README.md)\n");
    return 77;
  }
  return stdg::test::run_all();
}
