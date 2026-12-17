// Header-only D17 scaling helper (stdg/solver/scaling.hpp; PLAN.md D17, ADR 0017).
// Identities only: the formulas are checked entry by entry against their definition.

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "stdg/solver/scaling.hpp"
#include "test_util.hpp"

using stdg::index_t;
using stdg::real;
namespace sv = stdg::solver;

STDG_TEST(rounding_bound_and_floor) {
  const real u = std::numeric_limits<real>::epsilon() / 2;
  STDG_CHECK(sv::unit_roundoff == u);
  STDG_CHECK(sv::rounding_bound(64) == 64 * u / (1 - 64 * u));
  STDG_CHECK(sv::kinsol_default_fnormtol() == std::cbrt(std::numeric_limits<real>::epsilon()));
  // floor = 100 gamma_n T / u^(1/3)
  const real T = 3.0e7;
  const real f = sv::d17_floor(T, 64);
  STDG_CHECK(std::abs(f - 100 * sv::rounding_bound(64) * T / sv::kinsol_default_fnormtol()) <=
             4 * u * f);
  // A residual at the round-off level gamma_n T passes KINSOL's initial-guess test
  // (|F| f_scale <= 0.01 fnormtol) exactly at the floor.
  STDG_CHECK(sv::rounding_bound(64) * T / f <= sv::kinsol_initial_guess_factor *
                                                    sv::kinsol_default_fnormtol() * (1 + 4 * u));
}

STDG_TEST(group_max_and_scales) {
  const std::vector<real> r = {1.0, -5.0, 2.0, -3.0, 0.5, 0.0};
  const std::vector<index_t> g = {0, 1, 2, 0, 1, 2};
  std::vector<real> B(6);
  sv::residual_group_max(r, g, B);
  STDG_CHECK((B == std::vector<real>{3.0, 5.0, 2.0, 3.0, 5.0, 2.0}));

  const std::vector<real> U = {700.0, 7e5, 0.0, 700.0, 7e5, 7e8};
  const std::vector<real> T = {1e3, 0.0, 1e12, 1e3, 1e6, 0.0};
  const std::vector<real> Bz = {0.0, 0.0, 1.0, 1e-3, 1e10, 0.0};
  std::vector<real> us(6), fs(6), m(6);
  sv::d17_scales(U, T, Bz, 64, us, fs, m);
  for (std::size_t i = 0; i < 6; ++i) {
    const real Ui = U[i] > 0 ? U[i] : 1.0;
    STDG_CHECK(us[i] == 1 / Ui);
    const real S = std::max(Bz[i], sv::d17_floor(T[i], 64));
    STDG_CHECK(fs[i] == (S > 0 ? 1 / S : 1.0));
    STDG_CHECK(m[i] == (T[i] > 0 ? T[i] / Ui : us[i] / fs[i]));
  }
  // Row 4: B dominates (transient); row 0: floor (B = 0); row 5: T = B = 0 -> scale 1.
  STDG_CHECK(fs[4] == 1e-10);
  STDG_CHECK(fs[0] == 1 / sv::d17_floor(1e3, 64));
  STDG_CHECK(fs[5] == 1.0);
}

// ADR 0054: S_i = T_i max(B_f/T_f, 100 gamma_n/u^(1/3)) with B_f, T_f maxima over the field.
STDG_TEST(field_predictor_scale_is_term_size_times_field_factor) {
  // Field 0: a jump row (|F| = 1, T = 10) and quiet rows (F ~ 0, T = 10 and 1e3);
  // field 1: rows at round-off; a row with T = 0 enters neither maximum.
  const std::vector<real> r = {1.0, 1e-30, -2e-30, 3e-14, 0.0, 5.0};
  const std::vector<real> T = {10.0, 10.0, 1e3, 1.0, 2.0, 0.0};
  const std::vector<index_t> g = {0, 0, 0, 1, 1, 0};
  std::vector<real> Bp(6);
  sv::field_predictor_scale(r, T, g, Bp);
  const real b0 = 1.0 / 1e3, b1 = 3e-14 / 2.0;  // B_f / T_f: ratio of the maxima
  STDG_CHECK(Bp[0] == 10.0 * b0 && Bp[1] == 10.0 * b0 && Bp[2] == 1e3 * b0);
  STDG_CHECK(Bp[3] == 1.0 * b1 && Bp[4] == 2.0 * b1);
  STDG_CHECK(Bp[5] == 0.0);
  const std::vector<real> U(6, 1.0);
  std::vector<real> us(6), fs(6), m(6);
  sv::d17_scales(U, T, Bp, 64, us, fs, m);
  const real fl = 100 * sv::rounding_bound(64) / sv::kinsol_default_fnormtol();
  for (std::size_t i = 0; i < 6; ++i) {
    const real s = T[i] * std::max(g[i] == 0 ? b0 : b1, fl);
    if (T[i] > 0) STDG_CHECK(std::abs(1 / fs[i] - s) <= 4 * sv::unit_roundoff * s);
  }
  STDG_CHECK(fs[5] == 1.0);  // no terms: scale 1
  // No row weighted by more than its terms: f_scale_i T_i is one value per field.
  STDG_CHECK(std::abs(fs[0] * T[0] - fs[2] * T[2]) <= 4 * sv::unit_roundoff * fs[0] * T[0]);
  // Field 1 is at the round-off floor: |F_i| <= gamma_n T_i passes the initial-guess test.
  STDG_CHECK(fs[3] == 1 / sv::d17_floor(T[3], 64));
  STDG_CHECK(sv::rounding_bound(64) * T[3] * fs[3] <=
             sv::kinsol_initial_guess_factor * sv::kinsol_default_fnormtol() * (1 + 4 * sv::unit_roundoff));
}

int main() { return stdg::test::run_all(); }
