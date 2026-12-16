#pragma once
// Candidate (B) on the table format of the fitting pipeline (L2-A, docs/eos/table-format.md,
// reader include/stdg/eos/table/table.hpp): conversion of a loaded `table::phase` into the
// runtime layout `phase_table` of this evaluator. WP L2-C (issue #54).
//
// Correspondence (format section -> this evaluator):
//   * 2: dens log|lin, shear d|z, u_affine, curves a/w and the interior series (piece (0,0))
//        are taken over unchanged; `carried` is stored as kappa and becomes kappa * R here.
//   * 3: the eight edge and corner pieces and the `curve_ext` series are not copied. They are
//        the order-3 clamped expansions of the interior series and of a, w in Chebyshev form
//        (linear images of the same coefficients, recomputed by the reader); eval_patch
//        evaluates the same polynomials from the derivatives of the interior series at the
//        clamped point. The declared lengths dX, du limit the extension in both.
//   * 4: bands, blend coordinate and weight W are taken over; the value in a band is
//        psi_{i+1} + (1 - W)(psi_i - psi_{i+1}) = psi_i + W (psi_{i+1} - psi_i).
//   * 7: the tolerances of the table are read from the header line `meta tolerances` (the
//        T3 Sect. 7 rows, parse_tolerances below) and the accuracy record of each patch
//        (`errors`) is kept; both serve the callers and the tests.
// The conformance vectors of the file (`check`) are reproduced by eval_table; see
// tests/surrogate_b/test_surrogate_b_table_file.cpp.
//
// This header needs the reader and is therefore separate from surrogate_b.hpp.

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/eos/surrogate_b/table.hpp"
#include "stdg/eos/table/table.hpp"

namespace stdg::eos::surrogate_b {

/// Accuracy record of one patch as stored in the file (format section 7): largest deviations
/// from IF97 over the verification set of the producer.
struct patch_record {
  std::string name;
  int source = 0;  ///< IF97 equation the patch was fitted to (1, 2, 3)
  tolerances measured;
};

struct converted_phase {
  phase_table table;
  std::vector<patch_record> records;  ///< one per patch, in chain order
};

/// The T3 Sect. 7 rows of the header line `meta tolerances`, e.g.
///   "T3 section 7: |dT| <= 1 mK; |dp| <= 1e-6 rho c2; |dc2|/c2 <= 1e-4; |dcv|/cv <= 1e-4; ..."
/// Rows are separated by ';'; the four rows used here must be present, |dT| in K or mK and
/// |dp| relative to rho c2. Other rows (|dg|, the grad-c2 row) are not used by the
/// evaluator. Throws contract_violation if a row is missing or malformed.
[[nodiscard]] inline tolerances parse_tolerances(std::string_view text) {
  tolerances tol;
  bool have_T = false, have_p = false, have_c2 = false, have_cv = false;
  const auto trim = [](std::string_view v) {
    while (!v.empty() && v.front() == ' ') v.remove_prefix(1);
    while (!v.empty() && v.back() == ' ') v.remove_suffix(1);
    return v;
  };
  // Number after `key` at the start of `row`; `rest` receives the text after the number.
  const auto number = [](std::string_view row, std::string_view key, real& x, std::string_view& rest) {
    if (row.substr(0, key.size()) != key) return false;
    const std::string tail(row.substr(key.size()));
    char* end = nullptr;
    x = std::strtod(tail.c_str(), &end);
    expects(end != tail.c_str() && std::isfinite(x) && x > 0, "surrogate_b: malformed tolerance row");
    rest = row.substr(key.size() + static_cast<std::size_t>(end - tail.c_str()));
    while (!rest.empty() && rest.front() == ' ') rest.remove_prefix(1);
    return true;
  };
  const std::size_t colon = text.find(':');
  std::string_view rows = colon == std::string_view::npos ? text : text.substr(colon + 1);
  while (!rows.empty()) {
    const std::size_t semi = rows.find(';');
    const std::string_view row = trim(rows.substr(0, semi));
    rows = semi == std::string_view::npos ? std::string_view{} : rows.substr(semi + 1);
    real x = 0;
    std::string_view rest;
    if (number(row, "|dT| <=", x, rest)) {
      expects(rest == "K" || rest == "mK", "surrogate_b: |dT| tolerance unit");
      tol.T_abs = rest == "mK" ? x * real{1e-3} : x;
      have_T = true;
    } else if (number(row, "|dp| <=", x, rest)) {
      expects(rest == "rho c2", "surrogate_b: |dp| tolerance must be relative to rho c2");
      tol.p_rel_rc2 = x;
      have_p = true;
    } else if (number(row, "|dc2|/c2 <=", x, rest)) {
      expects(rest.empty(), "surrogate_b: malformed |dc2|/c2 tolerance");
      tol.c2_rel = x;
      have_c2 = true;
    } else if (number(row, "|dcv|/cv <=", x, rest)) {
      expects(rest.empty(), "surrogate_b: malformed |dcv|/cv tolerance");
      tol.cv_rel = x;
      have_cv = true;
    }
  }
  expects(have_T && have_p && have_c2 && have_cv, "surrogate_b: meta tolerances lacks a T3 Sect. 7 row");
  return tol;
}

/// Runtime patch of a stored patch. R is the gas constant of the table.
[[nodiscard]] inline patch from_table(const table::patch& src, real R) {
  patch P;
  P.dens = src.dens == table::dens_coord::log_rho ? density_coordinate::log_rho : density_coordinate::lin_rho;
  P.shear = src.shear == table::shear_kind::density ? shear_axis::in_density : shear_axis::in_temperature;
  P.u0 = src.u0;
  P.hu = src.hu;
  P.a = src.a;
  P.w = src.w;
  P.carried = src.carried * R;
  const table::series2& c = src.at(0, 0);
  P.nx = c.n1 + 1;
  P.ny = c.n2 + 1;
  P.c = c.g;
  P.dmax_x = src.dX;
  P.dmax_u = src.du;
  return P;
}

/// Runtime phase table of phase `ph` of a candidate (B) table. Throws contract_violation if
/// the table is not a candidate (B) table of extension order 3 or exceeds the kernel sizes.
[[nodiscard]] inline converted_phase from_table(const table::table& t, const table::phase& ph) {
  expects(t.cand == table::candidate::B, "surrogate_b: not a candidate (B) table");
  expects(t.r == 3, "surrogate_b: the evaluator implements extension order 3");
  converted_phase out;
  phase_table& q = out.table;
  expects(t.weight.size() == q.weight.size(), "surrogate_b: blend weight size");
  for (std::size_t k = 0; k < q.weight.size(); ++k) q.weight[k] = t.weight[k];
  q.blend = ph.coord == table::blend_coord::z ? blend_coordinate::temperature : blend_coordinate::log_rho;
  for (const auto& b : ph.bands) q.bands.push_back({b.first, b.second});
  for (const table::patch& src : ph.patches) {
    q.patches.push_back(from_table(src, t.R));
    patch_record rec;
    rec.name = src.name;
    rec.source = src.source;
    const auto get = [&](const char* key) {
      const auto it = src.errors.find(key);
      expects(it != src.errors.end(), "surrogate_b: patch without accuracy record");
      return it->second;
    };
    rec.measured = {get("T"), get("p_rel"), get("c2_rel"), get("cv_rel")};
    out.records.push_back(rec);
  }
  // T3 Sect. 7 (decision D-1): the rows the file states in `meta tolerances`.
  const auto it = t.meta.find("tolerances");
  expects(it != t.meta.end(), "surrogate_b: table without meta tolerances");
  q.tol = parse_tolerances(it->second);
  validate(q);
  return out;
}

/// Convenience: phase by name ("liquid", "vapour").
[[nodiscard]] inline converted_phase from_table(const table::table& t, std::string_view phase_name) {
  const table::phase* ph = t.find(phase_name);
  expects(ph != nullptr, "surrogate_b: phase not in table");
  return from_table(t, *ph);
}

}  // namespace stdg::eos::surrogate_b
