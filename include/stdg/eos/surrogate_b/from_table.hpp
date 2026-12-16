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
//   * 7: the tolerances of the table (T3 Sect. 7 rows named by `meta tolerances`) and the
//        accuracy record of each patch (`errors`) are kept for the callers and the tests.
// The conformance vectors of the file (`check`) are reproduced by eval_table; see
// tests/surrogate_b/test_surrogate_b_table_file.cpp.
//
// This header needs the reader and is therefore separate from surrogate_b.hpp.

#include <cstddef>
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
  // T3 Sect. 7 (decision D-1), the rows the file names in `meta tolerances`.
  q.tol = {1e-3, 1e-6, 1e-4, 1e-4};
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
