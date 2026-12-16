#pragma once
// Candidate-agnostic interface of the EOS-surrogate verification suite (WP L2-V, issue #51).
//
// Any surrogate of a single phase of water (candidate (A) s(rho,e), candidate (B) f(rho,T)
// with an inner Newton for T(rho,e), or the IF97 reference itself) is verified through ONE
// state-evaluation entry point, `evaluate(rho, e)`, which returns an `EosPoint`:
//   * the evaluation status (in_table / extended / invalid, lead ruling on #20, B1),
//   * T, p, s, g, c^2 and the first-order Jacobian entries of T(rho,e), p(rho,e), g(rho,e)
//     (the quantities of T3 D3.1 / "Jacobian entries for (A)"),
//   * the jet of the specific entropy s(rho,e), all partials d^i_rho d^j_e s with i+j <= order
//     (order 3 required for the smoothness and third-derivative checks; a candidate that
//     provides fewer orders is verified up to the order it provides and the report says so).
// Candidate (B) obtains the jet of s(rho,e) from f(rho,T) by the chain rule (see jet.hpp,
// which does exactly this for the IF97 Helmholtz state); nothing in the suite depends on how
// the candidate stores its data.
//
// Units: SI (kg/m^3, J/kg, K, Pa, J/(kg K), m/s).
// Reference: T3 chapter (docs/theory/T3-if97-surrogates.md on branch claude/t3-if97-surrogates),
// D3.1, P3.2, P3.3, P3.4, P7.1-P7.3, P9.2, P9.3, D10.1.

#include <array>
#include <concepts>
#include <functional>
#include <string>
#include <vector>

namespace stdg::eos::verify {

/// Evaluation status (lead rulings on #20, B1): the solver may reject a step that is not in_table
/// at convergence; `extended` states are a smooth continuation, `invalid` states carry no values.
enum class Status : unsigned char { in_table, extended, invalid };

[[nodiscard]] constexpr const char* to_string(Status s) {
  switch (s) {
    case Status::in_table: return "in_table";
    case Status::extended: return "extended";
    case Status::invalid: return "invalid";
  }
  return "?";
}

/// d(i, j) = d^{i+j} s / d rho^i d e^j, defined for i + j <= order (<= 3).
struct SJet {
  int order = 0;
  std::array<std::array<double, 4>, 4> a{};
  [[nodiscard]] double operator()(int i, int j) const {
    return a[static_cast<unsigned>(i)][static_cast<unsigned>(j)];
  }
  double& operator()(int i, int j) { return a[static_cast<unsigned>(i)][static_cast<unsigned>(j)]; }
};

struct EosPoint {
  Status status = Status::invalid;
  double rho = 0.0, e = 0.0;
  double T = 0.0, p = 0.0, s = 0.0, g = 0.0, c2 = 0.0;
  double T_rho = 0.0, T_e = 0.0;  ///< (dT/drho)_e, (dT/de)_rho
  double p_rho = 0.0, p_e = 0.0;  ///< (dp/drho)_e, (dp/de)_rho
  double g_rho = 0.0, g_e = 0.0;  ///< (dg/drho)_e, (dg/de)_rho with g = e + p/rho - T s
  SJet sj;                        ///< jet of s(rho,e); sj(0,0) == s
};

/// Errors a surrogate claims for itself on its table domain (the "table header", L2-A). The suite
/// reports measured errors against these; a claim of 0 is not accepted (use the round-off floor).
/// Names follow the T3 tolerance table (section 7).
struct ClaimedErrors {
  std::string source;          ///< where the claim comes from (table header / model name)
  double s_abs = 0.0;          ///< |delta s| [J/(kg K)]
  double T_abs = 0.0;          ///< |delta T| [K]
  double p_rel_rhoc2 = 0.0;    ///< |delta p| / (rho c^2)
  double c2_rel = 0.0;         ///< |delta c^2| / c^2
  double cv_rel = 0.0;         ///< |delta c_v| / c_v
  double g_abs = 0.0;          ///< |delta g| [J/kg] at fixed (p,T)  (= T |delta s|, P7.3)
  double third_rel = 0.0;      ///< relative error of the third-derivative tensor of s
  double consistency_rel = 0.0;///< extra relative slack on algebraic identities (inner-Newton tolerance of (B))
  int jet_order = 3;           ///< highest jet order the surrogate provides
  int extension_order = 2;     ///< continuity order of the extension at the table edge (D10.1)
};

/// Domain contract in the (p,T) plane for one phase, used by the suite to generate independent
/// samples. The surrogate declares what it intends to cover; the suite reports any state inside it
/// that is not in_table as a coverage failure.
struct Domain {
  std::string phase;      ///< "liquid" or "vapour"
  double T_lo = 273.16;   ///< [K]
  double T_hi = 646.0;    ///< [K]
  double p_lo = 0.0;      ///< [Pa]; liquid: p_s(T) is used as lower bound, vapour: this value
  double p_hi = 25.0e6;   ///< [Pa]
  /// Temperature bands in which the surrogate transitions between IF97 equations (e.g. liquid
  /// region 1 -> 3 around 623.15 K). The suite draws extra samples there ("band" category) and
  /// reports the error profile along isobars through the band.
  std::vector<std::array<double, 2>> bands;
  /// True when the set of in-table states is convex in (ln rho, e), as it is for a single Chebyshev
  /// patch. Then a ray leaving the table must run in_table*, extended*, invalid* and never return;
  /// a composite of several equations (IF97 itself) has a non-convex footprint and may re-enter.
  bool convex = true;
};

/// What kind of interface an InterfacePoint lies on. `blend_lateral` is an edge of an overlap zone
/// across the band (the normal points along the band-normal direction, the weight goes 0 -> 1).
enum class InterfaceKind : unsigned char { equation, patch_edge, blend_lateral, blend_transverse };

[[nodiscard]] constexpr const char* to_string(InterfaceKind k) {
  switch (k) {
    case InterfaceKind::equation: return "equation";
    case InterfaceKind::patch_edge: return "patch_edge";
    case InterfaceKind::blend_lateral: return "blend_lateral";
    case InterfaceKind::blend_transverse: return "blend_transverse";
  }
  return "?";
}

/// A point of a patch/blend/equation interface, with the gradient of a level-set function that
/// vanishes on the interface (in (rho,e)); the suite steps along it.
struct InterfacePoint {
  double rho = 0.0, e = 0.0;
  double phi_rho = 0.0, phi_e = 0.0;
  InterfaceKind kind = InterfaceKind::patch_edge;
  std::string label;
};

template <class S>
concept EosSurrogate = requires(const S& s, double rho, double e) {
  { s.name() } -> std::convertible_to<std::string>;
  { s.evaluate(rho, e) } -> std::same_as<EosPoint>;
  { s.claimed() } -> std::same_as<ClaimedErrors>;
  { s.domain() } -> std::same_as<Domain>;
};

/// Result of the inverse e(rho,p) (L1-A EOS concept): status != in_table means "no root on the
/// branch / not usable"; e is then meaningless.
struct InverseResult {
  Status status = Status::invalid;
  double e = 0.0;
};

/// Optional: the surrogate's own inverse e(rho,p) with a continuation guess (e_guess <= 0 or NaN:
/// none). Near 4 degC at low pressure the Gruneisen parameter is <= 0 and p(e) at fixed rho is not
/// monotone: two roots, or none. The suite checks which root is returned.
template <class S>
concept HasInverse = requires(const S& s, double rho, double p, double e) {
  { s.inverse_e(rho, p, e) } -> std::same_as<InverseResult>;
};

/// Optional: patch/blend/equation interfaces on which continuity of the jet is quantified.
template <class S>
concept HasInterfaces = requires(const S& s) {
  { s.interfaces() } -> std::same_as<std::vector<InterfacePoint>>;
};

}  // namespace stdg::eos::verify
