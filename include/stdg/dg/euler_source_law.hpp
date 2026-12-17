#pragma once
// Quasi-1D Euler pipe law with pointwise sources (P1, issue #166; ADR 0068 §2, ADR 0069 §7).
//
// Same flux, fluctuations, non-conservative product, admissibility and D17 magnitudes as
// dg::EulerLaw (forwarded), plus a pointwise source per unit length
//
//   S(q, a; theta) = ( 0,  F_w + F_K,  q' + q'_w ),
//
//   F_w   wall friction of WP-FRIC (euler::wall_friction, D33): -A mu u phi(Re) / (2 D_h^2),
//   F_K   distributed form loss -(kappa/2) q1 |u|, kappa = K s(s) (A/A_ref)^2 the loss density
//         referred to the local area (euler::form_loss with A_ref = A; D33: every K with the
//         area of its dynamic head, folded into kappa when the fields are built),
//   q'    a prescribed linear heat rate [W/m] (ADR 0069 §1: the core power with its shape),
//   q'_w  the wall-heat slot: one scalar-templated function of the local state, the slot's own
//         stationary fields and its parameters (ADR 0068 §2.2, ADR 0069 §3 and §7). No source
//         reads a wall unknown; the coupled hook of ADR 0032 §11 is WP-HSI.
//
// The slab evaluates S at the nodes of its padded space-time grid and adds -(ds/2) Pi_N I_M S
// to the volume term (system_slab.hpp, T1 C5), so the source enters the space-time DG exactly
// as the flux does; the time operator and the node rows are unchanged. The wall does no work:
// friction and form loss have no energy component (T2 §2.1).
//
// Stationary fields a (degree-N Chebyshev data per element, D15):
//   a[0] A, a[1] phi = -g.x  (as dg::EulerLaw; the fluctuations use only these two)
//   a[2] D_h [m]   a[3] roughness eps [m]   a[4] kappa [1/m]   a[5] q' [W/m]
//   a[6 ..]        the wall slot's fields (W::n_fields)
//
// Parameters (class C, D28; T8 §8): read from external storage `theta` (as steady::SlabSteady
// expects). `parameters.loss = k` multiplies kappa by theta_k (a calibrated distributed K, ADR
// 0071 B4), `parameters.heat = k` multiplies q' by theta_k, `parameters.wall[j] = k` makes the
// slot's parameter j equal to theta_k (otherwise `parameters.wall_value[j]`). Every term is
// linear in its multiplier; the slot may be nonlinear in its parameters. Exact columns:
// source_parameter_derivative (and SourceTermLaw, the law whose only term is dS/dtheta_k, for
// steady::slab_parameter_column and EulerNetwork::parameter_derivative).
//
// One code path (D2): source_t<X> is written once for X = real (values), euler::dual<n>
// (source_jacobian: seeds on q; parameter derivative: seed on theta_k) and std::complex<real>
// (complex-step verification in the tests).
//
// Real time (ADR 0052, ADR 0053 §2): every term is an explicit function with a fixed operation
// count, except the Colebrook root inside euler::friction_phi, which is a counted loop (at most
// 200 monotone Newton steps, WP-FRIC; it stops when an iterate no longer increases, in 3 to 6
// steps in the measured range, docs/friction.md). The declared operation count of a residual
// entry (D17) is the Euler count plus source_operation_count.
//
// Status (D19): a state for which the friction kernel reports `invalid` (e.g. an invalid
// viscosity, or roughness >= 3.71 D_h) throws InadmissibleState from the source, the status
// channel of the slab (SlabSystem / NetworkStepper map it to CallbackStatus::inadmissible).

#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <type_traits>

#include "stdg/core.hpp"
#include "stdg/dg/euler_law.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/dg/system_law.hpp"
#include "stdg/euler/dual.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/euler/friction.hpp"

namespace stdg::dg {

/// Local pipe geometry passed to the wall-heat slot.
struct PipePoint {
  real area = 0;                ///< A [m^2]
  real hydraulic_diameter = 0;  ///< D_h [m]
};

/// The wall-heat slot (ADR 0068 §2.2): q'_w [W/m] into the fluid as one scalar-templated
/// function of the law's EOS, the pipe state q = (A rho, A rho u, A rho E), the local geometry,
/// the slot's stationary fields f and its parameters theta. The EOS is the law's own
/// (`EulerLaw::eos`), so that one instance serves the pipe and its slot (review of #178, open
/// point for #153 B2). The slot must accept X = real, euler::dual<3> (the Jacobian dS/dq),
/// euler::dual<1> (the parameter derivative dS/dtheta_k) and std::complex<real> (complex-step
/// verification): the law differentiates it with all of them. `operation_count` is its D17
/// count.
template <class W, class E>
concept WallHeat = requires {
  { W::n_fields } -> std::convertible_to<std::size_t>;
  { W::n_params } -> std::convertible_to<std::size_t>;
  { W::operation_count } -> std::convertible_to<long>;
} && requires(const W& w, const E& eos, const std::array<real, 3>& q, const PipePoint& g,
              const svec<W::n_fields>& f, const std::array<real, W::n_params>& th,
              const std::array<euler::dual<3>, 3>& qd3, const std::array<euler::dual<3>, W::n_params>& thd3,
              const std::array<euler::dual<1>, 3>& qd1, const std::array<euler::dual<1>, W::n_params>& thd1,
              const std::array<std::complex<real>, 3>& qc, const std::array<std::complex<real>, W::n_params>& thc) {
  { w.heat(eos, q, g, f, th) } -> std::same_as<real>;
  { w.heat(eos, qd3, g, f, thd3) } -> std::same_as<euler::dual<3>>;
  { w.heat(eos, qd1, g, f, thd1) } -> std::same_as<euler::dual<1>>;
  { w.heat(eos, qc, g, f, thc) } -> std::same_as<std::complex<real>>;
};

/// The empty slot.
struct NoWallHeat {
  static constexpr std::size_t n_fields = 0;
  static constexpr std::size_t n_params = 0;
  static constexpr long operation_count = 0;
  template <class E, class X>
  [[nodiscard]] X heat(const E& /*eos*/, const std::array<X, 3>& /*q*/, const PipePoint& /*g*/,
                       const svec<0>& /*f*/, const std::array<X, 0>& /*th*/) const {
    return X(0.0);
  }
};
static_assert(WallHeat<NoWallHeat, euler::stiffened_gas>);

/// Field indices of EulerSourceLaw (the slot's fields follow at `wall_fields`).
enum SourceField : std::size_t {
  area_field = 0,
  potential_field = 1,
  hydraulic_diameter_field = 2,
  roughness_field = 3,
  loss_density_field = 4,
  heat_rate_field = 5,
  wall_fields = 6,
};

template <euler::Eos E, euler::Viscosity V = euler::constant_viscosity, WallHeat<E> W = NoWallHeat>
struct EulerSourceLaw {
  static constexpr std::size_t m = 3;
  static constexpr std::size_t n_wall_fields = W::n_fields;
  static constexpr std::size_t n_wall_params = W::n_params;
  static constexpr std::size_t n_aux = wall_fields + n_wall_fields;
  static constexpr bool ncp_uses_dq = false;
  static constexpr bool has_source = true;
  using eos_type = E;
  using wall_type = W;

  /// Parameter map: -1 = not a parameter (multiplier 1; slot: wall_value[j]).
  struct Parameters {
    int loss = -1;
    int heat = -1;
    std::array<int, n_wall_params> wall = [] {
      std::array<int, n_wall_params> w{};
      for (auto& x : w) x = -1;
      return w;
    }();
    std::array<real, n_wall_params> wall_value{};
  };

  EulerLaw<E> base{};
  V viscosity{};
  W wall{};
  euler::friction_options friction{};
  bool wall_friction = true;  ///< false: no wall friction (inviscid pipe with losses or heat only)
  Parameters parameters{};
  const real* theta = nullptr;  ///< class C parameters (external storage; may be null if none is used)

  /// Declared operation count of the source at one node (D17): friction with the Churchill
  /// interpolation and the Colebrook root at its own round-off (about 60), form loss (6), heat
  /// (2), the slot's count.
  static constexpr long source_operation_count = 68 + W::operation_count;
  static constexpr long pointwise_operation_count = euler::pointwise_operation_count + source_operation_count;

  [[nodiscard]] static svec<2> geo(const svec<n_aux>& a) noexcept { return {a[area_field], a[potential_field]}; }

  [[nodiscard]] svec<3> flux(const svec<3>& q, const svec<n_aux>& a) const { return base.flux(q, geo(a)); }
  [[nodiscard]] smat<3> flux_jacobian(const svec<3>& q, const svec<n_aux>& a) const {
    return base.flux_jacobian(q, geo(a));
  }
  [[nodiscard]] svec<3> nonconservative(const svec<3>& q, const svec<3>& dq, const svec<n_aux>& a,
                                        const svec<n_aux>& da) const {
    return base.nonconservative(q, dq, geo(a), geo(da));
  }
  [[nodiscard]] NcpJacobian<3> nonconservative_jacobian(const svec<3>& q, const svec<3>& dq, const svec<n_aux>& a,
                                                        const svec<n_aux>& da) const {
    return base.nonconservative_jacobian(q, dq, geo(a), geo(da));
  }
  [[nodiscard]] FluctuationPair<3> fluctuations(const svec<3>& ql, const svec<3>& qr, const svec<n_aux>& al,
                                                const svec<n_aux>& ar) const {
    return base.fluctuations(ql, qr, geo(al), geo(ar));
  }
  [[nodiscard]] FluctuationJacobian<3> fluctuation_jacobian(const svec<3>& ql, const svec<3>& qr,
                                                            const svec<n_aux>& al, const svec<n_aux>& ar) const {
    return base.fluctuation_jacobian(ql, qr, geo(al), geo(ar));
  }
  [[nodiscard]] real max_speed(const svec<3>& q, const svec<n_aux>& a) const { return base.max_speed(q, geo(a)); }
  [[nodiscard]] eos_status status(const svec<3>& q, const svec<n_aux>& a) const { return base.status(q, geo(a)); }
  /// status != invalid (ADR 0062 decision 2).
  [[nodiscard]] bool admissible(const svec<3>& q, const svec<n_aux>& a) const {
    return status(q, a) != eos_status::invalid;
  }
  /// D17: A rho (1, c, c^2), unchanged by the sources (ADR 0017).
  [[nodiscard]] svec<3> magnitude(const svec<3>& q, const svec<n_aux>& a) const { return base.magnitude(q, geo(a)); }

  /// Value of parameter k (precondition: theta set).
  [[nodiscard]] real theta_value(int k) const {
    expects(theta != nullptr, "EulerSourceLaw: a source refers to a parameter, but theta is not set");
    return theta[k];
  }

  /// S(q, a; theta) for any scalar X. `seed` >= 0: the parameter with that index carries the
  /// derivative seed (X = dual<n>: derivative 1 in slot 0; X = complex: imaginary part `step`,
  /// a complex step): S then has dS/dtheta_k (times `step`) as its derivative part. q is of type
  /// X (constants when only theta is seeded).
  template <class X>
  [[nodiscard]] std::array<X, 3> source_t(const std::array<X, 3>& q, const svec<n_aux>& a, int seed = -1,
                                          real step = 1.0) const {
    auto param = [&](int k, real fixed) -> X {
      if (k < 0) return X(fixed);
      X t(theta_value(k));
      if (k == seed) {
        if constexpr (std::is_same_v<X, std::complex<real>>) {
          t = X(theta_value(k), step);
        } else if constexpr (euler::is_dual_v<X>) {
          t.d[0] = 1;
        }
      }
      return t;
    };
    const real A = a[area_field];
    std::array<X, 3> S{X(0.0), X(0.0), X(0.0)};
    if (wall_friction) {
      const auto r = euler::wall_friction(viscosity, q, A, euler::wall{a[hydraulic_diameter_field], a[roughness_field]},
                                          friction);
      if (r.status == euler::eos_status::invalid)
        throw InadmissibleState("EulerSourceLaw: invalid state for the wall-friction kernel");
      S[1] = S[1] + r.force;
    }
    if (a[loss_density_field] != 0 || parameters.loss >= 0) {
      const X kappa = param(parameters.loss, 1.0) * a[loss_density_field];
      S[1] = S[1] + euler::form_loss(q, kappa, A, A);
    }
    S[2] = S[2] + param(parameters.heat, 1.0) * a[heat_rate_field];
    if constexpr (n_wall_params > 0 || n_wall_fields > 0) {
      svec<n_wall_fields> f{};
      for (std::size_t i = 0; i < n_wall_fields; ++i) f[i] = a[wall_fields + i];
      std::array<X, n_wall_params> th{};
      for (std::size_t j = 0; j < n_wall_params; ++j) th[j] = param(parameters.wall[j], parameters.wall_value[j]);
      S[2] = S[2] + wall.heat(base.eos, q, PipePoint{A, a[hydraulic_diameter_field]}, f, th);
    }
    return S;
  }

  [[nodiscard]] svec<3> source(const svec<3>& q, const svec<n_aux>& a) const { return source_t<real>(q, a); }

  /// Exact dS/dq (dual numbers through the same code).
  [[nodiscard]] smat<3> source_jacobian(const svec<3>& q, const svec<n_aux>& a) const {
    using D = euler::dual<3>;
    const std::array<D, 3> qd{D::variable(q[0], 0), D::variable(q[1], 1), D::variable(q[2], 2)};
    const auto S = source_t<D>(qd, a);
    smat<3> J{};
    for (std::size_t r = 0; r < 3; ++r)
      for (std::size_t c = 0; c < 3; ++c) J[r][c] = S[r].d[c];
    return J;
  }

  /// Whether parameter k enters this law.
  [[nodiscard]] bool uses_parameter(int k) const noexcept {
    if (k < 0) return false;
    if (parameters.loss == k || parameters.heat == k) return true;
    for (const int j : parameters.wall)
      if (j == k) return true;
    return false;
  }

  /// Exact dS/dtheta_k (zero if parameter k does not enter this law).
  [[nodiscard]] svec<3> source_parameter_derivative(const svec<3>& q, const svec<n_aux>& a, int k) const {
    if (!uses_parameter(k)) return {};
    using D = euler::dual<1>;
    const std::array<D, 3> qd{D(q[0]), D(q[1]), D(q[2])};
    const auto S = source_t<D>(qd, a, k);
    return {S[0].d[0], S[1].d[0], S[2].d[0]};
  }
};

/// The law whose only term is the source of `Law` (selection < 0) or its derivative dS/dtheta_k
/// (selection k >= 0); flux, fluctuations and non-conservative product are zero. The volume term
/// of its slab is -(ds/2) Pi_N I_M of that term: EulerNetwork uses it for the integrated sources
/// (source_totals) and for the transient parameter columns (parameter_derivative); the T_0 rows
/// of its slab residual are the steady parameter column (steady::slab_parameter_column). The
/// selection is `parameter`, or *select when `select` is set (one slab serves every column).
/// Only the residual is defined: source_jacobian is not provided and throws.
template <class Law>
struct SourceTermLaw {
  static constexpr std::size_t m = Law::m;
  static constexpr std::size_t n_aux = Law::n_aux;
  static constexpr bool ncp_uses_dq = false;
  static constexpr bool has_source = true;
  Law law{};
  int parameter = -1;
  const int* select = nullptr;

  [[nodiscard]] int selection() const noexcept { return select != nullptr ? *select : parameter; }
  [[nodiscard]] svec<m> flux(const svec<m>&, const svec<n_aux>&) const { return {}; }
  [[nodiscard]] smat<m> flux_jacobian(const svec<m>&, const svec<n_aux>&) const { return {}; }
  [[nodiscard]] svec<m> nonconservative(const svec<m>&, const svec<m>&, const svec<n_aux>&, const svec<n_aux>&) const {
    return {};
  }
  [[nodiscard]] NcpJacobian<m> nonconservative_jacobian(const svec<m>&, const svec<m>&, const svec<n_aux>&,
                                                        const svec<n_aux>&) const {
    return {};
  }
  [[nodiscard]] FluctuationPair<m> fluctuations(const svec<m>&, const svec<m>&, const svec<n_aux>&,
                                                const svec<n_aux>&) const {
    return {};
  }
  [[nodiscard]] FluctuationJacobian<m> fluctuation_jacobian(const svec<m>&, const svec<m>&, const svec<n_aux>&,
                                                            const svec<n_aux>&) const {
    return {};
  }
  [[nodiscard]] real max_speed(const svec<m>&, const svec<n_aux>&) const { return 0; }
  [[nodiscard]] eos_status status(const svec<m>& q, const svec<n_aux>& a) const { return law.status(q, a); }
  /// status != invalid (ADR 0062 decision 2).
  [[nodiscard]] bool admissible(const svec<m>& q, const svec<n_aux>& a) const {
    return status(q, a) != eos_status::invalid;
  }
  [[nodiscard]] svec<m> magnitude(const svec<m>& q, const svec<n_aux>& a) const { return law.magnitude(q, a); }
  [[nodiscard]] svec<m> source(const svec<m>& q, const svec<n_aux>& a) const {
    const int k = selection();
    if constexpr (!Law::has_source) {
      (void)q, (void)a, (void)k;
      return {};
    } else if (k < 0) {
      return law.source(q, a);
    }
    if constexpr (requires(const Law& l) { l.source_parameter_derivative(q, a, 0); }) {
      return law.source_parameter_derivative(q, a, k);
    } else {
      return {};
    }
  }
  [[nodiscard]] smat<m> source_jacobian(const svec<m>&, const svec<n_aux>&) const {
    throw contract_violation("SourceTermLaw: the Jacobian of a source term alone is not provided");
  }
};

static_assert(SystemLaw<EulerSourceLaw<euler::stiffened_gas>>);
static_assert(SystemLaw<EulerSourceLaw<euler::ideal_gas>>);
static_assert(SystemLaw<SourceTermLaw<EulerSourceLaw<euler::ideal_gas>>>);

}  // namespace stdg::dg
