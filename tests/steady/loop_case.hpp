#pragma once
// Test network of WP-SS (issue #88): quasi-1D ideal-gas Euler (dg::EulerLaw, L1-A kernels) with
// sources given by stationary fields, on one SystemSlab pipe: an open pipe (mass-flow inlet,
// pressure outlet) and a closed loop (periodic pipe). Stationary fields a = (A, phi, qh, kf,
// ktheta, pump, hc) per unit length:
//   momentum  S_m = -(kf + theta ktheta)/2 q1|q1|/q0 + pump        (friction, calibrated form
//                                                                    loss, pump force)
//   energy    S_E = qh + pump u - hc (T - Ts),  T = e/cv           (heater, pump work, cooler)
// with q = (A rho, A rho u, A rho E). Wall friction does no work on the fluid. theta is read
// from external storage (the class C parameter). LoopLawDTheta is d S / d theta, the law of the
// parameter-derivative slab (steady::slab_parameter_column).

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include "stdg/cheb/cheb.hpp"
#include "stdg/cheb/typed.hpp"
#include "stdg/dg/euler_boundary.hpp"
#include "stdg/dg/euler_law.hpp"
#include "stdg/dg/system_slab.hpp"

namespace stdg::steady_test {

using dg::smat;
using dg::svec;
using IG = euler::ideal_gas;

inline constexpr std::size_t n_aux = 7;
enum Aux : std::size_t { A_, PHI, QH, KF, KTH, PUMP, HC };

inline svec<2> geo(const svec<n_aux>& a) { return {a[A_], a[PHI]}; }

struct LoopLaw {
  static constexpr std::size_t m = 3;
  static constexpr std::size_t n_aux = steady_test::n_aux;
  static constexpr bool ncp_uses_dq = false;
  static constexpr bool has_source = true;
  static constexpr long pointwise_operation_count = euler::pointwise_operation_count;

  dg::EulerLaw<IG> base{};
  real cv = 717.5;  ///< J/(kg K), R = 287 J/(kg K) with gamma = 1.4
  real Ts = 280;    ///< sink temperature, K
  const real* theta = nullptr;

  [[nodiscard]] real th() const { return theta ? *theta : 0.0; }
  svec<3> flux(const svec<3>& q, const svec<n_aux>& a) const { return base.flux(q, geo(a)); }
  smat<3> flux_jacobian(const svec<3>& q, const svec<n_aux>& a) const { return base.flux_jacobian(q, geo(a)); }
  svec<3> nonconservative(const svec<3>& q, const svec<3>& dq, const svec<n_aux>& a, const svec<n_aux>& da) const {
    return base.nonconservative(q, dq, geo(a), geo(da));
  }
  dg::NcpJacobian<3> nonconservative_jacobian(const svec<3>& q, const svec<3>& dq, const svec<n_aux>& a,
                                              const svec<n_aux>& da) const {
    return base.nonconservative_jacobian(q, dq, geo(a), geo(da));
  }
  dg::FluctuationPair<3> fluctuations(const svec<3>& ql, const svec<3>& qr, const svec<n_aux>& al,
                                      const svec<n_aux>& ar) const {
    return base.fluctuations(ql, qr, geo(al), geo(ar));
  }
  dg::FluctuationJacobian<3> fluctuation_jacobian(const svec<3>& ql, const svec<3>& qr, const svec<n_aux>& al,
                                                  const svec<n_aux>& ar) const {
    return base.fluctuation_jacobian(ql, qr, geo(al), geo(ar));
  }
  real max_speed(const svec<3>& q, const svec<n_aux>& a) const { return base.max_speed(q, geo(a)); }
  eos_status status(const svec<3>& q, const svec<n_aux>& a) const { return base.status(q, geo(a)); }
  svec<3> magnitude(const svec<3>& q, const svec<n_aux>& a) const { return base.magnitude(q, geo(a)); }

  svec<3> source(const svec<3>& q, const svec<n_aux>& a) const {
    const real u = q[1] / q[0];
    const real e = q[2] / q[0] - 0.5 * u * u;
    const real k = a[KF] + th() * a[KTH];
    return {0, -0.5 * k * q[1] * std::abs(q[1]) / q[0] + a[PUMP],
            a[QH] + a[PUMP] * u - a[HC] * (e / cv - Ts)};
  }
  smat<3> source_jacobian(const svec<3>& q, const svec<n_aux>& a) const {
    const real k = a[KF] + th() * a[KTH];
    const real q0 = q[0], q1 = q[1], q2 = q[2];
    const real du0 = -q1 / (q0 * q0), du1 = 1 / q0;
    const real de0 = -q2 / (q0 * q0) + q1 * q1 / (q0 * q0 * q0), de1 = -q1 / (q0 * q0), de2 = 1 / q0;
    smat<3> J{};
    J[1][0] = 0.5 * k * q1 * std::abs(q1) / (q0 * q0);
    J[1][1] = -k * std::abs(q1) / q0;
    J[2][0] = a[PUMP] * du0 - a[HC] * de0 / cv;
    J[2][1] = a[PUMP] * du1 - a[HC] * de1 / cv;
    J[2][2] = -a[HC] * de2 / cv;
    return J;
  }
};
static_assert(dg::SystemLaw<LoopLaw>);

/// d S / d theta of LoopLaw: the only term of the parameter-derivative slab.
struct LoopLawDTheta {
  static constexpr std::size_t m = 3;
  static constexpr std::size_t n_aux = steady_test::n_aux;
  static constexpr bool ncp_uses_dq = false;
  static constexpr bool has_source = true;
  svec<3> flux(const svec<3>&, const svec<n_aux>&) const { return {}; }
  smat<3> flux_jacobian(const svec<3>&, const svec<n_aux>&) const { return {}; }
  svec<3> nonconservative(const svec<3>&, const svec<3>&, const svec<n_aux>&, const svec<n_aux>&) const { return {}; }
  dg::NcpJacobian<3> nonconservative_jacobian(const svec<3>&, const svec<3>&, const svec<n_aux>&,
                                              const svec<n_aux>&) const {
    return {};
  }
  dg::FluctuationPair<3> fluctuations(const svec<3>&, const svec<3>&, const svec<n_aux>&, const svec<n_aux>&) const {
    return {};
  }
  dg::FluctuationJacobian<3> fluctuation_jacobian(const svec<3>&, const svec<3>&, const svec<n_aux>&,
                                                  const svec<n_aux>&) const {
    return {};
  }
  real max_speed(const svec<3>&, const svec<n_aux>&) const { return 0; }
  eos_status status(const svec<3>& q, const svec<n_aux>&) const {
    return q[0] > 0 && std::isfinite(q[0]) ? eos_status::in_table : eos_status::invalid;
  }
  svec<3> magnitude(const svec<3>&, const svec<n_aux>&) const { return {1, 1, 1}; }
  svec<3> source(const svec<3>& q, const svec<n_aux>& a) const {
    return {0, -0.5 * a[KTH] * q[1] * std::abs(q[1]) / q[0], 0};
  }
  smat<3> source_jacobian(const svec<3>& q, const svec<n_aux>& a) const {
    smat<3> J{};
    J[1][0] = 0.5 * a[KTH] * q[1] * std::abs(q[1]) / (q[0] * q[0]);
    J[1][1] = -a[KTH] * std::abs(q[1]) / q[0];
    return J;
  }
};
static_assert(dg::SystemLaw<LoopLawDTheta>);

/// A BoundaryCondition<3, 2> of stdg::dg (Euler) used by a law with more stationary fields.
class AuxSlice final : public dg::BoundaryCondition<3, n_aux> {
public:
  explicit AuxSlice(const dg::BoundaryCondition<3, 2>& bc) : bc_(bc) {}
  svec<3> ghost(const dg::BoundaryPoint& p, const svec<3>& q, const svec<n_aux>& a) const override {
    return bc_.ghost(p, q, geo(a));
  }
  smat<3> ghost_jacobian(const dg::BoundaryPoint& p, const svec<3>& q, const svec<n_aux>& a) const override {
    return bc_.ghost_jacobian(p, q, geo(a));
  }

private:
  const dg::BoundaryCondition<3, 2>& bc_;
};

/// Piecewise constant stationary fields: element e gets `fields(e)` (constant in s).
template <std::size_t N, class F>
std::vector<std::array<cheb::typed::coeffs<N>, n_aux>> element_fields(std::size_t K, F fields) {
  std::vector<std::array<cheb::typed::coeffs<N>, n_aux>> r(K);
  for (std::size_t e = 0; e < K; ++e) {
    const svec<n_aux> v = fields(e);
    for (std::size_t f = 0; f < n_aux; ++f) {
      std::array<real, N + 1> c{};
      c[0] = v[f];
      r[e][f] = cheb::typed::coeffs<N>(c);
    }
  }
  return r;
}

inline std::vector<real> uniform_breaks(std::size_t K, real L) {
  std::vector<real> b(K + 1);
  for (std::size_t i = 0; i <= K; ++i) b[i] = L * static_cast<real>(i) / static_cast<real>(K);
  return b;
}

inline constexpr real R_gas = 287.0;

/// Conservative state at (rho, u, T) for area A.
inline svec<3> state(real A, real rho, real u, real T, real cv = 717.5) {
  return {A * rho, A * rho * u, A * rho * (cv * T + 0.5 * u * u)};
}

}  // namespace stdg::steady_test
