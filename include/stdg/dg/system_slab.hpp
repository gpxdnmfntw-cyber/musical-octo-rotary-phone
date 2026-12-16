#pragma once
// Implicit space-time Chebyshev DG slab for hyperbolic systems with non-conservative
// products on a 1D pipe mesh. Owner: WP L1-B (issue #46). Design: docs/dg-systems.md.
// Faces use the law's DLM fluctuations unless a FaceCondition is set (set_face_condition),
// e.g. a junction condition for true area jumps (T6).
//
// This is the systems generalization of ScalarSlab (WP L0-D, docs/dg.md). Element
// K_i x [t^n, t^n + dt], s = s_{i-1/2} + (ds_i/2)(1 + xi), t = t^n + (dt/2)(1 + tau) (T1 C1);
// unknowns U_i[c][b][a] = coefficient of T_a(xi) T_b(tau) of component c (T1 C2, xi fastest,
// element-blocked, D11). Residual (T1 C5, units of q, nu_i = dt/ds_i):
//
//   R_i = L_tau U_i - l^-(tau) u_i^n(xi)
//       + nu_i [ V_i + l^+(xi) D^-_{i+1/2}(tau) + l^-(xi) D^+_{i-1/2}(tau) ],
//
//   V_i = Pi_N [ d_xi I_M f(q; a) + I_M( B(q; a) d_xi(q, a) - (ds_i/2) S(q; a) ) ],
//
// with the padded tensor CGL grid M = (Mx, Mt) (issue #29 and its amendment: padded
// interpolation then Pi_N; default Mx = Mt = 2N + 1, as in the L1-A element kernels).
// Order of operations (binding, T1 C5/C8): the xi-derivative acts on the UNPROJECTED
// degree-Mx interpolant, Pi_N is applied last. The stationary fields a (area, potential)
// are degree-N xi-series per element; their xi-derivatives are exact.
// -(dt/2) Pi_N I_M S is written as nu_i times -(ds_i/2) S.
//
// Faces (T1 C6): q_L = U_i(+1, tau), q_R = U_{i+1}(-1, tau), evaluated once per face at the
// Mt+1 CGL tau-nodes of the padded grid; D^-+ pointwise from the law, then DCT-I and Pi_N^tau.
// The lines xi = +-1 belong to the padded CGL grid, so the trace of the volume interpolant
// I_M f at xi = +-1 is I_Mt of the same pointwise flux values the fluctuations use:
// T1 hypothesis (H) holds and conservative components satisfy the element balance (3.4).
//
// Mesh: non-uniform, periodic (boundary conditions are WP L1-C). Tangent: the residual is
// linearized once per call (pointwise Jacobians on the grid and at the face nodes); the
// exact J v, the element blocks and the neighbour coupling blocks (rank <= m (N+1), T1
// Prop 5.2) are linear maps of that linearization (T1 C10: branches frozen).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <span>
#include <utility>
#include <vector>

#include "stdg/cheb/cheb.hpp"
#include "stdg/cheb/typed.hpp"
#include "stdg/core.hpp"
#include "stdg/dg/block_tridiagonal.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/dg/system_law.hpp"

namespace stdg::dg {

namespace sysdetail {

/// out(R x T) = A(R x C) in(C x T) along the fastest axis (xi) of a (C x T) array.
template <std::size_t R, std::size_t C, std::size_t T>
void apply_xi(const cheb::matrix<R, C>& A, const real* in, real* out) {
  cheb::apply_axis_into<0, C, T>(A, std::span<const real, C * T>(in, C * T),
                                 std::span<real, R * T>(out, R * T));
}
/// out(X x R) = A(R x C) along the slow axis (tau) of in(X x C).
template <std::size_t R, std::size_t C, std::size_t X>
void apply_tau(const cheb::matrix<R, C>& A, const real* in, real* out) {
  cheb::apply_axis_into<1, X, C>(A, std::span<const real, X * C>(in, X * C),
                                 std::span<real, X * R>(out, X * R));
}

template <std::size_t m>
[[nodiscard]] inline svec<m> matvec(const smat<m>& A, const svec<m>& x) noexcept {
  svec<m> y{};
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < m; ++j) y[i] += A[i][j] * x[j];
  return y;
}

}  // namespace sysdetail

/// Space-time DG slab component for a SystemLaw on a periodic 1D pipe mesh.
template <SystemLaw Law, std::size_t N, std::size_t Mx = 2 * N + 1, std::size_t Mt = 2 * N + 1>
class SystemSlab final : public SlabComponent {
public:
  static_assert(N >= 1);
  static_assert(Mx >= N && Mt >= N, "padded grid must contain the degree-N grid");
  static constexpr std::size_t m = Law::m;
  static constexpr std::size_t na = Law::n_aux;
  static constexpr std::size_t n1 = N + 1;
  static constexpr std::size_t nc = n1 * n1;  ///< coefficients per component
  static constexpr std::size_t nb = m * nc;   ///< unknowns per element = block size
  static constexpr std::size_t gx = Mx + 1, gt = Mt + 1, ng = gx * gt;
  static constexpr std::size_t nf = m * n1;   ///< tau-series of one face (all components)

  using state = svec<m>;
  using aux = svec<na>;
  /// Stationary fields of one element as degree-N xi-series (D15: Chebyshev data).
  using aux_series = std::array<cheb::typed::coeffs<N>, na>;
  /// tau-series of all components at one face, [c][b].
  using face_series = std::array<real, nf>;

  /// `breaks`: element boundaries s_{1/2} < ... < s_{K+1/2} (periodic: s_{K+1/2} ~ s_{1/2});
  /// `fields`: the stationary fields of every element.
  SystemSlab(Law law, std::vector<real> breaks, std::vector<aux_series> fields)
      : law_(std::move(law)), breaks_(std::move(breaks)), fields_(std::move(fields)) {
    expects(breaks_.size() >= 3, "SystemSlab: at least 2 elements");
    expects(fields_.size() + 1 == breaks_.size(), "SystemSlab: one field set per element");
    for (std::size_t i = 0; i + 1 < breaks_.size(); ++i)
      expects(breaks_[i + 1] > breaks_[i], "SystemSlab: increasing breaks");
    prev_.assign(static_cast<std::size_t>(elements()) * m * n1, 0.0);
    face_cond_.assign(static_cast<std::size_t>(elements()), nullptr);
    build_fields();
  }

  // ---------------------------------------------------------------- setup / state
  [[nodiscard]] const Law& law() const noexcept { return law_; }
  [[nodiscard]] index_t elements() const noexcept { return static_cast<index_t>(breaks_.size() - 1); }
  [[nodiscard]] real ds(index_t e) const noexcept {
    const auto i = static_cast<std::size_t>(e);
    return breaks_[i + 1] - breaks_[i];
  }
  /// Arc length of reference point xi in element e.
  [[nodiscard]] real s(index_t e, real xi) const noexcept {
    return breaks_[static_cast<std::size_t>(e)] + 0.5 * ds(e) * (1.0 + xi);
  }
  [[nodiscard]] real length() const noexcept { return breaks_.back() - breaks_.front(); }
  [[nodiscard]] const std::vector<real>& breaks() const noexcept { return breaks_; }
  [[nodiscard]] const aux_series& fields(index_t e) const { return fields_.at(static_cast<std::size_t>(e)); }
  /// Stationary fields at reference point xi of element e.
  [[nodiscard]] aux fields_at(index_t e, real xi) const {
    aux a{};
    for (std::size_t f = 0; f < na; ++f) a[f] = cheb::typed::eval(fields(e)[f], xi);
    return a;
  }

  /// Face j is the right face of element j (periodic: face K-1 joins element K-1 to 0).
  /// A non-null condition replaces the law's fluctuations at that face (non-owning; it must
  /// outlive the slab). Default: the law's DLM fluctuations everywhere.
  void set_face_condition(index_t j, const FaceCondition<m, na>* cond) {
    expects(j >= 0 && j < elements(), "SystemSlab::set_face_condition: face index");
    face_cond_.at(static_cast<std::size_t>(j)) = cond;
  }

  [[nodiscard]] real dt() const noexcept { return dt_; }
  [[nodiscard]] real time() const noexcept { return t_; }
  void set_dt(real dt) {
    expects(dt > 0, "SystemSlab::set_dt: dt > 0");
    dt_ = dt;
  }

  /// Previous-slab end trace u^n: xi coefficients [e][c][a].
  [[nodiscard]] std::span<const real> trace() const noexcept { return prev_; }
  [[nodiscard]] std::span<const real> trace(index_t e) const noexcept {
    return std::span<const real>(prev_).subspan(static_cast<std::size_t>(e) * m * n1, m * n1);
  }
  void set_trace(std::span<const real> tr, real t) {
    expects(tr.size() == prev_.size(), "SystemSlab::set_trace: size");
    std::copy(tr.begin(), tr.end(), prev_.begin());
    t_ = t;
  }
  /// State u^n at reference point xi of element e.
  [[nodiscard]] state value(index_t e, real xi) const {
    state q{};
    const auto tr = trace(e);
    for (std::size_t c = 0; c < m; ++c) {
      std::array<real, n1> a{};
      std::copy_n(tr.begin() + static_cast<std::ptrdiff_t>(c * n1), n1, a.begin());
      q[c] = cheb::eval(a, xi);
    }
    return q;
  }

  /// u^0 = I_N u0 per element: u0(e, s, a) at the CGL nodes, with a the (polynomial) values
  /// of the stationary fields there, so that states defined through a are exact.
  void set_initial_interpolate(const std::function<state(index_t, real, const aux&)>& u0, real t0 = 0) {
    const auto& x = cheb::cgl_nodes<N>();
    const auto& W = cheb::values_to_coeffs_matrix<N>();
    for (index_t e = 0; e < elements(); ++e) {
      std::array<std::array<real, n1>, m> v{};
      for (std::size_t k = 0; k < n1; ++k) {
        const state q = u0(e, s(e, x[k]), fields_at(e, x[k]));
        for (std::size_t c = 0; c < m; ++c) v[c][k] = q[c];
      }
      for (std::size_t c = 0; c < m; ++c) {
        const auto cf = cheb::matvec(W, v[c]);
        std::copy(cf.begin(), cf.end(), prev_.begin() + static_cast<std::ptrdiff_t>(off1(e) + c * n1));
      }
    }
    t_ = t0;
  }

  /// u^0 = Pi_N I_64 u0 per element (T1 C8: Pi_N for initial data).
  void set_initial_project(const std::function<state(real)>& u0, real t0 = 0) {
    constexpr std::size_t Mi = 64;
    const auto& x = cheb::cgl_nodes<Mi>();
    const auto& W = cheb::values_to_coeffs_matrix<Mi>();
    const auto& P = cheb::l2_projection_matrix<N, Mi + 1>();
    for (index_t e = 0; e < elements(); ++e) {
      std::array<std::array<real, Mi + 1>, m> v{};
      for (std::size_t k = 0; k <= Mi; ++k) {
        const state q = u0(s(e, x[k]));
        for (std::size_t c = 0; c < m; ++c) v[c][k] = q[c];
      }
      for (std::size_t c = 0; c < m; ++c) {
        const auto cf = cheb::matvec(P, cheb::matvec(W, v[c]));
        std::copy(cf.begin(), cf.end(), prev_.begin() + static_cast<std::ptrdiff_t>(off1(e) + c * n1));
      }
    }
    t_ = t0;
  }

  /// Initial guess for the slab: u^n extended constantly in time.
  void initial_guess(std::span<real> U) const {
    expects(U.size() == static_cast<std::size_t>(size()), "SystemSlab::initial_guess: size");
    std::fill(U.begin(), U.end(), 0.0);
    for (index_t e = 0; e < elements(); ++e)
      for (std::size_t c = 0; c < m; ++c)
        for (std::size_t a = 0; a < n1; ++a) U[off(e) + c * nc + a] = prev_[off1(e) + c * n1 + a];
  }

  /// Accept a converged slab: u^{n+1} = U(., tau = +1), t += dt.
  void accept(std::span<const real> U) {
    expects(U.size() == static_cast<std::size_t>(size()), "SystemSlab::accept: size");
    for (index_t e = 0; e < elements(); ++e)
      for (std::size_t c = 0; c < m; ++c)
        for (std::size_t a = 0; a < n1; ++a) {
          real v = 0;
          for (std::size_t b = 0; b < n1; ++b) v += U[off(e) + c * nc + b * n1 + a];
          prev_[off1(e) + c * n1 + a] = v;
        }
    t_ += dt_;
  }

  // ---------------------------------------------------------------- SlabComponent
  [[nodiscard]] index_t size() const override { return elements() * static_cast<index_t>(nb); }
  [[nodiscard]] std::vector<index_t> block_sizes() const override {
    return std::vector<index_t>(static_cast<std::size_t>(elements()), static_cast<index_t>(nb));
  }
  void residual(const SlabState& u, index_t self, std::span<real> r) const override {
    residual(u.of(self), r);
  }
  void block_jacobian(const SlabState& u, index_t self, solver::BlockJacobi& P,
                      index_t first_block) const override {
    const auto U = u.of(self);
    for (index_t e = 0; e < elements(); ++e) element_jacobian(U, e, P.block(first_block + e));
  }
  [[nodiscard]] LineShape line_shape() const override { return {elements() >= 3, true}; }
  void line_jacobian(const SlabState& u, index_t self, BlockTridiagonal& T) const override {
    const auto U = u.of(self);
    for (index_t e = 0; e < elements(); ++e) {
      element_jacobian(U, e, T.diag(e));
      element_coupling(U, e, -1, T.lower(e));
      element_coupling(U, e, +1, T.upper(e));
    }
  }
  bool jacobian_times_vector(const SlabState& u, const SlabState& v, index_t self,
                             std::span<real> jv) const override {
    tangent(u.of(self), v.of(self), jv);
    return true;
  }

  // ---------------------------------------------------------------- kernels
  /// r <- R(U).
  void residual(std::span<const real> U, std::span<real> r) const {
    check_sizes(U, r);
    const auto ne = static_cast<std::size_t>(elements());
    std::vector<face_series> Dm(ne), Dp(ne);  // face j = right face of element j
    for (std::size_t j = 0; j < ne; ++j)
      face_residual(j, xi_trace(elem(U, j), +1), xi_trace(elem(U, (j + 1) % ne), -1), aplus_[j],
                    aminus_[(j + 1) % ne], Dm[j], Dp[j]);
    std::array<real, nb> V{};
    for (std::size_t i = 0; i < ne; ++i) {
      const real* Ui = U.data() + i * nb;
      real* Ri = r.data() + i * nb;
      time_part(Ui, Ri);
      for (std::size_t c = 0; c < m; ++c)
        for (std::size_t b = 0; b < n1; ++b)
          for (std::size_t a = 0; a < n1; ++a)
            Ri[c * nc + b * n1 + a] -= lm_[b] * prev_[i * m * n1 + c * n1 + a];
      volume(i, Ui, V.data());
      add_space(i, Ri, V.data(), Dm[i], Dp[(i + ne - 1) % ne]);
    }
  }

  /// Volume term V_i of element i alone (without nu_i), coefficients [c][b][a].
  void volume_term(index_t e, std::span<const real> Ue, std::span<real> V) const {
    expects(Ue.size() == nb && V.size() == nb, "SystemSlab::volume_term: sizes");
    volume(static_cast<std::size_t>(e), Ue.data(), V.data());
  }

  /// jv <- R'(U) V (exact directional derivative).
  void tangent(std::span<const real> U, std::span<const real> dU, std::span<real> jv) const {
    check_sizes(U, jv);
    expects(dU.size() == U.size(), "SystemSlab::tangent: size");
    const auto ne = static_cast<std::size_t>(elements());
    std::vector<face_series> dDm(ne), dDp(ne);
    FaceLin fl;
    for (std::size_t j = 0; j < ne; ++j) {
      const std::size_t k = (j + 1) % ne;
      linearize_face(j, xi_trace(elem(U, j), +1), xi_trace(elem(U, k), -1), aplus_[j], aminus_[k], fl);
      face_tangent(fl, xi_trace(elem(dU, j), +1), xi_trace(elem(dU, k), -1), dDm[j], dDp[j]);
    }
    VolLin vl;
    std::array<real, nb> dV{};
    for (std::size_t i = 0; i < ne; ++i) {
      real* Ji = jv.data() + i * nb;
      time_part(dU.data() + i * nb, Ji);
      linearize_volume(i, U.data() + i * nb, vl);
      volume_tangent(vl, dU.data() + i * nb, dV.data());
      add_space(i, Ji, dV.data(), dDm[i], dDp[(i + ne - 1) % ne]);
    }
  }

  /// Exact diagonal block dR_e/dU_e, row-major nb x nb.
  void element_jacobian(std::span<const real> U, index_t e, std::span<real> block) const {
    expects(block.size() == nb * nb, "SystemSlab::element_jacobian: block size");
    const auto ne = static_cast<std::size_t>(elements());
    const auto i = static_cast<std::size_t>(e);
    const auto Ui = elem(U, i);
    VolLin vl;
    linearize_volume(i, Ui.data(), vl);
    const std::size_t ir = (i + 1) % ne, il = (i + ne - 1) % ne;
    FaceLin right, left;
    linearize_face(i, xi_trace(Ui, +1), xi_trace(elem(U, ir), -1), aplus_[i], aminus_[ir], right);
    linearize_face(il, xi_trace(elem(U, il), +1), xi_trace(Ui, -1), aplus_[il], aminus_[i], left);
    const face_series zero{};
    std::array<real, nb> E{}, col{}, dV{};
    for (std::size_t cidx = 0; cidx < nb; ++cidx) {
      E.fill(0);
      E[cidx] = 1;
      time_part(E.data(), col.data());
      volume_tangent(vl, E.data(), dV.data());
      face_series dDm{}, dDp{}, tmp{};
      face_tangent(right, xi_trace(E, +1), zero, dDm, tmp);
      face_tangent(left, zero, xi_trace(E, -1), tmp, dDp);
      add_space(i, col.data(), dV.data(), dDm, dDp);
      for (std::size_t rr = 0; rr < nb; ++rr) block[rr * nb + cidx] = col[rr];
    }
  }

  /// Exact coupling block dR_e/dU_{e+side} (side = -1 left, +1 right neighbour), row-major
  /// nb x nb. It acts only through the neighbour's face trace (rank <= m (N+1)).
  void element_coupling(std::span<const real> U, index_t e, int side, std::span<real> block) const {
    expects(block.size() == nb * nb, "SystemSlab::element_coupling: block size");
    expects(side == -1 || side == 1, "SystemSlab::element_coupling: side = +-1");
    const auto ne = static_cast<std::size_t>(elements());
    const auto i = static_cast<std::size_t>(e);
    const real nu = dt_ / ds(e);
    FaceLin fl;
    if (side > 0) {
      const std::size_t ir = (i + 1) % ne;
      linearize_face(i, xi_trace(elem(U, i), +1), xi_trace(elem(U, ir), -1), aplus_[i], aminus_[ir], fl);
    } else {
      const std::size_t il = (i + ne - 1) % ne;
      linearize_face(il, xi_trace(elem(U, il), +1), xi_trace(elem(U, i), -1), aplus_[il], aminus_[i], fl);
    }
    const face_series zero{};
    std::array<real, nb> E{};
    for (std::size_t cidx = 0; cidx < nb; ++cidx) {
      E.fill(0);
      E[cidx] = 1;
      face_series dDm{}, dDp{};
      if (side > 0)
        face_tangent(fl, zero, xi_trace(E, -1), dDm, dDp);  // neighbour is the right state
      else
        face_tangent(fl, xi_trace(E, +1), zero, dDm, dDp);  // neighbour is the left state
      const auto& l = side > 0 ? lp_ : lm_;
      const auto& d = side > 0 ? dDm : dDp;
      for (std::size_t c = 0; c < m; ++c)
        for (std::size_t b = 0; b < n1; ++b)
          for (std::size_t a = 0; a < n1; ++a)
            block[(c * nc + b * n1 + a) * nb + cidx] = nu * l[a] * d[c * n1 + b];
    }
  }

  // ---------------------------------------------------------------- diagnostics
  /// int q^n ds over the pipe, per component (exact).
  [[nodiscard]] state totals() const noexcept {
    constexpr auto w = cheb::integral_weights<n1>();
    state t{};
    for (index_t e = 0; e < elements(); ++e)
      for (std::size_t c = 0; c < m; ++c) {
        real v = 0;
        for (std::size_t a = 0; a < n1; ++a) v += w[a] * prev_[off1(e) + c * n1 + a];
        t[c] += 0.5 * ds(e) * v;
      }
    return t;
  }
  /// sum_i (ds_i/2) int int R_i per component: the change of totals() produced by accept(U)
  /// when R = R(U), for every component with B = 0, S = 0 and N = 0 (T1 C9, Prop 3.4).
  [[nodiscard]] state residual_totals(std::span<const real> R) const {
    constexpr auto w = cheb::integral_weights<n1>();
    state t{};
    for (index_t e = 0; e < elements(); ++e)
      for (std::size_t c = 0; c < m; ++c) {
        real v = 0;
        for (std::size_t b = 0; b < n1; b += 2)
          for (std::size_t a = 0; a < n1; a += 2) v += w[a] * w[b] * R[off(e) + c * nc + b * n1 + a];
        t[c] += 0.5 * ds(e) * v;
      }
    return t;
  }
  /// Component 0 (mass) for dg::march().
  [[nodiscard]] real mass() const noexcept { return totals()[0]; }
  [[nodiscard]] real residual_mass(std::span<const real> R) const { return residual_totals(R)[0]; }

  /// int_{-1}^{1} Phi dtau of the numerical flux at face j (right face of element j), per
  /// component, from the left (Pi f(q_L) + D^-) and from the right (Pi f(q_R) - D^+), with Pi
  /// the representation of the volume flux trace (T1 (H)). They agree where N = 0.
  [[nodiscard]] std::pair<state, state> face_flux_integrals(std::span<const real> U, index_t j) const {
    const auto ne = static_cast<std::size_t>(elements());
    const auto jj = static_cast<std::size_t>(j);
    const std::size_t kk = (jj + 1) % ne;
    const auto tL = xi_trace(elem(U, jj), +1);
    const auto tR = xi_trace(elem(U, kk), -1);
    face_series Dm{}, Dp{};
    face_residual(jj, tL, tR, aplus_[jj], aminus_[kk], Dm, Dp);
    const auto qL = face_values(tL);
    const auto qR = face_values(tR);
    std::array<state, gt> fL{}, fR{};
    for (std::size_t k = 0; k < gt; ++k) {
      fL[k] = law_.flux(qL[k], aplus_[jj]);
      fR[k] = law_.flux(qR[k], aminus_[kk]);
    }
    face_series PL{}, PR{};
    face_project(fL, PL);
    face_project(fR, PR);
    constexpr auto w = cheb::integral_weights<n1>();
    state left{}, right{};
    for (std::size_t c = 0; c < m; ++c)
      for (std::size_t b = 0; b < n1; ++b) {
        left[c] += w[b] * (PL[c * n1 + b] + Dm[c * n1 + b]);
        right[c] += w[b] * (PR[c * n1 + b] - Dp[c * n1 + b]);
      }
    return {left, right};
  }

  /// L^2 error of u^n per component against exact(s), Clenshaw-Curtis on 49 CGL points per
  /// element.
  [[nodiscard]] state l2_error(const std::function<state(real)>& exact) const {
    constexpr std::size_t Q = 48;
    const auto& V = cheb::padded_values_matrix<N, Q>();
    const auto& w = cc_weights<Q>();
    const auto& x = cheb::cgl_nodes<Q>();
    state err{};
    for (index_t e = 0; e < elements(); ++e) {
      const auto tr = trace(e);
      for (std::size_t k = 0; k <= Q; ++k) {
        const state qe = exact(s(e, x[k]));
        for (std::size_t c = 0; c < m; ++c) {
          real v = 0;
          for (std::size_t a = 0; a < n1; ++a) v += V(k, a) * tr[c * n1 + a];
          err[c] += 0.5 * ds(e) * w[k] * (v - qe[c]) * (v - qe[c]);
        }
      }
    }
    for (auto& v : err) v = std::sqrt(v);
    return err;
  }

private:
  struct Ops {
    cheb::matrix<gx, n1> Vx{};   ///< values on the xi-grid
    cheb::matrix<gx, n1> VDx{};  ///< values of d/dxi on the xi-grid
    cheb::matrix<gt, n1> Vt{};   ///< values on the tau-grid
    cheb::matrix<n1, gx> Ax{};   ///< Pi_N D_Mx W_Mx: derivative of the unprojected interpolant, Pi_N last
    cheb::matrix<n1, gx> Bx{};   ///< Pi_N W_Mx
    cheb::matrix<n1, gt> At{};   ///< Pi_N W_Mt
  };
  static const Ops& op() {
    static const Ops o = [] {
      Ops r;
      r.Vx = cheb::padded_values_matrix<N, Mx>();
      r.VDx = cheb::multiply(r.Vx, cheb::derivative_matrix<N>());
      r.Vt = cheb::padded_values_matrix<N, Mt>();
      const auto& Px = cheb::l2_projection_matrix<N, gx>();
      r.Ax = cheb::multiply(Px, cheb::multiply(cheb::derivative_matrix<Mx>(), cheb::values_to_coeffs_matrix<Mx>()));
      r.Bx = cheb::multiply(Px, cheb::values_to_coeffs_matrix<Mx>());
      r.At = cheb::multiply(cheb::l2_projection_matrix<N, gt>(), cheb::values_to_coeffs_matrix<Mt>());
      return r;
    }();
    return o;
  }

  struct VolLin {
    std::vector<smat<m>> F, G, Gd;  ///< df/dq; d(B - (ds/2) S)/dq; dB/d(dq), per grid node
  };
  struct FaceLin {
    std::vector<FluctuationJacobian<m>> J;  ///< per tau-node
  };

  [[nodiscard]] std::size_t off(index_t e) const noexcept { return static_cast<std::size_t>(e) * nb; }
  [[nodiscard]] std::size_t off1(index_t e) const noexcept { return static_cast<std::size_t>(e) * m * n1; }
  [[nodiscard]] static std::span<const real> elem(std::span<const real> U, std::size_t e) noexcept {
    return U.subspan(e * nb, nb);
  }
  void check_sizes(std::span<const real> U, std::span<real> r) const {
    expects(U.size() == static_cast<std::size_t>(size()) && r.size() == U.size(), "SystemSlab: vector sizes");
  }

  template <std::size_t Q>
  static const std::array<real, Q + 1>& cc_weights() {
    static const std::array<real, Q + 1> w = [] {
      std::array<real, Q + 1> r{};
      const auto& W = cheb::values_to_coeffs_matrix<Q>();
      constexpr auto I = cheb::integral_weights<Q + 1>();
      for (std::size_t k = 0; k <= Q; ++k)
        for (std::size_t n = 0; n <= Q; ++n) r[k] += W(n, k) * I[n];
      return r;
    }();
    return w;
  }

  void build_fields() {
    const auto& lp = cheb::lift_plus<N>();
    const auto& lm = cheb::lift_minus<N>();
    std::copy(lp.begin(), lp.end(), lp_.begin());
    std::copy(lm.begin(), lm.end(), lm_.begin());
    const auto ne = static_cast<std::size_t>(elements());
    agrid_.assign(ne * gx, aux{});
    dagrid_.assign(ne * gx, aux{});
    aplus_.assign(ne, aux{});
    aminus_.assign(ne, aux{});
    for (std::size_t e = 0; e < ne; ++e)
      for (std::size_t f = 0; f < na; ++f) {
        const auto& c = fields_[e][f];
        const auto v = cheb::typed::to_nodes<Mx>(c);
        const auto dv = cheb::typed::to_nodes<Mx>(cheb::typed::derivative(c));
        for (std::size_t k = 0; k < gx; ++k) {
          agrid_[e * gx + k][f] = v[k];
          dagrid_[e * gx + k][f] = dv[k];
        }
        aplus_[e][f] = cheb::typed::eval(c, 1.0);
        aminus_[e][f] = cheb::typed::eval(c, -1.0);
      }
  }

  // xi-trace of an element at xi = +1 (side > 0) or -1: tau-series [c][b].
  [[nodiscard]] static face_series xi_trace(std::span<const real> Ue, int side) noexcept {
    face_series t{};
    for (std::size_t c = 0; c < m; ++c)
      for (std::size_t b = 0; b < n1; ++b) {
        real v = 0;
        for (std::size_t a = 0; a < n1; ++a) {
          const real x = Ue[c * nc + b * n1 + a];
          v += (side < 0 && a % 2 == 1) ? -x : x;
        }
        t[c * n1 + b] = v;
      }
    return t;
  }
  [[nodiscard]] static face_series xi_trace(const std::array<real, nb>& Ue, int side) noexcept {
    return xi_trace(std::span<const real>(Ue), side);
  }

  // Values of a face series at the gt tau-nodes.
  [[nodiscard]] static std::array<state, gt> face_values(const face_series& t) noexcept {
    std::array<state, gt> q{};
    const auto& Vt = op().Vt;
    for (std::size_t k = 0; k < gt; ++k)
      for (std::size_t c = 0; c < m; ++c) {
        real v = 0;
        for (std::size_t b = 0; b < n1; ++b) v += Vt(k, b) * t[c * n1 + b];
        q[k][c] = v;
      }
    return q;
  }
  // Pi_N^tau W_Mt of per-node values [k][c] -> series [c][b].
  static void face_project(const std::array<state, gt>& v, face_series& out) noexcept {
    const auto& At = op().At;
    for (std::size_t c = 0; c < m; ++c)
      for (std::size_t b = 0; b < n1; ++b) {
        real s = 0;
        for (std::size_t k = 0; k < gt; ++k) s += At(b, k) * v[k][c];
        out[c * n1 + b] = s;
      }
  }

  // R <- L_tau U (all components).
  static void time_part(const real* U, real* R) {
    for (std::size_t c = 0; c < m; ++c)
      sysdetail::apply_tau<n1, n1, n1>(cheb::time_dg_operator<N>(), U + c * nc, R + c * nc);
  }

  // R += nu_i [V + l^+(xi) Dm(tau) + l^-(xi) Dp(tau)].
  void add_space(std::size_t i, real* R, const real* V, const face_series& Dm,
                 const face_series& Dp) const noexcept {
    const real nu = dt_ / ds(static_cast<index_t>(i));
    for (std::size_t c = 0; c < m; ++c)
      for (std::size_t b = 0; b < n1; ++b)
        for (std::size_t a = 0; a < n1; ++a) {
          const std::size_t k = c * nc + b * n1 + a;
          R[k] += nu * (V[k] + lp_[a] * Dm[c * n1 + b] + lm_[a] * Dp[c * n1 + b]);
        }
  }

  // ------------------------------------------------ volume term
  using grid = std::array<real, m * ng>;
  // Grid values (gx x gt, xi fastest) of every component and, optionally, of d/dxi.
  static void to_grid(const real* Ue, grid& Q, grid* dQ) {
    std::array<real, gx * n1> tmp{};
    for (std::size_t c = 0; c < m; ++c) {
      sysdetail::apply_xi<gx, n1, n1>(op().Vx, Ue + c * nc, tmp.data());
      sysdetail::apply_tau<gt, n1, gx>(op().Vt, tmp.data(), Q.data() + c * ng);
      if (dQ != nullptr) {
        sysdetail::apply_xi<gx, n1, n1>(op().VDx, Ue + c * nc, tmp.data());
        sysdetail::apply_tau<gt, n1, gx>(op().Vt, tmp.data(), dQ->data() + c * ng);
      }
    }
  }
  // V = Pi_N [D W F + W H] per component.
  static void from_grid(const grid& F, const grid& H, real* V) {
    std::array<real, n1 * gt> t1{}, t2{};
    for (std::size_t c = 0; c < m; ++c) {
      sysdetail::apply_xi<n1, gx, gt>(op().Ax, F.data() + c * ng, t1.data());
      sysdetail::apply_xi<n1, gx, gt>(op().Bx, H.data() + c * ng, t2.data());
      for (std::size_t k = 0; k < n1 * gt; ++k) t1[k] += t2[k];
      sysdetail::apply_tau<n1, gt, n1>(op().At, t1.data(), V + c * nc);
    }
  }
  [[nodiscard]] static state at(const grid& Q, std::size_t node) noexcept {
    state q{};
    for (std::size_t c = 0; c < m; ++c) q[c] = Q[c * ng + node];
    return q;
  }

  void volume(std::size_t i, const real* Ue, real* V) const {
    grid Q{}, dQ{}, F{}, H{};
    to_grid(Ue, Q, Law::ncp_uses_dq ? &dQ : nullptr);
    [[maybe_unused]] const real half = 0.5 * ds(static_cast<index_t>(i));
    for (std::size_t j = 0; j < gt; ++j)
      for (std::size_t k = 0; k < gx; ++k) {
        const std::size_t node = j * gx + k;
        const state q = at(Q, node);
        const aux& a = agrid_[i * gx + k];
        const state f = law_.flux(q, a);
        state h = law_.nonconservative(q, at(dQ, node), a, dagrid_[i * gx + k]);
        if constexpr (Law::has_source) {
          const state src = law_.source(q, a);
          for (std::size_t c = 0; c < m; ++c) h[c] -= half * src[c];
        }
        for (std::size_t c = 0; c < m; ++c) {
          F[c * ng + node] = f[c];
          H[c * ng + node] = h[c];
        }
      }
    from_grid(F, H, V);
  }

  void linearize_volume(std::size_t i, const real* Ue, VolLin& vl) const {
    grid Q{}, dQ{};
    to_grid(Ue, Q, Law::ncp_uses_dq ? &dQ : nullptr);
    vl.F.resize(ng);
    vl.G.resize(ng);
    if constexpr (Law::ncp_uses_dq) vl.Gd.resize(ng);
    [[maybe_unused]] const real half = 0.5 * ds(static_cast<index_t>(i));
    for (std::size_t j = 0; j < gt; ++j)
      for (std::size_t k = 0; k < gx; ++k) {
        const std::size_t node = j * gx + k;
        const state q = at(Q, node);
        const aux& a = agrid_[i * gx + k];
        vl.F[node] = law_.flux_jacobian(q, a);
        const NcpJacobian<m> nj = law_.nonconservative_jacobian(q, at(dQ, node), a, dagrid_[i * gx + k]);
        vl.G[node] = nj.dq;
        if constexpr (Law::ncp_uses_dq) vl.Gd[node] = nj.ddq;
        if constexpr (Law::has_source) {
          const smat<m> Sq = law_.source_jacobian(q, a);
          for (std::size_t r = 0; r < m; ++r)
            for (std::size_t c = 0; c < m; ++c) vl.G[node][r][c] -= half * Sq[r][c];
        }
      }
  }

  static void volume_tangent(const VolLin& vl, const real* dUe, real* dV) {
    grid Q{}, dQ{}, F{}, H{};
    to_grid(dUe, Q, Law::ncp_uses_dq ? &dQ : nullptr);
    for (std::size_t node = 0; node < ng; ++node) {
      const state q = at(Q, node);
      const state f = sysdetail::matvec(vl.F[node], q);
      state h = sysdetail::matvec(vl.G[node], q);
      if constexpr (Law::ncp_uses_dq) {
        const state hd = sysdetail::matvec(vl.Gd[node], at(dQ, node));
        for (std::size_t c = 0; c < m; ++c) h[c] += hd[c];
      }
      for (std::size_t c = 0; c < m; ++c) {
        F[c * ng + node] = f[c];
        H[c * ng + node] = h[c];
      }
    }
    from_grid(F, H, dV);
  }

  // ------------------------------------------------ face terms
  void face_residual(std::size_t j, const face_series& tL, const face_series& tR, const aux& aL,
                     const aux& aR, face_series& Dm, face_series& Dp) const {
    const auto qL = face_values(tL);
    const auto qR = face_values(tR);
    const FaceCondition<m, na>* fc = face_cond_[j];
    std::array<state, gt> vm{}, vp{};
    for (std::size_t k = 0; k < gt; ++k) {
      const FluctuationPair<m> d =
          fc != nullptr ? fc->fluctuations(qL[k], qR[k], aL, aR) : law_.fluctuations(qL[k], qR[k], aL, aR);
      vm[k] = d.dm;
      vp[k] = d.dp;
    }
    face_project(vm, Dm);
    face_project(vp, Dp);
  }

  void linearize_face(std::size_t j, const face_series& tL, const face_series& tR, const aux& aL,
                      const aux& aR, FaceLin& fl) const {
    const auto qL = face_values(tL);
    const auto qR = face_values(tR);
    const FaceCondition<m, na>* fc = face_cond_[j];
    fl.J.resize(gt);
    for (std::size_t k = 0; k < gt; ++k)
      fl.J[k] = fc != nullptr ? fc->fluctuation_jacobian(qL[k], qR[k], aL, aR)
                              : law_.fluctuation_jacobian(qL[k], qR[k], aL, aR);
  }

  static void face_tangent(const FaceLin& fl, const face_series& dtL, const face_series& dtR,
                           face_series& dDm, face_series& dDp) {
    const auto dL = face_values(dtL);
    const auto dR = face_values(dtR);
    std::array<state, gt> vm{}, vp{};
    for (std::size_t k = 0; k < gt; ++k) {
      const auto& J = fl.J[k];
      const state a = sysdetail::matvec(J.dm_dql, dL[k]);
      const state b = sysdetail::matvec(J.dm_dqr, dR[k]);
      const state c = sysdetail::matvec(J.dp_dql, dL[k]);
      const state d = sysdetail::matvec(J.dp_dqr, dR[k]);
      for (std::size_t r = 0; r < m; ++r) {
        vm[k][r] = a[r] + b[r];
        vp[k][r] = c[r] + d[r];
      }
    }
    face_project(vm, dDm);
    face_project(vp, dDp);
  }

  Law law_;
  std::vector<real> breaks_;
  std::vector<aux_series> fields_;
  std::vector<aux> agrid_, dagrid_;  ///< stationary fields and their xi-derivatives on the xi-grid
  std::vector<aux> aplus_, aminus_;  ///< ... at xi = +1, -1
  std::array<real, n1> lp_{}, lm_{};
  std::vector<const FaceCondition<m, na>*> face_cond_;  ///< per face; nullptr = law
  std::vector<real> prev_;
  real dt_ = 1.0;
  real t_ = 0.0;
};

}  // namespace stdg::dg
