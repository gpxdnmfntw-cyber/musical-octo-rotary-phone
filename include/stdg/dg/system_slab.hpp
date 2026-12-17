#pragma once
// Implicit space-time Chebyshev DG slab for hyperbolic systems with non-conservative
// products on a 1D pipe mesh. Owner: WP L1-B (issue #46). Design: docs/dg-systems.md.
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
// Ends: periodic, or open with a BoundaryCondition at each end (system_law.hpp): the ghost
// state is evaluated at every padded tau-node with its time, and the end face is the law's
// fluctuation between ghost and interior. An open end can instead be a *port* of a network
// node (T6 Def 4.1, WP-JCT, docs/jct.md): the node supplies the outer flux f(q*) at the
// padded tau-nodes (set_port_flux) and the end face is the full flux difference
// f(q_in) - f(q*) (start) or f(q*) - f(q_in) (end), so the pipe receives exactly the flux
// that the node balances (T6 Prop 4.2). The node rows and star unknowns live in
// stdg::jct, not in this class.
//
// Status (issue #40; PLAN.md D19, ADR 0027 §7, ADR 0062): a state outside the law's domain
// (law.status(q, a) == eos_status::invalid at a volume node or a subcell value, or an
// invalid fluctuation) throws InadmissibleState from the residual, the Jacobians and J v;
// SlabSystem::problem() returns CallbackStatus::inadmissible for it. `extended` is
// admissible; status_report() counts it for the result (reported, ADR 0019 §2).
//
// Subcell fallback (WP-L3 with L1-D, docs/theory/L1D-robustness.md section 5): an element
// with its flag set keeps its unknowns (D15) but its rows are the first-order implicit
// finite-volume equations of its CGL(N+1) subcells, written for a path-conservative system:
//
//   W[b][a] - W[b-1][a] + nu (h_b / h_a) (D^-_{b,a+1/2} + D^+_{b,a-1/2})
//                       - nu (ds/2) h_b S(W[b][a]; abar_a) = 0,
//
// W[b][a] = sum E_bk A_aj U[k][j] (the xi-average over subcell a at the time level
// tau = e_{b+1}), W[-1] the subcell averages of the slab-start trace, abar_a the subcell
// averages of the stationary fields, D^-+ the law's fluctuations between neighbouring
// subcell values (backward Euler on the tau-subcells). A face with at least one FV side
// carries one fluctuation per tau-subcell b between the side states L_b, R_b (FV side: its
// boundary subcell value; DG side: the exact tau-subcell average of its trace, with the
// face value of its fields). The FV side uses D^-+_b; the DG side uses the L2 projection
// P (cheb::subcell_constant_projection_matrix) of its one-sided numerical flux,
//   left DG:  D^- = P[f(L_b) + D^-_b] - Pi_N^tau I f(q_L),
//   right DG: D^+ = Pi_N^tau I f(q_R) - P[f(R_b) - D^+_b],
// so that every conservative component (B = 0, S = 0, N = 0) satisfies
//   Delta totals = sum over DG elements (ds/2) int int R + sum over FV elements (ds/2) sum h_a R
// for every flag pattern and every iterate (Prop. 5.3 of the L1-D note, here for systems;
// residual_totals). Flags are data of the component, constant during a solve (T1 C10);
// the a-posteriori loop is in system_subcell.hpp. The flux at subcell averages is the D15
// exception recorded by D25 (ADR 0025 decision 4).
//
// Tangent: the residual is linearized once per state (pointwise Jacobians on the grid, one
// fluctuation Jacobian per face tau-node) and cached until the state, t^n or dt change;
// the exact J v, the element blocks and the neighbour coupling blocks (rank <= m (N+1), T1
// Prop 5.2) are linear maps of that linearization (T1 C10: branches frozen). The
// linearization and its tau-means are public (linearization(), tau_mean_linearization()).
//
// KINSOL scaling (PLAN.md D17, ADR 0017 amended by ADR 0054): the slab provides magnitude(),
// residual_fields() (one field per law component) and operation_count(); SlabSystem applies
// the shared rule (stdg/solver/scaling.hpp) with one factor B_f/T_f per field over the solve. initial_guess() is the canonical predictor.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "stdg/cheb/cheb.hpp"
#include "stdg/cheb/subcell.hpp"
#include "stdg/cheb/typed.hpp"
#include "stdg/core.hpp"
#include "stdg/dg/block_tridiagonal.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/dg/system_law.hpp"

namespace stdg::dg {

namespace sysdetail {

/// Key of the residual fields of a law (ADR 0054): one object per Law type.
template <class Law>
inline constexpr char field_family_tag = 0;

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
template <std::size_t m>
[[nodiscard]] inline smat<m> matmul(const smat<m>& A, const smat<m>& B) noexcept {
  smat<m> C{};
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t k = 0; k < m; ++k)
      for (std::size_t j = 0; j < m; ++j) C[i][j] += A[i][k] * B[k][j];
  return C;
}

}  // namespace sysdetail

/// Pipe ends of a SystemSlab.
enum class Ends { periodic, open };

/// Space-time DG slab component for a SystemLaw on a 1D pipe mesh.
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
  using boundary = BoundaryCondition<m, na>;

  /// Pointwise linearization of the volume term of one element at the padded grid nodes
  /// (node = j gx + k, tau-node j, xi-node k): df/dq, d(B - (ds/2) S)/dq, dB/d(dq).
  struct VolumeLinearization {
    std::vector<smat<m>> F, G, Gd;
  };
  /// Fluctuation Jacobians of one face at its gt padded tau-nodes. At an open end the ghost
  /// is folded in: the start face carries d D^+/d q_in in dp_dqr, the end face d D^-/d q_in
  /// in dm_dql (all other entries zero).
  struct FaceLinearization {
    std::vector<FluctuationJacobian<m>> J;
  };
  /// Linearization of the rows of a flagged (FV) element: source Jacobians at the subcell
  /// values (index b (N+1) + a) and fluctuation Jacobians of the interior subcell faces
  /// (b, a + 1/2), index b N + a.
  struct SubcellLinearization {
    std::vector<smat<m>> S;
    std::vector<FluctuationJacobian<m>> F;
  };
  /// Linearization of a face with at least one FV side (or of an FV end): per tau-subcell b
  /// the fluctuation Jacobians between the side states (ghost folded in at an open end) and
  /// the flux Jacobians at the side states of DG sides.
  struct MixedFaceLinearization {
    std::array<FluctuationJacobian<m>, n1> J{};
    std::array<smat<m>, n1> fL{}, fR{};
  };
  /// The linearization of the slab residual at one state.
  struct Linearization {
    std::vector<VolumeLinearization> volume;  ///< per element (DG elements)
    std::vector<FaceLinearization> face;      ///< per interior face (face j joins j and j+1)
    FaceLinearization start, end;             ///< open ends
    std::vector<SubcellLinearization> sub;    ///< per element (FV elements)
    std::vector<MixedFaceLinearization> mixed;  ///< per interior face with an FV side
    MixedFaceLinearization start_fv, end_fv;  ///< open ends with an FV end element
  };
  /// Status counts of the states a residual evaluates (status_report).
  struct StatusCounts {
    long in_table = 0, extended = 0, invalid = 0;
  };
  /// tau-means (Clenshaw-Curtis on the padded tau-nodes) of the pointwise Jacobians, for
  /// tau-decoupled preconditioners (T7): per element the xi-operator of V' (without nu_i)
  /// built from the tau-mean volume Jacobians, (m n1) x (m n1) row-major on [c][a]; per face
  /// the tau-mean fluctuation Jacobians.
  struct TauMeanLinearization {
    std::vector<std::vector<real>> volume;
    std::vector<FluctuationJacobian<m>> face;
    FluctuationJacobian<m> start{}, end{};
    std::vector<real> nu;  ///< dt / ds_i
  };

  /// `breaks`: element boundaries s_{1/2} < ... < s_{K+1/2} (periodic: s_{K+1/2} ~ s_{1/2});
  /// `fields`: the stationary fields of every element; `ends`: periodic or open (open ends
  /// need set_boundary() for both ends before the first residual).
  SystemSlab(Law law, std::vector<real> breaks, std::vector<aux_series> fields, Ends ends = Ends::periodic)
      : law_(std::move(law)), breaks_(std::move(breaks)), fields_(std::move(fields)), ends_(ends) {
    expects(breaks_.size() >= 3, "SystemSlab: at least 2 elements");
    expects(fields_.size() + 1 == breaks_.size(), "SystemSlab: one field set per element");
    for (std::size_t i = 0; i + 1 < breaks_.size(); ++i)
      expects(breaks_[i + 1] > breaks_[i], "SystemSlab: increasing breaks");
    prev_.assign(static_cast<std::size_t>(elements()) * m * n1, 0.0);
    flag_.assign(static_cast<std::size_t>(elements()), 0);
    enc_.assign(static_cast<std::size_t>(elements()), 0);
    build_fields();
  }

  // ---------------------------------------------------------------- setup / state
  [[nodiscard]] const Law& law() const noexcept { return law_; }
  [[nodiscard]] index_t elements() const noexcept { return static_cast<index_t>(breaks_.size() - 1); }
  [[nodiscard]] bool periodic() const noexcept { return ends_ == Ends::periodic; }
  /// Interior faces: K (periodic) or K - 1 (open); face j is the right face of element j.
  [[nodiscard]] index_t interior_faces() const noexcept { return periodic() ? elements() : elements() - 1; }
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

  /// Boundary condition at the pipe start (side -1) or end (side +1) of an open slab
  /// (non-owning; it must outlive the slab).
  void set_boundary(int side, const boundary* bc) {
    expects(!periodic(), "SystemSlab::set_boundary: the slab is periodic");
    expects(side == -1 || side == 1, "SystemSlab::set_boundary: side = -1 or +1");
    bc_[side < 0 ? 0 : 1] = bc;
    port_[side < 0 ? 0 : 1] = false;
    lin_.valid = false;
  }

  /// Makes the end on `side` a port of a network node (T6 Def 4.1(i), WP-JCT): the end face
  /// is the full flux difference to the outer flux set by set_port_flux(), which the node
  /// computes from its star state q*. Replaces a boundary condition on that side.
  void set_port(int side) {
    expects(!periodic(), "SystemSlab::set_port: the slab is periodic");
    expects(side == -1 || side == 1, "SystemSlab::set_port: side = -1 or +1");
    port_[side < 0 ? 0 : 1] = true;
    bc_[side < 0 ? 0 : 1] = nullptr;
    lin_.valid = false;
  }
  [[nodiscard]] bool is_port(int side) const noexcept { return port_[side < 0 ? 0 : 1]; }
  /// Outer flux f(q*) of a port end at the gt padded tau-nodes, layout [c][k] (m gt values,
  /// in the pipe's own coordinate s). The residual of the end element is affine in it, with
  /// the coefficients of port_flux_coupling(); the linearization does not depend on it.
  void set_port_flux(int side, std::span<const real> F) {
    expects(is_port(side), "SystemSlab::set_port_flux: not a port end");
    expects(F.size() == m * gt, "SystemSlab::set_port_flux: size m (Mt+1)");
    std::copy(F.begin(), F.end(), port_flux_[side < 0 ? 0 : 1].begin());
  }
  /// Coefficient of the outer flux in the end element's residual: d R[c][b][a] / d F[c][k] =
  /// port_flux_coupling(side, a, b, k) (the same for every component c).
  [[nodiscard]] real port_flux_coupling(int side, std::size_t a, std::size_t b, std::size_t k) const {
    const index_t e = side < 0 ? 0 : elements() - 1;
    const real nu = dt_ / ds(e);
    return side < 0 ? -nu * lm_[a] * op().At(b, k) : nu * lp_[a] * op().At(b, k);
  }
  /// The xi-trace of the end element at the pipe start (side -1) or end (+1): tau-series
  /// [c][b] (the `interior` trace of a network node). It is linear in the element unknowns:
  /// trace[c][b] = sum_a (side)^a U_e[c][b][a].
  [[nodiscard]] face_series end_trace(std::span<const real> U, int side) const {
    expects(U.size() == static_cast<std::size_t>(size()), "SystemSlab::end_trace: size");
    const auto K = static_cast<std::size_t>(elements());
    return xi_trace(elem(U, side < 0 ? 0 : K - 1), side);
  }
  /// Values of the tau-series of a face at the gt padded tau-nodes (CGL, descending in tau).
  [[nodiscard]] static const cheb::matrix<gt, n1>& tau_values() { return op().Vt; }
  /// Pi_N^tau W_Mt: from values at the gt padded tau-nodes to degree-N coefficients.
  [[nodiscard]] static const cheb::matrix<n1, gt>& tau_projection() { return op().At; }
  /// Stationary fields at the pipe start (side -1) or end (+1).
  [[nodiscard]] const aux& end_fields(int side) const {
    return side < 0 ? aminus_.front() : aplus_.back();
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
    std::fill(enc_.begin(), enc_.end(), char{0});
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
  /// State u^n at arc length s (s in [s_{1/2}, s_{K+1/2}]).
  [[nodiscard]] state value_at(real sv) const {
    const auto it = std::upper_bound(breaks_.begin() + 1, breaks_.end() - 1, sv);
    const auto e = static_cast<index_t>(it - breaks_.begin() - 1);
    return value(e, std::clamp(2 * (sv - breaks_[static_cast<std::size_t>(e)]) / ds(e) - 1, -1.0, 1.0));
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
    std::fill(enc_.begin(), enc_.end(), char{0});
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
    std::fill(enc_.begin(), enc_.end(), char{0});
    t_ = t0;
  }

  /// Initial guess for the slab (the canonical predictor of D17): u^n extended constantly
  /// in time.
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
    enc_ = flag_;
    t_ += dt_;
  }

  // ---------------------------------------------------------------- subcell fallback
  /// Flags of the residual (1: the element has the subcell FV rows). Constant during a
  /// solve; at least 3 elements are needed when any flag is set.
  [[nodiscard]] std::span<const char> flags() const noexcept { return flag_; }
  void set_flags(std::span<const char> f) {
    expects(f.size() == flag_.size(), "SystemSlab::set_flags: size");
    std::copy(f.begin(), f.end(), flag_.begin());
    any_flag_ = std::any_of(flag_.begin(), flag_.end(), [](char c) { return c != 0; });
    expects(!any_flag_ || elements() >= 3, "SystemSlab::set_flags: subcell rows need at least 3 elements");
    lin_.valid = false;
  }
  [[nodiscard]] bool any_flag() const noexcept { return any_flag_; }
  /// Encoding of the slab-start data: 1 = the element had FV rows in the slab that produced
  /// it. Its trace polynomial is then an encoding of its subcell averages, not admissible
  /// data (L1-D note section 5.1): read it through start_subcells().
  [[nodiscard]] std::span<const char> start_encoding() const noexcept { return enc_; }
  void mark_start_encoding(std::span<const char> enc) {
    expects(enc.size() == enc_.size(), "SystemSlab::mark_start_encoding: size");
    std::copy(enc.begin(), enc.end(), enc_.begin());
  }
  /// Subcell values W[b][a] (component-wise, index b (N+1) + a) of element e of a slab vector.
  [[nodiscard]] std::array<state, nc> subcell_values(std::span<const real> U, index_t e) const {
    std::array<real, nb> W{};
    subcells(U.data() + off(e), W.data());
    std::array<state, nc> out{};
    for (std::size_t c = 0; c < m; ++c)
      for (std::size_t k = 0; k < nc; ++k) out[k][c] = W[c * nc + k];
    return out;
  }
  /// Subcell averages of the slab-start trace of element e.
  [[nodiscard]] std::array<state, n1> start_subcells(index_t e) const {
    return start_sub(static_cast<std::size_t>(e));
  }
  /// Subcell averages of the stationary fields of element e.
  [[nodiscard]] const std::array<aux, n1>& subcell_fields(index_t e) const {
    return asub_.at(static_cast<std::size_t>(e));
  }
  /// Every state the residual evaluates the law at, with its fields: the padded volume grid of
  /// DG elements and the subcell values of FV elements (f(q, a, element, is_subcell)).
  template <class F>
  void for_each_state(std::span<const real> U, F&& f) const {
    for (index_t e = 0; e < elements(); ++e) {
      const auto i = static_cast<std::size_t>(e);
      if (flag_[i] != 0) {
        const auto W = subcell_values(U, e);
        for (std::size_t b = 0; b < n1; ++b)
          for (std::size_t a = 0; a < n1; ++a) f(W[b * n1 + a], asub_[i][a], e, true);
      } else {
        grid Q{};
        to_grid(U.data() + off(e), Q, nullptr);
        for (std::size_t j = 0; j < gt; ++j)
          for (std::size_t k = 0; k < gx; ++k) f(at(Q, j * gx + k), agrid_[i * gx + k], e, false);
      }
    }
  }
  /// Status counts over for_each_state (PLAN.md D19: `extended` is admissible, counted and
  /// reported; `invalid` cannot occur in an accepted slab).
  [[nodiscard]] StatusCounts status_report(std::span<const real> U) const {
    StatusCounts c;
    for_each_state(U, [&](const state& q, const aux& a, index_t, bool) {
      switch (law_.status(q, a)) {
        case eos_status::in_table: ++c.in_table; break;
        case eos_status::extended: ++c.extended; break;
        case eos_status::invalid: ++c.invalid; break;
      }
    });
    return c;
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
  [[nodiscard]] LineShape line_shape() const override { return {elements() >= 3, periodic()}; }
  void line_jacobian(const SlabState& u, index_t self, BlockTridiagonal& T) const override {
    const auto U = u.of(self);
    const index_t K = elements();
    for (index_t e = 0; e < K; ++e) {
      element_jacobian(U, e, T.diag(e));
      if (periodic() || e > 0) element_coupling(U, e, -1, T.lower(e));
      if (periodic() || e + 1 < K) element_coupling(U, e, +1, T.upper(e));
    }
  }
  bool jacobian_times_vector(const SlabState& u, const SlabState& v, index_t self,
                             std::span<real> jv) const override {
    tangent(u.of(self), v.of(self), jv);
    return true;
  }

  /// PLAN.md D17 (ADR 0017, ADR 0054): SlabSystem computes u_scale = 1/U, f_scale = 1/(T
  /// max(B_f/T_f, 100 gamma_n / u^(1/3))) with the shared helper (stdg/solver/scaling.hpp) from these three hooks.
  /// U: per element e and component c, the maximum over the CGL nodes of the slab-start state
  /// u^n of law.magnitude (Euler: A rho (1, c, c^2)), on every coefficient of (e, c).
  bool magnitude(const SlabState& /*u0*/, index_t /*self*/, std::span<real> U) const override {
    expects(U.size() == static_cast<std::size_t>(size()), "SystemSlab::magnitude: size");
    const auto& x = cheb::cgl_nodes<N>();
    for (index_t e = 0; e < elements(); ++e) {
      state mx{};
      if (enc_[static_cast<std::size_t>(e)] != 0) {  // FV-encoded start data: its subcell averages
        const auto w = start_subcells(e);
        for (std::size_t a = 0; a < n1; ++a) {
          const state g = law_.magnitude(w[a], asub_[static_cast<std::size_t>(e)][a]);
          for (std::size_t c = 0; c < m; ++c) mx[c] = std::max(mx[c], std::abs(g[c]));
        }
      }
      for (std::size_t k = 0; k < n1 && enc_[static_cast<std::size_t>(e)] == 0; ++k) {
        const state g = law_.magnitude(value(e, x[k]), fields_at(e, x[k]));
        for (std::size_t c = 0; c < m; ++c) mx[c] = std::max(mx[c], std::abs(g[c]));
      }
      for (std::size_t c = 0; c < m; ++c)
        std::fill_n(U.begin() + static_cast<std::ptrdiff_t>(off(e) + c * nc), nc, mx[c]);
    }
    return true;
  }
  /// Residual fields (ADR 0054): one per law component c, the same in every element (field
  /// = c). Every SystemSlab of the same Law shares them (residual_field_family), so B_f and
  /// T_f are maxima over all elements of all pipes of the law in the solve.
  void residual_fields(std::span<index_t> field) const override {
    for (index_t e = 0; e < elements(); ++e)
      for (std::size_t c = 0; c < m; ++c)
        std::fill_n(field.begin() + static_cast<std::ptrdiff_t>(off(e) + c * nc), nc,
                    static_cast<index_t>(c));
  }
  [[nodiscard]] const void* residual_field_family() const override {
    return &sysdetail::field_family_tag<Law>;
  }
  /// Declared operation count of one residual entry: the law's pointwise count (64 if it
  /// declares none) plus the accumulation chain of the slab's polynomial operations, as in
  /// stdg::euler::element_kernel::operation_count (DCT-I in xi and tau, the xi-derivative,
  /// Pi_N both ways, lifted face and time terms).
  [[nodiscard]] long operation_count() const override { return slab_operation_count; }
  static constexpr long slab_operation_count = [] {
    long n = 64;
    if constexpr (requires { Law::pointwise_operation_count; }) n = Law::pointwise_operation_count;
    return n + static_cast<long>(3 * Mx + 2 * Mt + 2 * N + 6);
  }();

  // ---------------------------------------------------------------- kernels
  /// r <- R(U).
  void residual(std::span<const real> U, std::span<real> r) const {
    check_sizes(U, r);
    if (any_flag_) {
      residual_subcell(U, r);
      return;
    }
    const auto K = static_cast<std::size_t>(elements());
    const auto nfi = static_cast<std::size_t>(interior_faces());
    std::vector<face_series> Dm(nfi), Dp(nfi);  // face j = right face of element j
    for (std::size_t j = 0; j < nfi; ++j) {
      const std::size_t k = (j + 1) % K;
      face_residual(xi_trace(elem(U, j), +1), xi_trace(elem(U, k), -1), aplus_[j], aminus_[k], Dm[j], Dp[j]);
    }
    face_series Ds{}, De{};
    if (!periodic()) {
      Ds = boundary_residual(-1, xi_trace(elem(U, 0), -1));
      De = boundary_residual(+1, xi_trace(elem(U, K - 1), +1));
    }
    std::array<real, nb> V{};
    for (std::size_t i = 0; i < K; ++i) {
      const real* Ui = U.data() + i * nb;
      real* Ri = r.data() + i * nb;
      time_part(Ui, Ri);
      for (std::size_t c = 0; c < m; ++c)
        for (std::size_t b = 0; b < n1; ++b)
          for (std::size_t a = 0; a < n1; ++a)
            Ri[c * nc + b * n1 + a] -= lm_[b] * prev_[i * m * n1 + c * n1 + a];
      volume(i, Ui, V.data());
      add_space(i, Ri, V.data(), right_of(i, Dm, De), left_of(i, Dp, Ds));
    }
  }

  /// Volume term V_i of element i alone (without nu_i), coefficients [c][b][a].
  void volume_term(index_t e, std::span<const real> Ue, std::span<real> V) const {
    expects(Ue.size() == nb && V.size() == nb, "SystemSlab::volume_term: sizes");
    volume(static_cast<std::size_t>(e), Ue.data(), V.data());
  }

  /// The linearization at U (cached: recomputed only when U, t^n, dt or a boundary change).
  [[nodiscard]] const Linearization& linearization(std::span<const real> U) const {
    expects(U.size() == static_cast<std::size_t>(size()), "SystemSlab::linearization: size");
    if (lin_.valid && lin_.t == t_ && lin_.dt == dt_ && std::equal(U.begin(), U.end(), lin_.U.begin(), lin_.U.end()))
      return lin_.L;
    lin_.valid = false;
    const auto K = static_cast<std::size_t>(elements());
    const auto nfi = static_cast<std::size_t>(interior_faces());
    auto& L = lin_.L;
    L.volume.resize(K);
    L.sub.resize(any_flag_ ? K : 0);
    for (std::size_t i = 0; i < K; ++i) {
      if (flag_[i] != 0)
        linearize_fv(i, U.data() + i * nb, L.sub[i]);
      else
        linearize_volume(i, U.data() + i * nb, L.volume[i]);
    }
    L.face.resize(nfi);
    L.mixed.resize(any_flag_ ? nfi : 0);
    for (std::size_t j = 0; j < nfi; ++j) {
      const std::size_t k = (j + 1) % K;
      if (flag_[j] != 0 || flag_[k] != 0)
        linearize_mixed(j, U, L.mixed[j]);
      else
        linearize_face(xi_trace(elem(U, j), +1), xi_trace(elem(U, k), -1), aplus_[j], aminus_[k], L.face[j]);
    }
    if (!periodic()) {
      if (flag_[0] != 0)
        linearize_boundary_fv(-1, U.data(), L.start_fv);
      else
        linearize_boundary(-1, xi_trace(elem(U, 0), -1), L.start);
      if (flag_[K - 1] != 0)
        linearize_boundary_fv(+1, U.data() + (K - 1) * nb, L.end_fv);
      else
        linearize_boundary(+1, xi_trace(elem(U, K - 1), +1), L.end);
    }
    lin_.U.assign(U.begin(), U.end());
    lin_.t = t_;
    lin_.dt = dt_;
    lin_.valid = true;
    return L;
  }

  /// tau-means of the linearization at U (see TauMeanLinearization).
  [[nodiscard]] TauMeanLinearization tau_mean_linearization(std::span<const real> U) const {
    expects(!any_flag_, "SystemSlab::tau_mean_linearization: not defined with subcell rows");
    const Linearization& L = linearization(U);
    const auto& w = cc_weights<Mt>();
    const auto K = static_cast<std::size_t>(elements());
    TauMeanLinearization T;
    T.nu.resize(K);
    T.volume.resize(K);
    constexpr std::size_t r = m * n1;
    for (std::size_t i = 0; i < K; ++i) {
      T.nu[i] = dt_ / ds(static_cast<index_t>(i));
      std::vector<smat<m>> F(gx), G(gx), Gd(gx);
      for (std::size_t k = 0; k < gx; ++k)
        for (std::size_t j = 0; j < gt; ++j) {
          const std::size_t node = j * gx + k;
          for (std::size_t a = 0; a < m; ++a)
            for (std::size_t b = 0; b < m; ++b) {
              F[k][a][b] += 0.5 * w[j] * L.volume[i].F[node][a][b];
              G[k][a][b] += 0.5 * w[j] * L.volume[i].G[node][a][b];
              if constexpr (Law::ncp_uses_dq) Gd[k][a][b] += 0.5 * w[j] * L.volume[i].Gd[node][a][b];
            }
        }
      auto& M = T.volume[i];
      M.assign(r * r, 0.0);
      const auto& o = op();
      for (std::size_t c = 0; c < m; ++c)
        for (std::size_t a = 0; a < n1; ++a) {  // column (c, a)
          for (std::size_t k = 0; k < gx; ++k) {
            svec<m> dq{}, ddq{};
            dq[c] = o.Vx(k, a);
            ddq[c] = o.VDx(k, a);
            const state f = sysdetail::matvec(F[k], dq);
            state h = sysdetail::matvec(G[k], dq);
            if constexpr (Law::ncp_uses_dq) {
              const state hd = sysdetail::matvec(Gd[k], ddq);
              for (std::size_t q = 0; q < m; ++q) h[q] += hd[q];
            }
            for (std::size_t q = 0; q < m; ++q)
              for (std::size_t ii = 0; ii < n1; ++ii)
                M[(q * n1 + ii) * r + c * n1 + a] += o.Ax(ii, k) * f[q] + o.Bx(ii, k) * h[q];
          }
        }
    }
    auto mean = [&](const FaceLinearization& fl) {
      FluctuationJacobian<m> J{};
      for (std::size_t j = 0; j < gt; ++j) {
        const real c = 0.5 * w[j];
        for (std::size_t a = 0; a < m; ++a) {
          J.dm[a] += c * fl.J[j].dm[a];
          J.dp[a] += c * fl.J[j].dp[a];
          for (std::size_t b = 0; b < m; ++b) {
            J.dm_dql[a][b] += c * fl.J[j].dm_dql[a][b];
            J.dm_dqr[a][b] += c * fl.J[j].dm_dqr[a][b];
            J.dp_dql[a][b] += c * fl.J[j].dp_dql[a][b];
            J.dp_dqr[a][b] += c * fl.J[j].dp_dqr[a][b];
          }
        }
      }
      return J;
    };
    for (const auto& fl : L.face) T.face.push_back(mean(fl));
    if (!periodic()) {
      T.start = mean(L.start);
      T.end = mean(L.end);
    }
    return T;
  }

  /// jv <- R'(U) V (exact directional derivative).
  void tangent(std::span<const real> U, std::span<const real> dU, std::span<real> jv) const {
    check_sizes(U, jv);
    expects(dU.size() == U.size(), "SystemSlab::tangent: size");
    const Linearization& L = linearization(U);
    if (any_flag_) {
      for (std::size_t i = 0; i < static_cast<std::size_t>(elements()); ++i) rows_tangent(L, i, dU, jv.data() + i * nb);
      return;
    }
    const auto K = static_cast<std::size_t>(elements());
    const auto nfi = static_cast<std::size_t>(interior_faces());
    std::vector<face_series> dDm(nfi), dDp(nfi);
    for (std::size_t j = 0; j < nfi; ++j)
      face_tangent(L.face[j], xi_trace(elem(dU, j), +1), xi_trace(elem(dU, (j + 1) % K), -1), dDm[j], dDp[j]);
    face_series dDs{}, dDe{};
    if (!periodic()) {
      face_series unused{};
      face_tangent(L.start, face_series{}, xi_trace(elem(dU, 0), -1), unused, dDs);
      face_tangent(L.end, xi_trace(elem(dU, K - 1), +1), face_series{}, dDe, unused);
    }
    std::array<real, nb> dV{};
    for (std::size_t i = 0; i < K; ++i) {
      real* Ji = jv.data() + i * nb;
      time_part(dU.data() + i * nb, Ji);
      volume_tangent(L.volume[i], dU.data() + i * nb, dV.data());
      add_space(i, Ji, dV.data(), right_of(i, dDm, dDe), left_of(i, dDp, dDs));
    }
  }

  /// Exact diagonal block dR_e/dU_e, row-major nb x nb.
  void element_jacobian(std::span<const real> U, index_t e, std::span<real> block) const {
    expects(block.size() == nb * nb, "SystemSlab::element_jacobian: block size");
    const Linearization& L = linearization(U);
    if (any_flag_) {
      subcell_block(L, static_cast<std::size_t>(e), static_cast<std::size_t>(e), block);
      return;
    }
    const auto K = static_cast<std::size_t>(elements());
    const auto i = static_cast<std::size_t>(e);
    const bool has_right = periodic() || i + 1 < K;
    const bool has_left = periodic() || i > 0;
    const FaceLinearization& right = has_right ? L.face[i] : L.end;
    const FaceLinearization& left = has_left ? L.face[(i + K - 1) % K] : L.start;
    const face_series zero{};
    std::array<real, nb> E{}, col{}, dV{};
    for (std::size_t cidx = 0; cidx < nb; ++cidx) {
      E.fill(0);
      E[cidx] = 1;
      time_part(E.data(), col.data());
      volume_tangent(L.volume[i], E.data(), dV.data());
      face_series dDm{}, dDp{}, tmp{};
      face_tangent(right, xi_trace(E, +1), zero, dDm, tmp);
      face_tangent(left, zero, xi_trace(E, -1), tmp, dDp);
      add_space(i, col.data(), dV.data(), dDm, dDp);
      for (std::size_t rr = 0; rr < nb; ++rr) block[rr * nb + cidx] = col[rr];
    }
  }

  /// Exact coupling block dR_e/dU_{e+side} (side = -1 left, +1 right neighbour), row-major
  /// nb x nb. It acts only through the neighbour's face trace (rank <= m (N+1)). For K = 2
  /// (periodic) both sides name the same neighbour and its true block is the sum of the
  /// two. At an open end there is no neighbour: the block is zero.
  void element_coupling(std::span<const real> U, index_t e, int side, std::span<real> block) const {
    expects(block.size() == nb * nb, "SystemSlab::element_coupling: block size");
    expects(side == -1 || side == 1, "SystemSlab::element_coupling: side = +-1");
    std::fill(block.begin(), block.end(), 0.0);
    const auto K = static_cast<std::size_t>(elements());
    const auto i = static_cast<std::size_t>(e);
    if (!periodic() && ((side < 0 && i == 0) || (side > 0 && i + 1 == K))) return;
    const Linearization& L = linearization(U);
    if (any_flag_) {
      subcell_block(L, i, (i + K + static_cast<std::size_t>(side + 2) - 2) % K, block);
      return;
    }
    const real nu = dt_ / ds(e);
    const FaceLinearization& fl = side > 0 ? L.face[i] : L.face[(i + K - 1) % K];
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
  /// sum_i (ds_i/2) int int R_i per component. For every component with B = 0, S = 0 and
  /// N = 0 (T1 C9, Prop 3.4), accept(U) changes totals() by this amount minus the end
  /// fluxes, (dt/2) (Phi_end - Phi_start) from end_flux_integrals() (zero if periodic).
  [[nodiscard]] state residual_totals(std::span<const real> R) const {
    constexpr auto w = cheb::integral_weights<n1>();
    state t{};
    const auto& h = sub().h;
    for (index_t e = 0; e < elements(); ++e)
      for (std::size_t c = 0; c < m; ++c) {
        real v = 0;
        if (flag_[static_cast<std::size_t>(e)] != 0) {  // FV rows: sum_b sum_a h_a R (L1-D Prop. 5.3)
          for (std::size_t b = 0; b < n1; ++b)
            for (std::size_t a = 0; a < n1; ++a) v += h[a] * R[off(e) + c * nc + b * n1 + a];
        } else {
          for (std::size_t b = 0; b < n1; b += 2)
            for (std::size_t a = 0; a < n1; a += 2) v += w[a] * w[b] * R[off(e) + c * nc + b * n1 + a];
        }
        t[c] += 0.5 * ds(e) * v;
      }
    return t;
  }
  /// Component 0 (mass) for dg::march(). march() reports |Delta mass - residual_mass| as its
  /// mass defect, which includes the end fluxes for open ends.
  [[nodiscard]] real mass() const noexcept { return totals()[0]; }
  [[nodiscard]] real residual_mass(std::span<const real> R) const { return residual_totals(R)[0]; }

  /// int_{-1}^{1} Phi dtau of the numerical flux at interior face j (right face of element
  /// j), per component, from the left (Pi f(q_L) + D^-) and from the right (Pi f(q_R) - D^+),
  /// with Pi the representation of the volume flux trace (T1 (H)). They agree where N = 0.
  [[nodiscard]] std::pair<state, state> face_flux_integrals(std::span<const real> U, index_t j) const {
    expects(j >= 0 && j < interior_faces(), "SystemSlab::face_flux_integrals: face index");
    const auto K = static_cast<std::size_t>(elements());
    const auto jj = static_cast<std::size_t>(j);
    const std::size_t kk = (jj + 1) % K;
    expects(flag_[jj] == 0 && flag_[kk] == 0, "SystemSlab::face_flux_integrals: DG|DG faces only");
    const auto tL = xi_trace(elem(U, jj), +1);
    const auto tR = xi_trace(elem(U, kk), -1);
    face_series Dm{}, Dp{};
    face_residual(tL, tR, aplus_[jj], aminus_[kk], Dm, Dp);
    return {flux_integral(tL, aplus_[jj], Dm, +1), flux_integral(tR, aminus_[kk], Dp, -1)};
  }
  /// int Phi dtau at the pipe start and end of an open slab, from the interior side
  /// (start: Pi f(q_in) - D^+; end: Pi f(q_in) + D^-).
  [[nodiscard]] std::pair<state, state> end_flux_integrals(std::span<const real> U) const {
    expects(!periodic(), "SystemSlab::end_flux_integrals: open ends only");
    const auto K = static_cast<std::size_t>(elements());
    expects(flag_[0] == 0 && flag_[K - 1] == 0, "SystemSlab::end_flux_integrals: DG end elements only");
    const auto ts = xi_trace(elem(U, 0), -1);
    const auto te = xi_trace(elem(U, K - 1), +1);
    return {flux_integral(ts, aminus_[0], boundary_residual(-1, ts), -1),
            flux_integral(te, aplus_[K - 1], boundary_residual(+1, te), +1)};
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

  using VolLin = VolumeLinearization;
  using FaceLin = FaceLinearization;

  [[nodiscard]] std::size_t off(index_t e) const noexcept { return static_cast<std::size_t>(e) * nb; }
  [[nodiscard]] std::size_t off1(index_t e) const noexcept { return static_cast<std::size_t>(e) * m * n1; }
  [[nodiscard]] static std::span<const real> elem(std::span<const real> U, std::size_t e) noexcept {
    return U.subspan(e * nb, nb);
  }
  void check_sizes(std::span<const real> U, std::span<real> r) const {
    expects(U.size() == static_cast<std::size_t>(size()) && r.size() == U.size(), "SystemSlab: vector sizes");
  }
  // Face series entering element i from its right (D^-) and left (D^+) face.
  [[nodiscard]] const face_series& right_of(std::size_t i, const std::vector<face_series>& Dm,
                                            const face_series& De) const noexcept {
    return (periodic() || i + 1 < static_cast<std::size_t>(elements())) ? Dm[i] : De;
  }
  [[nodiscard]] const face_series& left_of(std::size_t i, const std::vector<face_series>& Dp,
                                           const face_series& Ds) const noexcept {
    const auto K = static_cast<std::size_t>(elements());
    return (periodic() || i > 0) ? Dp[(i + K - 1) % K] : Ds;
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
    asub_.assign(ne, std::array<aux, n1>{});
    const auto& A = sub().A;
    for (std::size_t e = 0; e < ne; ++e)
      for (std::size_t f = 0; f < na; ++f)
        for (std::size_t a = 0; a < n1; ++a) {
          real v = 0;
          for (std::size_t j = 0; j < n1; ++j) v += A(a, j) * fields_[e][f][j];
          asub_[e][a][f] = v;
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
        if (law_.status(q, a) == eos_status::invalid)
          throw InadmissibleState("SystemSlab: inadmissible state in the volume");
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
        if (law_.status(q, a) == eos_status::invalid)
          throw InadmissibleState("SystemSlab: inadmissible state in the volume");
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
  void face_residual(const face_series& tL, const face_series& tR, const aux& aL, const aux& aR,
                     face_series& Dm, face_series& Dp) const {
    const auto qL = face_values(tL);
    const auto qR = face_values(tR);
    std::array<state, gt> vm{}, vp{};
    for (std::size_t k = 0; k < gt; ++k) {
      const FluctuationPair<m> d = law_.fluctuations(qL[k], qR[k], aL, aR);
      if (!d.valid) throw InadmissibleState("SystemSlab: inadmissible face state");
      vm[k] = d.dm;
      vp[k] = d.dp;
    }
    face_project(vm, Dm);
    face_project(vp, Dp);
  }

  void linearize_face(const face_series& tL, const face_series& tR, const aux& aL, const aux& aR,
                      FaceLin& fl) const {
    const auto qL = face_values(tL);
    const auto qR = face_values(tR);
    fl.J.resize(gt);
    for (std::size_t k = 0; k < gt; ++k) {
      fl.J[k] = law_.fluctuation_jacobian(qL[k], qR[k], aL, aR);
      if (!fl.J[k].valid) throw InadmissibleState("SystemSlab: inadmissible face state");
    }
  }

  [[nodiscard]] BoundaryPoint boundary_point(int side, std::size_t k) const {
    const real tau = cheb::cgl_nodes<Mt>()[k];
    return {side, k, tau, t_ + 0.5 * dt_ * (1 + tau)};
  }
  [[nodiscard]] const boundary& bc(int side) const {
    const boundary* b = bc_[side < 0 ? 0 : 1];
    expects(b != nullptr, "SystemSlab: open end without a boundary condition");
    return *b;
  }

  // D^+ into element 0 (side -1) or D^- into element K-1 (side +1) from the interior trace.
  [[nodiscard]] face_series boundary_residual(int side, const face_series& t) const {
    const auto K = static_cast<std::size_t>(elements());
    const aux& a = side < 0 ? aminus_[0] : aplus_[K - 1];
    const auto q = face_values(t);
    std::array<state, gt> v{};
    if (is_port(side)) {  // T6 Def 4.1(i): full flux difference to the node's f(q*)
      const auto& F = port_flux_[side < 0 ? 0 : 1];
      for (std::size_t k = 0; k < gt; ++k) {
        if (law_.status(q[k], a) == eos_status::invalid) throw InadmissibleState("SystemSlab: inadmissible port trace");
        const state f = law_.flux(q[k], a);
        for (std::size_t c = 0; c < m; ++c) v[k][c] = side < 0 ? f[c] - F[c * gt + k] : F[c * gt + k] - f[c];
      }
      face_series D{};
      face_project(v, D);
      return D;
    }
    for (std::size_t k = 0; k < gt; ++k) {
      const state g = bc(side).ghost(boundary_point(side, k), q[k], a);
      const FluctuationPair<m> d = side < 0 ? law_.fluctuations(g, q[k], a, a) : law_.fluctuations(q[k], g, a, a);
      if (!d.valid) throw InadmissibleState("SystemSlab: inadmissible boundary state");
      v[k] = side < 0 ? d.dp : d.dm;
    }
    face_series D{};
    face_project(v, D);
    return D;
  }

  void linearize_boundary(int side, const face_series& t, FaceLin& fl) const {
    const auto K = static_cast<std::size_t>(elements());
    const aux& a = side < 0 ? aminus_[0] : aplus_[K - 1];
    const auto q = face_values(t);
    fl.J.assign(gt, FluctuationJacobian<m>{});
    if (is_port(side)) {  // d D^+/d q_in = df/dq (start), d D^-/d q_in = -df/dq (end)
      for (std::size_t k = 0; k < gt; ++k) {
        if (law_.status(q[k], a) == eos_status::invalid) throw InadmissibleState("SystemSlab: inadmissible port trace");
        const smat<m> Fq = law_.flux_jacobian(q[k], a);
        for (std::size_t r = 0; r < m; ++r)
          for (std::size_t c = 0; c < m; ++c) {
            if (side < 0) fl.J[k].dp_dqr[r][c] = Fq[r][c];
            else fl.J[k].dm_dql[r][c] = -Fq[r][c];
          }
      }
      return;
    }
    for (std::size_t k = 0; k < gt; ++k) {
      const BoundaryPoint p = boundary_point(side, k);
      const state g = bc(side).ghost(p, q[k], a);
      const smat<m> G = bc(side).ghost_jacobian(p, q[k], a);
      auto& out = fl.J[k];
      if (side < 0) {
        const auto J = law_.fluctuation_jacobian(g, q[k], a, a);
        if (!J.valid) throw InadmissibleState("SystemSlab: inadmissible boundary state");
        out.dp = J.dp;
        out.dp_dqr = J.dp_dqr;
        const smat<m> c = sysdetail::matmul(J.dp_dql, G);
        for (std::size_t r = 0; r < m; ++r)
          for (std::size_t s2 = 0; s2 < m; ++s2) out.dp_dqr[r][s2] += c[r][s2];
      } else {
        const auto J = law_.fluctuation_jacobian(q[k], g, a, a);
        if (!J.valid) throw InadmissibleState("SystemSlab: inadmissible boundary state");
        out.dm = J.dm;
        out.dm_dql = J.dm_dql;
        const smat<m> c = sysdetail::matmul(J.dm_dqr, G);
        for (std::size_t r = 0; r < m; ++r)
          for (std::size_t s2 = 0; s2 < m; ++s2) out.dm_dql[r][s2] += c[r][s2];
      }
    }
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

  // int Phi dtau from one side: Pi f(q) + sign D (sign +1: left state with D^-; -1: right
  // state with D^+).
  [[nodiscard]] state flux_integral(const face_series& t, const aux& a, const face_series& D, int sign) const {
    const auto q = face_values(t);
    std::array<state, gt> f{};
    for (std::size_t k = 0; k < gt; ++k) f[k] = law_.flux(q[k], a);
    face_series P{};
    face_project(f, P);
    constexpr auto w = cheb::integral_weights<n1>();
    state r{};
    for (std::size_t c = 0; c < m; ++c)
      for (std::size_t b = 0; b < n1; ++b) r[c] += w[b] * (P[c * n1 + b] + sign * D[c * n1 + b]);
    return r;
  }

  // ------------------------------------------------ subcell fallback (flagged elements)
  struct SubOps {
    cheb::matrix<n1, n1> A{};  ///< coefficients -> subcell averages
    cheb::matrix<n1, n1> E{};  ///< coefficients -> values at the upper subcell edges (time levels)
    cheb::matrix<n1, n1> P{};  ///< subcell-constant values -> L2 projection onto P_N
    std::array<real, n1> h{};  ///< subcell sizes
    std::array<real, N + 2> edges{};
  };
  static const SubOps& sub() {
    static const SubOps o = [] {
      SubOps r;
      r.A = cheb::subcell_average_matrix<N>();
      r.E = cheb::subcell_level_matrix<N>();
      r.P = cheb::subcell_constant_projection_matrix<N>();
      r.h = cheb::subcell_sizes<N>();
      r.edges = cheb::subcell_edges<N>();
      return r;
    }();
    return o;
  }
  using sub_states = std::array<state, n1>;

  // W[c][b][a] = sum_{k,j} E(b,k) A(a,j) U[c][k][j].
  static void subcells(const real* Ue, real* W) noexcept {
    const auto& o = sub();
    for (std::size_t c = 0; c < m; ++c) {
      std::array<real, nc> t{};
      for (std::size_t k = 0; k < n1; ++k)
        for (std::size_t a = 0; a < n1; ++a) {
          real v = 0;
          for (std::size_t j = 0; j < n1; ++j) v += o.A(a, j) * Ue[c * nc + k * n1 + j];
          t[k * n1 + a] = v;
        }
      for (std::size_t b = 0; b < n1; ++b)
        for (std::size_t a = 0; a < n1; ++a) {
          real v = 0;
          for (std::size_t k = 0; k < n1; ++k) v += o.E(b, k) * t[k * n1 + a];
          W[c * nc + b * n1 + a] = v;
        }
    }
  }
  [[nodiscard]] sub_states start_sub(std::size_t e) const noexcept {
    const auto& A = sub().A;
    sub_states w{};
    for (std::size_t a = 0; a < n1; ++a)
      for (std::size_t c = 0; c < m; ++c) {
        real v = 0;
        for (std::size_t j = 0; j < n1; ++j) v += A(a, j) * prev_[e * m * n1 + c * n1 + j];
        w[a][c] = v;
      }
    return w;
  }
  // States of element e at its face `side` per tau-subcell b (linear in Ue): FV element: its
  // boundary subcell value W[b][0 or N]; DG element: the exact tau-subcell average of its trace.
  [[nodiscard]] sub_states side_states(std::size_t e, int side, const real* Ue) const noexcept {
    sub_states out{};
    if (flag_[e] != 0) {
      std::array<real, nb> W{};
      subcells(Ue, W.data());
      const std::size_t a = side > 0 ? N : 0;
      for (std::size_t b = 0; b < n1; ++b)
        for (std::size_t c = 0; c < m; ++c) out[b][c] = W[c * nc + b * n1 + a];
    } else {
      const auto t = xi_trace(std::span<const real>(Ue, nb), side);
      const auto& A = sub().A;
      for (std::size_t b = 0; b < n1; ++b)
        for (std::size_t c = 0; c < m; ++c) {
          real v = 0;
          for (std::size_t k = 0; k < n1; ++k) v += A(b, k) * t[c * n1 + k];
          out[b][c] = v;
        }
    }
    return out;
  }
  [[nodiscard]] const aux& side_fields(std::size_t e, int side) const noexcept {
    if (flag_[e] != 0) return asub_[e][side > 0 ? N : 0];
    return side > 0 ? aplus_[e] : aminus_[e];
  }
  // P of per-tau-subcell values [b][c] -> tau-series [c][i].
  static face_series subcell_project(const sub_states& g) noexcept {
    const auto& P = sub().P;
    face_series out{};
    for (std::size_t c = 0; c < m; ++c)
      for (std::size_t i = 0; i < n1; ++i) {
        real v = 0;
        for (std::size_t b = 0; b < n1; ++b) v += P(i, b) * g[b][c];
        out[c * n1 + i] = v;
      }
    return out;
  }
  // Pi_N^tau I_Mt f(q(tau)) of a DG face trace.
  [[nodiscard]] face_series trace_flux(const face_series& t, const aux& a) const {
    const auto q = face_values(t);
    std::array<state, gt> f{};
    for (std::size_t k = 0; k < gt; ++k) f[k] = law_.flux(q[k], a);
    face_series P{};
    face_project(f, P);
    return P;
  }
  void check_state(const state& q, const aux& a) const {
    if (law_.status(q, a) == eos_status::invalid)
      throw InadmissibleState("SystemSlab: inadmissible subcell state");
  }

  /// Result of a face with an FV side: D^-+ per tau-subcell (for FV sides) and the projected
  /// series of the DG sides.
  struct MixedFace {
    sub_states dm{}, dp{};
    face_series Dm{}, Dp{};
  };
  void mixed_face(std::size_t j, std::span<const real> U, MixedFace& out) const {
    const auto K = static_cast<std::size_t>(elements());
    const std::size_t e = j, k = (j + 1) % K;
    const real* Ue = U.data() + e * nb;
    const real* Uk = U.data() + k * nb;
    const sub_states L = side_states(e, +1, Ue), R = side_states(k, -1, Uk);
    const aux& aL = side_fields(e, +1);
    const aux& aR = side_fields(k, -1);
    for (std::size_t b = 0; b < n1; ++b) {
      const FluctuationPair<m> d = law_.fluctuations(L[b], R[b], aL, aR);
      if (!d.valid) throw InadmissibleState("SystemSlab: inadmissible subcell face state");
      out.dm[b] = d.dm;
      out.dp[b] = d.dp;
    }
    if (flag_[e] == 0) {
      sub_states g{};
      for (std::size_t b = 0; b < n1; ++b) {
        const state f = law_.flux(L[b], aL);
        for (std::size_t c = 0; c < m; ++c) g[b][c] = f[c] + out.dm[b][c];
      }
      const face_series Pg = subcell_project(g);
      const face_series Pf = trace_flux(xi_trace(elem(U, e), +1), aL);
      for (std::size_t i = 0; i < nf; ++i) out.Dm[i] = Pg[i] - Pf[i];
    }
    if (flag_[k] == 0) {
      sub_states g{};
      for (std::size_t b = 0; b < n1; ++b) {
        const state f = law_.flux(R[b], aR);
        for (std::size_t c = 0; c < m; ++c) g[b][c] = f[c] - out.dp[b][c];
      }
      const face_series Pg = subcell_project(g);
      const face_series Pf = trace_flux(xi_trace(elem(U, k), -1), aR);
      for (std::size_t i = 0; i < nf; ++i) out.Dp[i] = Pf[i] - Pg[i];
    }
  }
  [[nodiscard]] BoundaryPoint subcell_boundary_point(int side, std::size_t b) const {
    const real tau = sub().edges[b + 1];  // time level of the FV rows
    return {side, b, tau, t_ + 0.5 * dt_ * (1 + tau)};
  }
  // D^+ into an FV first element (side -1) or D^- into an FV last element, per tau-subcell.
  [[nodiscard]] sub_states boundary_fv(int side, const real* Ue) const {
    const auto K = static_cast<std::size_t>(elements());
    const std::size_t e = side < 0 ? 0 : K - 1;
    const sub_states q = side_states(e, side, Ue);
    const aux& a = side_fields(e, side);
    sub_states v{};
    for (std::size_t b = 0; b < n1; ++b) {
      const state g = bc(side).ghost(subcell_boundary_point(side, b), q[b], a);
      const FluctuationPair<m> d = side < 0 ? law_.fluctuations(g, q[b], a, a) : law_.fluctuations(q[b], g, a, a);
      if (!d.valid) throw InadmissibleState("SystemSlab: inadmissible boundary state");
      v[b] = side < 0 ? d.dp : d.dm;
    }
    return v;
  }

  // FV rows of element i from its D^- at the right face and D^+ at the left face.
  void fv_rows(std::size_t i, const real* Ui, const sub_states& Dright, const sub_states& Dleft, real* Ri) const {
    std::array<real, nb> W{};
    subcells(Ui, W.data());
    const sub_states Ws = start_sub(i);
    const auto& o = sub();
    const real nu = dt_ / ds(static_cast<index_t>(i));
    [[maybe_unused]] const real half = 0.5 * ds(static_cast<index_t>(i));
    const auto& ab = asub_[i];
    for (std::size_t b = 0; b < n1; ++b) {
      sub_states q{}, right{}, left{};
      for (std::size_t a = 0; a < n1; ++a) {
        for (std::size_t c = 0; c < m; ++c) q[a][c] = W[c * nc + b * n1 + a];
        check_state(q[a], ab[a]);
      }
      for (std::size_t a = 0; a < N; ++a) {
        const FluctuationPair<m> d = law_.fluctuations(q[a], q[a + 1], ab[a], ab[a + 1]);
        if (!d.valid) throw InadmissibleState("SystemSlab: inadmissible subcell state");
        right[a] = d.dm;
        left[a + 1] = d.dp;
      }
      right[N] = Dright[b];
      left[0] = Dleft[b];
      for (std::size_t a = 0; a < n1; ++a) {
        state src{};
        if constexpr (Law::has_source) src = law_.source(q[a], ab[a]);
        const real g = nu * o.h[b] / o.h[a];
        for (std::size_t c = 0; c < m; ++c) {
          const real prev = b > 0 ? W[c * nc + (b - 1) * n1 + a] : Ws[a][c];
          Ri[c * nc + b * n1 + a] = W[c * nc + b * n1 + a] - prev + g * (right[a][c] + left[a][c]) -
                                    nu * half * o.h[b] * src[c];
        }
      }
    }
  }

  void residual_subcell(std::span<const real> U, std::span<real> r) const {
    const auto K = static_cast<std::size_t>(elements());
    const auto nfi = static_cast<std::size_t>(interior_faces());
    std::vector<face_series> Dm(nfi), Dp(nfi);
    std::vector<sub_states> Fm(nfi), Fp(nfi);
    for (std::size_t j = 0; j < nfi; ++j) {
      const std::size_t k = (j + 1) % K;
      if (flag_[j] == 0 && flag_[k] == 0) {
        face_residual(xi_trace(elem(U, j), +1), xi_trace(elem(U, k), -1), aplus_[j], aminus_[k], Dm[j], Dp[j]);
      } else {
        MixedFace mf;
        mixed_face(j, U, mf);
        Dm[j] = mf.Dm;
        Dp[j] = mf.Dp;
        Fm[j] = mf.dm;
        Fp[j] = mf.dp;
      }
    }
    face_series Ds{}, De{};
    sub_states Fs{}, Fe{};
    if (!periodic()) {
      if (flag_[0] != 0)
        Fs = boundary_fv(-1, U.data());
      else
        Ds = boundary_residual(-1, xi_trace(elem(U, 0), -1));
      if (flag_[K - 1] != 0)
        Fe = boundary_fv(+1, U.data() + (K - 1) * nb);
      else
        De = boundary_residual(+1, xi_trace(elem(U, K - 1), +1));
    }
    std::array<real, nb> V{};
    for (std::size_t i = 0; i < K; ++i) {
      const real* Ui = U.data() + i * nb;
      real* Ri = r.data() + i * nb;
      const bool has_right = periodic() || i + 1 < K;
      const bool has_left = periodic() || i > 0;
      if (flag_[i] != 0) {
        fv_rows(i, Ui, has_right ? Fm[i] : Fe, has_left ? Fp[(i + K - 1) % K] : Fs, Ri);
        continue;
      }
      time_part(Ui, Ri);
      for (std::size_t c = 0; c < m; ++c)
        for (std::size_t b = 0; b < n1; ++b)
          for (std::size_t a = 0; a < n1; ++a)
            Ri[c * nc + b * n1 + a] -= lm_[b] * prev_[i * m * n1 + c * n1 + a];
      volume(i, Ui, V.data());
      add_space(i, Ri, V.data(), right_of(i, Dm, De), left_of(i, Dp, Ds));
    }
  }

  // ------------------------------------------------ subcell linearization and tangent
  void linearize_fv(std::size_t i, const real* Ui, SubcellLinearization& sl) const {
    std::array<real, nb> W{};
    subcells(Ui, W.data());
    const auto& ab = asub_[i];
    sl.S.assign(nc, smat<m>{});
    sl.F.assign(n1 * N, FluctuationJacobian<m>{});
    for (std::size_t b = 0; b < n1; ++b) {
      sub_states q{};
      for (std::size_t a = 0; a < n1; ++a) {
        for (std::size_t c = 0; c < m; ++c) q[a][c] = W[c * nc + b * n1 + a];
        check_state(q[a], ab[a]);
        if constexpr (Law::has_source) sl.S[b * n1 + a] = law_.source_jacobian(q[a], ab[a]);
      }
      for (std::size_t a = 0; a < N; ++a) {
        sl.F[b * N + a] = law_.fluctuation_jacobian(q[a], q[a + 1], ab[a], ab[a + 1]);
        if (!sl.F[b * N + a].valid) throw InadmissibleState("SystemSlab: inadmissible subcell state");
      }
    }
  }
  void linearize_mixed(std::size_t j, std::span<const real> U, MixedFaceLinearization& ml) const {
    const auto K = static_cast<std::size_t>(elements());
    const std::size_t e = j, k = (j + 1) % K;
    const sub_states L = side_states(e, +1, U.data() + e * nb), R = side_states(k, -1, U.data() + k * nb);
    const aux& aL = side_fields(e, +1);
    const aux& aR = side_fields(k, -1);
    for (std::size_t b = 0; b < n1; ++b) {
      ml.J[b] = law_.fluctuation_jacobian(L[b], R[b], aL, aR);
      if (!ml.J[b].valid) throw InadmissibleState("SystemSlab: inadmissible subcell face state");
      if (flag_[e] == 0) ml.fL[b] = law_.flux_jacobian(L[b], aL);
      if (flag_[k] == 0) ml.fR[b] = law_.flux_jacobian(R[b], aR);
    }
  }
  void linearize_boundary_fv(int side, const real* Ue, MixedFaceLinearization& ml) const {
    const auto K = static_cast<std::size_t>(elements());
    const std::size_t e = side < 0 ? 0 : K - 1;
    const sub_states q = side_states(e, side, Ue);
    const aux& a = side_fields(e, side);
    for (std::size_t b = 0; b < n1; ++b) {
      const BoundaryPoint p = subcell_boundary_point(side, b);
      const state g = bc(side).ghost(p, q[b], a);
      const smat<m> G = bc(side).ghost_jacobian(p, q[b], a);
      FluctuationJacobian<m> out{};
      if (side < 0) {
        const auto J = law_.fluctuation_jacobian(g, q[b], a, a);
        if (!J.valid) throw InadmissibleState("SystemSlab: inadmissible boundary state");
        out.dp = J.dp;
        out.dp_dqr = J.dp_dqr;
        const smat<m> c = sysdetail::matmul(J.dp_dql, G);
        for (std::size_t r = 0; r < m; ++r)
          for (std::size_t s2 = 0; s2 < m; ++s2) out.dp_dqr[r][s2] += c[r][s2];
      } else {
        const auto J = law_.fluctuation_jacobian(q[b], g, a, a);
        if (!J.valid) throw InadmissibleState("SystemSlab: inadmissible boundary state");
        out.dm = J.dm;
        out.dm_dql = J.dm_dql;
        const smat<m> c = sysdetail::matmul(J.dm_dqr, G);
        for (std::size_t r = 0; r < m; ++r)
          for (std::size_t s2 = 0; s2 < m; ++s2) out.dm_dql[r][s2] += c[r][s2];
      }
      ml.J[b] = out;
    }
  }

  // Derivative of a face with an FV side for perturbations dUe (left element) and dUk
  // (right element) (nullptr: zero).
  void mixed_face_tangent(const Linearization& L, std::size_t j, const real* dUe, const real* dUk,
                          MixedFace& out) const {
    const auto K = static_cast<std::size_t>(elements());
    const std::size_t e = j, k = (j + 1) % K;
    const MixedFaceLinearization& ml = L.mixed[j];
    const std::array<real, nb> zero{};
    const real* pe = dUe != nullptr ? dUe : zero.data();
    const real* pk = dUk != nullptr ? dUk : zero.data();
    const sub_states dL = side_states(e, +1, pe), dR = side_states(k, -1, pk);
    for (std::size_t b = 0; b < n1; ++b) {
      const auto& J = ml.J[b];
      const state a1 = sysdetail::matvec(J.dm_dql, dL[b]), a2 = sysdetail::matvec(J.dm_dqr, dR[b]);
      const state b1 = sysdetail::matvec(J.dp_dql, dL[b]), b2 = sysdetail::matvec(J.dp_dqr, dR[b]);
      for (std::size_t c = 0; c < m; ++c) {
        out.dm[b][c] = a1[c] + a2[c];
        out.dp[b][c] = b1[c] + b2[c];
      }
    }
    if (flag_[e] == 0) {
      sub_states g{};
      for (std::size_t b = 0; b < n1; ++b) {
        const state f = sysdetail::matvec(ml.fL[b], dL[b]);
        for (std::size_t c = 0; c < m; ++c) g[b][c] = f[c] + out.dm[b][c];
      }
      const face_series Pg = subcell_project(g);
      const face_series Pf = trace_flux_tangent(L.volume[e], 0, xi_trace(std::span<const real>(pe, nb), +1));
      for (std::size_t i = 0; i < nf; ++i) out.Dm[i] = Pg[i] - Pf[i];
    }
    if (flag_[k] == 0) {
      sub_states g{};
      for (std::size_t b = 0; b < n1; ++b) {
        const state f = sysdetail::matvec(ml.fR[b], dR[b]);
        for (std::size_t c = 0; c < m; ++c) g[b][c] = f[c] - out.dp[b][c];
      }
      const face_series Pg = subcell_project(g);
      const face_series Pf = trace_flux_tangent(L.volume[k], gx - 1, xi_trace(std::span<const real>(pk, nb), -1));
      for (std::size_t i = 0; i < nf; ++i) out.Dp[i] = Pf[i] - Pg[i];
    }
  }
  // Pi_N^tau of df/dq dq at the face tau-nodes of a DG element, with df/dq from its volume
  // linearization at xi-node kx (0: xi = +1, gx - 1: xi = -1; CGL nodes are descending).
  static face_series trace_flux_tangent(const VolLin& vl, std::size_t kx, const face_series& dt) {
    const auto dq = face_values(dt);
    std::array<state, gt> f{};
    for (std::size_t k = 0; k < gt; ++k) f[k] = sysdetail::matvec(vl.F[k * gx + kx], dq[k]);
    face_series P{};
    face_project(f, P);
    return P;
  }
  [[nodiscard]] sub_states boundary_fv_tangent(const MixedFaceLinearization& ml, int side, std::size_t e,
                                               const real* dUe) const {
    const sub_states dq = side_states(e, side, dUe);
    sub_states v{};
    for (std::size_t b = 0; b < n1; ++b)
      v[b] = side < 0 ? sysdetail::matvec(ml.J[b].dp_dqr, dq[b]) : sysdetail::matvec(ml.J[b].dm_dql, dq[b]);
    return v;
  }
  void fv_rows_tangent(std::size_t i, const SubcellLinearization& sl, const real* dUi, const sub_states& dDright,
                       const sub_states& dDleft, real* out) const {
    std::array<real, nb> dW{};
    subcells(dUi, dW.data());
    const auto& o = sub();
    const real nu = dt_ / ds(static_cast<index_t>(i));
    [[maybe_unused]] const real half = 0.5 * ds(static_cast<index_t>(i));
    for (std::size_t b = 0; b < n1; ++b) {
      sub_states dq{}, right{}, left{};
      for (std::size_t a = 0; a < n1; ++a)
        for (std::size_t c = 0; c < m; ++c) dq[a][c] = dW[c * nc + b * n1 + a];
      for (std::size_t a = 0; a < N; ++a) {
        const auto& J = sl.F[b * N + a];
        const state a1 = sysdetail::matvec(J.dm_dql, dq[a]), a2 = sysdetail::matvec(J.dm_dqr, dq[a + 1]);
        const state b1 = sysdetail::matvec(J.dp_dql, dq[a]), b2 = sysdetail::matvec(J.dp_dqr, dq[a + 1]);
        for (std::size_t c = 0; c < m; ++c) {
          right[a][c] = a1[c] + a2[c];
          left[a + 1][c] = b1[c] + b2[c];
        }
      }
      right[N] = dDright[b];
      left[0] = dDleft[b];
      for (std::size_t a = 0; a < n1; ++a) {
        state src{};
        if constexpr (Law::has_source) src = sysdetail::matvec(sl.S[b * n1 + a], dq[a]);
        const real g = nu * o.h[b] / o.h[a];
        for (std::size_t c = 0; c < m; ++c) {
          const real prev = b > 0 ? dW[c * nc + (b - 1) * n1 + a] : 0.0;
          out[c * nc + b * n1 + a] = dW[c * nc + b * n1 + a] - prev + g * (right[a][c] + left[a][c]) -
                                     nu * half * o.h[b] * src[c];
        }
      }
    }
  }
  // Rows of element i of R'(U) dU, any flag pattern (dU read only on i and its neighbours).
  void rows_tangent(const Linearization& L, std::size_t i, std::span<const real> dU, real* out) const {
    const auto K = static_cast<std::size_t>(elements());
    const bool has_right = periodic() || i + 1 < K;
    const bool has_left = periodic() || i > 0;
    const std::size_t r = (i + 1) % K, l = (i + K - 1) % K;
    const real* dUi = dU.data() + i * nb;
    const real* dUr = has_right ? dU.data() + r * nb : nullptr;
    const real* dUl = has_left ? dU.data() + l * nb : nullptr;
    const std::span<const real> si(dUi, nb);
    if (flag_[i] == 0) {
      time_part(dUi, out);
      std::array<real, nb> dV{};
      volume_tangent(L.volume[i], dUi, dV.data());
      face_series dDm{}, dDp{}, unused{};
      const face_series zero{};
      if (!has_right) {
        face_tangent(L.end, xi_trace(si, +1), zero, dDm, unused);
      } else if (flag_[r] == 0) {
        face_tangent(L.face[i], xi_trace(si, +1), xi_trace(std::span<const real>(dUr, nb), -1), dDm, unused);
      } else {
        MixedFace mf;
        mixed_face_tangent(L, i, dUi, dUr, mf);
        dDm = mf.Dm;
      }
      if (!has_left) {
        face_tangent(L.start, zero, xi_trace(si, -1), unused, dDp);
      } else if (flag_[l] == 0) {
        face_tangent(L.face[l], xi_trace(std::span<const real>(dUl, nb), +1), xi_trace(si, -1), unused, dDp);
      } else {
        MixedFace mf;
        mixed_face_tangent(L, l, dUl, dUi, mf);
        dDp = mf.Dp;
      }
      add_space(i, out, dV.data(), dDm, dDp);
      return;
    }
    sub_states dR{}, dLt{};
    if (!has_right) {
      dR = boundary_fv_tangent(L.end_fv, +1, i, dUi);
    } else {
      MixedFace mf;
      mixed_face_tangent(L, i, dUi, dUr, mf);
      dR = mf.dm;
    }
    if (!has_left) {
      dLt = boundary_fv_tangent(L.start_fv, -1, i, dUi);
    } else {
      MixedFace mf;
      mixed_face_tangent(L, l, dUl, dUi, mf);
      dLt = mf.dp;
    }
    fv_rows_tangent(i, L.sub[i], dUi, dR, dLt, out);
  }
  // Block d R_i / d U_col (col = i or a neighbour), row-major nb x nb.
  void subcell_block(const Linearization& L, std::size_t i, std::size_t col, std::span<real> block) const {
    std::vector<real> E(static_cast<std::size_t>(size()), 0.0);
    std::array<real, nb> out{};
    for (std::size_t cidx = 0; cidx < nb; ++cidx) {
      E[col * nb + cidx] = 1;
      rows_tangent(L, i, E, out.data());
      E[col * nb + cidx] = 0;
      for (std::size_t rr = 0; rr < nb; ++rr) block[rr * nb + cidx] = out[rr];
    }
  }

  struct Cache {
    bool valid = false;
    std::vector<real> U;
    real t = 0, dt = 0;
    Linearization L;
  };

  Law law_;
  std::vector<char> flag_, enc_;  ///< subcell flags of the residual; encoding of the slab start
  bool any_flag_ = false;
  std::vector<std::array<aux, n1>> asub_;  ///< subcell averages of the stationary fields
  std::vector<real> breaks_;
  std::vector<aux_series> fields_;
  Ends ends_;
  std::vector<aux> agrid_, dagrid_;  ///< stationary fields and their xi-derivatives on the xi-grid
  std::vector<aux> aplus_, aminus_;  ///< ... at xi = +1, -1
  std::array<real, n1> lp_{}, lm_{};
  std::array<const boundary*, 2> bc_{nullptr, nullptr};  ///< open ends: start, end
  std::array<bool, 2> port_{false, false};                ///< open ends that are node ports
  std::array<std::array<real, m * gt>, 2> port_flux_{};    ///< f(q*) of the port ends, [c][k]
  std::vector<real> prev_;
  real dt_ = 1.0;
  real t_ = 0.0;
  mutable Cache lin_;
};

}  // namespace stdg::dg
