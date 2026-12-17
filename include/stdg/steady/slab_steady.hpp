#pragma once
// SteadySystem of one space-time DG pipe (dg::SystemSlab). WP-SS (issue #88).
//
// T8 Prop. 2.1(a) (R1): for the constant predictor U = e_0 (x) w with u^prev = w, the slab
// residual is (dt/2) G(w) in the T_0 rows (tau-degree 0) and zero elsewhere. With dt = 2 the
// T_0 rows are G(w) itself, so the steady residual comes from the slab kernels with no second
// physics code path. The time part of those rows is L_tau(0,0) w - l^-_0 w, which vanishes
// exactly because L_tau(0,0) and l^-_0 are the same double (checked in the constructor).
//
// Unknown layout: w = the slab trace, xi coefficients [e][c][a] (block size m (N+1) per
// element). Jacobian: dG/dw = (dR/dU restricted to the T_0 rows and T_0 columns) - l^-_0 I,
// because U = e_0 (x) w and u^prev = w both depend on w (T8 Prop. 2.2 at a tau-constant
// state). It is assembled exactly from the slab's element and coupling blocks into one
// BlockLine of the network matrix (dense couplings), periodic if the slab is.
//
// Parameters: the slab's law reads them from storage that `set_parameters` writes; the column
// dG/dtheta_k is the T_0 rows of the residual of a slab whose law is the derivative of the
// source with respect to theta_k (slab_parameter_column), again through the slab kernels.

#include <algorithm>
#include <cstddef>
#include <functional>
#include <span>
#include <utility>
#include <vector>

#include "stdg/cheb/cheb.hpp"
#include "stdg/core.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/steady/system.hpp"

namespace stdg::steady {

/// col <- dG/dtheta_k at w (the caller has applied theta to every law).
using ParameterColumn = std::function<void(std::span<const real> w, std::span<real> col)>;

namespace detail {

/// U <- e_0 (x) w in the slab layout [e][c][b][a] from w in [e][c][a].
template <class Slab>
void expand_constant(std::span<const real> w, std::span<real> U) {
  constexpr std::size_t m = Slab::m, n1 = Slab::n1, nc = Slab::nc, nb = Slab::nb;
  std::fill(U.begin(), U.end(), 0.0);
  const std::size_t K = w.size() / (m * n1);
  for (std::size_t e = 0; e < K; ++e)
    for (std::size_t c = 0; c < m; ++c)
      for (std::size_t a = 0; a < n1; ++a) U[e * nb + c * nc + a] = w[(e * m + c) * n1 + a];
}

/// out <- T_0 rows of R (slab layout) in the steady layout.
template <class Slab>
void t0_rows(std::span<const real> R, std::span<real> out) {
  constexpr std::size_t m = Slab::m, n1 = Slab::n1, nc = Slab::nc, nb = Slab::nb;
  const std::size_t K = out.size() / (m * n1);
  for (std::size_t e = 0; e < K; ++e)
    for (std::size_t c = 0; c < m; ++c)
      for (std::size_t a = 0; a < n1; ++a) out[(e * m + c) * n1 + a] = R[e * nb + c * nc + a];
}

/// T_0 rows of the slab residual at U = e_0 (x) w, u^prev = w, dt = 2: the steady residual
/// of the slab's law (T8 Prop. 2.1(a)). The slab's dt and trace are changed.
template <class Slab>
void steady_rows(Slab& slab, std::span<const real> w, std::span<real> out) {
  slab.set_dt(2.0);
  slab.set_trace(w, slab.time());
  std::vector<real> U(static_cast<std::size_t>(slab.size())), R(U.size());
  expand_constant<Slab>(w, U);
  slab.residual(U, R);
  t0_rows<Slab>(R, out);
}

}  // namespace detail

/// Parameter column from a slab of the same mesh whose law has the derivative of the source
/// with respect to one parameter as its only term (flux, fluctuations and non-conservative
/// product zero). `dslab` must outlive the returned function.
template <class DSlab>
[[nodiscard]] ParameterColumn slab_parameter_column(DSlab& dslab) {
  return [&dslab](std::span<const real> w, std::span<real> col) { detail::steady_rows(dslab, w, col); };
}

template <class Slab>
class SlabSteady final : public SteadySystem {
public:
  static constexpr std::size_t m = Slab::m, n1 = Slab::n1, nc = Slab::nc, nb = Slab::nb;
  static constexpr std::size_t bs = m * n1;  ///< steady unknowns per element

  /// `slab` must outlive this object; its dt and trace are overwritten by every evaluation.
  /// `set_parameters` writes theta where the slab's law (and the derivative slabs' laws) read
  /// it; `columns[k]` gives dG/dtheta_k.
  explicit SlabSteady(Slab& slab, std::function<void(std::span<const real>)> set_parameters = {},
                      std::vector<ParameterColumn> columns = {})
      : slab_(slab), set_(std::move(set_parameters)), cols_(std::move(columns)) {
    // The time part of the T_0 rows cancels exactly only if L_tau(0,0) == l^-_0 (D(0,0) = 0).
    expects(cheb::time_dg_operator<Slab::n1 - 1>()(0, 0) == cheb::lift_minus<Slab::n1 - 1>()[0],
            "SlabSteady: L_tau(0,0) must equal l^-_0");
    expects(!slab_.periodic() || slab_.elements() >= 3, "SlabSteady: a periodic pipe needs K >= 3");
  }

  [[nodiscard]] Slab& slab() const noexcept { return slab_; }
  [[nodiscard]] index_t elements() const noexcept { return slab_.elements(); }
  [[nodiscard]] index_t size() const override { return slab_.elements() * static_cast<index_t>(bs); }
  [[nodiscard]] index_t parameters() const override { return static_cast<index_t>(cols_.size()); }

  [[nodiscard]] precond::NetworkStructure structure() const override {
    precond::NetworkStructure s;
    s.pipes.push_back({slab_.elements(), static_cast<index_t>(bs), -1, slab_.periodic()});
    return s;
  }

  /// Load w as the slab's trace (u^n) without changing its time: after this the slab's
  /// diagnostics (value, totals, ...) describe w.
  void load(std::span<const real> w) const { slab_.set_trace(w, slab_.time()); }

  void residual(std::span<const real> w, std::span<const real> theta, std::span<real> G) const override {
    check(w, G.size());
    apply(theta);
    detail::steady_rows(slab_, w, G);
  }

  void jacobian(std::span<const real> w, std::span<const real> theta,
                precond::NetworkMatrix& M) const override {
    check(w, w.size());
    apply(theta);
    slab_.set_dt(2.0);
    slab_.set_trace(w, slab_.time());
    std::vector<real> U(static_cast<std::size_t>(slab_.size()));
    detail::expand_constant<Slab>(w, U);
    const real l0 = cheb::lift_minus<Slab::n1 - 1>()[0];
    std::vector<real> blk(nb * nb);
    precond::BlockLine& L = M.pipe(0);
    const index_t K = slab_.elements();
    auto restrict = [&](std::span<real> out, bool diag) {
      for (std::size_t c = 0; c < m; ++c)
        for (std::size_t a = 0; a < n1; ++a)
          for (std::size_t c2 = 0; c2 < m; ++c2)
            for (std::size_t a2 = 0; a2 < n1; ++a2)
              out[(c * n1 + a) * bs + c2 * n1 + a2] = blk[(c * nc + a) * nb + c2 * nc + a2];
      if (diag)
        for (std::size_t i = 0; i < bs; ++i) out[i * bs + i] -= l0;
    };
    auto dense_coupling = [&](precond::LowRank& C) {
      expects(C.rank() == static_cast<index_t>(bs), "SlabSteady: dense couplings expected");
      auto Lf = C.left();
      std::fill(Lf.begin(), Lf.end(), 0.0);
      for (std::size_t i = 0; i < bs; ++i) Lf[i * bs + i] = 1.0;
      restrict(C.right(), false);
    };
    for (index_t e = 0; e < K; ++e) {
      std::fill(blk.begin(), blk.end(), 0.0);
      slab_.element_jacobian(U, e, blk);
      restrict(L.diag(e), true);
      if (slab_.periodic() || e > 0) {
        std::fill(blk.begin(), blk.end(), 0.0);
        slab_.element_coupling(U, e, -1, blk);
        dense_coupling(L.lower(e));
      }
      if (slab_.periodic() || e + 1 < K) {
        std::fill(blk.begin(), blk.end(), 0.0);
        slab_.element_coupling(U, e, +1, blk);
        dense_coupling(L.upper(e));
      }
    }
  }

  void parameter_jacobian(std::span<const real> w, std::span<const real> theta, index_t k,
                          std::span<real> col) const override {
    check(w, col.size());
    expects(k >= 0 && k < parameters(), "SlabSteady: parameter index");
    apply(theta);
    cols_[static_cast<std::size_t>(k)](w, col);
  }

  /// D17 magnitude: the slab's (law.magnitude at the CGL nodes of w, per element and
  /// component), i.e. the scaling "at the state itself" of T8 Def. 5.1.
  void magnitude(std::span<const real> w, std::span<real> U) const override {
    check(w, U.size());
    slab_.set_trace(w, slab_.time());
    std::vector<real> Us(static_cast<std::size_t>(slab_.size()));
    std::vector<real> dummy(Us.size(), 0.0);
    const std::vector<index_t> off{0, slab_.size()};
    slab_.magnitude(dg::SlabState(dummy, off), 0, Us);
    detail::t0_rows<Slab>(Us, U);
  }

  /// Residual fields (ADR 0054, D79): one per law component c, the same in every element.
  void residual_fields(std::span<index_t> field) const override {
    expects(field.size() == static_cast<std::size_t>(size()), "SlabSteady: field size");
    for (std::size_t e = 0; e < static_cast<std::size_t>(elements()); ++e)
      for (std::size_t c = 0; c < m; ++c)
        std::fill_n(field.begin() + static_cast<std::ptrdiff_t>((e * m + c) * n1), n1,
                    static_cast<index_t>(c));
  }
  [[nodiscard]] long operation_count() const override { return slab_.operation_count(); }

private:
  void check(std::span<const real> w, std::size_t out) const {
    expects(w.size() == static_cast<std::size_t>(size()) && out == w.size(), "SlabSteady: sizes");
  }
  void apply(std::span<const real> theta) const {
    if (set_) set_(theta);
  }

  Slab& slab_;
  std::function<void(std::span<const real>)> set_;
  std::vector<ParameterColumn> cols_;
};

/// Numerical flux at interior face j (right face of element j, left face of element
/// (j + 1) mod K) of the steady state w: Fhat = f(q_L) + D^-(q_L, q_R) = f(q_R) - D^+ for the
/// conservative components (T1 (3.1)), with its exact derivatives with respect to the
/// coefficients of the two elements. Flows, flow fractions and energy balances of targets and
/// reports are these face fluxes, not traces of the polynomial momentum (T8 Rem. 7.3, R8).
template <class Slab>
struct FaceFlux {
  typename Slab::state flux{};
  index_t left = 0, right = 0;  ///< elements
  /// d flux[c] / d w(left element)[i] and d / d w(right element)[i], i in [0, m (N+1)).
  std::vector<real> d_left, d_right;  ///< row-major m x m (N+1)
};

template <class Slab>
[[nodiscard]] FaceFlux<Slab> face_flux(const Slab& slab, std::span<const real> w, index_t j) {
  constexpr std::size_t m = Slab::m, n1 = Slab::n1, bs = m * n1;
  const index_t K = slab.elements();
  expects(j >= 0 && j < slab.interior_faces(), "face_flux: interior face");
  expects(w.size() == static_cast<std::size_t>(K) * bs, "face_flux: size");
  FaceFlux<Slab> F;
  F.left = j;
  F.right = (j + 1) % K;
  typename Slab::state qL{}, qR{};
  const auto oL = static_cast<std::size_t>(F.left) * bs, oR = static_cast<std::size_t>(F.right) * bs;
  for (std::size_t c = 0; c < m; ++c)
    for (std::size_t a = 0; a < n1; ++a) {
      qL[c] += w[oL + c * n1 + a];
      qR[c] += (a % 2 == 0 ? 1.0 : -1.0) * w[oR + c * n1 + a];
    }
  const auto aL = slab.fields_at(F.left, 1.0), aR = slab.fields_at(F.right, -1.0);
  const auto& law = slab.law();
  const auto f = law.flux(qL, aL);
  const auto A = law.flux_jacobian(qL, aL);
  const auto J = law.fluctuation_jacobian(qL, qR, aL, aR);
  F.d_left.assign(m * bs, 0.0);
  F.d_right.assign(m * bs, 0.0);
  for (std::size_t c = 0; c < m; ++c) {
    F.flux[c] = f[c] + J.dm[c];
    for (std::size_t c2 = 0; c2 < m; ++c2) {
      const real gl = A[c][c2] + J.dm_dql[c][c2], gr = J.dm_dqr[c][c2];
      for (std::size_t a = 0; a < n1; ++a) {
        F.d_left[c * bs + c2 * n1 + a] = gl;
        F.d_right[c * bs + c2 * n1 + a] = (a % 2 == 0 ? 1.0 : -1.0) * gr;
      }
    }
  }
  return F;
}

}  // namespace stdg::steady
