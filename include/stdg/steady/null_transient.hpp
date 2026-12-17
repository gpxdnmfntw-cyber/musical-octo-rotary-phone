#pragma once
// Null transient from a certified steady state (WP-SS, issue #88; T8 Sect. 6, Rem. 6.3, 6.4,
// R11; D21 section 4.4 item 2; D26).
//
// The transient solver runs from the certified state with frozen parameters and controllers.
// Slab size of record (D26): Delta t_c = min_e Delta s_e / max_k |u_k|_e over the elements with
// flow at the state; time degree: the slab's (the transient solver of the model); duration: the
// caller's (D21: ten times the longest reference time). Reported (R11): Delta t_c, N_t, the
// largest visible growth rate z*_{N_t} / Delta t_c, the duration, the slabs, the KINSOL returns
// at the initial guess, and the largest absolute drift of every named quantity. Growth rates
// above z*_{N_t} / Delta t_c are not tested: the scheme damps them at this slab size (T8 Rem.
// 6.3). T8 Prop. 5.3: from a certified state every slab returns at the initial guess (N_t >= 1).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "stdg/cheb/cheb.hpp"
#include "stdg/core.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/solver/dense_lu.hpp"
#include "stdg/solver/kinsol_solver.hpp"

namespace stdg::steady {

/// |R_{N,N+1}(z)| for real z: the amplification of one slab of time degree N for the scalar
/// problem u' = -mu u at z = -mu dt (T8 Prop. 2.4): R(z) = 1^T (L_tau - z/2 I)^{-1} l^-.
/// Returns +inf at a pole.
template <std::size_t N>
[[nodiscard]] real slab_amplification(real z) {
  constexpr std::size_t n = N + 1;
  const auto& L = cheb::time_dg_operator<N>();
  const auto& l = cheb::lift_minus<N>();
  std::vector<real> A(n * n), y(n);
  std::vector<index_t> piv(n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) A[i * n + j] = L(i, j);
    A[i * n + i] -= z / 2;
    y[i] = l[i];
  }
  if (solver::lu_factor(A, static_cast<index_t>(n), piv) != 0) return std::numeric_limits<real>::infinity();
  solver::lu_solve(A, static_cast<index_t>(n), piv, y);
  real r = 0;
  for (const real v : y) r += v;
  return std::abs(r);
}

/// z*_N: |R_{N,N+1}(z)| > 1 exactly for 0 < z < z*_N on the positive real axis (T8 Rem. 6.3;
/// z*_0 = 2, z*_1 = 6, z*_2 = 11.84, z*_3 = 19.16). Located as the last crossing of |R| = 1:
/// beyond 2 ||L_tau||_inf there are no poles (|lambda| <= ||L||); the crossing is bracketed
/// there (by doubling) or below it (by a scan with step 1/64 from that point down), then
/// bisected until the bracket cannot shrink in floating point.
template <std::size_t N>
[[nodiscard]] real visible_growth_limit() {
  const auto& L = cheb::time_dg_operator<N>();
  real nrm = 0;
  for (std::size_t i = 0; i <= N; ++i) {
    real s = 0;
    for (std::size_t j = 0; j <= N; ++j) s += std::abs(L(i, j));
    nrm = std::max(nrm, s);
  }
  real lo = 0, hi = 2 * nrm;
  if (slab_amplification<N>(hi) >= 1) {
    lo = hi;
    while (slab_amplification<N>(hi) >= 1) {
      lo = hi;
      hi *= 2;
    }
  } else {
    const real h = 1.0 / 64;
    lo = hi;
    while (lo > 0 && slab_amplification<N>(lo) < 1) lo -= h;
    hi = lo + h;
  }
  for (;;) {
    const real mid = 0.5 * (lo + hi);
    if (mid <= lo || mid >= hi) break;
    (slab_amplification<N>(mid) >= 1 ? lo : hi) = mid;
  }
  return lo;
}

/// A quantity whose drift the null transient records; `value` reads the slab's current state.
struct NullQuantity {
  std::string id;
  std::function<real()> value;
};

struct NullTransientOptions {
  real duration = 0;  ///< physical duration (D21: >= 10 x the longest reference time)
  dg::SlabSystem::Preconditioner preconditioner = dg::SlabSystem::Preconditioner::line;
  /// Krylov options only (path parameters); tolerances stay KINSOL's (D16).
  solver::KinsolOptions kinsol{};
};

struct NullTransientReport {
  real slab_size = 0;                ///< Delta t_c (D26)
  int time_degree = 0;               ///< N_t
  real z_star = 0;                   ///< z*_{N_t}
  real max_visible_growth_rate = 0;  ///< z*_{N_t} / Delta t_c
  real duration = 0;                 ///< slabs x Delta t_c
  long slabs = 0;
  long initial_guess_returns = 0;
  bool converged = true;             ///< every slab converged
  std::string message;
  std::vector<std::pair<std::string, real>> drift;  ///< largest |q(t) - q(0)|
};

/// Delta t_c of D26 at the slab's current state: min over elements with flow of
/// Delta s_e / max_k |u_k|, the speed read at the CGL nodes by `speed(q, a)`.
template <class Slab, class Speed>
[[nodiscard]] real convective_slab_size(const Slab& slab, Speed&& speed) {
  const auto& x = cheb::cgl_nodes<Slab::n1 - 1>();
  real dt = std::numeric_limits<real>::infinity();
  for (index_t e = 0; e < slab.elements(); ++e) {
    real u = 0;
    for (const real xi : x) u = std::max(u, std::abs(static_cast<real>(speed(slab.value(e, xi), slab.fields_at(e, xi)))));
    if (u > 0) dt = std::min(dt, slab.ds(e) / u);
  }
  expects(std::isfinite(dt), "convective_slab_size: no element has flow");
  return dt;
}

/// Run the null transient of `slab` from the steady state w (slab trace layout). `speed(q, a)`
/// returns max_k |u_k| at a point. The slab's trace, time and dt are changed.
template <class Slab, class Speed>
NullTransientReport null_transient(solver::Context& ctx, Slab& slab, std::span<const real> w, Speed&& speed,
                                   const std::vector<NullQuantity>& quantities,
                                   const NullTransientOptions& opt) {
  expects(opt.duration > 0, "null_transient: duration > 0");
  NullTransientReport rep;
  slab.set_trace(w, slab.time());
  rep.slab_size = convective_slab_size(slab, speed);
  rep.time_degree = static_cast<int>(Slab::n1 - 1);
  rep.z_star = visible_growth_limit<Slab::n1 - 1>();
  rep.max_visible_growth_rate = rep.z_star / rep.slab_size;
  rep.slabs = static_cast<long>(std::ceil(opt.duration / rep.slab_size));
  rep.duration = static_cast<real>(rep.slabs) * rep.slab_size;
  std::vector<real> q0(quantities.size()), dr(quantities.size(), 0.0);
  for (std::size_t i = 0; i < quantities.size(); ++i) q0[i] = quantities[i].value();
  slab.set_dt(rep.slab_size);
  dg::SlabSystem sys;
  sys.add(slab);
  solver::KinsolOptions ko;
  ko.krylov = opt.kinsol.krylov;
  ko.krylov_max_dim = opt.kinsol.krylov_max_dim;
  ko.krylov_max_restarts = opt.kinsol.krylov_max_restarts;
  ko.max_setup_calls = opt.kinsol.max_setup_calls;
  solver::KinsolSolver kin(ctx, sys.problem({opt.preconditioner, true}), ko);
  std::vector<real> U(static_cast<std::size_t>(sys.size()));
  for (long s = 0; s < rep.slabs; ++s) {
    slab.initial_guess(U);
    const solver::SolveResult r = kin.solve(U);
    rep.initial_guess_returns += r.stats.initial_guess_returns;
    if (!r.converged()) {
      rep.converged = false;
      rep.message = "slab " + std::to_string(s) + " not converged: " + r.message;
      rep.slabs = s;
      rep.duration = static_cast<real>(s) * rep.slab_size;
      break;
    }
    slab.accept(U);
    for (std::size_t i = 0; i < quantities.size(); ++i)
      dr[i] = std::max(dr[i], std::abs(quantities[i].value() - q0[i]));
  }
  for (std::size_t i = 0; i < quantities.size(); ++i) rep.drift.emplace_back(quantities[i].id, dr[i]);
  return rep;
}

}  // namespace stdg::steady
