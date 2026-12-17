// Steady-state driver (WP-SS, issue #88). See include/stdg/steady/driver.hpp and T8 (PR #123).

#include "stdg/steady/driver.hpp"

#include <kinsol/kinsol.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <numeric>
#include <string>
#include <utility>

#include "stdg/dg/slab_system.hpp"
#include "stdg/precond/network.hpp"
#include "stdg/solver/dense_lu.hpp"
#include "stdg/solver/scaling.hpp"

namespace stdg::steady {

namespace {

constexpr real eps = std::numeric_limits<real>::epsilon();
constexpr real inf = std::numeric_limits<real>::infinity();
using sz = std::size_t;

/// KINSOL's default scsteptol uround^(2/3) (D16).
real step_tol() { return std::pow(eps, 2.0 / 3.0); }

sz idx(index_t i) { return static_cast<sz>(i); }

}  // namespace

bool Parameter::admissible() const noexcept {
  if (!std::isfinite(value)) return false;
  const bool lo = lower_closed ? value >= lower : value > lower;
  const bool hi = upper_closed ? value <= upper : value < upper;
  return lo && hi;
}

const char* to_string(Status s) noexcept {
  switch (s) {
    case Status::certified: return "certified";
    case Status::not_certified: return "not_certified";
    case Status::stalled: return "stalled";
    case Status::unsolvable: return "unsolvable";
    case Status::failed: return "failed";
  }
  return "?";
}

void SolveCounts::add(const solver::SolveStats& s) noexcept {
  ++solves;
  newton += s.nonlinear_iterations;
  residuals += s.residual_evaluations;
  krylov += s.linear_iterations;
  prec_setups += s.preconditioner_setups;
  initial_guess_returns += s.initial_guess_returns;
}

void SolveCounts::add(const SolveCounts& c) noexcept {
  solves += c.solves;
  newton += c.newton;
  residuals += c.residuals;
  krylov += c.krylov;
  prec_setups += c.prec_setups;
  initial_guess_returns += c.initial_guess_returns;
}

real SolveCounts::krylov_per_newton() const noexcept {
  return newton > 0 ? static_cast<real>(krylov) / static_cast<real>(newton)
                    : std::numeric_limits<real>::quiet_NaN();
}

// ------------------------------------------------------------------------------------------
struct SteadyDriver::Impl {
  solver::Context& ctx;
  const SteadySystem& sys;
  std::vector<Border> borders;
  std::vector<Parameter> params;
  std::vector<Target> targets;
  index_t n = 0, nl = 0, np = 0;
  long nops = 0;
  std::vector<real> lambda, ybar;
  bool active = false;  // calibration rows and parameters are unknowns (stage 2)

  // Algorithm 4.8: own pseudo-time shift diag(mass)/dtau and anchor u_k; fixed step scaling.
  std::vector<real> shift, anchor;
  bool fixed_scaling = false;
  std::vector<real> fx_us, fx_fs;

  struct D17 {
    std::vector<real> U, T, B, us, fs, mass;
    std::vector<index_t> group;
  };
  D17 last;

  // D26 section 4 report: the last factorization, and the last unshifted one; the pseudo step
  // of the factorization in progress (inf: unshifted).
  PivotReport last_piv, last_unshifted_piv;
  real cur_dtau = inf;
  // Every evaluation of H, KINSOL's and the driver's (ContinuationReport::counts.residuals).
  mutable long nres = 0;

  precond::NetworkStructure base;
  std::unique_ptr<precond::NetworkMatrix> Mj, Mp;
  std::unique_ptr<precond::NetworkSolver> ns;
  std::vector<real> Mj_at;
  index_t mat_globals = -1;

  Impl(solver::Context& c, const SteadySystem& s, std::vector<Border> b, std::vector<Parameter> p,
       std::vector<Target> t)
      : ctx(c), sys(s), borders(std::move(b)), params(std::move(p)), targets(std::move(t)) {
    n = sys.size();
    nl = static_cast<index_t>(borders.size());
    np = static_cast<index_t>(params.size());
    expects(np == sys.parameters(), "SteadyDriver: one Parameter per system parameter");
    expects(targets.empty() || static_cast<index_t>(targets.size()) == np,
            "SteadyDriver: targets pair with parameters one to one");
    for (const auto& bd : borders) {
      expects(bd.column.size() == idx(n) && bd.row.size() == idx(n), "SteadyDriver: border sizes");
      expects(bd.invariant.size() == idx(n),
              "SteadyDriver: a level border declares its invariant l, size n (D46)");
      real lb = 0;
      for (sz i = 0; i < idx(n); ++i) lb += bd.invariant[i] * bd.column[i];
      expects(lb != 0 && std::isfinite(lb), "SteadyDriver: l^T b != 0 (T8 Prop. 3.2)");
    }
    for (const auto& pr : params)
      expects(std::isfinite(pr.magnitude) && pr.magnitude > 0,
              "SteadyDriver: every parameter needs a declared magnitude > 0 (T8 Rem. 8.10.3)");
    for (const auto& tg : targets) expects(tg.value && tg.gradient, "SteadyDriver: target functions");
    lambda.assign(idx(nl), 0.0);
    ybar.resize(targets.size());
    for (sz j = 0; j < targets.size(); ++j) ybar[j] = targets[j].target;
    base = sys.structure();
    expects(base.globals == 0, "SteadyDriver: the system structure has no globals");
    nops = sys.operation_count();
    expects(nops > 0, "SteadyDriver: operation count > 0");
    for (const auto& bd : borders) {
      const auto nnz = std::count_if(bd.row.begin(), bd.row.end(), [](real v) { return v != 0; });
      nops = std::max(nops, static_cast<long>(nnz));
    }
  }

  [[nodiscard]] index_t globals() const { return nl + (active ? np : 0); }
  [[nodiscard]] index_t dim() const { return n + globals(); }

  std::vector<real> theta_values() const {
    std::vector<real> t(idx(np));
    for (sz k = 0; k < t.size(); ++k) t[k] = params[k].value;
    return t;
  }
  std::vector<real> pack(std::span<const real> w) const {
    std::vector<real> x(idx(dim()));
    std::copy(w.begin(), w.end(), x.begin());
    std::copy(lambda.begin(), lambda.end(), x.begin() + n);
    if (active)
      for (sz k = 0; k < idx(np); ++k) x[idx(n + nl) + k] = params[k].value;
    return x;
  }
  void unpack(std::span<const real> x, std::span<real> w) {
    std::copy_n(x.begin(), n, w.begin());
    std::copy_n(x.begin() + n, nl, lambda.begin());
    if (active)
      for (sz k = 0; k < idx(np); ++k) params[k].value = x[idx(n + nl) + k];
  }
  // theta at x: unknowns in stage 2, else the stored values.
  std::vector<real> theta_at(std::span<const real> x) const {
    if (!active) return theta_values();
    return {x.begin() + n + nl, x.begin() + n + nl + np};
  }

  // ---------------------------------------------------------------- residual
  void residual(std::span<const real> x, std::span<real> H) const {
    ++nres;
    const auto w = x.first(idx(n));
    const auto th = theta_at(x);
    sys.residual(w, th, H.first(idx(n)));
    for (sz k = 0; k < idx(nl); ++k) {
      const real lk = x[idx(n) + k];
      const auto& bd = borders[k];
      real lev = 0;
      for (sz i = 0; i < idx(n); ++i) {
        H[i] += bd.column[i] * lk;
        lev += bd.row[i] * w[i];
      }
      H[idx(n) + k] = lev - bd.level;
    }
    if (active)
      for (sz j = 0; j < targets.size(); ++j) H[idx(n + nl) + j] = targets[j].value(w, th) - ybar[j];
  }

  // ---------------------------------------------------------------- matrices
  void ensure_matrices() {
    if (mat_globals == globals() && Mj) return;
    precond::NetworkStructure s = base;
    s.globals = globals();
    Mj = std::make_unique<precond::NetworkMatrix>(s);
    Mp = std::make_unique<precond::NetworkMatrix>(s);
    ns = std::make_unique<precond::NetworkSolver>(*Mp);
    Mj_at.clear();
    mat_globals = globals();
    expects(Mj->size() == dim(), "SteadyDriver: system layout must be [pipes | nodes]");
  }

  // Column g of the globals (all field rows) and row g of the globals (all field columns).
  static void set_field_column(precond::NetworkMatrix& M, index_t g, std::span<const real> col) {
    const auto& s = M.structure();
    const auto ng = idx(s.globals);
    const auto nbor = idx(M.border_size());
    const auto nn = nbor - ng;
    index_t n0 = 0;
    for (index_t p = 0; p < static_cast<index_t>(s.pipes.size()); ++p) {
      const auto off = idx(M.pipe_offset(p));
      const auto len = idx(s.pipes[idx(p)].elements * s.pipes[idx(p)].block_size);
      auto gc = M.global_col(p);
      for (sz i = 0; i < len; ++i) gc[i * ng + idx(g)] = col[off + i];
      n0 = std::max(n0, static_cast<index_t>(off + len));
    }
    auto B = M.border();
    for (sz r = idx(n0); r < idx(M.global_offset()); ++r) B[(r - idx(n0)) * nbor + nn + idx(g)] = col[r];
  }
  static void set_field_row(precond::NetworkMatrix& M, index_t g, std::span<const real> row) {
    const auto& s = M.structure();
    const auto ng = idx(s.globals);
    const auto nbor = idx(M.border_size());
    const auto nn = nbor - ng;
    index_t n0 = 0;
    for (index_t p = 0; p < static_cast<index_t>(s.pipes.size()); ++p) {
      const auto off = idx(M.pipe_offset(p));
      const auto len = idx(s.pipes[idx(p)].elements * s.pipes[idx(p)].block_size);
      auto gr = M.global_row(p);
      for (sz i = 0; i < len; ++i) gr[idx(g) * len + i] = row[off + i];
      n0 = std::max(n0, static_cast<index_t>(off + len));
    }
    auto B = M.border();
    for (sz r = idx(n0); r < idx(M.global_offset()); ++r) B[(nn + idx(g)) * nbor + (r - idx(n0))] = row[r];
  }
  static void set_global(precond::NetworkMatrix& M, index_t gr, index_t gc, real v) {
    const auto ng = idx(M.structure().globals);
    const auto nbor = idx(M.border_size());
    const auto nn = nbor - ng;
    M.border()[(nn + idx(gr)) * nbor + nn + idx(gc)] = v;
  }

  void assemble(std::span<const real> x, precond::NetworkMatrix& M) const {
    M.set_zero();
    const auto w = x.first(idx(n));
    const auto th = theta_at(x);
    sys.jacobian(w, th, M);
    for (index_t k = 0; k < nl; ++k) {
      set_field_column(M, k, borders[idx(k)].column);
      set_field_row(M, k, borders[idx(k)].row);
    }
    if (!active) return;
    std::vector<real> col(idx(n)), dw(idx(n)), dth(idx(np));
    for (index_t k = 0; k < np; ++k) {
      std::fill(col.begin(), col.end(), 0.0);
      sys.parameter_jacobian(w, th, k, col);
      set_field_column(M, nl + k, col);
    }
    for (index_t j = 0; j < np; ++j) {
      std::fill(dw.begin(), dw.end(), 0.0);
      std::fill(dth.begin(), dth.end(), 0.0);
      targets[idx(j)].gradient(w, th, dw, dth);
      set_field_row(M, nl + j, dw);
      for (index_t k = 0; k < np; ++k) set_global(M, nl + j, nl + k, dth[idx(k)]);
    }
  }

  void jacobian_at(std::span<const real> x) {
    ensure_matrices();
    if (Mj_at.size() == x.size() && std::equal(x.begin(), x.end(), Mj_at.begin())) return;
    assemble(x, *Mj);
    Mj_at.assign(x.begin(), x.end());
  }

  // ---------------------------------------------------------------- D17 (driver.hpp header)
  D17 d17(std::span<const real> x0) {
    jacobian_at(x0);
    const auto N = idx(dim());
    D17 d;
    d.U.assign(N, 0.0);
    sys.magnitude(x0.first(idx(n)), std::span<real>(d.U).first(idx(n)));
    std::vector<real> Tw(N, 0.0);
    Mj->abs_apply(d.U, Tw);  // globals have U = 0 here: field-only row magnitudes
    for (sz k = 0; k < idx(nl); ++k) {
      real ul = inf;  // D46: the minimum over the rows of the column
      for (sz i = 0; i < idx(n); ++i)
        if (borders[k].column[i] != 0) ul = std::min(ul, Tw[i] / std::abs(borders[k].column[i]));
      expects(std::isfinite(ul) && ul > 0, "SteadyDriver: border magnitude needs T > 0 on its column");
      d.U[idx(n) + k] = ul;
    }
    if (active)
      for (sz k = 0; k < idx(np); ++k) d.U[idx(n + nl) + k] = params[k].magnitude;
    d.T.assign(N, 0.0);
    Mj->abs_apply(d.U, d.T);
    d.group.assign(N, 0);
    sys.residual_fields(std::span<index_t>(d.group).first(idx(n)));
    index_t g = 0;
    for (sz i = 0; i < idx(n); ++i) g = std::max(g, d.group[i] + 1);
    for (sz i = idx(n); i < N; ++i) d.group[i] = g++;
    std::vector<real> H(N);
    residual(x0, H);
    d.B.assign(N, 0.0);
    // ADR 0054 / D79: B_i = T_i B_f / T_f per residual field over the whole steady solve. The
    // shifted problem (rows T (1 + 1/dtau)) gives the same B, so it is passed unchanged.
    solver::field_predictor_scale(H, d.T, d.group, d.B);
    d.us.assign(N, 0.0);
    d.fs.assign(N, 0.0);
    d.mass.assign(N, 0.0);
    solver::d17_scales(d.U, d.T, d.B, nops, d.us, d.fs, d.mass);
    return d;
  }

  real scaled_residual_at(std::span<const real> x) {
    const D17 d = d17(x);
    std::vector<real> H(x.size());
    residual(x, H);
    const real g = solver::rounding_bound(nops);
    real r = 0;
    for (sz i = 0; i < H.size(); ++i) {
      if (H[i] == 0) continue;
      r = std::max(r, d.T[i] > 0 ? std::abs(H[i]) / (g * d.T[i]) : inf);
    }
    return r;
  }

  // ---------------------------------------------------------------- D26 section 4 report
  void record_pivots(bool shifted) {
    const real nan = std::numeric_limits<real>::quiet_NaN();
    PivotReport r;
    r.available = true;
    r.shifted = shifted;
    r.dtau = shifted ? cur_dtau : inf;
    const auto& st = ns->stats();
    const auto np_ = static_cast<index_t>(Mp->structure().pipes.size());
    for (index_t p = 0; p < np_; ++p) {
      const auto& fs = Mp->pipe(p).stats();
      const bool failed = st.failed_pipe == p || fs.failed_block >= 0;
      // Pipes after a failed one were not factorized this time.
      const bool reached = st.failed_pipe < 0 || p <= st.failed_pipe;
      r.pipe_min_pivot.push_back(!reached ? nan
                                 : failed ? 0.0
                                 : fs.max_pivot_ratio > 0 ? 1 / fs.max_pivot_ratio
                                                          : nan);
    }
    r.failed_pipe = st.failed_pipe;
    r.schur_failed = st.schur_failed;
    r.schur_size = st.schur_size;
    r.schur_min_pivot = st.schur_failed             ? 0.0
                        : st.schur_size == 0        ? nan
                        : st.schur_pivot_ratio > 0 ? 1 / st.schur_pivot_ratio
                                                    : nan;
    last_piv = r;
    if (!shifted) last_unshifted_piv = r;
  }

  // ---------------------------------------------------------------- KINSOL problem
  solver::NonlinearProblem problem() {
    ensure_matrices();
    solver::NonlinearProblem p;
    p.size = dim();
    p.residual = [this](std::span<const real> u, std::span<real> f) {
      try {
        residual(u, f);
      } catch (const dg::InadmissibleState&) {
        return solver::CallbackStatus::inadmissible;
      }
      if (!shift.empty())
        for (sz i = 0; i < f.size(); ++i) f[i] += shift[i] * (u[i] - anchor[i]);
      return solver::CallbackStatus::ok;
    };
    p.jac_times_vec = [this](std::span<const real> u, std::span<const real> v, std::span<real> jv,
                             bool /*new_u*/) {
      try {
        jacobian_at(u);
      } catch (const dg::InadmissibleState&) {
        return solver::CallbackStatus::inadmissible;
      }
      Mj->apply(v, jv);
      if (!shift.empty())
        for (sz i = 0; i < jv.size(); ++i) jv[i] += shift[i] * v[i];
      return solver::CallbackStatus::ok;
    };
    p.prec_setup_shifted = [this](std::span<const real> u, std::span<const real> /*f*/,
                                  std::span<const real> wshift) {
      try {
        assemble(u, *Mp);
      } catch (const dg::InadmissibleState&) {
        return solver::CallbackStatus::inadmissible;
      }
      std::vector<real> sh;
      if (!shift.empty() || !wshift.empty()) {
        sh.assign(u.size(), 0.0);
        for (sz i = 0; i < sh.size(); ++i)
          sh[i] = (shift.empty() ? 0.0 : shift[i]) + (wshift.empty() ? 0.0 : wshift[i]);
      }
      const bool ok = ns->factorize(sh);
      record_pivots(std::any_of(sh.begin(), sh.end(), [](real v) { return v != 0; }));
      return ok ? solver::CallbackStatus::ok : solver::CallbackStatus::unrecoverable;
    };
    p.prec_solve = [this](std::span<const real> /*u*/, std::span<const real> /*f*/, std::span<real> v) {
      ns->solve_in_place(v);
      return solver::CallbackStatus::ok;
    };
    p.scaling = [this](std::span<const real> u0, std::span<real> us, std::span<real> fs) {
      if (fixed_scaling) {
        std::copy(fx_us.begin(), fx_us.end(), us.begin());
        std::copy(fx_fs.begin(), fx_fs.end(), fs.begin());
        return;
      }
      last = d17(u0);
      std::copy(last.us.begin(), last.us.end(), us.begin());
      std::copy(last.fs.begin(), last.fs.end(), fs.begin());
    };
    p.ptc_mass = [this](std::span<const real> /*u0*/, std::span<real> mass) {
      std::copy(last.mass.begin(), last.mass.end(), mass.begin());
    };
    return p;
  }

  static solver::KinsolOptions defaults(const solver::KinsolOptions& krylov) {
    solver::KinsolOptions o;  // D16: tolerances, iteration limits and forcing stay KINSOL's
    o.krylov = krylov.krylov;
    o.krylov_max_dim = krylov.krylov_max_dim;
    o.krylov_max_restarts = krylov.krylov_max_restarts;
    o.max_setup_calls = krylov.max_setup_calls;
    return o;
  }

  // ---------------------------------------------------------------- certificate (Prop. 5.2)
  long call_bound(std::span<const real> x) {
    const D17 d = d17(x);
    std::vector<real> H(x.size());
    residual(x, H);
    index_t ng = 0;
    for (const index_t g : d.group) ng = std::max(ng, g + 1);
    std::vector<real> Bf(idx(ng), 0.0), Tf(idx(ng), 0.0);
    for (sz i = 0; i < H.size(); ++i) {
      Bf[idx(d.group[i])] = std::max(Bf[idx(d.group[i])], std::abs(H[i]));
      Tf[idx(d.group[i])] = std::max(Tf[idx(d.group[i])], d.T[i]);
    }
    const real floor_factor = 100 * solver::rounding_bound(nops);
    long r = 0;
    for (sz g = 0; g < Bf.size(); ++g) {
      const real fl = floor_factor * Tf[g];
      if (!(Bf[g] > fl) || fl <= 0) continue;
      r = std::max(r, static_cast<long>(std::ceil(3 * std::log(Bf[g] / fl) / std::log(1 / eps))));
    }
    return r + 2;
  }

  Certificate certify_x(std::vector<real>& x, const solver::KinsolOptions& krylov) {
    Certificate c;
    shift.clear();
    fixed_scaling = false;
    c.bound = call_bound(x);
    last_unshifted_piv = {};
    solver::KinsolSolver kin(ctx, problem(), defaults(krylov));
    for (;;) {
      const solver::SolveResult r = kin.solve(x);
      c.counts.add(r.stats);
      ++c.calls;
      if (r.converged() && r.flag == KIN_INITIAL_GUESS_OK) {
        c.status = Status::certified;
        c.message = "KIN_INITIAL_GUESS_OK";
        break;
      }
      if (!r.converged()) {
        c.status = Status::not_certified;
        c.message = "certificate solve not converged: " + r.message;
        break;
      }
      if (c.calls >= c.bound) {
        c.status = Status::not_certified;
        c.message = "no KIN_INITIAL_GUESS_OK within the r + 2 = " + std::to_string(c.bound) +
                    " solves of T8 Prop. 5.2";
        break;
      }
    }
    c.max_scaled_residual = scaled_residual_at(x);
    c.pivots = last_unshifted_piv;
    lambda_check(x, c);
    return c;
  }

  // D46: |lambda_k| <= sum_i |l_i| (|H_i| + gamma_n T_i) / |l^T b| at the returned state, the
  // bound of l^T (G + b lambda) = l^T b lambda with l^T G = 0 up to round-off.
  void lambda_check(std::span<const real> x, Certificate& c) {
    c.lambda.assign(x.begin() + n, x.begin() + n + nl);
    c.lambda_bound.assign(idx(nl), 0.0);
    if (nl == 0) return;
    const D17 d = d17(x);
    std::vector<real> H(x.size());
    residual(x, H);
    const real g = solver::rounding_bound(nops);
    bool above = false;
    for (sz k = 0; k < idx(nl); ++k) {
      const auto& bd = borders[k];
      real lb = 0, num = 0;
      for (sz i = 0; i < idx(n); ++i) {
        lb += bd.invariant[i] * bd.column[i];
        num += std::abs(bd.invariant[i]) * (std::abs(H[i]) + g * d.T[i]);
      }
      c.lambda_bound[k] = num / std::abs(lb);
      if (!(std::abs(c.lambda[k]) <= c.lambda_bound[k])) above = true;
    }
    if (above && c.status == Status::certified) {
      c.status = Status::not_certified;
      c.message = "lambda above its bound sum |l_i| (|H_i| + gamma_n T_i) / |l^T b| (D46): not a root of G";
    }
  }

  // ---------------------------------------------------------------- Algorithm 4.8
  ContinuationReport algorithm_4_8(std::vector<real>& x, const ContinuationOptions& opt) {
    ContinuationReport rep;
    const real fnormtol = solver::kinsol_default_fnormtol();
    const real igf = solver::kinsol_initial_guess_factor;
    real dtau = 0.5, last_finite = 0.5;
    last_piv = {};
    const long nres0 = nres;
    solver::KinsolSolver kin(ctx, problem(), defaults(opt.kinsol));
    const auto N = x.size();
    std::vector<real> Hk(N), H1(N), Jd(N), xk(N);
    auto scaled_inf = [](std::span<const real> f, std::span<const real> v) {
      real m = 0;
      for (sz i = 0; i < v.size(); ++i) m = std::max(m, std::abs(f[i] * v[i]));
      return m;
    };
    for (;;) {
      if (opt.max_pseudo_steps > 0 && rep.pseudo_steps + rep.rejected_steps >= opt.max_pseudo_steps) {
        rep.status = Status::failed;
        rep.message = "max_pseudo_steps reached";
        break;
      }
      shift.clear();
      fixed_scaling = false;
      const D17 d = d17(x);
      residual(x, Hk);
      // Step 1: certificate test (T8 Def. 5.1) in KINSOL's form ||f_scale H||_inf <= 0.01 fnormtol.
      if (scaled_inf(d.fs, Hk) <= igf * fnormtol) {
        rep.status = Status::certified;
        break;
      }
      real rho = 0;
      for (sz i = 0; i < N; ++i)
        if (Hk[i] != 0) rho = std::max(rho, d.T[i] > 0 ? std::abs(Hk[i]) / d.T[i] : inf);
      // Step 2: scaling of the shifted problem; row magnitudes T + M U / dtau = T (1 + 1/dtau).
      std::vector<real> Ts(N), us(N), fs(N), ms(N);
      for (sz i = 0; i < N; ++i) Ts[i] = d.T[i] * (1 + 1 / dtau);
      solver::d17_scales(d.U, Ts, d.B, nops, us, fs, ms);
      bool unshifted = std::isinf(dtau) || scaled_inf(fs, Hk) <= igf * fnormtol;
      if (unshifted) {
        us = d.us;
        fs = d.fs;
      } else {
        shift.assign(N, 0.0);
        for (sz i = 0; i < N; ++i) shift[i] = d.mass[i] / dtau;
        anchor = x;
      }
      fx_us = us;
      fx_fs = fs;
      fixed_scaling = true;
      cur_dtau = unshifted ? inf : dtau;
      xk = x;
      // Step 3: one default KINSOL solve.
      const solver::SolveResult r = kin.solve(x);
      rep.counts.add(r.stats);
      shift.clear();
      fixed_scaling = false;
      cur_dtau = inf;
      if (!r.converged()) {  // Step 4
        x = xk;
        ++rep.rejected_steps;
        dtau = (std::isinf(dtau) ? last_finite : dtau) / 2;
        last_finite = dtau;
        if (dtau * rho < step_tol()) {
          rep.status = Status::stalled;
          rep.message = "dtau rho < u^(2/3) after: " + r.message;
          break;
        }
        continue;
      }
      // Step 5: accept; Theta_k = ||f (H(x) - H(xk) - J(xk) d)|| / ||f H(xk)||.
      ++rep.pseudo_steps;
      residual(x, H1);
      jacobian_at(xk);
      std::vector<real> dx(N);
      for (sz i = 0; i < N; ++i) dx[i] = x[i] - xk[i];
      Mj->apply(dx, Jd);
      real num = 0;
      for (sz i = 0; i < N; ++i) num = std::max(num, std::abs(fs[i] * (H1[i] - Hk[i] - Jd[i])));
      const real theta = num / scaled_inf(fs, Hk);
      if (!std::isinf(dtau)) last_finite = dtau;
      dtau = theta > 0 ? dtau * std::max(real{1}, 1 / (2 * std::sqrt(theta))) : inf;
    }
    rep.final_dtau = dtau;
    rep.pivots = last_piv;
    rep.counts.residuals = nres - nres0;
    return rep;
  }

  // The wrapper form in conforming form (D26 section 1, T8 R2; D45, option (a) of review B2):
  // the step law of solver::PtcOptions (SER with growth and shrink caps, rejection rule,
  // polish), run here so that in every pseudo step k the D17 scaling of the shifted problem
  // and the mass diag(T/U) are those of u_k. Step k: one KINSOL line-search solve of
  // H(u) + diag(T/U)(u - u_k)/dt with at most inner_iterations Newton iterations, accepted if
  // KINSOL returned one of the flags the solver's PTC accepts and H is evaluable at the result.
  // Convergence: ||f_scale H||_inf <= fnorm_tol with the unshifted D17 scaling at the iterate.
  // SER compares ||f_scale H||_2 at u_k and u_{k+1} in the unshifted D17 scaling of u_k.
  ContinuationReport wrapper(std::vector<real>& x, const ContinuationOptions& opt) {
    const solver::PtcOptions& po = opt.ptc;
    expects(po.max_dt > 0 && po.max_dt_growth > 1 && po.min_dt_ratio > 0 && po.min_dt_ratio <= 1 &&
                po.reject_shrink > 0 && po.reject_shrink < 1 && po.max_steps > 0 &&
                po.max_rejections >= 0 && po.inner_iterations > 0 && po.polish_iterations > 0 &&
                po.polish_reduction > 0 && po.polish_reduction < 1,
            "SteadyDriver: PtcOptions out of range");
    ContinuationReport rep;
    shift.clear();
    fixed_scaling = false;
    last_piv = {};
    const long nres0 = nres;
    const real tol = solver::kinsol_default_fnormtol();
    const real igf = solver::kinsol_initial_guess_factor;
    solver::KinsolOptions os = defaults(opt.kinsol);
    os.max_iterations = po.inner_iterations;
    solver::KinsolOptions op = defaults(opt.kinsol);
    op.max_iterations = po.polish_iterations;
    solver::KinsolSolver step(ctx, problem(), os);
    solver::KinsolSolver polish(ctx, problem(), op);
    const auto N = x.size();
    std::vector<real> H(N), xk(N), xp(N);
    auto norms = [&](std::span<const real> f, std::span<const real> h, real& ninf, real& n2) {
      ninf = 0;
      n2 = 0;
      for (sz i = 0; i < N; ++i) {
        const real v = std::abs(f[i] * h[i]);
        ninf = std::max(ninf, v);
        n2 += v * v;
      }
      n2 = std::sqrt(n2);
    };
    auto evaluable = [&](std::span<const real> u) {
      try {
        residual(u, H);
      } catch (const dg::InadmissibleState&) {
        return false;
      }
      return std::all_of(H.begin(), H.end(), [](real v) { return std::isfinite(v); });
    };
    real finf = std::numeric_limits<real>::quiet_NaN(), f2 = 0;
    std::vector<real> f_start;
    auto finish = [&](Status st, const std::string& why, real dt) {
      rep.status = st;
      rep.final_dtau = dt;
      char buf[200];
      real f0 = 0, f0_2 = 0;
      if (!f_start.empty() && evaluable(x)) norms(f_start, H, f0, f0_2);
      std::snprintf(buf, sizeof buf,
                    "%ld step(s), %ld rejected, %ld polish attempt(s), dt = %.3e; "
                    "||f_scale(u_0) H||_inf = %.3e (1 at u_0)",
                    rep.pseudo_steps, rep.rejected_steps, polish_attempts, dt, f0);
      rep.message = why + " (" + buf + ")";
      rep.pivots = last_piv;
      rep.counts.residuals = nres - nres0;
      return rep;
    };
    polish_attempts = 0;
    if (!evaluable(x)) return finish(Status::failed, "residual not evaluable at the start", 0);
    D17 d = d17(x);
    residual(x, H);
    norms(d.fs, H, finf, f2);
    f_start = d.fs;
    if (finf <= igf * tol) return finish(Status::not_certified, "start below 0.01 fnorm_tol", 0);
    if (finf <= tol) return finish(Status::not_certified, "start below fnorm_tol", 0);
    real uinf = 0;
    for (sz i = 0; i < N; ++i) uinf = std::max(uinf, std::abs(d.us[i] * x[i]));
    real dt = po.initial_dt > 0 ? po.initial_dt : std::max(real{1}, uinf) / std::max(finf, real{1e-300});
    dt = std::min(dt, po.max_dt);
    real polish_ref = f2;
    long rejections = 0;
    while (rep.pseudo_steps < po.max_steps) {
      // Scaling and mass at u_k (d holds D17 at u_k, H(u_k) was evaluated with it).
      residual(x, H);
      real fk_inf = 0, fk2 = 0;
      norms(d.fs, H, fk_inf, fk2);
      std::vector<real> Ts(N), us(N), fs(N), ms(N);
      for (sz i = 0; i < N; ++i) Ts[i] = d.T[i] * (1 + 1 / dt);
      solver::d17_scales(d.U, Ts, d.B, nops, us, fs, ms);
      shift.assign(N, 0.0);
      for (sz i = 0; i < N; ++i) shift[i] = d.mass[i] / dt;
      anchor = x;
      fx_us = us;
      fx_fs = fs;
      fixed_scaling = true;
      cur_dtau = dt;
      xk = x;
      const solver::SolveResult r = step.solve(x);
      rep.counts.add(r.stats);
      shift.clear();
      fixed_scaling = false;
      cur_dtau = inf;
      const bool flag_ok = r.flag == KIN_SUCCESS || r.flag == KIN_INITIAL_GUESS_OK ||
                           r.flag == KIN_MAXITER_REACHED || r.flag == KIN_STEP_LT_STPTOL;
      if (!flag_ok || !evaluable(x)) {
        x = xk;
        ++rep.rejected_steps;
        if (++rejections > po.max_rejections)
          return finish(Status::failed, "too many consecutive rejected steps: " + r.message, dt);
        dt *= po.reject_shrink;
        continue;
      }
      rejections = 0;
      ++rep.pseudo_steps;
      real fn_inf = 0, fn2 = 0;
      norms(d.fs, H, fn_inf, fn2);  // H(u_{k+1}) in the scaling of u_k (SER)
      d = d17(x);
      residual(x, H);
      norms(d.fs, H, finf, f2);  // H(u_{k+1}) in its own scaling (convergence, polish)
      if (finf <= tol) return finish(Status::not_certified, "converged", dt);
      if (f2 <= po.polish_reduction * polish_ref) {
        polish_ref = f2;
        ++polish_attempts;
        xp = x;
        const solver::SolveResult rp = polish.solve(x);  // unshifted, D17 at the iterate
        rep.counts.add(rp.stats);
        if (rp.converged()) return finish(Status::not_certified, "converged by polish", dt);
        x = xp;
        residual(x, H);
      }
      const real ratio = std::clamp(fk2 / std::max(fn2, real{1e-300}), po.min_dt_ratio, po.max_dt_growth);
      dt = std::min(dt * ratio, po.max_dt);
    }
    return finish(Status::failed, "max_steps reached", dt);
  }
  long polish_attempts = 0;
};

// ------------------------------------------------------------------------------------------
SteadyDriver::SteadyDriver(solver::Context& ctx, const SteadySystem& sys, std::vector<Border> borders,
                           std::vector<Parameter> params, std::vector<Target> targets)
    : impl_(std::make_unique<Impl>(ctx, sys, std::move(borders), std::move(params), std::move(targets))) {}
SteadyDriver::~SteadyDriver() = default;
SteadyDriver::SteadyDriver(SteadyDriver&&) noexcept = default;
SteadyDriver& SteadyDriver::operator=(SteadyDriver&&) noexcept = default;

const std::vector<Parameter>& SteadyDriver::parameters() const noexcept { return impl_->params; }
std::vector<real> SteadyDriver::theta() const { return impl_->theta_values(); }
std::span<const real> SteadyDriver::multipliers() const noexcept { return impl_->lambda; }
void SteadyDriver::set_multipliers(std::span<const real> lambda) {
  expects(lambda.size() == impl_->lambda.size(), "SteadyDriver::set_multipliers: size");
  std::copy(lambda.begin(), lambda.end(), impl_->lambda.begin());
}
const std::vector<Target>& SteadyDriver::targets() const noexcept { return impl_->targets; }

ContinuationReport SteadyDriver::continuation(std::span<real> w, const ContinuationOptions& opt) {
  auto& I = *impl_;
  expects(w.size() == idx(I.n), "SteadyDriver::continuation: size");
  I.active = false;
  std::vector<real> x = I.pack(w);
  ContinuationReport rep =
      opt.method == Continuation::wrapper ? I.wrapper(x, opt) : I.algorithm_4_8(x, opt);
  I.unpack(x, w);
  // The certificate decides acceptance (D24 section 6), whatever the continuation reported.
  std::vector<real> xc = I.pack(w);
  rep.certificate = I.certify_x(xc, opt.kinsol);
  I.unpack(xc, w);
  if (rep.status != Status::failed && rep.status != Status::stalled) rep.status = rep.certificate.status;
  return rep;
}

Certificate SteadyDriver::certify(std::span<real> w) {
  auto& I = *impl_;
  expects(w.size() == idx(I.n), "SteadyDriver::certify: size");
  I.active = false;
  std::vector<real> x = I.pack(w);
  Certificate c = I.certify_x(x, {});
  I.unpack(x, w);
  return c;
}

Certificate SteadyDriver::probe(std::span<const real> w) {
  auto& I = *impl_;
  expects(w.size() == idx(I.n), "SteadyDriver::probe: size");
  I.active = false;
  I.shift.clear();
  I.fixed_scaling = false;
  std::vector<real> x = I.pack(w);
  Certificate c;
  c.bound = 1;
  solver::KinsolSolver kin(I.ctx, I.problem(), Impl::defaults({}));
  const solver::SolveResult r = kin.solve(x);
  c.counts.add(r.stats);
  c.calls = 1;
  c.status = (r.converged() && r.flag == KIN_INITIAL_GUESS_OK) ? Status::certified : Status::not_certified;
  c.message = r.message;
  c.max_scaled_residual = I.scaled_residual_at(I.pack(w));
  return c;
}

real SteadyDriver::scaled_residual(std::span<const real> w, bool calibration) {
  auto& I = *impl_;
  expects(!calibration || !I.targets.empty(), "SteadyDriver::scaled_residual: no targets");
  I.active = calibration;
  const real r = I.scaled_residual_at(I.pack(w));
  I.active = false;
  return r;
}

std::vector<real> SteadyDriver::scaled_residual_rows(std::span<const real> w) {
  auto& I = *impl_;
  I.active = false;
  const std::vector<real> x = I.pack(w);
  const Impl::D17 d = I.d17(x);
  std::vector<real> H(x.size());
  I.residual(x, H);
  const real g = solver::rounding_bound(I.nops);
  std::vector<real> s(H.size(), 0.0);
  for (sz i = 0; i < H.size(); ++i)
    if (H[i] != 0) s[i] = d.T[i] > 0 ? std::abs(H[i]) / (g * d.T[i]) : inf;
  return s;
}

std::vector<real> SteadyDriver::row_magnitudes(std::span<const real> w) {
  auto& I = *impl_;
  I.active = false;
  return I.d17(I.pack(w)).T;
}

real SteadyDriver::rounding_bound() const noexcept { return solver::rounding_bound(impl_->nops); }

namespace {

/// The values, enclosure and outcome of ADR 0089 §2 to §4 for a dense row-major N x N matrix:
/// the direct enclosure, then, in the band if `refine`, one-sided Jacobi with its derived delta.
struct SvdVerdict {
  RankOutcome outcome = RankOutcome::not_evaluated;
  real sigma_min = std::numeric_limits<real>::quiet_NaN();
  real sigma_max = std::numeric_limits<real>::quiet_NaN();
  real delta = std::numeric_limits<real>::quiet_NaN();
  const char* method = "bidiagonal-bisection";
  bool refinement_ran = false, refinement_converged = false;
  int refinement_sweeps = 0;
  double seconds_reduction = 0;
  real oracle_sigma_min = std::numeric_limits<real>::quiet_NaN(), oracle_sigma_max = oracle_sigma_min,
       oracle_delta = oracle_sigma_min;
  std::vector<real> V;  ///< right singular vectors of jacobi_svd (row-major), empty if it did not run or converge
};

SvdVerdict decide_rank(std::span<const real> A, index_t N, real gamma_n, bool pivot_failure, bool refine,
                       bool oracle = false) {
  SvdVerdict v;
  const SvdEnclosure enc = svd_enclosure(A, N, N);
  // D17 scaling of the entries, a_ij = fl(J_ij fl(U_j / T_i)): two roundings, relative error at most
  // 3u per entry (u = eps/2), so ||dA||_F <= 3u ||A||_F, added to delta (Weyl; D16).
  const real scaling_term = 3 * (eps / 2) * frobenius_upper_bound(A);
  if (enc.ok) {
    v.sigma_min = enc.sigma_min;
    v.sigma_max = enc.sigma_max;
    v.delta = enc.delta + scaling_term;
    v.seconds_reduction = enc.seconds_reduction;
  }
  v.outcome = classify_rank(v.sigma_min, v.sigma_max, v.delta, gamma_n, pivot_failure);
  if (oracle) {  // test oracle: jacobi_svd on the same matrix, its own delta
    std::vector<real> sv, V;
    int sweeps = 0;
    if (jacobi_svd(A, N, N, sv, V, &sweeps)) {
      v.oracle_sigma_max = sv.front();
      v.oracle_sigma_min = sv.back();
      v.oracle_delta = jacobi_delta(N, N, sweeps, frobenius_upper_bound(A), sv.front()) + scaling_term;
    }
  }
  const bool band = v.outcome == RankOutcome::not_evaluated;
  // The refinement: in the band, and for the singular vector if the pivot test failed.
  if (refine && (band || pivot_failure)) {
    std::vector<real> sv, V;
    int sweeps = 0;
    v.refinement_ran = true;
    v.refinement_converged = jacobi_svd(A, N, N, sv, V, &sweeps);
    v.refinement_sweeps = sweeps;
    if (v.refinement_converged) {
      v.V = std::move(V);
      if (band) {
        v.method = "jacobi";
        v.sigma_max = sv.front();
        v.sigma_min = sv.back();
        v.delta = jacobi_delta(N, N, sweeps, frobenius_upper_bound(A), v.sigma_max) + scaling_term;
        v.outcome = classify_rank(v.sigma_min, v.sigma_max, v.delta, gamma_n, pivot_failure);
      }
    }
  }
  return v;
}

struct InverseIteration {
  std::vector<real> v;  ///< unit vector, empty if not available
  real rho = std::numeric_limits<real>::quiet_NaN();
  int steps = 0;
};

/// rho = ||A v|| / ||v|| for a row-major N x N matrix.
real rayleigh_rho(std::span<const real> A, std::span<const real> v) {
  const sz N = v.size();
  real nv = 0, ny = 0;
  for (sz j = 0; j < N; ++j) nv += v[j] * v[j];
  for (sz i = 0; i < N; ++i) {
    real y = 0;
    for (sz j = 0; j < N; ++j) y += A[i * N + j] * v[j];
    ny += y * y;
  }
  return std::sqrt(ny / nv);
}

/// Inverse iteration on A^T A with the LU factors of A (ADR 0089 §2.3): y = A^-1 A^-T v, two
/// triangular solve pairs per step, at most inverse_iteration_max_steps steps.
InverseIteration inverse_iteration(std::span<const real> A, std::span<const real> lu, std::span<const index_t> piv,
                                   index_t N) {
  const sz n = idx(N);
  InverseIteration r;
  std::vector<real> v(n);
  std::uint64_t state = 0x9E3779B97F4A7C15ull;  // fixed start vector: the run is reproducible
  for (sz i = 0; i < n; ++i) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    v[i] = static_cast<real>(state >> 11) * 0x1.0p-53 - 0.5;
  }
  auto normalize = [&](std::vector<real>& x) {
    real s = 0;
    for (const real t : x) s += t * t;
    s = std::sqrt(s);
    if (!(s > 0) || !std::isfinite(s)) return false;
    for (real& t : x) t /= s;
    return true;
  };
  if (!normalize(v)) return r;
  real rho = rayleigh_rho(A, v);
  for (int k = 0; k < inverse_iteration_max_steps; ++k) {
    std::vector<real> z = v;
    solver::lu_solve_transpose(lu, N, piv, z);
    solver::lu_solve(lu, N, piv, z);
    if (!normalize(z)) break;
    const real rho_new = rayleigh_rho(A, z);
    ++r.steps;
    v = std::move(z);
    const bool done = std::abs(rho_new - rho) <= inverse_iteration_tolerance * rho_new;
    rho = rho_new;
    if (done) break;
  }
  r.v = std::move(v);
  r.rho = rho;
  return r;
}

}  // namespace

Sensitivity SteadyDriver::sensitivity(std::span<const real> w) {
  auto& I = *impl_;
  expects(!I.targets.empty(), "SteadyDriver::sensitivity: no targets");
  I.active = false;
  I.shift.clear();
  const std::vector<real> x = I.pack(w);
  I.ensure_matrices();
  I.assemble(x, *I.Mp);
  Sensitivity S;
  S.p = I.np;
  const auto p = idx(I.np);
  S.sigma.assign(p * p, 0.0);
  const bool ok = I.ns->factorize();
  const auto th = I.theta_values();
  std::vector<real> col(x.size()), dw(idx(I.n)), dth(p);
  std::vector<std::vector<real>> z(p);
  for (sz k = 0; k < p; ++k) {
    std::fill(col.begin(), col.end(), 0.0);
    I.sys.parameter_jacobian(w, th, static_cast<index_t>(k), std::span<real>(col).first(idx(I.n)));
    if (ok) I.ns->solve_in_place(col);
    z[k] = col;
  }
  for (sz j = 0; j < p; ++j) {
    std::fill(dw.begin(), dw.end(), 0.0);
    std::fill(dth.begin(), dth.end(), 0.0);
    I.targets[j].gradient(w, th, dw, dth);
    for (sz k = 0; k < p; ++k) {
      real s = dth[k];
      for (sz i = 0; i < idx(I.n); ++i) s -= dw[i] * z[k][i];
      S.sigma[j * p + k] = ok ? s : std::numeric_limits<real>::quiet_NaN();
    }
  }
  S.scaled.resize(p * p);
  for (sz j = 0; j < p; ++j)
    for (sz k = 0; k < p; ++k)
      S.scaled[j * p + k] = S.sigma[j * p + k] * I.params[k].magnitude / I.targets[j].scale;
  std::vector<real> lu = S.scaled;
  std::vector<index_t> piv(p);
  const solver::LuReport rep = solver::lu_factor_checked(lu, static_cast<index_t>(p), piv);
  bool finite = ok && rep.ok();
  S.delta = std::numeric_limits<real>::quiet_NaN();
  if (finite) {
    // ADR 0089 §4.4: the same routine and table as the rank check.
    const SvdVerdict sv = decide_rank(S.scaled, static_cast<index_t>(p), solver::rounding_bound(I.nops), false, true);
    S.evaluated = sv.outcome != RankOutcome::not_evaluated;
    S.deficient = sv.outcome == RankOutcome::deficient;
    S.sigma_min = sv.sigma_min;
    S.sigma_max = sv.sigma_max;
    S.delta = sv.delta;
    // Not evaluated: no condition number (NaN, as before); evaluated: inf if sigma_min = 0.
    S.condition = !S.evaluated ? std::numeric_limits<real>::quiet_NaN() : (S.sigma_min > 0 ? S.sigma_max / S.sigma_min : inf);
  }
  // D49: without a decided outcome only the pivot test decides.
  S.deficient = !finite || S.deficient;
  S.sign.resize(p);
  S.sign_as_declared.resize(p);
  for (sz j = 0; j < p; ++j) {
    const real d = S.sigma[j * p + j];
    S.sign[j] = d > 0 ? 1 : (d < 0 ? -1 : 0);
    S.sign_as_declared[j] = I.params[j].expected_sign == 0 || I.params[j].expected_sign == S.sign[j];
  }
  return S;
}

CalibrationReport SteadyDriver::calibrate(std::span<real> w) {
  auto& I = *impl_;
  expects(!I.targets.empty(), "SteadyDriver::calibrate: no targets");
  expects(w.size() == idx(I.n), "SteadyDriver::calibrate: size");
  CalibrationReport rep;
  const auto p = idx(I.np);
  const auto th0 = I.theta_values();
  rep.y0.resize(p);
  for (sz j = 0; j < p; ++j) rep.y0[j] = I.targets[j].value(w, th0);
  rep.sensitivity = sensitivity(w);
  auto finish = [&](Status st, std::string msg) {
    rep.status = st;
    rep.message = std::move(msg);
    if (!rep.sensitivity.evaluated)
      rep.message += "; singular values of Sigma not evaluated (the enclosure does not decide, D49, ADR 0089): pivot test only";
    rep.theta = I.theta_values();
    rep.admissible.resize(p);
    for (sz k = 0; k < p; ++k) rep.admissible[k] = I.params[k].admissible();
    I.active = false;
    for (sz j = 0; j < p; ++j) I.ybar[j] = I.targets[j].target;
    return rep;
  };
  if (rep.sensitivity.deficient)
    return finish(Status::unsolvable,
                  "sensitivity matrix rank deficient (T8 Prop. 8.1): a target does not depend on "
                  "its parameter; not iterated on");
  I.active = true;
  I.last_piv = {};
  real s = 0, ds = 1;
  std::vector<real> x = I.pack(w);  // [w, lambda, theta]
  for (;;) {
    const bool to_end = ds == 1 - s;
    const real st = to_end ? 1.0 : s + ds;
    for (sz j = 0; j < p; ++j) I.ybar[j] = rep.y0[j] + st * (I.targets[j].target - rep.y0[j]);
    std::vector<real> xt = x;
    Certificate c = I.certify_x(xt, {});
    rep.counts.add(c.counts);
    rep.stage2_pivots = I.last_piv;
    if (c.status == Status::certified) {
      x = xt;
      s = st;
      rep.path.push_back(s);
      rep.certificate = c;
      I.unpack(x, w);
      if (to_end) return finish(Status::certified, "stage 2 certified");
      ds = 1 - s;
      continue;
    }
    if (c.message.rfind("certificate solve not converged", 0) != 0) {
      rep.certificate = c;
      I.unpack(x, w);
      return finish(Status::not_certified, c.message);
    }
    ++rep.failed_solves;
    ds /= 2;
    if (ds < step_tol()) {
      rep.certificate = c;
      I.unpack(x, w);
      return finish(Status::stalled, "target-path increment < u^(2/3)");
    }
  }
}

RankReport SteadyDriver::rank_check(std::span<const real> w, bool calibration, const RankOptions& opt) {
  const auto t_start = std::chrono::steady_clock::now();
  auto& I = *impl_;
  expects(!calibration || !I.targets.empty(), "SteadyDriver::rank_check: no targets");
  I.active = calibration;
  I.shift.clear();
  const std::vector<real> x = I.pack(w);
  const Impl::D17 d = I.d17(x);
  const auto N = x.size();
  std::vector<real> A = I.Mj->to_dense();
  for (sz i = 0; i < N; ++i)
    for (sz j = 0; j < N; ++j) A[i * N + j] *= (d.T[i] > 0 ? d.U[j] / d.T[i] : 0.0);
  RankReport r;
  const real nan = std::numeric_limits<real>::quiet_NaN();
  r.gamma_n = solver::rounding_bound(I.nops);
  std::vector<real> lu = A;
  std::vector<index_t> piv(N);
  const solver::LuReport lr = solver::lu_factor_checked(lu, static_cast<index_t>(N), piv);
  r.pivot_failure = !lr.ok();
  // ADR 0091 §2.2: the unmodified rows through the solved rows, with the LU factors just made.
  if (opt.unmodified != nullptr && !opt.replaced_rows.empty()) {
    auto& Iu = *opt.unmodified->impl_;
    expects(Iu.n == I.n, "SteadyDriver::rank_check: the unmodified system has another layout");
    r.replaced.resize(opt.replaced_rows.size());
    const real gu = solver::rounding_bound(Iu.nops);
    Iu.active = false;
    Iu.shift.clear();
    const std::vector<real> xu = Iu.pack(w);
    const Impl::D17 du = Iu.d17(xu);
    const std::vector<real> Ju = Iu.Mj->to_dense();
    const sz Nu = idx(Iu.dim());
    // Border columns correspond only where both systems have the same borders, by identity
    // (id, column, row, invariant) and the same multipliers; else only the field columns.
    bool same_borders = Iu.nl == I.nl && Iu.lambda == I.lambda;
    for (index_t k = 0; same_borders && k < I.nl; ++k) {
      const auto& bu = Iu.borders[idx(k)];
      const auto& bs = I.borders[idx(k)];
      same_borders = bu.id == bs.id && bu.column == bs.column && bu.row == bs.row && bu.invariant == bs.invariant;
    }
    const sz ncol = same_borders ? std::min(N, Nu) : idx(I.n);
    std::vector<real> H(N);
    I.residual(x, H);
    std::vector<real> sj(N);
    for (sz j = 0; j < N; ++j) sj[j] = H[j] == 0 ? 0.0 : (d.T[j] > 0 ? std::abs(H[j]) / (r.gamma_n * d.T[j]) : inf);
    std::vector<real> y(N), jrow(N);
    for (sz k = 0; k < opt.replaced_rows.size(); ++k) {
      auto& rb = r.replaced[k];
      rb.row = opt.replaced_rows[k];
      rb.gamma_u = gu;
      expects(rb.row < idx(I.n), "SteadyDriver::rank_check: replaced row index");
      if (r.pivot_failure) continue;
      std::fill(jrow.begin(), jrow.end(), 0.0);
      if (du.T[rb.row] > 0)
        for (sz j = 0; j < ncol; ++j) jrow[j] = Ju[rb.row * Nu + j] * d.U[j] / du.T[rb.row];
      y = jrow;
      solver::lu_solve_transpose(lu, static_cast<index_t>(N), piv, y);
      real sum = 0, ymax = 0;
      sz jmax = 0;
      for (sz j = 0; j < N; ++j) {
        sum += std::abs(y[j]) * (1 + sj[j]);
        if (!(std::abs(y[j]) <= ymax)) {
          ymax = std::abs(y[j]);
          jmax = j;
        }
      }
      rb.y_max = ymax;
      rb.y_max_index = jmax;
      real rmax = 0, dmax = 0;
      for (sz j = 0; j < N; ++j) {
        real r_j = -jrow[j], den = std::abs(jrow[j]);
        for (sz i = 0; i < N; ++i) {
          r_j += A[i * N + j] * y[i];
          den += std::abs(A[i * N + j] * y[i]);
        }
        rmax = std::isnan(r_j) ? std::numeric_limits<real>::quiet_NaN() : std::max(rmax, std::abs(r_j));
        dmax = std::max(dmax, den);
      }
      rb.y_residual = dmax > 0 ? rmax / dmax : rmax;
      rb.sum = sum;
      rb.bound = 1 + (r.gamma_n / gu) * sum;
      rb.available = std::isfinite(rb.bound) && rb.bound * gu < 1;
    }
  }
  // ADR 0089 §2 to §4: direct enclosure; Jacobi refinement in the band.
  SvdVerdict sv = decide_rank(A, static_cast<index_t>(N), r.gamma_n, r.pivot_failure, opt.refine, opt.oracle);
  r.oracle_sigma_min = sv.oracle_sigma_min;
  r.oracle_sigma_max = sv.oracle_sigma_max;
  r.oracle_delta = sv.oracle_delta;
  r.method = sv.method;
  r.sigma_min = sv.sigma_min;
  r.sigma_max = sv.sigma_max;
  r.delta = sv.delta;
  r.sigma_min_lower = sv.sigma_min - sv.delta;
  r.ratio = sv.sigma_max > 0 ? sv.sigma_min / sv.sigma_max : (std::isnan(sv.sigma_max) ? nan : 0);
  r.refinement_ran = sv.refinement_ran;
  r.refinement_converged = sv.refinement_converged;
  r.refinement_sweeps = sv.refinement_sweeps;
  r.seconds_reduction = sv.seconds_reduction;
  r.outcome = sv.outcome;
  // The singular vector of sigma_min: inverse iteration on the LU factors of the pivot test; if
  // the pivot test failed, from jacobi_svd if it converged (ADR 0089 §2.3).
  r.rho = nan;
  if (!r.pivot_failure) {
    const InverseIteration ii = inverse_iteration(A, lu, piv, static_cast<index_t>(N));
    r.singular_vector = ii.v;
    r.rho = ii.rho;
    r.inverse_iteration_steps = ii.steps;
  } else if (!sv.V.empty()) {
    r.singular_vector.resize(N);
    for (sz i = 0; i < N; ++i) r.singular_vector[i] = sv.V[i * N + (N - 1)];
    r.rho = rayleigh_rho(A, r.singular_vector);
  }
  // Guard (ADR 0089 §3.3): rho is an upper bound of sigma_min up to the rounding of one product,
  // at most 2 gamma_{N+3} ||A||_F; it must not lie below the lower end of the enclosure.
  if (std::isfinite(r.rho) && std::isfinite(r.sigma_min_lower)) {
    const real rounding = 2 * solver::rounding_bound(static_cast<long>(N) + 3) * frobenius_upper_bound(A);
    if (r.rho + rounding < r.sigma_min_lower) {
      r.guard_violated = true;
      r.outcome = RankOutcome::not_evaluated;
    }
  }
  r.evaluated = r.outcome != RankOutcome::not_evaluated;
  // "Not evaluated": deficient reports the pivot test alone (D49).
  r.deficient = r.evaluated ? r.outcome == RankOutcome::deficient : r.pivot_failure;
  if (!r.singular_vector.empty()) {
    std::vector<index_t> order(N);
    std::iota(order.begin(), order.end(), index_t{0});
    std::sort(order.begin(), order.end(), [&](index_t a, index_t b) {
      return std::abs(r.singular_vector[idx(a)]) > std::abs(r.singular_vector[idx(b)]);
    });
    order.resize(std::min<sz>(N, 8));
    r.largest_components = order;
  }
  I.active = false;
  r.seconds_total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  return r;
}

// ------------------------------------------------------------------------------------------
bool jacobi_svd(std::span<const real> a, index_t rows, index_t cols, std::vector<real>& sigma,
                std::vector<real>& V, int* sweeps_out) {
  const auto m = idx(rows), n = idx(cols);
  expects(a.size() == m * n, "jacobi_svd: size");
  // Columns of A (column-major copy) and of V.
  std::vector<real> C(m * n), W(n * n, 0.0);
  for (sz i = 0; i < m; ++i)
    for (sz j = 0; j < n; ++j) C[j * m + i] = a[i * n + j];
  for (sz j = 0; j < n; ++j) W[j * n + j] = 1;
  // A pair is orthogonal when |a_i . a_j| <= pair_tol |a_i| |a_j|: eps sqrt(m), the size of the rounding error of
  // an inner product of m terms. Below that level a rotation cannot lower the computed value, and a
  // threshold of eps alone leaves the sweeps rotating at the noise of the matrix until the cap (the
  // bordered ring of test_network_steady, n = 78, whose Jacobian carries round-off from the star
  // solves, ADR 0088 §2.1). Ruling: ADR 0090.
  const real pair_tol = eps * std::sqrt(static_cast<real>(m));
  // Resource limit (D49, a path parameter): at most jacobi_max_sweeps sweeps.
  bool converged = false;
  int sweeps = 0;
  for (int sweep = 0; sweep < jacobi_max_sweeps && !converged; ++sweep) {
    ++sweeps;
    bool rotated = false;
    for (sz i = 0; i + 1 < n; ++i)
      for (sz j = i + 1; j < n; ++j) {
        real al = 0, be = 0, ga = 0;
        for (sz k = 0; k < m; ++k) {
          al += C[i * m + k] * C[i * m + k];
          be += C[j * m + k] * C[j * m + k];
          ga += C[i * m + k] * C[j * m + k];
        }
        if (ga == 0 || !(std::abs(ga) > pair_tol * std::sqrt(al * be))) continue;
        rotated = true;
        const real zeta = (be - al) / (2 * ga);
        const real t = (zeta >= 0 ? 1.0 : -1.0) / (std::abs(zeta) + std::sqrt(1 + zeta * zeta));
        const real c = 1 / std::sqrt(1 + t * t), s = c * t;
        for (sz k = 0; k < m; ++k) {
          const real xi = C[i * m + k], xj = C[j * m + k];
          C[i * m + k] = c * xi - s * xj;
          C[j * m + k] = s * xi + c * xj;
        }
        for (sz k = 0; k < n; ++k) {
          const real xi = W[i * n + k], xj = W[j * n + k];
          W[i * n + k] = c * xi - s * xj;
          W[j * n + k] = s * xi + c * xj;
        }
      }
    if (!rotated) converged = true;
  }
  std::vector<real> sv(n);
  for (sz j = 0; j < n; ++j) {
    real s = 0;
    for (sz k = 0; k < m; ++k) s += C[j * m + k] * C[j * m + k];
    sv[j] = std::sqrt(s);
  }
  std::vector<sz> ord(n);
  std::iota(ord.begin(), ord.end(), sz{0});
  std::sort(ord.begin(), ord.end(), [&](sz x, sz y) { return sv[x] > sv[y]; });
  sigma.resize(n);
  V.assign(n * n, 0.0);
  for (sz k = 0; k < n; ++k) {
    sigma[k] = sv[ord[k]];
    for (sz r = 0; r < n; ++r) V[r * n + k] = W[ord[k] * n + r];
  }
  if (sweeps_out) *sweeps_out = sweeps;
  return converged;
}

}  // namespace stdg::steady
