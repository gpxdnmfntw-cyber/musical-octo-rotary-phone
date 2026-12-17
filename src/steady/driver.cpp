// Steady-state driver (WP-SS, issue #88). See include/stdg/steady/driver.hpp and T8 (PR #123).

#include "stdg/steady/driver.hpp"

#include <kinsol/kinsol.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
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
    for (const auto& bd : borders)
      expects(bd.column.size() == idx(n) && bd.row.size() == idx(n), "SteadyDriver: border sizes");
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
      real ul = 0;
      for (sz i = 0; i < idx(n); ++i)
        if (borders[k].column[i] != 0) ul = std::max(ul, Tw[i] / std::abs(borders[k].column[i]));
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
    solver::residual_group_max(H, d.group, d.B);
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
      return ns->factorize(sh) ? solver::CallbackStatus::ok : solver::CallbackStatus::unrecoverable;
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
    return c;
  }

  // ---------------------------------------------------------------- Algorithm 4.8
  ContinuationReport algorithm_4_8(std::vector<real>& x, const ContinuationOptions& opt) {
    ContinuationReport rep;
    const real fnormtol = solver::kinsol_default_fnormtol();
    const real igf = solver::kinsol_initial_guess_factor;
    real dtau = 0.5, last_finite = 0.5;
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
      xk = x;
      // Step 3: one default KINSOL solve.
      const solver::SolveResult r = kin.solve(x);
      rep.counts.add(r.stats);
      shift.clear();
      fixed_scaling = false;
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
    return rep;
  }

  ContinuationReport wrapper(std::vector<real>& x, const ContinuationOptions& opt) {
    ContinuationReport rep;
    shift.clear();
    fixed_scaling = false;
    solver::KinsolOptions o = defaults(opt.kinsol);
    o.ptc = opt.ptc;
    o.ptc.mode = solver::PtcMode::only;
    o.ptc.mass.clear();
    solver::KinsolSolver kin(ctx, problem(), o);
    const solver::SolveResult r = kin.solve(x);
    rep.counts.add(r.stats);
    rep.pseudo_steps = r.stats.ptc_steps;
    rep.rejected_steps = r.stats.ptc_rejected_steps;
    rep.final_dtau = r.stats.ptc_final_dt;
    rep.message = r.message;
    rep.status = r.converged() ? Status::not_certified
                             : (r.status == solver::SolveStatus::stalled ? Status::stalled : Status::failed);
    return rep;
  }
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

std::vector<real> SteadyDriver::row_magnitudes(std::span<const real> w) {
  auto& I = *impl_;
  I.active = false;
  return I.d17(I.pack(w)).T;
}

real SteadyDriver::rounding_bound() const noexcept { return solver::rounding_bound(impl_->nops); }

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
  std::vector<real> sv, V;
  bool finite = ok && rep.ok();
  if (finite) {
    jacobi_svd(S.scaled, static_cast<index_t>(p), static_cast<index_t>(p), sv, V);
    S.sigma_max = sv.front();
    S.sigma_min = sv.back();
    S.condition = S.sigma_min > 0 ? S.sigma_max / S.sigma_min : inf;
  }
  S.deficient = !finite || S.sigma_min <= solver::rounding_bound(I.nops) * S.sigma_max;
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
  real s = 0, ds = 1;
  std::vector<real> x = I.pack(w);  // [w, lambda, theta]
  for (;;) {
    const bool to_end = ds == 1 - s;
    const real st = to_end ? 1.0 : s + ds;
    for (sz j = 0; j < p; ++j) I.ybar[j] = rep.y0[j] + st * (I.targets[j].target - rep.y0[j]);
    std::vector<real> xt = x;
    Certificate c = I.certify_x(xt, {});
    rep.counts.newton += c.counts.newton;
    rep.counts.solves += c.counts.solves;
    rep.counts.residuals += c.counts.residuals;
    rep.counts.krylov += c.counts.krylov;
    rep.counts.prec_setups += c.counts.prec_setups;
    rep.counts.initial_guess_returns += c.counts.initial_guess_returns;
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

RankReport SteadyDriver::rank_check(std::span<const real> w, bool calibration) {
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
  r.gamma_n = solver::rounding_bound(I.nops);
  std::vector<real> lu = A;
  std::vector<index_t> piv(N);
  const solver::LuReport lr = solver::lu_factor_checked(lu, static_cast<index_t>(N), piv);
  r.pivot_failure = !lr.ok();
  std::vector<real> sv, V;
  jacobi_svd(A, static_cast<index_t>(N), static_cast<index_t>(N), sv, V);
  r.sigma_max = sv.front();
  r.sigma_min = sv.back();
  r.ratio = r.sigma_max > 0 ? r.sigma_min / r.sigma_max : 0;
  r.deficient = r.pivot_failure || !(r.sigma_min > r.gamma_n * r.sigma_max);
  r.singular_vector.resize(N);
  for (sz i = 0; i < N; ++i) r.singular_vector[i] = V[i * N + (N - 1)];
  std::vector<index_t> order(N);
  std::iota(order.begin(), order.end(), index_t{0});
  std::sort(order.begin(), order.end(), [&](index_t a, index_t b) {
    return std::abs(r.singular_vector[idx(a)]) > std::abs(r.singular_vector[idx(b)]);
  });
  order.resize(std::min<sz>(N, 8));
  r.largest_components = order;
  I.active = false;
  return r;
}

// ------------------------------------------------------------------------------------------
void jacobi_svd(std::span<const real> a, index_t rows, index_t cols, std::vector<real>& sigma,
                std::vector<real>& V) {
  const auto m = idx(rows), n = idx(cols);
  expects(a.size() == m * n, "jacobi_svd: size");
  // Columns of A (column-major copy) and of V.
  std::vector<real> C(m * n), W(n * n, 0.0);
  for (sz i = 0; i < m; ++i)
    for (sz j = 0; j < n; ++j) C[j * m + i] = a[i * n + j];
  for (sz j = 0; j < n; ++j) W[j * n + j] = 1;
  // Resource limit (listed): at most 100 sweeps; Jacobi converges quadratically in practice.
  for (int sweep = 0; sweep < 100; ++sweep) {
    bool rotated = false;
    for (sz i = 0; i + 1 < n; ++i)
      for (sz j = i + 1; j < n; ++j) {
        real al = 0, be = 0, ga = 0;
        for (sz k = 0; k < m; ++k) {
          al += C[i * m + k] * C[i * m + k];
          be += C[j * m + k] * C[j * m + k];
          ga += C[i * m + k] * C[j * m + k];
        }
        if (ga == 0 || !(std::abs(ga) > eps * std::sqrt(al * be))) continue;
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
    if (!rotated) break;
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
}

}  // namespace stdg::steady
