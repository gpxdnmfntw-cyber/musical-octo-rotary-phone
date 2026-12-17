// Slab system assembly. Owner: WP L0-D.

#include "stdg/dg/slab_system.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include "stdg/solver/scaling.hpp"

namespace stdg::dg {

index_t SlabSystem::add(SlabComponent& c) {
  const index_t n = c.size();
  expects(n > 0, "SlabSystem::add: component size > 0");
  const auto bs = c.block_sizes();
  expects(std::accumulate(bs.begin(), bs.end(), index_t{0}) == n,
          "SlabSystem::add: block sizes must sum to the component size");
  comp_.push_back(&c);
  off_.push_back(off_.back() + n);
  return static_cast<index_t>(comp_.size()) - 1;
}

std::span<real> SlabSystem::slice(std::span<real> all, index_t c) const {
  const auto i = static_cast<std::size_t>(c);
  return all.subspan(static_cast<std::size_t>(off_.at(i)),
                     static_cast<std::size_t>(off_.at(i + 1) - off_[i]));
}

std::span<const real> SlabSystem::slice(std::span<const real> all, index_t c) const {
  const auto i = static_cast<std::size_t>(c);
  return all.subspan(static_cast<std::size_t>(off_.at(i)),
                     static_cast<std::size_t>(off_.at(i + 1) - off_[i]));
}

void SlabSystem::residual(std::span<const real> u, std::span<real> f) const {
  expects(u.size() == static_cast<std::size_t>(size()) && f.size() == u.size(),
          "SlabSystem::residual: sizes");
  const SlabState s(u, off_);
  for (std::size_t c = 0; c < comp_.size(); ++c) {
    const auto ci = static_cast<index_t>(c);
    comp_[c]->residual(s, ci, slice(f, ci));
  }
}

bool SlabSystem::d17_terms(const SlabState& u0, index_t c, std::span<real> U,
                           std::span<real> T) const {
  const SlabComponent& comp = *comp_[static_cast<std::size_t>(c)];
  if (!comp.magnitude(u0, c, U)) return false;
  expects(comp.operation_count() > 0,
          "SlabSystem: a component with magnitude() needs operation_count() > 0");
  // T = |J| U from the own diagonal Jacobian block.
  std::fill(T.begin(), T.end(), 0.0);
  const auto bs = comp.block_sizes();
  if (comp.line_shape().available) {
    const auto K = static_cast<index_t>(bs.size());
    const index_t b = bs.front();
    BlockTridiagonal L(K, b, comp.line_shape().periodic);
    L.set_zero();
    comp.line_jacobian(u0, c, L);
    const auto bb = static_cast<std::size_t>(b);
    for (index_t e = 0; e < K; ++e) {
      const auto o = static_cast<std::size_t>(e) * bb;
      auto add = [&](std::span<real> B, index_t col_elem) {
        if (col_elem < 0 || col_elem >= K) return;
        const auto oc = static_cast<std::size_t>(col_elem) * bb;
        for (std::size_t r = 0; r < bb; ++r)
          for (std::size_t k = 0; k < bb; ++k) T[o + r] += std::abs(B[r * bb + k]) * U[oc + k];
      };
      const bool per = comp.line_shape().periodic;
      add(L.diag(e), e);
      add(L.lower(e), e > 0 ? e - 1 : (per ? K - 1 : -1));
      add(L.upper(e), e + 1 < K ? e + 1 : (per ? 0 : -1));
    }
  } else {
    solver::BlockJacobi P(bs);
    P.set_zero();
    comp.block_jacobian(u0, c, P, 0);
    for (index_t e = 0; e < P.num_blocks(); ++e) {
      const auto b = static_cast<std::size_t>(P.block_size(e));
      const auto o = static_cast<std::size_t>(P.offset(e));
      const auto B = P.block(e);
      for (std::size_t r = 0; r < b; ++r)
        for (std::size_t k = 0; k < b; ++k) T[o + r] += std::abs(B[r * b + k]) * U[o + k];
    }
  }
  return true;
}

void SlabSystem::d17_scaling(const SlabState& u0, std::span<real> us, std::span<real> fs,
                             TermSource terms) const {
  const auto n = static_cast<std::size_t>(size());
  ptc_mass_.assign(n, 0.0);
  // 1. U and T of every component that provides magnitude(); the others keep scaling().
  std::vector<real> U(n, 0.0), T(n, 0.0);
  std::vector<char> d17(comp_.size(), 0);
  for (std::size_t c = 0; c < comp_.size(); ++c) {
    const auto ci = static_cast<index_t>(c);
    d17[c] = d17_terms(u0, ci, slice(std::span<real>(U), ci), slice(std::span<real>(T), ci)) ? 1 : 0;
    if (!d17[c]) {
      comp_[c]->scaling(u0, ci, slice(us, ci), slice(fs, ci));
      auto m = slice(std::span<real>(ptc_mass_), ci);
      const auto uc = slice(std::span<const real>(us), ci);
      const auto fc = slice(std::span<const real>(fs), ci);
      for (std::size_t i = 0; i < m.size(); ++i) m[i] = uc[i] / fc[i];
    }
  }
  if (std::none_of(d17.begin(), d17.end(), [](char x) { return x != 0; })) return;
  // 2. T from the held linearization (ADR 0054 section 5; production profile only).
  if (terms == TermSource::held && !refresh_terms_ && held_T_.size() == n) {
    T = held_T_;
    ++terms_age_;
  } else {
    held_T_ = T;
    terms_age_ = 0;
    refresh_terms_ = false;
  }
  // 3. Residual fields over the whole solve: (field family, field id) -> one group.
  std::vector<index_t> group(n, 0);
  std::vector<std::pair<const void*, index_t>> keys;
  for (std::size_t c = 0; c < comp_.size(); ++c) {
    if (!d17[c]) continue;
    const auto ci = static_cast<index_t>(c);
    auto g = std::span<index_t>(group).subspan(static_cast<std::size_t>(offset(ci)),
                                               static_cast<std::size_t>(comp_[c]->size()));
    comp_[c]->residual_fields(g);
    const void* fam = comp_[c]->residual_field_family();
    if (fam == nullptr) fam = comp_[c];  // the component's fields are its own
    std::vector<index_t> local;  // own field id -> group id
    for (index_t& x : g) {
      expects(x >= 0, "SlabSystem: residual field ids >= 0");
      const auto l = static_cast<std::size_t>(x);
      if (l >= local.size()) local.resize(l + 1, -1);
      if (local[l] < 0) {
        const std::pair<const void*, index_t> k{fam, x};
        const auto it = std::find(keys.begin(), keys.end(), k);
        local[l] = static_cast<index_t>(it - keys.begin());
        if (it == keys.end()) keys.push_back(k);
      }
      x = local[l];
    }
  }
  // 4. Predictor residual and S_i = T_i max(B_f/T_f, 100 gamma_n/u^(1/3)) (ADR 0054).
  std::vector<real> f0(n);
  residual(u0.all(), f0);
  for (std::size_t c = 0; c < comp_.size(); ++c)
    if (!d17[c])  // rows of other components enter no field
      for (real& x : slice(std::span<real>(f0), static_cast<index_t>(c))) x = 0;
  for (const real x : f0) expects(std::isfinite(x), "SlabSystem: D17 needs a finite predictor residual");
  std::vector<real> Bp(n, 0.0);
  solver::field_predictor_scale(f0, T, group, Bp);
  for (std::size_t c = 0; c < comp_.size(); ++c) {
    if (!d17[c]) continue;
    const auto ci = static_cast<index_t>(c);
    solver::d17_scales(slice(std::span<const real>(U), ci), slice(std::span<const real>(T), ci),
                       slice(std::span<const real>(Bp), ci), comp_[c]->operation_count(),
                       slice(us, ci), slice(fs, ci), slice(std::span<real>(ptc_mass_), ci));
  }
}

void SlabSystem::refresh_terms() noexcept { refresh_terms_ = true; }

solver::NonlinearProblem SlabSystem::problem(ProblemOptions opt) const {
  expects(!comp_.empty(), "SlabSystem::problem: no components");
  solver::NonlinearProblem p;
  p.size = size();
  p.residual = [this](std::span<const real> u, std::span<real> f) {
    try {
      residual(u, f);
    } catch (const InadmissibleState&) {
      return solver::CallbackStatus::inadmissible;
    }
    return solver::CallbackStatus::ok;
  };
  if (opt.preconditioner == Preconditioner::block_jacobi) {
    for (const SlabComponent* c : comp_) {
      const auto bs = c->block_sizes();
      p.block_sizes.insert(p.block_sizes.end(), bs.begin(), bs.end());
    }
    p.block_jacobian = [this](std::span<const real> u, std::span<const real> /*f*/,
                              solver::BlockJacobi& P) {
      const SlabState s(u, off_);
      index_t first = 0;
      try {
        for (std::size_t c = 0; c < comp_.size(); ++c) {
          comp_[c]->block_jacobian(s, static_cast<index_t>(c), P, first);
          first += static_cast<index_t>(comp_[c]->block_sizes().size());
        }
      } catch (const InadmissibleState&) {
        return solver::CallbackStatus::inadmissible;
      }
      return solver::CallbackStatus::ok;
    };
  }
  if (opt.preconditioner == Preconditioner::line) {
    for (const SlabComponent* c : comp_) {
      expects(c->line_shape().available,
              "SlabSystem: line preconditioner requested but a component has no line Jacobian");
      const auto bs = c->block_sizes();
      for (const index_t b : bs) expects(b == bs.front(), "SlabSystem: line needs equal blocks");
    }
    p.prec_setup = [this](std::span<const real> u, std::span<const real> /*f*/) {
      const SlabState s(u, off_);
      if (lines_.size() != comp_.size()) {
        lines_.clear();
        for (const SlabComponent* c : comp_) {
          const auto bs = c->block_sizes();
          lines_.emplace_back(static_cast<index_t>(bs.size()), bs.front(), c->line_shape().periodic);
        }
      }
      for (std::size_t c = 0; c < comp_.size(); ++c) {
        lines_[c].set_zero();
        try {
          comp_[c]->line_jacobian(s, static_cast<index_t>(c), lines_[c]);
        } catch (const InadmissibleState&) {
          return solver::CallbackStatus::inadmissible;
        }
        if (!lines_[c].factorize()) return solver::CallbackStatus::unrecoverable;
      }
      return solver::CallbackStatus::ok;
    };
    p.prec_solve = [this](std::span<const real> /*u*/, std::span<const real> /*f*/,
                          std::span<real> v) {
      for (std::size_t c = 0; c < comp_.size(); ++c)
        lines_[c].solve_in_place(slice(v, static_cast<index_t>(c)));
      return solver::CallbackStatus::ok;
    };
  }
  p.scaling = [this, terms = opt.terms](std::span<const real> u0, std::span<real> us,
                                        std::span<real> fs) {
    d17_scaling(SlabState(u0, off_), us, fs, terms);
  };
  // PTC mass (used only when PTC runs): D17 diag(T/U), else u_scale/f_scale. Called by the
  // wrapper right after p.scaling with the same initial guess.
  p.ptc_mass = [this](std::span<const real> /*u0*/, std::span<real> mass) {
    if (ptc_mass_.size() == mass.size()) std::copy(ptc_mass_.begin(), ptc_mass_.end(), mass.begin());
  };
  if (opt.exact_jv) {
    p.jac_times_vec = [this](std::span<const real> u, std::span<const real> v,
                             std::span<real> jv, bool /*new_u*/) {
      const SlabState su(u, off_);
      const SlabState sv(v, off_);
      for (std::size_t c = 0; c < comp_.size(); ++c) {
        const auto ci = static_cast<index_t>(c);
        bool provided = false;
        try {
          provided = comp_[c]->jacobian_times_vector(su, sv, ci, slice(jv, ci));
        } catch (const InadmissibleState&) {
          return solver::CallbackStatus::inadmissible;
        }
        if (!provided) {
          throw contract_violation("SlabSystem: exact_jv requested but a component has no J v");
        }
      }
      return solver::CallbackStatus::ok;
    };
  }
  return p;
}

}  // namespace stdg::dg
