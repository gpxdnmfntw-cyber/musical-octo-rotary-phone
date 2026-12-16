// Slab system assembly. Owner: WP L0-D.

#include "stdg/dg/slab_system.hpp"

#include <numeric>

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
  p.scaling = [this](std::span<const real> u0, std::span<real> us, std::span<real> fs) {
    const SlabState s(u0, off_);
    for (std::size_t c = 0; c < comp_.size(); ++c) {
      const auto ci = static_cast<index_t>(c);
      comp_[c]->scaling(s, ci, slice(us, ci), slice(fs, ci));
    }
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
