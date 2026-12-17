// Slab system assembly. Owner: WP L0-D.

#include "stdg/dg/slab_system.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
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

namespace {

// T += |M| U for row-major b x b block M at rows o, columns oc.
void add_abs(std::span<const real> M, std::span<const real> U, std::span<real> T, std::size_t o,
             std::size_t oc, std::size_t b) {
  for (std::size_t r = 0; r < b; ++r)
    for (std::size_t k = 0; k < b; ++k) T[o + r] += std::abs(M[r * b + k]) * U[oc + k];
}

void terms_line(const BlockTridiagonal& L, std::span<const real> U, std::span<real> T) {
  const index_t K = L.rows();
  const auto bb = static_cast<std::size_t>(L.block_size());
  const bool per = L.periodic();
  for (index_t e = 0; e < K; ++e) {
    const auto o = static_cast<std::size_t>(e) * bb;
    auto add = [&](std::span<const real> B, index_t col_elem) {
      if (col_elem < 0 || col_elem >= K) return;
      add_abs(B, U, T, o, static_cast<std::size_t>(col_elem) * bb, bb);
    };
    add(L.diag(e), e);
    add(L.lower(e), e > 0 ? e - 1 : (per ? K - 1 : -1));
    add(L.upper(e), e + 1 < K ? e + 1 : (per ? 0 : -1));
  }
}

void terms_blocks(const solver::BlockJacobi& P, std::span<const real> U, std::span<real> T) {
  for (index_t e = 0; e < P.num_blocks(); ++e) {
    const auto b = static_cast<std::size_t>(P.block_size(e));
    const auto o = static_cast<std::size_t>(P.offset(e));
    add_abs(P.block(e), U, T, o, o, b);
  }
}

}  // namespace

bool SlabSystem::at_lin_point(std::span<const real> u) const {
  return !lin_u_.empty() && lin_u_.size() == u.size() &&
         std::memcmp(lin_u_.data(), u.data(), u.size() * sizeof(real)) == 0;
}

void SlabSystem::invalidate_linearization() const noexcept {
  std::fill(lines_ok_.begin(), lines_ok_.end(), char{0});
  for (Linearization& L : lin_) L.line_at_u = L.blocks_at_u = L.blocks_held = false;
  lin_u_.clear();
  ++lstats_.invalidations;
}

void SlabSystem::d17_terms(const SlabState& u0, index_t c, std::span<const real> U,
                           std::span<real> T, ScalingSource src) const {
  const auto ci = static_cast<std::size_t>(c);
  const SlabComponent& comp = *comp_[ci];
  Linearization& L = lin_[ci];
  std::fill(T.begin(), T.end(), 0.0);
  // T from the own diagonal Jacobian block: the line Jacobian if the component has one, else
  // the element blocks (PLAN.md D17). Held: the unfactorized Jacobian of the last setup.
  if (comp.line_shape().available) {
    if (src == ScalingSource::held && ci < lines_.size() && lines_ok_[ci] != 0) {
      ++lstats_.scaling_held;
      terms_line(lines_[ci], U, T);
      return;
    }
    const auto bs = comp.block_sizes();
    if (L.line.rows() != static_cast<index_t>(bs.size())) {
      L.line = BlockTridiagonal(static_cast<index_t>(bs.size()), bs.front(), comp.line_shape().periodic);
    }
    L.line.set_zero();
    comp.line_jacobian(u0, c, L.line);
    ++lstats_.assemblies;
    ++lstats_.scaling_recomputed;
    L.line_at_u = true;
    terms_line(L.line, U, T);
    return;
  }
  if (src == ScalingSource::held && L.blocks_held) {
    ++lstats_.scaling_held;
    terms_blocks(L.blocks, U, T);
    return;
  }
  if (L.blocks.num_blocks() == 0) L.blocks = solver::BlockJacobi(comp.block_sizes());
  L.blocks.set_zero();
  comp.block_jacobian(u0, c, L.blocks, 0);
  ++lstats_.assemblies;
  ++lstats_.scaling_recomputed;
  L.blocks_at_u = true;
  L.blocks_held = false;
  terms_blocks(L.blocks, U, T);
}

void SlabSystem::d17_scaling(const SlabState& u0, std::span<real> us, std::span<real> fs,
                             ScalingSource src) const {
  const auto n = static_cast<std::size_t>(size());
  ptc_mass_.assign(n, 0.0);
  // 1. U and T of every component that provides magnitude(); the others keep scaling().
  U_.assign(n, 0.0);
  T_.assign(n, 0.0);
  std::vector<char> d17(comp_.size(), 0);
  for (std::size_t c = 0; c < comp_.size(); ++c) {
    const auto ci = static_cast<index_t>(c);
    const auto Uc = slice(std::span<real>(U_), ci);
    if (comp_[c]->magnitude(u0, ci, Uc)) {
      expects(comp_[c]->operation_count() > 0,
              "SlabSystem: a component with magnitude() needs operation_count() > 0");
      d17[c] = 1;
      // T = |J| U from the own diagonal Jacobian block; with ScalingSource::held the J of the
      // last setup (ADR 0054 section 5, D80), U current.
      d17_terms(u0, ci, Uc, slice(std::span<real>(T_), ci), src);
    } else {
      comp_[c]->scaling(u0, ci, slice(us, ci), slice(fs, ci));
      auto m = slice(std::span<real>(ptc_mass_), ci);
      const auto uc = slice(std::span<const real>(us), ci);
      const auto fc = slice(std::span<const real>(fs), ci);
      for (std::size_t i = 0; i < m.size(); ++i) m[i] = uc[i] / fc[i];
    }
  }
  if (std::none_of(d17.begin(), d17.end(), [](char x) { return x != 0; })) return;
  // 2. Residual fields over the whole solve: (field family, field id) -> one group.
  field_.assign(n, 0);
  std::vector<std::pair<const void*, index_t>> keys;
  for (std::size_t c = 0; c < comp_.size(); ++c) {
    if (!d17[c]) continue;
    const auto ci = static_cast<index_t>(c);
    auto g = std::span<index_t>(field_).subspan(static_cast<std::size_t>(offset(ci)),
                                                static_cast<std::size_t>(comp_[c]->size()));
    comp_[c]->residual_fields(g);
    const void* fam = comp_[c]->residual_field_family();
    if (fam == nullptr) fam = comp_[c];  // the component's fields are its own
    std::vector<index_t> local;          // own field id -> group id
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
  // 3. Predictor residual (always current) and S_i = T_i max(B_f/T_f, 100 gamma_n/u^(1/3))
  //    (ADR 0054); B_f and T_f are maxima over the field in the whole system.
  f0_.resize(n);
  residual(u0.all(), f0_);
  for (std::size_t c = 0; c < comp_.size(); ++c)
    if (!d17[c])  // rows of other components enter no field
      for (real& x : slice(std::span<real>(f0_), static_cast<index_t>(c))) x = 0;
  for (const real x : f0_) expects(std::isfinite(x), "SlabSystem: D17 needs a finite predictor residual");
  B_.assign(n, 0.0);
  solver::field_predictor_scale(f0_, T_, field_, B_);
  for (std::size_t c = 0; c < comp_.size(); ++c) {
    if (!d17[c]) continue;
    const auto ci = static_cast<index_t>(c);
    solver::d17_scales(slice(std::span<const real>(U_), ci), slice(std::span<const real>(T_), ci),
                       slice(std::span<const real>(B_), ci), comp_[c]->operation_count(),
                       slice(us, ci), slice(fs, ci), slice(std::span<real>(ptc_mass_), ci));
  }
}

solver::NonlinearProblem SlabSystem::problem(ProblemOptions opt) const {
  expects(!comp_.empty(), "SlabSystem::problem: no components");
  lin_.resize(comp_.size());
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
  const bool held = opt.scaling_source == ScalingSource::held;
  if (opt.preconditioner == Preconditioner::block_jacobi) {
    for (const SlabComponent* c : comp_) {
      const auto bs = c->block_sizes();
      p.block_sizes.insert(p.block_sizes.end(), bs.begin(), bs.end());
    }
    p.block_jacobian = [this, held](std::span<const real> u, std::span<const real> /*f*/,
                                    solver::BlockJacobi& P) {
      const SlabState s(u, off_);
      const bool same = at_lin_point(u);
      index_t first = 0;
      try {
        for (std::size_t c = 0; c < comp_.size(); ++c) {
          Linearization& L = lin_[c];
          const index_t nb = static_cast<index_t>(comp_[c]->block_sizes().size());
          if (same && L.blocks_at_u) {
            // The scaling assembled these blocks at this u: copy instead of assembling.
            for (index_t e = 0; e < nb; ++e) {
              const auto src = std::as_const(L.blocks).block(e);
              std::copy(src.begin(), src.end(), P.block(first + e).begin());
            }
            ++lstats_.shared;
            L.blocks_at_u = false;
            L.blocks_held = true;
          } else {
            comp_[c]->block_jacobian(s, static_cast<index_t>(c), P, first);
            ++lstats_.assemblies;
            L.blocks_at_u = false;
            L.blocks_held = false;
            if (held) {  // keep the unfactorized blocks for the next scaling
              if (L.blocks.num_blocks() == 0) L.blocks = solver::BlockJacobi(comp_[c]->block_sizes());
              for (index_t e = 0; e < nb; ++e) {
                const auto src = std::as_const(P).block(first + e);
                std::copy(src.begin(), src.end(), L.blocks.block(e).begin());
              }
              L.blocks_held = true;
            }
          }
          first += nb;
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
        lines_ok_.assign(comp_.size(), 0);
      }
      const bool same = at_lin_point(u);
      for (std::size_t c = 0; c < comp_.size(); ++c) {
        lines_ok_[c] = 0;
        Linearization& L = lin_[c];
        if (same && L.line_at_u) {
          // The scaling assembled this line Jacobian at this u: factorize it (no copy).
          std::swap(lines_[c], L.line);
          L.line_at_u = false;
          ++lstats_.shared;
        } else {
          lines_[c].set_zero();
          try {
            comp_[c]->line_jacobian(s, static_cast<index_t>(c), lines_[c]);
          } catch (const InadmissibleState&) {
            return solver::CallbackStatus::inadmissible;
          }
          ++lstats_.assemblies;
        }
        if (!lines_[c].factorize()) return solver::CallbackStatus::unrecoverable;
        lines_ok_[c] = 1;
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
  p.scaling = [this, src = opt.scaling_source](std::span<const real> u0, std::span<real> us,
                                               std::span<real> fs) {
    const SlabState s(u0, off_);
    // A new linearization point: earlier scaling assemblies are not at u0.
    lin_u_.assign(u0.begin(), u0.end());
    for (Linearization& L : lin_) L.line_at_u = L.blocks_at_u = false;
    d17_scaling(s, us, fs, src);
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
