#pragma once
// Adapter of the candidate (B) EOS to the L1-A EOS concept (stdg/euler/eos.hpp, as posted
// on issue #51): p(rho, e) with first and second partials and the evaluation status, and
// the inverse e(rho, p). WP L2-C (issue #54).
//
// Include this header only where stdg/euler/eos.hpp exists. The adapter is stateless
// (option (i) with the cold start), so that one call per state is a function of (rho, e),
// as the kernels assume.

#include "stdg/eos/surrogate_b/eos.hpp"
#include "stdg/euler/eos.hpp"

namespace stdg::eos::surrogate_b {

struct euler_eos {
  const helmholtz_eos* eos = nullptr;

  [[nodiscard]] euler::eos_point pressure(real rho, real e) const noexcept {
    const pressure_point s = eos->pressure(rho, e);
    euler::eos_point q{};
    q.p = s.p;
    q.p_rho = s.p_rho;
    q.p_e = s.p_e;
    q.p_rhorho = s.p_rhorho;
    q.p_rhoe = s.p_rhoe;
    q.p_ee = s.p_ee;
    // The status member and its numbering (0 in_table, 1 extended, 2 invalid) are those of
    // the concept's final version; set it where the concept header provides it.
    if constexpr (requires { q.status; })
      q.status = static_cast<decltype(q.status)>(static_cast<int>(s.st));
    return q;
  }
  [[nodiscard]] real internal_energy(real rho, real p) const noexcept { return eos->internal_energy(rho, p); }
};

static_assert(euler::Eos<euler_eos>);

}  // namespace stdg::eos::surrogate_b
