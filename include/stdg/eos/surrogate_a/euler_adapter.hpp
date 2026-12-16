#pragma once
// Adapter of the candidate-(A) EOS to the L1-A Euler EOS concept (stdg/euler/eos.hpp,
// PR #41). Owner: WP L2-B (issue #55). Include only where stdg/euler/eos.hpp exists.
//
// The concept asks for p(rho, e) with first and second partials (eos_point) and e(rho, p).
// The evaluation status of the concept (in_table / extended / invalid, under review in
// #41) is forwarded when eos_point carries a member `status` whose enumerators are named
// like ours; otherwise it is dropped here and available from entropy_eos::pressure().

#include "stdg/euler/eos.hpp"
#include "stdg/eos/surrogate_a/eos.hpp"

namespace stdg::eos::surrogate_a {

class euler_eos {
public:
  explicit euler_eos(table_view tb) : eos_(tb) {}
  [[nodiscard]] const entropy_eos& base() const noexcept { return eos_; }

  [[nodiscard]] stdg::euler::eos_point pressure(real rho, real e) const {
    const pressure_point q = eos_.pressure(rho, e);
    stdg::euler::eos_point P{};
    P.p = q.p;
    P.p_rho = q.p_rho;
    P.p_e = q.p_e;
    P.p_rhorho = q.p_rhorho;
    P.p_rhoe = q.p_rhoe;
    P.p_ee = q.p_ee;
    forward_status(P, q.status);
    return P;
  }
  [[nodiscard]] real internal_energy(real rho, real p) const { return eos_.internal_energy(rho, p); }

private:
  template <class P>
  static void forward_status(P& point, eval_status st) {
    if constexpr (requires { point.status; }) {
      using S = decltype(point.status);
      point.status = st == eval_status::in_table   ? S::in_table
                     : st == eval_status::extended ? S::extended
                                                   : S::invalid;
    }
  }
  entropy_eos eos_;
};

static_assert(stdg::euler::Eos<euler_eos>);

}  // namespace stdg::eos::surrogate_a
