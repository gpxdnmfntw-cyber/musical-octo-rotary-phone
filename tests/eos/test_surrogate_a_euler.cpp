// Candidate (A) satisfies the L1-A Euler EOS concept and works through its `thermo` helper.
// Built only when stdg/euler/eos.hpp is present (L1-A, PR #41).

#include <cmath>
#include <random>

#include "eos/surrogate_a_fit.hpp"
#include "stdg/eos/surrogate_a/euler_adapter.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::eos::surrogate_a;
using namespace stdg::eos::surrogate_a::testing;

static_assert(stdg::euler::Eos<euler_eos>);

STDG_TEST(euler_thermo_matches_native_state) {
  const auto tb = make_liquid(2);
  const euler_eos eos(tb->view());
  std::mt19937 g(4);
  std::uniform_real_distribution<real> u(-0.9, 0.9);
  for (int k = 0; k < 50; ++k) {
    const auto [rho, e] = patch_point(tb->patches[static_cast<std::size_t>(k) % 2], u(g), u(g));
    const auto n = eos.base().state<real>(rho, e);
    const auto t = stdg::euler::thermo<real>(eos, rho, e);
    STDG_CHECK_CLOSE(t.p, n.p, 1e-12 * std::abs(n.p));
    STDG_CHECK_CLOSE(t.c2, n.c2, 1e-9 * n.c2);       // c^2 = p_rho + p p_e / rho^2 from the concept
    STDG_CHECK_CLOSE(t.p_rho, n.p_rho, 1e-12 * std::abs(n.p_rho));
    const real e_back = eos.internal_energy(rho, n.p);
    STDG_CHECK_CLOSE(e_back, e, 1e-8 * std::abs(e));
  }
}

int main() { return stdg::test::run_all(); }
