// D17 per-slab scaling of network slabs (PLAN.md D17, ADR 0017; WP L1-E): |M| x with
// low-rank faces expanded, residual groups, and SlabScaling against its definition.

#include <cmath>
#include <vector>

#include "precond_cases.hpp"
#include "stdg/precond/slab_scaling.hpp"
#include "stdg/solver/scaling.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::precond;
using namespace stdg::precond::testing;

namespace {
NetworkStructure small_tree() {
  NetworkStructure s;
  s.pipes = {{3, 6, 2, false}, {4, 6, 2, false}};
  s.nodes = {{2}, {3}};
  s.attachments = {{0, PipeEnd::right, 0}, {1, PipeEnd::left, 0}, {1, PipeEnd::right, 1}};
  s.globals = 1;
  return s;
}
}  // namespace

STDG_TEST(abs_apply_matches_dense) {
  NetworkMatrix M(small_tree());
  Lcg g{7};
  fill_network(M, g);
  const std::size_t n = sz(M.size());
  const auto A = M.to_dense();
  const auto x = random_vector(n, g);
  std::vector<real> xa(n), y(n), yd(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) xa[i] = std::abs(x[i]);
  M.abs_apply(xa, y);
  for (std::size_t i = 0; i < n; ++i) {
    real s = 0, mag = 0;
    for (std::size_t j = 0; j < n; ++j) {
      s += std::abs(A[i * n + j]) * xa[j];
      mag += std::abs(A[i * n + j]) * xa[j];
    }
    // to_dense forms low-rank entries as products; both sides sum n terms.
    STDG_CHECK(std::abs(y[i] - s) <= solver::rounding_bound(static_cast<long>(2 * n)) * 2 * mag);
  }
}

STDG_TEST(residual_groups_and_slab_scaling) {
  NetworkMatrix J(small_tree());
  Lcg g{11};
  fill_network(J, g);
  const std::size_t n = sz(J.size());
  const auto grp = network_residual_groups(J, 3);
  // Pipe rows: fields 0,0,1,1,2,2 per block of 6 -> groups 0..2 in every pipe (ADR 0054:
  // a field of the solve spans all pipes); border: own groups from 3.
  STDG_CHECK(grp[0] == 0 && grp[1] == 0 && grp[2] == 1 && grp[5] == 2 && grp[6] == 0);
  STDG_CHECK(grp[sz(J.pipe_offset(1))] == 0 && grp[sz(J.pipe_offset(1)) + 5] == 2);
  const index_t b0 = J.size() - J.border_size();
  for (index_t k = 0; k < J.border_size(); ++k) STDG_CHECK(grp[sz(b0 + k)] == 3 + k);

  std::vector<real> U(n), r0(n);
  for (std::size_t i = 0; i < n; ++i) {
    U[i] = 1.0 + static_cast<real>(i % 3) * 1e3;
    r0[i] = 1e-9 * g.next();
  }
  r0[4] = 0.0;
  SlabScaling sc;
  sc.compute(J, U, r0, grp, 64);
  std::vector<real> T(n), B(n), us(n), fs(n), m(n);
  J.abs_apply(U, T);
  solver::field_predictor_scale(r0, T, grp, B);
  solver::d17_scales(U, T, B, 64, us, fs, m);
  STDG_CHECK(sc.terms() == T && sc.predictor() == B);
  STDG_CHECK(sc.u_scale() == us && sc.f_scale() == fs && sc.ptc_mass() == m);
  std::vector<real> a(n), c(n), row(n), col(n);
  sc.apply(a, c);
  STDG_CHECK(a == us && c == fs);
  sc.equilibration(row, col);
  for (std::size_t i = 0; i < n; ++i) {
    // powers of two within a factor sqrt(2) of 1/T and U
    STDG_CHECK(row[i] * T[i] >= 0.70 && row[i] * T[i] <= 1.42);
    STDG_CHECK(col[i] / U[i] >= 0.70 && col[i] / U[i] <= 1.42);
    int er = 0, ec = 0;
    STDG_CHECK(std::frexp(row[i], &er) == 0.5 && std::frexp(col[i], &ec) == 0.5);
  }
}

int main() { return stdg::test::run_all(); }
