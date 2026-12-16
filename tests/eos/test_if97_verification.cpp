// Computer-program verification values of IAPWS R7-97(2012), Tables 5, 15, 18, 33,
// 35, 36, 42 and the B23 check value of Sec. 4. Each value printed in the release
// has 9 significant digits; the release's own requirement is agreement to that
// precision, so the tolerance is half a unit in the 9th digit relative to the
// leading digit: |rel. error| <= 5e-9 * 10 / (leading mantissa) -> we use 5e-9 on
// values normalised to [0.1, 1) mantissa, i.e. abs tol = 5e-10 * 10^(exponent+1).
// Every value below was also confirmed against the `iapws` package and, except
// Table 18 (metastable vapour, not in CoolProp), CoolProp's IF97 backend
// (tools/if97/README in the PR description gives the procedure).

#include <cmath>

#include "stdg/eos/if97/if97.hpp"
#include "test_util.hpp"

using namespace stdg::eos;
using namespace stdg::eos::if97;

namespace {

/// Half a unit in the 9th significant digit of x.
double ulp9(double x) {
  const double e = std::floor(std::log10(std::abs(x)));
  return 0.5 * std::pow(10.0, e - 8.0) * 1.0000001;
}

#define CHECK9(computed, table) STDG_CHECK_CLOSE(computed, table, ulp9(table))

struct Row {
  double T, p_MPa, v, h, u, s, cp, w;
};

void check_gibbs_rows(Equation eq, const Row* rows, int n) {
  for (int i = 0; i < n; ++i) {
    const Row& r = rows[i];
    const auto st = evaluate_pT(eq, r.p_MPa * 1e6, r.T);
    STDG_CHECK(st.has_value());
    if (!st) continue;
    const Properties& pr = st->props;
    CHECK9(pr.v, r.v);
    CHECK9(pr.h * 1e-3, r.h);
    CHECK9(pr.u * 1e-3, r.u);
    CHECK9(pr.s * 1e-3, r.s);
    CHECK9(pr.cp * 1e-3, r.cp);
    CHECK9(pr.w, r.w);
  }
}

}  // namespace

STDG_TEST(table5_region1) {
  const Row rows[] = {
      {300, 3, 0.100215168e-2, 0.115331273e3, 0.112324818e3, 0.392294792, 0.417301218e1,
       0.150773921e4},
      {300, 80, 0.971180894e-3, 0.184142828e3, 0.106448356e3, 0.368563852, 0.401008987e1,
       0.163469054e4},
      {500, 3, 0.120241800e-2, 0.975542239e3, 0.971934985e3, 0.258041912e1, 0.465580682e1,
       0.124071337e4},
  };
  check_gibbs_rows(Equation::region1, rows, 3);
}

STDG_TEST(table15_region2) {
  const Row rows[] = {
      {300, 0.0035, 0.394913866e2, 0.254991145e4, 0.241169160e4, 0.852238967e1,
       0.191300162e1, 0.427920172e3},
      {700, 0.0035, 0.923015898e2, 0.333568375e4, 0.301262819e4, 0.101749996e2,
       0.208141274e1, 0.644289068e3},
      {700, 30, 0.542946619e-2, 0.263149474e4, 0.246861076e4, 0.517540298e1, 0.103505092e2,
       0.480386523e3},
  };
  check_gibbs_rows(Equation::region2, rows, 3);
}

STDG_TEST(table18_region2_metastable) {
  const Row rows[] = {
      {450, 1, 0.192516540, 0.276881115e4, 0.257629461e4, 0.656660377e1, 0.276349265e1,
       0.498408101e3},
      {440, 1, 0.186212297, 0.274015123e4, 0.255393894e4, 0.650218759e1, 0.298166443e1,
       0.489363295e3},
      {450, 1.5, 0.121685206, 0.272134539e4, 0.253881758e4, 0.629170440e1, 0.362795578e1,
       0.481941819e3},
  };
  check_gibbs_rows(Equation::region2_meta, rows, 3);
  // The three points lie in the metastable-vapour domain of the supplementary equation.
  for (const auto& r : rows) {
    const auto st = evaluate_pT(Equation::region2_meta, r.p_MPa * 1e6, r.T);
    STDG_CHECK(st && st->validity == Validity::metastable);
  }
}

STDG_TEST(table42_region5) {
  const Row rows[] = {
      {1500, 0.5, 0.138455090e1, 0.521976855e4, 0.452749310e4, 0.965408875e1, 0.261609445e1,
       0.917068690e3},
      {1500, 30, 0.230761299e-1, 0.516723514e4, 0.447495124e4, 0.772970133e1, 0.272724317e1,
       0.928548002e3},
      {2000, 30, 0.311385219e-1, 0.657122604e4, 0.563707038e4, 0.853640523e1, 0.288569882e1,
       0.106736948e4},
  };
  check_gibbs_rows(Equation::region5, rows, 3);
}

STDG_TEST(table33_region3) {
  struct R3 {
    double T, rho, p, h, u, s, cp, w;
  };
  const R3 rows[] = {
      {650, 500, 0.255837018e2, 0.186343019e4, 0.181226279e4, 0.405427273e1, 0.138935717e2,
       0.502005554e3},
      {650, 200, 0.222930643e2, 0.237512401e4, 0.226365868e4, 0.485438792e1, 0.446579342e2,
       0.383444594e3},
      {750, 500, 0.783095639e2, 0.225868845e4, 0.210206932e4, 0.446971906e1, 0.634165359e1,
       0.760696041e3},
  };
  for (const auto& r : rows) {
    const auto st = evaluate_rhoT(Equation::region3, r.rho, r.T);
    STDG_CHECK(st.has_value());
    if (!st) continue;
    const Properties& pr = st->props;
    CHECK9(pr.p * 1e-6, r.p);
    CHECK9(pr.h * 1e-3, r.h);
    CHECK9(pr.u * 1e-3, r.u);
    CHECK9(pr.s * 1e-3, r.s);
    CHECK9(pr.cp * 1e-3, r.cp);
    CHECK9(pr.w, r.w);
    // Inverse: rho(p,T) recovers the density on the automatic branch.
    const auto inv = evaluate_pT(Equation::region3, pr.p, r.T);
    STDG_CHECK(inv.has_value());
    if (inv) STDG_CHECK_CLOSE(inv->props.rho, r.rho, 1e-12 * r.rho);
  }
}

STDG_TEST(table35_36_region4) {
  CHECK9(psat(300.0) * 1e-6, 0.353658941e-2);
  CHECK9(psat(500.0) * 1e-6, 0.263889776e1);
  CHECK9(psat(600.0) * 1e-6, 0.123443146e2);
  CHECK9(Tsat(0.1e6), 0.372755919e3);
  CHECK9(Tsat(1.0e6), 0.453035632e3);
  CHECK9(Tsat(10.0e6), 0.584149488e3);
}

STDG_TEST(b23_check_value) {
  // Sec. 4: T = 0.623150000e3 K <-> p = 0.165291643e2 MPa.
  CHECK9(p_b23(623.15) * 1e-6, 0.165291643e2);
  CHECK9(T_b23(0.165291643e2 * 1e6), 0.623150000e3);
}

STDG_TEST(region_selection) {
  STDG_CHECK(region_pT(3e6, 300) == Equation::region1);
  STDG_CHECK(region_pT(3.5e3, 300) == Equation::region2);
  STDG_CHECK(region_pT(30e6, 700) == Equation::region2);
  STDG_CHECK(region_pT(25.583702e6, 650) == Equation::region3);
  STDG_CHECK(region_pT(30e6, 2000) == Equation::region5);
  STDG_CHECK(region_pT(101e6, 500).error() == Error::out_of_domain);
  STDG_CHECK(region_pT(60e6, 1500).error() == Error::out_of_domain);
  STDG_CHECK(region_pT(1e6, 270).error() == Error::out_of_domain);
  STDG_CHECK(region_pT(std::nan(""), 300).error() == Error::invalid_input);
}

int main() { return stdg::test::run_all(); }
