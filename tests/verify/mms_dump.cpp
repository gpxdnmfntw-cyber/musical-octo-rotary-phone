// Reads lines "L A0 aA th0 th1 g rho0 ar wr u0 au wu p0 ap wp gamma pinf q s t" from stdin and
// prints the generated MMS sources "S_m S_q S_E" with 17 digits (used by mms_gen.py check).
#include <cstdio>

#include "stdg/verify/mms_generated.hpp"

int main() {
  using namespace stdg::verify::mms::gen;
  Params P{};
  EosParams e{};
  double s = 0, t = 0;
  while (std::scanf("%lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf",
                    &P.L, &P.A0, &P.aA, &P.th0, &P.th1, &P.g, &P.rho0, &P.ar, &P.wr, &P.u0, &P.au,
                    &P.wu, &P.p0, &P.ap, &P.wp, &e.gamma, &e.pinf, &e.q, &s, &t) == 20) {
    const Source S = source(P, e, s, t);
    std::printf("%.17g %.17g %.17g\n", S.m, S.q, S.e);
  }
  return 0;
}
