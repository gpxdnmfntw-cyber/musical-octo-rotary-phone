// Development probe of the M1 model: stage 1 solve, certificate (a)-(d), rank, state report.
//   apr1400_m1_probe --net F --plant F --eos F [--hfactor X] [--no-rank] [--as-drawn]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

#include "model.hpp"

using namespace stdg;
using namespace stdg::apr1400;

int main(int argc, char** argv) {
  M1Options opt;
  std::string eos;
  real hf = 1;
  bool rank = true, drawn = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--net") opt.net_path = argv[++i];
    else if (a == "--plant") opt.plant_path = argv[++i];
    else if (a == "--eos") eos = argv[++i];
    else if (a == "--hfactor") hf = std::stod(argv[++i]);
    else if (a == "--no-rank") rank = false;
    else if (a == "--as-drawn") drawn = true;
  }
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const auto t0 = std::chrono::steady_clock::now();
  auto el = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  const PlantData plant = PlantData::load(opt.plant_path);
  M1Model m(opt, plant, eos, hf);
  std::printf("%s\nunknowns %zu, operation count %ld  [%.1f s]\n", m.eos_description().c_str(), m.unknowns(),
              m.operation_count(), el());
  solver::Context ctx;
  auto theta = m.initial_theta();
  auto w = m.initial_state();
  std::printf("initial state built [%.1f s]\n%s", el(), m.state_report(w).c_str());
  std::printf("%s\n", m.counter_report(w, theta).c_str());
  if (getenv("P4_TIME_ONLY")) return 0;
  auto s1 = m.stage1(ctx, w, theta);
  const auto& r = s1.report;
  std::printf("stage 1: %s, %ld pseudo steps (%ld rejected), Newton %ld, residuals %ld, krylov %ld; certificate %s, "
              "max scaled residual %.3e [%.1f s]\n  %s\n",
              steady::to_string(r.status), r.pseudo_steps, r.rejected_steps, r.counts.newton, r.counts.residuals,
              r.counts.krylov, steady::to_string(r.certificate.status), r.certificate.max_scaled_residual, el(),
              r.message.c_str());
  std::printf("%s", m.state_report(s1.w).c_str());
  if (rank) {
    auto line = [&](const char* tag, const steady::RankReport& rr, double sec) {
      std::printf("%s: outcome %s, evaluated %d, deficient %d, sigma~_min %.6e, sigma~_max %.6e, delta %.3e, delta/sigma~_min %.3e, "
                  "sigma~_min-delta %.6e, ratio %.3e, gamma_n %.3e [%.1f s]\n",
                  tag, steady::to_string(rr.outcome), rr.evaluated, rr.deficient, rr.sigma_min, rr.sigma_max, rr.delta,
                  rr.delta / rr.sigma_min, rr.sigma_min_lower, rr.ratio, rr.gamma_n, sec);
    };
    const auto tc = el();
    auto nc = m.certify(ctx, s1.w, theta);
    std::printf("certify total %.1f s\n", el() - tc);
    std::printf("certificate: %s (%s)\n  (a) unmodified %s s=%.3e\n  (b) solved %s s=%.3e\n", steady::to_string(nc.certificate.status),
                nc.certificate.message.c_str(), steady::to_string(nc.unmodified.status), nc.unmodified.max_scaled_residual,
                steady::to_string(nc.solved.status), nc.solved.max_scaled_residual);
    line("(c) solved rank", nc.rank, 0);
    const auto& sg = nc.stagnation;
    std::printf("(d) B %.6e (n %zu, gamma_n %.3e, s %.3e, sigma_min used %.6e): available %d stagnant %d\n", sg.factor, sg.dimension,
                sg.gamma_n, sg.scaled_residual, sg.sigma_min, sg.available(), sg.stagnant());
    for (const auto& b : sg.branches)
      std::printf("   branch %-10s max|u| %.3e bound velocity %.3e ratio %.3e\n", b.id.c_str(), b.max_velocity, b.bound_velocity, b.ratio);
    {
      const auto& dec = m.stagnant_pipe_names();
      std::string nm; real sm = 1e300;
      for (const auto& [n, u] : m.pipe_max_velocity(s1.w)) {
        if (std::find(dec.begin(), dec.end(), n) != dec.end()) continue;
        if (u < sm) { sm = u; nm = n; }
      }
      std::printf("   smallest max|u| over undeclared pipes: %.4e m/s (%s)\n", sm, nm.c_str());
    }
    if (drawn) {
      const auto t1 = el();
      for (const auto& e : m.rank(ctx, s1.w, theta, true)) line(e.what.c_str(), e.report, el() - t1);
    }
  }
  for (const auto& [id, v] : m.quantities(s1.w, theta)) std::printf("  %-6s %.8g\n", id.c_str(), v);
  return 0;
}
