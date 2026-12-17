// Development probe of the M1 model: stage 1 solve, certificate (a)-(d), rank, state report.
//   apr1400_m1_probe --net F --plant F --eos F [--hfactor X] [--no-rank] [--as-drawn]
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
  std::printf("one residual: %.3f s\n", m.time_residual(w, theta, 2));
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
    for (const auto& e : m.rank(ctx, s1.w, theta, drawn))
      std::printf("rank [%s] n=%zu: evaluated %d deficient %d sigma_min/sigma_max %.4e gamma_n %.4e sigma_min %.4e sigma_max %.4e [%.1f s]\n",
                  e.what.c_str(), e.dimension, e.report.evaluated, e.report.deficient, e.report.ratio, e.report.gamma_n,
                  e.report.sigma_min, e.report.sigma_max, el());
  }
  for (const auto& [id, v] : m.quantities(s1.w, theta)) std::printf("  %-6s %.8g\n", id.c_str(), v);
  return 0;
}
