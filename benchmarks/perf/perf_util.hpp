#pragma once
// Shared helpers of the WP-PERF benchmark harness (issue #154, ADR 0052 §8): timing, the
// profiles of solver reuse, and the output (a Markdown table on stdout, one JSON file).
// The harness reports. It asserts nothing about a number and never fails on one (D42).

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/solver/kinsol_solver.hpp"

namespace stdg::perf {

using clk = std::chrono::steady_clock;
inline real secs(clk::time_point a) { return std::chrono::duration<real>(clk::now() - a).count(); }

/// Smallest time of one call of `f` over repeated batches of at least `min_total` seconds.
template <class F>
real time_of(F&& f, real min_total = 0.3) {
  real best = 1e300, total = 0;
  int reps = 1;
  while (total < min_total) {
    const auto t0 = clk::now();
    for (int i = 0; i < reps; ++i) f();
    const real t = secs(t0);
    total += t;
    best = std::min(best, t / reps);
    if (t < 0.02) reps *= 4;
  }
  return best;
}

/// A set of reuse settings (path parameters, D24 §2). `reference` is the verification profile:
/// no reuse, T recomputed at every slab's predictor.
struct Profile {
  const char* name;
  bool hold;
  long krylov_budget;
  dg::SlabSystem::ScalingSource source;
  [[nodiscard]] solver::PreconditionerReuse reuse() const { return {hold, krylov_budget, true}; }
};

/// The three profiles measured for every march. krylov_budget = 10 is the initial value of
/// ADR 0052 §4.5, not a tuned value.
inline std::vector<Profile> profiles() {
  using S = dg::SlabSystem::ScalingSource;
  return {{"reference", false, 0, S::recompute},
          {"held-P", true, 10, S::recompute},
          {"held-P+T", true, 10, S::held}};
}

/// Unit costs of one model, per element (seconds).
struct KernelRow {
  std::string model;
  int N = 0;
  long elements = 0, block = 0, unknowns = 0;
  real residual = 0, jv = 0, assembly = 0, factorization = 0, solve = 0;  // per element
};

/// A march of `slabs` slabs with one profile.
struct MarchRow {
  std::string model, profile, step;
  int N = 0;
  long elements = 0;
  real dt = 0;
  long slabs = 0, done = 0;
  real wall_mean = 0, wall_worst = 0;
  real newton = 0, krylov_per_newton = 0, setups = 0, assemblies = 0;  // per slab
  long held_starts = 0, budget_refreshes = 0, failure_refreshes = 0;
  real diff = -1;  ///< max_i |u_i - u_ref_i| / U_i of the final state against `reference` (-1: n/a)
  std::string failure;
  [[nodiscard]] real rt_factor() const { return dt > 0 ? wall_mean / dt : 0; }
};

struct Report {
  std::vector<KernelRow> kernels;
  std::vector<MarchRow> marches;
  std::string machine;

  void print_kernel(const KernelRow& k) const {
    std::printf("| %s | %d | %ld | %ld | %.3g | %.3g | %.4g | %.4g | %.3g |\n", k.model.c_str(), k.N, k.elements,
                k.block, 1e6 * k.residual, 1e6 * k.jv, 1e6 * k.assembly, 1e6 * k.factorization, 1e6 * k.solve);
    std::fflush(stdout);
  }
  static void kernel_header() {
    std::printf("\n| Model | N | Elements | Block | Residual | Exact J v | Assembly | Factorization | Solve |\n"
                "|---|---|---|---|---|---|---|---|---|\n");
  }
  static void march_header() {
    std::printf("\n| Model | N | Δt | Profile | Slabs | Wall per slab (worst) | Newton | Krylov/Newton | Set-ups | "
                "Assemblies | Held | Budget refresh | Failure refresh | Wall/simulated | Diff to reference |\n"
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
  }
  void print_march(const MarchRow& m) const {
    char diff[32];
    if (m.diff < 0) std::snprintf(diff, sizeof diff, "–");
    else std::snprintf(diff, sizeof diff, "%.1e", m.diff);
    std::printf("| %s | %d | %s | %s | %ld/%ld | %.3g ms (%.3g) | %.2f | %.2f | %.2f | %.2f | %ld | %ld | %ld | %.3g | %s%s%s |\n",
                m.model.c_str(), m.N, m.step.c_str(), m.profile.c_str(), m.done, m.slabs, 1e3 * m.wall_mean,
                1e3 * m.wall_worst, m.newton, m.krylov_per_newton, m.setups, m.assemblies, m.held_starts,
                m.budget_refreshes, m.failure_refreshes, m.rt_factor(), diff, m.failure.empty() ? "" : " FAILED: ",
                m.failure.c_str());
    std::fflush(stdout);
  }

  /// Machine-readable output (ADR 0053 §2: unit costs read at start-up).
  void write_json(const std::string& path) const {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (f == nullptr) {
      std::fprintf(stderr, "bench_perf: cannot write %s\n", path.c_str());
      return;
    }
    std::fprintf(f, "{\n  \"schema\": \"stdg-perf-1\",\n  \"machine\": \"%s\",\n  \"units\": \"seconds; kernels per element\",\n",
                 machine.c_str());
    std::fprintf(f, "  \"kernels\": [\n");
    for (std::size_t i = 0; i < kernels.size(); ++i) {
      const auto& k = kernels[i];
      std::fprintf(f,
                   "    {\"model\": \"%s\", \"N\": %d, \"elements\": %ld, \"block\": %ld, \"unknowns\": %ld, "
                   "\"residual\": %.4e, \"jv\": %.4e, \"assembly\": %.4e, \"factorization\": %.4e, \"solve\": %.4e}%s\n",
                   k.model.c_str(), k.N, k.elements, k.block, k.unknowns, k.residual, k.jv, k.assembly,
                   k.factorization, k.solve, i + 1 < kernels.size() ? "," : "");
    }
    std::fprintf(f, "  ],\n  \"marches\": [\n");
    for (std::size_t i = 0; i < marches.size(); ++i) {
      const auto& m = marches[i];
      std::fprintf(f,
                   "    {\"model\": \"%s\", \"N\": %d, \"elements\": %ld, \"dt\": %.6e, \"profile\": \"%s\", "
                   "\"slabs\": %ld, \"done\": %ld, \"wall_mean\": %.4e, \"wall_worst\": %.4e, \"newton\": %.3f, "
                   "\"krylov_per_newton\": %.3f, \"setups\": %.3f, \"assemblies\": %.3f, \"held_starts\": %ld, "
                   "\"budget_refreshes\": %ld, \"failure_refreshes\": %ld, \"rt_factor\": %.4e, \"diff\": %.3e, "
                   "\"converged\": %s}%s\n",
                   m.model.c_str(), m.N, m.elements, m.dt, m.profile.c_str(), m.slabs, m.done, m.wall_mean,
                   m.wall_worst, m.newton, m.krylov_per_newton, m.setups, m.assemblies, m.held_starts,
                   m.budget_refreshes, m.failure_refreshes, m.rt_factor(), m.diff,
                   m.failure.empty() ? "true" : "false", i + 1 < marches.size() ? "," : "");
    }
    std::fprintf(f, "  ]\n}\n");
    std::fclose(f);
  }
};

/// Accumulates the counters of the slabs of one march.
struct MarchCounter {
  MarchRow row;
  long newton = 0, krylov = 0, setups = 0;
  real wall = 0;
  void add(const solver::SolveResult& r, real w) {
    newton += r.stats.nonlinear_iterations;
    krylov += r.stats.linear_iterations;
    setups += r.stats.preconditioner_setups;
    row.held_starts += r.stats.held_starts;
    row.budget_refreshes += r.stats.budget_refreshes;
    row.failure_refreshes += r.stats.failure_refreshes;
    wall += w;
    row.wall_worst = std::max(row.wall_worst, w);
  }
  void finish(long attempts, long assemblies) {
    const real a = attempts > 0 ? static_cast<real>(attempts) : 1;
    row.wall_mean = wall / a;
    row.newton = static_cast<real>(newton) / a;
    row.krylov_per_newton = newton > 0 ? static_cast<real>(krylov) / static_cast<real>(newton) : 0;
    row.setups = static_cast<real>(setups) / a;
    row.assemblies = static_cast<real>(assemblies) / a;
  }
};

}  // namespace stdg::perf
