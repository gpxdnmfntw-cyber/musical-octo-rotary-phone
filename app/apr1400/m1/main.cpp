// Command-line driver of gate M1 (WP-S1, issue #89).
//
//   apr1400_m1 --net app/apr1400/primary.net --plant app/apr1400/plant.kv --out results.json
//              [--pump-table FILE] [--degree 4] [--pump-fit-order 128]
//
// Prints the run report and writes the results file of the WP-ACC checker. The gate verdict
// is the checker's (app/apr1400/validation/acceptance.py RESULTS --gate M1), not this
// program's. Exit status: 0 the results file was written, 1 an input could not be read or
// built, 2 bad arguments.

#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

#include "m1.hpp"

int main(int argc, char** argv) {
  stdg::apr1400::M1Options opt;
  std::string out;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("missing value after " + a);
      return argv[++i];
    };
    try {
      if (a == "--net") opt.net_path = value();
      else if (a == "--plant") opt.plant_path = value();
      else if (a == "--out") out = value();
      else if (a == "--pump-table") opt.pump_table = value();
      else if (a == "--eos-table") opt.eos_table = value();
      else if (a == "--state-file") opt.state_file = value();
      else if (a == "--degree") opt.degree = std::stoi(value());
      else if (a == "--pump-fit-order") opt.pump_fit_order = static_cast<std::size_t>(std::stoul(value()));
      else throw std::invalid_argument("unknown argument " + a);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "apr1400_m1: %s\n", e.what());
      return 2;
    }
  }
  if (opt.net_path.empty() || opt.plant_path.empty() || out.empty()) {
    std::fprintf(stderr, "usage: apr1400_m1 --net FILE --plant FILE --out FILE [--pump-table FILE] [--eos-table FILE [--state-file FILE]] [--degree N] [--pump-fit-order M]\n");
    return 2;
  }
  try {
    const auto run = stdg::apr1400::run_m1(opt);
    std::fputs(stdg::apr1400::report(run).c_str(), stdout);
    stdg::steady::write_json(run.evidence, out);
    std::printf("results file: %s\n", out.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "apr1400_m1: %s\n", e.what());
    return 1;
  }
  return 0;
}
