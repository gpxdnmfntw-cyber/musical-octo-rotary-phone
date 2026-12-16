#pragma once
// Minimal dependency-free test harness. Owner: lead.
// Usage:
//   STDG_TEST(name) { STDG_CHECK(cond); STDG_CHECK_CLOSE(a, b, tol); }
//   int main() { return stdg::test::run_all(); }

#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <string>
#include <vector>

namespace stdg::test {

struct Case {
  const char* name;
  std::function<void()> fn;
};

inline std::vector<Case>& registry() {
  static std::vector<Case> r;
  return r;
}

inline int& failures() {
  static int f = 0;
  return f;
}

struct Registrar {
  Registrar(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); }
};

inline void report(const char* file, int line, const std::string& msg) {
  ++failures();
  std::fprintf(stderr, "  FAIL %s:%d: %s\n", file, line, msg.c_str());
}

inline int run_all() {
  int failed_cases = 0;
  for (const auto& c : registry()) {
    const int before = failures();
    try {
      c.fn();
    } catch (const std::exception& e) {
      report(__FILE__, __LINE__, std::string("uncaught exception: ") + e.what());
    }
    const bool ok = failures() == before;
    std::printf("[%s] %s\n", ok ? " OK " : "FAIL", c.name);
    if (!ok) ++failed_cases;
  }
  std::printf("%zu cases, %d failed\n", registry().size(), failed_cases);
  return failed_cases == 0 ? 0 : 1;
}

}  // namespace stdg::test

#define STDG_TEST_CAT2(a, b) a##b
#define STDG_TEST_CAT(a, b) STDG_TEST_CAT2(a, b)
#define STDG_TEST(name)                                                                  \
  static void name();                                                                    \
  static const ::stdg::test::Registrar STDG_TEST_CAT(stdg_reg_, name){#name, &name};     \
  static void name()

#define STDG_CHECK(cond)                                                                 \
  do {                                                                                   \
    if (!(cond)) ::stdg::test::report(__FILE__, __LINE__, "check failed: " #cond);       \
  } while (false)

#define STDG_CHECK_CLOSE(a, b, tol)                                                      \
  do {                                                                                   \
    const double stdg_a_ = static_cast<double>(a);                                       \
    const double stdg_b_ = static_cast<double>(b);                                       \
    const double stdg_t_ = static_cast<double>(tol);                                     \
    if (!(std::abs(stdg_a_ - stdg_b_) <= stdg_t_)) {                                     \
      char stdg_buf_[256];                                                               \
      std::snprintf(stdg_buf_, sizeof stdg_buf_, "%s = %.17g vs %s = %.17g (tol %.3g)",   \
                    #a, stdg_a_, #b, stdg_b_, stdg_t_);                                  \
      ::stdg::test::report(__FILE__, __LINE__, stdg_buf_);                               \
    }                                                                                    \
  } while (false)
