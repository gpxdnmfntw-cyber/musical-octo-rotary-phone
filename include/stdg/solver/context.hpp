#pragma once
// RAII owner of a SUNDIALS context. Owner: WP L0-C.

#include <string>

#include <sundials/sundials_context.h>

namespace stdg::solver {

/// Owns a `SUNContext` (serial: communicator `SUN_COMM_NULL`).
///
/// The default SUNDIALS error handler (which prints to stderr) is replaced by a
/// handler that records the most recent error message; KinsolSolver includes it
/// in the exceptions/results it produces. Every SUNDIALS object (vectors, linear
/// solvers, KINSOL memory) created with a context must be destroyed before the
/// context. The object is pinned in memory (non-copyable, non-movable) because
/// the error handler holds its address.
class Context {
public:
  Context();
  ~Context();
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  Context(Context&&) = delete;
  Context& operator=(Context&&) = delete;

  [[nodiscard]] SUNContext get() const noexcept { return ctx_; }
  operator SUNContext() const noexcept { return ctx_; }  // NOLINT(google-explicit-constructor)

  /// Last error reported by SUNDIALS through this context ("" if none).
  [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }
  void clear_last_error() noexcept { last_error_.clear(); }

private:
  static void error_handler(int line, const char* func, const char* file, const char* msg,
                            SUNErrCode code, void* self, SUNContext ctx) noexcept;

  SUNContext ctx_ = nullptr;
  std::string last_error_;
};

}  // namespace stdg::solver
