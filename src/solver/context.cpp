// RAII SUNContext. Owner: WP L0-C.

#include "stdg/solver/context.hpp"

#include <stdexcept>
#include <string>

#include <sundials/sundials_errors.h>

namespace stdg::solver {

Context::Context() {
  if (SUNContext_Create(SUN_COMM_NULL, &ctx_) != SUN_SUCCESS || ctx_ == nullptr) {
    throw std::runtime_error("SUNContext_Create failed");
  }
  // Replace the default stderr logger by a handler that records the message.
  if (SUNContext_ClearErrHandlers(ctx_) != SUN_SUCCESS ||
      SUNContext_PushErrHandler(ctx_, &Context::error_handler, this) != SUN_SUCCESS) {
    SUNContext_Free(&ctx_);
    throw std::runtime_error("SUNContext: installing the error handler failed");
  }
}

Context::~Context() {
  if (ctx_ != nullptr) SUNContext_Free(&ctx_);
}

void Context::error_handler(int /*line*/, const char* func, const char* /*file*/,
                            const char* msg, SUNErrCode code, void* self,
                            SUNContext /*ctx*/) noexcept {
  // C callback: must not throw (std::string may throw bad_alloc).
  try {
    auto* c = static_cast<Context*>(self);
    c->last_error_ = std::string(func != nullptr ? func : "?") + ": " +
                     (msg != nullptr ? msg : SUNGetErrMsg(code));
  } catch (...) {
  }
}

}  // namespace stdg::solver
