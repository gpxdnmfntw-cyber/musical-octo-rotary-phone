#pragma once
// RAII serial N_Vector with zero-copy std::span view. Owner: WP L0-C.

#include <span>

#include <nvector/nvector_serial.h>

#include "stdg/core.hpp"
#include "stdg/solver/context.hpp"

namespace stdg::solver {

/// Zero-copy view of the data of a serial N_Vector (no ownership).
[[nodiscard]] std::span<real> as_span(N_Vector v) noexcept;
[[nodiscard]] std::span<const real> as_const_span(N_Vector v) noexcept;

/// Move-only owner of a serial `N_Vector`.
///
/// Either owns its storage (`Vector(ctx, n)`, zero-initialised) or wraps
/// caller-owned contiguous storage without copying (`Vector::wrap`). In both
/// cases `N_VDestroy` is called on destruction; for a wrapped vector this frees
/// only the N_Vector header, never the caller's data.
class Vector {
public:
  Vector() = default;
  Vector(const Context& ctx, index_t n);
  [[nodiscard]] static Vector wrap(const Context& ctx, std::span<real> data);

  ~Vector();
  Vector(const Vector&) = delete;
  Vector& operator=(const Vector&) = delete;
  Vector(Vector&& o) noexcept : v_(o.v_) { o.v_ = nullptr; }
  Vector& operator=(Vector&& o) noexcept;

  [[nodiscard]] N_Vector get() const noexcept { return v_; }
  [[nodiscard]] bool empty() const noexcept { return v_ == nullptr; }
  [[nodiscard]] index_t size() const noexcept;
  [[nodiscard]] std::span<real> span() noexcept { return as_span(v_); }
  [[nodiscard]] std::span<const real> span() const noexcept { return as_const_span(v_); }
  [[nodiscard]] real* data() noexcept { return span().data(); }

  /// Copy `src` into the vector (sizes must match).
  void assign(std::span<const real> src);
  void fill(real value) noexcept;

private:
  explicit Vector(N_Vector v) noexcept : v_(v) {}
  N_Vector v_ = nullptr;
};

}  // namespace stdg::solver
