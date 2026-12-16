// RAII serial N_Vector. Owner: WP L0-C.

#include "stdg/solver/vector.hpp"

#include <algorithm>
#include <stdexcept>

namespace stdg::solver {

std::span<real> as_span(N_Vector v) noexcept {
  if (v == nullptr) return {};
  return {N_VGetArrayPointer_Serial(v), static_cast<std::size_t>(N_VGetLength_Serial(v))};
}

std::span<const real> as_const_span(N_Vector v) noexcept { return as_span(v); }

Vector::Vector(const Context& ctx, index_t n) {
  expects(n >= 0, "Vector: n >= 0");
  v_ = N_VNew_Serial(static_cast<sunindextype>(n), ctx.get());
  if (v_ == nullptr) throw std::runtime_error("N_VNew_Serial failed");
  fill(real{0});
}

Vector Vector::wrap(const Context& ctx, std::span<real> data) {
  N_Vector v = N_VMake_Serial(static_cast<sunindextype>(data.size()), data.data(), ctx.get());
  if (v == nullptr) throw std::runtime_error("N_VMake_Serial failed");
  return Vector(v);
}

Vector::~Vector() {
  if (v_ != nullptr) N_VDestroy(v_);
}

Vector& Vector::operator=(Vector&& o) noexcept {
  if (this != &o) {
    if (v_ != nullptr) N_VDestroy(v_);
    v_ = o.v_;
    o.v_ = nullptr;
  }
  return *this;
}

index_t Vector::size() const noexcept {
  return v_ == nullptr ? 0 : static_cast<index_t>(N_VGetLength_Serial(v_));
}

void Vector::assign(std::span<const real> src) {
  auto dst = span();
  expects(src.size() == dst.size(), "Vector::assign: size mismatch");
  std::copy(src.begin(), src.end(), dst.begin());
}

void Vector::fill(real value) noexcept {
  auto dst = span();
  std::fill(dst.begin(), dst.end(), value);
}

}  // namespace stdg::solver
