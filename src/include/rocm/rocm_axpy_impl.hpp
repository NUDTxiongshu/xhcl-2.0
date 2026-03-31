#ifndef __ROCM_AXPY_IMPL_HPP__
#define __ROCM_AXPY_IMPL_HPP__

#include "rocm_common_impl.hpp"
#include "sycl_axpy_impl.hpp"

namespace xhcl {
namespace ops {

class axpy_rocm : public axpy_factor {
 public:
  void impl(xhcl::handle &handle, int n, void *alpha, xhcl::tensor &x, int incx,
            xhcl::tensor &y, int incy) override;
  static std::unique_ptr<axpy_factor> creator() {
    return std::make_unique<axpy_rocm>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_AXPY_IMPL_HPP__
