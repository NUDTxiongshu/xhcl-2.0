#ifndef __SYCL_AXPY_IMPL_HPP__
#define __SYCL_AXPY_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

namespace xhcl {
namespace ops {

class axpy_sycl : public axpy_factor {
 public:
  void impl(xhcl::handle &handle, int n, void *alpha, xhcl::tensor &x,
            int incx, xhcl::tensor &y, int incy) override;
  static std::unique_ptr<axpy_factor> creator() {
    return std::make_unique<axpy_sycl>();
  }
};

namespace axpy_base {
void axpy_forward_fp32(::sycl::queue *sycl_queue, int n, float *alpha,
                       ::sycl::buffer<float> *x_buffer, int incx,
                       ::sycl::buffer<float> *y_buffer, int incy);
}
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_AXPY_IMPL_HPP__
