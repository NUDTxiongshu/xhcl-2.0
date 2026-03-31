#ifndef __SYCL_AXPY_FP32_IMPL_CPP__
#define __SYCL_AXPY_FP32_IMPL_CPP__

#include "sycl_axpy_impl.hpp"

namespace xhcl {
namespace ops {
namespace axpy_base {

void axpy_forward_fp32(::sycl::queue *sycl_queue, int n, float *alpha,
                       ::sycl::buffer<float> *x_buffer, int incx,
                       ::sycl::buffer<float> *y_buffer, int incy) {
  DEBUG("axpy sycl fp32 enter!\n");
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto x_data =
        x_buffer->template get_access<::sycl::access::mode::read_write>(cgh);
    auto y_data =
        y_buffer->template get_access<::sycl::access::mode::read_write>(cgh);
    float axpy_value = *(alpha);
    cgh.parallel_for<class axpy_kernel_f32>(n, [=](auto idx) {
      int x_idx = 1 + (idx - 1) * incx;
      int y_idx = 1 + (idx - 1) * incy;
      if (x_idx < n && y_idx < n) {
        y_data[y_idx] += x_data[x_idx] * axpy_value;
      }
    });
  });
}

}  // namespace axpy_base
}  // namespace ops
}  // namespace xhcl
#endif  //  __SYCL_AXPY_FP32_IMPL_CPP__
