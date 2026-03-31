#ifndef __SYCL_SCAL_FP32_IMPL_CPP__
#define __SYCL_SCAL_FP32_IMPL_CPP__

#include "sycl_scal_impl.hpp"

namespace xhcl {
namespace ops {
namespace scal_base {

void scal_forward_fp32(::sycl::queue *sycl_queue, int n, float *alpha,
                       ::sycl::buffer<float> *input_buffer, int incx) {
  DEBUG("scal sycl fp32 enter!\n");
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    float scal_value = *(alpha);
    cgh.parallel_for<class scal_kernel_f32>(n, [=](auto idx) {
      int idx_actual = 1 + (idx - 1) * incx;
      if (idx_actual < n) {
        input_data[idx_actual] *= scal_value;
      }
    });
  });
}

}  // namespace scal_base
}  // namespace ops
}  // namespace xhcl
#endif  //  __SYCL_SCAL_FP32_IMPL_CPP__
