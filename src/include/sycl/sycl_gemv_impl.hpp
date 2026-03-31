#ifndef __SYCL_GEMV_IMPL_HPP__
#define __SYCL_GEMV_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

#define GROUP_SIZE 256
#define MAX_THREAD 256 * 128

namespace xhcl {
namespace ops {

// SYCL is the base impl.

class gemv_sycl : public gemv_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &x_tensor,
            xhcl::tensor &A_tensor, xhcl::tensor &y_tensor) override;
  static std::unique_ptr<gemv_factor> creator() {
    return std::make_unique<gemv_sycl>();
  }
};

namespace gemv_base {

void gemv_fp32(xhcl::handle &handle, sycl::buffer<float> *x,
               sycl::buffer<float> *A, sycl::buffer<float> *y, int M, int N);
void gemv_fp16(xhcl::handle &handle, sycl::buffer<::sycl::half> *x,
               sycl::buffer<::sycl::half> *A, sycl::buffer<::sycl::half> *y,
               int M, int N);

}  // namespace gemv_base

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_MEAN_IMPL_HPP__
