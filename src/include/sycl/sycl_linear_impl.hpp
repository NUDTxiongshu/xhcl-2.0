#ifndef __SYCL_LINEAR_IMPL_HPP__
#define __SYCL_LINEAR_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

#define GROUP_SIZE 256
#define MAX_THREAD 256 * 128

namespace xhcl {
namespace ops {

// SYCL is the base impl.

class linear_sycl : public linear_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::tensor &weight, xhcl::tensor &bias,
            bool aten_linear_option) override;
  static std::unique_ptr<linear_factor> creator() {
    return std::make_unique<linear_sycl>();
  }
};

namespace linear_base {
void linear_forward_fp32(xhcl::handle &handle, sycl::buffer<float> *input,
                         sycl::buffer<float> *output,
                         sycl::buffer<float> *weight, sycl::buffer<float> *bias,
                         int input_size, int output_size);
void linear_forward_fp16(xhcl::handle &handle,
                         sycl::buffer<::sycl::half> *input,
                         sycl::buffer<::sycl::half> *output,
                         sycl::buffer<::sycl::half> *weight,
                         sycl::buffer<::sycl::half> *bias, int input_size,
                         int output_size);
void aten_linear_forward_fp32(xhcl::handle &handle, sycl::buffer<float> *input,
                              sycl::buffer<float> *output,
                              sycl::buffer<float> *weight,
                              sycl::buffer<float> *bias, int input_size,
                              int output_size, int batch_size);
void aten_linear_forward_fp16(xhcl::handle &handle,
                              sycl::buffer<::sycl::half> *input,
                              sycl::buffer<::sycl::half> *output,
                              sycl::buffer<::sycl::half> *weight,
                              sycl::buffer<::sycl::half> *bias, int input_size,
                              int output_size);
}  // namespace linear_base

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_LINEAR_IMPL_HPP__
