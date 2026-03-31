#ifndef __SYCL_MAX_POOL_IMPL_HPP__
#define __SYCL_MAX_POOL_IMPL_HPP__

// #include "src_common.hpp"
// #include "sycl_common_impl.hpp"

#include "cnn_impl.hpp"
#include "common_impl.hpp"
#include "sycl_common_impl.hpp"
#include "tensor_common.hpp"
#include "xhcl/cnn.hpp"

namespace xhcl {
namespace cnn {
// SYCL is the base impl

class maxpool2d_sycl : public maxpool2d_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::dims &kernel_size, xhcl::dims &stride, xhcl::dims dilation,
            xhcl::dims padding) override;
  static std::unique_ptr<maxpool2d_factor> creator() {
    return std::make_unique<maxpool2d_sycl>();
  }
};

namespace cnn_base {
void max_pool2d_fp32(xhcl::handle &handle, ::sycl::buffer<float> *input,
                     ::sycl::buffer<float> *output, xhcl::dims kernel_size,
                     xhcl::dims stride, xhcl::dims idims,
                     xhcl::dims dilation, xhcl::dims paddding);

void max_pool2d_k3_s2(xhcl::handle &handle, ::sycl::buffer<float> *input,
                      ::sycl::buffer<float> *output, xhcl::dims kernel_size,
                      xhcl::dims stride, xhcl::dims idims,
                      xhcl::dims dilation, xhcl::dims paddding);

void max_pool2d_fp16(xhcl::handle &handle,
                     ::sycl::buffer<::sycl::half> *input,
                     ::sycl::buffer<::sycl::half> *output,
                     xhcl::dims kernel_size, xhcl::dims stride,
                     xhcl::dims idims, xhcl::dims dilation,
                     xhcl::dims paddding);

void max_pool2d_fp32_noparams(xhcl::handle &handle,
                              ::sycl::buffer<float> *input,
                              ::sycl::buffer<float> *output,
                              ::sycl::buffer<int> *pool_params, int NC);

}  // namespace cnn_base
}  // namespace cnn
}  // namespace xhcl

#endif  // __SYCL_MAX_POOL_IMPL_HPP__
