#ifndef __SYCL_MAX_POOL_INDICES_IMPL_HPP__
#define __SYCL_MAX_POOL_INDICES_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

namespace xhcl {
namespace cnn {
// SYCL is the base impl

class sycl_max_pool_indices_tensor : public max_pool_indices_impl {
 public:
  void max_pool2d_indices(xhcl::handle &handle, xhcl::tensor &input,
                          xhcl::tensor &output,
                          xhcl::tensor &output_indices,
                          xhcl::dims kernel_size, xhcl::dims stride,
                          xhcl::dims dilation,
                          xhcl::dims padding) override;
};

namespace cnn_base {
void max_pool2d_fp32_indices(xhcl::handle &handle,
                             ::sycl::buffer<float> *input,
                             ::sycl::buffer<float> *output,
                             ::sycl::buffer<int> *output_indices,
                             xhcl::dims kernel_size, xhcl::dims stride,
                             xhcl::dims adims, xhcl::dims dilation,
                             xhcl::dims padding);

void max_pool2d_fp16_indices(xhcl::handle &handle,
                             ::sycl::buffer<::sycl::half> *input,
                             ::sycl::buffer<::sycl::half> *output,
                             ::sycl::buffer<int> *output_indices,
                             xhcl::dims kernel_size, xhcl::dims stride,
                             xhcl::dims adims, xhcl::dims dilation,
                             xhcl::dims padding);
}  // namespace cnn_base
}  // namespace cnn
}  // namespace xhcl

#endif  // __SYCL_MAX_POOL_IMPL_HPP__
