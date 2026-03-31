#ifndef __SYCL_AVERAGE_POOL_IMPL_HPP__
#define __SYCL_AVERAGE_POOL_IMPL_HPP__

#include "cnn_impl.hpp"
#include "common_impl.hpp"
#include "sycl_common_impl.hpp"
#include "tensor_common.hpp"
#include "xhcl/cnn.hpp"

namespace xhcl {
namespace cnn {
// SYCL is the base impl

class avgpool2d_sycl : public avgpool2d_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::dims &kernel_size, xhcl::dims &stride,
            xhcl::dims padding) override;
  static std::unique_ptr<avgpool2d_factor> creator() {
    return std::make_unique<avgpool2d_sycl>();
  }
};

namespace cnn_base {
// fp16
void average_pool2d_fp16(xhcl::handle &handle,
                         ::sycl::buffer<::sycl::half> *input,
                         ::sycl::buffer<::sycl::half> *output,
                         xhcl::dims kernel_size, xhcl::dims stride,
                         xhcl::dims idims, xhcl::dims paddding);

void average_pool2d_universal_fp16(xhcl::handle &handle,
                                   ::sycl::buffer<::sycl::half> *input,
                                   ::sycl::buffer<::sycl::half> *output,
                                   xhcl::dims kernel_size, xhcl::dims stride,
                                   xhcl::dims idims, xhcl::dims padding);
void average_pool2d_k2_s1_fp16(xhcl::handle &handle,
                               ::sycl::buffer<::sycl::half> *input,
                               ::sycl::buffer<::sycl::half> *output,
                               xhcl::dims kernel_size, xhcl::dims stride,
                               xhcl::dims idims, xhcl::dims padding);
void average_pool2d_k3_s2_fp16(xhcl::handle &handle,
                               ::sycl::buffer<::sycl::half> *input,
                               ::sycl::buffer<::sycl::half> *output,
                               xhcl::dims kernel_size, xhcl::dims stride,
                               xhcl::dims idims, xhcl::dims padding);
void average_pool2d_k7_fp16(xhcl::handle &handle,
                            ::sycl::buffer<::sycl::half> *input,
                            ::sycl::buffer<::sycl::half> *output,
                            xhcl::dims idims);
// fp32
void average_pool2d_fp32(xhcl::handle &handle, ::sycl::buffer<float> *input,
                         ::sycl::buffer<float> *output, xhcl::dims kernel_size,
                         xhcl::dims stride, xhcl::dims idims,
                         xhcl::dims paddding);
void average_pool2d_k2_s1(xhcl::handle &handle, ::sycl::buffer<float> *input,
                          ::sycl::buffer<float> *output, xhcl::dims kernel_size,
                          xhcl::dims stride, xhcl::dims idims,
                          xhcl::dims padding);
void average_pool2d_k3_s2(xhcl::handle &handle, ::sycl::buffer<float> *input,
                          ::sycl::buffer<float> *output, xhcl::dims kernel_size,
                          xhcl::dims stride, xhcl::dims idims,
                          xhcl::dims padding);
void average_pool2d_universal(xhcl::handle &handle,
                              ::sycl::buffer<float> *input,
                              ::sycl::buffer<float> *output,
                              xhcl::dims kernel_size, xhcl::dims stride,
                              xhcl::dims idims, xhcl::dims padding);
void average_pool2d_k7(xhcl::handle &handle, ::sycl::buffer<float> *input,
                       ::sycl::buffer<float> *output, xhcl::dims idims);
#ifdef INT8_SUP
// int8
void average_pool2d_universal_int8(xhcl::handle &handle,
                                   ::sycl::buffer<int8_t> *input,
                                   ::sycl::buffer<int8_t> *output,
                                   xhcl::dims kernel_size, xhcl::dims stride,
                                   xhcl::dims idims, xhcl::dims padding);
void average_pool2d_k2_s1_int8(xhcl::handle &handle,
                               ::sycl::buffer<int8_t> *input,
                               ::sycl::buffer<int8_t> *output,
                               xhcl::dims kernel_size, xhcl::dims stride,
                               xhcl::dims idims, xhcl::dims padding);
void average_pool2d_k3_s2_int8(xhcl::handle &handle,
                               ::sycl::buffer<int8_t> *input,
                               ::sycl::buffer<int8_t> *output,
                               xhcl::dims kernel_size, xhcl::dims stride,
                               xhcl::dims idims, xhcl::dims padding);
void average_pool2d_k7_int8(xhcl::handle &handle, ::sycl::buffer<int8_t> *input,
                            ::sycl::buffer<int8_t> *output, xhcl::dims idims);
#endif
#ifdef BF16_SUP
// bfloat16
void average_pool2d_universal_bf16(xhcl::handle &handle,
                                   ::sycl::buffer<int8_t> *input,
                                   ::sycl::buffer<int8_t> *output,
                                   xhcl::dims kernel_size, xhcl::dims stride,
                                   xhcl::dims idims, xhcl::dims padding);
void average_pool2d_k2_s1_bf16(xhcl::handle &handle,
                               ::sycl::buffer<xhcl::bfloat16> *input,
                               ::sycl::buffer<xhcl::bfloat16> *output,
                               xhcl::dims kernel_size, xhcl::dims stride,
                               xhcl::dims idims, xhcl::dims padding);
void average_pool2d_k3_s2_bf16(xhcl::handle &handle,
                               ::sycl::buffer<xhcl::bfloat16> *input,
                               ::sycl::buffer<xhcl::bfloat16> *output,
                               xhcl::dims kernel_size, xhcl::dims stride,
                               xhcl::dims idims, xhcl::dims padding);
void average_pool2d_k7_bf16(xhcl::handle &handle,
                            ::sycl::buffer<xhcl::bfloat16> *input,
                            ::sycl::buffer<xhcl::bfloat16> *output,
                            xhcl::dims idims);
#endif
}  // namespace cnn_base
}  // namespace cnn
}  // namespace xhcl

#endif  // __SYCL_AVERAGE_POOL_IMPL_HPP__
