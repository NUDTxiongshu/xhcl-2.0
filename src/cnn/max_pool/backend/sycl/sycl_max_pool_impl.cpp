#ifndef __SYCL_MAX_POOL_IMPL_CPP__
#define __SYCL_MAX_POOL_IMPL_CPP__

#include "sycl_max_pool_impl.hpp"

namespace xhcl {
namespace cnn {

void xhcl::cnn::maxpool2d_sycl::impl(xhcl::handle &handle, xhcl::tensor &input,
                                      xhcl::tensor &output,
                                      xhcl::dims& kernel_size, xhcl::dims& stride,
                                      xhcl::dims dilation, xhcl::dims padding) {
  DEBUG("sycl max_pool use tensor!\n");
  auto data_type = input.t_desc->type;
  // auto sycl_queue =
  //     static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  // auto i_dims = input.t_desc->dims;
  // auto f_dims = filter.t_desc->dims;
  // auto o_dims = output.t_desc->dims;

  auto i_tmp = static_cast<tensor_data *>(input.ts_data);
  auto o_tmp = static_cast<tensor_data *>(output.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto i_data = sycl_buffer_reinterpret<float>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<float>(handle, o_tmp);
    xhcl::dims idims = input.t_desc->dims;
    if (kernel_size[2] == 3 && stride[2] == 2) {
      cnn_base::max_pool2d_k3_s2(handle, &i_data, &o_data, kernel_size, stride,
                                 idims, dilation, padding);
    } else {
      cnn_base::max_pool2d_fp32(handle, &i_data, &o_data, kernel_size, stride,
                                idims, dilation, padding);
    }
  } else if (data_type == xhcl::type::FP16) {
    auto i_data = sycl_buffer_reinterpret<::sycl::half>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<::sycl::half>(handle, o_tmp);
    xhcl::dims idims = input.t_desc->dims;
    // cnn_base::conv_align_fp16(
    //     handle, l_data, r_data, o_data, M, N, K, alpha0, alpha1, beta);
    cnn_base::max_pool2d_fp16(handle, &i_data, &o_data, kernel_size, stride,
                              idims, dilation, padding);
  }
}

}  // namespace cnn
}  // namespace xhcl

#endif  // __SYCL_MAX_POOL_IMPL_CPP__
