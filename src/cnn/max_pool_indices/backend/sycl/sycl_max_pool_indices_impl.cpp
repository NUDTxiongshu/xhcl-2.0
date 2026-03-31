#ifndef __SYCL_MAX_POOL_INDICES_IMPL_CPP__
#define __SYCL_MAX_POOL_INDICES_IMPL_CPP__

#include "sycl_max_pool_indices_impl.hpp"

namespace xhcl {
namespace cnn {

void sycl_max_pool_indices_tensor::max_pool2d_indices(
    xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
    xhcl::tensor &output_indices, xhcl::dims kernel_size, xhcl::dims stride,
    xhcl::dims dilation, xhcl::dims padding) {
  DEBUG("sycl max_pool_indices use tensor!\n");
  auto data_type = input.t_desc->type;
  // auto sycl_queue =
  //     static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  // auto i_dims = input.t_desc->dims;
  // auto f_dims = filter.t_desc->dims;
  // auto o_dims = output.t_desc->dims;

  auto i_tmp = static_cast<tensor_data *>(input.ts_data);
  auto o_tmp = static_cast<tensor_data *>(output.ts_data);
  auto o_idx_tmp = static_cast<tensor_data *>(output_indices.ts_data);

  if (data_type == xhcl::type::FP32) {
    xhcl::dims idims = input.t_desc->dims;
    auto i_data = sycl_buffer_reinterpret<float>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<float>(handle, o_tmp);
    auto o_idx_data = sycl_buffer_reinterpret<int>(handle, o_idx_tmp);
    cnn_base::max_pool2d_fp32_indices(handle, &i_data, &o_data, &o_idx_data,
                                      kernel_size, stride, idims, dilation,
                                      padding);
  } else if (data_type == xhcl::type::FP16) {
    // cnn_base::conv_align_fp16(
    //     handle, l_data, r_data, o_data, M, N, K, alpha0, alpha1, beta);
  }
}

}  // namespace cnn
}  // namespace xhcl

#endif  // __SYCL_MAX_POOL_INDICES_IMPL_CPP__
