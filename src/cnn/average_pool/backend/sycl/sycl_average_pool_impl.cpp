#ifndef __SYCL_AVERAGE_POOL_IMPL_CPP__
#define __SYCL_AVERAGE_POOL_IMPL_CPP__

#include "sycl_average_pool_impl.hpp"

namespace xhcl {
namespace cnn {

void xhcl::cnn::avgpool2d_sycl::impl(xhcl::handle &handle, xhcl::tensor &input,
                                     xhcl::tensor &output,
                                     xhcl::dims &kernel_size,
                                     xhcl::dims &stride, xhcl::dims padding) {
  DEBUG("sycl average_pool use tensor!\n");
  auto data_type = input.t_desc->type;

  auto i_tmp = static_cast<tensor_data *>(input.ts_data);
  auto o_tmp = static_cast<tensor_data *>(output.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto i_data = sycl_buffer_reinterpret<float>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<float>(handle, o_tmp);
    xhcl::dims idims = input.t_desc->dims;
    if (kernel_size[2] == 2 && stride[2] == 1 && padding[2] == 0 &&
        padding[3] == 0) {
      cnn_base::average_pool2d_k2_s1(handle, &i_data, &o_data, kernel_size,
                                     stride, idims, padding);
    } else if (kernel_size[2] == 7 && idims[2] == 7 && padding[2] == 0 &&
               padding[3] == 0) {
      cnn_base::average_pool2d_k7(handle, &i_data, &o_data, idims);
    } else if (kernel_size[2] == 3 && stride[2] == 2 && padding[2] == 0 &&
               padding[3] == 0) {
      cnn_base::average_pool2d_k3_s2(handle, &i_data, &o_data, kernel_size,
                                     stride, idims, padding);
    } else {
      cnn_base::average_pool2d_universal(handle, &i_data, &o_data, kernel_size,
                                         stride, idims, padding);
    }
    // cnn_base::average_pool2d_fp32(handle, &i_data, &o_data, kernel_size,
    // stride,
    //                               idims, padding);
  } else if (data_type == xhcl::type::FP16) {
    auto i_data = sycl_buffer_reinterpret<::sycl::half>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<::sycl::half>(handle, o_tmp);
    xhcl::dims idims = input.t_desc->dims;
    // cnn_base::average_pool2d_fp16(handle, &i_data, &o_data, kernel_size,
    // stride,
    //                               idims, padding);
    if (kernel_size[2] == 2 && stride[2] == 1 && padding[2] == 0 &&
        padding[3] == 0) {
      cnn_base::average_pool2d_k2_s1_fp16(handle, &i_data, &o_data, kernel_size,
                                          stride, idims, padding);
    } else if (kernel_size[2] == 7 && idims[2] == 7 && padding[2] == 0 &&
               padding[3] == 0) {
      cnn_base::average_pool2d_k7_fp16(handle, &i_data, &o_data, idims);
    } else if (kernel_size[2] == 3 && stride[2] == 2 && padding[2] == 0 &&
               padding[3] == 0) {
      cnn_base::average_pool2d_k3_s2_fp16(handle, &i_data, &o_data, kernel_size,
                                          stride, idims, padding);
    } else {
      cnn_base::average_pool2d_universal_fp16(
          handle, &i_data, &o_data, kernel_size, stride, idims, padding);
    }
  } else if (data_type == xhcl::type::INT8) {
#ifdef INT8_SUP
    auto i_data = sycl_buffer_reinterpret<int8_t>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<int8_t>(handle, o_tmp);
    xhcl::dims idims = input.t_desc->dims;
    // cnn_base::average_pool2d_fp16(handle, &i_data, &o_data, kernel_size,
    // stride,
    //                               idims, padding);
    // printf("It's int8 type!\n");
    if (kernel_size[2] == 2 && stride[2] == 1 && padding[2] == 0 &&
        padding[3] == 0) {
      cnn_base::average_pool2d_k2_s1_int8(handle, &i_data, &o_data, kernel_size,
                                          stride, idims, padding);
    } else if (kernel_size[2] == 7 && idims[2] == 7 && padding[2] == 0 &&
               padding[3] == 0) {
      cnn_base::average_pool2d_k7_int8(handle, &i_data, &o_data, idims);
    } else if (kernel_size[2] == 3 && stride[2] == 2 && padding[2] == 0 &&
               padding[3] == 0) {
      cnn_base::average_pool2d_k3_s2_int8(handle, &i_data, &o_data, kernel_size,
                                          stride, idims, padding);
    } else {
      cnn_base::average_pool2d_universal_int8(
          handle, &i_data, &o_data, kernel_size, stride, idims, padding);
    }
#endif
  }
}

}  // namespace cnn
}  // namespace xhcl

#endif  // __SYCL_CONV_IMPL_CPP__
