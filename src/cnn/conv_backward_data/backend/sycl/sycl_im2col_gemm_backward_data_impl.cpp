#include "sycl_conv_backward_data_impl.hpp"

namespace xhcl {
namespace cnn {

void im2col_gemm_backward_data_sycl::impl(//SYCL后端发送器，他是实现sycl_conv_backward_data_impl.hpp中im2col_gemm_backward_data_sycl类的成员函数
    xhcl::handle &handle, xhcl::tensor &grad_output, xhcl::tensor &filter,
    xhcl::tensor &grad_input, xhcl::cnn::conv_params &params, void *alpha,
    void *beta) {
  DEBUG("sycl im2col_gemm_backward_data use tensor!\n");
  auto data_type = grad_output.t_desc->type;//获取输出梯度张量的数据类型，比如float half等等

  auto go_tmp = static_cast<tensor_data *>(grad_output.ts_data);
  auto f_tmp = static_cast<tensor_data *>(filter.ts_data);
  auto gi_tmp = static_cast<tensor_data *>(grad_input.ts_data);

  bool dispatched = false;

  if (data_type == xhcl::type::FP32) {
    auto go_data = sycl_buffer_reinterpret<float>(handle, go_tmp);
    auto f_data = sycl_buffer_reinterpret<float>(handle, f_tmp);
    auto gi_data = sycl_buffer_reinterpret<float>(handle, gi_tmp);
    // Use the optimized vectorization Peeling implementation
    cnn_base::im2col_gemm_backward_data_fp32_tiled(handle, &go_data, &f_data, &gi_data, params,
                                   alpha, beta);
    dispatched = true;
  } else if (data_type == xhcl::type::FP16) {
    auto go_data = sycl_buffer_reinterpret<::sycl::half>(handle, go_tmp);
    auto f_data = sycl_buffer_reinterpret<::sycl::half>(handle, f_tmp);
    auto gi_data = sycl_buffer_reinterpret<::sycl::half>(handle, gi_tmp);
    cnn_base::im2col_gemm_backward_data_fp16_tiled(
        handle, &go_data, &f_data, &gi_data, params, alpha, beta);
    dispatched = true;
  } else if (data_type == xhcl::type::BF16) {
#ifdef BF16_SUP
    auto go_data = sycl_buffer_reinterpret<xhcl::bfloat16>(handle, go_tmp);
    auto f_data = sycl_buffer_reinterpret<xhcl::bfloat16>(handle, f_tmp);
    auto gi_data = sycl_buffer_reinterpret<xhcl::bfloat16>(handle, gi_tmp);
    cnn_base::im2col_gemm_backward_data_bf16_tiled(
        handle, &go_data, &f_data, &gi_data, params, alpha, beta);
    dispatched = true;
#endif
  } else if (data_type == xhcl::type::INT8) {
#ifdef INT8_SUP
    auto go_data = sycl_buffer_reinterpret<int8_t>(handle, go_tmp);
    auto f_data = sycl_buffer_reinterpret<int8_t>(handle, f_tmp);
    auto gi_data = sycl_buffer_reinterpret<int32_t>(handle, gi_tmp);
    cnn_base::im2col_gemm_backward_data_int8_tiled(
        handle, &go_data, &f_data, &gi_data, params, alpha, beta);
    dispatched = true;
#endif
  }

  if (!dispatched) {
    printf("Unsupported data type for im2col_gemm_backward_data_sycl: %d\n",
           static_cast<int>(data_type));
  }
}

}  // namespace cnn
}  // namespace xhcl
