#ifndef __SYCL_ELEMENTWISE_IMPL_CPP__
#define __SYCL_ELEMENTWISE_IMPL_CPP__

#include "sycl_elementwise_impl.hpp"

namespace xhcl {
namespace ops {

void add_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl add impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::add_forward_fp32(sycl_queue, &input0_buffer,
                                       &input1_buffer, &output_buffer, alpha0,
                                       alpha1, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::add_forward_fp16(sycl_queue, &input0_buffer,
                                       &input1_buffer, &output_buffer, alpha0,
                                       alpha1, beta, input_size);
  } else {
    throw type_error("xhcl", "add", ": data type error!");
  }
}

void sub_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl sub impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::sub_forward_fp32(sycl_queue, &input0_buffer,
                                       &input1_buffer, &output_buffer, alpha0,
                                       alpha1, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::sub_forward_fp16(sycl_queue, &input0_buffer,
                                       &input1_buffer, &output_buffer, alpha0,
                                       alpha1, beta, input_size);
  } else {
    throw type_error("xhcl", "add", ": data type error!");
  }
}

void mul_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl mul impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::mul_forward_fp32(sycl_queue, &input0_buffer,
                                       &input1_buffer, &output_buffer, alpha0,
                                       alpha1, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::mul_forward_fp16(sycl_queue, &input0_buffer,
                                       &input1_buffer, &output_buffer, alpha0,
                                       alpha1, beta, input_size);
  } else if (data_type == xhcl::type::INT8) {
#ifdef INT8_SUP
    int8_t *alpha0 = static_cast<int8_t *>(alpha0);
    int8_t *alpha1 = static_cast<int8_t *>(alpha1);
    int8_t *beta = static_cast<int8_t *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<int8_t>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<int8_t>(handle, input1_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<int8_t>(handle, output_ts_data);
    elementwise_base::mul_forward_int8(sycl_queue, &input0_buffer,
                                       &input1_buffer, &output_buffer, alpha0,
                                       alpha1, beta, input_size);
#endif
  } else if (data_type == xhcl::type::BF16) {
#ifdef BF16_SUP
    xhcl::bfloat16 *alpha0 = static_cast<xhcl::bfloat16 *>(alpha0);
    xhcl::bfloat16 *alpha1 = static_cast<xhcl::bfloat16 *>(alpha1);
    xhcl::bfloat16 *beta = static_cast<xhcl::bfloat16 *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<xhcl::bfloat16>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<xhcl::bfloat16>(handle, input1_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<xhcl::bfloat16>(handle, output_ts_data);
    elementwise_base::mul_forward_bf16(sycl_queue, &input0_buffer,
                                       &input1_buffer, &output_buffer, alpha0,
                                       alpha1, beta, input_size);
#endif
  } else {
    throw type_error("xhcl", "mul", ": data type error!");
  }
}

void div_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl div impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::div_forward_fp32(sycl_queue, &input0_buffer,
                                       &input1_buffer, &output_buffer, alpha0,
                                       alpha1, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::div_forward_fp16(sycl_queue, &input0_buffer,
                                       &input1_buffer, &output_buffer, alpha0,
                                       alpha1, beta, input_size);
  } else {
    throw type_error("xhcl", "div", ": data type error!");
  }
}

void pow_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl pow impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::pow_forward_fp32(sycl_queue, &input0_buffer,
                                       &input1_buffer, &output_buffer, alpha0,
                                       alpha1, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::pow_forward_fp16(sycl_queue, &input0_buffer,
                                       &input1_buffer, &output_buffer, alpha0,
                                       alpha1, beta, input_size);
  } else {
    throw type_error("xhcl", "pow", ": data type error!");
  }
}

void maximum_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                        xhcl::tensor &input1_tensor,
                        xhcl::tensor &output_tensor, void *op_params,
                        void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl maximum impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::maximum_forward_fp32(sycl_queue, &input0_buffer,
                                           &input1_buffer, &output_buffer,
                                           alpha0, alpha1, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::maximum_forward_fp16(sycl_queue, &input0_buffer,
                                           &input1_buffer, &output_buffer,
                                           alpha0, alpha1, beta, input_size);
  } else {
    throw type_error("xhcl", "maximum", ": data type error!");
  }
}

void minimum_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                        xhcl::tensor &input1_tensor,
                        xhcl::tensor &output_tensor, void *op_params,
                        void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl minimum impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::minimum_forward_fp32(sycl_queue, &input0_buffer,
                                           &input1_buffer, &output_buffer,
                                           alpha0, alpha1, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::minimum_forward_fp16(sycl_queue, &input0_buffer,
                                           &input1_buffer, &output_buffer,
                                           alpha0, alpha1, beta, input_size);
  } else {
    throw type_error("xhcl", "minimum", ": data type error!");
  }
}

void eq_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                   xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                   void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl eq impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    elementwise_base::eq_forward_fp32(sycl_queue, &input0_buffer,
                                      &input1_buffer, &output_buffer, alpha0,
                                      alpha1, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    elementwise_base::eq_forward_fp16(sycl_queue, &input0_buffer,
                                      &input1_buffer, &output_buffer, alpha0,
                                      alpha1, beta, input_size);
  } else {
    throw type_error("xhcl", "eq", ": data type error!");
  }
}

void gt_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                   xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                   void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl gt impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    elementwise_base::gt_forward_fp32(sycl_queue, &input0_buffer,
                                      &input1_buffer, &output_buffer, alpha0,
                                      alpha1, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    elementwise_base::gt_forward_fp16(sycl_queue, &input0_buffer,
                                      &input1_buffer, &output_buffer, alpha0,
                                      alpha1, beta, input_size);
  } else {
    throw type_error("xhcl", "gt", ": data type error!");
  }
}

void lt_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                   xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                   void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl lt impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    elementwise_base::lt_forward_fp32(sycl_queue, &input0_buffer,
                                      &input1_buffer, &output_buffer, alpha0,
                                      alpha1, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    elementwise_base::lt_forward_fp16(sycl_queue, &input0_buffer,
                                      &input1_buffer, &output_buffer, alpha0,
                                      alpha1, beta, input_size);
  } else {
    throw type_error("xhcl", "lt", ": data type error!");
  }
}

void ge_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                   xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                   void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl ge impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    elementwise_base::ge_forward_fp32(sycl_queue, &input0_buffer,
                                      &input1_buffer, &output_buffer, alpha0,
                                      alpha1, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<bool>(handle, output_ts_data);
    elementwise_base::ge_forward_fp16(sycl_queue, &input0_buffer,
                                      &input1_buffer, &output_buffer, alpha0,
                                      alpha1, beta, input_size);
  } else {
    throw type_error("xhcl", "ge", ": data type error!");
  }
}

// only support int data
void bitwise_and_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                            xhcl::tensor &input1_tensor,
                            xhcl::tensor &output_tensor, void *op_params,
                            void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl bitwise_and impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::INT32) {
    int *alpha0 = static_cast<int *>(alpha0);
    int *alpha1 = static_cast<int *>(alpha1);
    int *beta = static_cast<int *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<int>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<int>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler &cgh) {
      auto input0_data =
          input0_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto input1_data =
          input1_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      cgh.parallel_for<class bitwise_and>(
          ::sycl::range<1>{input_size}, [=](::sycl::item<1> item) {
            output_data[item] = input0_data[item] & input1_data[item];
          });
    });
  } else {
    throw type_error("xhcl", "bitwise_and", ": data type error!");
  }
}

void bitwise_or_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                            xhcl::tensor &input1_tensor,
                            xhcl::tensor &output_tensor, void *op_params,
                            void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl bitwise_or impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

 if (data_type == xhcl::type::INT32) {
    int *alpha0 = static_cast<int *>(alpha0);
    int *alpha1 = static_cast<int *>(alpha1);
    int *beta = static_cast<int *>(beta);
   auto input0_buffer = sycl_buffer_reinterpret<int>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<int>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler &cgh) {
      auto input0_data =
         input0_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto input1_data =
          input1_buffer.template get_access<::sycl::access::mode::read_write>(
             cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
     cgh.parallel_for<class bitwise_or>(
          ::sycl::range<1>{input_size}, [=](::sycl::item<1> item) {
            output_data[item] = input0_data[item] || input1_data[item];
          });
    });
 } else {
    throw type_error("xhcl", "bitwise_or", ": data type error!");
  }
}

void bitwise_xor_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                            xhcl::tensor &input1_tensor,
                            xhcl::tensor &output_tensor, void *op_params,
                            void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl bitwise_xor impl use tensor!\n");
  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::INT32) {
    int *alpha0 = static_cast<int *>(alpha0);
    int *alpha1 = static_cast<int *>(alpha1);
    int *beta = static_cast<int *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<int>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<int>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler &cgh) {
      auto input0_data =
          input0_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto input1_data =
          input1_buffer.template get_access<::sycl::access::mode::read_write>(
             cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      cgh.parallel_for<class bitwise_xor>(
          ::sycl::range<1>{input_size}, [=](::sycl::item<1> item) {
            output_data[item] = input0_data[item] ^ input1_data[item];
         });
    });
 } else {
    throw type_error("xhcl", "bitwise_xor", ": data type error!");
  }
}

void bitwise_not_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                            xhcl::tensor &input1_tensor,
                            xhcl::tensor &output_tensor, void *op_params,
                            void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl bitwise_not impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::INT32) {
    int *alpha0 = static_cast<int *>(alpha0);
    int *alpha1 = static_cast<int *>(alpha1);
    int *beta = static_cast<int *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<int>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<int>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler &cgh) {
      auto input0_data =
          input0_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto input1_data =
          input1_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      cgh.parallel_for<class bitwise_not>(
         ::sycl::range<1>{input_size}, [=](::sycl::item<1> item) {
            output_data[item] = !input0_data[item];
          });
    });
  } else {
    throw type_error("xhcl", "bitwise_not", ": data type error!");
  }
}

void bitwise_shift_left_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                            xhcl::tensor &input1_tensor,
                            xhcl::tensor &output_tensor, void *op_params,
                            void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl bitwise_shift_left impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::INT32) {
    int alpha = *(static_cast<int*>(alpha0));
    auto input0_buffer = sycl_buffer_reinterpret<int>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<int>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler &cgh) {
      auto input0_data =
          input0_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto input1_data =
          input1_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      cgh.parallel_for<class bitwise_shift_left>(
         ::sycl::range<1>{input_size}, [=](::sycl::item<1> item) {
            output_data[item] = input0_data[item] << alpha;
          });
    });
  } else {
    throw type_error("xhcl", "bitwise_shift_left", ": data type error!");
  }
}

void bitwise_shift_right_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                            xhcl::tensor &input1_tensor,
                            xhcl::tensor &output_tensor, void *op_params,
                            void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl bitwise_shift_right impl use tensor!\n");
    
  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::INT32) {
    int alpha = *(static_cast<int*>(alpha0));
    auto input0_buffer = sycl_buffer_reinterpret<int>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<int>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
    sycl_queue->submit([&](::sycl::handler &cgh) {
      auto input0_data =
          input0_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto input1_data =
          input1_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto output_data =
          output_buffer.template get_access<::sycl::access::mode::read_write>(
              cgh);
      cgh.parallel_for<class bitwise_shift_right>(
         ::sycl::range<1>{input_size}, [=](::sycl::item<1> item) {
            output_data[item] = input0_data[item] >> alpha;
          });
    });
  } else {
    throw type_error("xhcl", "bitwise_shift_right", ": data type error!");
  }
}

void neg_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl neg impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::neg_forward_fp32(sycl_queue, &input0_buffer,
                                       &output_buffer, alpha0, alpha1, beta,
                                       input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::neg_forward_fp16(sycl_queue, &input0_buffer,
                                       &output_buffer, alpha0, alpha1, beta,
                                       input_size);
  } else {
    throw type_error("xhcl", "neg", ": data type error!");
  }
}

void reciprocal_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                           xhcl::tensor &input1_tensor,
                           xhcl::tensor &output_tensor, void *op_params,
                           void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl reciprocal impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::reciprocal_forward_fp32(sycl_queue, &input0_buffer,
                                              &output_buffer, alpha0, alpha1,
                                              beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::reciprocal_forward_fp16(sycl_queue, &input0_buffer,
                                              &output_buffer, alpha0, alpha1,
                                              beta, input_size);
  } else {
    throw type_error("xhcl", "reciprocal", ": data type error!");
  }
}

void max_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl max impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::max_forward_fp32(sycl_queue, &input0_buffer,
                                       &output_buffer, alpha0, alpha1, beta,
                                       input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto tmp_tensor =
        xhcl::tensor(handle, {1}, xhcl::type::FP32, xhcl::format_tag::DEFAULT);
    auto tmp_ts_data = static_cast<tensor_data *>(tmp_tensor.ts_data);
    auto tmp_buffer = static_cast<::sycl::buffer<float> *>(
        tmp_ts_data->getTensorPtr(handle, SYCL_BACKEND));
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::max_forward_fp16(sycl_queue, &input0_buffer,
                                       &output_buffer, tmp_buffer, alpha0,
                                       alpha1, beta, input_size);
  } else {
    throw type_error("xhcl", "max", ": data type error!");
  }
}

void min_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl min impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::min_forward_fp32(sycl_queue, &input0_buffer,
                                       &output_buffer, alpha0, alpha1, beta,
                                       input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto tmp_tensor =
        xhcl::tensor(handle, {1}, xhcl::type::FP32, xhcl::format_tag::DEFAULT);
    auto tmp_ts_data = static_cast<tensor_data *>(tmp_tensor.ts_data);
    auto tmp_buffer = static_cast<::sycl::buffer<float> *>(
        tmp_ts_data->getTensorPtr(handle, SYCL_BACKEND));
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::min_forward_fp16(sycl_queue, &input0_buffer,
                                       &output_buffer, tmp_buffer, alpha0,
                                       alpha1, beta, input_size);
  } else {
    throw type_error("xhcl", "min", ": data type error!");
  }
}

void divide_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                       xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                       void *op_params, void *alpha0, void *alpha1,
                       void *beta) {
  DEBUG("sycl divide impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::divide_forward_fp32(sycl_queue, &input0_buffer,
                                          &output_buffer, alpha0, alpha1, beta,
                                          input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::divide_forward_fp16(sycl_queue, &input0_buffer,
                                          &output_buffer, alpha0, alpha1, beta,
                                          input_size);
  } else {
    throw type_error("xhcl", "divide", ": data type error!");
  }
}

void atan_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                     xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                     void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl atan impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::atan_forward_fp32(sycl_queue, &input0_buffer,
                                        &output_buffer, alpha0, alpha1, beta,
                                        input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::atan_forward_fp16(sycl_queue, &input0_buffer,
                                        &output_buffer, alpha0, alpha1, beta,
                                        input_size);
  } else {
    throw type_error("xhcl", "atan", ": data type error!");
  }
}

void exp_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl exp impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::exp_forward_fp32(sycl_queue, &input0_buffer,
                                       &output_buffer, alpha0, alpha1, beta,
                                       input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::exp_forward_fp16(sycl_queue, &input0_buffer,
                                       &output_buffer, alpha0, alpha1, beta,
                                       input_size);
  } else {
    throw type_error("xhcl", "exp", ": data type error!");
  }
}

void log_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl log impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::log_forward_fp32(sycl_queue, &input0_buffer,
                                       &output_buffer, alpha0, alpha1, beta,
                                       input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::log_forward_fp16(sycl_queue, &input0_buffer,
                                       &output_buffer, alpha0, alpha1, beta,
                                       input_size);
  } else {
    throw type_error("xhcl", "log", ": data type error!");
  }
}

void sqrt_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                     xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                     void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl sqrt impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::sqrt_forward_fp32(sycl_queue, &input0_buffer,
                                        &output_buffer, alpha0, alpha1, beta,
                                        input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::sqrt_forward_fp16(sycl_queue, &input0_buffer,
                                        &output_buffer, alpha0, alpha1, beta,
                                        input_size);
  } else {
    throw type_error("xhcl", "sqrt", ": data type error!");
  }
}

void cos_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                     xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                     void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl cos impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::cos_forward_fp32(sycl_queue, &input0_buffer,
                                        &output_buffer, alpha0, alpha1, beta,
                                        input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::cos_forward_fp16(sycl_queue, &input0_buffer,
                                        &output_buffer, alpha0, alpha1, beta,
                                        input_size);
  } else {
    throw type_error("xhcl", "cos", ": data type error!");
  }
}

void sin_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                     xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                     void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl sin impl use tensor!\n");

  auto data_type = input0_tensor.t_desc->type;
  auto input_size = input0_tensor.t_desc->size;
  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha0 = static_cast<float *>(alpha0);
    float *alpha1 = static_cast<float *>(alpha1);
    float *beta = static_cast<float *>(beta);
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    elementwise_base::sin_forward_fp32(sycl_queue, &input0_buffer,
                                        &output_buffer, alpha0, alpha1, beta,
                                        input_size);
  } else if (data_type == xhcl::type::FP16) {
    ::sycl::half *alpha0 = static_cast<::sycl::half *>(alpha0);
    ::sycl::half *alpha1 = static_cast<::sycl::half *>(alpha1);
    ::sycl::half *beta = static_cast<::sycl::half *>(beta);
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    elementwise_base::sin_forward_fp16(sycl_queue, &input0_buffer,
                                        &output_buffer, alpha0, alpha1, beta,
                                        input_size);
  } else {
    throw type_error("xhcl", "sin", ": data type error!");
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ELEMENTWISE_IMPL_CPP__
