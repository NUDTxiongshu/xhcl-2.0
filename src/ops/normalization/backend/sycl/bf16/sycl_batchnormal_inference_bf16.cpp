#ifndef __STCL_BATCHNORMAL_BF16_IMPL_CPP__
#define __STCL_BATCHNORMAL_BF16_IMPL_CPP__

#include "sycl_normalization_impl.hpp"

namespace xhcl {
namespace ops {
namespace normal_base {

void batchnormal_inference_bf16_NCHW_align_N1(
    ::sycl::queue *queue, ::sycl::buffer<bfloat16> *input,
    ::sycl::buffer<bfloat16> *output, ::sycl::buffer<float> *gamma,
    ::sycl::buffer<float> *beta, ::sycl::buffer<float> *running_mean,
    ::sycl::buffer<float> *running_var, xhcl::dims idims, float epsilon,
    size_t N, size_t C, size_t H, size_t W) {
  const int amount = (N * H * W);
  const float N_fp = static_cast<float>(N);
  const float HW_fp = static_cast<float>(H * W);
  float EPSILON = epsilon;
  const size_t group_size = 256;
  // const size_t group_size =256;
  const size_t all_group_num = C;
  const size_t HW_times = (H * W + group_size - 1) / group_size;
  const size_t loop_times = HW_times;
  const size_t loop_times_float4 = (HW_times + 3) / 4;
  queue->submit([&](::sycl::handler &cgh) {
    auto input_device =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_device =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    auto gamma_device =
        gamma->template get_access<::sycl::access::mode::read_write>(cgh);
    auto beta_device =
        beta->template get_access<::sycl::access::mode::read_write>(cgh);
    auto mean_device =
        running_mean->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto var_device =
        running_var->template get_access<::sycl::access::mode::read_write>(cgh);
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(1)), cgh);
    ::sycl::local_accessor<float> local_mem2((::sycl::range<1>(1)), cgh);

    cgh.parallel_for<class batch_norm_inference_N1_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          if (local_id == 0) {
            local_mem[0] = mean_device[group_id];
            local_mem2[0] = var_device[group_id];
          }
          item.barrier();
          float Mean = local_mem[0];
          float Variance = local_mem2[0];
          float reg__ = 0.0f;
          int col_offset = 0;
          // Normalize input
          Variance = ::sycl::sqrt(Variance + EPSILON);
          float gamma = gamma_device[group_id];
          float beta = beta_device[group_id];
          bfloat16 normal_reg[4] = {0.0f};
          bfloat16 output_result[4] = {0.0f};
// #pragma unroll
          for (int i = 0; i < loop_times_float4; i++) {
            col_offset = i * 4 * group_size + local_id * 4;
            if (col_offset < H * W) {
              FETCH_HALF4(normal_reg[0]) =
                  FETCH_HALF4(input_device[group_id * H * W + col_offset]);
              //   normal_reg[0] = input_device[group_id * H * W +
              //   col_offset]; normal_reg[1] = input_device[group_id * H *
              //   W + col_offset + 1]; normal_reg[2] =
              //   input_device[group_id * H * W + col_offset + 2];
              //   normal_reg[3] = input_device[group_id * H * W +
              //   col_offset + 3];
              output_result[0] = static_cast<bfloat16>(
                  gamma * (static_cast<float>(normal_reg[0]) - Mean) /
                      Variance +
                  beta);
              output_result[1] = static_cast<bfloat16>(
                  gamma * (static_cast<float>(normal_reg[1]) - Mean) /
                      Variance +
                  beta);
              output_result[2] = static_cast<bfloat16>(
                  gamma * (static_cast<float>(normal_reg[2]) - Mean) /
                      Variance +
                  beta);
              output_result[3] = static_cast<bfloat16>(
                  gamma * (static_cast<float>(normal_reg[3]) - Mean) /
                      Variance +
                  beta);
              FETCH_HALF4(output_device[group_id * H * W + col_offset]) =
                  FETCH_HALF4(output_result[0]);
              //   output_device[group_id * H * W + col_offset] =
              //   output_result[0]; output_device[group_id * H * W +
              //   col_offset + 1] = output_result[1];
              //   output_device[group_id * H * W + col_offset + 2] =
              //   output_result[2]; output_device[group_id * H * W +
              //   col_offset + 3] = output_result[3];

              // output_device[group_id * H * W + col_offset] =
              // static_cast<::sycl::half>
              //     (gamma * (reg__ - Mean) / Variance + beta);
            }
          }
          // Apply scale and shift
        });
  });
}

void batchnormal_inference_bf16_NCHW_common(
    ::sycl::queue *queue, ::sycl::buffer<bfloat16> *input,
    ::sycl::buffer<bfloat16> *output, ::sycl::buffer<float> *gamma,
    ::sycl::buffer<float> *beta, ::sycl::buffer<float> *running_mean,
    ::sycl::buffer<float> *running_var, xhcl::dims idims, float epsilon,
    size_t N, size_t C, size_t H, size_t W) {
  const int amount = (N * H * W);
  const float N_fp = static_cast<float>(N);
  const float HW_fp = static_cast<float>(H * W);
  float EPSILON = epsilon;
  const size_t group_size = DYNAMIC_GROUP_SZ((H * W));
  const size_t a_HW_for_group = N;
  const size_t all_group_num = a_HW_for_group * C;
  const size_t HW_times = (H * W + group_size - 1) / (group_size);
  const size_t loop_times = HW_times;
  queue->submit([&](::sycl::handler &cgh) {
    // sycl::stream out(1024, 256, cgh);
    auto input_device =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_device =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    auto gamma_device =
        gamma->template get_access<::sycl::access::mode::read_write>(cgh);
    auto beta_device =
        beta->template get_access<::sycl::access::mode::read_write>(cgh);
    auto mean_device =
        running_mean->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto var_device =
        running_var->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class batch_norm_inference_moreN_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          // Normalize input
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          int C_num = group_id % C;
          int N_num = group_id / C;
          float Mean = mean_device[C_num];
          float Variance = var_device[C_num];
          int a_HW_group_id =
              group_id % a_HW_for_group;  // 处理同一个HW中排第几个group
          float tmp2 = ::sycl::sqrt(Variance + 1e-5);
          float gamma = gamma_device[C_num];
          float beta = beta_device[C_num];
// #pragma unroll
          for (int i = 0; i < loop_times; i++) {
            size_t col_offset = i * group_size + local_id;
            size_t offset = N_num * H * W * C + C_num * H * W + col_offset;
            // col_offset_next = (i + 1) * group_size + local_id;
            // offset_next =
            //     N_num * H * W * C + C_num * H * W + col_offset_next;
            if (col_offset < H * W) {
              output_device[offset] =
                  gamma * ((static_cast<float>(input_device[offset]) - Mean) /
                           tmp2) +
                  beta;
            }
          }
        });
  });
}

void batchnormal_inference_bf16_NHWC_common(
    ::sycl::queue *queue, ::sycl::buffer<bfloat16> *input,
    ::sycl::buffer<bfloat16> *output, ::sycl::buffer<float> *gamma,
    ::sycl::buffer<float> *beta, ::sycl::buffer<float> *running_mean,
    ::sycl::buffer<float> *running_var, xhcl::dims idims, float epsilon,
    size_t N, size_t C, size_t H, size_t W) {
  const int amount = (N * H * W);
  const float N_fp = static_cast<float>(N);
  const float HW_fp = static_cast<float>(H * W);
  float EPSILON = epsilon;
  const size_t group_size = DYNAMIC_GROUP_SZ((amount));
  const size_t all_group_num = C;
  const size_t loop_times = (amount + group_size - 1) / group_size;
  queue->submit([&](::sycl::handler &cgh) {
    auto input_device =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_device =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    auto gamma_device =
        gamma->template get_access<::sycl::access::mode::read_write>(cgh);
    auto beta_device =
        beta->template get_access<::sycl::access::mode::read_write>(cgh);
    auto mean_device =
        running_mean->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto var_device =
        running_var->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class batch_norm_inference_NHWC_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          float double_buffer[2] = {0.0f};
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          float input_reg = 0.0f;
          float Mean = mean_device[group_id];
          float Variance = var_device[group_id];
          // Normalize input
          float tmp1 = 0.0f;
          float tmp2 = ::sycl::sqrt(Variance + EPSILON);
          float gamma = gamma_device[group_id];
          float beta = beta_device[group_id];
// #pragma unroll
          for (int i = 0; i < loop_times; i++) {
            size_t row_offset = i * group_size + local_id;
            size_t offset = row_offset * C + group_id;
            if (row_offset < amount) {
              output_device[offset] =
                  (gamma * ((static_cast<float>(input_device[offset]) - Mean) /
                            tmp2) +
                   beta);
            }
          }
          // Apply scale and shift
        });
  });
}

void batchnormal_inference_bf16(
    xhcl::handle &handle, ::sycl::buffer<bfloat16> *input,
    ::sycl::buffer<bfloat16> *output, ::sycl::buffer<float> *gamma,
    ::sycl::buffer<float> *beta, ::sycl::buffer<float> *running_mean,
    ::sycl::buffer<float> *running_var, xhcl::dims idims,
    xhcl::format_tag format, float epsilon) {
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  size_t N = idims[0];
  size_t C = (format == xhcl::format_tag::NCHW) ? idims[1] : idims[3];
  size_t H = (format == xhcl::format_tag::NCHW) ? idims[2] : idims[1];
  size_t W = (format == xhcl::format_tag::NCHW) ? idims[3] : idims[2];
  if (format == xhcl::format_tag::NCHW) {
    if (N == 1 && (H * W) % 4 == 0) {
      batchnormal_inference_bf16_NCHW_align_N1(queue, input, output, gamma,
                                               beta, running_mean, running_var,
                                               idims, epsilon, N, C, H, W);
    } else {
      batchnormal_inference_bf16_NCHW_common(queue, input, output, gamma, beta,
                                             running_mean, running_var, idims,
                                             epsilon, N, C, H, W);
    }
  } else if (format == xhcl::format_tag::NHWC) {
    batchnormal_inference_bf16_NHWC_common(queue, input, output, gamma, beta,
                                           running_mean, running_var, idims,
                                           epsilon, N, C, H, W);
  }
}

}  // namespace normal_base
}  // namespace ops

}  // namespace xhcl

#endif  //  __STCL_BATCHNORMAL_BF16_IMPL_CPP__
