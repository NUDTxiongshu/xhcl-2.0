#ifndef __STCL_LAYERNORMAL_inference_FP16_IMPL_CPP__
#define __STCL_LAYERNORMAL_inference_FP16_IMPL_CPP__

#include "sycl_normalization_impl.hpp"

namespace xhcl {
namespace ops {
namespace normal_base {

void layernormal_inference_fp16_lessN(
    ::sycl::queue *queue, ::sycl::buffer<::sycl::half> *input,
    ::sycl::buffer<::sycl::half> *output, ::sycl::buffer<float> *gamma,
    ::sycl::buffer<float> *beta, ::sycl::buffer<float> *running_mean,
    ::sycl::buffer<float> *running_var, xhcl::dims idims,
    xhcl::format_tag format, float epsilon) {
  const size_t N = idims[0];
  size_t C = format == xhcl::format_tag::NCHW ? idims[1] : idims[3];
  size_t H = format == xhcl::format_tag::NCHW ? idims[2] : idims[1];
  size_t W = format == xhcl::format_tag::NCHW ? idims[3] : idims[2];
  const int amount = C * H * W;
  const float C_fp = static_cast<float>(C);
  const float HW_fp = static_cast<float>(H * W);
  float EPSILON = 1e-5;
  const size_t row_max_group = GROUP_NUM_MAX / N;
  const size_t group_size =
      amount < row_max_group * 1024
          ? (amount < row_max_group * 512
                 ? (amount < row_max_group * 256 ? 128 : 256)
                 : 512)
          : 1024;
  const size_t a_CHW_for_groups = amount < row_max_group * 256
                                      ? (amount + group_size - 1) / group_size
                                      : row_max_group;
  const size_t all_group_num = a_CHW_for_groups * N;
  const size_t row_loop_times = (amount + a_CHW_for_groups * group_size - 1) /
                                (a_CHW_for_groups * group_size);
  queue->submit([&](::sycl::handler &cgh) {
    auto input_device =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_device =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    auto gamma_device =
        gamma->template get_access<::sycl::access::mode::read_write>(cgh);
    auto beta_device =
        beta->template get_access<::sycl::access::mode::read_write>(cgh);
    auto running_mean_device =
        running_mean->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto running_var_device =
        running_var->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class layer_normal_inference_1_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          /* Normalize input */
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          int G_id = group_id % a_CHW_for_groups;
          int N_id = group_id / a_CHW_for_groups;
          float Mean = running_mean_device[N_id];
          float Variance = running_var_device[N_id];
          float tmp2 = ::sycl::sqrt(Variance + EPSILON);
          float gamma = gamma_device[N_id];
          float beta = beta_device[N_id];
// #pragma unroll
          for (int i = 0; i < row_loop_times; i++) {
            size_t col_offset = i * (a_CHW_for_groups * group_size) +
                                G_id * group_size + local_id;
            size_t offset = N_id * amount + col_offset;

            if (col_offset < amount) {
              output_device[offset] = static_cast<::sycl::half>(
                  gamma * ((static_cast<float>(input_device[offset]) - Mean) /
                           tmp2) +
                  beta);
            }
          }
        });
  });
}
void layernormal_inference_fp16_moreN(
    ::sycl::queue *queue, ::sycl::buffer<::sycl::half> *input,
    ::sycl::buffer<::sycl::half> *output, ::sycl::buffer<float> *gamma,
    ::sycl::buffer<float> *beta, ::sycl::buffer<float> *running_mean,
    ::sycl::buffer<float> *running_var, xhcl::dims idims,
    xhcl::format_tag format, float epsilon) {
  const size_t N = idims[0];
  size_t C = format == xhcl::format_tag::NCHW ? idims[1] : idims[3];
  size_t H = format == xhcl::format_tag::NCHW ? idims[2] : idims[1];
  size_t W = format == xhcl::format_tag::NCHW ? idims[3] : idims[2];
  const int amount = C * H * W;
  const float C_fp = static_cast<float>(C);
  const float HW_fp = static_cast<float>(H * W);
  float EPSILON = 1e-5;
  const size_t group_size =
      amount <= 128 ? (amount < 64 ? (amount < 32 ? 32 : 64) : 64)
                    : (amount < 512 ? 128 : (amount < 1024 ? 256 : 1024));
  const size_t all_group_num = N;
  const size_t row_loop_times = (amount + group_size - 1) / group_size;
  queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    ::sycl::local_accessor<float> local_mem2((::sycl::range<1>(group_size)),
                                             cgh);
    auto input_device =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_device =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    auto gamma_device =
        gamma->template get_access<::sycl::access::mode::read_write>(cgh);
    auto beta_device =
        beta->template get_access<::sycl::access::mode::read_write>(cgh);
    auto running_mean_device =
        running_mean->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto running_var_device =
        running_var->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class layer_normal_inference_2_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          local_mem[local_id] = 0.0f;
          local_mem2[local_id] = 0.0f;
          float input_reg = 0.0f;
          float Mean = running_mean_device[group_id];
          float Variance = running_var_device[group_id];

          /* Normalize input */
          float tmp2 = ::sycl::sqrt(Variance + EPSILON);
          float gamma = gamma_device[group_id];
          float beta = beta_device[group_id];
// #pragma unroll
          for (int i = 0; i < row_loop_times; i++) {
            size_t col_offset = i * group_size + local_id;
            size_t offset = group_id * amount + col_offset;
            if (col_offset < amount) {
              output_device[offset] = static_cast<::sycl::half>(
                  gamma * ((static_cast<float>(input_device[offset]) - Mean) /
                           tmp2) +
                  beta);
            }
          }
          /* Apply scale and shift */
        });
  });
}

void layernormal_inference_fp16(
    xhcl::handle &handle, ::sycl::buffer<::sycl::half> *input,
    ::sycl::buffer<::sycl::half> *output, ::sycl::buffer<float> *gamma,
    ::sycl::buffer<float> *beta, ::sycl::buffer<float> *running_mean,
    ::sycl::buffer<float> *running_var, xhcl::dims idims,
    xhcl::format_tag format, float epsilon) {
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  const size_t N = idims[0];
  if (N <= 16) {
    layernormal_inference_fp16_lessN(queue, input, output, gamma, beta,
                                     running_mean, running_var, idims, format,
                                     epsilon);
  } else {
    layernormal_inference_fp16_moreN(queue, input, output, gamma, beta,
                                     running_mean, running_var, idims, format,
                                     epsilon);
  }
}

}  // namespace normal_base
}  // namespace ops

}  // namespace xhcl

#endif  //  __STCL_BATCHNORMAL_FP16_IMPL_CPP__
