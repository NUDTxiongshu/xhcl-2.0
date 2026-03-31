#ifndef __STCL_BATCHNORMAL_FP32_IMPL_CPP__
#define __STCL_BATCHNORMAL_FP32_IMPL_CPP__

#include "sycl_normalization_impl.hpp"

namespace xhcl {
namespace ops {
namespace normal_base {

void batchnormal_inference_fp32_NCHW_align_N1(
    ::sycl::queue *queue, ::sycl::buffer<float> *input,
    ::sycl::buffer<float> *output, ::sycl::buffer<float> *gamma,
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

    cgh.parallel_for<class batch_norm_inference_N1_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          // int global_id = group_id*group_size + local_id;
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
          float normal_reg[4] = {0.0f};
          float output_result[4] = {0.0f};
          // #pragma unroll
          for (int i = 0; i < loop_times_float4; i++) {
            col_offset = i * 4 * group_size + local_id * 4;
            if (col_offset < H * W) {
              FETCH_FLOAT4(normal_reg[0]) =
                  FETCH_FLOAT4(input_device[group_id * H * W + col_offset]);
              output_result[0] =
                  gamma * ((normal_reg[0]) - Mean) / Variance + beta;
              output_result[1] =
                  gamma * ((normal_reg[1]) - Mean) / Variance + beta;
              output_result[2] =
                  gamma * ((normal_reg[2]) - Mean) / Variance + beta;
              output_result[3] =
                  gamma * ((normal_reg[3]) - Mean) / Variance + beta;
              FETCH_FLOAT4(output_device[group_id * H * W + col_offset]) =
                  FETCH_FLOAT4(output_result[0]);
            }
          }
          // Apply scale and shift
        });
  });
}

void batchnormal_inference_fp32_NCHW_common(
    ::sycl::queue *queue, ::sycl::buffer<float> *input,
    ::sycl::buffer<float> *output, ::sycl::buffer<float> *gamma,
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
    cgh.parallel_for<class batch_norm_inference_moreN_fp32>(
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
          float tmp2 = ::sycl::sqrt(Variance + EPSILON);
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
                  gamma * ((input_device[offset] - Mean) / tmp2) + beta;
            }
          }
        });
  });
}

#define VEC_FLOAT 4
// #define MAX_GROUP_SIZE 256
// #define MAX_GROUP_NUM 256

void batchnormal_inference_fp32_NHWC_common(
    ::sycl::queue *queue, ::sycl::buffer<float> *input,
    ::sycl::buffer<float> *output, ::sycl::buffer<float> *gamma,
    ::sycl::buffer<float> *beta, ::sycl::buffer<float> *running_mean,
    ::sycl::buffer<float> *running_var, xhcl::dims idims, float epsilon,
    size_t N, size_t C, size_t H, size_t W) {
  const int amount = (N * H * W);
  const int size = (N * H * W * C);
  float EPSILON = epsilon;
  const size_t size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  const size_t group_size = MAX_GROUP_SIZE;
  const size_t group_num = MAX_GROUP_NUM;
  const int all_threads = group_size * group_num;
  const size_t loop_times =
      (size + all_threads * VEC_FLOAT - 1) / (all_threads * VEC_FLOAT);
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
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(C)), cgh);
    ::sycl::local_accessor<float> local_mem2((::sycl::range<1>(C)), cgh);
    ::sycl::local_accessor<float> local_mem3((::sycl::range<1>(C)), cgh);
    ::sycl::local_accessor<float> local_mem4((::sycl::range<1>(C)), cgh);
    cgh.parallel_for<class batch_norm_inference_NHWC_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(all_threads),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          int global_id = group_id * group_size + local_id;
          if (local_id < C) {
            local_mem[local_id] = mean_device[local_id];
            local_mem2[local_id] = var_device[local_id];
            local_mem3[local_id] = gamma_device[local_id];
            local_mem4[local_id] = beta_device[local_id];
          }
          item.barrier();
          ::sycl::float4 Mean = {0.0f, 0.0f, 0.0f, 0.0f};
          ::sycl::float4 Variance = {0.0f, 0.0f, 0.0f, 0.0f};
          // Normalize input
          ::sycl::float4 gamma = {0.0f, 0.0f, 0.0f, 0.0f};
          ::sycl::float4 beta = {0.0f, 0.0f, 0.0f, 0.0f};
          ::sycl::float4 input_v = {0.0f, 0.0f, 0.0f, 0.0f};
          ::sycl::float4 output_v = {0.0f, 0.0f, 0.0f, 0.0f};

          // #pragma unroll
          for (int i = 0; i < loop_times; i++) {
            size_t offset = i * all_threads * VEC_FLOAT + global_id * VEC_FLOAT;
            int C_id0 = offset % C;
            int C_id1 = (offset + 1) % C;
            int C_id2 = (offset + 2) % C;
            int C_id3 = (offset + 3) % C;
            Mean[0] = local_mem[C_id0];
            Mean[1] = local_mem[C_id1];
            Mean[2] = local_mem[C_id2];
            Mean[3] = local_mem[C_id3];
            Variance[0] = ::sycl::sqrt(local_mem2[C_id0] + EPSILON);
            Variance[1] = ::sycl::sqrt(local_mem2[C_id1] + EPSILON);
            Variance[2] = ::sycl::sqrt(local_mem2[C_id2] + EPSILON);
            Variance[3] = ::sycl::sqrt(local_mem2[C_id3] + EPSILON);
            gamma[0] = local_mem3[C_id0];
            gamma[1] = local_mem3[C_id1];
            gamma[2] = local_mem3[C_id2];
            gamma[3] = local_mem3[C_id3];
            beta[0] = local_mem4[C_id0];
            beta[1] = local_mem4[C_id1];
            beta[2] = local_mem4[C_id2];
            beta[3] = local_mem4[C_id3];

            if (offset < size) {
              FETCH_FLOAT4(input_v[0]) = FETCH_FLOAT4(input_device[offset]);
              output_v = gamma * ((input_v - Mean) / Variance) + beta;
              FETCH_FLOAT4(output_device[offset]) = FETCH_FLOAT4(output_v);
            }
          }
          // Apply scale and shift
        });
  });
}

void batchnormal_inference_fp32(
    xhcl::handle &handle, ::sycl::buffer<float> *input,
    ::sycl::buffer<float> *output, ::sycl::buffer<float> *gamma,
    ::sycl::buffer<float> *beta, ::sycl::buffer<float> *running_mean,
    ::sycl::buffer<float> *running_var, xhcl::dims idims,
    xhcl::format_tag format, float epsilon) {
  // #ifdef TEST_BN
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  size_t N = idims[0];
  size_t C = (format == xhcl::format_tag::NCHW) ? idims[1] : idims[3];
  size_t H = (format == xhcl::format_tag::NCHW) ? idims[2] : idims[1];
  size_t W = (format == xhcl::format_tag::NCHW) ? idims[3] : idims[2];
  if (format == xhcl::format_tag::NCHW) {
    if (N == 1 && (H * W) % 4 == 0) {
      batchnormal_inference_fp32_NCHW_align_N1(queue, input, output, gamma,
                                               beta, running_mean, running_var,
                                               idims, epsilon, N, C, H, W);
    } else {
      batchnormal_inference_fp32_NCHW_common(queue, input, output, gamma, beta,
                                             running_mean, running_var, idims,
                                             epsilon, N, C, H, W);
    }
  } else if (format == xhcl::format_tag::NHWC) {
    batchnormal_inference_fp32_NHWC_common(queue, input, output, gamma, beta,
                                           running_mean, running_var, idims,
                                           epsilon, N, C, H, W);
  }
  // #endif
}

}  // namespace normal_base
}  // namespace ops

}  // namespace xhcl

#endif  //  __STCL_BATCHNORMAL_FP32_IMPL_CPP__
