#ifndef __STCL_BATCHNORMAL_FP16_IMPL_CPP__
#define __STCL_BATCHNORMAL_FP16_IMPL_CPP__

#include "sycl_normalization_impl.hpp"

namespace xhcl {
namespace ops {
namespace normal_base {

void layernormal_fp16(xhcl::handle &handle,
                      ::sycl::buffer<::sycl::half> *input,
                      ::sycl::buffer<::sycl::half> *output,
                      ::sycl::buffer<float> *gamma, ::sycl::buffer<float> *beta,
                      float *tmp_device, xhcl::dims idims,
                      xhcl::format_tag format, float epsilon) {
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  // auto input_device = static_cast<::sycl::half *>(input.getBuffer());
  // auto output_device = static_cast<::sycl::half *>(output.getBuffer());
  // auto gamma_device = static_cast<float *>(gamma.getBuffer());
  // auto beta_device = static_cast<float *>(beta.getBuffer());
  // auto format = input.getBufferDesc().getFormat();
  const size_t N = idims[0];
  const int amount = idims[1] * idims[2] * idims[3];
  const float HWC_fp = static_cast<float>(amount);
  float EPSILON = 1e-5;
  if (N <= 16) {
    // float zero_tmp[N] = {0.0f};
    // std::vector<float> zero_tmp(N, 0.0f);
    // float *tmp_device =
    //     static_cast<float *>(::sycl::malloc_device(N * sizeof(float),
    //     *queue));
    // float *tmp_mean =
    //     static_cast<float *>(::sycl::malloc_device(N * sizeof(float),
    //     *queue));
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
      cgh.parallel_for<class test_layer_fp16>(
          ::sycl::nd_range<1>(::sycl::range<1>(2 * N), ::sycl::range<1>(2 * N)),
          [=](::sycl::nd_item<1> item) {
            int local_id = item.get_local_id(0);
            tmp_device[local_id] = 0.0f;
          });
    });
    queue->submit([&](::sycl::handler &cgh) {
      ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                              cgh);
      ::sycl::local_accessor<float> local_mem2((::sycl::range<1>(group_size)),
                                               cgh);
      auto input_device =
          input->template get_access<::sycl::access::mode::read_write>(cgh);
      cgh.parallel_for<class layer_norm0_fp16>(
          ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            float double_buffer[2] = {0.0f};
            int local_id = item.get_local_id(0);
            int group_id = item.get_group(0);
            local_mem[local_id] = 0.0f;
            local_mem2[local_id] = 0.0f;
            float input_reg = 0.0f;
            float Mean = 0.0f;
            float Variance = 0.0f;
            int G_num = group_id % a_CHW_for_groups;
            int N_num = group_id / a_CHW_for_groups;
            double_buffer[0] =
                G_num * group_size + local_id < amount
                    ? static_cast<float>(
                          input_device[N_num * amount + G_num * group_size +
                                       local_id])
                    : 0.0f;
            int next_mem = 0;

            for (int i = 0; i < row_loop_times - 1; ++i) {
              int cur_mem = i & 1;
              next_mem = (i + 1) & 1;
              int col_offset = (i + 1) * (a_CHW_for_groups * group_size) +
                               G_num * group_size + local_id;
              input_reg = double_buffer[cur_mem];
              double_buffer[next_mem] =
                  col_offset < amount
                      ? static_cast<float>(
                            input_device[N_num * amount + col_offset])
                      : 0.0f;
              Mean += input_reg;
              Variance += input_reg * input_reg;
              // item.barrier();
            }
            Mean += double_buffer[next_mem];
            Variance += double_buffer[next_mem] * double_buffer[next_mem];
            local_mem[local_id] = Mean;
            local_mem2[local_id] = Variance;
            item.barrier();
            for (int stride = group_size / 2; stride > 0; stride /= 2) {
              if (local_id < stride) {
                local_mem[local_id] += local_mem[local_id + stride];
                local_mem2[local_id] += local_mem2[local_id + stride];
              }
              item.barrier();
            }
            
            Mean = local_mem[0];
            Variance = local_mem2[0];
            if (local_id == 0) {
              ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                                 ::sycl::memory_scope::device,
                                 ::sycl::access::address_space::global_space>
                  atomicAddMean(tmp_device[N_num]);
              atomicAddMean.fetch_add(Mean);
              ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                                 ::sycl::memory_scope::device,
                                 ::sycl::access::address_space::global_space>
                  atomicAddVariance(tmp_device[N + N_num]);
              atomicAddVariance.fetch_add(Variance);
            }
          });
    });

    queue->submit([&](::sycl::handler &cgh) {
      auto input_device =
          input->template get_access<::sycl::access::mode::read_write>(cgh);
      auto output_device =
          output->template get_access<::sycl::access::mode::read_write>(cgh);
      auto gamma_device =
          gamma->template get_access<::sycl::access::mode::read_write>(cgh);
      auto beta_device =
          beta->template get_access<::sycl::access::mode::read_write>(cgh);

      cgh.parallel_for<class layer_norm1_fp16>(
          ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            /* Normalize input */
            int local_id = item.get_local_id(0);
            int group_id = item.get_group(0);
            int G_num = group_id % a_CHW_for_groups;
            int N_num = group_id / a_CHW_for_groups;
            float Mean = tmp_device[N_num] / HWC_fp;
            float Variance = tmp_device[N + N_num] / HWC_fp - Mean * Mean;
            float double_buffer[2] = {0.0f};
            int a_HW_group_id =
                group_id % a_CHW_for_groups;  // 处理同一个HW中排第几个group
            float tmp1 = 0.0f;
            float tmp2 = ::sycl::sqrt(Variance + EPSILON);
            float gamma = gamma_device[N_num];
            float beta = beta_device[N_num];
            double_buffer[0] =
                G_num * group_size + local_id < amount
                    ? gamma * ((static_cast<float>(
                                    input_device[N_num * amount +
                                                 G_num * group_size +
                                                 local_id]) -
                                Mean) /
                               tmp2) +
                          beta
                    : 0.0f;
            int next_mem = 0;
            size_t col_offset_next = G_num * group_size + local_id;
            size_t offset_next = N_num * amount + col_offset_next;
// #pragma unroll
            for (int i = 0; i < row_loop_times - 1; i++) {
              int cur_mem = i & 1;
              next_mem = (i + 1) & 1;
              size_t col_offset = i * (a_CHW_for_groups * group_size) +
                                  G_num * group_size + local_id;
              size_t offset = N_num * amount + col_offset;
              col_offset_next = (i + 1) * (a_CHW_for_groups * group_size) +
                                G_num * group_size + local_id;
              offset_next = N_num * amount + col_offset_next;
              double_buffer[next_mem] =
                  col_offset_next < amount
                      ? gamma * ((static_cast<float>(
                                      input_device[offset_next]) -
                                  Mean) /
                                 tmp2) +
                            beta
                      : 0.0f;

              if (col_offset < amount) {
                output_device[offset] =
                    static_cast<::sycl::half>(double_buffer[cur_mem]);
              }
            }
            if (col_offset_next < amount) {
              output_device[offset_next] =
                  static_cast<::sycl::half>(double_buffer[next_mem]);
            }
          });
    });
  } else {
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
      cgh.parallel_for<class layer_norm_moreC_fp16>(
          ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                              ::sycl::range<1>(group_size)),
          [=](::sycl::nd_item<1> item) {
            float double_buffer[2] = {0.0f};
            int local_id = item.get_local_id(0);
            int group_id = item.get_group(0);
            local_mem[local_id] = 0.0f;
            local_mem2[local_id] = 0.0f;
            float input_reg = 0.0f;
            float Mean = 0.0f;
            float Variance = 0.0f;
            double_buffer[0] =
                local_id < amount
                    ? static_cast<float>(
                          input_device[group_id * amount + local_id])
                    : 0.0f;
            int next_mem = 0;
// #pragma unroll
            for (int i = 0; i < row_loop_times - 1; ++i) {
              int cur_mem = i & 1;
              next_mem = (i + 1) & 1;
              int col_offset = (i + 1) * group_size + local_id;
              input_reg = double_buffer[cur_mem];
              double_buffer[next_mem] =
                  col_offset < amount
                      ? static_cast<float>(
                            input_device[group_id * amount + col_offset])
                      : 0.0f;
              Mean += input_reg;
              Variance += input_reg * input_reg;
            }
            Mean += double_buffer[next_mem];
            Variance += double_buffer[next_mem] * double_buffer[next_mem];
            local_mem[local_id] = Mean;
            local_mem2[local_id] = Variance;
            item.barrier();
            for (int stride = group_size / 2; stride > 0; stride /= 2) {
              if (local_id < stride) {
                local_mem[local_id] += local_mem[local_id + stride];
                local_mem2[local_id] += local_mem2[local_id + stride];
              }
              item.barrier();
            }
            
            Mean = local_mem[0] / HWC_fp;
            Variance = local_mem2[0] / HWC_fp - Mean * Mean;
            item.barrier();
            /* Normalize input */
            float tmp1 = 0.0f;
            float tmp2 = ::sycl::sqrt(Variance + EPSILON);
            float gamma = gamma_device[group_id];
            float beta = beta_device[group_id];
            double_buffer[0] =
                local_id < amount
                    ? gamma * ((static_cast<float>(
                                    input_device[group_id * amount +
                                                 local_id]) -
                                Mean) /
                               tmp2) +
                          beta
                    : 0.0f;
            next_mem = 0;
            size_t col_offset_next = local_id;
            size_t offset_next = group_id * amount + col_offset_next;
// #pragma unroll
            for (int i = 0; i < row_loop_times - 1; i++) {
              int cur_mem = i & 1;
              next_mem = (i + 1) & 1;
              size_t col_offset = i * group_size + local_id;
              size_t offset = group_id * amount + col_offset;
              col_offset_next = (i + 1) * group_size + local_id;
              offset_next = group_id * amount + col_offset_next;
              double_buffer[next_mem] =
                  col_offset_next < amount
                      ? gamma * ((static_cast<float>(
                                      input_device[offset_next]) -
                                  Mean) /
                                 tmp2) +
                            beta
                      : 0.0f;
              if (col_offset < amount) {
                output_device[offset] =
                    static_cast<::sycl::half>(double_buffer[cur_mem]);
              }
            }
            if (col_offset_next < amount) {
              output_device[offset_next] =
                  static_cast<::sycl::half>(double_buffer[next_mem]);
            }
            /* Apply scale and shift */
          });
    });
  }
}

}  // namespace normal_base
}  // namespace ops

}  // namespace xhcl

#endif  //  __STCL_BATCHNORMAL_FP16_IMPL_CPP__
