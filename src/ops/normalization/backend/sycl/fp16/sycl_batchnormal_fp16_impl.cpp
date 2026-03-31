#ifndef __STCL_BATCHNORMAL_FP16_IMPL_CPP__
#define __STCL_BATCHNORMAL_FP16_IMPL_CPP__

#include "sycl_normalization_impl.hpp"

namespace xhcl {
namespace ops {
namespace normal_base {

void batchnormal_fp16(xhcl::handle &handle,
                      ::sycl::buffer<::sycl::half> *input,
                      ::sycl::buffer<::sycl::half> *output,
                      ::sycl::buffer<float> *gamma, ::sycl::buffer<float> *beta,
                      ::sycl::buffer<float> *running_mean,
                      ::sycl::buffer<float> *running_var, float *tmp_device,
                      xhcl::dims idims, xhcl::format_tag format,
                      float epsilon) {
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  const size_t N = idims[0];
  const size_t C = idims[1];
  const size_t H = idims[2];
  const size_t W = idims[3];
  const int amount = (N * H * W);
  const float N_fp = static_cast<float>(N);
  const float HW_fp = static_cast<float>(H * W);
  float EPSILON = epsilon;
  if (format == xhcl::format_tag::NCHW) {
    if (N == 1 && (H * W) % 4 == 0) {
      // float *tmp_d = static_cast<float *>(::sycl::malloc_device(
      //     sizeof(float) * idims[0] * idims[1] * idims[2] * idims[3],
      //     *queue));
      const size_t group_size = 128;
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
            running_var->template get_access<::sycl::access::mode::read_write>(
                cgh);
        ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                                cgh);
        ::sycl::local_accessor<float> local_mem2((::sycl::range<1>(group_size)),
                                                 cgh);

        cgh.parallel_for<class batch_norm_moreC_NCHW_1N_fp16>(
            ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              int local_id = item.get_local_id(0);
              int group_id = item.get_group(0);
              local_mem[local_id] = 0.0f;
              local_mem2[local_id] = 0.0f;
              float Mean = 0.0f;
              float Variance = 0.0f;
              float reg__ = 0.0f;
              int col_offset = 0;
// #pragma unroll
              for (int i = 0; i < loop_times; ++i) {
                col_offset = i * group_size + local_id;
                reg__ = col_offset < H * W
                            ? static_cast<float>(
                                  input_device[group_id * H * W + col_offset])
                            : 0.0f;
                Mean += reg__;
                Variance += reg__ * reg__;
              }
              local_mem[local_id] = Mean;
              local_mem2[local_id] = Variance;
              item.barrier();
// #pragma unroll
              for (int stride = group_size / 2; stride > 0; stride /= 2) {
                if (local_id < stride) {
                  local_mem[local_id] += local_mem[local_id + stride];
                  local_mem2[local_id] += local_mem2[local_id + stride];
                }
                item.barrier();
              }
              
              Mean = local_mem[0] / N_fp / HW_fp;
              Variance = local_mem2[0] / N_fp / HW_fp - Mean * Mean;
              if (local_id == 0) {
                mean_device[group_id] = Mean;
                var_device[group_id] = Variance;
              }
              item.barrier();
              // Normalize input
              Variance = ::sycl::sqrt(Variance + EPSILON);
              float gamma = gamma_device[group_id];
              float beta = beta_device[group_id];
              ::sycl::half normal_reg[4] = {0.0f};
              ::sycl::half output_result[4] = {0.0f};

// #pragma unroll
              for (int i = 0; i < loop_times_float4; i++) {
                col_offset = i * 4 * group_size + local_id * 4;
                if (col_offset < H * W) {
                  FETCH_HALF4(normal_reg[0]) =
                      FETCH_HALF4(input_device[group_id * H * W + col_offset]);
                  output_result[0] = static_cast<::sycl::half>(
                      gamma * (static_cast<float>(normal_reg[0]) - Mean) /
                          Variance +
                      beta);
                  output_result[1] = static_cast<::sycl::half>(
                      gamma * (static_cast<float>(normal_reg[1]) - Mean) /
                          Variance +
                      beta);
                  output_result[2] = static_cast<::sycl::half>(
                      gamma * (static_cast<float>(normal_reg[2]) - Mean) /
                          Variance +
                      beta);
                  output_result[3] = static_cast<::sycl::half>(
                      gamma * (static_cast<float>(normal_reg[3]) - Mean) /
                          Variance +
                      beta);
                  FETCH_HALF4(output_device[group_id * H * W + col_offset]) =
                      FETCH_HALF4(output_result[0]);

                  // output_device[group_id * H * W + col_offset] =
                  // static_cast<::sycl::half>
                  //     (gamma * (reg__ - Mean) / Variance + beta);
                }
              }
              // Apply scale and shift
            });
      });

    } else if (C < 128) {
      const size_t group_size = DYNAMIC_GROUP_SZ((H * W));
      const size_t a_HW_for_group = N;
      const size_t all_group_num = a_HW_for_group * C;
      const size_t HW_times = (H * W + group_size - 1) / (group_size);
      const size_t loop_times = HW_times;

      queue->submit([&](::sycl::handler &cgh) {
        cgh.parallel_for<class test_batch_fp16>(
            ::sycl::nd_range<1>(::sycl::range<1>(2 * C),
                                ::sycl::range<1>(2 * C)),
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
        cgh.parallel_for<class batch_norm_NCHW_fp16>(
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
              int C_num = group_id % C;
              int N_num = group_id / C;  // 处理同一个HW中排第几个group
              double_buffer[0] = local_id < H * W
                                     ? static_cast<float>(input_device[N_num * H * W * C +
                                                    C_num * H * W + local_id])
                                     : 0.0f;
              int next_mem = 0;
              // #pragma unroll
              for (int i = 0; i < loop_times - 1; ++i) {
                int cur_mem = i & 1;
                next_mem = (i + 1) & 1;
                int col_offset = (i + 1) * group_size + local_id;
                input_reg = double_buffer[cur_mem];

                double_buffer[next_mem] =
                    col_offset < H * W
                        ? static_cast<float>(input_device[N_num * H * W * C + C_num * H * W +
                                       col_offset])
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
              
              Mean = local_mem[0];
              Variance = local_mem2[0];
              if (local_id == 0) {
                ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                                   ::sycl::memory_scope::device,
                                   ::sycl::access::address_space::global_space>
                    atomicAddMean(tmp_device[C_num]);
                atomicAddMean.fetch_add(Mean);
                ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                                   ::sycl::memory_scope::device,
                                   ::sycl::access::address_space::global_space>
                    atomicAddVariance(tmp_device[C + C_num]);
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
        auto mean_device =
            running_mean->template get_access<::sycl::access::mode::read_write>(
                cgh);
        auto var_device =
            running_var->template get_access<::sycl::access::mode::read_write>(
                cgh);
        cgh.parallel_for<class norm_NCHW_fp16>(
            ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              // Normalize input
              int local_id = item.get_local_id(0);
              int group_id = item.get_group(0);
              int C_num = group_id % C;
              int N_num = group_id / C;
              float Mean = tmp_device[C_num] / (N_fp * HW_fp);

              float Variance =
                  tmp_device[C + C_num] / (N_fp * HW_fp) - Mean * Mean;
              float double_buffer[2] = {0.0f};
              int a_HW_group_id =
                  group_id % a_HW_for_group;  // 处理同一个HW中排第几个group
              float tmp1 = 0.0f;
              float tmp2 = ::sycl::sqrt(Variance + EPSILON);
              float gamma = gamma_device[C_num];
              float beta = beta_device[C_num];
              tmp1 = local_id < H * W
                         ? (static_cast<float>(input_device[N_num * H * W * C + C_num * H * W +
                                         local_id]) -
                            Mean)
                         : 0.0f;
              double_buffer[0] =
                  local_id < H * W ? gamma * (tmp1 / tmp2) + beta : 0.0f;
              size_t col_offset_next = local_id;
              size_t offset_next =
                  N_num * H * W * C + C_num * H * W + col_offset_next;
              int next_mem = 0;

              // #pragma unroll
              for (int i = 0; i < loop_times - 1; i++) {
                int cur_mem = i & 1;
                next_mem = (i + 1) & 1;
                size_t col_offset = i * group_size + local_id;
                size_t offset = N_num * H * W * C + C_num * H * W + col_offset;
                col_offset_next = (i + 1) * group_size + local_id;
                offset_next =
                    N_num * H * W * C + C_num * H * W + col_offset_next;
                double_buffer[next_mem] =
                    col_offset_next < H * W
                        ? gamma * ((static_cast<float>(input_device[offset_next]) - Mean) / tmp2) +
                              beta
                        : 0.0f;

                if (col_offset < H * W) {
                  output_device[offset] = static_cast<::sycl::half>(double_buffer[cur_mem]);
                }
              }
              if (col_offset_next < H * W) {
                output_device[offset_next] = static_cast<::sycl::half>(double_buffer[next_mem]);
              }
              if (local_id == 0 && N_num == 0) {
                var_device[C_num] = Variance;
                mean_device[C_num] = Mean;
              }
            });
      });
    } else if (H * W == 1) {
      const size_t group_size = 256;
      const size_t loop_times = (N + group_size - 1) / group_size;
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
            running_var->template get_access<::sycl::access::mode::read_write>(
                cgh);
        ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                                cgh);
        ::sycl::local_accessor<float> local_mem2((::sycl::range<1>(group_size)),
                                                 cgh);

        cgh.parallel_for<class batch_norm_special_NCHW_fp16>(
            ::sycl::nd_range<1>(::sycl::range<1>(C * group_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              int local_id = item.get_local_id(0);
              int group_id = item.get_group(0);
              local_mem[local_id] = 0.0f;
              local_mem2[local_id] = 0.0f;
              float Mean = 0.0f;
              float Variance = 0.0f;
              float input_reg = 0.0f;
// #pragma unroll
              for (int i = 0; i < loop_times; ++i) {
                int row_offset = i * group_size + local_id;
                input_reg = row_offset < N
                                ? static_cast<float>(
                                      input_device[row_offset * C + group_id])
                                : 0.0f;
                Mean += input_reg;
                Variance += input_reg * input_reg;
              }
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
              Mean = local_mem[0] / N;
              Variance = local_mem2[0] / N - Mean * Mean;
              if (local_id == 0) {
                mean_device[group_id] = Mean;
                var_device[group_id] = Variance;
              }
              // item.barrier();
              // Normalize input
              float tmp1 = 0.0f;
              Variance = ::sycl::sqrt(Variance + EPSILON);
              float gamma = gamma_device[group_id];
              float beta = beta_device[group_id];
// #pragma unroll
              for (int i = 0; i < loop_times; i++) {
                size_t row_offset = i * group_size + local_id;
                size_t offset = row_offset * C + group_id;
                if (row_offset < N) {
                  output_device[offset] = static_cast<::sycl::half>(
                      gamma *
                          ((static_cast<float>(input_device[offset]) - Mean) /
                           Variance) +
                      beta);
                }
              }
              // Apply scale and shift
            });
      });
    } else {
      const size_t group_size = DYNAMIC_GROUP_SZ((H * W));
      const size_t all_group_num = C;
      const size_t HW_times = (H * W + group_size - 1) / group_size;
      const size_t loop_times = HW_times * N;
      const int small_loop = 8;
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
        auto mean_device =
            running_mean->template get_access<::sycl::access::mode::read_write>(
                cgh);
        auto var_device =
            running_var->template get_access<::sycl::access::mode::read_write>(
                cgh);
        cgh.parallel_for<class batch_norm_moreC_NCHW_fp16>(
            ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              float double_buffer[2] = {0.0f};
              int local_id = item.get_local_id(0);
              int group_id = item.get_group(0);
              local_mem[local_id] = 0.0f;
              local_mem2[local_id] = 0.0f;
              float Mean = 0.0f;
              float Variance = 0.0f;
              int cur_mem = 0, next_mem = 0;
              double_buffer[0] =
                  local_id < H * W
                      ? static_cast<float>(
                            input_device[group_id * H * W + local_id])
                      : 0.0f;
// #pragma unroll
              for (int i = 0; i < loop_times - 1; ++i) {
                cur_mem = i & 1;
                next_mem = (i + 1) & 1;
                int col_offset = ((i + 1) % HW_times) * group_size + local_id;
                double_buffer[next_mem] =
                    col_offset < H * W
                        ? static_cast<float>(
                              input_device[((i + 1) / HW_times) * H * W * C +
                                           group_id * H * W + col_offset])
                        : 0.0f;
                Mean += double_buffer[cur_mem];
                Variance += double_buffer[cur_mem] * double_buffer[cur_mem];
              }
              Mean += double_buffer[next_mem];
              Variance += double_buffer[next_mem] * double_buffer[next_mem];
              local_mem[local_id] = Mean;
              local_mem2[local_id] = Variance;
              item.barrier();
// #pragma unroll
              for (int stride = group_size / 2; stride > 0; stride /= 2) {
                if (local_id < stride) {
                  local_mem[local_id] += local_mem[local_id + stride];
                  local_mem2[local_id] += local_mem2[local_id + stride];
                }
                item.barrier();
              }
              
              Mean = local_mem[0] / (N_fp * HW_fp);
              Variance = local_mem2[0] / (N_fp * HW_fp) - Mean * Mean;
              if (local_id == 0) {
                mean_device[group_id] = Mean;
                var_device[group_id] = Variance;
              }
              item.barrier();
              // Normalize input
              float tmp1 = 0.0f;
              Variance = ::sycl::sqrt(Variance + EPSILON);
              float gamma = gamma_device[group_id];
              float beta = beta_device[group_id];
              tmp1 = local_id < H * W
                         ? (static_cast<float>(
                                input_device[group_id * H * W + local_id]) -
                            Mean)
                         : 0.0f;
              double_buffer[0] =
                  local_id < H * W ? gamma * (tmp1 / Variance) + beta : 0.0f;
              next_mem = 0;
              size_t col_offset_next = local_id;
              size_t offset_next = group_id * H * W + col_offset_next;

// #pragma unroll
              for (int i = 0; i < loop_times - 1; i++) {
                int cur_mem = i & 1;
                next_mem = (i + 1) & 1;
                size_t col_offset = (i % HW_times) * group_size + local_id;
                size_t offset =
                    (i / HW_times) * H * W * C + group_id * H * W + col_offset;
                col_offset_next = ((i + 1) % HW_times) * group_size + local_id;
                offset_next = ((i + 1) / HW_times) * H * W * C +
                              group_id * H * W + col_offset_next;
                double_buffer[next_mem] =
                    col_offset_next < H * W
                        ? gamma * ((static_cast<float>(
                                        input_device[offset_next]) -
                                    Mean) /
                                   Variance) +
                              beta
                        : 0.0f;
                if (col_offset < H * W) {
                  output_device[offset] =
                      static_cast<::sycl::half>(double_buffer[cur_mem]);
                }
              }
              if (col_offset_next < H * W) {
                output_device[offset_next] =
                    static_cast<::sycl::half>(double_buffer[next_mem]);
              }
              // Apply scale and shift
            });
      });
    }
  } else if (format == xhcl::format_tag::NHWC) {
    if (C < 32 && amount > 1024) {
      const size_t group_size = DYNAMIC_GROUP_SZ((amount));
      const size_t a_NHW_for_group = GROUP_NUM / C;
      const size_t all_group_num = a_NHW_for_group * C;
      const size_t row_loop_times =
          (amount + a_NHW_for_group * group_size - 1) /
          (a_NHW_for_group * group_size);
      queue->submit([&](::sycl::handler &cgh) {
        cgh.parallel_for<class test>(
            ::sycl::nd_range<1>(::sycl::range<1>(2 * C),
                                ::sycl::range<1>(2 * C)),
            [=](::sycl::nd_item<1> item) {
              int local_id = item.get_local_id(0);
              tmp_device[local_id] = 0.0f;
              // tmp_mean[local_id] = 0.0f;
            });
      });
      queue->submit([&](::sycl::handler &cgh) {
        auto input_device =
            input->template get_access<::sycl::access::mode::read_write>(cgh);

        ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                                cgh);
        ::sycl::local_accessor<float> local_mem2((::sycl::range<1>(group_size)),
                                                 cgh);
        cgh.parallel_for<class batch_norm_NHWC_fp16>(
            ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              float double_buffer[2] = {0.0f, 0.0f};
              int local_id = item.get_local_id(0);
              int group_id = item.get_group(0);
              local_mem[local_id] = 0.0f;
              local_mem2[local_id] = 0.0f;
              float input_reg = 0.0f;
              float Mean = 0.0f;
              float Variance = 0.0f;
              int NHW_group_num = group_id / C;
              int C_num = group_id % C;
              double_buffer[0] =
                  (NHW_group_num * group_size + local_id) < amount
                      ? static_cast<float>(
                            input_device
                                [(NHW_group_num * group_size + local_id) * C +
                                 C_num])
                      : 0.0f;
              int next_mem = 0;
// #pragma unroll
              for (int i = 0; i < row_loop_times - 1; ++i) {
                int cur_mem = i & 1;
                next_mem = (i + 1) & 1;
                int row_offset = (i + 1) * a_NHW_for_group * group_size +
                                 (NHW_group_num * group_size + local_id);
                input_reg = double_buffer[cur_mem];
                double_buffer[next_mem] =
                    row_offset < amount
                        ? static_cast<float>(
                              input_device[row_offset * C + C_num])
                        : 0.0f;
                Mean += input_reg;
                Variance += input_reg * input_reg;
              }
              Mean += double_buffer[next_mem];
              Variance += double_buffer[next_mem] * double_buffer[next_mem];
              local_mem[local_id] = Mean;
              local_mem2[local_id] = Variance;
              item.barrier();
// #pragma unroll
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
                    atomicAddMean(tmp_device[C_num]);
                atomicAddMean.fetch_add(Mean);
                ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                                   ::sycl::memory_scope::device,
                                   ::sycl::access::address_space::global_space>
                    atomicAddVariance(tmp_device[C + C_num]);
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
        auto mean_device =
            running_mean->template get_access<::sycl::access::mode::read_write>(
                cgh);
        auto var_device =
            running_var->template get_access<::sycl::access::mode::read_write>(
                cgh);
        cgh.parallel_for<class norm_NHWC_fp16>(
            ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                                ::sycl::range<1>(group_size)),
            [=](::sycl::nd_item<1> item) {
              // Normalize input
              int local_id = item.get_local_id(0);
              int group_id = item.get_group(0);
              int C_num = group_id % C;
              int NHW_group_num = group_id / C;
              float Mean = tmp_device[C_num] / (N_fp * HW_fp);
              float Variance =
                  tmp_device[C + C_num] / (N_fp * HW_fp) - Mean * Mean;
              float double_buffer[2] = {0.0f};
              float tmp1 = 0.0f;
              float tmp2 = ::sycl::sqrt(Variance + EPSILON);
              float gamma = gamma_device[C_num];
              float beta = beta_device[C_num];
              tmp1 = (NHW_group_num * group_size + local_id) < amount
                         ? (static_cast<float>(
                                input_device[(NHW_group_num * group_size +
                                              local_id) *
                                                 C +
                                             C_num]) -
                            Mean)
                         : 0.0f;
              double_buffer[0] =
                  local_id < amount ? gamma * (tmp1 / tmp2) + beta : 0.0f;
              int next_mem = 0;
              size_t row_offset_next = (NHW_group_num * group_size + local_id);
              size_t offset_next = row_offset_next * C + C_num;

// #pragma unroll
              for (int i = 0; i < row_loop_times - 1; i++) {
                int cur_mem = i & 1;
                next_mem = (i + 1) & 1;
                size_t row_offset = i * a_NHW_for_group * group_size +
                                    (NHW_group_num * group_size + local_id);
                size_t offset = row_offset * C + C_num;
                row_offset_next = (i + 1) * a_NHW_for_group * group_size +
                                  (NHW_group_num * group_size + local_id);
                offset_next = row_offset_next * C + C_num;
                double_buffer[next_mem] =
                    row_offset_next < amount
                        ? gamma * ((static_cast<float>(
                                        input_device[offset_next]) -
                                    Mean) /
                                   tmp2) +
                              beta
                        : 0.0f;
                if (row_offset < amount) {
                  output_device[offset] =
                      static_cast<::sycl::half>(double_buffer[cur_mem]);
                }
              }
              if (row_offset_next < amount) {
                output_device[offset_next] =
                    static_cast<::sycl::half>(double_buffer[next_mem]);
              }
              if (local_id == 0 && NHW_group_num == 0) {
                var_device[C_num] = Variance;
                mean_device[C_num] = Mean;
              }
            });
      });
    } else {
      const size_t group_size = DYNAMIC_GROUP_SZ((amount));
      const size_t all_group_num = C;
      const size_t row_loop_times = (amount + group_size - 1) / group_size;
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
            running_var->template get_access<::sycl::access::mode::read_write>(
                cgh);
        ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                                cgh);
        ::sycl::local_accessor<float> local_mem2((::sycl::range<1>(group_size)),
                                                 cgh);
        cgh.parallel_for<class batch_norm_moreC_NHWC_fp16>(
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
                  local_id < amount ? static_cast<float>(
                                          input_device[local_id * C + group_id])
                                    : 0.0f;
              int next_mem = 0;
// #pragma unroll
              for (int i = 0; i < row_loop_times - 1; ++i) {
                int cur_mem = i & 1;
                next_mem = (i + 1) & 1;
                int row_offset = (i + 1) * group_size + local_id;
                input_reg = double_buffer[cur_mem];
                double_buffer[next_mem] =
                    row_offset < amount
                        ? static_cast<float>(
                              input_device[row_offset * C + group_id])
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
              
              Mean = local_mem[0] / (N_fp * HW_fp);
              Variance = local_mem2[0] / (N_fp * HW_fp) - Mean * Mean;
              if (local_id == 0) {
                mean_device[group_id] = Mean;
                var_device[group_id] = Variance;
              }
              item.barrier();
              // Normalize input
              float tmp1 = 0.0f;
              float tmp2 = ::sycl::sqrt(Variance + EPSILON);
              float gamma = gamma_device[group_id];
              float beta = beta_device[group_id];
              tmp1 = local_id < amount
                         ? (static_cast<float>(
                                input_device[local_id * C + group_id]) -
                            Mean)
                         : 0.0f;
              double_buffer[0] =
                  local_id < amount ? gamma * (tmp1 / tmp2) + beta : 0.0f;
              next_mem = 0;
              size_t row_offset_next = local_id;
              size_t offset_next = row_offset_next * C + group_id;
// #pragma unroll
              for (int i = 0; i < row_loop_times - 1; i++) {
                int cur_mem = i & 1;
                next_mem = (i + 1) & 1;
                size_t row_offset = i * group_size + local_id;
                size_t offset = row_offset * C + group_id;
                row_offset_next = (i + 1) * group_size + local_id;
                offset_next = row_offset_next * C + group_id;
                double_buffer[next_mem] =
                    row_offset_next < amount
                        ? gamma * ((static_cast<float>(
                                        input_device[offset_next]) -
                                    Mean) /
                                   tmp2) +
                              beta
                        : 0.0f;
                if (row_offset < amount) {
                  output_device[offset] =
                      static_cast<::sycl::half>(double_buffer[cur_mem]);
                }
              }
              if (row_offset_next < amount) {
                output_device[offset_next] =
                    static_cast<::sycl::half>(double_buffer[next_mem]);
              }
              // Apply scale and shift
            });
      });
    }
  }
}

}  // namespace normal_base
}  // namespace ops

}  // namespace xhcl

#endif  //  __STCL_BATCHNORMAL_FP16_IMPL_CPP__
