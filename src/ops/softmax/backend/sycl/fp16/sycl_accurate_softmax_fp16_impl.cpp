#ifndef __SYCL_ACCURACY_SOFTMAX_FP16_IMPL_CPP__
#define __SYCL_ACCURACY_SOFTMAX_FP16_IMPL_CPP__

#include "sycl_softmax_impl.hpp"

namespace xhcl {
namespace ops {
namespace softmax_base {

static void accurate_softmax_forward_fp16_instance_c_large(
    ::sycl::queue *sycl_queue, ::sycl::buffer<::sycl::half> *input_buffer,
    ::sycl::buffer<::sycl::half> *output_buffer, void *alpha, void *beta,
    int group_limit, int group_size, int *adims, int thread_size,
    int row_loop_times, int group_loop_times, int group_num,
    float *tmp_device) {
  int dims[3] = {0};
  dims[0] = adims[0];
  dims[1] = adims[1];  // N
  dims[2] = adims[2];  // CHW
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class accurate_softmax_instance_00_row_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
          int group_num_per_row =
              (dims[2] + group_size - 1) / group_size > group_limit
                  ? group_limit
                  : (dims[2] + group_size - 1) / group_size;
          int local_group_id = group_id % group_num_per_row;
          // #pragma unroll
          for (int loop0 = 0; loop0 < group_loop_times; loop0++) {
            int row_off = (loop0 * group_num + group_id) / group_num_per_row;
            local_mem[local_id] = 0.0f;
            // #pragma unroll
            for (int loop1 = 0; loop1 < row_loop_times; loop1++) {
              int col_off = loop1 * group_num_per_row * group_size +
                            local_group_id * group_size + local_id;
              int idx = row_off * dims[2] + col_off;
              float input =
                  (row_off < dims[1] && col_off < dims[2])
                      ? ::sycl::exp(static_cast<float>(input_data[idx]))
                      : 0.0f;
              local_mem[local_id] += input;
            }
            item.barrier();
            for (int i = 128; i > 0; i /= 2) {
              if (local_id < i)
                local_mem[local_id] += local_mem[local_id + i];
              item.barrier();
            }

            if (local_id == 0 && row_off < dims[1]) {
              ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                                 ::sycl::memory_scope::device,
                                 ::sycl::access::address_space::global_space>
                  atomicAdd(tmp_device[row_off]);
              atomicAdd.fetch_add(local_mem[0]);
            }
          }
        });
  });
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class accurate_softmax_instance_row_01_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
          int group_num_per_row =
              (dims[2] + group_size - 1) / group_size > group_limit
                  ? group_limit
                  : (dims[2] + group_size - 1) / group_size;
          int local_group_id = group_id % group_num_per_row;
          // #pragma unroll
          for (int loop0 = 0; loop0 < group_loop_times; loop0++) {
            int row_off = (loop0 * group_num + group_id) / group_num_per_row;
            for (int loop1 = 0; loop1 < row_loop_times; loop1++) {
              int col_off = loop1 * group_num_per_row * group_size +
                            local_group_id * group_size + local_id;
              if (row_off < dims[1] && col_off < dims[2]) {
                int idx = row_off * dims[2] + col_off;
                float input = ::sycl::exp(static_cast<float>(input_data[idx]));
                output_data[idx] =
                    static_cast<::sycl::half>(input / tmp_device[row_off]);
              }
            }
          }
        });
  });
}

static void accurate_softmax_forward_fp16_instance_c_less(
    ::sycl::queue *sycl_queue, ::sycl::buffer<::sycl::half> *input_buffer,
    ::sycl::buffer<::sycl::half> *output_buffer, void *alpha, void *beta,
    int group_size, int *adims, int thread_size, int row_loop_times) {
  int dims[3] = {0};
  dims[0] = adims[0];
  dims[1] = adims[1];
  dims[2] = adims[2];
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class accurate_softmax_instance_row_1_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
          int row_off = group_id;

          float input_max0 = MIN_LIMIT;
          local_mem[local_id] = 0.0f;
          // #pragma unroll
          for (int loop0 = 0; loop0 < row_loop_times; loop0++) {
            int col_off = loop0 * group_size + local_id;
            int idx0 = row_off * dims[2] + col_off;
            input_max0 = (row_off < dims[1] && col_off < dims[2] &&
                          static_cast<float>(input_data[idx0]) > input_max0)
                             ? static_cast<float>(input_data[idx0])
                             : input_max0;
          }
          local_mem[local_id] = input_max0;
          item.barrier();

          if (local_id < 128) {
            local_mem[local_id] =
                local_mem[local_id + 128] > local_mem[local_id]
                    ? local_mem[local_id + 128]
                    : local_mem[local_id];
          }
          item.barrier();
          if (local_id < 64) {
            local_mem[local_id] = local_mem[local_id + 64] > local_mem[local_id]
                                      ? local_mem[local_id + 64]
                                      : local_mem[local_id];
          }
          item.barrier();
          if (local_id < 32) {
            local_mem[local_id] = local_mem[local_id + 32] > local_mem[local_id]
                                      ? local_mem[local_id + 32]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 16] > local_mem[local_id]
                                      ? local_mem[local_id + 16]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 8] > local_mem[local_id]
                                      ? local_mem[local_id + 8]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 4] > local_mem[local_id]
                                      ? local_mem[local_id + 4]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 2] > local_mem[local_id]
                                      ? local_mem[local_id + 2]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 1] > local_mem[local_id]
                                      ? local_mem[local_id + 1]
                                      : local_mem[local_id];
          }
          item.barrier();

          input_max0 = local_mem[0];
          item.barrier();

          local_mem[local_id] = 0.0f;
          // #pragma unroll
          for (int loop0 = 0; loop0 < row_loop_times; loop0++) {
            int col_off = loop0 * group_size + local_id;
            int idx0 = row_off * dims[2] + col_off;
            float input0 = (col_off < dims[2] && row_off < dims[1])
                               ? ::sycl::exp(static_cast<float>(
                                     input_data[idx0] - input_max0))
                               : 0.0f;
            local_mem[local_id] += input0;
          }
          item.barrier();

          for (int i = 128; i > 0; i /= 2) {
            if (local_id < i)
              local_mem[local_id] += local_mem[local_id + i];
            item.barrier();
          }

          float common_sum0 = local_mem[0];
          // #pragma unroll
          for (int loop1 = 0; loop1 < row_loop_times; loop1++) {
            int col_off = loop1 * group_size + local_id;
            int idx0 = row_off * dims[2] + col_off;
            if (col_off < dims[2] && row_off < dims[1]) {
              float input0 = ::sycl::exp(static_cast<float>(input_data[idx0]) -
                                         input_max0);
              output_data[idx0] =
                  static_cast<::sycl::half>(input0 / common_sum0);
            }
          }
        });
  });
}

static void accurate_softmax_forward_fp16_channel_nchw(
    ::sycl::queue *sycl_queue, ::sycl::buffer<::sycl::half> *input_buffer,
    ::sycl::buffer<::sycl::half> *output_buffer, void *alpha, void *beta,
    int group_size, int *adims, int thread_size) {
  int dims[3] = {0};
  dims[0] = adims[0];
  dims[1] = adims[1];
  dims[2] = adims[2];
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class accurate_softmax_col_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
          int n_num = (group_id * group_size) / (thread_size / dims[0]);
          int per_n_group_id = group_id % (thread_size / group_size / dims[0]);
          size_t col_off = per_n_group_id * group_size + local_id;

          float input_max = MIN_LIMIT;
          float common_sum0 = 0.0f;
          if (col_off < dims[2]) {
            // #pragma unroll
            for (int row_idx = 0; row_idx < dims[1]; row_idx++) {
              int row_off = row_idx * dims[2];
              int idx0 = n_num * dims[1] * dims[2] + row_off + col_off;
              input_max = static_cast<float>(input_data[idx0]) > input_max
                              ? static_cast<float>(input_data[idx0])
                              : input_max;
            }
            // #pragma unroll
            for (int row_idx = 0; row_idx < dims[1]; row_idx++) {
              int row_off = row_idx * dims[2];
              float input0 = 0.0f;
              int idx0 = n_num * dims[1] * dims[2] + row_off + col_off;
              input0 =
                  ::sycl::exp(static_cast<float>(input_data[idx0]) - input_max);
              common_sum0 += input0;
            }
            // #pragma unroll
            for (int row_idx = 0; row_idx < dims[1]; row_idx++) {
              int row_off = row_idx * dims[2];
              int idx0 = n_num * dims[1] * dims[2] + row_off + col_off;
              float input0 =
                  ::sycl::exp(static_cast<float>(input_data[idx0]) - input_max);
              output_data[idx0] =
                  static_cast<::sycl::half>(input0 / common_sum0);
            }
          }
        });
  });
}

static void accurate_softmax_forward_fp16_channel_nhwc_c_less(
    ::sycl::queue *sycl_queue, ::sycl::buffer<::sycl::half> *input_buffer,
    ::sycl::buffer<::sycl::half> *output_buffer, void *alpha, void *beta,
    int group_size, int group_num, int row_num, int *adims, int thread_size,
    int group_loop_times, int col_dims_pad) {
  int dims[3] = {0};
  dims[0] = adims[0];
  dims[1] = adims[1];
  dims[2] = adims[2];
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size * 2)),
                                            cgh);
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class accurate_softmax_row_mini_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
                                                      // #pragma unroll
          for (int row_loop = 0; row_loop < group_loop_times; row_loop++) {
            int local_row = local_id / col_dims_pad;
            int col_off = local_id & (col_dims_pad - 1);
            int row_off = row_loop * group_num * row_num * 2 +
                          group_id * row_num * 2 + local_row;
            int idx0 = row_off * dims[2] + col_off;
            int idx1 = idx0 + row_num * dims[2];

            float input_max0 = row_off < dims[1] && col_off < dims[2]
                                   ? static_cast<float>(input_data[idx0])
                                   : MIN_LIMIT;
            float input_max1 =
                (row_off + row_num) < dims[1] && col_off < dims[2]
                    ? static_cast<float>(input_data[idx1])
                    : MIN_LIMIT;

            local_mem[local_id] = input_max0;
            local_mem[local_id + group_size] = input_max1;
            item.barrier();

            int local_id_base = (local_id / (col_dims_pad / 2)) * col_dims_pad +
                                (col_off & (col_dims_pad / 2 - 1));
            // #pragma unroll
            for (int i = col_dims_pad; i > 1; i /= 2) {
              local_mem[local_id_base] =
                  local_mem[local_id_base + i / 2] > local_mem[local_id_base]
                      ? local_mem[local_id_base + i / 2]
                      : local_mem[local_id_base];
              item.barrier();
            }

            input_max0 = local_mem[local_row * col_dims_pad];
            input_max1 = local_mem[local_row * col_dims_pad + group_size];
            item.barrier();

            float input0 =
                row_off < dims[1] && col_off < dims[2]
                    ? ::sycl::exp(static_cast<float>(input_data[idx0]) -
                                  input_max0)
                    : 0.0f;
            float input1 =
                row_off + row_num < dims[1] && col_off < dims[2]
                    ? ::sycl::exp(static_cast<float>(input_data[idx1]) -
                                  input_max1)
                    : 0.0f;

            local_mem[local_id] = input0;
            local_mem[local_id + group_size] = input1;
            item.barrier();
            // #pragma unroll
            for (int i = col_dims_pad; i > 1; i /= 2) {
              local_mem[local_id_base] += local_mem[local_id_base + i / 2];
              item.barrier();
            }

            float common_sum0 = local_mem[local_row * col_dims_pad];
            float common_sum1 =
                local_mem[local_row * col_dims_pad + group_size];

            if (row_off + row_num < dims[1] && col_off < dims[2]) {
              output_data[idx0] =
                  static_cast<::sycl::half>(input0 / common_sum0);
              output_data[idx1] =
                  static_cast<::sycl::half>(input1 / common_sum1);
            } else if (row_off < dims[1] && col_off < dims[2]) {
              output_data[idx0] =
                  static_cast<::sycl::half>(input0 / common_sum0);
            }
          }
        });
  });
}

static void accurate_softmax_forward_fp16_channel_nhwc_c_large(
    ::sycl::queue *sycl_queue, ::sycl::buffer<::sycl::half> *input_buffer,
    ::sycl::buffer<::sycl::half> *output_buffer, void *alpha, void *beta,
    int group_size, int *adims, int thread_size, int group_loop_times) {
  int dims[3] = {0};
  dims[0] = adims[0];
  dims[1] = adims[1];
  dims[2] = adims[2];
  int data_size = dims[0] * dims[1] * dims[2];
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size * 2)),
                                            cgh);
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class accurate_softmax_channal_row_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id

          int nhw_off = group_id;
          int c_off = local_id;
          int c_size = dims[2];
          int real_thread_size = thread_size / group_size * c_size;

          // #pragma unroll
          for (int thread_loop = 0; thread_loop < group_loop_times;
               thread_loop++) {
            int base_idx =
                (thread_loop * real_thread_size + nhw_off * c_size) * 2 + c_off;
            int thread_idx = base_idx;
            int thread_idx1 = base_idx + c_size;
            bool data_ok_flag = thread_idx < data_size && c_off < c_size;
            bool data_ok_flag1 = thread_idx1 < data_size && c_off < c_size;

            float input_max0 = MIN_LIMIT;
            float input_max1 = MIN_LIMIT;
            // local_mem[local_id] = 0.0f;
            float input_tmp_max =
                data_ok_flag ? static_cast<float>(input_data[thread_idx])
                             : 0.0f;
            float input_tmp_max1 =
                data_ok_flag1 ? static_cast<float>(input_data[thread_idx1])
                              : 0.0f;

            input_max0 = input_tmp_max > input_max0 ? input_tmp_max : 0.0f;
            input_max1 = input_tmp_max1 > input_max1 ? input_tmp_max1 : 0.0f;

            local_mem[local_id * 2] = input_max0;
            local_mem[local_id * 2 + 1] = input_max1;
            item.barrier();

            // #pragma unroll
            for (int i = group_size; i > 32; i >>= 1) {
              if (local_id < i) {
                local_mem[local_id] =
                    local_mem[local_id + i] > local_mem[local_id]
                        ? local_mem[local_id + i]
                        : local_mem[local_id];
              }
              item.barrier();
            }

            if (local_id < 32) {
              local_mem[local_id] =
                  local_mem[local_id + 32] > local_mem[local_id]
                      ? local_mem[local_id + 32]
                      : local_mem[local_id];
              local_mem[local_id] =
                  local_mem[local_id + 16] > local_mem[local_id]
                      ? local_mem[local_id + 16]
                      : local_mem[local_id];
              local_mem[local_id] =
                  local_mem[local_id + 8] > local_mem[local_id]
                      ? local_mem[local_id + 8]
                      : local_mem[local_id];
              local_mem[local_id] =
                  local_mem[local_id + 4] > local_mem[local_id]
                      ? local_mem[local_id + 4]
                      : local_mem[local_id];
              local_mem[local_id] =
                  local_mem[local_id + 2] > local_mem[local_id]
                      ? local_mem[local_id + 2]
                      : local_mem[local_id];
            }
            item.barrier();

            input_max0 = local_mem[0];
            input_max1 = local_mem[1];
            item.barrier();

            float input_tmp =
                data_ok_flag ? ::sycl::exp(input_data[thread_idx] - input_max0)
                             : 0.0f;
            float input_tmp1 =
                data_ok_flag1
                    ? ::sycl::exp(input_data[thread_idx1] - input_max1)
                    : 0.0f;

            local_mem[local_id * 2] = input_tmp;
            local_mem[local_id * 2 + 1] = input_tmp1;
            item.barrier();

            // #pragma unroll
            for (int i = group_size; i > 32; i >>= 1) {
              if (local_id < i) {
                local_mem[local_id] += local_mem[local_id + i];
              }
              item.barrier();
            }

            for (int i = 32; i > 1; i /= 2) {
              if (local_id < i)
                local_mem[local_id] += local_mem[local_id + i];
              item.barrier();
            }

            float sum_common = local_mem[0];
            float sum_common1 = local_mem[1];
            item.barrier();

            if (data_ok_flag) {
              output_data[thread_idx] = input_tmp / sum_common;
            }
            if (data_ok_flag1) {
              output_data[thread_idx1] = input_tmp1 / sum_common1;
            }
          }
        });
  });
}

//---------------------- sycl_softmax_buffer-------------------------------
void accurate_softmax_forward_fp16(::sycl::queue *sycl_queue,
                                   xhcl::SoftmaxMode_t mode,
                                   xhcl::format_tag format,
                                   ::sycl::buffer<::sycl::half> *input_buffer,
                                   ::sycl::buffer<::sycl::half> *output_buffer,
                                   xhcl::ops::softmax_params *softmax_params,
                                   void *alpha, void *beta) {
  int dims[3] = {0};
  dims[0] = softmax_params->adims[0];
  dims[1] = softmax_params->adims[1];
  dims[2] = softmax_params->adims[2];

  int group_limit = softmax_params->group_limit;
  int group_size = softmax_params->group_size;
  int thread_size = softmax_params->thread_size;
  int row_loop_times = softmax_params->row_loop_times;
  int group_loop_times = softmax_params->group_loop_times;
  int group_num = softmax_params->group_num;
  int col_dims_pad = softmax_params->col_dims_pad;
  int row_num = softmax_params->row_num;
  float *tmp_device = reinterpret_cast<float *>(*softmax_params->tmp_device);

  if (mode == xhcl::SoftmaxMode_t::instance &&
      dims[2] >= 256 * 256) {  //   INSTANCE(C * H * W >= 256 * 256)
    accurate_softmax_forward_fp16_instance_c_large(
        sycl_queue, input_buffer, output_buffer, alpha, beta, group_limit,
        group_size, &dims[0], thread_size, row_loop_times, group_loop_times,
        group_num, tmp_device);
  } else if (mode == xhcl::SoftmaxMode_t::instance &&
             dims[2] < 256 * 256) {  //   INSTANCE(C * H * W < 256 * 256)
    accurate_softmax_forward_fp16_instance_c_less(
        sycl_queue, input_buffer, output_buffer, alpha, beta, group_size,
        &dims[0], thread_size, row_loop_times);
  } else if (mode == xhcl::SoftmaxMode_t::channel &&
             format == xhcl::format_tag::NCHW) {  // NCHW CHANNNEL
    accurate_softmax_forward_fp16_channel_nchw(
        sycl_queue, input_buffer, output_buffer, &alpha, &beta, group_size,
        &dims[0], thread_size);
  } else if (mode == xhcl::SoftmaxMode_t::channel &&
             format == xhcl::format_tag::NHWC &&
             dims[2] <= 64) {  // NHWC CHANNEL(col <= 64)
    accurate_softmax_forward_fp16_channel_nhwc_c_less(
        sycl_queue, input_buffer, output_buffer, &alpha, &beta, group_size,
        group_num, row_num, &dims[0], thread_size, group_loop_times,
        col_dims_pad);
  } else {  // NHWC CHANNEL(col > 64)}
    accurate_softmax_forward_fp16_channel_nhwc_c_large(
        sycl_queue, input_buffer, output_buffer, &alpha, &beta, group_size,
        &dims[0], thread_size, group_loop_times);
  }
}

}  // namespace softmax_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ACCURACY_SOFTMAX_FP16_IMPL_CPP__
