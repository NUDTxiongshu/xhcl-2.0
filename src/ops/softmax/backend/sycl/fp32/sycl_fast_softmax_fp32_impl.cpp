#ifndef __SYCL_FAST_SOFTMAX_FP16_IMPL_CPP__
#define __SYCL_FAST_SOFTMAX_FP16_IMPL_CPP__

#include "sycl_softmax_impl.hpp"

namespace xhcl {
namespace ops {
namespace softmax_base {

static void fast_softmax_forward_fp32_instance_c_large(
    ::sycl::queue *sycl_queue, ::sycl::buffer<float> *input_buffer,
    ::sycl::buffer<float> *output_buffer, void *alpha, void *beta,
    int group_limit, int group_size, int *adims, int thread_size,
    int row_loop_times, int group_loop_times, int group_num, int row_num,
    float *tmp_device) {
  int dims[3] = {0};
  dims[0] = adims[0];
  dims[1] = adims[1];
  dims[2] = adims[2];
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read>(cgh);
    cgh.parallel_for<class softmax_instance_row_00_fp32>(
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
              float input = (row_off < dims[1] && col_off < dims[2])
                                ? ::sycl::exp(input_data[idx])
                                : 0.0f;
              local_mem[local_id] += input;
            }
            item.barrier();

            if (local_id < 128) {
              local_mem[local_id] += local_mem[local_id + 128];
            }
            item.barrier();
            if (local_id < 64) {
              local_mem[local_id] += local_mem[local_id + 64];
            }
          item.barrier();
#ifdef NVIDIA_PLATFORM
            if (local_id < 32) {
              local_mem[local_id] += local_mem[local_id + 32];
              local_mem[local_id] += local_mem[local_id + 16];
              local_mem[local_id] += local_mem[local_id + 8];
              local_mem[local_id] += local_mem[local_id + 4];
              local_mem[local_id] += local_mem[local_id + 2];
              local_mem[local_id] += local_mem[local_id + 1];
            }
#else
            if (local_id < 32) {
              local_mem[local_id] += local_mem[local_id + 32];
            }
            if (local_id < 16) {
              local_mem[local_id] += local_mem[local_id + 16];
            }
            if (local_id < 8) {
              local_mem[local_id] += local_mem[local_id + 8];
            }
            if (local_id < 4) {
              local_mem[local_id] += local_mem[local_id + 4];
            }
            if (local_id < 2) {
              local_mem[local_id] += local_mem[local_id + 2];
            }
            if (local_id < 1) {
              local_mem[local_id] += local_mem[local_id + 1];
            }
#endif
            item.barrier();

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
    cgh.parallel_for<class softmax_instance_row_01_fp32>(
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
                float input = ::sycl::exp(input_data[idx]);
                output_data[idx] = input / tmp_device[row_off];
              }
            }
          }
        });
  });
}

static void fast_softmax_forward_fp32_instance_c_less(
    ::sycl::queue *sycl_queue, ::sycl::buffer<float> *input_buffer,
    ::sycl::buffer<float> *output_buffer, void *alpha, void *beta,
    int group_limit, int group_size, int *adims, int thread_size,
    int row_loop_times) {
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
    cgh.parallel_for<class softmax_instance_row_1_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
          const int row_off = group_id;

          local_mem[local_id] = 0.0f;
// #pragma unroll
          for (int loop0 = 0; loop0 < row_loop_times; loop0++) {
            int col_off = loop0 * group_size + local_id;
            int idx0 = row_off * dims[2] + col_off;
            float input0 = (col_off < dims[2] && row_off < dims[1])
                               ? ::sycl::exp(input_data[idx0])
                               : 0.0f;
            local_mem[local_id] += input0;
          }
          item.barrier();

          for (int i = 128; i > 0; i /= 2) {

            if (local_id < i) {
              local_mem[local_id] += local_mem[local_id + i];
            }
                     
            item.barrier();
          }

          float common_sum0 = local_mem[0];
// #pragma unroll
          for (int loop1 = 0; loop1 < row_loop_times; loop1++) {
            int col_off = loop1 * group_size + local_id;
            int idx0 = row_off * dims[2] + col_off;
            if (col_off < dims[2] && row_off < dims[1]) {
              float input0 = ::sycl::exp(input_data[idx0]);
              output_data[idx0] = input0 / common_sum0;
            }
          }
        });
  });
}

static void fast_softmax_forward_fp32_channel_nchw(
    ::sycl::queue *sycl_queue, ::sycl::buffer<float> *input_buffer,
    ::sycl::buffer<float> *output_buffer, void *alpha, void *beta,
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
    cgh.parallel_for<class softmax_col_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
          int n_num = (group_id * group_size) / (thread_size / dims[0]);
          int per_n_group_id = group_id % (thread_size / group_size / dims[0]);
          int col_off = per_n_group_id * group_size + local_id;
          float common_sum0 = 0.0f;
          if (col_off < dims[2]) {
// #pragma unroll
            for (int row_idx = 0; row_idx < dims[1];
                 row_idx++) {  // SUM of exp(input)
              int row_off = row_idx * dims[2];
              int idx = n_num * dims[1] * dims[2] + row_off + col_off;
              float input0 = ::sycl::exp(input_data[idx]);
              common_sum0 += input0;
            }
// #pragma unroll
            for (int row_idx = 0; row_idx < dims[1];
                 row_idx++) {  // output = exp(input) / SUM
              int row_off = row_idx * dims[2];
              int idx = n_num * dims[1] * dims[2] + row_off + col_off;
              float input0 = ::sycl::exp(input_data[idx]);
              output_data[idx] = input0 / common_sum0;
            }
          }
        });
  });
}

static void fast_softmax_forward_fp32_channel_nhwc_c_less(
    ::sycl::queue *sycl_queue, ::sycl::buffer<float> *input_buffer,
    ::sycl::buffer<float> *output_buffer, void *alpha, void *beta,
    int group_size, int *adims, int thread_size, int group_loop_times) {
  int dims[3] = {0};
  dims[0] = adims[0];  // 1
  dims[1] = adims[1];  // NHW
  dims[2] = adims[2];  // C

  const int ROW = dims[1] >= 128 ? group_size : 1;

  int data_size = dims[0] * dims[1] * dims[2];
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem(
        (::sycl::range<1>(dims[2] * group_size)), cgh);
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class softmax_row_mini_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          float accum = 0.0f;
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
          int c_size = dims[2];
          int idx_input = group_id * c_size * ROW + local_id;
          int idx_output = idx_input;
          int idx_smem = local_id;

// #pragma unroll
          for (int i = 0; i < group_loop_times - 1; i++) {
            local_mem[idx_smem] = ::sycl::exp(input_data[idx_input]);
            idx_smem += group_size;
            idx_input += group_size;
          }

          bool IS_VALID =
              local_id + (group_loop_times - 1) * group_size < c_size * ROW &&
              idx_input < data_size;
          local_mem[idx_smem] =
              IS_VALID ? ::sycl::exp(input_data[idx_input]) : 0.0f;
          item.barrier();

          if (c_size % 4 == 0) {
// #pragma unroll
            for (int i = 0; i < c_size; i++) {
              int idx = local_id * c_size + ((local_id % c_size) + i) % c_size;
              accum += local_mem[idx];
            }
          } else {
// #pragma unroll
            for (int i = 0; i < c_size; i++) {
              int idx = local_id * c_size + i;
              accum += local_mem[idx];
            }
          }

          accum = accum == 0.0f ? 1 : accum;

// #pragma unroll
          for (int i = 0; i < c_size; i++) {
            int idx = local_id * c_size + i;
            local_mem[idx] /= accum;
          }

          item.barrier();

          idx_smem = local_id;
// #pragma unroll
          for (int i = 0; i < group_loop_times - 1; i++) {
            output_data[idx_output] = local_mem[idx_smem];
            idx_smem += group_size;
            idx_output += group_size;
          }

          if (IS_VALID) {
            output_data[idx_output] = local_mem[idx_smem];
          }
        });
  });
}

static void fast_softmax_forward_fp32_channel_nhwc_c_large(
    ::sycl::queue *sycl_queue, ::sycl::buffer<float> *input_buffer,
    ::sycl::buffer<float> *output_buffer, void *alpha, void *beta,
    int group_size, int *adims, int thread_size, int group_loop_times) {
  int dims[3] = {0};
  dims[0] = adims[0];  // 1
  dims[1] = adims[1];  // NHW
  dims[2] = adims[2];  // C

  int data_size = dims[0] * dims[1] * dims[2];
  bool LAST = (dims[2] & (dims[2] - 1)) != 0;
  int warp = dims[2] >= 2048 ? 64 : 32;

  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class softmax_channel_row_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          float reg[16];
          float accum = 0.0f;
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
          int nhw_off = group_id;
          int c_off = local_id;
          int c_size = dims[2];
          int idx_input = group_id * c_size + local_id;
          int idx_output = idx_input;

// #pragma unroll
          for (int i = 0; i < group_loop_times - LAST; i++) {
            reg[i] = ::sycl::exp(input_data[idx_input]);
            accum += reg[i];
            idx_input += group_size;
          }

          bool IS_VALID = false;
          if (LAST) {
            IS_VALID = local_id + (group_loop_times - 1) * group_size < c_size;
            reg[group_loop_times - 1] =
                IS_VALID ? ::sycl::exp(input_data[idx_input]) : 0.0f;
            accum += reg[group_loop_times - 1];
          }

          local_mem[local_id] = accum;
          item.barrier();

          if (group_size > warp) {
// #pragma unroll
            for (int i = group_size / 2; i > warp / 2; i /= 2) {
              float value =
                  local_id + i < group_size ? local_mem[local_id + i] : 0.0f;
              local_mem[local_id] += value;
              item.barrier();
            }
          }

          if (local_id < warp / 2) {
            if (warp > 32) local_mem[local_id] += local_mem[local_id + 32];
          }
          item.barrier();
          if (local_id < 16) {
            local_mem[local_id] += local_mem[local_id + 16];
          }
          item.barrier();
          if (local_id < 8) {
            local_mem[local_id] += local_mem[local_id + 8];
          }
          item.barrier();
          if (local_id < 4) {
            local_mem[local_id] += local_mem[local_id + 4];
          }
          item.barrier();
          if (local_id < 2) {
            local_mem[local_id] += local_mem[local_id + 2];
          }
          item.barrier();
          if (local_id < 1) {
            local_mem[local_id] += local_mem[local_id + 1];
          }
          item.barrier();

          accum = local_mem[0];

// #pragma unroll
          for (int i = 0; i < group_loop_times - LAST; i++) {
            output_data[idx_output] = reg[i] / accum;
            idx_output += group_size;
          }

          if (LAST && IS_VALID) {
            output_data[idx_output] = reg[group_loop_times - 1] / accum;
          }
        });
  });
}

//---------------------- sycl_softmax_buffer-------------------------------
void fast_softmax_forward_fp32(::sycl::queue *sycl_queue,
                               xhcl::SoftmaxMode_t mode,
                               xhcl::format_tag format,
                               ::sycl::buffer<float> *input_buffer,
                               ::sycl::buffer<float> *output_buffer,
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

  DEBUG("sycl fast softmax fp32 impl use tensor!\n");
  if (mode == xhcl::SoftmaxMode_t::instance &&
      dims[2] >= 256 * 256) {  //   INSTANCE(C * H * W >= 256 * 256)
      fast_softmax_forward_fp32_instance_c_large(
          sycl_queue, input_buffer, output_buffer, alpha, beta, group_limit,
          group_size, &dims[0], thread_size, row_loop_times, group_loop_times,
          group_num, row_num, tmp_device);
  } else if (mode == xhcl::SoftmaxMode_t::instance &&
             dims[2] < 256 * 256) {  //   INSTANCE(C * H * W < 256 * 256)
    fast_softmax_forward_fp32_instance_c_less(
        sycl_queue, input_buffer, output_buffer, alpha, beta, group_limit,
        group_size, &dims[0], thread_size, row_loop_times);
  } else if (mode == xhcl::SoftmaxMode_t::channel &&
             format == xhcl::format_tag::NCHW) {  // NCHW CHANNNEL
    fast_softmax_forward_fp32_channel_nchw(sycl_queue, input_buffer,
                                           output_buffer, &alpha, &beta,
                                           group_size, &dims[0], thread_size);
  } else if (mode == xhcl::SoftmaxMode_t::channel &&
             format == xhcl::format_tag::NHWC &&
             dims[2] <= 64) {  // NHWC CHANNEL(C <= 64)
    fast_softmax_forward_fp32_channel_nhwc_c_less(
        sycl_queue, input_buffer, output_buffer, &alpha, &beta, group_size,
        &dims[0], thread_size, group_loop_times);
  } else {
    fast_softmax_forward_fp32_channel_nhwc_c_large(
        sycl_queue, input_buffer, output_buffer, &alpha, &beta, group_size,
        &dims[0], thread_size, group_loop_times);
  }
}

}  // namespace softmax_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_FAST_SOFTMAX_FP16_IMPL_CPP__
