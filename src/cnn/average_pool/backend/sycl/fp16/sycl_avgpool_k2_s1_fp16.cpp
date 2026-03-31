#ifndef __SYCL_AVGPOOL_S1_K2_fp16_CPP__
#define __SYCL_AVGPOOL_S1_K2_fp16_CPP__

#include "sycl_average_pool_impl.hpp"
#define GROUP_SIZE 256
#define GROUP_SIZE_LESS 128
#define GROUP_SIZE_LESS2 64
#define SM_H_CALC_TIMES_k2_s1 8
#define EXTRA_SM_MAX 8

namespace xhcl {
namespace cnn {
namespace cnn_base {

void average_pool2d_k2_s1_fp16_Cless64(
    xhcl::handle &handle, ::sycl::buffer<::sycl::half> *input,
    ::sycl::buffer<::sycl::half> *output, xhcl::dims kernel_size,
    xhcl::dims stride, xhcl::dims idims, xhcl::dims padding) {
  const int NC = idims[0] * idims[1];
  const int C = idims[1];
  const int H = idims[2];
  const int W = idims[3];
  const int kernel_x_ = kernel_size[3];
  const int kernel_y_ = kernel_size[2];
  const int padding_x_ = padding[3];
  const int padding_y_ = padding[2];
  const int stride_y_ = stride[2];
  const int stride_x_ = stride[3];
  const ::sycl::half zero = static_cast<::sycl::half>(0.0f);
  if (H < kernel_y_ || W < kernel_x_) {
    return;
  }

  int extra_sm = kernel_y_ - 1;
  // int extra_sm = 1;
  // const int extra_sm_max = EXTRA_SM_MAX;
  // int sm_h_load_size = SM_H_CALC_TIMES + extra_sm;

  const int o_size_y = (H + 2 * padding[2] - kernel_y_) / stride[2] + 1;
  const int o_size_x = (W + 2 * padding[3] - kernel_x_) / stride[3] + 1;
  const int o_size = o_size_y * o_size_x;
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  int H_stride_times = 3 * stride_y_ + 1;
  int H_iterate_tms = (H + H_stride_times - 1) / H_stride_times;
  auto dimBlock = ::sycl::range<1>(256);
  auto dimGrid = ::sycl::range<1>(NC * H_iterate_tms * 256);
  queue->submit([&](::sycl::handler &cgh) {
    // ::sycl::stream out(1024, 256, cgh);
    auto input_acc =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_acc =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    // shared_mem max size = 99KB,An exception occurs when kernel_y>10
    ::sycl::local_accessor<::sycl::half, 2> smem(
        ::sycl::range<2>(2, (H_stride_times + extra_sm) * (272)), cgh);
    // Define kernel
    cgh.parallel_for<class avg_pool2d_kernel_k2_s1_smallC_fp16>(
        ::sycl::nd_range<1>(dimGrid, dimBlock), [=](::sycl::nd_item<1> item) {
          // Single thread for each output element
          const int group_id = item.get_group(0);
          const int local_id = item.get_local_id(0);
          // load global to sharedmem
          int padding_x = 0, padding_y = 0;
          // padding_x = padding_x_, padding_y = padding_y_;
          const int W_loop_times = (W + 256 - 1) / 256;
          const int H_loop_times =
              (H + (SM_H_CALC_TIMES_k2_s1 - 1)) / SM_H_CALC_TIMES_k2_s1;
          const int blk_offset = (group_id / H_iterate_tms) * H * W;
          const int blk_out_offset = (group_id / H_iterate_tms) * o_size;
          const int sm_h_load_size = H_stride_times + extra_sm;
          // float load_glb_data = 0.0f;
          int i = 0;
          int block_row_base = (group_id % H_iterate_tms) * (stride_y_ * 4);
          int o_block_row_base = block_row_base / stride_y_;
      // int row_offset, col_offset = 0;
// #pragma unroll
          for (i = 0; i < sm_h_load_size; i++) {
            int row_first = block_row_base + i - padding_y;
            int col_first = local_id - padding_x;

            smem[0][i * 272 + local_id] =
                (row_first < 0 || row_first >= H || col_first < 0 ||
                 col_first >= W)
                    ? zero
                    : (input_acc[blk_offset + row_first * W + col_first]);
          }

          if (W > GROUP_SIZE_LESS2 && local_id < (2 - 1)) {
// #pragma unroll
            for (i = 0; i < sm_h_load_size; i++) {
              int row_first = block_row_base + i - padding_y;
              int col_first = local_id - padding_x + GROUP_SIZE_LESS2;
              smem[0][i * 272 + local_id + GROUP_SIZE_LESS2] =
                  (row_first < 0 || row_first >= H || col_first < 0 ||
                   col_first >= W)
                      ? zero
                      : (input_acc[blk_offset + row_first * W + col_first]);
            }
          }
          item.barrier();
          int H_loop = 0, W_loop = 1;
          float calc_result = 0.0f;
      ///////////////////////////////////////
// #pragma unroll
          for (; W_loop < W_loop_times; ++W_loop) {
            int total_loop = W_loop;
            // load global double buffer
            int col_offset = W_loop * 256 + local_id - padding_x;

            if (W_loop == (W_loop_times - 1)) {
// #pragma unroll
              for (i = 0; i < sm_h_load_size; i++) {
                int row_offset = block_row_base + i - padding_y;
                smem[(total_loop) % 2][i * 272 + local_id] =
                    (row_offset < H && col_offset < W)
                        ? (input_acc[blk_offset + row_offset * W + col_offset])
                        : zero;
              }
            } else {
// #pragma unroll
              for (i = 0; i < sm_h_load_size; i++) {
                int row_offset = block_row_base + i - padding_y;
                smem[(total_loop) % 2][i * 272 + local_id] =
                    (row_offset < H && col_offset < W)
                        ? (input_acc[blk_offset + row_offset * W + col_offset])
                        : zero;
              }
              if (local_id < (2 - 1)) {
// #pragma unroll
                for (i = 0; i < sm_h_load_size; i++) {
                  int row_offset = block_row_base + i - padding_x;
                  smem[(total_loop) % 2][i * 272 + local_id + 256] =
                      (row_offset < H && col_offset + 256 < W)
                          ? (input_acc[blk_offset + row_offset * W +
                                       col_offset + 256])
                          : zero;
                }
              }
            }
            item.barrier();
            // calc & store
            int o_row_offset_base = o_block_row_base;
            int o_col_offset_base = ((total_loop - 1) * 256 + 1 - 1) / 1;
            int before_tile_extra_col = (o_col_offset_base * 1) % 256;
            // int before_tile_extra_row =
            //     (o_row_offset_base * 1) % SM_H_CALC_TIMES_k2_s1;
            if ((total_loop - 1) != (W_loop_times - 1)) {
// #pragma unroll
              for (int SM_H_loop = 0; SM_H_loop < H_stride_times;
                   ++SM_H_loop) {  // SM_H_LOOP should = stride_y
                calc_result = 0.0f;
                int o_row_offset = o_row_offset_base + SM_H_loop;
                int o_col_offset = o_col_offset_base + local_id;
// #pragma unroll
                for (i = 0; i < 2; ++i) {
// #pragma unroll
                  for (int j = 0; j < 2; ++j) {
                    calc_result += static_cast<float>(
                        smem[(total_loop - 1) % 2]
                            [SM_H_loop * 272 + before_tile_extra_col +
                             local_id * 1 + i * 272 + j]);
                  }
                }
                if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                  output_acc[blk_out_offset + o_row_offset * o_size_x +
                             o_col_offset] =
                      static_cast<::sycl::half>(calc_result / (2 * 2));
                }
              }
            } else {
              if (local_id < (256 - before_tile_extra_col) / 1) {
// #pragma unroll
                for (int SM_H_loop = 0; SM_H_loop < H_stride_times;
                     ++SM_H_loop) {
                  calc_result = 0.0f;
                  int o_row_offset = o_row_offset_base + SM_H_loop;
                  int o_col_offset = o_col_offset_base + local_id;
// #pragma unroll
                  for (i = 0; i < 2; ++i) {
// #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                      calc_result += static_cast<float>(
                          smem[(total_loop - 1) % 2]
                              [SM_H_loop * 272 + before_tile_extra_col +
                               local_id * 1 + i * 272 + j]);
                    }
                  }
                  if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                    output_acc[blk_out_offset + o_row_offset * o_size_x +
                               o_col_offset] =
                        static_cast<::sycl::half>(calc_result / (2 * 2));
                  }
                }
              }
            }
          }
          int o_row_offset_base_final = o_block_row_base;
          int o_col_offset_base_final = ((W_loop_times - 1) * 256 + 1 - 1) / 1;
          // int final_row_extra =
          //     (o_row_offset_base_final * 1) % SM_H_CALC_TIMES_k2_s1;
          int final_col_extra = (o_col_offset_base_final * 1) % 256;
// calc & store
// #pragma unroll
          for (int SM_H_loop = 0; SM_H_loop < H_stride_times; SM_H_loop++) {
            calc_result = 0.0f;
            int o_row_offset = (o_row_offset_base_final + SM_H_loop);
            int o_col_offset = o_col_offset_base_final + local_id;

            if (local_id < (256 - (2 - 1)) / 1 + 1) {
// #pragma unroll
              for (i = 0; i < 2; i++) {
// #pragma unroll
                for (int j = 0; j < 2; j++) {
                  calc_result += static_cast<float>(
                      smem[(H_loop_times * W_loop_times - 1) % 2]
                          [SM_H_loop * 272 + final_col_extra + local_id * 1 +
                           i * 272 + j]);
                }
              }
              if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                output_acc[blk_out_offset + o_row_offset * o_size_x +
                           o_col_offset] =
                    static_cast<::sycl::half>(calc_result / (2 * 2));
              }
            }
          }
        });
  });
}
void average_pool2d_k2_s1_fp16_Wless64(
    xhcl::handle &handle, ::sycl::buffer<::sycl::half> *input,
    ::sycl::buffer<::sycl::half> *output, xhcl::dims kernel_size,
    xhcl::dims stride, xhcl::dims idims, xhcl::dims padding) {
  const int NC = idims[0] * idims[1];
  const int C = idims[1];
  const int H = idims[2];
  const int W = idims[3];
  const int kernel_x_ = kernel_size[3];
  const int kernel_y_ = kernel_size[2];
  const int padding_x_ = padding[3];
  const int padding_y_ = padding[2];
  const int stride_y_ = stride[2];
  const int stride_x_ = stride[3];
  const ::sycl::half zero = static_cast<::sycl::half>(0.0f);
  if (H < kernel_y_ || W < kernel_x_) {
    return;
  }

  int extra_sm = kernel_y_ - 1;
  // int extra_sm = 1;
  // const int extra_sm_max = EXTRA_SM_MAX;
  // int sm_h_load_size = SM_H_CALC_TIMES + extra_sm;

  const int o_size_y = (H + 2 * padding[2] - kernel_y_) / stride[2] + 1;
  const int o_size_x = (W + 2 * padding[3] - kernel_x_) / stride[3] + 1;
  const int o_size = o_size_y * o_size_x;
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  auto dimBlock = ::sycl::range<1>(GROUP_SIZE_LESS2);
  auto dimGrid = ::sycl::range<1>(NC * GROUP_SIZE_LESS2);
  queue->submit([&](::sycl::handler &cgh) {
    // ::sycl::stream out(1024, 256, cgh);
    auto input_acc =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_acc =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    // shared_mem max size = 99KB,An exception occurs when kernel_y>10
    ::sycl::local_accessor<::sycl::half, 2> smem(
        ::sycl::range<2>(2, (SM_H_CALC_TIMES_k2_s1 + EXTRA_SM_MAX) * (144)),
        cgh);
    // Define kernel
    cgh.parallel_for<class avg_pool2d_kernel_k2_s1_less64_fp16>(
        ::sycl::nd_range<1>(dimGrid, dimBlock), [=](::sycl::nd_item<1> item) {
          // Single thread for each output element
          const int group_id = item.get_group(0);
          const int local_id = item.get_local_id(0);
          // load global to sharedmem
          int extra_sm_ = 0;
          int padding_x = 0, padding_y = 0;
          // padding_x = padding_x_, padding_y = padding_y_;
          const int W_loop_times =
              (W + GROUP_SIZE_LESS2 - 1) / GROUP_SIZE_LESS2;
          const int H_loop_times =
              (H + (SM_H_CALC_TIMES_k2_s1 - 1)) / SM_H_CALC_TIMES_k2_s1;
          // const int W_loop_times = 2;
          // const int H_loop_times = 64;
          // int ih, iw;
          // int l;
          // const int pool_size = pool_y * pool_x;
          extra_sm_ = extra_sm;
          const int blk_offset = group_id * H * W;
          const int blk_out_offset = group_id * o_size;
          const int sm_h_load_size = SM_H_CALC_TIMES_k2_s1 + EXTRA_SM_MAX;
          // float load_glb_data = 0.0f;
          int i = 0;
      // int row_offset, col_offset = 0;
// #pragma unroll
          for (i = 0; i < sm_h_load_size; i++) {
            int row_first = i - padding_y;
            int col_first = local_id - padding_x;

            smem[0][i * 144 + local_id] =
                (row_first < 0 || row_first >= H || col_first < 0 ||
                 col_first >= W)
                    ? zero
                    : (input_acc[blk_offset + i * W + local_id]);
          }

          if (W > GROUP_SIZE_LESS2 && local_id < (2 - 1)) {
// #pragma unroll
            for (i = 0; i < sm_h_load_size; i++) {
              int row_first = i - padding_y;
              int col_first = local_id - padding_x + GROUP_SIZE_LESS2;
              smem[0][i * 144 + local_id + GROUP_SIZE_LESS2] =
                  (row_first < 0 || row_first >= H || col_first < 0 ||
                   col_first >= W)
                      ? zero
                      : (input_acc[blk_offset + i * W + local_id +
                                   GROUP_SIZE_LESS2]);
            }
          }
          item.barrier();
          int H_loop = 0, W_loop = 1;
          float calc_result = 0.0f;
      ///////////////////////////////////////
// #pragma unroll
          for (H_loop = 0; H_loop < H_loop_times; ++H_loop) {
// #pragma unroll
            for (; W_loop < W_loop_times; ++W_loop) {
              int total_loop = H_loop * W_loop_times + W_loop;
              // load global double buffer
              int col_offset = W_loop * GROUP_SIZE_LESS2 + local_id - padding_x;

              if (W_loop == (W_loop_times - 1)) {
// #pragma unroll
                for (i = 0; i < sm_h_load_size; i++) {
                  int row_offset =
                      H_loop * SM_H_CALC_TIMES_k2_s1 + i - padding_y;
                  smem[(total_loop) % 2][i * 144 + local_id] =
                      (row_offset < H && col_offset < W)
                          ? (input_acc[blk_offset + row_offset * W +
                                       col_offset])
                          : zero;
                }
              } else {
// #pragma unroll
                for (i = 0; i < sm_h_load_size; i++) {
                  int row_offset =
                      H_loop * SM_H_CALC_TIMES_k2_s1 + i - padding_y;
                  smem[(total_loop) % 2][i * 144 + local_id] =
                      (row_offset < H && col_offset < W)
                          ? (input_acc[blk_offset + row_offset * W +
                                       col_offset])
                          : zero;
                }
                if (local_id < (2 - 1)) {
// #pragma unroll
                  for (i = 0; i < sm_h_load_size; i++) {
                    int row_offset =
                        H_loop * SM_H_CALC_TIMES_k2_s1 + i - padding_x;
                    smem[(total_loop) % 2][i * 144 + local_id +
                                           GROUP_SIZE_LESS2] =
                        (row_offset < H && col_offset + GROUP_SIZE_LESS2 < W)
                            ? (input_acc[blk_offset + row_offset * W +
                                         col_offset + GROUP_SIZE_LESS2])
                            : zero;
                  }
                }
              }
              item.barrier();
              // calc & store
              int o_row_offset_base =
                  ((((total_loop - 1) / W_loop_times) * SM_H_CALC_TIMES_k2_s1 +
                    1 - 1) /
                   1);
              int o_col_offset_base =
                  (((total_loop - 1) % W_loop_times) * GROUP_SIZE_LESS2 + 1 -
                   1) /
                  1;
              int before_tile_extra_col =
                  (o_col_offset_base * 1) % GROUP_SIZE_LESS2;
              int before_tile_extra_row =
                  (o_row_offset_base * 1) % SM_H_CALC_TIMES_k2_s1;
              if ((total_loop - 1) % W_loop_times != (W_loop_times - 1)) {
// #pragma unroll
                for (int SM_H_loop = before_tile_extra_row;
                     SM_H_loop < SM_H_CALC_TIMES_k2_s1; ++SM_H_loop) {
                  calc_result = 0.0f;
                  int o_row_offset = o_row_offset_base + SM_H_loop;
                  int o_col_offset = o_col_offset_base + local_id;
// #pragma unroll
                  for (i = 0; i < 2; ++i) {
// #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                      calc_result += static_cast<float>(
                          smem[(total_loop - 1) % 2]
                              [SM_H_loop * 144 + before_tile_extra_col +
                               local_id * 1 + i * 144 + j]);
                    }
                  }
                  if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                    output_acc[blk_out_offset + o_row_offset * o_size_x +
                               o_col_offset] =
                        static_cast<::sycl::half>(calc_result / (2 * 2));
                  }
                }
              } else {
                if (local_id < (GROUP_SIZE_LESS2 - before_tile_extra_col) / 1) {
// #pragma unroll
                  for (int SM_H_loop = before_tile_extra_row;
                       SM_H_loop < SM_H_CALC_TIMES_k2_s1; ++SM_H_loop) {
                    calc_result = 0.0f;
                    int o_row_offset = o_row_offset_base + SM_H_loop;
                    int o_col_offset = o_col_offset_base + local_id;
// #pragma unroll
                    for (i = 0; i < 2; ++i) {
// #pragma unroll
                      for (int j = 0; j < 2; ++j) {
                        calc_result += static_cast<float>(
                            smem[(total_loop - 1) % 2]
                                [SM_H_loop * 144 + before_tile_extra_col +
                                 local_id * 1 + i * 144 + j]);
                      }
                    }
                    if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                      output_acc[blk_out_offset + o_row_offset * o_size_x +
                                 o_col_offset] =
                          static_cast<::sycl::half>(calc_result / (2 * 2));
                    }
                  }
                }
              }
            }
            W_loop = 0;
          }
          int o_row_offset_base_final =
              ((H_loop_times - 1) * SM_H_CALC_TIMES_k2_s1 + 1 - 1) / 1;
          int o_col_offset_base_final =
              ((W_loop_times - 1) * GROUP_SIZE_LESS2 + 1 - 1) / 1;
          int final_row_extra =
              (o_row_offset_base_final * 1) % SM_H_CALC_TIMES_k2_s1;
          int final_col_extra = (o_col_offset_base_final * 1) % GROUP_SIZE;
// calc & store
// #pragma unroll
          for (int SM_H_loop = final_row_extra;
               SM_H_loop < SM_H_CALC_TIMES_k2_s1; SM_H_loop++) {
            calc_result = 0.0f;
            int o_row_offset = (o_row_offset_base_final + SM_H_loop);
            int o_col_offset = o_col_offset_base_final + local_id;

            if (local_id < (GROUP_SIZE_LESS2 - (2 - 1)) / 1 + 1) {
// #pragma unroll
              for (i = 0; i < 2; i++) {
// #pragma unroll
                for (int j = 0; j < 2; j++) {
                  calc_result += static_cast<float>(
                      smem[(H_loop_times * W_loop_times - 1) % 2]
                          [SM_H_loop * 144 + final_col_extra + local_id * 1 +
                           i * 144 + j]);
                }
              }
              if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                output_acc[blk_out_offset + o_row_offset * o_size_x +
                           o_col_offset] =
                    static_cast<::sycl::half>(calc_result / (2 * 2));
              }
            }
          }
        });
  });
}
void average_pool2d_k2_s1_fp16_Wless128(
    xhcl::handle &handle, ::sycl::buffer<::sycl::half> *input,
    ::sycl::buffer<::sycl::half> *output, xhcl::dims kernel_size,
    xhcl::dims stride, xhcl::dims idims, xhcl::dims padding) {
  const int NC = idims[0] * idims[1];
  const int C = idims[1];
  const int H = idims[2];
  const int W = idims[3];
  const int kernel_x_ = kernel_size[3];
  const int kernel_y_ = kernel_size[2];
  const int padding_x_ = padding[3];
  const int padding_y_ = padding[2];
  const int stride_y_ = stride[2];
  const int stride_x_ = stride[3];
  const ::sycl::half zero = static_cast<::sycl::half>(0.0f);
  if (H < kernel_y_ || W < kernel_x_) {
    return;
  }

  int extra_sm = kernel_y_ - 1;
  // int extra_sm = 1;
  // const int extra_sm_max = EXTRA_SM_MAX;
  // int sm_h_load_size = SM_H_CALC_TIMES + extra_sm;

  const int o_size_y = (H + 2 * padding[2] - kernel_y_) / stride[2] + 1;
  const int o_size_x = (W + 2 * padding[3] - kernel_x_) / stride[3] + 1;
  const int o_size = o_size_y * o_size_x;
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  auto dimBlock = ::sycl::range<1>(GROUP_SIZE_LESS);
  auto dimGrid = ::sycl::range<1>(NC * GROUP_SIZE_LESS);
  queue->submit([&](::sycl::handler &cgh) {
    // ::sycl::stream out(1024, 256, cgh);
    auto input_acc =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_acc =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    // shared_mem max size = 99KB,An exception occurs when kernel_y>10
    ::sycl::local_accessor<::sycl::half, 2> smem(
        ::sycl::range<2>(2, (SM_H_CALC_TIMES_k2_s1 + EXTRA_SM_MAX) * (144)),
        cgh);
    // Define kernel
    cgh.parallel_for<class avg_pool2d_kernel_k2_s1_less_fp16>(
        ::sycl::nd_range<1>(dimGrid, dimBlock), [=](::sycl::nd_item<1> item) {
          // Single thread for each output element
          const int group_id = item.get_group(0);
          const int local_id = item.get_local_id(0);
          // load global to sharedmem
          int extra_sm_ = 0;
          int padding_x = 0, padding_y = 0;
          // padding_x = padding_x_, padding_y = padding_y_;
          const int W_loop_times = (W + GROUP_SIZE_LESS - 1) / GROUP_SIZE_LESS;
          const int H_loop_times =
              (H + (SM_H_CALC_TIMES_k2_s1 - 1)) / SM_H_CALC_TIMES_k2_s1;
          // const int W_loop_times = 2;
          // const int H_loop_times = 64;
          // int ih, iw;
          // int l;
          // const int pool_size = pool_y * pool_x;
          extra_sm_ = extra_sm;
          const int blk_offset = group_id * H * W;
          const int blk_out_offset = group_id * o_size;
          const int sm_h_load_size = SM_H_CALC_TIMES_k2_s1 + EXTRA_SM_MAX;
          // float load_glb_data = 0.0f;
          int i = 0;
      // int row_offset, col_offset = 0;
// #pragma unroll
          for (i = 0; i < sm_h_load_size; i++) {
            int row_first = i - padding_y;
            int col_first = local_id - padding_x;

            smem[0][i * 144 + local_id] =
                (row_first < 0 || row_first >= H || col_first < 0 ||
                 col_first >= W)
                    ? zero
                    : (input_acc[blk_offset + i * W + local_id]);
          }

          if (W > GROUP_SIZE_LESS && local_id < (2 - 1)) {
// #pragma unroll
            for (i = 0; i < sm_h_load_size; i++) {
              int row_first = i - padding_y;
              int col_first = local_id - padding_x + GROUP_SIZE_LESS;
              smem[0][i * 144 + local_id + GROUP_SIZE_LESS] =
                  (row_first < 0 || row_first >= H || col_first < 0 ||
                   col_first >= W)
                      ? zero
                      : (input_acc[blk_offset + i * W + local_id +
                                   GROUP_SIZE_LESS]);
            }
          }
          item.barrier();
          int H_loop = 0, W_loop = 1;
          float calc_result = 0.0f;
      ///////////////////////////////////////
// #pragma unroll
          for (H_loop = 0; H_loop < H_loop_times; ++H_loop) {
// #pragma unroll
            for (; W_loop < W_loop_times; ++W_loop) {
              int total_loop = H_loop * W_loop_times + W_loop;
              // load global double buffer
              int col_offset = W_loop * GROUP_SIZE_LESS + local_id - padding_x;

              if (W_loop == (W_loop_times - 1)) {
// #pragma unroll
                for (i = 0; i < sm_h_load_size; i++) {
                  int row_offset =
                      H_loop * SM_H_CALC_TIMES_k2_s1 + i - padding_y;
                  smem[(total_loop) % 2][i * 144 + local_id] =
                      (row_offset < H && col_offset < W)
                          ? (input_acc[blk_offset + row_offset * W +
                                       col_offset])
                          : zero;
                }
              } else {
// #pragma unroll
                for (i = 0; i < sm_h_load_size; i++) {
                  int row_offset =
                      H_loop * SM_H_CALC_TIMES_k2_s1 + i - padding_y;
                  smem[(total_loop) % 2][i * 144 + local_id] =
                      (row_offset < H && col_offset < W)
                          ? (input_acc[blk_offset + row_offset * W +
                                       col_offset])
                          : zero;
                }
                if (local_id < (2 - 1)) {
// #pragma unroll
                  for (i = 0; i < sm_h_load_size; i++) {
                    int row_offset =
                        H_loop * SM_H_CALC_TIMES_k2_s1 + i - padding_x;
                    smem[(total_loop) % 2]
                        [i * 144 + local_id + GROUP_SIZE_LESS] =
                            (row_offset < H && col_offset + GROUP_SIZE_LESS < W)
                                ? (input_acc[blk_offset + row_offset * W +
                                             col_offset + GROUP_SIZE_LESS])
                                : zero;
                  }
                }
              }
              item.barrier();
              // calc & store
              int o_row_offset_base =
                  ((((total_loop - 1) / W_loop_times) * SM_H_CALC_TIMES_k2_s1 +
                    1 - 1) /
                   1);
              int o_col_offset_base =
                  (((total_loop - 1) % W_loop_times) * GROUP_SIZE_LESS + 1 -
                   1) /
                  1;
              int before_tile_extra_col =
                  (o_col_offset_base * 1) % GROUP_SIZE_LESS;
              int before_tile_extra_row =
                  (o_row_offset_base * 1) % SM_H_CALC_TIMES_k2_s1;
              if ((total_loop - 1) % W_loop_times != (W_loop_times - 1)) {
// #pragma unroll
                for (int SM_H_loop = before_tile_extra_row;
                     SM_H_loop < SM_H_CALC_TIMES_k2_s1; ++SM_H_loop) {
                  calc_result = 0.0f;
                  int o_row_offset = o_row_offset_base + SM_H_loop;
                  int o_col_offset = o_col_offset_base + local_id;
// #pragma unroll
                  for (i = 0; i < 2; ++i) {
// #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                      calc_result += static_cast<float>(
                          smem[(total_loop - 1) % 2]
                              [SM_H_loop * 144 + before_tile_extra_col +
                               local_id * 1 + i * 144 + j]);
                    }
                  }
                  if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                    output_acc[blk_out_offset + o_row_offset * o_size_x +
                               o_col_offset] =
                        static_cast<::sycl::half>(calc_result / (2 * 2));
                  }
                }
              } else {
                if (local_id < (GROUP_SIZE_LESS - before_tile_extra_col) / 1) {
// #pragma unroll
                  for (int SM_H_loop = before_tile_extra_row;
                       SM_H_loop < SM_H_CALC_TIMES_k2_s1; ++SM_H_loop) {
                    calc_result = 0.0f;
                    int o_row_offset = o_row_offset_base + SM_H_loop;
                    int o_col_offset = o_col_offset_base + local_id;
// #pragma unroll
                    for (i = 0; i < 2; ++i) {
// #pragma unroll
                      for (int j = 0; j < 2; ++j) {
                        calc_result += static_cast<float>(
                            smem[(total_loop - 1) % 2]
                                [SM_H_loop * 144 + before_tile_extra_col +
                                 local_id * 1 + i * 144 + j]);
                      }
                    }
                    if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                      output_acc[blk_out_offset + o_row_offset * o_size_x +
                                 o_col_offset] =
                          static_cast<::sycl::half>(calc_result / (2 * 2));
                    }
                  }
                }
              }
            }
            W_loop = 0;
          }
          int o_row_offset_base_final =
              ((H_loop_times - 1) * SM_H_CALC_TIMES_k2_s1 + 1 - 1) / 1;
          int o_col_offset_base_final =
              ((W_loop_times - 1) * GROUP_SIZE_LESS + 1 - 1) / 1;
          int final_row_extra =
              (o_row_offset_base_final * 1) % SM_H_CALC_TIMES_k2_s1;
          int final_col_extra = (o_col_offset_base_final * 1) % GROUP_SIZE;
// calc & store
// #pragma unroll
          for (int SM_H_loop = final_row_extra;
               SM_H_loop < SM_H_CALC_TIMES_k2_s1; SM_H_loop++) {
            calc_result = 0.0f;
            int o_row_offset = (o_row_offset_base_final + SM_H_loop);
            int o_col_offset = o_col_offset_base_final + local_id;

            if (local_id < (GROUP_SIZE_LESS - (2 - 1)) / 1 + 1) {
// #pragma unroll
              for (i = 0; i < 2; i++) {
// #pragma unroll
                for (int j = 0; j < 2; j++) {
                  calc_result += static_cast<float>(
                      smem[(H_loop_times * W_loop_times - 1) % 2]
                          [SM_H_loop * 144 + final_col_extra + local_id * 1 +
                           i * 144 + j]);
                }
              }
              if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                output_acc[blk_out_offset + o_row_offset * o_size_x +
                           o_col_offset] =
                    static_cast<::sycl::half>(calc_result / (2 * 2));
              }
            }
          }
        });
  });
}
void average_pool2d_k2_s1_fp16_other(xhcl::handle &handle,
                                     ::sycl::buffer<::sycl::half> *input,
                                     ::sycl::buffer<::sycl::half> *output,
                                     xhcl::dims kernel_size,
                                     xhcl::dims stride, xhcl::dims idims,
                                     xhcl::dims padding) {
  const int NC = idims[0] * idims[1];
  const int C = idims[1];
  const int H = idims[2];
  const int W = idims[3];
  const int kernel_x_ = kernel_size[3];
  const int kernel_y_ = kernel_size[2];
  const int padding_x_ = padding[3];
  const int padding_y_ = padding[2];
  const int stride_y_ = stride[2];
  const int stride_x_ = stride[3];
  const ::sycl::half zero = static_cast<::sycl::half>(0.0f);
  if (H < kernel_y_ || W < kernel_x_) {
    return;
  }

  int extra_sm = kernel_y_ - 1;
  // int extra_sm = 1;
  // const int extra_sm_max = EXTRA_SM_MAX;
  // int sm_h_load_size = SM_H_CALC_TIMES + extra_sm;

  const int o_size_y = (H + 2 * padding[2] - kernel_y_) / stride[2] + 1;
  const int o_size_x = (W + 2 * padding[3] - kernel_x_) / stride[3] + 1;
  const int o_size = o_size_y * o_size_x;
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  auto dimBlock = ::sycl::range<1>(GROUP_SIZE);
  auto dimGrid = ::sycl::range<1>(NC * GROUP_SIZE);
  queue->submit([&](::sycl::handler &cgh) {
    // ::sycl::stream out(1024, 256, cgh);
    auto input_acc =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_acc =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    // shared_mem max size = 99KB,An exception occurs when kernel_y>10
    ::sycl::local_accessor<::sycl::half, 2> smem(
        ::sycl::range<2>(2, (SM_H_CALC_TIMES_k2_s1 + EXTRA_SM_MAX) * 272), cgh);
    // Define kernel
    cgh.parallel_for<class avg_pool2d_kernel_k2_s1_other_fp16>(
        ::sycl::nd_range<1>(dimGrid, dimBlock), [=](::sycl::nd_item<1> item) {
          // Single thread for each output element
          const int group_id = item.get_group(0);
          const int local_id = item.get_local_id(0);
          // load global to sharedmem
          int extra_sm_ = 0;
          int padding_x = 0, padding_y = 0;
          // padding_x = padding_x_, padding_y = padding_y_;
          const int W_loop_times = (W + GROUP_SIZE - 1) / GROUP_SIZE;
          const int H_loop_times =
              (H + (SM_H_CALC_TIMES_k2_s1 - 1)) / SM_H_CALC_TIMES_k2_s1;
          // const int W_loop_times = 2;
          // const int H_loop_times = 64;
          // int ih, iw;
          // int l;
          // const int pool_size = pool_y * pool_x;
          extra_sm_ = extra_sm;
          const int blk_offset = group_id * H * W;
          const int blk_out_offset = group_id * o_size;
          const int sm_h_load_size = SM_H_CALC_TIMES_k2_s1 + EXTRA_SM_MAX;
          // float load_glb_data = 0.0f;
          int i = 0;
      // int row_offset, col_offset = 0;
// #pragma unroll
          for (i = 0; i < sm_h_load_size; i++) {
            int row_first = i - padding_y;
            int col_first = local_id - padding_x;

            smem[0][i * 272 + local_id] =
                (row_first < 0 || row_first >= H || col_first < 0 ||
                 col_first >= W)
                    ? zero
                    : (input_acc[blk_offset + i * W + local_id]);
          }

          if (W > GROUP_SIZE && local_id < (2 - 1)) {
// #pragma unroll
            for (i = 0; i < sm_h_load_size; i++) {
              int row_first = i - padding_y;
              int col_first = local_id - padding_x + 256;
              smem[0][i * 272 + local_id + GROUP_SIZE] =
                  (row_first < 0 || row_first >= H || col_first < 0 ||
                   col_first >= W)
                      ? zero
                      : (input_acc[blk_offset + i * W + local_id + GROUP_SIZE]);
            }
          }
          item.barrier();
          int H_loop = 0, W_loop = 1;
          float calc_result = 0.0f;
      ///////////////////////////////////////
// #pragma unroll
          for (H_loop = 0; H_loop < H_loop_times; ++H_loop) {
// #pragma unroll
            for (; W_loop < W_loop_times; ++W_loop) {
              int total_loop = H_loop * W_loop_times + W_loop;
              // load global double buffer
              int col_offset = W_loop * GROUP_SIZE + local_id - padding_x;

              if (W_loop == (W_loop_times - 1)) {
// #pragma unroll
                for (i = 0; i < sm_h_load_size; i++) {
                  int row_offset =
                      H_loop * SM_H_CALC_TIMES_k2_s1 + i - padding_y;
                  smem[(total_loop) % 2][i * 272 + local_id] =
                      (row_offset < H && col_offset < W)
                          ? (input_acc[blk_offset + row_offset * W +
                                       col_offset])
                          : zero;
                }
              } else {
// #pragma unroll
                for (i = 0; i < sm_h_load_size; i++) {
                  int row_offset =
                      H_loop * SM_H_CALC_TIMES_k2_s1 + i - padding_y;
                  smem[(total_loop) % 2][i * 272 + local_id] =
                      (row_offset < H && col_offset < W)
                          ? (input_acc[blk_offset + row_offset * W +
                                       col_offset])
                          : zero;
                }
                if (local_id < (2 - 1)) {
// #pragma unroll
                  for (i = 0; i < sm_h_load_size; i++) {
                    int row_offset =
                        H_loop * SM_H_CALC_TIMES_k2_s1 + i - padding_x;
                    smem[(total_loop) % 2][i * 272 + local_id + GROUP_SIZE] =
                        (row_offset < H && col_offset + GROUP_SIZE < W)
                            ? (input_acc[blk_offset + row_offset * W +
                                         col_offset + GROUP_SIZE])
                            : zero;
                  }
                }
              }
              item.barrier();
              // calc & store
              int o_row_offset_base =
                  ((((total_loop - 1) / W_loop_times) * SM_H_CALC_TIMES_k2_s1 +
                    1 - 1) /
                   1);
              int o_col_offset_base =
                  (((total_loop - 1) % W_loop_times) * GROUP_SIZE + 1 - 1) / 1;
              int before_tile_extra_col = (o_col_offset_base * 1) % GROUP_SIZE;
              int before_tile_extra_row =
                  (o_row_offset_base * 1) % SM_H_CALC_TIMES_k2_s1;
              if ((total_loop - 1) % W_loop_times != (W_loop_times - 1)) {
// #pragma unroll
                for (int SM_H_loop = before_tile_extra_row;
                     SM_H_loop < SM_H_CALC_TIMES_k2_s1; ++SM_H_loop) {
                  calc_result = 0.0f;
                  int o_row_offset = o_row_offset_base + SM_H_loop;
                  int o_col_offset = o_col_offset_base + local_id;
// #pragma unroll
                  for (i = 0; i < 2; ++i) {
// #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                      calc_result += static_cast<float>(
                          smem[(total_loop - 1) % 2]
                              [SM_H_loop * 272 + before_tile_extra_col +
                               local_id * 1 + i * 272 + j]);
                    }
                  }
                  if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                    output_acc[blk_out_offset + o_row_offset * o_size_x +
                               o_col_offset] =
                        static_cast<::sycl::half>(calc_result / (2 * 2));
                  }
                }
              } else {
                if (local_id < (GROUP_SIZE - before_tile_extra_col) / 1) {
// #pragma unroll
                  for (int SM_H_loop = before_tile_extra_row;
                       SM_H_loop < SM_H_CALC_TIMES_k2_s1; ++SM_H_loop) {
                    calc_result = 0.0f;
                    int o_row_offset = o_row_offset_base + SM_H_loop;
                    int o_col_offset = o_col_offset_base + local_id;
// #pragma unroll
                    for (i = 0; i < 2; ++i) {
// #pragma unroll
                      for (int j = 0; j < 2; ++j) {
                        calc_result += static_cast<float>(
                            smem[(total_loop - 1) % 2]
                                [SM_H_loop * 272 + before_tile_extra_col +
                                 local_id * 1 + i * 272 + j]);
                      }
                    }
                    if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                      output_acc[blk_out_offset + o_row_offset * o_size_x +
                                 o_col_offset] =
                          static_cast<::sycl::half>(calc_result / (2 * 2));
                    }
                  }
                }
              }
            }
            W_loop = 0;
          }
          int o_row_offset_base_final =
              ((H_loop_times - 1) * SM_H_CALC_TIMES_k2_s1 + 1 - 1) / 1;
          int o_col_offset_base_final =
              ((W_loop_times - 1) * GROUP_SIZE + 1 - 1) / 1;
          int final_row_extra =
              (o_row_offset_base_final * 1) % SM_H_CALC_TIMES_k2_s1;
          int final_col_extra = (o_col_offset_base_final * 1) % GROUP_SIZE;
// calc & store
// #pragma unroll
          for (int SM_H_loop = final_row_extra;
               SM_H_loop < SM_H_CALC_TIMES_k2_s1; SM_H_loop++) {
            calc_result = 0.0f;
            int o_row_offset = (o_row_offset_base_final + SM_H_loop);
            int o_col_offset = o_col_offset_base_final + local_id;

            if (local_id < (GROUP_SIZE - (2 - 1)) / 1 + 1) {
// #pragma unroll
              for (i = 0; i < 2; i++) {
// #pragma unroll
                for (int j = 0; j < 2; j++) {
                  calc_result += static_cast<float>(
                      smem[(H_loop_times * W_loop_times - 1) % 2]
                          [SM_H_loop * 272 + final_col_extra + local_id * 1 +
                           i * 272 + j]);
                }
              }
              if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                output_acc[blk_out_offset + o_row_offset * o_size_x +
                           o_col_offset] =
                    static_cast<::sycl::half>(calc_result / (2 * 2));
              }
            }
          }
        });
  });
}
void average_pool2d_k2_s1_fp16_easy(xhcl::handle &handle,
                                    ::sycl::buffer<::sycl::half> *input,
                                    ::sycl::buffer<::sycl::half> *output,
                                    xhcl::dims kernel_size,
                                    xhcl::dims stride, xhcl::dims idims,
                                    xhcl::dims padding) {
  const int NC = idims[0] * idims[1];
  const int C = idims[1];
  const int H = idims[2];
  const int W = idims[3];
  const int kernel_x_ = kernel_size[3];
  const int kernel_y_ = kernel_size[2];
  const int padding_x_ = padding[3];
  const int padding_y_ = padding[2];
  const int stride_y_ = stride[2];
  const int stride_x_ = stride[3];
  const ::sycl::half zero = static_cast<::sycl::half>(0.0f);
  if (H < kernel_y_ || W < kernel_x_) {
    return;
  }

  int extra_sm = kernel_y_ - 1;
  // int extra_sm = 1;
  // const int extra_sm_max = EXTRA_SM_MAX;
  // int sm_h_load_size = SM_H_CALC_TIMES + extra_sm;

  const int o_size_y = (H + 2 * padding[2] - kernel_y_) / stride[2] + 1;
  const int o_size_x = (W + 2 * padding[3] - kernel_x_) / stride[3] + 1;
  const int o_size = o_size_y * o_size_x;
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  auto dimBlock = ::sycl::range<2>(o_size_y, o_size_x);
  auto dimGrid = ::sycl::range<2>(o_size_y, NC * o_size_x);
  queue->submit([&](::sycl::handler &cgh) {
    auto input_acc =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_acc =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    // Define kernel
    cgh.parallel_for<class avg_pool2d_kernel_k2_s1_easy_fp16>(
        ::sycl::nd_range<2>(
            dimGrid, dimBlock), /* Single thread for each output element */
        [=](::sycl::nd_item<2> item) {
          int bidx = item.get_group(1);

          int tx = item.get_local_id(1);
          int ty = item.get_local_id(0);
          const int tid = ty * o_size_x + tx;
          const int pool_y = (H - ty < 2) ? H : 2;
          const int pool_x = (W - tx < 2) ? W : 2;
          int ih, iw;
          float sum = 0.0f;
// #pragma unroll
          for (ih = 0; ih < pool_y; ih++) {
// #pragma unroll
            for (iw = 0; iw < pool_x; iw++) {
              int row_offset = ty + ih;
              int col_offset = tx + iw;
              sum += (row_offset < H && col_offset < W)
                         ? static_cast<float>(
                               input_acc[bidx * H * W + row_offset * W +
                                         col_offset])
                         : 0;
            }
          }
          sum /= pool_y * pool_x;
          output_acc[bidx * o_size_y * o_size_x + ty * o_size_x + tx] =
              static_cast<::sycl::half>(sum);
        });
  });
}

void average_pool2d_k2_s1_fp16(xhcl::handle &handle,
                               ::sycl::buffer<::sycl::half> *input,
                               ::sycl::buffer<::sycl::half> *output,
                               xhcl::dims kernel_size, xhcl::dims stride,
                               xhcl::dims idims, xhcl::dims padding) {
  const int NC = idims[0] * idims[1];
  const int C = idims[1];
  const int H = idims[2];
  const int W = idims[3];
  const int kernel_x_ = kernel_size[3];
  const int kernel_y_ = kernel_size[2];
  const int padding_x_ = padding[3];
  const int padding_y_ = padding[2];
  const int stride_y_ = stride[2];
  const int stride_x_ = stride[3];
  const ::sycl::half zero = static_cast<::sycl::half>(0.0f);
  if (H < kernel_y_ || W < kernel_x_) {
    return;
  }

  int extra_sm = kernel_y_ - 1;
  // int extra_sm = 1;
  // const int extra_sm_max = EXTRA_SM_MAX;
  // int sm_h_load_size = SM_H_CALC_TIMES + extra_sm;

  const int o_size_y = (H + 2 * padding[2] - kernel_y_) / stride[2] + 1;
  const int o_size_x = (W + 2 * padding[3] - kernel_x_) / stride[3] + 1;
  const int o_size = o_size_y * o_size_x;
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  if (C <= 64) {
    average_pool2d_k2_s1_fp16_Cless64(handle, input, output, kernel_size,
                                      stride, idims, padding);
  } else if (W <= 64) {
    average_pool2d_k2_s1_fp16_Wless64(handle, input, output, kernel_size,
                                      stride, idims, padding);
  } else if (W <= 128) {
    average_pool2d_k2_s1_fp16_Wless128(handle, input, output, kernel_size,
                                       stride, idims, padding);
  } else if (o_size > 1024) {
    average_pool2d_k2_s1_fp16_other(handle, input, output, kernel_size, stride,
                                    idims, padding);
  } else {
    average_pool2d_k2_s1_fp16_easy(handle, input, output, kernel_size, stride,
                                   idims, padding);
  }
}
}  // namespace cnn_base
}  // namespace cnn
}  // namespace xhcl

#endif  //   __SYCL_AVGPOOL_S1_K2_fp16_CPP__
