#ifndef __SYCL_MAX_POOL_FP32_IMPL_CPP__
#define __SYCL_MAX_POOL_FP32_IMPL_CPP__

#include <limits>

#include "sycl_max_pool_impl.hpp"
#define GROUP_SIZE 256
#define LDG_SM_SIZE 1024
#define SM_H_CALC_TIMES 8
#define EXTRA_SM_MAX_s3 24
#define EXTRA_SM_MAX 8

// #define MIN_FLOAT -std::numeric_limits<float>::infinity()  // 定义负无穷
#define MIN_FLOAT -10000.0f  // 定义负无穷

namespace xhcl {
namespace cnn {
namespace cnn_base {

void max_pool2d_fp32(xhcl::handle &handle, ::sycl::buffer<float> *input,
                     ::sycl::buffer<float> *output, xhcl::dims kernel_size,
                     xhcl::dims stride, xhcl::dims idims,
                     xhcl::dims dilation, xhcl::dims padding) {
  const int NC = idims[0] * idims[1];
  const int H_ = idims[2];
  const int W_ = idims[3];
  const int kernel_x_ = kernel_size[3];
  const int kernel_y_ = kernel_size[2];
  const int stride_y_ = stride[2];
  const int stride_x_ = stride[3];
  const int padding_x_ = padding[3];
  const int padding_y_ = padding[2];
  const int dilation_x_ = dilation[3];
  const int dilation_y_ = dilation[2];
  if (H_ < kernel_y_ || W_ < kernel_x_) {
    return;
  }

  // int extra_sm = kernel_y_ - 1;
  // int extra_sm = 1;
  // const int extra_sm_max = EXTRA_SM_MAX;
  // int sm_h_load_size = SM_H_CALC_TIMES + extra_sm;

  // 1.padding --> first calc miss a load from
  // 2.dillation --> 2 kernel for dialtion
  // 3.ceil_mode --> floor to ceil
  const int o_size_y = (H_ + 2 * padding[2] - kernel_y_) / stride[2] + 1;
  const int o_size_x = (W_ + 2 * padding[3] - kernel_x_) / stride[3] + 1;
  const int o_size = o_size_y * o_size_x;
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  // const int extra_sm_max = stride_y_ >= 3 ? EXTRA_SM_MAX_s3 : EXTRA_SM_MAX;

    const int a_HW_loop = (o_size + GROUP_SIZE - 1) / GROUP_SIZE;
    auto dimBlock = ::sycl::range<1>(GROUP_SIZE);
    auto dimGrid = ::sycl::range<1>(NC * GROUP_SIZE);
    queue->submit([&](::sycl::handler &cgh) {
          auto input_acc =
              input->template get_access<::sycl::access::mode::read_write>(cgh);
          auto output_acc =
              output->template get_access<::sycl::access::mode::read_write>(cgh);
          // shared_mem max size = 99KB,An exception occurs when kernel_y>10
          ::sycl::local_accessor<float, 2> smem(
              ::sycl::range<2>(2, (SM_H_CALC_TIMES + EXTRA_SM_MAX) * 272), cgh);
          // Define kernel
          cgh.parallel_for<class max_pool2d_kernel_fp32>(
              ::sycl::nd_range<1>(dimGrid, dimBlock),
              [=](::sycl::nd_item<1> item) {
 
                // Single thread for each output element
                const int group_id = item.get_group(0);
                const int local_id = item.get_local_id(0);
                // load global to sharedmem
                int kernel_x = 2;
                int kernel_y = 2;
                int stride_x = 1;
                int stride_y = 1;
                int padding_x = 0;
                int padding_y = 0;
                int dilation_x = 1;
                int dilation_y = 1;
                int H = 0, W = 0;
                H = H_;
                W = W_;
                padding_x = padding_x_;
                padding_y = padding_y_;
                dilation_x = dilation_x_;
                dilation_y = dilation_y_;
                kernel_x = kernel_x_;
                kernel_y = kernel_y_;
                stride_x = stride_x_;
                stride_y = stride_y_;
                const int W_loop_times = (W + 2 * padding_x + 255) / 256;
                const int H_loop_times =
                    (H + 2 * padding_y + (SM_H_CALC_TIMES - 1)) /
                    SM_H_CALC_TIMES;
                // const int W_loop_times = 2;
                // const int H_loop_times = 64;
                // int ih, iw;
                // int l;
                // const int pool_size = pool_y * pool_x;
                const int blk_offset = group_id * H * W;
                const int blk_out_offset = group_id * o_size;
                const int sm_h_load_size = SM_H_CALC_TIMES + EXTRA_SM_MAX;
                int i = 0;
// #pragma unroll
                for (i = 0; i < sm_h_load_size; i++) {
                  int row_first = i - padding_y;
                  int col_first = local_id - padding_x;
                  smem[0][i * 272 + local_id] =
                      (row_first < 0 || row_first >= H || col_first < 0 ||
                       col_first >= W)
                          ? MIN_FLOAT
                          : input_acc[blk_offset + row_first * W + col_first];
                }
                if (W + 2 * padding_x > 256 && local_id < (kernel_x - 1)) {
// #pragma unroll
                  for (i = 0; i < sm_h_load_size; i++) {
                    int row_first = i - padding_y;
                    int col_first = local_id - padding_x + 256;
                    smem[0][i * 272 + local_id + 256] =
                        (row_first < 0 || row_first >= H || col_first < 0 ||
                         col_first >= W)
                            ? MIN_FLOAT
                            : input_acc[blk_offset + row_first * W + col_first];
                  }
                }
                item.barrier();
                int H_loop = 0, W_loop = 1;
                float calc_result = 0.0f;
                float compare_data = 0.0f;
        ///////////////////////////////////////
// #pragma unroll
                for (H_loop = 0; H_loop < H_loop_times; ++H_loop) {
// #pragma unroll
                  for (; W_loop < W_loop_times; ++W_loop) {
                    int total_loop = H_loop * W_loop_times + W_loop;
                    // load global double buffer
                    int col_offset = W_loop * 256 + local_id - padding_x;

                    if (W_loop == (W_loop_times - 1)) {
// #pragma unroll
                      for (i = 0; i < sm_h_load_size; i++) {
                        int row_offset =
                            H_loop * SM_H_CALC_TIMES + i - padding_y;
                        // if (i < extra_sm_max) {
                        // smem[(total_loop) % 2][i * 272 + local_id] =
                        //     smem[(total_loop - 1) % 2]
                        //         [(i + SM_H_CALC_TIMES) * 272 + local_id];
                        // } else {
                        smem[(total_loop) % 2][i * 272 + local_id] =
                            (row_offset < H && col_offset < W &&
                             row_offset >= 0 && col_offset >= 0)
                                ? input_acc[blk_offset + row_offset * W +
                                            col_offset]
                                : MIN_FLOAT;
                        // }
                      }
                    } else {
// #pragma unroll
                      for (i = 0; i < sm_h_load_size; i++) {
                        int row_offset =
                            H_loop * SM_H_CALC_TIMES + i - padding_y;
                        // if (i < extra_sm_max) {
                        // smem[(total_loop) % 2][i * 272 + local_id] =
                        //     smem[(total_loop - 1) % 2]
                        //         [(i + SM_H_CALC_TIMES) * 272 + local_id];
                        // } else {
                        smem[(total_loop) % 2][i * 272 + local_id] =
                            (row_offset < H && col_offset < W &&
                             row_offset >= 0 && col_offset >= 0)
                                ? input_acc[blk_offset + row_offset * W +
                                            col_offset]
                                : MIN_FLOAT;
                        // }
                      }
                      if (local_id < (kernel_x - 1)) {
// #pragma unroll
                        for (i = 0; i < sm_h_load_size; i++) {
                          int row_offset =
                              H_loop * SM_H_CALC_TIMES + i - padding_x;
                          smem[(total_loop) % 2][i * 272 + local_id + 256] =
                              (row_offset < H && col_offset + 256 < W &&
                               row_offset >= 0 && col_offset + 256 >= 0)
                                  ? input_acc[blk_offset + row_offset * W +
                                              col_offset + 256]
                                  : MIN_FLOAT;
                        }
                      }
                    }
                    item.barrier();
                    // calc & store
                    int o_row_offset_base =
                        ((((total_loop - 1) / W_loop_times) * SM_H_CALC_TIMES +
                          stride_y - 1) /
                         stride_y);
                    int o_col_offset_base =
                        (((total_loop - 1) % W_loop_times) * 256 + stride_x -
                         1) /
                        stride_x;
                    int before_tile_extra_col =
                        (o_col_offset_base * stride_x) % 256;
                    int before_tile_extra_row =
                        (o_row_offset_base * stride_y) % 8;

                    int sm_col_base = local_id * stride_x;
                    if (sm_col_base < 256) {
                      if ((total_loop - 1) % W_loop_times !=
                          (W_loop_times - 1)) {
// #pragma unroll
                        for (int SM_H_loop = before_tile_extra_row;
                             SM_H_loop < SM_H_CALC_TIMES;
                             SM_H_loop += stride_y) {
                          // if (local_id < 129) {
                          calc_result = 0.0f;
                          compare_data = 0.0f;
                          int o_row_offset =
                              o_row_offset_base + SM_H_loop / stride_y;
                          int o_col_offset = o_col_offset_base + local_id;
                          calc_result = MIN_FLOAT;
// #pragma unroll
                          for (i = 0; i < kernel_y; i += dilation_y) {
// #pragma unroll
                            for (int j = 0; j < kernel_x; j += dilation_x) {
                              compare_data =
                                  smem[(total_loop - 1) % 2]
                                      [(SM_H_loop) * 272 +
                                       before_tile_extra_col +
                                       (local_id * stride_x) + i * 272 + j];
                              calc_result = calc_result < compare_data
                                                ? compare_data
                                                : calc_result;
                            }
                          }
                          if (o_row_offset < o_size_y &&
                              o_col_offset < o_size_x) {
                            output_acc[blk_out_offset +
                                       o_row_offset * o_size_x + o_col_offset] =
                                calc_result;
                          }
                          // }
                        }
                      } else {
                        if (local_id <
                            (256 - before_tile_extra_col) / stride_x) {
// #pragma unroll
                          for (int SM_H_loop = before_tile_extra_row;
                               SM_H_loop < SM_H_CALC_TIMES;
                               SM_H_loop += stride_y) {
                            calc_result = 0.0f;
                            compare_data = 0.0f;
                            int o_row_offset =
                                o_row_offset_base + SM_H_loop / stride_y;
                            int o_col_offset = o_col_offset_base + local_id;
                            calc_result = MIN_FLOAT;
// #pragma unroll
                            for (i = 0; i < kernel_y; i += dilation_y) {
// #pragma unroll
                              for (int j = 0; j < kernel_x; j += dilation_x) {
                                compare_data =
                                    smem[(total_loop - 1) % 2]
                                        [SM_H_loop * 272 +
                                         before_tile_extra_col +
                                         local_id * stride_x + i * 272 + j];
                                calc_result = calc_result < compare_data
                                                  ? compare_data
                                                  : calc_result;
                              }
                            }
                            if (o_row_offset < o_size_y &&
                                o_col_offset < o_size_x) {
                              output_acc[blk_out_offset +
                                         o_row_offset * o_size_x +
                                         o_col_offset] = calc_result;
                            }
                          }
                        }
                      }
                    }
                    item.barrier();
                  }
                  W_loop = 0;
                }

                int o_row_offset_base_final =
                    ((H_loop_times - 1) * SM_H_CALC_TIMES + stride_y - 1) /
                    stride_y;
                int o_col_offset_base_final =
                    ((W_loop_times - 1) * 256 + stride_x - 1) / stride_x;
                int final_row_extra =
                    (o_row_offset_base_final * stride_y) % SM_H_CALC_TIMES;
                int final_col_extra =
                    (o_col_offset_base_final * stride_x) % 256;
// calc & store
// #pragma unroll
                for (int SM_H_loop = final_row_extra;
                     SM_H_loop < SM_H_CALC_TIMES; SM_H_loop += stride_y) {
                  calc_result = 0.0f;
                  compare_data = 0.0f;
                  int o_row_offset =
                      (o_row_offset_base_final + SM_H_loop / stride_y);
                  int o_col_offset = o_col_offset_base_final + local_id;

                  if (local_id < (256 - (kernel_x - 1)) / stride_x + 1) {
                    calc_result = MIN_FLOAT;
// #pragma unroll
                    for (i = 0; i < kernel_y; i += dilation_y) {
// #pragma unroll
                      for (int j = 0; j < kernel_x; j += dilation_x) {
                        compare_data =
                            smem[(H_loop_times * W_loop_times - 1) % 2]
                                [SM_H_loop * 272 + final_col_extra +
                                 local_id * stride_x + i * 272 + j];
                        calc_result = calc_result < compare_data ? compare_data
                                                                 : calc_result;
                      }
                    }
                    if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                      output_acc[blk_out_offset + o_row_offset * o_size_x +
                                 o_col_offset] = calc_result;
                    }
                  }
                }
                });
        })
        .wait();
}
}  // namespace cnn_base
}  // namespace cnn
}  // namespace xhcl

#endif  //   __SYCL_MAX_POOL_FP32_IMPL_CPP__
