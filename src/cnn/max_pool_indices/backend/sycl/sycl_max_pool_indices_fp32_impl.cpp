#ifndef __SYCL_MAX_POOL_INDICES_FP32_IMPL_CPP__
#define __SYCL_MAX_POOL_INDICES_FP32_IMPL_CPP__

#include "sycl_max_pool_indices_impl.hpp"
#define GROUP_SIZE 256
#define LDG_SM_SIZE 1024
#define SM_H_CALC_TIMES 8
#define EXTRA_SM_MAX_s3 24
#define EXTRA_SM_MAX 8
#define MIN_FLOAT -std::numeric_limits<float>::infinity()  // 定义负无穷

namespace xhcl {
namespace cnn {
namespace cnn_base {

void max_pool2d_fp32_indices(xhcl::handle &handle, ::sycl::buffer<float> *input,
                             ::sycl::buffer<float> *output,
                             ::sycl::buffer<int> *output_indices,
                             xhcl::dims kernel_size, xhcl::dims stride,
                             xhcl::dims idims, xhcl::dims dilation,
                             xhcl::dims padding) {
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

  int extra_sm = kernel_y_ - 1;
  // int extra_sm = 1;
  // const int extra_sm_max = EXTRA_SM_MAX;
  // int sm_h_load_size = SM_H_CALC_TIMES + extra_sm;

  // 1.padding --> first calc miss a load from
  // 2.dillation --> 2 kernel for dialtion
  // 3.ceil_mode --> floor to ceil
  const int o_size_y = (H_ + 2 * padding[2] - kernel_y_) / stride[2] + 1;
  const int o_size_x = (W_ + 2 * padding[3] - kernel_x_) / stride[3] + 1;
  const int o_size = o_size_y * o_size_x;
  const int extra_sm_max = stride_y_ >= 3 ? EXTRA_SM_MAX_s3 : EXTRA_SM_MAX;
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
#ifdef MAXPOOL_LESS_IMPL
  if (o_size > 768) {
#endif
    const int a_HW_loop = (o_size + GROUP_SIZE - 1) / GROUP_SIZE;
    auto dimBlock = ::sycl::range<1>(GROUP_SIZE);
    auto dimGrid = ::sycl::range<1>(NC * GROUP_SIZE);
    queue->submit([&](::sycl::handler &cgh) {
      // ::sycl::stream out(1024, 256, cgh);
      auto input_acc =
          input->template get_access<::sycl::access::mode::read_write>(cgh);
      auto output_acc =
          output->template get_access<::sycl::access::mode::read_write>(cgh);
      auto indices_acc =
          output_indices->template get_access<::sycl::access::mode::read_write>(
              cgh);
      // shared_mem max size = 99KB,An exception occurs when kernel_y>10
      ::sycl::local_accessor<float, 2> smem(
          ::sycl::range<2>(2, (SM_H_CALC_TIMES + extra_sm_max) * 272), cgh);
      // Define kernel
      cgh.parallel_for<class max_pool_indices_kernel_moreO_fp32>(
          ::sycl::nd_range<1>(dimGrid, dimBlock), [=](::sycl::nd_item<1> item) {
            // Single thread for each output element
            const int group_id = item.get_group(0);
            const int local_id = item.get_local_id(0);
            // load global to sharedmem
            int extra_sm_ = 0;
            int kernel_x = 0;
            int kernel_y = 0;
            int stride_x = 0;
            int stride_y = 0;
            int padding_x = 0;
            int padding_y = 0;
            int dilation_x = 0;
            int dilation_y = 0;
            int H = 0, W = 0;
            H = H_;
            W = W_;
            stride_x = stride_x_;
            stride_y = stride_y_;
            padding_x = padding_x_;
            padding_y = padding_y_;
            dilation_x = dilation_x_;
            dilation_y = dilation_y_;
            const int W_loop_times = (W + 2 * padding_x + 255) / 256;
            const int H_loop_times =
                (H + 2 * padding_y + (SM_H_CALC_TIMES - 1)) / SM_H_CALC_TIMES;
            // const int W_loop_times = 2;
            // const int H_loop_times = 64;
            // int ih, iw;
            // int l;
            // const int pool_size = pool_y * pool_x;
            extra_sm_ = extra_sm;
            const int blk_offset = group_id * H * W;
            const int blk_out_offset = group_id * o_size;
            const int sm_h_load_size = SM_H_CALC_TIMES + extra_sm_max;
            int i = 0;
            kernel_x = dilation_x * (kernel_x_ - 1) + 1;
            kernel_y = dilation_y * (kernel_y_ - 1) + 1;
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
            if (W > 256 && local_id < (kernel_x - 1)) {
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
                    int row_offset = H_loop * SM_H_CALC_TIMES + i - padding_y;
                    // if (i < extra_sm_max) {
                    // smem[(total_loop) % 2][i * 272 + local_id] =
                    //     smem[(total_loop - 1) % 2]
                    //         [(i + SM_H_CALC_TIMES) * 272 + local_id];
                    // } else {
                    smem[(total_loop) % 2][i * 272 + local_id] =
                        (row_offset < H && col_offset < W && row_offset >= 0 &&
                         col_offset >= 0)
                            ? input_acc[blk_offset + row_offset * W +
                                        col_offset]
                            : MIN_FLOAT;
                    // }
                  }
                } else {
                  // #pragma unroll
                  for (i = 0; i < sm_h_load_size; i++) {
                    int row_offset = H_loop * SM_H_CALC_TIMES + i - padding_y;
                    // if (i < extra_sm_max) {
                    // smem[(total_loop) % 2][i * 272 + local_id] =
                    //     smem[(total_loop - 1) % 2]
                    //         [(i + SM_H_CALC_TIMES) * 272 + local_id];
                    // } else {
                    smem[(total_loop) % 2][i * 272 + local_id] =
                        (row_offset < H && col_offset < W && row_offset >= 0 &&
                         col_offset >= 0)
                            ? input_acc[blk_offset + row_offset * W +
                                        col_offset]
                            : MIN_FLOAT;
                    // }
                  }
                  if (local_id < (kernel_x - 1)) {
                    // #pragma unroll
                    for (i = 0; i < sm_h_load_size; i++) {
                      int row_offset = H_loop * SM_H_CALC_TIMES + i - padding_x;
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
                    (((total_loop - 1) % W_loop_times) * 256 + stride_x - 1) /
                    stride_x;
                int before_tile_extra_col =
                    (o_col_offset_base * stride_x) % 256;
                int before_tile_extra_row = (o_row_offset_base * stride_y) % 8;
                // if(local_id==0&&group_id==0) {
                //   out << before_tile_extra_row << sycl::endl;
                // }
                if ((total_loop - 1) % W_loop_times != (W_loop_times - 1)) {
                  // #pragma unroll
                  for (int SM_H_loop = before_tile_extra_row;
                       SM_H_loop < SM_H_CALC_TIMES; SM_H_loop += stride_y) {
                    // if (local_id < 129) {
                    calc_result = 0.0f;
                    compare_data = 0.0f;
                    int o_row_offset = o_row_offset_base + SM_H_loop / stride_y;
                    int o_col_offset = o_col_offset_base + local_id;
                    calc_result = MIN_FLOAT;
                    int o_offset =
                        blk_out_offset + o_row_offset * o_size_x + o_col_offset;
                    // #pragma unroll
                    for (i = 0; i < kernel_y; i += dilation_y) {
                      // #pragma unroll
                      for (int j = 0; j < kernel_x; j += dilation_x) {
                        compare_data =
                            smem[(total_loop - 1) % 2]
                                [(SM_H_loop) * 272 + before_tile_extra_col +
                                 (local_id * stride_x) + i * 272 + j];
                        if (calc_result < compare_data) {
                          calc_result = compare_data;
                          indices_acc[o_offset] =
                              (i / dilation_y) * kernel_x_ + j / dilation_x;
                        }
                        // if (blk_out_offset + o_row_offset * o_size_x +
                        //         o_col_offset ==
                        //     129) {
                        //   out << compare_data << ",local_id=" <<
                        //   local_id << sycl::endl;
                        // }
                      }
                    }
                    if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                      output_acc[o_offset] = calc_result;
                    }
                    // }
                  }
                } else {
                  if (local_id < (256 - before_tile_extra_col) / stride_x) {
                    // #pragma unroll
                    for (int SM_H_loop = before_tile_extra_row;
                         SM_H_loop < SM_H_CALC_TIMES; SM_H_loop += stride_y) {
                      calc_result = 0.0f;
                      compare_data = 0.0f;
                      int o_row_offset =
                          o_row_offset_base + SM_H_loop / stride_y;
                      int o_col_offset = o_col_offset_base + local_id;
                      int o_offset = blk_out_offset + o_row_offset * o_size_x +
                                     o_col_offset;
                      calc_result = MIN_FLOAT;
                      // #pragma unroll
                      for (i = 0; i < kernel_y; i += dilation_y) {
                        // #pragma unroll
                        for (int j = 0; j < kernel_x; j += dilation_x) {
                          compare_data =
                              smem[(total_loop - 1) % 2]
                                  [SM_H_loop * 272 + before_tile_extra_col +
                                   local_id * stride_x + i * 272 + j];
                          if (calc_result < compare_data) {
                            calc_result = compare_data;
                            indices_acc[o_offset] =
                                (i / dilation_y) * kernel_x_ + j / dilation_x;
                          }
                        }
                      }
                      if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                        output_acc[blk_out_offset + o_row_offset * o_size_x +
                                   o_col_offset] = calc_result;
                      }
                    }
                  }
                }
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
            int final_col_extra = (o_col_offset_base_final * stride_x) % 256;
            // calc & store
            // #pragma unroll
            for (int SM_H_loop = final_row_extra; SM_H_loop < SM_H_CALC_TIMES;
                 SM_H_loop += stride_y) {
              calc_result = 0.0f;
              compare_data = 0.0f;
              int o_row_offset =
                  (o_row_offset_base_final + SM_H_loop / stride_y);
              int o_col_offset = o_col_offset_base_final + local_id;
              int o_offset =
                  blk_out_offset + o_row_offset * o_size_x + o_col_offset;

              if (local_id < (256 - (kernel_x - 1)) / stride_x) {
                calc_result = MIN_FLOAT;
                // #pragma unroll
                for (i = 0; i < kernel_y; i += dilation_y) {
                  // #pragma unroll
                  for (int j = 0; j < kernel_x; j += dilation_x) {
                    compare_data = smem[(H_loop_times * W_loop_times - 1) % 2]
                                       [SM_H_loop * 272 + final_col_extra +
                                        local_id * stride_x + i * 272 + j];
                    if (calc_result < compare_data) {
                      calc_result = compare_data;
                      indices_acc[o_offset] =
                          (i / dilation_y) * kernel_x_ + j / dilation_x;
                    }
                  }
                }
                if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                  output_acc[blk_out_offset + o_row_offset * o_size_x +
                             o_col_offset] = calc_result;
                }
              }
            }
          });
    });
#ifdef MAXPOOL_LESS_IMPL
  } else {
    auto dimBlock = ::sycl::range<2>(o_size_y, o_size_x);
    auto dimGrid = ::sycl::range<2>(o_size_y, NC * o_size_x);
    queue->submit([&](::sycl::handler &cgh) {
      // ::sycl::stream out(1024, 256, cgh);
      auto input_acc =
          input->template get_access<::sycl::access::mode::read_write>(cgh);
      auto output_acc =
          output->template get_access<::sycl::access::mode::read_write>(cgh);
      auto indices_acc =
          output_indices->template get_access<::sycl::access::mode::read_write>(
              cgh);
      // Define kernel
      cgh.parallel_for<class max_pool_indices_kernel_fp32>(
          ::sycl::nd_range<2>(
              dimGrid,
              dimBlock),  // Single thread for each output element
          [=](::sycl::nd_item<2> item) {
            // int H = 0, W = 0;
            // int stride_y = 0, stride_x = 0;
            int dilation_x = 0, dilation_y = 0;
            // int padding_x = 0, padding_y = 0;
            // stride_y = stride_y_, stride_x = stride_x_;
            dilation_x = dilation_x_;
            dilation_y = dilation_y_;
            // padding_x = padding_x_, padding_y = padding_y_;
            // H = H_, W = W_;
            int bidx = item.get_group(1);

            int tx = item.get_local_id(1);
            int ty = item.get_local_id(0);
            const int tid = ty * o_size_x + tx;

            const int pool_y =
                (H_ - ty * stride_y_ < kernel_y_) ? H_ : kernel_y_;
            const int pool_x =
                (W_ - tx * stride_x_ < kernel_x_) ? W_ : kernel_x_;
            int ih, iw;
            float max = MIN_FLOAT;
            float compare_data = 0.0f;
            int row_offset = 0, col_offset = 0;
            // #pragma unroll
            for (ih = 0; ih < pool_y;) {
              // #pragma unroll
              for (iw = 0; iw < pool_x;) {
                row_offset = ty * stride_y_ + ih - padding_y_;
                col_offset = tx * stride_x_ + iw - padding_x_;
                compare_data = (row_offset < H_ && col_offset < W_ &&
                                row_offset >= 0 && col_offset >= 0)
                                   ? input_acc[bidx * H_ * W_ +
                                               row_offset * W_ + col_offset]
                                   : MIN_FLOAT;
                max = max > compare_data ? max : compare_data;
                iw += dilation_x;
              }
              ih += dilation_y;
            }
            // max /= pool_y * pool_x;
            output_acc[bidx * o_size_y * o_size_x + ty * o_size_x + tx] = max;
          });
    });
  }
#endif
}
}  // namespace cnn_base
}  // namespace cnn
}  // namespace xhcl

#endif  //   __SYCL_MAX_POOL_INDICES_FP32_IMPL_CPP__
