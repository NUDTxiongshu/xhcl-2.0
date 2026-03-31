#ifndef __SYCL_MAX_POOL_INDICES_FP16_IMPL_CPP__
#define __SYCL_MAX_POOL_INDICES_FP16_IMPL_CPP__

#include "sycl_max_pool_indices_impl.hpp"
#define GROUP_SIZE 256
#define LDG_SM_SIZE 1024
#define SM_H_CALC_TIMES 8
#define EXTRA_SM_MAX 8
#define MIN_FLOAT -std::numeric_limits<float>::infinity()  // 定义负无穷

namespace xhcl {
namespace cnn {
namespace cnn_base {

void max_pool2d_fp16_indices(xhcl::handle &handle,
                             ::sycl::buffer<::sycl::half> *input,
                             ::sycl::buffer<::sycl::half> *output,
                             ::sycl::buffer<int> *output_indices,
                             xhcl::dims kernel_size, xhcl::dims stride,
                             xhcl::dims idims, xhcl::dims dilation,
                             xhcl::dims padding) {
  const int NC = idims[0] * idims[1];
  const int H = idims[2];
  const int W = idims[3];
  const int kernel_x_ = kernel_size[3];
  const int kernel_y_ = kernel_size[2];
  const int stride_2 = stride[2];
  const int stride_3 = stride[3];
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
  if (o_size > 1024) {
    const int a_HW_loop = (o_size + GROUP_SIZE - 1) / GROUP_SIZE;
    auto dimBlock = ::sycl::range<1>(GROUP_SIZE);
    auto dimGrid = ::sycl::range<1>(NC * GROUP_SIZE);
    queue
        ->submit([&](::sycl::handler &cgh) {
          // ::sycl::stream out(1024, 256, cgh);
          auto input_acc =
              input->template get_access<::sycl::access::mode::read_write>(cgh);
          auto output_acc =
              output->template get_access<::sycl::access::mode::read_write>(
                  cgh);
          // shared_mem max size = 99KB,An exception occurs when kernel_y>10
          ::sycl::local_accessor<float, 2> smem(
              ::sycl::range<2>(2, (SM_H_CALC_TIMES + EXTRA_SM_MAX) * 272), cgh);
          // Define kernel
          cgh.parallel_for<class max_pool_indices_kernel_moreO_fp16>(
              ::sycl::nd_range<1>(dimGrid, dimBlock),
              [=](::sycl::nd_item<1> item) {
                // Single thread for each output element
                const int group_id = item.get_group(0);
                const int local_id = item.get_local_id(0);
                // load global to sharedmem
                int extra_sm_ = 0;
                int kernel_x = 0;
                int kernel_y = 0;
                // const int pool_y = (H < kernel_y) ? H : kernel_y;
                // const int pool_x = (W < kernel_x) ? W : kernel_x;
                const int W_loop_times = (W + 255) / 256;
                const int H_loop_times =
                    (H + (SM_H_CALC_TIMES - 1)) / SM_H_CALC_TIMES;
                // const int W_loop_times = 2;
                // const int H_loop_times = 64;
                // int ih, iw;
                // int l;
                // const int pool_size = pool_y * pool_x;
                extra_sm_ = extra_sm;
                const int blk_offset = group_id * H * W;
                const int blk_out_offset = group_id * o_size;
                const int sm_h_load_size = SM_H_CALC_TIMES + EXTRA_SM_MAX;
                float load_glb_data = 0.0f;
                int i = 0;
                kernel_x = kernel_x_;
                kernel_y = kernel_y_;
// #pragma unroll
                for (i = 0; i < sm_h_load_size; i++) {
                  smem[0][i * 272 + local_id] = static_cast<float>(
                      input_acc[blk_offset + i * W + local_id]);
                }
                if (W > 256 && local_id < (kernel_x - 1)) {
// #pragma unroll
                  for (i = 0; i < sm_h_load_size; i++) {
                    smem[0][i * 272 + local_id + 256] = static_cast<float>(
                        input_acc[blk_offset + i * W + local_id + 256]);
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
                    int col_offset = W_loop * 256 + local_id;

                    if (W_loop == (W_loop_times - 1)) {
// #pragma unroll
                      for (i = 0; i < sm_h_load_size; i++) {
                        int row_offset = H_loop * SM_H_CALC_TIMES + i;
                        // if (i < EXTRA_SM_MAX) {
                        // smem[(total_loop) % 2][i * 272 + local_id] =
                        //     smem[(total_loop - 1) % 2]
                        //         [(i + SM_H_CALC_TIMES) * 272 + local_id];
                        // } else {
                        smem[(total_loop) % 2][i * 272 + local_id] =
                            (row_offset < H && col_offset < W)
                                ? static_cast<float>(
                                      input_acc[blk_offset + row_offset * W +
                                                col_offset])
                                : 0.0f;
                        // }
                      }
                    } else {
// #pragma unroll
                      for (i = 0; i < sm_h_load_size; i++) {
                        int row_offset = H_loop * SM_H_CALC_TIMES + i;
                        // if (i < EXTRA_SM_MAX) {
                        // smem[(total_loop) % 2][i * 272 + local_id] =
                        //     smem[(total_loop - 1) % 2]
                        //         [(i + SM_H_CALC_TIMES) * 272 + local_id];
                        // } else {
                        smem[(total_loop) % 2][i * 272 + local_id] =
                            (row_offset < H && col_offset < W)
                                ? static_cast<float>(
                                      input_acc[blk_offset + row_offset * W +
                                                col_offset])
                                : 0.0f;
                        // }
                      }
                      if (local_id < (kernel_x - 1)) {
// #pragma unroll
                        for (i = 0; i < sm_h_load_size; i++) {
                          int row_offset = H_loop * SM_H_CALC_TIMES + i;
                          smem[(total_loop) % 2][i * 272 + local_id + 256] =
                              (row_offset < H && col_offset + 256 < W)
                                  ? static_cast<float>(
                                        input_acc[blk_offset + row_offset * W +
                                                  col_offset + 256])
                                  : 0.0f;
                        }
                      }
                    }
                    item.barrier();
                    // calc & store
                    int o_row_offset_base =
                        ((((total_loop - 1) / W_loop_times) * SM_H_CALC_TIMES +
                          stride_2 - 1) /
                         stride_2);
                    int o_col_offset_base =
                        (((total_loop - 1) % W_loop_times) * 256 + stride_3 -
                         1) /
                        stride_3;
                    int before_tile_extra_col =
                        (o_col_offset_base * stride_3) % 256;
                    int before_tile_extra_row =
                        (o_row_offset_base * stride_2) % 8;
                    // if(local_id==0&&group_id==0) {
                    //   out << before_tile_extra_row << sycl::endl;
                    // }
                    if ((total_loop - 1) % W_loop_times != (W_loop_times - 1)) {
// #pragma unroll
                      for (int SM_H_loop = before_tile_extra_row;
                           SM_H_loop < SM_H_CALC_TIMES; SM_H_loop += stride_2) {
                        calc_result = 0.0f;
                        int o_row_offset = o_row_offset_base + SM_H_loop;
                        int o_col_offset = o_col_offset_base + local_id;
// #pragma unroll
                        for (i = 0; i < kernel_y; i++) {
// #pragma unroll
                          for (int j = 0; j < kernel_x; j++) {
                            calc_result +=
                                smem[(total_loop - 1) % 2]
                                    [SM_H_loop * 272 + before_tile_extra_col +
                                     local_id * stride_3 + i * 272 + j];
                          }
                        }
                        if (o_row_offset < o_size_y &&
                            o_col_offset < o_size_x) {
                          output_acc[blk_out_offset + o_row_offset * o_size_x +
                                     o_col_offset] =
                              static_cast<::sycl::half>(calc_result /
                                                (kernel_y * kernel_x));
                        }
                      }
                    } else {
                      if (local_id < (256 - before_tile_extra_col) / stride_3) {
// #pragma unroll
                        for (int SM_H_loop = before_tile_extra_row;
                             SM_H_loop < SM_H_CALC_TIMES;
                             SM_H_loop += stride_2) {
                          calc_result = 0.0f;
                          int o_row_offset = o_row_offset_base + SM_H_loop;
                          int o_col_offset = o_col_offset_base + local_id;
// #pragma unroll
                          for (i = 0; i < kernel_y; i++) {
// #pragma unroll
                            for (int j = 0; j < kernel_x; j++) {
                              calc_result +=
                                  smem[(total_loop - 1) % 2]
                                      [SM_H_loop * 272 + before_tile_extra_col +
                                       local_id * stride_3 + i * 272 + j];
                            }
                          }
                          if (o_row_offset < o_size_y &&
                              o_col_offset < o_size_x) {
                            output_acc[blk_out_offset +
                                       o_row_offset * o_size_x + o_col_offset] =
                                static_cast<::sycl::half>(calc_result /
                                                  (kernel_y * kernel_x));
                          }
                        }
                      }
                    }
                  }
                  W_loop = 0;
                }

                int o_row_offset_base_final =
                    ((H_loop_times - 1) * SM_H_CALC_TIMES + stride_2 - 1) /
                    stride_2;
                int o_col_offset_base_final =
                    ((W_loop_times - 1) * 256 + stride_3 - 1) / stride_3;
                int final_row_extra =
                    (o_row_offset_base_final * stride_2) % SM_H_CALC_TIMES;
                int final_col_extra =
                    (o_col_offset_base_final * stride_3) % 256;
// calc & store
// #pragma unroll
                for (int SM_H_loop = final_row_extra;
                     SM_H_loop < SM_H_CALC_TIMES; SM_H_loop += stride_2) {
                  calc_result = 0.0f;
                  int o_row_offset = (o_row_offset_base_final + SM_H_loop);
                  int o_col_offset = o_col_offset_base_final + local_id;

                  if (local_id < (256 - (kernel_x - 1)) / stride_3) {
// #pragma unroll
                    for (i = 0; i < kernel_y; i++) {
// #pragma unroll
                      for (int j = 0; j < kernel_x; j++) {
                        calc_result +=
                            smem[(H_loop_times * W_loop_times - 1) % 2]
                                [SM_H_loop * 272 + final_col_extra +
                                 local_id * stride_3 + i * 272 + j];
                      }
                    }
                    if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                      output_acc[blk_out_offset + o_row_offset * o_size_x +
                                 o_col_offset] =
                          static_cast<::sycl::half>(calc_result /
                                            (kernel_y * kernel_x));
                    }
                  }
                }
              });
        })
        .wait();
  } else {
    auto dimBlock = ::sycl::range<2>(o_size_y, o_size_x);
    auto dimGrid = ::sycl::range<2>(o_size_y, NC * o_size_x);
    queue->submit([&](::sycl::handler &cgh) {
      // ::sycl::stream out(1024, 256, cgh);
      auto input_acc =
          input->template get_access<::sycl::access::mode::read_write>(cgh);
      auto output_acc =
          output->template get_access<::sycl::access::mode::read_write>(cgh);
      // Define kernel
      cgh.parallel_for<class max_pool_indices_kernel_fp16>(
          ::sycl::nd_range<2>(
              dimGrid,
              dimBlock),  // Single thread for each output element
          [=](::sycl::nd_item<2> item) {
            int bidx = item.get_group(1);

            int tx = item.get_local_id(1);
            int ty = item.get_local_id(0);
            const int tid = ty * o_size_x + tx;
            const int pool_y = (H - ty * stride_2 < kernel_y_) ? H : kernel_y_;
            const int pool_x = (W - tx * stride_3 < kernel_x_) ? W : kernel_x_;
            int ih, iw;
            float sum = 0.0f;
// #ifdef TEST
// #pragma unroll
            for (ih = 0; ih < pool_y; ih++) {
// #pragma unroll
              for (iw = 0; iw < pool_x; iw++) {
                int row_offset = ty * stride_2 + ih;
                int col_offset = tx * stride_3 + iw;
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
}
}  // namespace cnn_base
}  // namespace cnn
}  // namespace xhcl

#endif  //   __SYCL_MAX_POOL_INDICES_FP16_IMPL_CPP__
