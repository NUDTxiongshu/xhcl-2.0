#ifndef __SYCL_AVGPOOL_K3_S2_CPP__
#define __SYCL_AVGPOOL_K3_S2_CPP__

#include "sycl_average_pool_impl.hpp"
#define GROUP_SIZE 256
#define SM_H_CALC_TIMES_k3_s2 32
#define EXTRA_SM_MAX 2
#define SHARED_BOUND 260

namespace xhcl {
namespace cnn {
namespace cnn_base {

void average_pool2d_k3_s2_other(xhcl::handle &handle,
                                ::sycl::buffer<float> *input,
                                ::sycl::buffer<float> *output,
                                xhcl::dims kernel_size, xhcl::dims stride,
                                xhcl::dims idims, xhcl::dims padding) {
  const int NC = idims[0] * idims[1];
  const int H = idims[2];
  const int W = idims[3];
  const int kernel_x_ = kernel_size[3];
  const int kernel_y_ = kernel_size[2];
  const int padding_x_ = padding[3];
  const int padding_y_ = padding[2];
  const int stride_y_ = stride[2];
  const int stride_x_ = stride[3];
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
  size_t pre_localmem_row = SM_H_CALC_TIMES_k3_s2;
  size_t localmem_col = SHARED_BOUND;
  size_t localmem_extra = EXTRA_SM_MAX;
  size_t localmem_max = handle.getDevice().getDeviceInfo()->local_mem_size;
  size_t zoom = 1;
  xhcl::allocateResourceWay(localmem_max,
                            pre_localmem_row * localmem_col * localmem_extra,
                            &zoom, 4, localmem_extra);
  // localmem_row /= zoom;
  const size_t localmem_row = pre_localmem_row / zoom;
  queue->submit([&](::sycl::handler &cgh) {
    // ::sycl::stream out(1024, 256, cgh);
    auto input_acc =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_acc =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    // shared_mem max size = 99KB,An exception occurs when kernel_y>10
    ::sycl::local_accessor<float, 2> smem(
        ::sycl::range<2>(2, (localmem_row + EXTRA_SM_MAX) * SHARED_BOUND), cgh);
    // Define kernel
    cgh.parallel_for<class avg_pool2d_kernel_k3_s2_fp32>(
        ::sycl::nd_range<1>(dimGrid, dimBlock), [=](::sycl::nd_item<1> item) {
          // Single thread for each output element
          const int group_id = item.get_group(0);
          const int local_id = item.get_local_id(0);
          // load global to sharedmem
          int extra_sm_ = 0;
          int kernel_x = 0;
          int kernel_y = 0;
          int stride_y = 0;
          int stride_x = 0;
          stride_y = stride_y_;
          stride_x = stride_x_;
          // int padding_x = 0, padding_y = 0;

          const int W_loop_times = (W + GROUP_SIZE - 1) / GROUP_SIZE;
          const int H_loop_times = (H + (localmem_row - 1)) / localmem_row;
          // const int W_loop_times = 2;
          // const int H_loop_times = 64;
          // int ih, iw;
          // int l;
          // const int pool_size = pool_y * pool_x;
          extra_sm_ = extra_sm;
          const int blk_offset = group_id * H * W;
          const int blk_out_offset = group_id * o_size;
          const int sm_h_load_size = localmem_row + EXTRA_SM_MAX;
          // float load_glb_data = 0.0f;
          int i = 0;
          kernel_x = kernel_x_;
          kernel_y = kernel_y_;
          // int row_offset, col_offset = 0;
          // #pragma unroll
          for (i = 0; i < sm_h_load_size; i++) {
            smem[0][i * SHARED_BOUND + local_id] =
                input_acc[blk_offset + i * W + local_id];
          }

          if (W > GROUP_SIZE && local_id < (kernel_x - 1)) {
            // #pragma unroll
            for (i = 0; i < sm_h_load_size; i++) {
              smem[0][i * SHARED_BOUND + local_id + GROUP_SIZE] =
                  input_acc[blk_offset + i * W + local_id + GROUP_SIZE];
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
              int col_offset = W_loop * GROUP_SIZE + local_id;

              if (W_loop == (W_loop_times - 1)) {
                // #pragma unroll
                for (i = 0; i < sm_h_load_size; i++) {
                  int row_offset = H_loop * localmem_row + i;
                  smem[(total_loop) % 2][i * SHARED_BOUND + local_id] =
                      (row_offset < H && col_offset < W)
                          ? input_acc[blk_offset + row_offset * W + col_offset]
                          : 0.0f;
                }
              } else {
                // #pragma unroll
                for (i = 0; i < sm_h_load_size; i++) {
                  int row_offset = H_loop * localmem_row + i;
                  // if (i < EXTRA_SM_MAX) {
                  // smem[(total_loop) % 2][i * SHARED_BOUND + local_id] =
                  //     smem[(total_loop - 1) % 2]
                  //         [(i + localmem_row) * SHARED_BOUND +
                  //         local_id];
                  // } else {
                  smem[(total_loop) % 2][i * SHARED_BOUND + local_id] =
                      (row_offset < H && col_offset < W)
                          ? input_acc[blk_offset + row_offset * W + col_offset]
                          : 0.0f;
                  // }
                }
                if (local_id < (kernel_x - 1)) {
                  // #pragma unroll
                  for (i = 0; i < sm_h_load_size; i++) {
                    int row_offset = H_loop * localmem_row + i;
                    smem[(total_loop) % 2]
                        [i * SHARED_BOUND + local_id + GROUP_SIZE] =
                            (row_offset < H && col_offset + GROUP_SIZE < W)
                                ? input_acc[blk_offset + row_offset * W +
                                            col_offset + GROUP_SIZE]
                                : 0.0f;
                  }
                }
              }
              item.barrier();
              // calc & store
              int o_row_offset_base =
                  ((((total_loop - 1) / W_loop_times) * localmem_row +
                    stride_y - 1) /
                   stride_y);
              int o_col_offset_base =
                  (((total_loop - 1) % W_loop_times) * GROUP_SIZE + stride_x -
                   1) /
                  stride_x;
              int before_tile_extra_col =
                  (o_col_offset_base * stride_x) % GROUP_SIZE;
              int before_tile_extra_row = (o_row_offset_base * stride_y) % 8;
              int sm_col_base = local_id * stride_x;
              // if (sm_col_base < 256) {
              if ((total_loop - 1) % W_loop_times != (W_loop_times - 1)) {
                // #pragma unroll
                // TODO(huangqianchen): reduce cycle ,increase threads useage
                for (int SM_H_loop = before_tile_extra_row;
                     SM_H_loop < localmem_row; SM_H_loop += 4) {
                  calc_result = 0.0f;
                  int o_row_offset =
                      o_row_offset_base + SM_H_loop / 2 + (local_id / 128);
                  int o_col_offset = o_col_offset_base + local_id % 128;
                  // #pragma unroll
                  for (i = 0; i < 3; i++) {
                    // #pragma unroll
                    for (int j = 0; j < 3; j++) {
                      calc_result += smem[(total_loop - 1) % 2]
                                         [(SM_H_loop + 2 * (local_id / 128)) *
                                              SHARED_BOUND +
                                          before_tile_extra_col +
                                          (local_id % 128) * stride_x +
                                          i * SHARED_BOUND + j];
                    }
                  }
                  if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                    output_acc[blk_out_offset + o_row_offset * o_size_x +
                               o_col_offset] = calc_result / (3 * 3);
                  }
                }
              } else {
                // if (local_id <
                //     (GROUP_SIZE - before_tile_extra_col) / stride_x) {
                // #pragma unroll
                for (int SM_H_loop = before_tile_extra_row;
                     SM_H_loop < localmem_row; SM_H_loop += 4) {
                  calc_result = 0.0f;
                  int o_row_offset =
                      o_row_offset_base + SM_H_loop / 2 + (local_id / 128);
                  int o_col_offset = o_col_offset_base + local_id % 128;
                  // #pragma unroll
                  for (i = 0; i < 3; i++) {
                    // #pragma unroll
                    for (int j = 0; j < 3; j++) {
                      calc_result += smem[(total_loop - 1) % 2]
                                         [(SM_H_loop + 2 * (local_id / 128)) *
                                              SHARED_BOUND +
                                          before_tile_extra_col +
                                          (local_id % 128) * stride_x +
                                          i * SHARED_BOUND + j];
                    }
                  }
                  if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                    output_acc[blk_out_offset + o_row_offset * o_size_x +
                               o_col_offset] = calc_result / (3 * 3);
                  }
                }
                // }
              }
              // }
              item.barrier();
            }
            W_loop = 0;
          }
          int o_row_offset_base_final =
              ((H_loop_times - 1) * localmem_row + stride_y - 1) / stride_y;
          int o_col_offset_base_final =
              ((W_loop_times - 1) * GROUP_SIZE + stride_x - 1) / stride_x;
          int final_row_extra =
              (o_row_offset_base_final * stride_y) % localmem_row;
          int final_col_extra =
              (o_col_offset_base_final * stride_x) % GROUP_SIZE;
          // calc & store
          // #pragma unroll
          for (int SM_H_loop = final_row_extra; SM_H_loop < localmem_row;
               SM_H_loop += 2) {
            calc_result = 0.0f;
            int o_row_offset = (o_row_offset_base_final + SM_H_loop / 2);
            int o_col_offset = o_col_offset_base_final + local_id;

            if (local_id < (GROUP_SIZE - (3 - 1)) / stride_x + 1) {
              // #pragma unroll
              for (i = 0; i < 3; i++) {
                // #pragma unroll
                for (int j = 0; j < 3; j++) {
                  calc_result +=
                      smem[(H_loop_times * W_loop_times - 1) % 2]
                          [SM_H_loop * SHARED_BOUND + final_col_extra +
                           local_id * stride_x + i * SHARED_BOUND + j];
                }
              }
              if (o_row_offset < o_size_y && o_col_offset < o_size_x) {
                output_acc[blk_out_offset + o_row_offset * o_size_x +
                           o_col_offset] = calc_result / (3 * 3);
              }
            }
          }
        });
  });
}

void average_pool2d_k3_s2_easy(xhcl::handle &handle,
                               ::sycl::buffer<float> *input,
                               ::sycl::buffer<float> *output,
                               xhcl::dims kernel_size, xhcl::dims stride,
                               xhcl::dims idims, xhcl::dims padding) {
  const int NC = idims[0] * idims[1];
  const int H = idims[2];
  const int W = idims[3];
  const int kernel_x_ = kernel_size[3];
  const int kernel_y_ = kernel_size[2];
  const int padding_x_ = padding[3];
  const int padding_y_ = padding[2];
  const int stride_y_ = stride[2];
  const int stride_x_ = stride[3];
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
    cgh.parallel_for<class avg_pool2d_kernel_k3_s2_easy_fp32>(
        ::sycl::nd_range<2>(
            dimGrid, dimBlock), /* Single thread for each output element */
        [=](::sycl::nd_item<2> item) {
          int bidx = item.get_group(1);

          int tx = item.get_local_id(1);
          int ty = item.get_local_id(0);
          const int tid = ty * o_size_x + tx;
          const int pool_y = (H - ty < 3) ? H : 3;
          const int pool_x = (W - tx < 3) ? W : 3;
          int ih, iw;
          float sum = 0.0f;
          // #pragma unroll
          for (ih = 0; ih < pool_y; ih++) {
            // #pragma unroll
            for (iw = 0; iw < pool_x; iw++) {
              int row_offset = ty + ih;
              int col_offset = tx + iw;
              sum += (row_offset < H && col_offset < W)
                         ? input_acc[bidx * H * W + row_offset * W + col_offset]
                         : 0;
            }
          }
          sum /= pool_y * pool_x;
          output_acc[bidx * o_size_y * o_size_x + ty * o_size_x + tx] = sum;
        });
  });
}

void average_pool2d_k3_s2(xhcl::handle &handle, ::sycl::buffer<float> *input,
                          ::sycl::buffer<float> *output, xhcl::dims kernel_size,
                          xhcl::dims stride, xhcl::dims idims,
                          xhcl::dims padding) {
  const int NC = idims[0] * idims[1];
  const int H = idims[2];
  const int W = idims[3];
  const int kernel_x_ = kernel_size[3];
  const int kernel_y_ = kernel_size[2];
  const int padding_x_ = padding[3];
  const int padding_y_ = padding[2];
  const int stride_y_ = stride[2];
  const int stride_x_ = stride[3];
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
  // if (o_size > 1024) {
  average_pool2d_k3_s2_other(handle, input, output, kernel_size, stride, idims,
                             padding);
  // } else {
  //   average_pool2d_k3_s2_easy(handle, input, output, kernel_size, stride,
  //   idims,
  //                             padding);
  // }
}
}  // namespace cnn_base
}  // namespace cnn
}  // namespace xhcl

#endif  //   __SYCL_AVGPOOL_K3_S2_CPP__
