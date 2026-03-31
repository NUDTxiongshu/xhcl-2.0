#ifndef __SYCL_DIRECT_CONV_FP32_IMPL_CPP__
#define __SYCL_DIRECT_CONV_FP32_IMPL_CPP__

#include "sycl_conv_impl.hpp"

namespace xhcl {
namespace cnn {
namespace cnn_base {

void direct_conv_fp32(xhcl::handle &handle, ::sycl::buffer<float> *input_buf,
                      ::sycl::buffer<float> *filter_buf,
                      ::sycl::buffer<float> *out_buf,
                      xhcl::cnn::conv_params &params, void *alpha, void *beta) {
  DEBUG("sycl direct_conv_fp32 use tensor!\n");
  const int N = params.n;
  const int inC = params.c_in;
  const int inH = params.in_h;
  const int inW = params.in_w;
  const int outC = params.c_out;
  const int kernelH = params.k_h;
  const int kernelW = params.k_w;
  const int outH = params.out_h;
  const int outW = params.out_w;

  const int THREAD_HEIGHT = 1;
  const int THREAD_WIDTH = 1;  // 一个线程负责的元素数
  const int KERNEL_HEIGHT = kernelH;
  const int KERNEL_WIDTH = kernelW;
  const int BLOCK_HEIGHT = 8;
  const int BLOCK_WIDTH = 4;  // 分块大小
  const int MALLOC_KERNEL_HEIGHT =
      KERNEL_HEIGHT % 2 == 0 ? KERNEL_HEIGHT : KERNEL_HEIGHT + 1;
  const int MALLOC_KERNEL_WIDTH =
      KERNEL_WIDTH % 2 == 0 ? KERNEL_WIDTH : KERNEL_WIDTH + 1;
  const int MALLOC_BLOCK_HEIGHT = (BLOCK_HEIGHT + KERNEL_HEIGHT) * 2;
  const int MALLOC_BLOCK_WIDTH = (BLOCK_WIDTH + KERNEL_WIDTH) * 2;
  const int MALLOC_TEMP_SIZE = outC * 4;
  int dim0_grid = (outW) / BLOCK_WIDTH * BLOCK_WIDTH;
  int dim1_grid = (outH) / BLOCK_HEIGHT * BLOCK_HEIGHT;
  ::sycl::range<2> dimGrid(dim0_grid / THREAD_WIDTH, dim1_grid / THREAD_HEIGHT);
  ::sycl::range<2> dimBlock(BLOCK_WIDTH / THREAD_WIDTH,
                            BLOCK_HEIGHT / THREAD_HEIGHT);

  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  queue->submit([&](sycl::handler &cgh) {
    auto in =
        input_buf->template get_access<::sycl::access::mode::read_write>(cgh);
    auto kernel =
        filter_buf->template get_access<::sycl::access::mode::read_write>(cgh);
    auto out =
        out_buf->template get_access<::sycl::access::mode::read_write>(cgh);
    sycl::local_accessor<float, 2> s_kernel(
        (::sycl::range<2>(MALLOC_KERNEL_HEIGHT, MALLOC_KERNEL_WIDTH)), cgh);
    sycl::local_accessor<float, 2> s_in(
        (::sycl::range<2>(MALLOC_BLOCK_HEIGHT, MALLOC_BLOCK_WIDTH)), cgh);
    // sycl::stream cout(10240, 32, cgh);
    cgh.parallel_for<class direct_conv_fp32>(
        ::sycl::nd_range<2>((dimGrid), (dimBlock)),
        [=](::sycl::nd_item<2> item) {
          int block_row = item.get_group(1);
          int block_col = item.get_group(0);
          int thread_row = item.get_local_id(1);
          int thread_col = item.get_local_id(0);
          int threadH = BLOCK_HEIGHT;
          int threadW = BLOCK_WIDTH;  // 线程网格范围
          int thread_num_per_block = threadH * threadW;
          int tid = thread_row * threadW + thread_col;
          // 分块边界 boundary是限制正常范围 edge是需要特殊处理的范围
          int row_boundary = outH / BLOCK_HEIGHT - 1;
          int col_boundary = outW / BLOCK_WIDTH - 1;
          int row_edge = outH % BLOCK_HEIGHT;
          int col_edge = outW % BLOCK_WIDTH;
          // 线程计算值暂存区大小 动态分配不是很方便 需要在外部分配并带进来
          // 一般取单个计算元素和oc之积的2倍即可 因为block比较小
          const int temp_size = MALLOC_TEMP_SIZE;

          float load_reg[4];

          int begin_pos =
              block_row * BLOCK_HEIGHT * inW + block_col * BLOCK_WIDTH;

          int single_trans_ele_num = 4;  // 线程一次转移的数据数
          int cur_in_block_height =
              BLOCK_HEIGHT + KERNEL_HEIGHT - 1;  // 读入in的block height
          int cur_in_block_width =
              BLOCK_WIDTH + KERNEL_WIDTH - 1;  // 读入in的block width
          int in_tile_thread_per_row;  // 以tile为单位转移数据，一行需要的thread
          int in_tile_row_start;       // tile的行起始位置
          int in_tile_col;             // tile的列
          int in_tile_row_stride;      // tile行跨度

          // 修正边缘block尺寸
          if (block_row == row_boundary) {
            cur_in_block_height = BLOCK_HEIGHT + row_edge + kernelH - 1;
          }
          if (block_col == col_boundary) {
            cur_in_block_width = BLOCK_WIDTH + col_edge + kernelW - 1;
          }

          in_tile_thread_per_row = cur_in_block_width / single_trans_ele_num;
          in_tile_row_start = tid / in_tile_thread_per_row;
          in_tile_col = tid % in_tile_thread_per_row * single_trans_ele_num;
          in_tile_row_stride = thread_num_per_block / in_tile_thread_per_row;

          // 下方都是读取第一个channel的数据
          // 按行读取 每行令线程以tile为单位读取
          // tile大小目前为single_trans_ele_num，余量特殊处理
          for (int i = 0; i < cur_in_block_height &&
                          in_tile_row_start < cur_in_block_height;
               i += in_tile_row_stride) {
            // if (block_row == 0 && block_col == 0)
            // {
            //     printf("%d (%d %d) %d %d\n", tid, in_tile_row_start + i,
            //     in_tile_col, cur_in_block_height, cur_in_block_width);
            // }
            FETCH_FLOAT4(load_reg[0]) =
                FETCH_FLOAT4(in[begin_pos + OFFSET(in_tile_row_start + i,
                                                   in_tile_col, inW)]);
            s_in[in_tile_row_start + i][in_tile_col] = load_reg[0];
            s_in[in_tile_row_start + i][in_tile_col + 1] = load_reg[1];
            s_in[in_tile_row_start + i][in_tile_col + 2] = load_reg[2];
            s_in[in_tile_row_start + i][in_tile_col + 3] = load_reg[3];
            // 余量不足一次转移数
            if (in_tile_col + 2 * single_trans_ele_num > cur_in_block_width &&
                cur_in_block_width > in_tile_col + 1 * single_trans_ele_num) {
              for (int j = in_tile_col + 1 * single_trans_ele_num;
                   j < cur_in_block_width; j++) {
                s_in[in_tile_row_start + i][j] =
                    in[begin_pos + OFFSET(in_tile_row_start + i, j, inW)];
              }
            }
          }

          // 读取第一个kernel的数据
          if (thread_row >= 0 && thread_row < KERNEL_HEIGHT &&
              thread_col == 0) {
            for (int j = 0; j < KERNEL_WIDTH; j++) {
              s_kernel[thread_row][j] =
                  kernel[OFFSET(thread_row, j, KERNEL_WIDTH)];
            }
          }

          item.barrier();

          // 逐个channel计算 一个线程负责block中的一个元素计算
          // 修正out block的大小
          int cur_out_block_height = BLOCK_HEIGHT,  // 输出block height
              cur_out_block_width = BLOCK_WIDTH,    // 输出block width
              single_calculate_num = 1,  // 线程一次负责计算的元素数目
              out_tile_thread_per_row,   // block按tile划分需要的线程数目
              out_tile_row_start,        // tile的行起始位置
              out_tile_col,              // tile的列起始位置
              out_tile_row_stride;       // tile行跨度
          if (block_row == row_boundary) {
            cur_out_block_height = BLOCK_HEIGHT + row_edge;
          }
          if (block_col == col_boundary) {
            cur_out_block_width = BLOCK_WIDTH + col_edge;
          }

          out_tile_thread_per_row = cur_out_block_width / single_calculate_num;
          out_tile_row_start = tid / out_tile_thread_per_row;
          out_tile_col = tid % out_tile_thread_per_row * single_calculate_num;
          out_tile_row_stride = thread_num_per_block / out_tile_thread_per_row;

          float val[12] = {0.0f};  // 存储累积和 避免多次读取GMEM
          for (int i = 0; i < temp_size; i++) val[i] = 0.0f;

          int out_pos, temp_pos;

          for (int oc = 0; oc < outC; oc++) {
            for (int ic = 0; ic < inC; ic++) {
              // i,j 是相当于当前block起始位置而言
              // 每个线程负责一个tile，元素数>线程数会进行轮替，会有少部分的重叠区域，代价不大（只要width不大）
              // 用ic的每个block去对oc的kernel进行计算
              for (int i = 0; i < cur_out_block_height &&
                              (out_tile_row_start + i) < cur_out_block_height;
                   i += out_tile_row_stride) {
                for (int j = 0; j < single_calculate_num; j++) {
                  // 计算线程负责的元素 同一个oc的缓存顺序排列
                  // 不同oc偏移一个cur_out_block_height / out_tile_row_stride +
                  // 1的位置
                  temp_pos =
                      i / out_tile_row_stride + j +
                      oc * (cur_out_block_height / out_tile_row_stride + 1);
                  // 更换的是SMEM中的内容，相对位置不变
                  for (int ii = 0; ii < KERNEL_HEIGHT; ii++) {
                    for (int jj = 0; jj < KERNEL_WIDTH; jj++) {
                      val[temp_pos] += s_in[out_tile_row_start + i + ii]
                                           [out_tile_col + j + jj] *
                                       s_kernel[ii][jj];
                    }
                  }
                }
              }
              // 读取下一个in channel和对应kernel的数据
              if (ic + 1 < inC) {
                for (int i = 0; i < cur_in_block_height &&
                                in_tile_row_start < cur_in_block_height;
                     i += in_tile_row_stride) {
                  FETCH_FLOAT4(load_reg[0]) = FETCH_FLOAT4(
                      in[begin_pos + (ic + 1) * inH * inW +
                         OFFSET(in_tile_row_start + i, in_tile_col, inW)]);
                  s_in[in_tile_row_start + i][in_tile_col] = load_reg[0];
                  s_in[in_tile_row_start + i][in_tile_col + 1] = load_reg[1];
                  s_in[in_tile_row_start + i][in_tile_col + 2] = load_reg[2];
                  s_in[in_tile_row_start + i][in_tile_col + 3] = load_reg[3];
                  // 余量不足一次转移数
                  if (in_tile_col + 2 * single_trans_ele_num >
                          cur_in_block_width &&
                      cur_in_block_width >
                          in_tile_col + 1 * single_trans_ele_num) {
                    for (int j = in_tile_col + 1 * single_trans_ele_num;
                         j < cur_in_block_width; j++) {
                      s_in[in_tile_row_start + i][j] =
                          in[begin_pos + (ic + 1) * inH * inW +
                             OFFSET(in_tile_row_start + i, j, inW)];
                    }
                  }
                }
                if (thread_row >= 0 && thread_row < KERNEL_HEIGHT &&
                    thread_col == 0) {
                  for (int j = 0; j < KERNEL_WIDTH; j++) {
                    s_kernel[thread_row][j] =
                        kernel[(oc * inC + ic + 1) * kernelH * kernelW +
                               OFFSET(thread_row, j, KERNEL_WIDTH)];
                  }
                }
              }

              item.barrier();
              // 验证数据转移
              // if (ic + 1 < inC)
              //     if (block_row == 2 && block_col == 2 && thread_row == 0 &&
              //     thread_col == 0) // 16 8
              //     {
              //         for (int i = 0; i < cur_in_block_height; i++)
              //         {
              //             for (int j = 0; j < cur_in_block_width; j++)
              //             {
              //                 printf("(%d %d) %.2f|%.2f\n", i, j, s_in[i][j],
              //                 in[begin_pos + (ic + 1) * inH * inW + OFFSET(i,
              //                 j, inW)]);
              //             }
              //         }
              //     }
            }
            // 读取下一个kernel channel数据
            if (oc + 1 < outC) {
              if (thread_row >= 0 && thread_row < KERNEL_HEIGHT &&
                  thread_col == 0) {
                for (int j = 0; j < KERNEL_WIDTH; j++) {
                  s_kernel[thread_row][j] =
                      kernel[(oc + 1) * inC * kernelH * kernelW +
                             OFFSET(thread_row, j, KERNEL_WIDTH)];
                }
              }
            }
            item.barrier();
            // 写回 利用线程id计算写回位置
            int i = 0, j = 0;
            while (i < cur_out_block_height &&
                   (out_tile_row_start + i) < cur_out_block_height) {
              while (j < single_calculate_num) {
                out_pos =
                    oc * outH * outW + block_row * BLOCK_HEIGHT * outW +
                    block_col * BLOCK_WIDTH +
                    OFFSET(out_tile_row_start + i, out_tile_col + j, outW);
                temp_pos =
                    i / out_tile_row_stride + j +
                    oc * (cur_out_block_height / out_tile_row_stride + 1);
                // if (tid == 0 && block_row == 0 && block_col == 0)
                // {
                //     printf("%d %d-(%d %d) %d %d\n", i, j, out_tile_row_start
                //     + i, out_tile_col + j,
                //            temp_pos, out_pos);
                // }
                out[out_pos] = val[temp_pos];
                j++;
              }
              i += out_tile_row_stride;
              j = 0;
            }
            // 读取下一个in channel数据
            for (int i = 0; i < cur_in_block_height &&
                            in_tile_row_start < cur_in_block_height;
                 i += in_tile_row_stride) {
              // if (block_row == 0 && block_col == 0)
              // {
              //     printf("%d (%d %d) %d %d\n", tid, in_tile_row_start + i,
              //     in_tile_col, cur_in_block_height, cur_in_block_width);
              // }
              FETCH_FLOAT4(load_reg[0]) =
                  FETCH_FLOAT4(in[begin_pos + OFFSET(in_tile_row_start + i,
                                                     in_tile_col, inW)]);
              s_in[in_tile_row_start + i][in_tile_col] = load_reg[0];
              s_in[in_tile_row_start + i][in_tile_col + 1] = load_reg[1];
              s_in[in_tile_row_start + i][in_tile_col + 2] = load_reg[2];
              s_in[in_tile_row_start + i][in_tile_col + 3] = load_reg[3];
              // 余量不足一次转移数
              if (in_tile_col + 2 * single_trans_ele_num > cur_in_block_width &&
                  cur_in_block_width > in_tile_col + 1 * single_trans_ele_num) {
                for (int j = in_tile_col + 1 * single_trans_ele_num;
                     j < cur_in_block_width; j++) {
                  s_in[in_tile_row_start + i][j] =
                      in[begin_pos + OFFSET(in_tile_row_start + i, j, inW)];
                }
              }
            }
          }
        });
  });
}

void direct_conv_fp32_new(xhcl::handle &handle,
                          ::sycl::buffer<float> *input_buf,
                          ::sycl::buffer<float> *filter_buf,
                          ::sycl::buffer<float> *out_buf,
                          xhcl::cnn::conv_params &params, void *alpha,
                          void *beta) {
  DEBUG("sycl direct_conv_fp32_new use tensor!\n");
  const int N = params.n;
  const int IC = params.c_in;
  const int H = params.in_h;
  const int W = params.in_w;
  const int OC = params.c_out;
  const int K_C = params.k_c;
  const int K = params.k_h;
  const int kernelW = params.k_w;
  const int OH = params.out_h;
  const int OW = params.out_w;
  const int stride_h = params.h_stride;
  const int stride_w = params.w_stride;
  const int pad_h = params.h_pad;
  const int pad_w = params.w_pad;

  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  auto dev = queue->get_device();
  size_t max_wg_size =
      dev.get_info<::sycl::info::device::max_work_group_size>();

  constexpr int w_tile = 16;
  constexpr int h_tile = 16;
  int total_tile = w_tile * h_tile;
  int block_size = std::min<int>(total_tile, max_wg_size);
  int GH = (OH + h_tile - 1) / h_tile * h_tile;
  int GW = (OW + w_tile - 1) / w_tile * w_tile;

  ::sycl::range<3> global(N * OC, GH, GW);
  ::sycl::range<3> local(1, h_tile, w_tile);

  const int s_kernel_tile = K % 2 == 0 ? K : K + 1;
  queue->submit([&](sycl::handler &cgh) {
    auto input =
        input_buf->template get_access<::sycl::access::mode::read>(cgh);
    auto filter =
        filter_buf->template get_access<::sycl::access::mode::read>(cgh);
    auto output =
        out_buf->template get_access<::sycl::access::mode::write>(cgh);
    // sycl::local_accessor<float, 1> local_weights(
    //     (::sycl::range<1>(K_C * s_kernel_tile * s_kernel_tile)), cgh);
    // sycl::stream cout(10240, 1024, cgh);
    cgh.parallel_for<class direct_conv_fp32_new>(
        ::sycl::nd_range<3>(global, local), [=](::sycl::nd_item<3> item) {
          int n = item.get_global_id(0) / OC;
          int oc = item.get_global_id(0) % OC;
          int h_out = item.get_global_id(1);
          int w_out = item.get_global_id(2);

          if (n >= N || oc >= OC || h_out >= OH || w_out >= OW) return;

          float sum = 0.0f;

          size_t out_idx = ((n * OC + oc) * OH + h_out) * OW + w_out;
          // 遍历所有输入通道
          if (K_C == 1) {
            // 遍历过滤器空间维度
            for (int kh = 0; kh < K; ++kh) {
              for (int kw = 0; kw < K; ++kw) {
                int h_in = h_out * stride_h - pad_h + kh;
                int w_in = w_out * stride_w - pad_w + kw;
                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < H) {
                  size_t in_idx = ((n * IC + oc) * H + h_in) * W + w_in;
                  size_t flt_idx = oc * K * K + kh * K + kw;
                  sum += input[in_idx] * filter[flt_idx];
                }
              }
            }
          } else {
            for (int ic = 0; ic < IC; ++ic) {
              // 遍历过滤器空间维度
              for (int kh = 0; kh < K; ++kh) {
                for (int kw = 0; kw < K; ++kw) {
                  int h_in = h_out * stride_h - pad_h + kh;
                  int w_in = w_out * stride_w - pad_w + kw;
                  if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < H) {
                    size_t in_idx = ((n * IC + ic) * H + h_in) * W + w_in;
                    size_t flt_idx = oc * IC * K * K + ic * K * K + kh * K + kw;
                    sum += input[in_idx] * filter[flt_idx];
                  }
                }
              }
            }
          }
          output[out_idx] = sum;
        });
  });
}

}  // namespace cnn_base
}  // namespace cnn
}  // namespace xhcl

#endif  //   __SYCL_DIRECT_CONV_FP32_IMPL_CPP__
