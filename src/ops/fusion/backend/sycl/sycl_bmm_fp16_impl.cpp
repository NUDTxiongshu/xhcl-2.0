#ifndef __SYCL_BMM_FP16_IMPL_CPP__
#define __SYCL_BMM_FP16_IMPL_CPP__

#include "sycl_fusion_impl.hpp"

namespace xhcl {
namespace ops {
namespace fusion_base {

void bmm_forward_fp16_more(::sycl::queue *queue,
                           ::sycl::buffer<::sycl::half> *input0,
                           ::sycl::buffer<::sycl::half> *input1,
                           ::sycl::buffer<::sycl::half> *output,
                           xhcl::dims input0_shape,
                           xhcl::dims input1_shape) {
  auto B = input0_shape[0];
  auto M = input0_shape[2];
  auto K = input0_shape[3];
  auto N = input1_shape[3];
  const int A_size = M * K;
  const int B_size = K * N;
  const int BLOCK_SIZE_M = 128;
  const int BLOCK_SIZE_K = 8;
  const int BLOCK_SIZE_N = 128;
  const int THREAD_SIZE_X = 8;
  const int THREAD_SIZE_Y = 8;
  const int N_group_size = BLOCK_SIZE_N / THREAD_SIZE_X;
  const int M_group_size = BLOCK_SIZE_M / THREAD_SIZE_Y;
  const int N_BLOCKING_NUM = (N + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N;
  const int M_BLOCKING_NUM = (M + BLOCK_SIZE_M - 1) / BLOCK_SIZE_M;
  const ::sycl::half zero = static_cast<::sycl::half>(0.0f);
  auto dimBlock = ::sycl::range<2>(N_group_size, M_group_size);
  auto dimGrid = ::sycl::range<2>(N_BLOCKING_NUM * N_group_size,
                                  B * M_BLOCKING_NUM * M_group_size);

  // the threads number in Block of X,Y
  const int THREAD_X_PER_BLOCK = BLOCK_SIZE_N / THREAD_SIZE_X;
  const int THREAD_Y_PER_BLOCK = BLOCK_SIZE_M / THREAD_SIZE_Y;
  const int THREAD_NUM_PER_BLOCK = THREAD_X_PER_BLOCK * THREAD_Y_PER_BLOCK;

  const int ldg_num_a =
      BLOCK_SIZE_M * BLOCK_SIZE_K / (THREAD_NUM_PER_BLOCK * 4);
  const int ldg_num_b =
      BLOCK_SIZE_K * BLOCK_SIZE_N / (THREAD_NUM_PER_BLOCK * 4);

  // threads number in one row
  const int A_TILE_THREAD_PER_ROW = BLOCK_SIZE_K / 4;
  const int B_TILE_THREAD_PER_ROW = BLOCK_SIZE_N / 4;

  // row stride that thread uses to load multiple rows of a tile
  const int A_TILE_ROW_STRIDE = THREAD_NUM_PER_BLOCK / A_TILE_THREAD_PER_ROW;
  const int B_TILE_ROW_STRIDE = THREAD_NUM_PER_BLOCK / B_TILE_THREAD_PER_ROW;
  queue->submit([&](::sycl::handler &cgh) {
    auto input0_device =
        input0->template get_access<::sycl::access::mode::read_write>(cgh);
    auto input1_device =
        input1->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_device =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    // shared memory
    //   ::sycl::stream out(1024, 256, cgh);
    ::sycl::local_accessor<::sycl::half, 3> As(
        (::sycl::range<3>(2, BLOCK_SIZE_K, BLOCK_SIZE_M)), cgh);
    ::sycl::local_accessor<::sycl::half, 3> Bs(
        (::sycl::range<3>(2, BLOCK_SIZE_K, BLOCK_SIZE_N)), cgh);
    cgh.parallel_for<class bmm_no_aligned_fp16>(
        ::sycl::nd_range<2>(dimGrid, dimBlock), [=](::sycl::nd_item<2> item) {
          int bx = item.get_group(0);
          int by = item.get_group(1);

          int batch_num = by / M_BLOCKING_NUM;
          int my = by % M_BLOCKING_NUM;  // 矩阵中block的纵坐标

          int tx = item.get_local_id(1);
          int ty = item.get_local_id(0);

          // thread id in cur Block
          const int tid = ty * THREAD_X_PER_BLOCK + tx;

          // registers for C
          float accum[THREAD_SIZE_Y][THREAD_SIZE_X];
// #pragma unroll
          for (int i = 0; i < THREAD_SIZE_Y; i++) {
// #pragma unroll
            for (int j = 0; j < THREAD_SIZE_X; j++) {
              accum[i][j] = 0.0;
            }
          }
          // registers for A and B
          ::sycl::half frag_a[2][THREAD_SIZE_Y];
          ::sycl::half frag_b[2][THREAD_SIZE_X];
          // registers load global memory
          ::sycl::half ldg_a_reg[4 * ldg_num_a];
          ::sycl::half ldg_b_reg[4 * ldg_num_b];

          // row number and col number that needs to be loaded by this
          // thread
          const int A_TILE_ROW_START = tid / A_TILE_THREAD_PER_ROW;
          const int B_TILE_ROW_START = tid / B_TILE_THREAD_PER_ROW;

          const int A_TILE_COL = tid % A_TILE_THREAD_PER_ROW * 4;
          const int B_TILE_COL = tid % B_TILE_THREAD_PER_ROW * 4;

          const int A_base_idx = (batch_num * M + BLOCK_SIZE_M * my) * K;
          // (BLOCK_SIZE_M * by) * K;
          const int B_base_idx = batch_num * N * K + BLOCK_SIZE_N * bx;

          // load index of the tile
          const int warp_id = tid / 32;
          const int lane_id = tid % 32;

          const int a_tile_index =
              warp_id / 2 * 16 + lane_id / 8 * 4;  // warp_id * 8 + (lane_id /
                                                   // 16)*4; // (warp_id/4)*32 +
                                                   // ((lane_id%16)/2)*4;
          const int b_tile_index =
              warp_id % 2 * 32 +
              lane_id % 8 * 4;  // (lane_id % 16) * 4; // (warp_id%4)*16
                                // + (lane_id/16)*8
                                // + (lane_id%2)*4;
// transfer first tile from global mem to shared mem
//  load A from global memory to shared memory
// #pragma unroll
          for (int i = 0; i < BLOCK_SIZE_M; i += A_TILE_ROW_STRIDE) {
            int ldg_index = i / A_TILE_ROW_STRIDE * 4;
            int A_offset =
                A_base_idx + OFFSET(A_TILE_ROW_START + i, A_TILE_COL, K);
            int A_row = BLOCK_SIZE_M * my + A_TILE_ROW_START + i;
            ldg_a_reg[ldg_index] = (A_row < M && A_TILE_COL < K)
                                       ? (input0_device[A_offset])
                                       : zero;
            ldg_a_reg[ldg_index + 1] = (A_row < M && A_TILE_COL + 1 < K)
                                           ? (input0_device[A_offset + 1])
                                           : zero;
            ldg_a_reg[ldg_index + 2] = (A_row < M && A_TILE_COL + 2 < K)
                                           ? (input0_device[A_offset + 2])
                                           : zero;
            ldg_a_reg[ldg_index + 3] = (A_row < M && A_TILE_COL + 3 < K)
                                           ? (input0_device[A_offset + 3])
                                           : zero;

            As[0][A_TILE_COL][A_TILE_ROW_START + i] = ldg_a_reg[ldg_index];
            As[0][A_TILE_COL + 1][A_TILE_ROW_START + i] =
                ldg_a_reg[ldg_index + 1];
            As[0][A_TILE_COL + 2][A_TILE_ROW_START + i] =
                ldg_a_reg[ldg_index + 2];
            As[0][A_TILE_COL + 3][A_TILE_ROW_START + i] =
                ldg_a_reg[ldg_index + 3];
          }
// load B from global memory to shared memory
// #pragma unroll
          for (int i = 0; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {
            int B_row = B_TILE_ROW_START + i;
            int B_offset = B_base_idx + OFFSET(B_row, B_TILE_COL, N);
            int B_col = BLOCK_SIZE_N * bx + B_TILE_COL;
            Bs[0][B_row][B_TILE_COL] =
                (B_row < K && B_col < N) ? (input1_device[B_offset]) : zero;
            Bs[0][B_row][B_TILE_COL + 1] = (B_row < K && B_col + 1 < N)
                                               ? (input1_device[B_offset + 1])
                                               : zero;
            Bs[0][B_row][B_TILE_COL + 2] = (B_row < K && B_col + 2 < N)
                                               ? (input1_device[B_offset + 2])
                                               : zero;
            Bs[0][B_row][B_TILE_COL + 3] = (B_row < K && B_col + 3 < N)
                                               ? (input1_device[B_offset + 3])
                                               : zero;
          }
          item.barrier();

          // load A from shared memory to register
          FETCH_HALF4(frag_a[0][0]) = FETCH_HALF4(As[0][0][a_tile_index]);

          FETCH_HALF4(frag_a[0][4]) = FETCH_HALF4(As[0][0][a_tile_index + 64]);

          // load B from shared memory to register
          FETCH_HALF4(frag_b[0][0]) = FETCH_HALF4(Bs[0][0][b_tile_index]);
          FETCH_HALF4(frag_b[0][4]) = FETCH_HALF4(Bs[0][0][b_tile_index + 64]);

          int write_stage_idx = 1;
          int tile_idx = 0;
          do {
            // next tile index
            tile_idx += BLOCK_SIZE_K;
            // load next tile from global mem
            if (tile_idx < K) {
// #pragma unroll
              for (int i = 0; i < BLOCK_SIZE_M; i += A_TILE_ROW_STRIDE) {
                int ldg_index = i / A_TILE_ROW_STRIDE * 4;
                int A_row = BLOCK_SIZE_M * my + A_TILE_ROW_START + i;
                int A_offset = A_base_idx + OFFSET(A_TILE_ROW_START + i,
                                                   A_TILE_COL + tile_idx, K);
                ldg_a_reg[ldg_index] = (A_row < M && A_TILE_COL + tile_idx < K)
                                           ? (input0_device[A_offset])
                                           : zero;
                ldg_a_reg[ldg_index + 1] =
                    (A_row < M && A_TILE_COL + tile_idx + 1 < K)
                        ? (input0_device[A_offset + 1])
                        : zero;
                ldg_a_reg[ldg_index + 2] =
                    (A_row < M && A_TILE_COL + tile_idx + 2 < K)
                        ? (input0_device[A_offset + 2])
                        : zero;
                ldg_a_reg[ldg_index + 3] =
                    (A_row < M && A_TILE_COL + tile_idx + 3 < K)
                        ? (input0_device[A_offset + 3])
                        : zero;
              }
// #pragma unroll
              for (int i = 0; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {
                int ldg_index = i / B_TILE_ROW_STRIDE * 4;
                int B_row = tile_idx + B_TILE_ROW_START + i;
                int B_offset = B_base_idx + OFFSET(B_row, B_TILE_COL, N);
                int B_col = BLOCK_SIZE_N * bx + B_TILE_COL;
                ldg_b_reg[ldg_index] =
                    (B_row < K && B_col < N) ? (input1_device[B_offset]) : zero;
                ldg_b_reg[ldg_index + 1] = (B_row < K && B_col + 1 < N)
                                               ? (input1_device[B_offset + 1])
                                               : zero;
                ldg_b_reg[ldg_index + 2] = (B_row < K && B_col + 2 < N)
                                               ? (input1_device[B_offset + 2])
                                               : zero;
                ldg_b_reg[ldg_index + 3] = (B_row < K && B_col + 3 < N)
                                               ? (input1_device[B_offset + 3])
                                               : zero;
              }
            }

            int load_stage_idx = write_stage_idx ^ 1;

// #pragma unroll
            for (int j = 0; j < BLOCK_SIZE_K - 1; ++j) {
              // load next tile from shared mem to register
              // load A from shared memory to register
              FETCH_HALF4(frag_a[(j + 1) % 2][0]) =
                  FETCH_HALF4(As[load_stage_idx][(j + 1)][a_tile_index]);
              FETCH_HALF4(frag_a[(j + 1) % 2][4]) =
                  FETCH_HALF4(As[load_stage_idx][(j + 1)][a_tile_index + 64]);
              // load B from shared memory to register
              FETCH_HALF4(frag_b[(j + 1) % 2][0]) =
                  FETCH_HALF4(Bs[load_stage_idx][(j + 1)][b_tile_index]);
              FETCH_HALF4(frag_b[(j + 1) % 2][4]) =
                  FETCH_HALF4(Bs[load_stage_idx][(j + 1)][b_tile_index + 64]);
// compute C THREAD_SIZE_X x THREAD_SIZE_Y
// #pragma unroll
              for (int thread_y = 0; thread_y < THREAD_SIZE_Y; ++thread_y) {
// #pragma unroll
                for (int thread_x = 0; thread_x < THREAD_SIZE_X; ++thread_x) {
                  accum[thread_y][thread_x] +=
                      static_cast<float>(frag_a[j % 2][thread_y]) *
                      static_cast<float>(frag_b[j % 2][thread_x]);
                }
              }
            }

            if (tile_idx < K) {
// load A from global memory to shared memory
// #pragma unroll
              for (int i = 0; i < BLOCK_SIZE_M; i += A_TILE_ROW_STRIDE) {
                int ldg_index = i / A_TILE_ROW_STRIDE * 4;
                As[write_stage_idx][A_TILE_COL][A_TILE_ROW_START + i] =
                    ldg_a_reg[ldg_index];
                As[write_stage_idx][A_TILE_COL + 1][A_TILE_ROW_START + i] =
                    ldg_a_reg[ldg_index + 1];
                As[write_stage_idx][A_TILE_COL + 2][A_TILE_ROW_START + i] =
                    ldg_a_reg[ldg_index + 2];
                As[write_stage_idx][A_TILE_COL + 3][A_TILE_ROW_START + i] =
                    ldg_a_reg[ldg_index + 3];
              }
// load B from global memory to shared memory
// #pragma unroll
              for (int i = 0; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {
                int ldg_index = i / B_TILE_ROW_STRIDE * 4;
                FETCH_HALF4(
                    Bs[write_stage_idx][B_TILE_ROW_START + i][B_TILE_COL]) =
                    FETCH_HALF4(ldg_b_reg[ldg_index]);
              }
              // use double buffer, only need one sync
              item.barrier();
              // switch
              write_stage_idx ^= 1;
            }

            // load first tile from shared mem to register of next iter
            // load A from shared memory to register
            FETCH_HALF4(frag_a[0][0]) =
                FETCH_HALF4(As[load_stage_idx ^ 1][0][a_tile_index]);
            FETCH_HALF4(frag_a[0][4]) =
                FETCH_HALF4(As[load_stage_idx ^ 1][0][a_tile_index + 64]);
            // load B from shared memory to register
            FETCH_HALF4(frag_b[0][0]) =
                FETCH_HALF4(Bs[load_stage_idx ^ 1][0][b_tile_index]);
            FETCH_HALF4(frag_b[0][4]) =
                FETCH_HALF4(Bs[load_stage_idx ^ 1][0][b_tile_index + 64]);
// compute C THREAD_SIZE_X x THREAD_SIZE_Y
// #pragma unroll
            for (int thread_y = 0; thread_y < THREAD_SIZE_Y; ++thread_y) {
// #pragma unroll
              for (int thread_x = 0; thread_x < THREAD_SIZE_X; ++thread_x) {
                accum[thread_y][thread_x] +=
                    static_cast<float>(frag_a[1][thread_y]) *
                    static_cast<float>(frag_b[1][thread_x]);
              }
            }
          } while (tile_idx < K);
          const int c_block_row = a_tile_index;
          const int c_block_col = b_tile_index;
          // store C00 block
          for (int i = 0; i < 4; i++) {
            int output_row = BLOCK_SIZE_M * my + c_block_row + i;
            int output_col = BLOCK_SIZE_N * bx + c_block_col;
            int output_offset =
                OFFSET(batch_num * M + output_row, output_col, N);
            if (output_row < M && output_col < N)
              output_device[output_offset] =
                  static_cast<::sycl::half>(accum[i][0]);
            if (output_row < M && output_col + 1 < N)
              output_device[output_offset + 1] =
                  static_cast<::sycl::half>(accum[i][1]);
            if (output_row < M && output_col + 2 < N)
              output_device[output_offset + 2] =
                  static_cast<::sycl::half>(accum[i][2]);
            if (output_row < M && output_col + 3 < N)
              output_device[output_offset + 3] =
                  static_cast<::sycl::half>(accum[i][3]);
          }
          // store C01 block
          for (int i = 0; i < 4; i++) {
            int output_row = BLOCK_SIZE_M * my + c_block_row + i;
            int output_col = BLOCK_SIZE_N * bx + c_block_col + 64;
            int output_offset =
                OFFSET(batch_num * M + output_row, output_col, N);
            if (output_row < M && output_col < N)
              output_device[output_offset] =
                  static_cast<::sycl::half>(accum[i][4]);
            if (output_row < M && output_col + 1 < N)
              output_device[output_offset + 1] =
                  static_cast<::sycl::half>(accum[i][5]);
            if (output_row < M && output_col + 2 < N)
              output_device[output_offset + 2] =
                  static_cast<::sycl::half>(accum[i][6]);
            if (output_row < M && output_col + 3 < N)
              output_device[output_offset + 3] =
                  static_cast<::sycl::half>(accum[i][7]);
          }
          // store C10 block
          for (int i = 0; i < 4; i++) {
            int output_row = BLOCK_SIZE_M * my + c_block_row + 64 + i;
            int output_col = BLOCK_SIZE_N * bx + c_block_col;
            int output_offset =
                OFFSET(batch_num * M + output_row, output_col, N);
            if (output_row < M && output_col < N)
              output_device[output_offset] =
                  static_cast<::sycl::half>(accum[i + 4][0]);
            if (output_row < M && output_col + 1 < N)
              output_device[output_offset + 1] =
                  static_cast<::sycl::half>(accum[i + 4][1]);
            if (output_row < M && output_col + 2 < N)
              output_device[output_offset + 2] =
                  static_cast<::sycl::half>(accum[i + 4][2]);
            if (output_row < M && output_col + 3 < N)
              output_device[output_offset + 3] =
                  static_cast<::sycl::half>(accum[i + 4][3]);
          }
          // store C11 block
          for (int i = 0; i < 4; i++) {
            int output_row = BLOCK_SIZE_M * my + c_block_row + 64 + i;
            int output_col = BLOCK_SIZE_N * bx + c_block_col + 64;
            int output_offset =
                OFFSET(batch_num * M + output_row, output_col, N);
            if (output_row < M && output_col < N)
              output_device[output_offset] =
                  static_cast<::sycl::half>(accum[i + 4][4]);
            if (output_row < M && output_col + 1 < N)
              output_device[output_offset + 1] =
                  static_cast<::sycl::half>(accum[i + 4][5]);
            if (output_row < M && output_col + 2 < N)
              output_device[output_offset + 2] =
                  static_cast<::sycl::half>(accum[i + 4][6]);
            if (output_row < M && output_col + 3 < N)
              output_device[output_offset + 3] =
                  static_cast<::sycl::half>(accum[i + 4][7]);
          }
        });
  });
}
void bmm_forward_fp16_less(::sycl::queue *queue,
                           ::sycl::buffer<::sycl::half> *input0,
                           ::sycl::buffer<::sycl::half> *input1,
                           ::sycl::buffer<::sycl::half> *output,
                           xhcl::dims input0_shape,
                           xhcl::dims input1_shape) {
  auto B = input0_shape[0];
  auto M = input0_shape[2];
  auto K = input0_shape[3];
  auto N = input1_shape[3];
  const int A_size = M * K;
  const int B_size = K * N;
  ::sycl::range<2> dimBlock = ::sycl::range<2>(M, N);
  ::sycl::range<2> dimGrid = ::sycl::range<2>(M, B * N);
  // size_t max_work_group_size =
  //     queue->get_device()
  //         .get_info<::sycl::info::device::max_work_group_size>();
  queue->submit([&](::sycl::handler &cgh) {
    // shared memory
    // ::sycl::local_accessor<float, 3> As(
    //     (::sycl::range<3>(2, BLOCK_SIZE_K, BLOCK_SIZE_M)), cgh);
    // ::sycl::local_accessor<float, 3> Bs(
    //     (::sycl::range<3>(2, BLOCK_SIZE_K, BLOCK_SIZE_N)), cgh);
    // ::sycl::stream out(1024, 256, cgh);
    auto input0_device =
        input0->template get_access<::sycl::access::mode::read_write>(cgh);
    auto input1_device =
        input1->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_device =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class bmm_less_fp16>(
        ::sycl::nd_range<2>(dimGrid, dimBlock), [=](::sycl::nd_item<2> item) {
          int group_id = item.get_group(1);
          int tx = item.get_local_id(0);
          int ty = item.get_local_id(1);
// #pragma unroll
          for (int x = tx; x < M; x += dimBlock[0]) {
// #pragma unroll
            for (int y = ty; y < N; y += dimBlock[1]) {
              float sum = 0.0f;
              float A_data = 0.0f;
              float B_data = 0.0f;
// #pragma unroll
              for (int k = 0; k < K; ++k) {
                A_data = static_cast<float>(
                    input0_device[((group_id * M) + x) * K + k]);
                B_data = static_cast<float>(
                    input1_device[((group_id * K) + k) * N + y]);
                sum += A_data * B_data;
              }
              output_device[((group_id * M) + x) * N + y] =
                  static_cast<::sycl::half>(sum);
            }
          }
        });
  });
}

void bmm_forward_fp16(xhcl::handle &handle,
                      ::sycl::buffer<::sycl::half> *input0,
                      ::sycl::buffer<::sycl::half> *input1,
                      ::sycl::buffer<::sycl::half> *output,
                      xhcl::dims input0_shape, xhcl::dims input1_shape) {
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  auto B = input0_shape[0];
  auto M = input0_shape[2];
  auto K = input0_shape[3];
  auto N = input1_shape[3];
  //   if (N_BLOCKING_NUM * M_BLOCKING_NUM > 1) {
  if (M * N > 1024) {
    bmm_forward_fp16_more(queue, input0, input1, output, input0_shape,
                          input1_shape);
  } else {
    bmm_forward_fp16_less(queue, input0, input1, output, input0_shape,
                          input1_shape);
  }
}
}  // namespace fusion_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_BMM_FP16_IMPL_CPP__
