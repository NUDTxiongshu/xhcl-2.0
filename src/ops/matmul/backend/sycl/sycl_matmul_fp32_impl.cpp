#ifndef __SYCL_MATMUL_FP32_IMPL_CPP__
#define __SYCL_MATMUL_FP32_IMPL_CPP__

#include "sycl_matmul_impl.hpp"

namespace xhcl {
namespace ops {
namespace matmul_base {

void matmul_fp32_align(::sycl::queue *queue, ::sycl::buffer<float> *A_buf,
                       ::sycl::buffer<float> *B_buf,
                       ::sycl::buffer<float> *C_buf, int M, int N, int K,
                       void *alpha0, void *alpha1, void *beta) {
  const int A_size = M * K;
  const int B_size = K * N;
  float alpha_t = 1.0f, beta_t = 0.0f;
  if (alpha0 != nullptr) {
    alpha_t = *static_cast<float *>(alpha0);
    beta_t = *static_cast<float *>(beta);
  }
  const int BLOCK_SIZE_M = 128;
  const int BLOCK_SIZE_K = 8;
  const int BLOCK_SIZE_N = 128;
  const int THREAD_SIZE_X = 8;
  const int THREAD_SIZE_Y = 8;

  const int N_group_size = BLOCK_SIZE_N / THREAD_SIZE_X;
  const int M_group_size = BLOCK_SIZE_M / THREAD_SIZE_Y;
  auto dimBlock = ::sycl::range<2>(N_group_size, M_group_size);
  auto dimGrid =
      ::sycl::range<2>((N + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N * N_group_size,
                       (M + BLOCK_SIZE_M - 1) / BLOCK_SIZE_M * M_group_size);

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
  ::sycl::float4 alpha_vec = {alpha_t, alpha_t, alpha_t, alpha_t};
  ::sycl::float4 beta_vec = {beta_t, beta_t, beta_t, beta_t};
  ::sycl::float4 zero_vec = {0.0f, 0.0f, 0.0f, 0.0f};
  queue->submit([&](::sycl::handler &cgh) {
    auto input1_device =
        A_buf->template get_access<::sycl::access::mode::read_write>(cgh);
    auto input2_device =
        B_buf->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_device =
        C_buf->template get_access<::sycl::access::mode::read_write>(cgh);
    // shared memory
    ::sycl::local_accessor<float, 3> As(
        (::sycl::range<3>(2, BLOCK_SIZE_K, BLOCK_SIZE_M)), cgh);
    ::sycl::local_accessor<float, 3> Bs(
        (::sycl::range<3>(2, BLOCK_SIZE_K, BLOCK_SIZE_N)), cgh);

    cgh.parallel_for<class matmul_fp32>(
        ::sycl::nd_range<2>(dimGrid, dimBlock), [=](::sycl::nd_item<2> item) {
          int bx = item.get_group(1);
          int by = item.get_group(0);

          int tx = item.get_local_id(1);
          int ty = item.get_local_id(0);

          // thread id in cur Block
          const int tid = ty * THREAD_X_PER_BLOCK + tx;

          // registers for C
          float accum[THREAD_SIZE_Y][THREAD_SIZE_X];
#pragma unroll
          for (int i = 0; i < THREAD_SIZE_Y; i++) {
#pragma unroll
            for (int j = 0; j < THREAD_SIZE_X; j++) {
              accum[i][j] = 0.0;
            }
          }
          // registers for A and B
          float frag_a[2][THREAD_SIZE_Y];
          float frag_b[2][THREAD_SIZE_X];
          // registers load global memory
          float ldg_a_reg[4 * ldg_num_a];
          float ldg_b_reg[4 * ldg_num_b];

          // row number and col number that needs to be loaded by this
          // thread
          const int A_TILE_ROW_START = tid / A_TILE_THREAD_PER_ROW;
          const int B_TILE_ROW_START = tid / B_TILE_THREAD_PER_ROW;

          const int A_TILE_COL = tid % A_TILE_THREAD_PER_ROW * 4;
          const int B_TILE_COL = tid % B_TILE_THREAD_PER_ROW * 4;

          const int A_base_idx = (BLOCK_SIZE_M * by) * K;
          const int B_base_idx = BLOCK_SIZE_N * bx;
          // float *A = &A_i[(BLOCK_SIZE_M * by) * K];
          // float *B = &B_i[BLOCK_SIZE_N * bx];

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
#pragma unroll
          for (int i = 0; i < BLOCK_SIZE_M; i += A_TILE_ROW_STRIDE) {
            int ldg_index = i / A_TILE_ROW_STRIDE * 4;
            int A_offset = A_base_idx + OFFSET(A_TILE_ROW_START + i,  // row
                                               A_TILE_COL,            // col
                                               K);
            FETCH_FLOAT4(ldg_a_reg[ldg_index]) =
                (A_offset < A_size && A_TILE_COL < K)
                    ? FETCH_FLOAT4(input1_device[A_offset])
                    : zero_vec;
            As[0][A_TILE_COL][A_TILE_ROW_START + i] = ldg_a_reg[ldg_index];
            As[0][A_TILE_COL + 1][A_TILE_ROW_START + i] =
                ldg_a_reg[ldg_index + 1];
            As[0][A_TILE_COL + 2][A_TILE_ROW_START + i] =
                ldg_a_reg[ldg_index + 2];
            As[0][A_TILE_COL + 3][A_TILE_ROW_START + i] =
                ldg_a_reg[ldg_index + 3];
          }
// load B from global memory to shared memory
#pragma unroll
          for (int i = 0; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {
            int B_offset = B_base_idx + OFFSET(B_TILE_ROW_START + i,  // row
                                               B_TILE_COL,            // col
                                               N);
            FETCH_FLOAT4(Bs[0][B_TILE_ROW_START + i][B_TILE_COL]) =
                (B_offset < B_size && B_TILE_COL < N)
                    ? FETCH_FLOAT4(input2_device[B_offset])
                    : zero_vec;
          }
          item.barrier();

          // load A from shared memory to register
          FETCH_FLOAT4(frag_a[0][0]) = FETCH_FLOAT4(As[0][0][a_tile_index]);
          FETCH_FLOAT4(frag_a[0][4]) =
              FETCH_FLOAT4(As[0][0][a_tile_index + 64]);

          // load B from shared memory to register
          FETCH_FLOAT4(frag_b[0][0]) = FETCH_FLOAT4(Bs[0][0][b_tile_index]);
          FETCH_FLOAT4(frag_b[0][4]) =
              FETCH_FLOAT4(Bs[0][0][b_tile_index + 64]);

          int write_stage_idx = 1;
          int tile_idx = 0;
          do {
            // next tile index
            tile_idx += BLOCK_SIZE_K;
            // load next tile from global mem
            if (tile_idx < K) {
#pragma unroll
              for (int i = 0; i < BLOCK_SIZE_M; i += A_TILE_ROW_STRIDE) {
                int ldg_index = i / A_TILE_ROW_STRIDE * 4;
                int A_offset =
                    A_base_idx + OFFSET(A_TILE_ROW_START + i,   // row
                                        A_TILE_COL + tile_idx,  // col
                                        K);
                FETCH_FLOAT4(ldg_a_reg[ldg_index]) =
                    (A_offset < A_size && A_TILE_COL + tile_idx < K)
                        ? FETCH_FLOAT4(input1_device[A_offset])
                        : zero_vec;
              }
#pragma unroll
              for (int i = 0; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {
                int ldg_index = i / B_TILE_ROW_STRIDE * 4;
                int B_offset =
                    B_base_idx +
                    OFFSET(tile_idx + B_TILE_ROW_START + i, B_TILE_COL, N);
                FETCH_FLOAT4(ldg_b_reg[ldg_index]) =
                    (B_offset < B_size && B_TILE_COL < N)
                        ? FETCH_FLOAT4(input2_device[B_offset])
                        : zero_vec;
              }
            }

            int load_stage_idx = write_stage_idx ^ 1;

#pragma unroll
            for (int j = 0; j < BLOCK_SIZE_K - 1; ++j) {
              // load next tile from shared mem to register
              // load A from shared memory to register
              FETCH_FLOAT4(frag_a[(j + 1) % 2][0]) =
                  FETCH_FLOAT4(As[load_stage_idx][(j + 1)][a_tile_index]);
              FETCH_FLOAT4(frag_a[(j + 1) % 2][4]) =
                  FETCH_FLOAT4(As[load_stage_idx][(j + 1)][a_tile_index + 64]);
              // load B from shared memory to register
              FETCH_FLOAT4(frag_b[(j + 1) % 2][0]) =
                  FETCH_FLOAT4(Bs[load_stage_idx][(j + 1)][b_tile_index]);
              FETCH_FLOAT4(frag_b[(j + 1) % 2][4]) =
                  FETCH_FLOAT4(Bs[load_stage_idx][(j + 1)][b_tile_index + 64]);
// compute C THREAD_SIZE_X x THREAD_SIZE_Y
#pragma unroll
              for (int thread_y = 0; thread_y < THREAD_SIZE_Y; ++thread_y) {
#pragma unroll
                for (int thread_x = 0; thread_x < THREAD_SIZE_X; ++thread_x) {
                  accum[thread_y][thread_x] +=
                      frag_a[j % 2][thread_y] * frag_b[j % 2][thread_x];
                }
              }
            }

            if (tile_idx < K) {
// load A from global memory to shared memory
#pragma unroll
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
#pragma unroll
              for (int i = 0; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {
                int ldg_index = i / B_TILE_ROW_STRIDE * 4;
                FETCH_FLOAT4(
                    Bs[write_stage_idx][B_TILE_ROW_START + i][B_TILE_COL]) =
                    FETCH_FLOAT4(ldg_b_reg[ldg_index]);
              }
              // use double buffer, only need one sync
              item.barrier();
              // switch
              write_stage_idx ^= 1;
            }

            // load first tile from shared mem to register of next iter
            // load A from shared memory to register
            FETCH_FLOAT4(frag_a[0][0]) =
                FETCH_FLOAT4(As[load_stage_idx ^ 1][0][a_tile_index]);
            FETCH_FLOAT4(frag_a[0][4]) =
                FETCH_FLOAT4(As[load_stage_idx ^ 1][0][a_tile_index + 64]);
            // load B from shared memory to register
            FETCH_FLOAT4(frag_b[0][0]) =
                FETCH_FLOAT4(Bs[load_stage_idx ^ 1][0][b_tile_index]);
            FETCH_FLOAT4(frag_b[0][4]) =
                FETCH_FLOAT4(Bs[load_stage_idx ^ 1][0][b_tile_index + 64]);
// compute C THREAD_SIZE_X x THREAD_SIZE_Y
#pragma unroll
            for (int thread_y = 0; thread_y < THREAD_SIZE_Y; ++thread_y) {
#pragma unroll
              for (int thread_x = 0; thread_x < THREAD_SIZE_X; ++thread_x) {
                accum[thread_y][thread_x] +=
                    frag_a[1][thread_y] * frag_b[1][thread_x];
              }
            }
          } while (tile_idx < K);

          const int c_block_row = a_tile_index;
          const int c_block_col = b_tile_index;
          ::sycl::float4 output_f4;
          float result_v[4] = {0.0f};

          // store C00 block
          for (int i = 0; i < 4; i++) {
            int output_row = BLOCK_SIZE_M * by + c_block_row + i;
            int output_col = BLOCK_SIZE_N * bx + c_block_col;
            int output_offset = OFFSET(output_row, output_col, N);
            if (output_row < M && output_col < N) {
              output_f4 = FETCH_FLOAT4(output_device[output_offset]);
              result_v[0] = alpha_t * accum[i][0] + beta_t * output_f4[0];
              result_v[1] = alpha_t * accum[i][1] + beta_t * output_f4[1];
              result_v[2] = alpha_t * accum[i][2] + beta_t * output_f4[2];
              result_v[3] = alpha_t * accum[i][3] + beta_t * output_f4[3];
              FETCH_FLOAT4(output_device[output_offset]) =
                  FETCH_FLOAT4(result_v);
            }
          }
          // store C01 block
          for (int i = 0; i < 4; i++) {
            int output_row = BLOCK_SIZE_M * by + c_block_row + i;
            int output_col = BLOCK_SIZE_N * bx + c_block_col + 64;
            int output_offset = OFFSET(output_row, output_col, N);
            if (output_row < M && output_col < N) {
              output_f4 = FETCH_FLOAT4(output_device[output_offset]);
              result_v[0] = alpha_t * accum[i][4] + beta_t * output_f4[0];
              result_v[1] = alpha_t * accum[i][5] + beta_t * output_f4[1];
              result_v[2] = alpha_t * accum[i][6] + beta_t * output_f4[2];
              result_v[3] = alpha_t * accum[i][7] + beta_t * output_f4[3];
              FETCH_FLOAT4(output_device[output_offset]) =
                  FETCH_FLOAT4(result_v);
            }
          }
          // store C10 block
          for (int i = 0; i < 4; i++) {
            int output_row = BLOCK_SIZE_M * by + c_block_row + 64 + i;
            int output_col = BLOCK_SIZE_N * bx + c_block_col;
            int output_offset = OFFSET(output_row, output_col, N);
            if (output_row < M && output_col < N) {
              output_f4 = FETCH_FLOAT4(output_device[output_offset]);
              result_v[0] = alpha_t * accum[i + 4][0] + beta_t * output_f4[0];
              result_v[1] = alpha_t * accum[i + 4][1] + beta_t * output_f4[1];
              result_v[2] = alpha_t * accum[i + 4][2] + beta_t * output_f4[2];
              result_v[3] = alpha_t * accum[i + 4][3] + beta_t * output_f4[3];
              FETCH_FLOAT4(output_device[output_offset]) =
                  FETCH_FLOAT4(result_v);
            }
          }
          // store C11 block
          for (int i = 0; i < 4; i++) {
            int output_row = BLOCK_SIZE_M * by + c_block_row + 64 + i;
            int output_col = BLOCK_SIZE_N * bx + c_block_col + 64;
            int output_offset = OFFSET(output_row, output_col, N);
            if (output_row < M && output_col < N) {
              output_f4 = FETCH_FLOAT4(output_device[output_offset]);
              result_v[0] = alpha_t * accum[i + 4][4] + beta_t * output_f4[0];
              result_v[1] = alpha_t * accum[i + 4][5] + beta_t * output_f4[1];
              result_v[2] = alpha_t * accum[i + 4][6] + beta_t * output_f4[2];
              result_v[3] = alpha_t * accum[i + 4][7] + beta_t * output_f4[3];
              FETCH_FLOAT4(output_device[output_offset]) =
                  FETCH_FLOAT4(result_v);
            }
          }
        });
  });
}

void matmul_fp32_noalign(::sycl::queue *queue, ::sycl::buffer<float> *A_buf,
                         ::sycl::buffer<float> *B_buf,
                         ::sycl::buffer<float> *C_buf, int M, int N, int K,
                         void *alpha0, void *alpha1, void *beta) {
  const int A_size = M * K;
  const int B_size = K * N;
  float alpha_t = 1.0f, beta_t = 0.0f;
  if (alpha0 != nullptr) {
    alpha_t = *static_cast<float *>(alpha0);
    beta_t = *static_cast<float *>(beta);
  }
  const int BLOCK_SIZE_M = 128;
  const int BLOCK_SIZE_K = 8;
  const int BLOCK_SIZE_N = 128;
  const int THREAD_SIZE_X = 8;
  const int THREAD_SIZE_Y = 8;
  const int N_group_size = BLOCK_SIZE_N / THREAD_SIZE_X;
  const int M_group_size = BLOCK_SIZE_M / THREAD_SIZE_Y;
  auto dimBlock = ::sycl::range<2>(N_group_size, M_group_size);
  auto dimGrid =
      ::sycl::range<2>((N + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N * N_group_size,
                       (M + BLOCK_SIZE_M - 1) / BLOCK_SIZE_M * M_group_size);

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
    auto input1_device =
        A_buf->template get_access<::sycl::access::mode::read_write>(cgh);
    auto input2_device =
        B_buf->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_device =
        C_buf->template get_access<::sycl::access::mode::read_write>(cgh);
    // shared memory
    ::sycl::local_accessor<float, 3> As(
        (::sycl::range<3>(2, BLOCK_SIZE_K, BLOCK_SIZE_M)), cgh);
    ::sycl::local_accessor<float, 3> Bs(
        (::sycl::range<3>(2, BLOCK_SIZE_K, BLOCK_SIZE_N)), cgh);

    cgh.parallel_for<class matmul_fp32_no_aligned>(
        ::sycl::nd_range<2>(dimGrid, dimBlock), [=](::sycl::nd_item<2> item) {
          int bx = item.get_group(0);
          int by = item.get_group(1);

          int tx = item.get_local_id(1);
          int ty = item.get_local_id(0);

          // thread id in cur Block
          const int tid = ty * THREAD_X_PER_BLOCK + tx;

          // registers for C
          float accum[THREAD_SIZE_Y][THREAD_SIZE_X];
#pragma unroll
          for (int i = 0; i < THREAD_SIZE_Y; i++) {
#pragma unroll
            for (int j = 0; j < THREAD_SIZE_X; j++) {
              accum[i][j] = 0.0;
            }
          }
          // registers for A and B
          float frag_a[2][THREAD_SIZE_Y];
          float frag_b[2][THREAD_SIZE_X];
          // registers load global memory
          float ldg_a_reg[4 * ldg_num_a];
          float ldg_b_reg[4 * ldg_num_b];

          // row number and col number that needs to be loaded by this
          // thread
          const int A_TILE_ROW_START = tid / A_TILE_THREAD_PER_ROW;
          const int B_TILE_ROW_START = tid / B_TILE_THREAD_PER_ROW;

          const int A_TILE_COL = tid % A_TILE_THREAD_PER_ROW * 4;
          const int B_TILE_COL = tid % B_TILE_THREAD_PER_ROW * 4;

          const int A_base_idx = (BLOCK_SIZE_M * by) * K;
          const int B_base_idx = BLOCK_SIZE_N * bx;
          // float *A = &A_i[(BLOCK_SIZE_M * by) * K];
          // float *B = &B_i[BLOCK_SIZE_N * bx];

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
#pragma unroll
          for (int i = 0; i < BLOCK_SIZE_M; i += A_TILE_ROW_STRIDE) {
            int ldg_index = i / A_TILE_ROW_STRIDE * 4;
            // FETCH_FLOAT4(ldg_a_reg[ldg_index]) = FETCH_FLOAT4(
            //     input1_device[A_base_idx +
            //                   OFFSET(A_TILE_ROW_START + i,  // row
            //                          A_TILE_COL,            // col
            //                          K)]);
            int A_offset =
                A_base_idx + OFFSET(A_TILE_ROW_START + i, A_TILE_COL, K);
            ldg_a_reg[ldg_index] = (A_offset < A_size && A_TILE_COL < K)
                                       ? input1_device[A_offset]
                                       : 0.0f;
            ldg_a_reg[ldg_index + 1] =
                (A_offset + 1 < A_size && A_TILE_COL + 1 < K)
                    ? input1_device[A_offset + 1]
                    : 0.0f;
            ldg_a_reg[ldg_index + 2] =
                (A_offset + 2 < A_size && A_TILE_COL + 2 < K)
                    ? input1_device[A_offset + 2]
                    : 0.0f;
            ldg_a_reg[ldg_index + 3] =
                (A_offset + 3 < A_size && A_TILE_COL + 3 < K)
                    ? input1_device[A_offset + 3]
                    : 0.0f;

            As[0][A_TILE_COL][A_TILE_ROW_START + i] = ldg_a_reg[ldg_index];
            As[0][A_TILE_COL + 1][A_TILE_ROW_START + i] =
                ldg_a_reg[ldg_index + 1];
            As[0][A_TILE_COL + 2][A_TILE_ROW_START + i] =
                ldg_a_reg[ldg_index + 2];
            As[0][A_TILE_COL + 3][A_TILE_ROW_START + i] =
                ldg_a_reg[ldg_index + 3];
          }
// load B from global memory to shared memory
#pragma unroll
          for (int i = 0; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {
            // FETCH_FLOAT4(Bs[0][B_TILE_ROW_START + i][B_TILE_COL]) =
            //     FETCH_FLOAT4(
            //         input2_device[B_base_idx +
            //                       OFFSET(B_TILE_ROW_START + i,  // row
            //                              B_TILE_COL,            // col
            //                              N)]);
            int B_offset =
                B_base_idx + OFFSET(B_TILE_ROW_START + i, B_TILE_COL, N);
            Bs[0][B_TILE_ROW_START + i][B_TILE_COL] =
                (B_offset < B_size && B_TILE_COL < N) ? input2_device[B_offset]
                                                      : 0.0f;
            Bs[0][B_TILE_ROW_START + i][B_TILE_COL + 1] =
                (B_offset + 1 < B_size && B_TILE_COL + 1 < N)
                    ? input2_device[B_offset + 1]
                    : 0.0f;
            Bs[0][B_TILE_ROW_START + i][B_TILE_COL + 2] =
                (B_offset + 2 < B_size && B_TILE_COL + 2 < N)
                    ? input2_device[B_offset + 2]
                    : 0.0f;
            Bs[0][B_TILE_ROW_START + i][B_TILE_COL + 3] =
                (B_offset + 3 < B_size && B_TILE_COL + 3 < N)
                    ? input2_device[B_offset + 3]
                    : 0.0f;
          }
          item.barrier();

          // load A from shared memory to register
          FETCH_FLOAT4(frag_a[0][0]) = FETCH_FLOAT4(As[0][0][a_tile_index]);

          FETCH_FLOAT4(frag_a[0][4]) =
              FETCH_FLOAT4(As[0][0][a_tile_index + 64]);

          // load B from shared memory to register
          FETCH_FLOAT4(frag_b[0][0]) = FETCH_FLOAT4(Bs[0][0][b_tile_index]);
          FETCH_FLOAT4(frag_b[0][4]) =
              FETCH_FLOAT4(Bs[0][0][b_tile_index + 64]);

          int write_stage_idx = 1;
          int tile_idx = 0;
          do {
            // next tile index
            tile_idx += BLOCK_SIZE_K;
            // load next tile from global mem
            if (tile_idx < K) {
#pragma unroll
              for (int i = 0; i < BLOCK_SIZE_M; i += A_TILE_ROW_STRIDE) {
                int ldg_index = i / A_TILE_ROW_STRIDE * 4;
                //   FETCH_FLOAT4(ldg_a_reg[ldg_index]) = FETCH_FLOAT4(
                //       input1_device[A_base_idx +
                //                     OFFSET(A_TILE_ROW_START + i,   //
                //                     row
                //                            A_TILE_COL + tile_idx,  //
                //                            col K)]);
                int A_offset = A_base_idx + OFFSET(A_TILE_ROW_START + i,
                                                   A_TILE_COL + tile_idx, K);
                ldg_a_reg[ldg_index] =
                    (A_offset < A_size && A_TILE_COL + tile_idx < K)
                        ? input1_device[A_offset]
                        : 0.0f;
                ldg_a_reg[ldg_index + 1] =
                    (A_offset + 1 < A_size && A_TILE_COL + tile_idx + 1 < K)
                        ? input1_device[A_offset + 1]
                        : 0.0f;
                ldg_a_reg[ldg_index + 2] =
                    (A_offset + 2 < A_size && A_TILE_COL + tile_idx + 2 < K)
                        ? input1_device[A_offset + 2]
                        : 0.0f;
                ldg_a_reg[ldg_index + 3] =
                    (A_offset + 3 < A_size && A_TILE_COL + tile_idx + 3 < K)
                        ? input1_device[A_offset + 3]
                        : 0.0f;
              }
#pragma unroll
              for (int i = 0; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {
                int ldg_index = i / B_TILE_ROW_STRIDE * 4;
                //   FETCH_FLOAT4(ldg_b_reg[ldg_index]) = FETCH_FLOAT4(
                //       input2_device[B_base_idx +
                //                     OFFSET(tile_idx + B_TILE_ROW_START
                //                     +
                //                                i,       // row
                //                            B_TILE_COL,  // col
                //                            N)]);
                int B_offset =
                    B_base_idx +
                    OFFSET(tile_idx + B_TILE_ROW_START + i, B_TILE_COL, N);
                ldg_b_reg[ldg_index] = (B_offset < B_size && B_TILE_COL < N)
                                           ? input2_device[B_offset]
                                           : 0.0f;
                ldg_b_reg[ldg_index + 1] =
                    (B_offset + 1 < B_size && B_TILE_COL + 1 < N)
                        ? input2_device[B_offset + 1]
                        : 0.0f;
                ldg_b_reg[ldg_index + 2] =
                    (B_offset + 2 < B_size && B_TILE_COL + 2 < N)
                        ? input2_device[B_offset + 2]
                        : 0.0f;
                ldg_b_reg[ldg_index + 3] =
                    (B_offset + 3 < B_size && B_TILE_COL + 3 < N)
                        ? input2_device[B_offset + 3]
                        : 0.0f;
              }
            }

            int load_stage_idx = write_stage_idx ^ 1;

#pragma unroll
            for (int j = 0; j < BLOCK_SIZE_K - 1; ++j) {
              // load next tile from shared mem to register
              // load A from shared memory to register
              FETCH_FLOAT4(frag_a[(j + 1) % 2][0]) =
                  FETCH_FLOAT4(As[load_stage_idx][(j + 1)][a_tile_index]);
              FETCH_FLOAT4(frag_a[(j + 1) % 2][4]) =
                  FETCH_FLOAT4(As[load_stage_idx][(j + 1)][a_tile_index + 64]);
              // load B from shared memory to register
              FETCH_FLOAT4(frag_b[(j + 1) % 2][0]) =
                  FETCH_FLOAT4(Bs[load_stage_idx][(j + 1)][b_tile_index]);
              FETCH_FLOAT4(frag_b[(j + 1) % 2][4]) =
                  FETCH_FLOAT4(Bs[load_stage_idx][(j + 1)][b_tile_index + 64]);
// compute C THREAD_SIZE_X x THREAD_SIZE_Y
#pragma unroll
              for (int thread_y = 0; thread_y < THREAD_SIZE_Y; ++thread_y) {
#pragma unroll
                for (int thread_x = 0; thread_x < THREAD_SIZE_X; ++thread_x) {
                  accum[thread_y][thread_x] +=
                      frag_a[j % 2][thread_y] * frag_b[j % 2][thread_x];
                }
              }
            }

            if (tile_idx < K) {
// load A from global memory to shared memory
#pragma unroll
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
#pragma unroll
              for (int i = 0; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {
                int ldg_index = i / B_TILE_ROW_STRIDE * 4;
                FETCH_FLOAT4(
                    Bs[write_stage_idx][B_TILE_ROW_START + i][B_TILE_COL]) =
                    FETCH_FLOAT4(ldg_b_reg[ldg_index]);
              }
              // use double buffer, only need one sync
              item.barrier();
              // switch
              write_stage_idx ^= 1;
            }

            // load first tile from shared mem to register of next iter
            // load A from shared memory to register
            FETCH_FLOAT4(frag_a[0][0]) =
                FETCH_FLOAT4(As[load_stage_idx ^ 1][0][a_tile_index]);
            FETCH_FLOAT4(frag_a[0][4]) =
                FETCH_FLOAT4(As[load_stage_idx ^ 1][0][a_tile_index + 64]);
            // load B from shared memory to register
            FETCH_FLOAT4(frag_b[0][0]) =
                FETCH_FLOAT4(Bs[load_stage_idx ^ 1][0][b_tile_index]);
            FETCH_FLOAT4(frag_b[0][4]) =
                FETCH_FLOAT4(Bs[load_stage_idx ^ 1][0][b_tile_index + 64]);
// compute C THREAD_SIZE_X x THREAD_SIZE_Y
#pragma unroll
            for (int thread_y = 0; thread_y < THREAD_SIZE_Y; ++thread_y) {
#pragma unroll
              for (int thread_x = 0; thread_x < THREAD_SIZE_X; ++thread_x) {
                accum[thread_y][thread_x] +=
                    frag_a[1][thread_y] * frag_b[1][thread_x];
              }
            }
          } while (tile_idx < K);

          const int c_block_row = a_tile_index;
          const int c_block_col = b_tile_index;

          // store C00 block
          for (int i = 0; i < 4; i++) {
            //   FETCH_FLOAT4(output_device[OFFSET(
            //       BLOCK_SIZE_M * by + c_block_row + i,
            //       BLOCK_SIZE_N * bx + c_block_col, N)]) =
            //       FETCH_FLOAT4(accum[i][0]) +
            //       FETCH_FLOAT4(input0_device[OFFSET(
            //           BLOCK_SIZE_M * by + c_block_row + i,
            //           BLOCK_SIZE_N * bx + c_block_col, N)]);

            int output_row = BLOCK_SIZE_M * by + c_block_row + i;
            int output_col = BLOCK_SIZE_N * bx + c_block_col;
            int output_offset = OFFSET(output_row, output_col, N);
            (output_row < M && output_col < N)
                ? output_device[output_offset] =
                      alpha_t * accum[i][0] +
                      beta_t * output_device[output_offset]
                : 0;
            (output_row < M && output_col + 1 < N)
                ? output_device[output_offset + 1] =
                      alpha_t * accum[i][1] +
                      beta_t * output_device[output_offset + 1]
                : 0;
            (output_row < M && output_col + 2 < N)
                ? output_device[output_offset + 2] =
                      alpha_t * accum[i][2] +
                      beta_t * output_device[output_offset + 2]
                : 0;
            (output_row < M && output_col + 3 < N)
                ? output_device[output_offset + 3] =
                      alpha_t * accum[i][3] +
                      beta_t * output_device[output_offset + 3]
                : 0;
          }
          // store C01 block
          for (int i = 0; i < 4; i++) {
            //   FETCH_FLOAT4(output_device[OFFSET(
            //       BLOCK_SIZE_M * by + c_block_row + i,
            //       BLOCK_SIZE_N * bx + c_block_col + 64, N)]) =
            //       FETCH_FLOAT4(accum[i][4]) +
            //       FETCH_FLOAT4(output_device[OFFSET(
            //           BLOCK_SIZE_M * by + c_block_row + i,
            //           BLOCK_SIZE_N * bx + c_block_col + 64, N)]);

            int output_row = BLOCK_SIZE_M * by + c_block_row + i;
            int output_col = BLOCK_SIZE_N * bx + c_block_col + 64;
            int output_offset = OFFSET(output_row, output_col, N);
            (output_row < M && output_col < N)
                ? output_device[output_offset] =
                      alpha_t * accum[i][4] +
                      beta_t * output_device[output_offset]
                : 0;
            (output_row < M && output_col + 1 < N)
                ? output_device[output_offset + 1] =
                      alpha_t * accum[i][5] +
                      beta_t * output_device[output_offset + 1]
                : 0;
            (output_row < M && output_col + 2 < N)
                ? output_device[output_offset + 2] =
                      alpha_t * accum[i][6] +
                      beta_t * output_device[output_offset + 2]
                : 0;
            (output_row < M && output_col + 3 < N)
                ? output_device[output_offset + 3] =
                      alpha_t * accum[i][7] +
                      beta_t * output_device[output_offset + 3]
                : 0;
          }
          // store C10 block
          for (int i = 0; i < 4; i++) {
            //   FETCH_FLOAT4(output_device[OFFSET(
            //       BLOCK_SIZE_M * by + c_block_row + 64 + i,
            //       BLOCK_SIZE_N * bx + c_block_col, N)]) =
            //       FETCH_FLOAT4(accum[i + 4][0]) +
            //       FETCH_FLOAT4(output_device[OFFSET(
            //           BLOCK_SIZE_M * by + c_block_row + 64 + i,
            //           BLOCK_SIZE_N * bx + c_block_col, N)]);

            int output_row = BLOCK_SIZE_M * by + c_block_row + 64 + i;
            int output_col = BLOCK_SIZE_N * bx + c_block_col;
            int output_offset = OFFSET(output_row, output_col, N);
            (output_row < M && output_col < N)
                ? output_device[output_offset] =
                      alpha_t * accum[i + 4][0] +
                      beta_t * output_device[output_offset]
                : 0;
            (output_row < M && output_col + 1 < N)
                ? output_device[output_offset + 1] =
                      alpha_t * accum[i + 4][1] +
                      beta_t * output_device[output_offset + 1]
                : 0;
            (output_row < M && output_col + 2 < N)
                ? output_device[output_offset + 2] =
                      alpha_t * accum[i + 4][2] +
                      beta_t * output_device[output_offset + 2]
                : 0;
            (output_row < M && output_col + 3 < N)
                ? output_device[output_offset + 3] =
                      alpha_t * accum[i + 4][3] +
                      beta_t * output_device[output_offset + 3]
                : 0;
          }
          // store C11 block
          for (int i = 0; i < 4; i++) {
            //   FETCH_FLOAT4(output_device[OFFSET(
            //       BLOCK_SIZE_M * by + c_block_row + 64 + i,
            //       BLOCK_SIZE_N * bx + c_block_col + 64, N)]) =
            //       FETCH_FLOAT4(accum[i + 4][4]) +
            //       FETCH_FLOAT4(output_device[OFFSET(
            //           BLOCK_SIZE_M * by + c_block_row + 64 + i,
            //           BLOCK_SIZE_N * bx + c_block_col + 64, N)]);

            int output_row = BLOCK_SIZE_M * by + c_block_row + 64 + i;
            int output_col = BLOCK_SIZE_N * bx + c_block_col + 64;
            int output_offset = OFFSET(output_row, output_col, N);
            (output_row < M && output_col < N)
                ? output_device[output_offset] =
                      alpha_t * accum[i + 4][4] +
                      beta_t * output_device[output_offset]
                : 0;
            (output_row < M && output_col + 1 < N)
                ? output_device[output_offset + 1] =
                      alpha_t * accum[i + 4][5] +
                      beta_t * output_device[output_offset + 1]
                : 0;
            (output_row < M && output_col + 2 < N)
                ? output_device[output_offset + 2] =
                      alpha_t * accum[i + 4][6] +
                      beta_t * output_device[output_offset + 2]
                : 0;
            (output_row < M && output_col + 3 < N)
                ? output_device[output_offset + 3] =
                      alpha_t * accum[i + 4][7] +
                      beta_t * output_device[output_offset + 3]
                : 0;
          }
        });
  });
}
void matmul_fp32(xhcl::handle &handle, ::sycl::buffer<float> *A_buf,
                 ::sycl::buffer<float> *B_buf, ::sycl::buffer<float> *C_buf,
                 int M, int N, int K, void *alpha0, void *alpha1, void *beta) {
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  if (M % 4 != 0 || N % 4 != 0 || K % 4 != 0) {
    matmul_fp32_noalign(queue, A_buf, B_buf, C_buf, M, N, K, alpha0, alpha1,
                        beta);
    // printf("no aligned! \n");
  } else {
    matmul_fp32_align(queue, A_buf, B_buf, C_buf, M, N, K, alpha0, alpha1,
                      beta);
  }
}

}  // namespace matmul_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_MATMUL_FP32_IMPL_CPP__
