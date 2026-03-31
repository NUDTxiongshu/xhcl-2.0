#ifndef __CUDNN_BASE_HPP__
#define __CUDNN_BASE_HPP__

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cudnn.h>
// #include <cub/cub.cuh>
#include <sys/time.h>

#include <iostream>
#include <vector>

#include "xhcl/xhcl.hpp"

// #include <cuda_fp16.h>  // 包含半精度浮点数支持

#define CUDNN_CALL(func)                              \
  {                                                   \
    cudnnStatus_t status = (func);                    \
    if (status != CUDNN_STATUS_SUCCESS)               \
      printf("%s %d CUDNN: %s\n", __FILE__, __LINE__, \
             cudnnGetErrorString(func));              \
  }

// #define CUBLAS_CALL(func)                                          \
//   {                                                               \
//     cublasStatus_t status = (func);                                \
//     if (status != CUBLAS_STATUS_SUCCESS)                           \
//       std::cerr << "cuBLAS error: " << cublasGetErrorString(status) \
//                 << std::endl;                                     \
//   }

#define CUDA_CALL(func)                                                      \
  {                                                                          \
    cudaError_t e = (func);                                                  \
    if (e != cudaSuccess)                                                    \
      printf("%s %d CUDA: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
  }

namespace cuda_base {

template <typename T>
void activation_test(T* input, T* output, size_t N, size_t C, size_t H,
                     size_t W, xhcl::op_t mode, bool is_int = false);

template <typename T>
void conv_test(T* in, T* kernel, T* out, xhcl::cnn::conv_params& params,
               bool is_int = false);

template <typename T>
void elementwise_test(T* input_l, T* input_r, T* output, size_t total_size,
                      xhcl::op_t mode, bool is_int = false);

template <typename T>
void mean_test(T* input, T* output, size_t rows, size_t cols,
               xhcl::op_t mode, size_t select_dim = 0, bool is_int = false);

template <typename T>
void dropout_test(T* input, T* output, size_t total_size,
                  float dropoutRate = 0.5f, bool is_int = false);

template <typename T>
void softmax_test(xhcl::op_t runway, xhcl::SoftmaxMode_t mode,
                  xhcl::format_tag format, xhcl::type datatype, T* input,
                  T* output, size_t N, size_t C, size_t H, size_t W);

template <typename T>
void batchnormal_test(T* input, T* output, float* gamma, float* beta,
                      float* mean, float* variance, xhcl::format_tag format,
                      xhcl::dims adims, bool is_int = false);
template <typename T>
void batchnormal_inference_test(T* input, T* output, float* gamma, float* beta,
                                float* mean, float* variance,
                                xhcl::format_tag format, xhcl::dims adims,
                                bool is_int = false);

template <typename T>
void layernormal_test(T* input, T* output, float* gamma, float* beta,
                      float* mean, float* variance, xhcl::format_tag format,
                      xhcl::dims adims, bool is_int = false);
template <typename T>
void layernormal_inference_test(T* input, T* output, float* gamma, float* beta,
                                float* mean, float* variance,
                                xhcl::format_tag format, xhcl::dims adims,
                                bool is_int = false);
// void batchnormal_test_half(half* input, half* output, float* gamma, float*
// bt,
//                            float* mean, float* variance,
//                            xhcl::format_tag format, xhcl::dims adims);
template <typename T>
void gemv_test(std::vector<T>& input, std::vector<T>& output,
               std::vector<T>& weight, bool is_int = false);
template <typename T>
void gemm_test(std::vector<T>& input, std::vector<T>& output,
               std::vector<T>& weight, int M, int N, int K, bool is_int = false);

template <typename T>
void linear_test(std::vector<T>& input, std::vector<T>& output,
                 std::vector<T>& weight, std::vector<T>& bias,
                 bool is_int = false);
template <typename T>
void linear_aten_test(std::vector<T>& input, std::vector<T>& output,
                 std::vector<T>& weight, std::vector<T>& bias,
                 bool is_int = false);

template <typename T>
void fusion_addcmul_test(T* input0, T* input1, T* input2, T* output,
                         float value, size_t total_size, bool is_int = false);

template <typename T>
void fusion_addmm_test(T* input0, T* input1, T* input2, T* output, float alpha,
                       float beta, int M, int N, int K, bool is_int = false);

template <typename T>
void fusion_bmm_test(T* A, T* B, T* C, int batchCount, int M, int N, int K,
                     bool is_int = false);

template <typename T>
void fill_test(T* input, size_t total_size, const void* value,
               bool is_int = false);

template <typename T>
void copy_test(T* input, T* output, size_t total_size, bool is_int = false);


template <typename T>
void average_pool2d(T* input, T* output, xhcl::dims i_shape,
                    xhcl::dims k_shape, xhcl::dims s_shape,
                    int padding_y = 0, int padding_x = 0);

template <typename T>
void remainder_test(T* input0, int64_t* dim0, T* input1, T* input1_rpt,
                    int64_t* dim1, T* output, bool is_int = false);
template <typename T>
void max_pool2d(T* input, T* output, xhcl::dims i_shape,
                xhcl::dims k_shape, xhcl::dims s_shape, int padding_y = 0,
                int padding_x = 0);

void iamax(std::vector<float>& input, std::vector<int>& output_idx);

template <typename T>
void histgram_test(T* input, int* output, int num_levels,
              float lower_level, float upper_level, size_t num_samples); 

}  // namespace cuda_base

#endif  //  __CUDNN_BASE_HPP__
