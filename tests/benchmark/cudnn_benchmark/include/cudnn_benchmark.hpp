#ifndef __CUDNN_BENCHMARK_HPP__
#define __CUDNN_BENCHMARK_HPP__

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <sys/time.h>

#include <iostream>
#include <vector>

#include "../../../../include/xhcl/tensor.hpp"
#include "cudnn.h"
#include "xhcl/xhcl.hpp"

#define CUDNN_CALL(func)                              \
  {                                                   \
    cudnnStatus_t status = (func);                    \
    if (status != CUDNN_STATUS_SUCCESS)               \
      printf("%s %d CUDNN: %s\n", __FILE__, __LINE__, \
             cudnnGetErrorString(func));              \
  }

#define CUDA_CALL(func)                                                      \
  {                                                                          \
    cudaError_t e = (func);                                                  \
    if (e != cudaSuccess)                                                    \
      printf("%s %d CUDA: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
  }

namespace cudnn_benchmark {

struct cudnn_common {
 public:
  cudnnHandle_t handle;
  cudnnTensorDescriptor_t input_desc;
  cudnnTensorDescriptor_t output_desc;
  cudnnDataType_t cudnn_data_type;
  void* d_input;
  void* d_output;
  void* d_input1 = nullptr;
  int N = 1;
  int C = 1;
  int H = 1;
  int W = 1;
  size_t total_size = 1;
  cudnnTensorFormat_t format = CUDNN_TENSOR_NCHW;
  bool is_int = false;
};

struct cudnn_workspace {
  void* workspace;
  size_t workspace_size;
};

enum class mean_op {
  all_row,
  all_col,
  single_row,
  single_col,
};

template <typename T>
void cudnn_init(cudnn_common& cudnn_common, int N, int C, int H, int W,
                T* h_input, T* h_input1 = nullptr, bool is_int = false);

template <typename T>
void cudnn_init(cudnn_common& cudnn_common, int row, int col, T* h_input,
                mean_op op, int select_dim = 0, bool is_int = false);

void cudnn_release(cudnn_common& cudnn_common);

template <typename desc_t>
void cudnn_workspace_init(cudnn_common& cudnn_common,
                          cudnn_workspace& workspace, desc_t& desc);

void cudnn_workspace_release(cudnn_workspace& workspace);

void activation(cudnn_common& cudnn_common,
                cudnnActivationDescriptor_t activation_desc, const float* alpha,
                const float* beta);

void elementwise(cudnn_common& cudnn_common,
                 cudnnOpTensorDescriptor_t elementwise_desc,
                 const float* alpha1, const float* alpha2, const float* beta);

void mean(cudnn_common& cudnn_common,
          cudnnReduceTensorDescriptor_t& reduce_desc,
          cudnn_workspace& workspace, const float* alpha, const float* beta);

void batchnormal(cudnn_common& cudnn_common,
                 cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc, float* d_scale,
                 float* d_bias, float* d_runningMean, float* d_runningVariance,
                 float* d_savedMean, float* d_savedInvVariance, float* alpha,
                 float* beta, float epsilon);
void batchnormal_inference(cudnn_common& cudnn_common,
                           cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc,
                           float* d_scale, float* d_bias, float* d_runningMean,
                           float* d_runningVariance, float* alpha, float* beta,
                           float epsilon);

// void softmax(cudnn_common& cudnn_common, xhcl::op_t runway,
//              xhcl::SoftmaxMode_t mode, const float* alpha,
//              const float* beta);
void softmax(cudnn_common& cudnn_common, cudnnSoftmaxAlgorithm_t runway,
             cudnnSoftmaxMode_t mode, const float* alpha, const float* beta);

template <typename T>
void fusion_addcmul(cudnnHandle_t cudnnHandle,
                    cudnnOpTensorDescriptor_t elementwiseDesc1,
                    cudnnOpTensorDescriptor_t elementwiseDesc2, float* alpha1,
                    float* alpha2, cudnnTensorDescriptor_t inputDesc,
                    T* d_input0, T* d_input1, T* d_input2, T* d_output_t,
                    T* d_output, float* beta,
                    cudnnTensorDescriptor_t outputDesc);

void remainder(cudnnHandle_t handle, void* d_input, void* d_input1,
               cudnnTensorDescriptor_t inputDesc, void* d_output,
               cudnnTensorDescriptor_t outputDesc, size_t memcpy_size,
               cudnnOpTensorDescriptor_t remainder_desc0,
               cudnnOpTensorDescriptor_t remainder_desc1, const float* alpha1,
               const float* alpha2, const float* beta);

}  // namespace cudnn_benchmark

#endif  //  __CUDNN_BENCHMARK_HPP__
