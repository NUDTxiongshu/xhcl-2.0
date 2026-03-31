#include "cudnn_benchmark.hpp"

namespace cudnn_benchmark {

template void fusion_addcmul(cudnnHandle_t cudnnHandle,
                             cudnnOpTensorDescriptor_t elementwiseDesc1,
                             cudnnOpTensorDescriptor_t elementwiseDesc2,
                             float* alpha1, float* alpha2,
                             cudnnTensorDescriptor_t inputDesc, float* d_input0,
                             float* d_input1, float* d_input2,
                             float* d_output_t, float* d_output, float* beta,
                             cudnnTensorDescriptor_t outputDesc);

template <typename T>
void fusion_addcmul(cudnnHandle_t cudnnHandle,
                    cudnnOpTensorDescriptor_t elementwiseDesc1,
                    cudnnOpTensorDescriptor_t elementwiseDesc2, float* alpha1,
                    float* alpha2, cudnnTensorDescriptor_t inputDesc,
                    T* d_input0, T* d_input1, T* d_input2, T* d_output_t,
                    T* d_output, float* beta,
                    cudnnTensorDescriptor_t outputDesc) {
  CUDNN_CALL(cudnnOpTensor(cudnnHandle,
                           elementwiseDesc1,  // 操作类型
                           &alpha1,           // 缩放因子 alpha
                           inputDesc, d_input1,  // 第一个输入张量和描述符
                           &alpha2,              // 缩放因子 alpha
                           inputDesc, d_input2,  // 第二个输入张量和描述符
                           &beta,                // 缩放因子 bera
                           outputDesc, d_output_t));  // 输出张量和描述符

  CUDNN_CALL(cudnnOpTensor(cudnnHandle,
                           elementwiseDesc2,  // 操作类型
                           &alpha1,           // 缩放因子 alpha
                           inputDesc, d_input0,  // 第一个输入张量和描述符
                           &alpha2,              // 缩放因子 alpha
                           outputDesc, d_output_t,  // 第二个输入张量和描述符
                           &beta,                   // 缩放因子 bera
                           outputDesc, d_output));  // 输出张量和描述符
}
}  // namespace cudnn_benchmark
