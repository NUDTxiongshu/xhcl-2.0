#include "cuda_base.hpp"

namespace cuda_base {

template void mean_test(float* input, float* output, size_t rows, size_t cols,
                        xhcl::op_t mode, size_t select_dim, bool is_int);
template void mean_test(half* input, half* output, size_t rows, size_t cols,
                        xhcl::op_t mode, size_t select_dim, bool is_int);

template <typename T>
void mean_test(T* input, T* output, size_t rows, size_t cols,
               xhcl::op_t mode, size_t select_dim, bool is_int) {
  cudnnHandle_t cudnn;
  CUDNN_CALL(cudnnCreate(&cudnn));

  // 创建和设置输入和输出张量描述符
  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  void *d_input, *d_output;

  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  if (!is_int && sizeof(T) == 2) {
    cudnn_data_type = CUDNN_DATA_HALF;
  }
  switch (mode) {
    case xhcl::op_t::all_dims_row:
      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, rows, 1, cols, 1));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, rows, 1, 1, 1));
      CUDA_CALL(cudaMalloc(&d_input, rows * cols * sizeof(T)));
      CUDA_CALL(cudaMalloc(&d_output, rows * sizeof(T)));
      CUDA_CALL(cudaMemcpy(d_input, input, rows * cols * sizeof(T),
                           cudaMemcpyHostToDevice));

      break;
    case xhcl::op_t::all_dims_col:
      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, rows, cols));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, cols));
      CUDA_CALL(cudaMalloc(&d_input, rows * cols * sizeof(T)));
      CUDA_CALL(cudaMalloc(&d_output, cols * sizeof(T)));
      CUDA_CALL(cudaMemcpy(d_input, input, rows * cols * sizeof(T),
                           cudaMemcpyHostToDevice));

      break;
    case xhcl::op_t::single_dim_row:
      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, cols));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, 1));
      CUDA_CALL(cudaMalloc(&d_input, cols * sizeof(T)));
      CUDA_CALL(cudaMalloc(&d_output, 1 * sizeof(T)));
      CUDA_CALL(cudaMemcpy(d_input, input + select_dim * cols, cols * sizeof(T),
                           cudaMemcpyHostToDevice));
      break;
    default:
      printf("not support cudnnOpTensor mode!\n");
      return;
  }

  // 归约描述符
  cudnnReduceTensorDescriptor_t reduceDesc;
  CUDNN_CALL(cudnnCreateReduceTensorDescriptor(&reduceDesc));
  CUDNN_CALL(cudnnSetReduceTensorDescriptor(
      reduceDesc, CUDNN_REDUCE_TENSOR_AVG, CUDNN_DATA_FLOAT,
      CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES,
      CUDNN_32BIT_INDICES));

  // 归约操作
  void* workspace = nullptr;
  size_t workspaceSize = 0;
  CUDNN_CALL(cudnnGetReductionWorkspaceSize(cudnn, reduceDesc, inputDesc,
                                            outputDesc, &workspaceSize));
  CUDA_CALL(cudaMalloc(&workspace, workspaceSize));

  const float alpha = 1.0f;  // 用于计算平均值
  const float beta = 0.0f;

  CUDNN_CALL(cudnnReduceTensor(cudnn, reduceDesc, nullptr, 0, workspace,
                               workspaceSize, &alpha, inputDesc, d_input, &beta,
                               outputDesc, d_output));

  // 将结果复制回主机内存
  switch (mode) {
    case xhcl::op_t::all_dims_row:
      CUDA_CALL(cudaMemcpy(output, d_output, rows * sizeof(T),
                           cudaMemcpyDeviceToHost));
      break;
    case xhcl::op_t::all_dims_col:
      CUDA_CALL(cudaMemcpy(output, d_output, cols * sizeof(T),
                           cudaMemcpyDeviceToHost));
      break;
    case xhcl::op_t::single_dim_row:
      CUDA_CALL(
          cudaMemcpy(output, d_output, 1 * sizeof(T), cudaMemcpyDeviceToHost));
      break;
    default:
      printf("not support cudnnOpTensor mode!\n");
      return;
  }

  // 清理资源
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
  CUDA_CALL(cudaFree(workspace));
  CUDNN_CALL(cudnnDestroyReduceTensorDescriptor(reduceDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnn));
}

}  // namespace cuda_base
