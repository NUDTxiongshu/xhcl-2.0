#include "cudnn_benchmark.hpp"

namespace cudnn_benchmark {

template void cudnn_init(cudnn_common& cudnn_common, int N, int C, int H, int W,
                         float* h_input, float* h_input1, bool is_int);
template void cudnn_init(cudnn_common& cudnn_common, int N, int C, int H, int W,
                         half* h_input, half* h_input1, bool is_int);
template void cudnn_init(cudnn_common& cudnn_common, int N, int C, int H, int W,
                         int8_t* h_input, int8_t* h_input1, bool is_int);

template <typename T>
void cudnn_init(cudnn_common& cudnn_common, int N, int C, int H, int W,
                T* h_input, T* h_input1, bool is_int) {
  cudnn_common.is_int = is_int;
  CUDNN_CALL(cudnnCreate(&(cudnn_common.handle)));

  // 创建和设置输入和输出张量描述符
  CUDNN_CALL(cudnnCreateTensorDescriptor(&(cudnn_common.input_desc)));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&(cudnn_common.output_desc)));

  cudnn_common.cudnn_data_type = CUDNN_DATA_FLOAT;
  if (!cudnn_common.is_int && sizeof(T) == 2) {
    cudnn_common.cudnn_data_type = CUDNN_DATA_HALF;
  } else if (sizeof(T) == 1) {
    cudnn_common.cudnn_data_type = CUDNN_DATA_INT8;
  }

  cudnn_common.N = N;
  cudnn_common.C = C;
  cudnn_common.H = H;
  cudnn_common.W = W;

  CUDNN_CALL(
      cudnnSetTensor4dDescriptor(cudnn_common.input_desc, cudnn_common.format,
                                 cudnn_common.cudnn_data_type, N, C, H, W));

  CUDNN_CALL(
      cudnnSetTensor4dDescriptor(cudnn_common.output_desc, cudnn_common.format,
                                 cudnn_common.cudnn_data_type, N, C, H, W));

  cudnn_common.total_size = N * C * H * W;

  CUDA_CALL(cudaMalloc(&(cudnn_common.d_output),
                       cudnn_common.total_size * sizeof(T)));
  CUDA_CALL(
      cudaMalloc(&(cudnn_common.d_input), cudnn_common.total_size * sizeof(T)));
  CUDA_CALL(cudaMemcpy(cudnn_common.d_input, h_input,
                       cudnn_common.total_size * sizeof(T),
                       cudaMemcpyHostToDevice));
  if (h_input1 != nullptr) {
    CUDA_CALL(cudaMalloc(&(cudnn_common.d_input1),
                         cudnn_common.total_size * sizeof(T)));
    CUDA_CALL(cudaMemcpy(cudnn_common.d_input1, h_input1,
                         cudnn_common.total_size * sizeof(T),
                         cudaMemcpyHostToDevice));
  }
}

void cudnn_release(cudnn_common& cudnn_common) {
  CUDNN_CALL(cudnnDestroyTensorDescriptor(cudnn_common.input_desc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(cudnn_common.output_desc));
  CUDNN_CALL(cudnnDestroy(cudnn_common.handle));
  CUDA_CALL(cudaFree(cudnn_common.d_input));
  CUDA_CALL(cudaFree(cudnn_common.d_output));
  if (cudnn_common.d_input1 != nullptr) {
    CUDA_CALL(cudaFree(cudnn_common.d_input1));
  }
}

template void cudnn_init(cudnn_common& cudnn_common, int row, int col,
                         float* h_input, mean_op op, int select_dim,
                         bool is_int);
template void cudnn_init(cudnn_common& cudnn_common, int row, int col,
                         half* h_input, mean_op op, int select_dim,
                         bool is_int);

template <typename T>
void cudnn_init(cudnn_common& cudnn_common, int row, int col, T* h_input,
                mean_op op, int select_dim, bool is_int) {
  cudnn_common.is_int = is_int;
  CUDNN_CALL(cudnnCreate(&(cudnn_common.handle)));

  // 创建和设置输入和输出张量描述符
  CUDNN_CALL(cudnnCreateTensorDescriptor(&(cudnn_common.input_desc)));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&(cudnn_common.output_desc)));

  cudnn_common.cudnn_data_type = CUDNN_DATA_FLOAT;
  if (!cudnn_common.is_int && sizeof(T) == 2) {
    cudnn_common.cudnn_data_type = CUDNN_DATA_HALF;
  }

  cudnn_common.N = 1;
  cudnn_common.C = 1;
  cudnn_common.H = row;
  cudnn_common.W = col;
  cudnn_common.total_size = row * col;

  switch (op) {
    case (mean_op::all_row):
      CUDNN_CALL(cudnnSetTensor4dDescriptor(
          cudnn_common.input_desc, cudnn_common.format,
          cudnn_common.cudnn_data_type, row, 1, col, 1));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(
          cudnn_common.output_desc, cudnn_common.format,
          cudnn_common.cudnn_data_type, row, 1, 1, 1));
      CUDA_CALL(cudaMalloc(&(cudnn_common.d_input),
                           cudnn_common.total_size * sizeof(T)));
      CUDA_CALL(cudaMemcpy(cudnn_common.d_input, h_input,
                           cudnn_common.total_size * sizeof(T),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&(cudnn_common.d_output), row * sizeof(T)));
      break;
    case (mean_op::all_col):
      CUDNN_CALL(cudnnSetTensor4dDescriptor(
          cudnn_common.input_desc, cudnn_common.format,
          cudnn_common.cudnn_data_type, 1, 1, row, col));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(
          cudnn_common.output_desc, cudnn_common.format,
          cudnn_common.cudnn_data_type, 1, 1, 1, col));
      CUDA_CALL(cudaMalloc(&(cudnn_common.d_input),
                           cudnn_common.total_size * sizeof(T)));
      CUDA_CALL(cudaMalloc(&(cudnn_common.d_output), col * sizeof(T)));
      CUDA_CALL(cudaMemcpy(cudnn_common.d_input, h_input,
                           cudnn_common.total_size * sizeof(T),
                           cudaMemcpyHostToDevice));
      break;
    case (mean_op::single_row):
      CUDNN_CALL(cudnnSetTensor4dDescriptor(
          cudnn_common.input_desc, cudnn_common.format,
          cudnn_common.cudnn_data_type, 1, 1, 1, col));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(
          cudnn_common.output_desc, cudnn_common.format,
          cudnn_common.cudnn_data_type, 1, 1, 1, 1));
      CUDA_CALL(cudaMalloc(&(cudnn_common.d_input), col * sizeof(T)));
      CUDA_CALL(cudaMemcpy(cudnn_common.d_input, h_input + select_dim * col,
                           col * sizeof(T), cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&(cudnn_common.d_output), 1 * sizeof(T)));
      break;
    default:
      printf("not support cudnnOpTensor mode!\n");
      break;
  }
}

template void cudnn_workspace_init(cudnn_common& cudnn_common,
                                   cudnn_workspace& workspace,
                                   cudnnReduceTensorDescriptor_t& desc);
template <typename desc_t>
void cudnn_workspace_init(cudnn_common& cudnn_common,
                          cudnn_workspace& workspace, desc_t& desc) {
  CUDNN_CALL(cudnnGetReductionWorkspaceSize(
      cudnn_common.handle, desc, cudnn_common.input_desc,
      cudnn_common.output_desc, &(workspace.workspace_size)));
  CUDA_CALL(cudaMalloc(&(workspace.workspace), workspace.workspace_size));
}

void cudnn_workspace_release(cudnn_workspace& workspace) {
  CUDA_CALL(cudaFree(workspace.workspace));
}

}  // namespace cudnn_benchmark
