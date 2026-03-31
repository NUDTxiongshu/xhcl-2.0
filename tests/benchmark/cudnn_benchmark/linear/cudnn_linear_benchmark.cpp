#include "cudnn_benchmark.hpp"

namespace cudnn_benchmark {

// void linear(cudnn_common& cudnn_common,
//             cudnnReduceTensorDescriptor_t& reduce_desc,
//             cudnn_workspace& workspace, const float* alpha, const float*
//             beta) {
//   auto cuda_data_type = CUDA_R_32F;
//   if (cudnn_common.cudnn_data_type == CUDNN_DATA_HALF) {
//     cuda_data_type = CUDA_R_16F;
//   }
//   cublasSgemmEx(cudnn_common.handle, CUBLAS_OP_N, CUBLAS_OP_N,
//   cudnn_common.W,
//                 1, cudnn_common.H, alpha, cudnn_common.d_input1,
//                 cuda_data_type, cudnn_common.W, cudnn_common.d_input,
//                 cuda_data_type, cudnn_common.H, beta, cudnn_common.d_output,
//                 cuda_data_type, cudnn_common.W);
// }
}  // namespace cudnn_benchmark
