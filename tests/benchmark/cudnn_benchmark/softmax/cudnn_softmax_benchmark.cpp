#include "cudnn_benchmark.hpp"

namespace cudnn_benchmark {

void softmax(cudnn_common& cudnn_common, cudnnSoftmaxAlgorithm_t runway,
             cudnnSoftmaxMode_t mode, const float* alpha,
             const float* beta) {
  // Softmax计算选项描述符
  // cudnnSoftmaxAlgorithm_t algorithm;
  // switch (runway) {
  //   case xhcl::op_t::softmax_fast:
  //     algorithm = CUDNN_SOFTMAX_FAST;
  //     break;
  //   case xhcl::op_t::softmax_accurate:
  //     algorithm = CUDNN_SOFTMAX_ACCURATE;
  //     break;
  //   case xhcl::op_t::softmax_log:
  //     algorithm = CUDNN_SOFTMAX_LOG;
  //     break;
  //   default:
  //     printf("not support cudnnSoftmaxAlgorithm_t!\n");
  //     return;
  // }

  // cudnnSoftmaxMode_t cudnn_mode;
  // switch (mode) {
  //   case xhcl::SoftmaxMode_t::channel:
  //     cudnn_mode = CUDNN_SOFTMAX_MODE_CHANNEL;
  //     break;
  //   case xhcl::SoftmaxMode_t::instance:
  //     cudnn_mode = CUDNN_SOFTMAX_MODE_INSTANCE;
  //     break;
  //   default:
  //     printf("not support cudnnSoftmaxMode_t!\n");
  //     return;
  // }

  CUDNN_CALL(
      cudnnSoftmaxForward(cudnn_common.handle, runway, mode, alpha,
                          cudnn_common.input_desc, cudnn_common.d_input, beta,
                          cudnn_common.output_desc, cudnn_common.d_output));
}
}  // namespace cudnn_benchmark
