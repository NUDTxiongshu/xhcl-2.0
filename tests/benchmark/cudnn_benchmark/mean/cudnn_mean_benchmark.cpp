#include "cudnn_benchmark.hpp"

namespace cudnn_benchmark {

void mean(cudnn_common& cudnn_common,
          cudnnReduceTensorDescriptor_t& reduce_desc,
          cudnn_workspace& workspace, const float* alpha, const float* beta)
    CUDNN_CALL(cudnnReduceTensor(cudnn_common.handle, reduce_desc, nullptr, 0,
                                 workspace.workspace, workspace.workspace_size,
                                 alpha, cudnn_common.input_desc,
                                 cudnn_common.d_input, beta,
                                 cudnn_common.output_desc,
                                 cudnn_common.d_output));
}  // namespace cudnn_benchmark
