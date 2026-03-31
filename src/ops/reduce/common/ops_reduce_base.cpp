#ifndef _OPS_REDUCEADD_BASE_CPP_
#define _OPS_REDUCEADD_BASE_CPP_

#ifdef NVIDIA_PLATFORM
#include "cuda_reduce_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_reduce_impl.hpp"
#endif

#include "sycl_reduce_impl.hpp"

namespace xhcl {
namespace ops {

reduce::reduce(xhcl::handle &handle, xhcl::op_t runway,
                       xhcl::tensor &input_tensor, xhcl::tensor &output_tensor)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _input_tensor(input_tensor),
      _output_tensor(output_tensor),
      _runway(runway),
      _op_params(nullptr) {
    switch (runway) {
      case xhcl::op_t::reduce_add: {
        _func_impl = factor<reduce_factor>::create("reduce_add");
#ifdef NVIDIA_PLATFORM
        CudaParams *reduce_op_params = new CudaParams;
        op_params_init(reduce_op_params, handle, input_tensor, input_tensor,
                      output_tensor);

        auto reduce_desc = new cudnnReduceTensorDescriptor_t;
        cudnnCreateReduceTensorDescriptor(reduce_desc);
        cudnnSetReduceTensorDescriptor(*reduce_desc, CUDNN_REDUCE_TENSOR_ADD,
                                      CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN,
                                      CUDNN_REDUCE_TENSOR_NO_INDICES,
                                      CUDNN_32BIT_INDICES);
        reduce_op_params->op_desc = static_cast<void *>(reduce_desc);

        reduce_op_params->workspace_size = 0;
        cudnnGetReductionWorkspaceSize(
            *(reduce_op_params->cudnn_handle), *reduce_desc,
            *(reduce_op_params->input0_desc), *(reduce_op_params->output_desc),
            &(reduce_op_params->workspace_size));

        cudaMalloc(&(reduce_op_params->workspace),
                  reduce_op_params->workspace_size);

        _op_params = static_cast<void *>(reduce_op_params);
#endif

#ifdef AMD_PLATFORM
        RocmParams *reduce_op_params = new RocmParams;
        op_params_init(reduce_op_params, handle, input_tensor, input_tensor,
                      output_tensor);

        auto reduce_desc = new miopenReduceTensorDescriptor_t;
        miopenCreateReduceTensorDescriptor(reduce_desc);
        miopenSetReduceTensorDescriptor(*reduce_desc, MIOPEN_REDUCE_TENSOR_ADD,
                                      miopenFloat, MIOPEN_PROPAGATE_NAN,
                                      MIOPEN_REDUCE_TENSOR_NO_INDICES,
                                      MIOPEN_32BIT_INDICES);
        reduce_op_params->op_desc = static_cast<void *>(reduce_desc);

        reduce_op_params->workspace_size = 0;
        miopenGetReductionWorkspaceSize(
            *(reduce_op_params->miopen_handle), *reduce_desc,
            *(reduce_op_params->input0_desc), *(reduce_op_params->output_desc),
            &(reduce_op_params->workspace_size));

        hipMalloc(&(reduce_op_params->workspace),
                  reduce_op_params->workspace_size);

        _op_params = static_cast<void *>(reduce_op_params);
#endif
        break;
      }
      case xhcl::op_t::reduce_and:
        _func_impl = factor<reduce_factor>::create("reduce_and");
        break;
      case xhcl::op_t::reduce_argmax:
        _func_impl = factor<reduce_factor>::create("reduce_argmax");
        break;
      default:
        printf("not support now!\n");
        break;
      }
}

void reduce::run() {
  _func_impl.value()->impl(_handle, _input_tensor, _output_tensor, _op_params);
}

reduce::~reduce() {
  if (_op_params != nullptr) {
#ifdef NVIDIA_PLATFORM
    auto reduce_op_params = static_cast<struct CudaParams *>(_op_params);

    cudaFree(reduce_op_params->workspace);
    auto reduce_desc = static_cast<cudnnReduceTensorDescriptor_t *>(
        reduce_op_params->op_desc);
    cudnnDestroyReduceTensorDescriptor(*reduce_desc);
    if (reduce_desc != nullptr) {
      delete reduce_desc;
    }

    op_params_free(reduce_op_params);
    delete reduce_op_params;
#endif

#ifdef AMD_PLATFORM
    auto reduce_op_params = static_cast<struct RocmParams *>(_op_params);

    hipFree(reduce_op_params->workspace);
    auto reduce_desc = static_cast<miopenReduceTensorDescriptor_t *>(
        reduce_op_params->op_desc);
    miopenDestroyReduceTensorDescriptor(*reduce_desc);
    if (reduce_desc != nullptr) {
      delete reduce_desc;
    }

    op_params_free(reduce_op_params);
    delete reduce_op_params;
#endif
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_REDUCEADD_BASE_CPP_
