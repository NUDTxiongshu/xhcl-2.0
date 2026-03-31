#ifndef _OPS_MEAN_IMPL_CPP_
#define _OPS_MEAN_IMPL_CPP_

#ifdef NVIDIA_PLATFORM
#include "cuda_mean_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_mean_impl.hpp"
#endif

#include "sycl_mean_impl.hpp"

#define MEAN_GROUP_SIZE 256

namespace xhcl {
namespace ops {

mean::mean(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
           xhcl::tensor &output, int dimension)
    : _desc(op_base::desc(handle)),
      op_base(_desc),
      _handle(handle),
      _runway(runway),
      _input(input),
      _output(output),
      _dim(dimension),
      _op_params(nullptr) {
  switch (runway) {
    case xhcl::op_t::all_dims_row:
      _func_impl = factor<mean_factor>::create("mean_alldims_row");
      break;
    case xhcl::op_t::all_dims_col:
      _func_impl = factor<mean_factor>::create("mean_alldims_col");
      break;
    case xhcl::op_t::single_dim_row:
      _func_impl = factor<mean_factor>::create("mean_singledim_row");
      break;
    case xhcl::op_t::single_dim_col:
      _func_impl = factor<mean_factor>::create("mean_singledim_col");
      break;
    default:
      throw unimplemented("xhcl", "mean", ": unsupport runway!");
      break;
  }
#ifdef NVIDIA_PLATFORM
  CudaParams *mean_op_params = new CudaParams;

  mean_op_params->cudnn_handle =
      static_cast<cudnnHandle_t *>((handle.getStream().getSyclQueue())[1]);

  auto dtype = input.t_desc->type;
  cudnnDataType_t cudnn_data_type = CUDNN_DATA_FLOAT;
  if (dtype == xhcl::type::FP16) {
    cudnn_data_type = CUDNN_DATA_HALF;
  }
  size_t rows = input.t_desc->dims[1];
  size_t cols = input.t_desc->dims[2];
  mean_op_params->input0_desc = new cudnnTensorDescriptor_t;
  mean_op_params->output_desc = new cudnnTensorDescriptor_t;
  cudnnCreateTensorDescriptor(mean_op_params->input0_desc);
  cudnnCreateTensorDescriptor(mean_op_params->output_desc);
  if (runway == xhcl::op_t::all_dims_row) {
    cudnnSetTensor4dDescriptor(*(mean_op_params->input0_desc),
                               CUDNN_TENSOR_NCHW, cudnn_data_type, rows, 1,
                               cols, 1);
    cudnnSetTensor4dDescriptor(*(mean_op_params->output_desc),
                               CUDNN_TENSOR_NCHW, cudnn_data_type, rows, 1, 1,
                               1);
  } else if (runway == xhcl::op_t::all_dims_col) {
    cudnnSetTensor4dDescriptor(*(mean_op_params->input0_desc),
                               CUDNN_TENSOR_NCHW, cudnn_data_type, 1, 1, rows,
                               cols);
    cudnnSetTensor4dDescriptor(*(mean_op_params->output_desc),
                               CUDNN_TENSOR_NCHW, cudnn_data_type, 1, 1, 1,
                               cols);
  }

  auto mean_desc = new cudnnReduceTensorDescriptor_t;
  cudnnCreateReduceTensorDescriptor(mean_desc);
  cudnnSetReduceTensorDescriptor(*mean_desc, CUDNN_REDUCE_TENSOR_AVG,
                                 CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN,
                                 CUDNN_REDUCE_TENSOR_NO_INDICES,
                                 CUDNN_32BIT_INDICES);
  mean_op_params->op_desc = static_cast<void *>(mean_desc);

  mean_op_params->workspace = nullptr;
  mean_op_params->workspace_size = 0;
  cudnnGetReductionWorkspaceSize(*(mean_op_params->cudnn_handle), *(mean_desc),
                                 *(mean_op_params->input0_desc),
                                 *(mean_op_params->output_desc),
                                 &(mean_op_params->workspace_size));
  cudaMalloc(&(mean_op_params->workspace), mean_op_params->workspace_size);

  _op_params = static_cast<void *>(mean_op_params);
#endif

#ifdef AMD_PLATFORM
  RocmParams *mean_op_params = new RocmParams;

  mean_op_params->miopen_handle =
      static_cast<miopenHandle_t *>((handle.getStream().getSyclQueue())[1]);

  auto dtype = input.t_desc->type;
  auto data_type = miopenFloat;
  if (dtype == xhcl::type::FP16) {
    data_type = miopenHalf;
  }
  size_t rows = input.t_desc->dims[1];
  size_t cols = input.t_desc->dims[2];
  mean_op_params->input0_desc = new miopenTensorDescriptor_t;
  mean_op_params->output_desc = new miopenTensorDescriptor_t;
  miopenCreateTensorDescriptor(mean_op_params->input0_desc);
  miopenCreateTensorDescriptor(mean_op_params->output_desc);
  if (runway == xhcl::op_t::all_dims_row) {
    miopenSet4dTensorDescriptor(*(mean_op_params->input0_desc),
                               data_type, rows, 1,
                               cols, 1);
    miopenSet4dTensorDescriptor(*(mean_op_params->output_desc),
                               data_type, rows, 1, 1,
                               1);
  } else if (runway == xhcl::op_t::all_dims_col) {
    miopenSet4dTensorDescriptor(*(mean_op_params->input0_desc),
                               data_type, 1, 1, rows,
                               cols);
    miopenSet4dTensorDescriptor(*(mean_op_params->output_desc),
                               data_type, 1, 1, 1,
                               cols);
  } else if (runway == xhcl::op_t::single_dim_row){
    miopenSet4dTensorDescriptor(*(mean_op_params->input0_desc),
                               data_type, rows, 1,
                               cols, 1);
    miopenSet4dTensorDescriptor(*(mean_op_params->output_desc),
                               data_type, rows, 1, 1,
                               1);
  }  else if (runway == xhcl::op_t::single_dim_col){
    miopenSet4dTensorDescriptor(*(mean_op_params->input0_desc),
                               data_type, 1, 1, rows,
                               cols);
    miopenSet4dTensorDescriptor(*(mean_op_params->output_desc),
                               data_type, 1, 1, 1,
                               cols);
  }

  auto mean_desc = new miopenReduceTensorDescriptor_t;
  miopenCreateReduceTensorDescriptor(mean_desc);
  miopenSetReduceTensorDescriptor(*mean_desc, MIOPEN_REDUCE_TENSOR_AVG,
                                 miopenFloat, MIOPEN_PROPAGATE_NAN,
                                 MIOPEN_REDUCE_TENSOR_NO_INDICES,
                                 MIOPEN_32BIT_INDICES);
  mean_op_params->op_desc = static_cast<void *>(mean_desc);

  mean_op_params->workspace = nullptr;
  mean_op_params->workspace_size = 0;
  miopenGetReductionWorkspaceSize(*(mean_op_params->miopen_handle), *(mean_desc),
                                 *(mean_op_params->input0_desc),
                                 *(mean_op_params->output_desc),
                                 &(mean_op_params->workspace_size));
  hipMalloc(&(mean_op_params->workspace), mean_op_params->workspace_size);

  _op_params = static_cast<void *>(mean_op_params);
#endif

}

void mean::run() {
  _func_impl.value()->impl(_handle, _input, _output, _dim, _op_params);
}

mean::~mean() {
  if (_op_params != nullptr) {
#ifdef NVIDIA_PLATFORM
    auto mean_op_params = static_cast<struct CudaParams *>(_op_params);

    cudaFree(mean_op_params->workspace);
    auto mean_desc =
        static_cast<cudnnReduceTensorDescriptor_t *>(mean_op_params->op_desc);
    cudnnDestroyReduceTensorDescriptor(*mean_desc);
    if (mean_desc != nullptr) {
      delete mean_desc;
    }

    op_params_free(mean_op_params);
    delete mean_op_params;
#endif

#ifdef AMD_PLATFORM
    auto mean_op_params = static_cast<struct RocmParams *>(_op_params);

    hipFree(mean_op_params->workspace);
    auto mean_desc =
        static_cast<miopenReduceTensorDescriptor_t *>(mean_op_params->op_desc);
    miopenDestroyReduceTensorDescriptor(*mean_desc);
    if (mean_desc != nullptr) {
      delete mean_desc;
    }

    op_params_free(mean_op_params);
    delete mean_op_params;
#endif
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_MEAN_IMPL_CPP_
