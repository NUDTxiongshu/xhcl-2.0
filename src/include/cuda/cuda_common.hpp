#ifndef __CUDA_COMMON_HPP__
#define __CUDA_COMMON_HPP__

#include "cuda_common_impl.hpp"
#include "cudnn.h"
#include "xhcl/xhcl.hpp"

/* cudnn common func */
struct CudaParams {
  cudnnHandle_t *cudnn_handle = nullptr;
  cudnnTensorDescriptor_t *input0_desc = nullptr;
  cudnnTensorDescriptor_t *input1_desc = nullptr;
  cudnnTensorDescriptor_t *output_desc = nullptr;
  void *alpha0 = nullptr;
  void *alpha1 = nullptr;
  void *beta = nullptr;
  void *op_desc;
  void *workspace = nullptr;
  size_t workspace_size = 0;
  void *workspace0 = nullptr;
  size_t workspace0_size = 0;
};

void cudnn_desc_create(cudnnTensorDescriptor_t *cudnn_desc,
                       xhcl::tensor &tensor);

// to be replaced
cudnnTensorDescriptor_t *cudnn_desc_create(xhcl::tensor &tensor);

void op_params_init(CudaParams *op_params, xhcl::handle &handle,
                    xhcl::tensor &input0_tensor, xhcl::tensor &input1_tensor,
                    xhcl::tensor &output_tensor, void *alpha0 = nullptr,
                    void *alpha1 = nullptr, void *beta = nullptr);

void op_params_pd_init(CudaParams *op_params, xhcl::op_t runway);

void op_params_free(CudaParams *op_params);

#endif
