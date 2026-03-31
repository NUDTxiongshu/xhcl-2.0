#ifndef __ROCM_COMMON_HPP__
#define __ROCM_COMMON_HPP__

#include "rocm_common_impl.hpp"
#include "miopen/miopen.h"
#include "xhcl/xhcl.hpp"

/* miopen common func */
struct RocmParams {
  miopenHandle_t *miopen_handle = nullptr;
  miopenTensorDescriptor_t *input0_desc = nullptr;
  miopenTensorDescriptor_t *input1_desc = nullptr;
  miopenTensorDescriptor_t *output_desc = nullptr;
  void *alpha0 = nullptr;
  void *alpha1 = nullptr;
  void *beta = nullptr;
  void *op_desc;
  void *workspace = nullptr;
  size_t workspace_size = 0;
  void *workspace0 = nullptr;
  size_t workspace0_size = 0;
};

void miopen_desc_create(miopenTensorDescriptor_t *miopen_desc,
                       xhcl::tensor &tensor);

// to be replaced
miopenTensorDescriptor_t *miopen_desc_create(xhcl::tensor &tensor);

void op_params_init(RocmParams *op_params, xhcl::handle &handle,
                    xhcl::tensor &input0_tensor, xhcl::tensor &input1_tensor,
                    xhcl::tensor &output_tensor, void *alpha0 = nullptr,
                    void *alpha1 = nullptr, void *beta = nullptr);

void op_params_pd_init(RocmParams *op_params, xhcl::op_t runway);

void op_params_free(RocmParams *op_params);

#endif
