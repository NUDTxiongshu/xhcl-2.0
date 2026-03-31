// used for build libxhcl
#include "common_impl.hpp"
#include "tensor_common.hpp"
#include "xhcl/xhcl.hpp"

#ifdef NVIDIA_PLATFORM
/* cudnn common func */
void cudnn_desc_create(cudnnTensorDescriptor_t *cudnn_desc,
                       xhcl::tensor &tensor) {
  auto adims = tensor.t_desc->dims;
  auto atype = tensor.t_desc->type;
  auto f_tag = tensor.t_desc->ftag;

  cudnnCreateTensorDescriptor(cudnn_desc);
  int dim_size = adims.size();
  int tmp_0 = 1;
  int tmp_1 = 1;
  int tmp_2 = 1;
  int tmp_3 = 1;
  switch (dim_size) {
    case 4:
      tmp_0 = adims[0];
      tmp_1 = adims[1];
      tmp_2 = adims[2];
      tmp_3 = adims[3];
      break;
    case 3:
      tmp_1 = adims[0];
      tmp_2 = adims[1];
      tmp_3 = adims[2];
      break;
    case 2:
      tmp_2 = adims[0];
      tmp_3 = adims[1];
      break;
    case 1:
      tmp_3 = adims[0];
      break;
  }
  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  if (atype == xhcl::type::FP16) {
    cudnn_data_type = CUDNN_DATA_HALF;
  } else if (atype == xhcl::type::INT8) {
    cudnn_data_type = CUDNN_DATA_INT8;
  } 
  // else if (atype == xhcl::type::BF16) {
  //   cudnn_data_type = CUDNN_DATA_BFLOAT16;
  // }
  if (f_tag == xhcl::format_tag::NHWC) {
    const int N = tmp_0;
    const int C = tmp_3;
    const int H = tmp_1;
    const int W = tmp_2;
    cudnnSetTensor4dDescriptor(*cudnn_desc, CUDNN_TENSOR_NHWC, cudnn_data_type,
                               N, C, H, W);
  } else {
    const int N = tmp_0;
    const int C = tmp_1;
    const int H = tmp_2;
    const int W = tmp_3;
    cudnnSetTensor4dDescriptor(*cudnn_desc, CUDNN_TENSOR_NCHW, cudnn_data_type,
                               N, C, H, W);
  }
}

cudnnTensorDescriptor_t *cudnn_desc_create(xhcl::tensor &tensor) {
  auto adims = tensor.t_desc->dims;
  auto atype = tensor.t_desc->type;
  auto f_tag = tensor.t_desc->ftag;
  auto cudnn_desc = new cudnnTensorDescriptor_t;
  cudnnCreateTensorDescriptor(cudnn_desc);
  int dim_size = adims.size();
  int tmp_0 = 1;
  int tmp_1 = 1;
  int tmp_2 = 1;
  int tmp_3 = 1;
  switch (dim_size) {
    case 4:
      tmp_0 = adims[0];
      tmp_1 = adims[1];
      tmp_2 = adims[2];
      tmp_3 = adims[3];
      break;
    case 3:
      tmp_1 = adims[0];
      tmp_2 = adims[1];
      tmp_3 = adims[2];
      break;
    case 2:
      tmp_2 = adims[0];
      tmp_3 = adims[1];
      break;
    case 1:
      tmp_3 = adims[0];
      break;
  }
  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  if (atype == xhcl::type::FP16) {
    cudnn_data_type = CUDNN_DATA_HALF;
  } else if (atype == xhcl::type::INT8) {
    cudnn_data_type = CUDNN_DATA_INT8;
  } 
  // else if (atype == xhcl::type::BF16) {
  //   cudnn_data_type = CUDNN_DATA_BFLOAT16;
  // }
  if (f_tag == xhcl::format_tag::NHWC) {
    const int N = tmp_0;
    const int C = tmp_3;
    const int H = tmp_1;
    const int W = tmp_2;
    cudnnSetTensor4dDescriptor(*cudnn_desc, CUDNN_TENSOR_NHWC, cudnn_data_type,
                               N, C, H, W);
  } else {
    const int N = tmp_0;
    const int C = tmp_1;
    const int H = tmp_2;
    const int W = tmp_3;
    cudnnSetTensor4dDescriptor(*cudnn_desc, CUDNN_TENSOR_NCHW, cudnn_data_type,
                               N, C, H, W);
  }
  return cudnn_desc;
}

void op_params_init(CudaParams *op_params, xhcl::handle &handle,
                    xhcl::tensor &input0_tensor, xhcl::tensor &input1_tensor,
                    xhcl::tensor &output_tensor, void *alpha0, void *alpha1,
                    void *beta) {
  op_params->cudnn_handle =
      static_cast<cudnnHandle_t *>((handle.getStream().getSyclQueue())[1]);

  op_params->input0_desc = new cudnnTensorDescriptor_t;
  op_params->input1_desc = new cudnnTensorDescriptor_t;
  op_params->output_desc = new cudnnTensorDescriptor_t;
  cudnn_desc_create(op_params->input0_desc, input0_tensor);
  cudnn_desc_create(op_params->input1_desc, input1_tensor);
  cudnn_desc_create(op_params->output_desc, output_tensor);

  op_params->alpha0 = (alpha0 == nullptr) ? new float(1.0f) : alpha0;
  op_params->alpha1 = (alpha1 == nullptr) ? new float(1.0f) : alpha1;
  op_params->beta = (beta == nullptr) ? new float(0.0f) : beta;
}

void op_params_pd_init(CudaParams *op_params, xhcl::op_t runway) {}

void op_params_free(CudaParams *op_params) {
  if (op_params->input0_desc != nullptr) {
    cudnnDestroyTensorDescriptor(*(op_params->input0_desc));
    delete op_params->input0_desc;
  }
  if (op_params->input1_desc != nullptr) {
    cudnnDestroyTensorDescriptor(*(op_params->input1_desc));
    delete op_params->input1_desc;
  }
  if (op_params->output_desc != nullptr) {
    cudnnDestroyTensorDescriptor(*(op_params->output_desc));
    delete op_params->output_desc;
  }
}
#endif


#ifdef AMD_PLATFORM
/* miopen common func */
void miopen_desc_create(miopenTensorDescriptor_t *miopen_desc,
                       xhcl::tensor &tensor) {
  auto adims = tensor.t_desc->dims;
  auto atype = tensor.t_desc->type;
  auto f_tag = tensor.t_desc->ftag;

  miopenCreateTensorDescriptor(miopen_desc);
  int dim_size = adims.size();
  int tmp_0 = 1;
  int tmp_1 = 1;
  int tmp_2 = 1;
  int tmp_3 = 1;
  switch (dim_size) {
    case 4:
      tmp_0 = adims[0];
      tmp_1 = adims[1];
      tmp_2 = adims[2];
      tmp_3 = adims[3];
      break;
    case 3:
      tmp_1 = adims[0];
      tmp_2 = adims[1];
      tmp_3 = adims[2];
      break;
    case 2:
      tmp_2 = adims[0];
      tmp_3 = adims[1];
      break;
    case 1:
      tmp_3 = adims[0];
      break;
  }
  auto miopen_data_type = miopenFloat;
  if (atype == xhcl::type::FP16) {
    miopen_data_type = miopenHalf;
  } else if (atype == xhcl::type::INT8) {
    miopen_data_type = miopenInt8;
  } else if (atype == xhcl::type::BF16) {
    miopen_data_type = miopenBFloat16;
  }
  
  miopenSet4dTensorDescriptor(*miopen_desc, miopen_data_type,
                              tmp_0, tmp_1, tmp_2, tmp_3);
}

miopenTensorDescriptor_t *miopen_desc_create(xhcl::tensor &tensor) {
  auto adims = tensor.t_desc->dims;
  auto atype = tensor.t_desc->type;
  auto f_tag = tensor.t_desc->ftag;
  auto miopen_desc = new miopenTensorDescriptor_t;
  miopenCreateTensorDescriptor(miopen_desc);
  int dim_size = adims.size();
  int tmp_0 = 1;
  int tmp_1 = 1;
  int tmp_2 = 1;
  int tmp_3 = 1;
  switch (dim_size) {
    case 4:
      tmp_0 = adims[0];
      tmp_1 = adims[1];
      tmp_2 = adims[2];
      tmp_3 = adims[3];
      break;
    case 3:
      tmp_1 = adims[0];
      tmp_2 = adims[1];
      tmp_3 = adims[2];
      break;
    case 2:
      tmp_2 = adims[0];
      tmp_3 = adims[1];
      break;
    case 1:
      tmp_3 = adims[0];
      break;
  }
  auto miopen_data_type = miopenFloat;
  if (atype == xhcl::type::FP16) {
    miopen_data_type = miopenHalf;
  } else if (atype == xhcl::type::INT8) {
    miopen_data_type = miopenInt8;
  } else if (atype == xhcl::type::BF16) {
    miopen_data_type = miopenBFloat16;
  }

  miopenSet4dTensorDescriptor(*miopen_desc, miopen_data_type,
                              tmp_0, tmp_1, tmp_2, tmp_3);

  return miopen_desc;
}

void op_params_init(RocmParams *op_params, xhcl::handle &handle,
                    xhcl::tensor &input0_tensor, xhcl::tensor &input1_tensor,
                    xhcl::tensor &output_tensor, void *alpha0, void *alpha1,
                    void *beta) {
  op_params->miopen_handle =
      static_cast<miopenHandle_t *>((handle.getStream().getSyclQueue())[1]);

  op_params->input0_desc = new miopenTensorDescriptor_t;
  op_params->input1_desc = new miopenTensorDescriptor_t;
  op_params->output_desc = new miopenTensorDescriptor_t;
  miopen_desc_create(op_params->input0_desc, input0_tensor);
  miopen_desc_create(op_params->input1_desc, input1_tensor);
  miopen_desc_create(op_params->output_desc, output_tensor);

  op_params->alpha0 = (alpha0 == nullptr) ? new float(1.0f) : alpha0;
  op_params->alpha1 = (alpha1 == nullptr) ? new float(1.0f) : alpha1;
  op_params->beta = (beta == nullptr) ? new float(0.0f) : beta;
}

void op_params_pd_init(RocmParams *op_params, xhcl::op_t runway) {}

void op_params_free(RocmParams *op_params) {
  if (op_params->input0_desc != nullptr) {
    miopenDestroyTensorDescriptor(*(op_params->input0_desc));
    delete op_params->input0_desc;
  }
  if (op_params->input1_desc != nullptr) {
    miopenDestroyTensorDescriptor(*(op_params->input1_desc));
    delete op_params->input1_desc;
  }
  if (op_params->output_desc != nullptr) {
    miopenDestroyTensorDescriptor(*(op_params->output_desc));
    delete op_params->output_desc;
  }
}
#endif