#ifndef __ROCM_DIRECT_CONV_IMPL_CPP__
#define __ROCM_DIRECT_CONV_IMPL_CPP__

#include "rocm_conv_impl.hpp"

namespace xhcl {
namespace cnn {

// ROCM is the second choice;

void implicit_gemm_rocm::impl(xhcl::handle &handle, xhcl::tensor &input,
                            xhcl::tensor &filter, xhcl::tensor &output,
                            xhcl::cnn::conv_params &params, void *alpha,
                            void *beta) {
  int N = params.n;
  int inC = params.c_in;
  int inH = params.in_h;
  int inW = params.in_w;
  int outC = params.c_out;
  int outH = params.out_h;
  int outW = params.out_w;
  int kernelH = params.k_h;
  int kernelW = params.k_w;
  int pad_h = params.h_pad;
  int pad_w = params.w_pad;
  int stride_h = params.h_stride;
  int stride_w = params.w_stride;

  int bpe = 4;
  auto itype = input.t_desc->type;
  auto miopen_data_type = miopenFloat;
  if (itype == xhcl::type::FP16) {
    miopen_data_type = miopenHalf;
    bpe = 2;
  } else if (itype == xhcl::type::INT8) {
    miopen_data_type = miopenInt8;
    bpe = 1;
  }

  auto miopen =
      static_cast<miopenHandle_t *>((handle.getStream().getSyclQueue())[1]);
  miopenTensorDescriptor_t *input_desc = miopen_desc_create(input);
  miopenTensorDescriptor_t* filter_desc = miopen_desc_create(filter);
  miopenTensorDescriptor_t *output_desc = miopen_desc_create(output);
  miopenSet4dTensorDescriptor(*input_desc, miopen_data_type, N, inC, inH, inW);
  miopenSet4dTensorDescriptor(*filter_desc, miopen_data_type, outC, inC, kernelH, kernelW);
  miopenSet4dTensorDescriptor(*output_desc, miopen_data_type, N, outC, outH, outW);

  miopenConvolutionDescriptor_t conv_desc;
  miopenCreateConvolutionDescriptor(&conv_desc);
  miopenInitConvolutionDescriptor(conv_desc,
                                  miopenConvolution,
                                  pad_h, pad_w,
                                  stride_h, stride_w,
                                  1, 1);

  size_t space_size = 0;

  miopenConvolutionForwardGetWorkSpaceSize(*miopen,
                                            *input_desc,
                                            *filter_desc,
                                            conv_desc,
                                            *output_desc,
                                            &space_size);

  void *workspace = nullptr;
  void *workspace_find = nullptr;

  auto alpha1 = 1.0f;
  auto beta1 = 0.0f;
  if (alpha != nullptr || beta != nullptr) {
    alpha1 = *static_cast<float *>(alpha);
    beta1 = *static_cast<float *>(beta);
  }

  void *dev_input = (static_cast<tensor_data *>(input.ts_data)
                         ->getTensorPtr(handle, ROCM_BACKEND));
  void *dev_kernel = (static_cast<tensor_data *>(filter.ts_data)
                          ->getTensorPtr(handle, ROCM_BACKEND));
  void *dev_output = (static_cast<tensor_data *>(output.ts_data)
                          ->getTensorPtr(handle, ROCM_BACKEND));

  const int request_algo_count = 1;
  int returned_algo_count = 0;
  miopenConvAlgoPerf_t perf_results[1];
  hipMalloc(&workspace_find, space_size);
  // miopenConvolutionFwdAlgoImplicitGEMM
  miopenFindConvolutionForwardAlgorithm(*miopen,
              *input_desc, dev_input,
              *filter_desc, dev_kernel,
              conv_desc,
              *output_desc, dev_output,
              request_algo_count,
              &returned_algo_count,
              perf_results,
              workspace_find,
              space_size,
              false);
              
  miopenConvFwdAlgorithm_t alg_kind = perf_results[0].fwd_algo;
  space_size = perf_results[0].memory;
  hipMalloc(&workspace, space_size);
  miopenConvolutionForward(*miopen, &alpha1, *input_desc, dev_input,
                                  *filter_desc, dev_kernel, conv_desc, alg_kind,
                                  &beta1, *output_desc, dev_output, 
                                  workspace, space_size);

  hipFree(workspace);
  hipFree(workspace_find);
  miopenDestroyTensorDescriptor(*input_desc);
  miopenDestroyTensorDescriptor(*output_desc);
  miopenDestroyTensorDescriptor(*filter_desc);
  miopenDestroyConvolutionDescriptor(conv_desc);
  delete input_desc;
  delete output_desc;
}

}  // namespace cnn
}  // namespace xhcl

#endif  // __ROCM_CONV_IMPL_CPP__
