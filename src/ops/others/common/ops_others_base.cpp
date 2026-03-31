#ifndef _OPS_OTHERS_IMPL_CPP_
#define _OPS_OTHERS_IMPL_CPP_

#ifdef NVIDIA_PLATFORM
#include "cuda_others_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_others_impl.hpp"
#endif

#include "sycl_others_impl.hpp"

namespace xhcl {
namespace ops {

dropout::dropout(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
                 xhcl::tensor &output, float p)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _runway(runway),
      _input(input),
      _output(output),
      _p(p),
      _tag(xhcl::tensor(handle, {static_cast<int64_t>(input.t_desc->size)},
                        xhcl::type::BOOL, xhcl::format_tag::DEFAULT)),
      _op_params(nullptr) {
  switch (runway) {
    case xhcl::op_t::forward:
      _func_impl = factor<dropout_factor>::create("dropout");
      break;
    default:
      throw unimplemented("xhcl", "dropout", ": unsupport runway!");
      break;
  }
#ifdef NVIDIA_PLATFORM
  CudaParams *dropout_op_params = new CudaParams;
  op_params_init(dropout_op_params, handle, input, input, output);

  dropout_op_params->workspace = nullptr;
  dropout_op_params->workspace_size = 0;
  cudnnDropoutGetStatesSize(*(dropout_op_params->cudnn_handle),
                            &(dropout_op_params->workspace_size));
  cudaMalloc(&(dropout_op_params->workspace),
             dropout_op_params->workspace_size);

  auto dropout_desc = new cudnnDropoutDescriptor_t;
  cudnnCreateDropoutDescriptor(dropout_desc);
  cudnnSetDropoutDescriptor(*dropout_desc, *(dropout_op_params->cudnn_handle),
                            p, dropout_op_params->workspace,
                            dropout_op_params->workspace_size, 1);
  dropout_op_params->op_desc = static_cast<void *>(dropout_desc);

  dropout_op_params->workspace0 = nullptr;
  dropout_op_params->workspace0_size = 0;
  cudnnDropoutGetReserveSpaceSize(*(dropout_op_params->input0_desc),
                                  &(dropout_op_params->workspace0_size));
  cudaMalloc(&(dropout_op_params->workspace0),
             dropout_op_params->workspace0_size);

  _op_params = static_cast<void *>(dropout_op_params);
#endif

#ifdef AMD_PLATFORM
  RocmParams *dropout_op_params = new RocmParams;
  op_params_init(dropout_op_params, handle, input, input, output);

  dropout_op_params->workspace = nullptr;
  dropout_op_params->workspace_size = 0;
  miopenDropoutGetStatesSize(*(dropout_op_params->miopen_handle),
                            &(dropout_op_params->workspace_size));
  hipMalloc(&(dropout_op_params->workspace),
             dropout_op_params->workspace_size);

  auto dropout_desc = new miopenDropoutDescriptor_t;
  miopenCreateDropoutDescriptor(dropout_desc);
  unsigned long long seed = 12345ULL;
  miopenSetDropoutDescriptor(*dropout_desc, *(dropout_op_params->miopen_handle),
                            p, dropout_op_params->workspace,
                            dropout_op_params->workspace_size, seed, false, false, MIOPEN_RNG_PSEUDO_XORWOW);
  dropout_op_params->op_desc = static_cast<void *>(dropout_desc);

  dropout_op_params->workspace0 = nullptr;
  dropout_op_params->workspace0_size = 0;
  miopenDropoutGetReserveSpaceSize(*(dropout_op_params->input0_desc),
                                  &(dropout_op_params->workspace0_size));
  hipMalloc(&(dropout_op_params->workspace0),
             dropout_op_params->workspace0_size);

  _op_params = static_cast<void *>(dropout_op_params);
#endif

  auto input_size = input.t_desc->size;
  // random array
  std::random_device rd;
  static std::mt19937 mt(rd());
  std::bernoulli_distribution bnl_dist(p);
  bool *tag;
  tag = new bool[input_size];
  for (int i = 0; i < input_size; i++) {
    if (bnl_dist(mt) == false) {
      tag[i] = true;
    } else {
      tag[i] = false;
    }
  }
  xhcl::memcpy_h2d(tag, _tag);
  delete[] tag;
}

void dropout::run() {
  _func_impl.value()->impl(_handle, _input, _output, _tag, _p, _op_params);
}

dropout::~dropout() {
  if (_op_params != nullptr) {
#ifdef NVIDIA_PLATFORM
    auto dropout_op_params = static_cast<struct CudaParams *>(_op_params);

    cudaFree(dropout_op_params->workspace);
    cudaFree(dropout_op_params->workspace0);
    auto dropout_desc =
        static_cast<cudnnDropoutDescriptor_t *>(dropout_op_params->op_desc);
    cudnnDestroyDropoutDescriptor(*dropout_desc);
    if (dropout_desc != nullptr) {
      delete dropout_desc;
    }

    op_params_free(dropout_op_params);
    delete dropout_op_params;
#endif

#ifdef AMD_PLATFORM
    auto dropout_op_params = static_cast<struct RocmParams *>(_op_params);

    hipFree(dropout_op_params->workspace);
    hipFree(dropout_op_params->workspace0);
    auto dropout_desc =
        static_cast<miopenDropoutDescriptor_t *>(dropout_op_params->op_desc);
    miopenDestroyDropoutDescriptor(*dropout_desc);
    if (dropout_desc != nullptr) {
      delete dropout_desc;
    }

    op_params_free(dropout_op_params);
    delete dropout_op_params;
#endif
  }
}

clamp::clamp(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
             xhcl::tensor &output, void *lower_limit, void *upper_limit)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _runway(runway),
      _input(input),
      _output(output),
      _lower_limit(lower_limit),
      _upper_limit(upper_limit) {
  switch (runway) {
    case xhcl::op_t::forward:
      _func_impl = factor<clamp_factor>::create("clamp");
      break;
    default:
      throw unimplemented("xhcl", "clamp", ": unsupport runway!");
      break;
  }
}

void clamp::run() {
  _func_impl.value()->impl(_handle, _input, _output, _lower_limit,
                           _upper_limit);
}

rsub::rsub(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input0,
           xhcl::tensor &input1, xhcl::tensor &output, void *alpha)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _runway(runway),
      _input0(input0),
      _input1(input1),
      _output(output),
      _alpha(alpha) {
  switch (runway) {
    case xhcl::op_t::forward:
      _func_impl = factor<rsub_factor>::create("rsub");
      break;
    default:
      throw unimplemented("xhcl", "rsub", ": unsupport runway!");
      break;
  }
}

void rsub::run() {
  _func_impl.value()->impl(_handle, _input0, _input1, _output, _alpha);
}

}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_OTHERS_IMPL_CPP_
