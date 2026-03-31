#ifndef _OPS_ELEMENTWISE_IMPL_CPP_
#define _OPS_ELEMENTWISE_IMPL_CPP_

#ifdef NVIDIA_PLATFORM
#include "cuda_elementwise_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_elementwise_impl.hpp"
#endif

#include "sycl_elementwise_impl.hpp"

namespace xhcl {
namespace ops {

elementwise::elementwise(xhcl::handle &handle, xhcl::op_t runway,
                         xhcl::tensor &input0_tensor,
                         xhcl::tensor &input1_tensor,
                         xhcl::tensor &output_tensor, void *alpha0,
                         void *alpha1, void *beta)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _runway(runway),
      _input0_tensor(input0_tensor),
      _input1_tensor(input1_tensor),
      _output_tensor(output_tensor),
      _alpha0(alpha0),
      _alpha1(alpha1),
      _beta(beta),
      _op_params(nullptr) {
#ifdef NVIDIA_PLATFORM
  CudaParams *elementwise_op_params = new CudaParams;
  op_params_init(elementwise_op_params, handle, input0_tensor, input1_tensor,
                 output_tensor);
  auto elementwise_desc = new cudnnOpTensorDescriptor_t;
  cudnnCreateOpTensorDescriptor(elementwise_desc);
#endif

#ifdef AMD_PLATFORM

  RocmParams *elementwise_op_params = new RocmParams;
  op_params_init(elementwise_op_params, handle, input0_tensor, input1_tensor,
                 output_tensor);
#endif

  switch (runway) {
    case xhcl::op_t::add:

      _func_impl = factor<elementwise_factor>::create("add");
#ifdef NVIDIA_PLATFORM
      cudnnSetOpTensorDescriptor(*elementwise_desc, CUDNN_OP_TENSOR_ADD,
                                 CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN);
#endif
      break;
    case xhcl::op_t::sub:
      _func_impl = factor<elementwise_factor>::create("sub");
      break;
    case xhcl::op_t::mul:
      _func_impl = factor<elementwise_factor>::create("mul");
#ifdef NVIDIA_PLATFORM
      cudnnSetOpTensorDescriptor(*elementwise_desc, CUDNN_OP_TENSOR_MUL,
                                 CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN);
#endif
      break;
    case xhcl::op_t::div:
      _func_impl = factor<elementwise_factor>::create("div");
      break;
    case xhcl::op_t::pow:
      _func_impl = factor<elementwise_factor>::create("pow");
      break;
    case xhcl::op_t::maximum:
      _func_impl = factor<elementwise_factor>::create("maximum");
#ifdef NVIDIA_PLATFORM
      cudnnSetOpTensorDescriptor(*elementwise_desc, CUDNN_OP_TENSOR_MAX,
                                 CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN);
#endif
      break;
    case xhcl::op_t::minimum:
      _func_impl = factor<elementwise_factor>::create("minimum");
#ifdef NVIDIA_PLATFORM
      cudnnSetOpTensorDescriptor(*elementwise_desc, CUDNN_OP_TENSOR_MIN,
                                 CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN);
#endif
      break;
    case xhcl::op_t::eq:
      _func_impl = factor<elementwise_factor>::create("eq");
      break;
    case xhcl::op_t::gt:
      _func_impl = factor<elementwise_factor>::create("gt");
      break;
    case xhcl::op_t::lt:
      _func_impl = factor<elementwise_factor>::create("lt");
      break;
    case xhcl::op_t::ge:
      _func_impl = factor<elementwise_factor>::create("ge");
      break;
    case xhcl::op_t::bitwise_and:
      _func_impl = factor<elementwise_factor>::create("bitwise_and");
      break;
    case xhcl::op_t::bitwise_or:
      _func_impl = factor<elementwise_factor>::create("bitwise_or");
      break;
    case xhcl::op_t::bitwise_not:
      _func_impl = factor<elementwise_factor>::create("bitwise_not");
      break;
    case xhcl::op_t::bitwise_xor:
      _func_impl = factor<elementwise_factor>::create("bitwise_xor");
      break;
    case xhcl::op_t::bitwise_shift_left:
      _func_impl = factor<elementwise_factor>::create("bitwise_shift_left");
      break;
    case xhcl::op_t::bitwise_shift_right:
      _func_impl = factor<elementwise_factor>::create("bitwise_shift_right");
      break;
    case xhcl::op_t::neg:
      _func_impl = factor<elementwise_factor>::create("neg");
      break;
    case xhcl::op_t::reciprocal:
      _func_impl = factor<elementwise_factor>::create("reciprocal");
      break;
    case xhcl::op_t::max:
      _func_impl = factor<elementwise_factor>::create("max");
      break;
    case xhcl::op_t::min:
      _func_impl = factor<elementwise_factor>::create("min");
      break;
    case xhcl::op_t::divide_:
      _func_impl = factor<elementwise_factor>::create("divide");
      break;
    case xhcl::op_t::atan:
      _func_impl = factor<elementwise_factor>::create("atan");
      break;
    case xhcl::op_t::exp:
      _func_impl = factor<elementwise_factor>::create("exp");
      break;
    case xhcl::op_t::log:
      _func_impl = factor<elementwise_factor>::create("log");
      break;
    case xhcl::op_t::sqrt:
      _func_impl = factor<elementwise_factor>::create("sqrt");
#ifdef NVIDIA_PLATFORM
      cudnnSetOpTensorDescriptor(*elementwise_desc, CUDNN_OP_TENSOR_SQRT,
                                 CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN);
#endif
      break;
    case xhcl::op_t::cos:
      _func_impl = factor<elementwise_factor>::create("cos");
      break;
    case xhcl::op_t::sin:
      _func_impl = factor<elementwise_factor>::create("sin");
      break;
    default:
      throw unimplemented("xhcl", "elementwise", ": unsupport runway!");
      break;
  }
#ifdef NVIDIA_PLATFORM
  elementwise_op_params->op_desc = static_cast<void *>(elementwise_desc);
  _op_params = static_cast<void *>(elementwise_op_params);
#endif

#ifdef AMD_PLATFORM
  _op_params = static_cast<void *>(elementwise_op_params);
#endif
}

void elementwise::run() {
  _func_impl.value()->impl(_handle, _input0_tensor, _input1_tensor,
                           _output_tensor, _op_params, _alpha0, _alpha1, _beta);
}

elementwise::~elementwise() {
  if (_op_params != nullptr) {
#ifdef NVIDIA_PLATFORM
    auto elementwise_op_params = static_cast<struct CudaParams *>(_op_params);
    auto elementwise_desc = static_cast<cudnnOpTensorDescriptor_t *>(
        elementwise_op_params->op_desc);
    cudnnDestroyOpTensorDescriptor(*elementwise_desc);
    if (elementwise_desc != nullptr) {
      delete elementwise_desc;
    }

    op_params_free(elementwise_op_params);
    delete elementwise_op_params;
#endif

#ifdef AMD_PLATFORM
    auto elementwise_op_params = static_cast<struct RocmParams *>(_op_params);
    op_params_free(elementwise_op_params);
    delete elementwise_op_params;
#endif
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_ELEMENTWISE_IMPL_CPP_
