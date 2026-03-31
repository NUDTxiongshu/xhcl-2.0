#ifndef _OPS_SOFTMAX_IMPL_CPP_
#define _OPS_SOFTMAX_IMPL_CPP_

#ifdef NVIDIA_PLATFORM
#include "cuda_softmax_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_softmax_impl.hpp"
#endif

#include "sycl_softmax_impl.hpp"

#define SOFTMAX_GROUP_SIZE 256
#define N_LIMIT 4
#define BLOCK_GROUP_L 64
#define BLOCK_GROUP_S 32

namespace xhcl {
namespace ops {

softmax::softmax(xhcl::handle &handle, xhcl::op_t runway,
                 xhcl::SoftmaxMode_t mode, xhcl::tensor &input,
                 xhcl::tensor &output, void *alpha, void *beta)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _runway(runway),
      _mode(mode),
      _input_tensor(input),
      _output_tensor(output),
      _alpha(alpha),
      _beta(beta),
      _op_params(nullptr) {
  switch (runway) {
    case xhcl::op_t::softmax_fast:
      DEBUG(" ----- fast_softmax_forward INIT() \n");
      _func_impl = factor<softmax_factor>::create("softmax_fast");
      break;
    case xhcl::op_t::softmax_accurate:
      DEBUG(" ----- accurate_softmax_forward INIT() \n");
      _func_impl = factor<softmax_factor>::create("softmax_accurate");
      break;
    case xhcl::op_t::softmax_log:
      DEBUG(" ----- log_softmax_forward INIT() \n");
      _func_impl = factor<softmax_factor>::create("softmax_log");
      break;
    default:
      throw unimplemented("xhcl", "softmax", ": unsupport runway!");
      break;
  }

  // SYCL Params Calc
  auto N = (input.t_desc->dims)[0];
  const int block_per_row = N <= N_LIMIT ? BLOCK_GROUP_L : BLOCK_GROUP_S;
  ::sycl::queue *sycl_queue =
      static_cast<::sycl::queue *>(handle.getStream().getSyclQueue()[0]);
  this->_tmp_device =
      ::sycl::malloc_device(sizeof(float) * N * block_per_row, *sycl_queue);

  auto softmax_params = new xhcl::ops::softmax_params;
  softmax_params->group_size = SOFTMAX_GROUP_SIZE;
  softmax_params->tmp_device = &(_tmp_device);
  if (runway == xhcl::op_t::softmax_fast) {
    softmax_para_cal_fast(mode, input, softmax_params);
  } else {
    softmax_para_cal(mode, input, softmax_params);
  }

  _op_params = static_cast<void *>(softmax_params);
}

void softmax::run() {
  _func_impl.value()->impl(_handle, _mode, _input_tensor, _output_tensor,
                           _op_params, _alpha, _beta);
}

softmax::~softmax() {
  ::sycl::queue *sycl_queue =
      static_cast<::sycl::queue *>(_handle.getStream().getSyclQueue()[0]);
  ::sycl::free(this->_tmp_device, *sycl_queue);

  auto softmax_params = static_cast<xhcl::ops::softmax_params *>(_op_params);
  delete softmax_params;
}

}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_SOFTMAX_IMPL_CPP_
