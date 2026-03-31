#ifndef _OPS_NORMALIZATION_BASE_CPP_
#define _OPS_NORMALIZATION_BASE_CPP_

#ifdef NVIDIA_PLATFORM
#include "cuda_normalization_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_normalization_impl.hpp"
#endif

#include "sycl_normalization_impl.hpp"

namespace xhcl {
namespace ops {

normalization::normalization(xhcl::handle &handle, xhcl::op_t runway,
                             xhcl::tensor &input, xhcl::tensor &output,
                             xhcl::tensor &gamma, xhcl::tensor &beta,
                             xhcl::tensor &running_mean,
                             xhcl::tensor &running_var, float epsilon,
                             float momentum)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _input(input),
      _output(output),
      _gamma(gamma),
      _beta(beta),
      _running_mean(running_mean),
      _running_var(running_var),
      _epsilon(epsilon),
      _runway(runway) {
  auto input_shape = input.t_desc->dims;
  auto C = input_shape[1];
  auto N = input_shape[0];
  auto data_type = xhcl::type::DOUBLE;//input.t_desc->type;

  // printf("data_type = %d\n",data_type);
  switch (runway) {
    case xhcl::op_t::batch_norm:
      _func_impl = factor<normalization_factor>::create("batchnormal");
      _handle.init_temp_mem(2 * C, data_type);
      _temp_mem_device = handle.get_temp_mem();
      break;
    case xhcl::op_t::layer_norm:
      _func_impl = factor<normalization_factor>::create("layernormal");
      handle.init_temp_mem(2 * N, data_type);
      _temp_mem_device = handle.get_temp_mem();
      break;
    case xhcl::op_t::batch_norm_inference:
      _func_impl =
          factor<normalization_factor>::create("batchnormal_inference");
      break;
    case xhcl::op_t::layer_norm_inference:
      _func_impl =
          factor<normalization_factor>::create("layernormal_inference");
      break;
    default:
      printf("not support now!\n");
      break;
  }
}

normalization::normalization(xhcl::handle &handle, xhcl::op_t runway,
                             xhcl::tensor &input, xhcl::tensor &output,
                             xhcl::tensor &gamma, xhcl::tensor &beta,
                             float epsilon)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _input(input),
      _output(output),
      _gamma(gamma),
      _beta(beta),
      _running_mean(gamma),
      _running_var(beta),
      _epsilon(epsilon),
      _runway(runway) {
  auto input_shape = input.t_desc->dims;
  auto input_format = input.t_desc->ftag;
  auto C =
      input_format == xhcl::format_tag::NHWC ? input_shape[3] : input_shape[1];
  auto N = input_shape[0];
  auto data_type = input.t_desc->type;
  switch (runway) {
    case xhcl::op_t::batch_norm:
      _func_impl = factor<normalization_factor>::create("batchnormal");
      _handle.init_temp_mem(2 * C, data_type);
      _temp_mem_device = handle.get_temp_mem();
      break;
    case xhcl::op_t::layer_norm:
      _func_impl = factor<normalization_factor>::create("layernormal");
      handle.init_temp_mem(2 * N, data_type);
      _temp_mem_device = handle.get_temp_mem();
      break;
    case xhcl::op_t::rms_norm:
      _func_impl = factor<normalization_factor>::create("rmsnormal");
      break;
    case xhcl::op_t::batch_norm_inference:
      _func_impl =
          factor<normalization_factor>::create("batchnormal_inference");
      break;
    case xhcl::op_t::layer_norm_inference:
      _func_impl =
          factor<normalization_factor>::create("layernormal_inference");
      break;
    default:
      DEBUG("not support now!\n");
      break;
  }
}

normalization::normalization(xhcl::handle &handle, xhcl::op_t runway,
                             xhcl::tensor &input, xhcl::tensor &output,
                             xhcl::tensor &gamma,
                             float epsilon)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _input(input),
      _output(output),
      _gamma(gamma),
      _beta(gamma),
      _running_mean(gamma),
      _running_var(gamma),
      _epsilon(epsilon),
      _runway(runway) {
  auto input_shape = input.t_desc->dims;
  auto input_format = input.t_desc->ftag;
  auto C =
      input_format == xhcl::format_tag::NHWC ? input_shape[3] : input_shape[1];
  auto N = input_shape[0];
  auto data_type = input.t_desc->type;
  switch (runway) {
    case xhcl::op_t::rms_norm:
      _func_impl = factor<normalization_factor>::create("rmsnormal");
      break;
    default:
      DEBUG("not support now!\n");
      break;
  }
}

void normalization::run() {
  _func_impl.value()->impl(_handle, _input, _output, _gamma, _beta,
                           _running_mean, _running_var, this->_temp_mem_device,
                           _epsilon);
}

// void normalization::run(const xhcl::handle::stream &stream,
//                         xhcl::buffer &input, xhcl::buffer &output,
//                         xhcl::buffer &gamma, xhcl::buffer &beta,
//                         xhcl::buffer &running_mean,
//                         xhcl::buffer &running_var, float epsilon) {
//   if (_desc.getRunWay() == xhcl::op_t::batch_norm) {
//     DEBUG("--- batch_normalization INIT()\n");
//     normalization_impl.batch_normalization(stream, input, output, gamma,
//     beta,
//                                            running_mean, running_var,
//                                            this->_temp_mem_device, epsilon);
//   } else {
//     throw unimplemented("xhcl", "normalization",
//                         "normalization not support method!");
//   }
// }

// void normalization::run(const xhcl::handle::stream &stream,
//                         xhcl::buffer &input, xhcl::buffer &output,
//                         xhcl::buffer &gamma, xhcl::buffer &beta) {
//   if (_desc.getRunWay() == xhcl::op_t::layer_norm) {
//     DEBUG("--- batch_normalization INIT()\n");
//     normalization_impl.layer_normalization(stream, input, output, gamma,
//     beta,
//                                            this->_temp_mem_device);
//   } else {
//     throw unimplemented("xhcl", "normalization",
//                         "normalization not support method!");
//   }
// }

}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_MEAN_BASE_CPP_
