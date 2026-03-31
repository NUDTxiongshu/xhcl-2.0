#ifndef __CUDA_CONV_BACKWARD_DATA_IMPL_HPP__
#define __CUDA_CONV_BACKWARD_DATA_IMPL_HPP__

#include "sycl_conv_impl.hpp"
#include "cuda_common_impl.hpp"

namespace xhcl {
namespace cnn {

class conv_bwd_data_cuda : public convolution_backward_data_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &grad_output,
            xhcl::tensor &filter, xhcl::tensor &grad_input,
            xhcl::cnn::conv_params &params, void *alpha,
            void *beta) override;
  static std::unique_ptr<convolution_backward_data_factor> creator() {
    return std::make_unique<conv_bwd_data_cuda>();
  }
};

}  // namespace cnn
}  // namespace xhcl

#endif  // __CUDA_CONV_BACKWARD_DATA_IMPL_HPP__
