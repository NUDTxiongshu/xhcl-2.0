#ifndef __ONEAPI_CONV_IMPL_HPP__
#define __ONEAPI_CONV_IMPL_HPP__

#include "sycl_conv_impl.hpp"
#include "oneapi_common_impl.hpp"

namespace xhcl {
namespace cnn {

// ONEAPI is the second choice;

class direct_conv_oneapi : public convolution_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &filter, xhcl::tensor &output,
            xhcl::cnn::conv_params &params, void *alpha,
            void *beta) override;
  static std::unique_ptr<convolution_factor> creator() {
    return std::make_unique<direct_conv_oneapi>();
  }
};

}  // namespace cnn
}  // namespace xhcl

#endif  // __ONEAPI_CONV_IMPL_HPP__
