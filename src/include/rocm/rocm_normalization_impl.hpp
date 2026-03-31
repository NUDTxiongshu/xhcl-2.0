#ifndef __ROCM_NORMALIZATION_IMPL_HPP__
#define __ROCM_NORMALIZATION_IMPL_HPP__

#include "sycl_normalization_impl.hpp"
#include "rocm_common_impl.hpp"

namespace xhcl {
namespace ops {

// ROCM is the second choice

class batchnormal_inference_rocm : public normalization_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, xhcl::tensor &gamma,
            xhcl::tensor &beta, xhcl::tensor &running_mean,
            xhcl::tensor &running_var, void *tmp_device,
            float epsilon) override;
  static std::unique_ptr<normalization_factor> creator() {
    return std::make_unique<batchnormal_inference_rocm>();
  }
};
}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_NORMALIZATION_IMPL_HPP__
