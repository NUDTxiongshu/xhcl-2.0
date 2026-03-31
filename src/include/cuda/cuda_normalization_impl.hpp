#ifndef __CUDA_NORMALIZATION_IMPL_HPP__
#define __CUDA_NORMALIZATION_IMPL_HPP__

#include "sycl_normalization_impl.hpp"
#include "cuda_common_impl.hpp"

namespace xhcl {
namespace ops {

// CUDA is the second choice

class batchnormal_inference_cuda : public normalization_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, xhcl::tensor &gamma,
            xhcl::tensor &beta, xhcl::tensor &running_mean,
            xhcl::tensor &running_var, void *tmp_device,
            float epsilon) override;
  static std::unique_ptr<normalization_factor> creator() {
    return std::make_unique<batchnormal_inference_cuda>();
  }
};
}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_NORMALIZATION_IMPL_HPP__
