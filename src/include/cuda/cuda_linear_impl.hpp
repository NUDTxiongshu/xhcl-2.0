#ifndef __CUDA_LINEAR_IMPL_HPP__
#define __CUDA_LINEAR_IMPL_HPP__

#include "cuda_common_impl.hpp"
#include "sycl_linear_impl.hpp"

namespace xhcl {
namespace ops {

// CUDA is the second choice

class linear_cuda : public linear_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::tensor &weight, xhcl::tensor &bias,
            bool aten_linear_option) override;
  static std::unique_ptr<linear_factor> creator() {
    return std::make_unique<linear_cuda>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_LINEAR_IMPL_HPP__
