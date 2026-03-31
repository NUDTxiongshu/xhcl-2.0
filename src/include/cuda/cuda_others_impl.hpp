#ifndef __CUDA_OTHERS_IMPL_HPP__
#define __CUDA_OTHERS_IMPL_HPP__

#include "cuda_common_impl.hpp"
#include "sycl_others_impl.hpp"

namespace xhcl {
namespace ops {

// CUDA is the second choice

class dropout_cuda : public dropout_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::tensor &tag, float p, void *op_params) override;
  static std::unique_ptr<dropout_factor> creator() {
    return std::make_unique<dropout_cuda>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_OTHERS_IMPL_HPP__
