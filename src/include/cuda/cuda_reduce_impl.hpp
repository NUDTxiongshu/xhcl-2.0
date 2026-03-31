#ifndef __CUDA_REDUCEADD_IMPL_HPP__
#define __CUDA_REDUCEADD_IMPL_HPP__

#include "cuda_common_impl.hpp"
#include "sycl_reduce_impl.hpp"

namespace xhcl {
namespace ops {

// CUDA is the second choice;

class reduce_add_cuda : public reduce_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
            xhcl::tensor &output_tensor, void *cuda_params) override;
  static std::unique_ptr<reduce_factor> creator() {
    return std::make_unique<reduce_add_cuda>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_MAX_POOL_IMPL_HPP__
