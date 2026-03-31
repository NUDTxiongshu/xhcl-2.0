#ifndef __CUDA_IAMAX_IMPL_HPP__
#define __CUDA_IAMAX_IMPL_HPP__

#include "cuda_common_impl.hpp"
#include "sycl_iamax_impl.hpp"

namespace xhcl {
namespace ops {

// CUDA is the second choice;

class iamax_cuda : public iamax_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
            xhcl::tensor &output_tensor, void *_temp_mem_device) override;
  static std::unique_ptr<iamax_factor> creator() {
    return std::make_unique<iamax_cuda>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_MAX_POOL_IMPL_HPP__
