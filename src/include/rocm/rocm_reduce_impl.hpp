#ifndef __ROCM_REDUCEADD_IMPL_HPP__
#define __ROCM_REDUCEADD_IMPL_HPP__

#include "rocm_common_impl.hpp"
#include "sycl_reduce_impl.hpp"

namespace xhcl {
namespace ops {

// ROCM is the second choice;

class reduce_add_rocm : public reduce_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
            xhcl::tensor &output_tensor, void *rocm_params) override;
  static std::unique_ptr<reduce_factor> creator() {
    return std::make_unique<reduce_add_rocm>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_MAX_POOL_IMPL_HPP__
