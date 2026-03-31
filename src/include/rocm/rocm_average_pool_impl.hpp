#ifndef __ROCM_AVERAGE_POOL_IMPL_HPP__
#define __ROCM_AVERAGE_POOL_IMPL_HPP__

#include "rocm_common_impl.hpp"
#include "sycl_average_pool_impl.hpp"

namespace xhcl {
namespace cnn {

// ROCM is the second choice;

class avgpool2d_rocm : public avgpool2d_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, xhcl::dims &kernel_size,
            xhcl::dims &stride, xhcl::dims padding) override;
  static std::unique_ptr<avgpool2d_factor> creator() {
    return std::make_unique<avgpool2d_rocm>();
  }
};

}  // namespace cnn
}  // namespace xhcl

#endif  // __ROCM_AVERAGE_POOL_IMPL_HPP__
