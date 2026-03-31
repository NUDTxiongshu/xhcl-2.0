#ifndef __CUDA_AVERAGE_POOL_IMPL_HPP__
#define __CUDA_AVERAGE_POOL_IMPL_HPP__

#include "cuda_common_impl.hpp"
#include "sycl_average_pool_impl.hpp"

namespace xhcl {
namespace cnn {

// CUDA is the second choice;

class avgpool2d_cuda : public avgpool2d_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, xhcl::dims &kernel_size,
            xhcl::dims &stride, xhcl::dims padding) override;
  static std::unique_ptr<avgpool2d_factor> creator() {
    return std::make_unique<avgpool2d_cuda>();
  }
};

}  // namespace cnn
}  // namespace xhcl

#endif  // __CUDA_AVERAGE_POOL_IMPL_HPP__
