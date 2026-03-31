#ifndef __CUDA_MAX_POOL_IMPL_HPP__
#define __CUDA_MAX_POOL_IMPL_HPP__

#include "sycl_max_pool_impl.hpp"
#include "cuda_common_impl.hpp"

namespace xhcl {
namespace cnn {

// CUDA is the second choice;

class maxpool2d_cuda : public maxpool2d_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::dims &kernel_size, xhcl::dims &stride, xhcl::dims dilation,
            xhcl::dims padding) override;
  static std::unique_ptr<maxpool2d_factor> creator() {
    return std::make_unique<maxpool2d_cuda>();
  }
};

}  // namespace cnn
}  // namespace xhcl

#endif  // __CUDA_MAX_POOL_IMPL_HPP__
