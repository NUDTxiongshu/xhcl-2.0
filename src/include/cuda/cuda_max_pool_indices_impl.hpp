#ifndef __CUDA_MAX_POOL_INDICES_IMPL_HPP__
#define __CUDA_MAX_POOL_INDICES_IMPL_HPP__

#include "sycl_max_pool_indices_impl.hpp"
#include "cuda_common_impl.hpp"

namespace xhcl {
namespace cnn {

// CUDA is the second choice;

class cuda_max_pool_indices_tensor : public sycl_max_pool_indices_tensor {
 public:
  void max_pool2d_indices(xhcl::handle &handle, xhcl::tensor &input,
                          xhcl::tensor &output,
                          xhcl::tensor &output_indices,
                          xhcl::dims kernel_size, xhcl::dims stride,
                          xhcl::dims dilation, bool ceil_mode,
                          xhcl::dims padding);
};

}  // namespace cnn
}  // namespace xhcl

#endif  // __CUDA_MAX_POOL_IMPL_HPP__
