#ifndef __CUDA_ACTIVATION_IMPL_HPP__
#define __CUDA_ACTIVATION_IMPL_HPP__

#include "src_common.hpp"
#include "cuda_common_impl.hpp"

namespace xhcl {
namespace ops {

class relu_cuda : public activation_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::op_t runway,
            xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
            void *alpha, void *beta) override;
  static std::unique_ptr<activation_factor> creator() {
    return std::make_unique<relu_cuda>();
  }
};

class sigmoid_cuda : public activation_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::op_t runway,
            xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
            void *alpha, void *beta) override;
  static std::unique_ptr<activation_factor> creator() {
    return std::make_unique<sigmoid_cuda>();
  }
};

class tanh_cuda : public activation_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::op_t runway,
            xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
            void *alpha, void *beta) override;
  static std::unique_ptr<activation_factor> creator() {
    return std::make_unique<tanh_cuda>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ACTIVATION_IMPL_HPP__
