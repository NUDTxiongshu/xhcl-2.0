#ifndef __CUDA_SOFTMAX_IMPL_HPP__
#define __CUDA_SOFTMAX_IMPL_HPP__

#include "cuda_common_impl.hpp"
#include "sycl_softmax_impl.hpp"

namespace xhcl {
namespace ops {

// CUDA is the second choice
class softmax_fast_cuda : public softmax_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
            xhcl::tensor &input, xhcl::tensor &output, void *op_params,
            void *alpha, void *beta) override;
  static std::unique_ptr<softmax_factor> creator() {
    return std::make_unique<softmax_fast_cuda>();
  }
};

class softmax_accurate_cuda : public softmax_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
            xhcl::tensor &input, xhcl::tensor &output, void *op_params,
            void *alpha, void *beta) override;
  static std::unique_ptr<softmax_factor> creator() {
    return std::make_unique<softmax_accurate_cuda>();
  }
};

class softmax_log_cuda : public softmax_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
            xhcl::tensor &input, xhcl::tensor &output, void *op_params,
            void *alpha, void *beta) override;
  static std::unique_ptr<softmax_factor> creator() {
    return std::make_unique<softmax_log_cuda>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_SOFTMAX_IMPL_HPP__
