#ifndef __CUDA_ELEMENTWISE_IMPL_HPP__
#define __CUDA_ELEMENTWISE_IMPL_HPP__

#include "cuda_common_impl.hpp"
#include "sycl_elementwise_impl.hpp"

namespace xhcl {
namespace ops {

class mul_cuda : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<mul_cuda>();
  }
};

class add_cuda : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<add_cuda>();
  }
};

class maximum_cuda : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<maximum_cuda>();
  }
};

class minimum_cuda : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<minimum_cuda>();
  }
};

class sqrt_cuda : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<sqrt_cuda>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ELEMENTWISE_IMPL_HPP__
