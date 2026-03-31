#ifndef __ROCM_ELEMENTWISE_IMPL_HPP__
#define __ROCM_ELEMENTWISE_IMPL_HPP__

#include "rocm_common_impl.hpp"
#include "sycl_elementwise_impl.hpp"

namespace xhcl {
namespace ops {

class mul_rocm : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<mul_rocm>();
  }
};

class add_rocm : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<add_rocm>();
  }
};

class maximum_rocm : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<maximum_rocm>();
  }
};

class minimum_rocm : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<minimum_rocm>();
  }
};

// class sqrt_rocm : public elementwise_factor {
//  public:
//   void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
//             xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
//             void *op_params, void *alpha0, void *alpha1, void *beta) override;
//   static std::unique_ptr<elementwise_factor> creator() {
//     return std::make_unique<sqrt_rocm>();
//   }
// };

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ELEMENTWISE_IMPL_HPP__
