#ifndef __ROCM_MATMUL_IMPL_HPP__
#define __ROCM_MATMUL_IMPL_HPP__

#include "sycl_matmul_impl.hpp"
#include "rocm_common_impl.hpp"

namespace xhcl {
namespace ops {

// ROCM is the second choice;

class matmul_rocm : public matmul_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &tensor_l,
            xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
            void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<matmul_factor> creator() {
    return std::make_unique<matmul_rocm>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_MATMUL_IMPL_HPP__
