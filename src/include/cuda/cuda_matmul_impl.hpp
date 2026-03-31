#ifndef __CUDA_MATMUL_IMPL_HPP__
#define __CUDA_MATMUL_IMPL_HPP__

#include "sycl_matmul_impl.hpp"
#include "cuda_common_impl.hpp"

namespace xhcl {
namespace ops {

// CUDA is the second choice;

class matmul_cuda : public matmul_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &tensor_l,
            xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
            void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<matmul_factor> creator() {
    return std::make_unique<matmul_cuda>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_MATMUL_IMPL_HPP__
