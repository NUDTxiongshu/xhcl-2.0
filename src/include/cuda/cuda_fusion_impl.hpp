#ifndef __CUDA_FUSION_IMPL_HPP__
#define __CUDA_FUSION_IMPL_HPP__

#include "cuda_common_impl.hpp"
#include "sycl_fusion_impl.hpp"

namespace xhcl {
namespace ops {

// CUDA is the second choice

class addmm_cuda : public fusion_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0,
            xhcl::tensor &input1, xhcl::tensor &input2,
            xhcl::tensor &output, void *alpha, void *beta) override;
  static std::unique_ptr<fusion_factor> creator() {
    return std::make_unique<addmm_cuda>();
  }
};
class bmm_cuda : public fusion_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0,
            xhcl::tensor &input1, xhcl::tensor &input2,
            xhcl::tensor &output, void *alpha, void *beta) override;
  static std::unique_ptr<fusion_factor> creator() {
    return std::make_unique<bmm_cuda>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_MEAN_IMPL_HPP__
