#ifndef __CUDA_MEAN_IMPL_HPP__
#define __CUDA_MEAN_IMPL_HPP__

#include "cuda_common_impl.hpp"
#include "sycl_mean_impl.hpp"

namespace xhcl {
namespace ops {

class mean_alldims_row_cuda : public mean_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, int dimension = 0,
            void *op_params = nullptr) override;
  static std::unique_ptr<mean_factor> creator() {
    return std::make_unique<mean_alldims_row_cuda>();
  }
};

class mean_alldims_col_cuda : public mean_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, int dimension = 0,
            void *op_params = nullptr) override;
  static std::unique_ptr<mean_factor> creator() {
    return std::make_unique<mean_alldims_col_cuda>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_MEAN_IMPL_HPP__
