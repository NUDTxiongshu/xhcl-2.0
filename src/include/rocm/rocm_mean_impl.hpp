#ifndef __ROCM_MEAN_IMPL_HPP__
#define __ROCM_MEAN_IMPL_HPP__

#include "rocm_common_impl.hpp"
#include "sycl_mean_impl.hpp"

namespace xhcl {
namespace ops {

class mean_alldims_row_rocm : public mean_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, int dimension = 0,
            void *op_params = nullptr) override;
  static std::unique_ptr<mean_factor> creator() {
    return std::make_unique<mean_alldims_row_rocm>();
  }
};

class mean_alldims_col_rocm : public mean_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, int dimension = 0,
            void *op_params = nullptr) override;
  static std::unique_ptr<mean_factor> creator() {
    return std::make_unique<mean_alldims_col_rocm>();
  }
};

class mean_singledim_row_rocm : public mean_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, int dimension = 0,
            void *op_params = nullptr) override;
  static std::unique_ptr<mean_factor> creator() {
    return std::make_unique<mean_singledim_row_rocm>();
  }
};

class mean_singledim_col_rocm : public mean_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, int dimension = 0,
            void *op_params = nullptr) override;
  static std::unique_ptr<mean_factor> creator() {
    return std::make_unique<mean_singledim_col_rocm>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_MEAN_IMPL_HPP__
