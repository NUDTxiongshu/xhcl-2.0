#ifndef __CUDA_SCAL_IMPL_HPP__
#define __CUDA_SCAL_IMPL_HPP__

#include "cuda_common_impl.hpp"
#include "sycl_scal_impl.hpp"

namespace xhcl {
namespace ops {

class scal_cuda : public scal_factor {
 public:
  void impl(xhcl::handle &handle, int n, void *alpha, xhcl::tensor &x,
            int incx) override;
  static std::unique_ptr<scal_factor> creator() {
    return std::make_unique<scal_cuda>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_SCAL_IMPL_HPP__
