#ifndef __CUDA_AXPY_IMPL_HPP__
#define __CUDA_AXPY_IMPL_HPP__

#include "cuda_common_impl.hpp"
#include "sycl_axpy_impl.hpp"

namespace xhcl {
namespace ops {

class axpy_cuda : public axpy_factor {
 public:
  void impl(xhcl::handle &handle, int n, void *alpha, xhcl::tensor &x, int incx,
            xhcl::tensor &y, int incy) override;
  static std::unique_ptr<axpy_factor> creator() {
    return std::make_unique<axpy_cuda>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_AXPY_IMPL_HPP__
