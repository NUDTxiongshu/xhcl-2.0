#ifndef __SYCL_SCAL_IMPL_HPP__
#define __SYCL_SCAL_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

namespace xhcl {
namespace ops {

class scal_sycl : public scal_factor {
 public:
  void impl(xhcl::handle &handle, int n, void *alpha, xhcl::tensor &x,
            int incx) override;
  static std::unique_ptr<scal_factor> creator() {
    return std::make_unique<scal_sycl>();
  }
};

namespace scal_base {
void scal_forward_fp32(::sycl::queue *sycl_queue, int n, float *alpha,
                       ::sycl::buffer<float> *x_buffer, int incx);
}
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_SCAL_IMPL_HPP__
