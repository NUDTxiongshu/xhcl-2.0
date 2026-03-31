#ifndef __ROCM_SCAL_IMPL_CPP__
#define __ROCM_SCAL_IMPL_CPP__

#include "rocm_scal_impl.hpp"

namespace xhcl {
namespace ops {

// -------------------rocm_scal_tensor--------------------------
void scal_rocm::impl(xhcl::handle &handle, int n, void *alpha,
                     xhcl::tensor &x, int incx) {
  DEBUG("rocblas scal impl use tensor!\n");

  auto rocblas =
      static_cast<rocblas_handle *>((handle.getStream().getSyclQueue())[2]);

  float *x_data =
      static_cast<float *>(static_cast<tensor_data *>(x.ts_data)->getTensorPtr(
          handle, ROCM_BACKEND));
  float *alpha_data = static_cast<float *>(alpha);

  rocblas_sscal(*rocblas, n, alpha_data, x_data, incx);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_SCAL_IMPL_HPP__
