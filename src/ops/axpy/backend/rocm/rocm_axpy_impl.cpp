#ifndef __ROCM_AXPY_IMPL_CPP__
#define __ROCM_AXPY_IMPL_CPP__

#include "rocm_axpy_impl.hpp"

namespace xhcl {
namespace ops {

// -------------------rocm_axpy_tensor--------------------------
void axpy_rocm::impl(xhcl::handle &handle, int n, void *alpha,
                     xhcl::tensor &x, int incx, xhcl::tensor &y,
                     int incy) {
  DEBUG("rocblas axpy impl use tensor!\n");

  auto rocblas =
      static_cast<rocblas_handle *>((handle.getStream().getSyclQueue())[2]);

  float *x_data =
      static_cast<float *>(static_cast<tensor_data *>(x.ts_data)->getTensorPtr(
          handle, ROCM_BACKEND));
  float *y_data =
      static_cast<float *>(static_cast<tensor_data *>(y.ts_data)->getTensorPtr(
          handle, ROCM_BACKEND));
  float *alpha_data = static_cast<float *>(alpha);

  rocblas_saxpy(*rocblas, n, alpha_data, x_data, incx, y_data, incy);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_AXPY_IMPL_HPP__
