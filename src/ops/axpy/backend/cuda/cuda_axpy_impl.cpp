#ifndef __CUDA_AXPY_IMPL_CPP__
#define __CUDA_AXPY_IMPL_CPP__

#include "cuda_axpy_impl.hpp"

// #include "cublas_v2.h"

namespace xhcl {
namespace ops {

// -------------------cuda_axpy_tensor--------------------------
void axpy_cuda::impl(xhcl::handle &handle, int n, void *alpha,
                     xhcl::tensor &x, int incx, xhcl::tensor &y,
                     int incy) {
  DEBUG("cublas axpy impl use tensor!\n");

  auto cublas =
      static_cast<cublasHandle_t *>((handle.getStream().getSyclQueue())[2]);

  float *x_data =
      static_cast<float *>(static_cast<tensor_data *>(x.ts_data)->getTensorPtr(
          handle, CUDA_BACKEND));
  float *y_data =
      static_cast<float *>(static_cast<tensor_data *>(y.ts_data)->getTensorPtr(
          handle, CUDA_BACKEND));
  float *alpha_data = static_cast<float *>(alpha);

  cublasSaxpy(*cublas, n, alpha_data, x_data, incx, y_data, incy);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_AXPY_IMPL_HPP__
