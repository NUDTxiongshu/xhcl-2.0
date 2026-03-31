#ifndef __CUDA_SCAL_IMPL_CPP__
#define __CUDA_SCAL_IMPL_CPP__

#include "cuda_scal_impl.hpp"

namespace xhcl {
namespace ops {

// -------------------cuda_scal_tensor--------------------------
void scal_cuda::impl(xhcl::handle &handle, int n, void *alpha,
                     xhcl::tensor &x, int incx) {
  DEBUG("cublas scal impl use tensor!\n");

  auto cublas =
      static_cast<cublasHandle_t *>((handle.getStream().getSyclQueue())[2]);

  float *x_data =
      static_cast<float *>(static_cast<tensor_data *>(x.ts_data)->getTensorPtr(
          handle, CUDA_BACKEND));
  float *alpha_data = static_cast<float *>(alpha);

  cublasSscal(*cublas, n, alpha_data, x_data, incx);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_SCAL_IMPL_HPP__
