#ifndef __ROCM_IAMAX_IMPL_CPP__
#define __ROCM_IAMAX_IMPL_CPP__

#include "rocm_iamax_impl.hpp"

namespace xhcl {
namespace ops {

void iamax_rocm::impl(xhcl::handle &handle, xhcl::tensor &input,
                             xhcl::tensor &output, void *temp) {
  const size_t inputSize = input.t_desc->size;

  auto rocblas =
      static_cast<rocblas_handle *>((handle.getStream().getSyclQueue())[2]);

  auto rocm_data_type = rocblas_datatype_f32_r;

  void *d_input = (static_cast<tensor_data *>(input.ts_data)
                       ->getTensorPtr(handle, ROCM_BACKEND));
  void *h_output = (static_cast<tensor_data *>(output.ts_data)->getHostPtr());

  rocblas_status status =
      rocblas_isamax(*rocblas, inputSize, static_cast<float *>(d_input), 1,
                   static_cast<int *>(h_output));
  xhcl::memcpy_h2d(h_output, output);
  if (status != rocblas_status_success) {
    std::cerr << "Error in cublasIsamax!" << std::endl;
    return;
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_IAMAX_IMPL_HPP__
