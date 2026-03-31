#ifndef __CUDA_IAMAX_IMPL_CPP__
#define __CUDA_IAMAX_IMPL_CPP__

#include "cuda_iamax_impl.hpp"

namespace xhcl {
namespace ops {

void iamax_cuda::impl(xhcl::handle &handle, xhcl::tensor &input,
                             xhcl::tensor &output, void *temp) {
  // 创建 cuDNN 和 cuBLAS 句柄
  const size_t inputSize = input.t_desc->size;
  auto cublasHandle =
      static_cast<cublasHandle_t *>((handle.getStream().getSyclQueue())[2]);

  auto cuda_data_type = CUDA_R_32F;

  // 分配 GPU 内存
  void *d_input = (static_cast<tensor_data *>(input.ts_data)
                       ->getTensorPtr(handle, CUDA_BACKEND));
  void *h_output = (static_cast<tensor_data *>(output.ts_data)->getHostPtr());

  //   output_idx.resize(1);  // 为索引分配空间

  // 调用 cuBLAS 函数，查找最大值的索引
  cublasStatus_t status =
      cublasIsamax(*cublasHandle, inputSize, static_cast<float *>(d_input), 1,
                   static_cast<int *>(h_output));
  xhcl::memcpy_h2d(h_output, output);
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::cerr << "Error in cublasIsamax!" << std::endl;
    return;
  }

  // 将结果复制回主机内存
}

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_IAMAX_IMPL_HPP__
