#ifndef __CUDA_HANDLE_CPP__
#define __CUDA_HANDLE_CPP__

#include "handle_impl.hpp"

#include "cublas_v2.h"
#include "cuda_runtime.h"
#include "cudnn.h"

namespace xhcl {

void stream_attr_cuda_init(void *sycl_queue_t[]) {
  auto cudnn = new cudnnHandle_t;
  cudnnCreate(cudnn);
  sycl_queue_t[1] = static_cast<void *>(cudnn);

  auto cublas = new cublasHandle_t;
  cublasCreate(cublas);
  sycl_queue_t[2] = static_cast<void *>(cublas);
}

void stream_attr_cuda_release(void *sycl_queue_t[]) {
  if (sycl_queue_t[1] != nullptr) {
    auto cudnn_ptr = static_cast<cudnnHandle_t *>(sycl_queue_t[1]);
    cudnnDestroy(*cudnn_ptr);
    sycl_queue_t[1] = nullptr;
  }
  if (sycl_queue_t[2] != nullptr) {
    auto cublas_ptr = static_cast<cublasHandle_t *>(sycl_queue_t[2]);
    cublasDestroy(*cublas_ptr);
    sycl_queue_t[2] = nullptr;
  }
}

}  // namespace xhcl

#endif  // __CUDA_HANDLE_CPP__
