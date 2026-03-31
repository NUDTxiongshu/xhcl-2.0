#ifndef __ROCM_HANDLE_CPP__
#define __ROCM_HANDLE_CPP__

#include "handle_impl.hpp"

#define __HIP_PLATFORM_AMD__
#include "hip/hip_runtime.h"
#include "rocblas/rocblas.h"
#include "miopen/miopen.h"

namespace xhcl {

void stream_attr_rocm_init(void *sycl_queue_t[]) {
  auto miopen = new miopenHandle_t;
  miopenCreate(miopen);
  sycl_queue_t[1] = static_cast<void *>(miopen);

  auto rocblas = new rocblas_handle;
  rocblas_create_handle(rocblas);
  sycl_queue_t[2] = static_cast<void *>(rocblas);
}

void stream_attr_rocm_release(void *sycl_queue_t[]) {
  if (sycl_queue_t[1] != nullptr) {
    auto miopen_ptr = static_cast<miopenHandle_t *>(sycl_queue_t[1]);
    miopenDestroy(*miopen_ptr);
    sycl_queue_t[1] = nullptr;
  }
  if (sycl_queue_t[2] != nullptr) {
    auto rocblas_ptr = static_cast<rocblas_handle *>(sycl_queue_t[2]);
    rocblas_destroy_handle(*rocblas_ptr);
    sycl_queue_t[2] = nullptr;
  }
}

}  // namespace xhcl

#endif  // __ROCM_HANDLE_CPP__
