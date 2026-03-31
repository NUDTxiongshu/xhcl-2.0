#ifndef __CNN_MAX_POOL_INDICES_WRAPPER_CPP__
#define __CNN_MAX_POOL_INDICES_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_max_pool_indices_impl.hpp"
#endif
#include "sycl_max_pool_indices_impl.hpp"


namespace xhcl {
namespace cnn {}  // namespace cnn

}  // namespace xhcl

#endif  // __CNN_MAX_POOL_INDICES_WRAPPER_CPP__
