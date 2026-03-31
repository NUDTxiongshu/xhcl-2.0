#ifndef __CNN_AVERAGE_POOL_WRAPPER_CPP__
#define __CNN_AVERAGE_POOL_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_average_pool_impl.hpp"
#endif
#include "sycl_average_pool_impl.hpp"

namespace xhcl {
namespace cnn {}  // namespace cnn

}  // namespace xhcl

#endif  // __CNN_AVERAGE_POOL_WRAPPER_CPP__
