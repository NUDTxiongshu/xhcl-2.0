#ifndef __OPS_MATMUL_WRAPPER_CPP__
#define __OPS_MATMUL_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_matmul_impl.hpp"
#endif
#include "sycl_matmul_impl.hpp"

namespace xhcl {
namespace ops {

}  // namespace ops
}  // namespace xhcl

#endif  // __OPS_MATMUL_WRAPPER_CPP__
