#ifndef __CUDA_REMAINDER_IMPL_HPP__
#define __CUDA_REMAINDER_IMPL_HPP__

#include "cuda_common_impl.hpp"
#include "sycl_remainder_impl.hpp"

namespace xhcl {
namespace ops {

// CUDA is the second choice;

class remainder_fwd_cuda_factor : public remainder_factor {
 public:
  // not impl now
};

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_REMAINDER_IMPL_HPP__
