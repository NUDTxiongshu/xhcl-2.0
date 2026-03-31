#ifndef __SYCL_IAMAX_IMPL_HPP__
#define __SYCL_IAMAX_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

#define MEAN_GROUP_SIZE 256
#define MAX_THREAD 256 * 128
#define VEC_SIZE 4
#define PINGPONG 2
namespace xhcl {
namespace ops {

// SYCL is the base impl.

class iamax_sycl : public iamax_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
            xhcl::tensor &output_tensor, void *_temp_mem_device) override;
  static std::unique_ptr<iamax_factor> creator() {
    return std::make_unique<iamax_sycl>();
  }
};

namespace iamax_base {

void iamax_fp32(xhcl::handle &handle, ::sycl::buffer<float> *input,
                ::sycl::buffer<int> *output, int input_size,
                void *temp_mem_device);
void iamax_fp16(xhcl::handle &handle, ::sycl::buffer<::sycl::half> *input,
                ::sycl::buffer<int> *output, int input_size,
                void *temp_mem_device);

}  // namespace iamax_base

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_IAMAX_IMPL_HPP__
