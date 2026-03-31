#ifndef __SYCL_ARANGE_IMPL_HPP__
#define __SYCL_ARANGE_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

namespace xhcl {
namespace ops {

class arange_sycl : public arange_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &output, void *start, void *end,
            void *step) override;
  static std::unique_ptr<arange_factor> creator() {
    return std::make_unique<arange_sycl>();
  }
};

namespace arange_base {
void arange_forward_fp32(::sycl::queue *sycl_queue,
                         ::sycl::buffer<float> *output_buffer, float start,
                         float end, float step);
}
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ARANGE_IMPL_HPP__
