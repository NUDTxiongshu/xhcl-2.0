#ifndef __SYCL_HISTGRAM_IMPL_HPP__
#define __SYCL_HISTGRAM_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

namespace xhcl {
namespace ops {

class histgram_sycl : public histgram_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, int num_levels, float lower_level,
            float upper_level) override;
  static std::unique_ptr<histgram_factor> creator() {
    return std::make_unique<histgram_sycl>();
  }
};

namespace histgram_base {
void histgram_fp32(xhcl::handle &handle, ::sycl::buffer<float> *input,
                    ::sycl::buffer<int> *output, int num_levels,
                    float lower_level, float upper_level, int data_size);
void histgram_fp16(xhcl::handle &handle, ::sycl::buffer<::sycl::half> *input,
                    ::sycl::buffer<int> *output, int num_levels,
                    float lower_level, float upper_level, int data_size);
}
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_HISTGRAM_IMPL_HPP__
