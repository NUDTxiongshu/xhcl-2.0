#ifndef __SYCL_SWIGLU_IMPL_HPP__
#define __SYCL_SWIGLU_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

namespace xhcl {
namespace ops {

class swiglu_sycl : public swiglu_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &weight,
            xhcl::tensor &bias, xhcl::tensor &output, float beta) override;
  static std::unique_ptr<swiglu_factor> creator() {
    return std::make_unique<swiglu_sycl>();
  }
};

namespace swiglu_base {
void swiglu_fp32(xhcl::handle &handle, ::sycl::buffer<float> *input,
                    ::sycl::buffer<float> *weight, ::sycl::buffer<float> *bias,
                    ::sycl::buffer<float> *output, float beta, int M, int N, int K);
void swiglu_fp16(xhcl::handle &handle, ::sycl::buffer<::sycl::half> *input,
                    ::sycl::buffer<::sycl::half> *weight, ::sycl::buffer<::sycl::half> *bias,
                    ::sycl::buffer<::sycl::half> *output, float beta, int M, int N, int K);
}
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_SWIGLU_IMPL_HPP__
