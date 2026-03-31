#ifndef __SYCL_OTHERS_IMPL_HPP__
#define __SYCL_OTHERS_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

namespace xhcl {
namespace ops {

class dropout_sycl : public dropout_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::tensor &tag, float p, void *op_params) override;
  static std::unique_ptr<dropout_factor> creator() {
    return std::make_unique<dropout_sycl>();
  }
};

class clamp_sycl : public clamp_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            void *lower_limit, void *upper_limit) override;
  static std::unique_ptr<clamp_factor> creator() {
    return std::make_unique<clamp_sycl>();
  }
};

class rsub_sycl : public rsub_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0, xhcl::tensor &input1,
            xhcl::tensor &output, void *alpha) override;
  static std::unique_ptr<rsub_factor> creator() {
    return std::make_unique<rsub_sycl>();
  }
};

namespace others_base {
void clamp_forward_fp32(::sycl::queue *sycl_queue,
                        ::sycl::buffer<float> *input_buffer,
                        ::sycl::buffer<float> *output_buffer, const size_t size,
                        void *lower_limit, void *upper_limit);

void clamp_forward_fp16(::sycl::queue *sycl_queue,
                        ::sycl::buffer<::sycl::half> *input_buffer,
                        ::sycl::buffer<::sycl::half> *output_buffer,
                        const size_t size, void *lower_limit,
                        void *upper_limit);

void dropout_forward_fp32(::sycl::queue *sycl_queue,
                          ::sycl::buffer<float> *input_buffer,
                          ::sycl::buffer<float> *output_buffer,
                          ::sycl::buffer<bool> *tag_buffer, const size_t size,
                          float p);

void dropout_forward_fp16(::sycl::queue *sycl_queue,
                          ::sycl::buffer<::sycl::half> *input_buffer,
                          ::sycl::buffer<::sycl::half> *output_buffer,
                          ::sycl::buffer<bool> *tag_buffer, const size_t size,
                          float p);

void rsub_forward_fp32(::sycl::queue *sycl_queue,
                       ::sycl::buffer<float> *input_buffer0,
                       ::sycl::buffer<float> *input_buffer1,
                       ::sycl::buffer<float> *output_buffer, const size_t size,
                       void *alpha);

void rsub_forward_fp16(::sycl::queue *sycl_queue,
                       ::sycl::buffer<::sycl::half> *input_buffer0,
                       ::sycl::buffer<::sycl::half> *input_buffer1,
                       ::sycl::buffer<::sycl::half> *output_buffer,
                       const size_t size, void *alpha);

}  // namespace others_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_OTHERS_IMPL_HPP__
