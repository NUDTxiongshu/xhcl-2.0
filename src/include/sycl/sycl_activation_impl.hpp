#ifndef __SYCL_ACTIVATION_IMPL_HPP__
#define __SYCL_ACTIVATION_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

namespace xhcl {
namespace ops {

class relu_sycl : public activation_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::op_t runway,
            xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
            void *alpha, void *beta) override;
  static std::unique_ptr<activation_factor> creator() {
    return std::make_unique<relu_sycl>();
  }
};

class gelu_sycl : public activation_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::op_t runway,
            xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
            void *alpha, void *beta) override;
  static std::unique_ptr<activation_factor> creator() {
    return std::make_unique<gelu_sycl>();
  }
};

class sigmoid_sycl : public activation_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::op_t runway,
            xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
            void *alpha, void *beta) override;
  static std::unique_ptr<activation_factor> creator() {
    return std::make_unique<sigmoid_sycl>();
  }
};

class silu_sycl : public activation_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::op_t runway,
            xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
            void *alpha, void *beta) override;
  static std::unique_ptr<activation_factor> creator() {
    return std::make_unique<silu_sycl>();
  }
};

class tanh_sycl : public activation_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::op_t runway,
            xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
            void *alpha, void *beta) override;
  static std::unique_ptr<activation_factor> creator() {
    return std::make_unique<tanh_sycl>();
  }
};

namespace activation_base {
void relu_forward_fp32(::sycl::queue *sycl_queue,
                       ::sycl::buffer<float> *input_buffer,
                       ::sycl::buffer<float> *output_buffer, void *alpha,
                       void *beta, size_t size);
void relu_forward_fp16(::sycl::queue *sycl_queue,
                       ::sycl::buffer<::sycl::half> *input_buffer,
                       ::sycl::buffer<::sycl::half> *output_buffer, void *alpha,
                       void *beta, size_t size);

void gelu_forward_fp32(::sycl::queue *sycl_queue,
                       ::sycl::buffer<float> *input_buffer,
                       ::sycl::buffer<float> *output_buffer, void *alpha,
                       void *beta, size_t size);
void gelu_forward_fp16(::sycl::queue *sycl_queue,
                       ::sycl::buffer<::sycl::half> *input_buffer,
                       ::sycl::buffer<::sycl::half> *output_buffer, void *alpha,
                       void *beta, size_t size);

void sigmoid_forward_fp32(::sycl::queue *sycl_queue,
                          ::sycl::buffer<float> *input_buffer,
                          ::sycl::buffer<float> *output_buffer, void *alpha,
                          void *beta, size_t size);
void sigmoid_forward_fp16(::sycl::queue *sycl_queue,
                          ::sycl::buffer<::sycl::half> *input_buffer,
                          ::sycl::buffer<::sycl::half> *output_buffer,
                          void *alpha, void *beta, size_t size);

void silu_forward_fp32(::sycl::queue *sycl_queue,
                       ::sycl::buffer<float> *input_buffer,
                       ::sycl::buffer<float> *output_buffer, void *alpha,
                       void *beta, size_t size);
void silu_forward_fp16(::sycl::queue *sycl_queue,
                       ::sycl::buffer<::sycl::half> *input_buffer,
                       ::sycl::buffer<::sycl::half> *output_buffer, void *alpha,
                       void *beta, size_t size);

void tanh_forward_fp32(::sycl::queue *sycl_queue,
                       ::sycl::buffer<float> *input_buffer,
                       ::sycl::buffer<float> *output_buffer, void *alpha,
                       void *beta, size_t size);
void tanh_forward_fp16(::sycl::queue *sycl_queue,
                       ::sycl::buffer<::sycl::half> *input_buffer,
                       ::sycl::buffer<::sycl::half> *output_buffer, void *alpha,
                       void *beta, size_t size);

}  // namespace activation_base

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ACTIVATION_IMPL_HPP__
