#ifndef __SYCL_ELEMENTWISE_IMPL_HPP__
#define __SYCL_ELEMENTWISE_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

namespace xhcl {
namespace ops {

class mul_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<mul_sycl>();
  }
};

class add_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<add_sycl>();
  }
};

class sub_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<sub_sycl>();
  }
};

class div_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<div_sycl>();
  }
};

class pow_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<pow_sycl>();
  }
};

class maximum_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<maximum_sycl>();
  }
};

class minimum_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<minimum_sycl>();
  }
};

class eq_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<eq_sycl>();
  }
};

class gt_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<gt_sycl>();
  }
};

class lt_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<lt_sycl>();
  }
};

class ge_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<ge_sycl>();
  }
};

class bitwise_and_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<bitwise_and_sycl>();
  }
};

class bitwise_or_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<bitwise_or_sycl>();
  }
};

class bitwise_not_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<bitwise_not_sycl>();
  }
};

class bitwise_xor_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<bitwise_xor_sycl>();
  }
};

class bitwise_shift_left_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<bitwise_shift_left_sycl>();
  }
};

class bitwise_shift_right_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<bitwise_shift_right_sycl>();
  }
};

class neg_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<neg_sycl>();
  }
};

class reciprocal_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<reciprocal_sycl>();
  }
};

class max_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<max_sycl>();
  }
};

class min_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<min_sycl>();
  }
};

class divide_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<divide_sycl>();
  }
};

class atan_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<atan_sycl>();
  }
};

class exp_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<exp_sycl>();
  }
};

class log_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<log_sycl>();
  }
};

class sqrt_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<sqrt_sycl>();
  }
};

class cos_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<cos_sycl>();
  }
};

class sin_sycl : public elementwise_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
            xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
            void *op_params, void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<elementwise_factor> creator() {
    return std::make_unique<sin_sycl>();
  }
};

namespace elementwise_base {
/*---------------------------TENSOR---------------------------------*/
void add_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *input1_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size);
void add_forward_fp16(::sycl::queue *sycl_queue,
                      ::sycl::buffer<::sycl::half> *input0_buffer,
                      ::sycl::buffer<::sycl::half> *input1_buffer,
                      ::sycl::buffer<::sycl::half> *output_buffer,
                      ::sycl::half *alpha0, ::sycl::half *alpha1,
                      ::sycl::half *beta, size_t size);

void sub_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *input1_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size);
void sub_forward_fp16(::sycl::queue *sycl_queue,
                      ::sycl::buffer<::sycl::half> *input0_buffer,
                      ::sycl::buffer<::sycl::half> *input1_buffer,
                      ::sycl::buffer<::sycl::half> *output_buffer,
                      ::sycl::half *alpha0, ::sycl::half *alpha1,
                      ::sycl::half *beta, size_t size);

void mul_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *input1_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size);
void mul_forward_fp16(::sycl::queue *sycl_queue,
                      ::sycl::buffer<::sycl::half> *input0_buffer,
                      ::sycl::buffer<::sycl::half> *input1_buffer,
                      ::sycl::buffer<::sycl::half> *output_buffer,
                      ::sycl::half *alpha0, ::sycl::half *alpha1,
                      ::sycl::half *beta, size_t size);
#ifdef INT8_SUP
void mul_forward_int8(::sycl::queue *sycl_queue,
                      ::sycl::buffer<int8_t> *input0_buffer,
                      ::sycl::buffer<int8_t> *input1_buffer,
                      ::sycl::buffer<int8_t> *output_buffer, int8_t *alpha0,
                      int8_t *alpha1, int8_t *beta, size_t size);
#endif
#ifdef BF16_SUP
void mul_forward_bf16(::sycl::queue *sycl_queue,
                      ::sycl::buffer<xhcl::bfloat16> *input0_buffer,
                      ::sycl::buffer<xhcl::bfloat16> *input1_buffer,
                      ::sycl::buffer<xhcl::bfloat16> *output_buffer,
                      xhcl::bfloat16 *alpha0, xhcl::bfloat16 *alpha1,
                      xhcl::bfloat16 *beta, size_t size);
#endif

void div_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *input1_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size);
void div_forward_fp16(::sycl::queue *sycl_queue,
                      ::sycl::buffer<::sycl::half> *input0_buffer,
                      ::sycl::buffer<::sycl::half> *input1_buffer,
                      ::sycl::buffer<::sycl::half> *output_buffer,
                      ::sycl::half *alpha0, ::sycl::half *alpha1,
                      ::sycl::half *beta, size_t size);

void pow_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *input1_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size);
void pow_forward_fp16(::sycl::queue *sycl_queue,
                      ::sycl::buffer<::sycl::half> *input0_buffer,
                      ::sycl::buffer<::sycl::half> *input1_buffer,
                      ::sycl::buffer<::sycl::half> *output_buffer,
                      ::sycl::half *alpha0, ::sycl::half *alpha1,
                      ::sycl::half *beta, size_t size);

void maximum_forward_fp32(::sycl::queue *sycl_queue,
                          ::sycl::buffer<float> *input0_buffer,
                          ::sycl::buffer<float> *input1_buffer,
                          ::sycl::buffer<float> *output_buffer, float *alpha0,
                          float *alpha1, float *beta, size_t size);
void maximum_forward_fp16(::sycl::queue *sycl_queue,
                          ::sycl::buffer<::sycl::half> *input0_buffer,
                          ::sycl::buffer<::sycl::half> *input1_buffer,
                          ::sycl::buffer<::sycl::half> *output_buffer,
                          ::sycl::half *alpha0, ::sycl::half *alpha1,
                          ::sycl::half *beta, size_t size);

void minimum_forward_fp32(::sycl::queue *sycl_queue,
                          ::sycl::buffer<float> *input0_buffer,
                          ::sycl::buffer<float> *input1_buffer,
                          ::sycl::buffer<float> *output_buffer, float *alpha0,
                          float *alpha1, float *beta, size_t size);
void minimum_forward_fp16(::sycl::queue *sycl_queue,
                          ::sycl::buffer<::sycl::half> *input0_buffer,
                          ::sycl::buffer<::sycl::half> *input1_buffer,
                          ::sycl::buffer<::sycl::half> *output_buffer,
                          ::sycl::half *alpha0, ::sycl::half *alpha1,
                          ::sycl::half *beta, size_t size);

void eq_forward_fp32(::sycl::queue *sycl_queue,
                     ::sycl::buffer<float> *input0_buffer,
                     ::sycl::buffer<float> *input1_buffer,
                     ::sycl::buffer<bool> *output_buffer, float *alpha0,
                     float *alpha1, float *beta, size_t size);
void eq_forward_fp16(::sycl::queue *sycl_queue,
                     ::sycl::buffer<::sycl::half> *input0_buffer,
                     ::sycl::buffer<::sycl::half> *input1_buffer,
                     ::sycl::buffer<bool> *output_buffer, ::sycl::half *alpha0,
                     ::sycl::half *alpha1, ::sycl::half *beta, size_t size);

void gt_forward_fp32(::sycl::queue *sycl_queue,
                     ::sycl::buffer<float> *input0_buffer,
                     ::sycl::buffer<float> *input1_buffer,
                     ::sycl::buffer<bool> *output_buffer, float *alpha0,
                     float *alpha1, float *beta, size_t size);
void gt_forward_fp16(::sycl::queue *sycl_queue,
                     ::sycl::buffer<::sycl::half> *input0_buffer,
                     ::sycl::buffer<::sycl::half> *input1_buffer,
                     ::sycl::buffer<bool> *output_buffer, ::sycl::half *alpha0,
                     ::sycl::half *alpha1, ::sycl::half *beta, size_t size);

void lt_forward_fp32(::sycl::queue *sycl_queue,
                     ::sycl::buffer<float> *input0_buffer,
                     ::sycl::buffer<float> *input1_buffer,
                     ::sycl::buffer<bool> *output_buffer, float *alpha0,
                     float *alpha1, float *beta, size_t size);
void lt_forward_fp16(::sycl::queue *sycl_queue,
                     ::sycl::buffer<::sycl::half> *input0_buffer,
                     ::sycl::buffer<::sycl::half> *input1_buffer,
                     ::sycl::buffer<bool> *output_buffer, ::sycl::half *alpha0,
                     ::sycl::half *alpha1, ::sycl::half *beta, size_t size);

void ge_forward_fp32(::sycl::queue *sycl_queue,
                     ::sycl::buffer<float> *input0_buffer,
                     ::sycl::buffer<float> *input1_buffer,
                     ::sycl::buffer<bool> *output_buffer, float *alpha0,
                     float *alpha1, float *beta, size_t size);
void ge_forward_fp16(::sycl::queue *sycl_queue,
                     ::sycl::buffer<::sycl::half> *input0_buffer,
                     ::sycl::buffer<::sycl::half> *input1_buffer,
                     ::sycl::buffer<bool> *output_buffer, ::sycl::half *alpha0,
                     ::sycl::half *alpha1, ::sycl::half *beta, size_t size);

void neg_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size);
void neg_forward_fp16(::sycl::queue *sycl_queue,
                      ::sycl::buffer<::sycl::half> *input0_buffer,
                      ::sycl::buffer<::sycl::half> *output_buffer,
                      ::sycl::half *alpha0, ::sycl::half *alpha1,
                      ::sycl::half *beta, size_t size);

void reciprocal_forward_fp32(::sycl::queue *sycl_queue,
                             ::sycl::buffer<float> *input0_buffer,
                             ::sycl::buffer<float> *output_buffer,
                             float *alpha0, float *alpha1, float *beta,
                             size_t size);
void reciprocal_forward_fp16(::sycl::queue *sycl_queue,
                             ::sycl::buffer<::sycl::half> *input0_buffer,
                             ::sycl::buffer<::sycl::half> *output_buffer,
                             ::sycl::half *alpha0, ::sycl::half *alpha1,
                             ::sycl::half *beta, size_t size);

void max_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size);
void max_forward_fp16(::sycl::queue *sycl_queue,
                      ::sycl::buffer<::sycl::half> *input0_buffer,
                      ::sycl::buffer<::sycl::half> *output_buffer,
                      ::sycl::buffer<float> *tmp_buffer, ::sycl::half *alpha0,
                      ::sycl::half *alpha1, ::sycl::half *beta, size_t size);

void min_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size);
void min_forward_fp16(::sycl::queue *sycl_queue,
                      ::sycl::buffer<::sycl::half> *input0_buffer,
                      ::sycl::buffer<::sycl::half> *output_buffer,
                      ::sycl::buffer<float> *tmp_buffer, ::sycl::half *alpha0,
                      ::sycl::half *alpha1, ::sycl::half *beta, size_t size);

void divide_forward_fp32(::sycl::queue *sycl_queue,
                         ::sycl::buffer<float> *input0_buffer,
                         ::sycl::buffer<float> *output_buffer, float *alpha0,
                         float *alpha1, float *beta, size_t size);
void divide_forward_fp16(::sycl::queue *sycl_queue,
                         ::sycl::buffer<::sycl::half> *input0_buffer,
                         ::sycl::buffer<::sycl::half> *output_buffer,
                         ::sycl::half *alpha0, ::sycl::half *alpha1,
                         ::sycl::half *beta, size_t size);

void atan_forward_fp32(::sycl::queue *sycl_queue,
                       ::sycl::buffer<float> *input0_buffer,
                       ::sycl::buffer<float> *output_buffer, float *alpha0,
                       float *alpha1, float *beta, size_t size);
void atan_forward_fp16(::sycl::queue *sycl_queue,
                       ::sycl::buffer<::sycl::half> *input0_buffer,
                       ::sycl::buffer<::sycl::half> *output_buffer,
                       ::sycl::half *alpha0, ::sycl::half *alpha1,
                       ::sycl::half *beta, size_t size);

void exp_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size);
void exp_forward_fp16(::sycl::queue *sycl_queue,
                      ::sycl::buffer<::sycl::half> *input0_buffer,
                      ::sycl::buffer<::sycl::half> *output_buffer,
                      ::sycl::half *alpha0, ::sycl::half *alpha1,
                      ::sycl::half *beta, size_t size);

void log_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size);
void log_forward_fp16(::sycl::queue *sycl_queue,
                      ::sycl::buffer<::sycl::half> *input0_buffer,
                      ::sycl::buffer<::sycl::half> *output_buffer,
                      ::sycl::half *alpha0, ::sycl::half *alpha1,
                      ::sycl::half *beta, size_t size);

void sqrt_forward_fp32(::sycl::queue *sycl_queue,
                       ::sycl::buffer<float> *input0_buffer,
                       ::sycl::buffer<float> *output_buffer, float *alpha0,
                       float *alpha1, float *beta, size_t size);
void sqrt_forward_fp16(::sycl::queue *sycl_queue,
                       ::sycl::buffer<::sycl::half> *input0_buffer,
                       ::sycl::buffer<::sycl::half> *output_buffer,
                       ::sycl::half *alpha0, ::sycl::half *alpha1,
                       ::sycl::half *beta, size_t size);
void cos_forward_fp32(::sycl::queue *sycl_queue,
                       ::sycl::buffer<float> *input0_buffer,
                       ::sycl::buffer<float> *output_buffer, float *alpha0,
                       float *alpha1, float *beta, size_t size);
void cos_forward_fp16(::sycl::queue *sycl_queue,
                       ::sycl::buffer<::sycl::half> *input0_buffer,
                       ::sycl::buffer<::sycl::half> *output_buffer,
                       ::sycl::half *alpha0, ::sycl::half *alpha1,
                       ::sycl::half *beta, size_t size);

void sin_forward_fp32(::sycl::queue *sycl_queue,
                       ::sycl::buffer<float> *input0_buffer,
                       ::sycl::buffer<float> *output_buffer, float *alpha0,
                       float *alpha1, float *beta, size_t size);
void sin_forward_fp16(::sycl::queue *sycl_queue,
                       ::sycl::buffer<::sycl::half> *input0_buffer,
                       ::sycl::buffer<::sycl::half> *output_buffer,
                       ::sycl::half *alpha0, ::sycl::half *alpha1,
                       ::sycl::half *beta, size_t size);
}  // namespace elementwise_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ELEMENTWISE_IMPL_HPP__
