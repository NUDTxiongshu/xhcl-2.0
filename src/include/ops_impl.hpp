#ifndef __OPS_IMPL_HPP__
#define __OPS_IMPL_HPP__
#include "xhcl/common.hpp"

namespace xhcl {

namespace ops {

class activation_new_impl {
 public:
  virtual void relu_new_forward(xhcl::handle &handle,
                                xhcl::tensor &input_tensor,
                                xhcl::tensor &output_tensor, void *alpha,
                                void *beta) = 0;
  virtual void gelu_new_forward(xhcl::handle &handle,
                                xhcl::tensor &input_tensor,
                                xhcl::tensor &output_tensor, void *alpha,
                                void *beta) = 0;
};

// used for base activation_impl.
class activation_impl {
 public:
  // ---------------------------TENSOR---------------------------------
  virtual void relu_forward(xhcl::handle &handle,
                            xhcl::tensor &input_tensor,
                            xhcl::tensor &output_tensor, void *alpha,
                            void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void gelu_forward(xhcl::handle &handle,
                            xhcl::tensor &input_tensor,
                            xhcl::tensor &output_tensor, void *alpha,
                            void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void silu_forward(xhcl::handle &handle,
                            xhcl::tensor &input_tensor,
                            xhcl::tensor &output_tensor, void *alpha,
                            void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void sigmoid_forward(xhcl::handle &handle,
                               xhcl::tensor &input_tensor,
                               xhcl::tensor &output_tensor, void *alpha,
                               void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void tanh_forward(xhcl::handle &handle,
                            xhcl::tensor &input_tensor,
                            xhcl::tensor &output_tensor, void *alpha,
                            void *beta) {
    DEFAULT_RETURN("tensor");
  }
};

// used for base elementwise_impl.
class elementwise_impl {
 public:
  /*--------------------------TENSOR----------------------------------*/
  virtual void add_forward(xhcl::handle &handle,
                           xhcl::tensor &input0_tensor,
                           xhcl::tensor &input1_tensor,
                           xhcl::tensor &output_tensor, void *op_params,
                           void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void sub_forward(xhcl::handle &handle,
                           xhcl::tensor &input0_tensor,
                           xhcl::tensor &input1_tensor,
                           xhcl::tensor &output_tensor, void *op_params,
                           void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void mul_forward(xhcl::handle &handle,
                           xhcl::tensor &input0_tensor,
                           xhcl::tensor &input1_tensor,
                           xhcl::tensor &output_tensor, void *op_params,
                           void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void div_forward(xhcl::handle &handle,
                           xhcl::tensor &input0_tensor,
                           xhcl::tensor &input1_tensor,
                           xhcl::tensor &output_tensor, void *op_params,
                           void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void pow_forward(xhcl::handle &handle,
                           xhcl::tensor &input0_tensor,
                           xhcl::tensor &input1_tensor,
                           xhcl::tensor &output_tensor, void *op_params,
                           void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void maximum_forward(xhcl::handle &handle,
                               xhcl::tensor &input0_tensor,
                               xhcl::tensor &input1_tensor,
                               xhcl::tensor &output_tensor, void *op_params,
                               void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void minimum_forward(xhcl::handle &handle,
                               xhcl::tensor &input0_tensor,
                               xhcl::tensor &input1_tensor,
                               xhcl::tensor &output_tensor, void *op_params,
                               void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void eq_forward(xhcl::handle &handle,
                          xhcl::tensor &input0_tensor,
                          xhcl::tensor &input1_tensor,
                          xhcl::tensor &output_tensor, void *op_params,
                          void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void gt_forward(xhcl::handle &handle,
                          xhcl::tensor &input0_tensor,
                          xhcl::tensor &input1_tensor,
                          xhcl::tensor &output_tensor, void *op_params,
                          void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void lt_forward(xhcl::handle &handle,
                          xhcl::tensor &input0_tensor,
                          xhcl::tensor &input1_tensor,
                          xhcl::tensor &output_tensor, void *op_params,
                          void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void ge_forward(xhcl::handle &handle,
                          xhcl::tensor &input0_tensor,
                          xhcl::tensor &input1_tensor,
                          xhcl::tensor &output_tensor, void *op_params,
                          void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void bitwise_and_forward(xhcl::handle &handle,
                                   xhcl::tensor &input0_tensor,
                                   xhcl::tensor &input1_tensor,
                                   xhcl::tensor &output_tensor,
                                   void *op_params, void *alpha0, void *alpha1,
                                   void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void neg_forward(xhcl::handle &handle,
                           xhcl::tensor &input0_tensor,
                           xhcl::tensor &output_tensor, void *op_params,
                           void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void reciprocal_forward(xhcl::handle &handle,
                                  xhcl::tensor &input0_tensor,
                                  xhcl::tensor &output_tensor,
                                  void *op_params, void *alpha0, void *alpha1,
                                  void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void max_forward(xhcl::handle &handle,
                           xhcl::tensor &input0_tensor,
                           xhcl::tensor &output_tensor, void *op_params,
                           void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void min_forward(xhcl::handle &handle,
                           xhcl::tensor &input0_tensor,
                           xhcl::tensor &output_tensor, void *op_params,
                           void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void divide_forward(xhcl::handle &handle,
                              xhcl::tensor &input0_tensor,
                              xhcl::tensor &output_tensor, void *op_params,
                              void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void atan_forward(xhcl::handle &handle,
                            xhcl::tensor &input0_tensor,
                            xhcl::tensor &output_tensor, void *op_params,
                            void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void exp_forward(xhcl::handle &handle,
                           xhcl::tensor &input0_tensor,
                           xhcl::tensor &output_tensor, void *op_params,
                           void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void log_forward(xhcl::handle &handle,
                           xhcl::tensor &input0_tensor,
                           xhcl::tensor &output_tensor, void *op_params,
                           void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }

  virtual void sqrt_forward(xhcl::handle &handle,
                            xhcl::tensor &input0_tensor,
                            xhcl::tensor &output_tensor, void *op_params,
                            void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }
};

class mean_impl {
 public:
  virtual void mean_alldims_row_forward(xhcl::handle &handle,
                                        xhcl::tensor &input,
                                        xhcl::tensor &output) {
    DEFAULT_RETURN("tensor");
  }

  virtual void mean_alldims_col_forward(xhcl::handle &handle,
                                        xhcl::tensor &input,
                                        xhcl::tensor &output) {
    DEFAULT_RETURN("tensor");
  }

  virtual void mean_singledim_row_forward(xhcl::handle &handle,
                                          xhcl::tensor &input,
                                          xhcl::tensor &output,
                                          int dimension = 0) {
    DEFAULT_RETURN("tensor");
  }

  virtual void mean_singledim_col_forward(xhcl::handle &handle,
                                          xhcl::tensor &input,
                                          xhcl::tensor &output,
                                          int dimension = 0) {
    DEFAULT_RETURN("tensor");
  }
};

class reduceadd_impl {
 public:
  virtual void reduceadd_forward(xhcl::handle &handle,
                                 xhcl::tensor &input_tensor,
                                 xhcl::tensor &output_tensor,
                                 void *op_params) {
    DEFAULT_RETURN("");
  }
};

class iamax_impl {
 public:
  virtual void iamax_forward(xhcl::handle &handle,
                             xhcl::tensor &input_tensor,
                             xhcl::tensor &output_tensor) {
    DEFAULT_RETURN("");
  }
};

#ifdef PERF_BUFFER
class softmax_impl {
 public:
  virtual void softmax_fast_forward(
      const xhcl::handle::stream &stream, xhcl::SoftmaxMode_t mode,
      xhcl::buffer &input, xhcl::buffer &output, void *alpha, void *beta,
      size_t group_limit, size_t group_size, size_t *adims, size_t thread_size,
      bool is_col, size_t row_loop_times, size_t group_num, size_t col_dims_pad,
      size_t row_num, void *tmp_device = nullptr) {
    DEFAULT_RETURN("");
  }

  virtual void softmax_accurate_forward(
      const xhcl::handle::stream &stream, xhcl::SoftmaxMode_t mode,
      xhcl::buffer &input, xhcl::buffer &output, void *alpha, void *beta,
      size_t group_limit, size_t group_size, size_t *adims, size_t thread_size,
      bool is_col, size_t row_loop_times, size_t group_num, size_t col_dims_pad,
      size_t row_num, void *tmp_device = nullptr) {
    DEFAULT_RETURN("");
  }

  virtual void softmax_log_forward(
      const xhcl::handle::stream &stream, xhcl::SoftmaxMode_t mode,
      xhcl::buffer &input, xhcl::buffer &output, void *alpha, void *beta,
      size_t group_limit, size_t group_size, size_t *adims, size_t thread_size,
      bool is_col, size_t row_loop_times, size_t group_num, size_t col_dims_pad,
      size_t row_num, void *tmp_device = nullptr) {}
};
#endif

class softmax_impl {
 public:
  virtual void fast_softmax_forward(
      xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
      xhcl::tensor &input, xhcl::tensor &output,
      xhcl::ops::softmax_params &softmax_params, void *alpha, void *beta) {
    DEFAULT_RETURN("");
  }

  virtual void accurate_softmax_forward(
      xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
      xhcl::tensor &input, xhcl::tensor &output,
      xhcl::ops::softmax_params &softmax_params, void *alpha, void *beta) {
    DEFAULT_RETURN("");
  }

  virtual void log_softmax_forward(xhcl::handle &handle,
                                   xhcl::SoftmaxMode_t mode,
                                   xhcl::tensor &input,
                                   xhcl::tensor &output,
                                   xhcl::ops::softmax_params &softmax_params,
                                   void *alpha, void *beta) {
    DEFAULT_RETURN("");
  }
};

class normalization_impl {
 public:
  virtual void batch_normalization(
      xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
      xhcl::tensor &gamma, xhcl::tensor &beta,
      xhcl::tensor &running_mean, xhcl::tensor &running_var,
      void *tmp_device, float epsilon) {
    DEFAULT_RETURN("");
  }

  virtual void layer_normalization(xhcl::handle &handle,
                                   xhcl::tensor &input,
                                   xhcl::tensor &output,
                                   xhcl::tensor &gamma,
                                   xhcl::tensor &beta, void *tmp_device,
                                   float epsilon) {
    DEFAULT_RETURN("");
  }
};

class linear_impl {
 public:
  virtual void linear_forward(xhcl::handle &handle, xhcl::tensor &input,
                              xhcl::tensor &output, xhcl::tensor &weight,
                              xhcl::tensor &bias) {
    DEFAULT_RETURN("");
  }
};

// used for base gemm_impl.
class gemm_impl {
 public:
  // --------------------------Tensor----------------------------------
  virtual void gemm_base(xhcl::handle &handle, xhcl::tensor &tensor_l,
                         xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
                         void *alpha0, void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }
};

class gemv_impl {
 public:
  virtual void gemv_forward(xhcl::handle &handle, xhcl::tensor &x_tensor,
                            xhcl::tensor &A_tensor,
                            xhcl::tensor &y_tensor) {
    DEFAULT_RETURN("");
  }
};

class matmul_impl {
 public:
  // --------------------------Tensor----------------------------------
  virtual void matmul_base(xhcl::handle &handle, xhcl::tensor &tensor_l,
                           xhcl::tensor &tensor_r,
                           xhcl::tensor &tensor_out, void *alpha0,
                           void *alpha1, void *beta) {
    DEFAULT_RETURN("tensor");
  }
};

class fusion_impl {
 public:
  virtual void addcmul_forward(xhcl::handle &handle, xhcl::tensor &input0,
                               xhcl::tensor &input1, xhcl::tensor &input2,
                               xhcl::tensor &output) {
    DEFAULT_RETURN("");
  }
  virtual void addcdiv_forward(xhcl::handle &handle, xhcl::tensor &input0,
                               xhcl::tensor &input1, xhcl::tensor &input2,
                               xhcl::tensor &output) {
    DEFAULT_RETURN("");
  }
  virtual void addmm_forward(xhcl::handle &handle, xhcl::tensor &input0,
                             xhcl::tensor &input1, xhcl::tensor &input2,
                             xhcl::tensor &output, void *alpha, void *beta) {
    DEFAULT_RETURN("");
  }
  virtual void bmm_forward(xhcl::handle &handle, xhcl::tensor &input0,
                           xhcl::tensor &input1, xhcl::tensor &output) {
    DEFAULT_RETURN("");
  }
};

// used for base remainder_impl.
class remainder_impl {
 public:
  virtual void remainder_forward(xhcl::handle &handle,
                                 xhcl::tensor &input0_tensor,
                                 xhcl::tensor &input1_tensor,
                                 xhcl::tensor &output_tensor) {
    DEFAULT_RETURN("tensor");
  }
};

// used for base others_impl.
class others_impl {
 public:
  virtual void clamp_forward(xhcl::handle &handle, xhcl::tensor &tensor,
                             void *lower_limit, void *upper_limit) {
    DEFAULT_RETURN("");
  }
  virtual void dropout_forward(xhcl::handle &handle,
                               xhcl::tensor &input_tensor,
                               xhcl::tensor &output_tensor,
                               xhcl::tensor &tag_tensor, float p) {
    DEFAULT_RETURN("tensor");
  }

  virtual void rsub_forward(xhcl::handle &handle, xhcl::tensor &input0,
                            xhcl::tensor &input1, xhcl::tensor &output,
                            void *alpha) {
    DEFAULT_RETURN("");
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  //  __OPS_IMPL_HPP__
