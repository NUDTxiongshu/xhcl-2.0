#ifndef _OPS_HPP_
#define _OPS_HPP_

#include "xhcl/common.hpp"
#include "xhcl/exception.hpp"
#include "xhcl/factor.hpp"

namespace xhcl {
namespace ops {

class activation : public op_base {
 public:
  explicit activation(xhcl::handle &handle, xhcl::op_t runway,
                      xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                      void *alpha = nullptr, void *beta = nullptr);

  // explicit activation(xhcl::ops::activation &other)
  //     : op_base(other),
  //       _desc(other._desc),
  //       _handle(other._handle),
  //       _runway(other._runway),
  //       _src_tensor(other._src_tensor),
  //       _dst_tensor(other._dst_tensor),
  //       _alpha(other._alpha),
  //       _beta(other._beta),
  //       _func_impl(other._func_impl) {
  //   DEBUG("activation 拷贝构造!\n");
  // }

  ~activation() = default;

  void run() override;

  xhcl::op_t getOpType() override { return _runway; }

 private:
  xhcl::op_base::desc _desc;
  xhcl::handle &_handle;
  xhcl::op_t _runway;
  xhcl::tensor &_src_tensor;
  xhcl::tensor &_dst_tensor;
  void *_alpha = nullptr;
  void *_beta = nullptr;
  std::optional<std::unique_ptr<activation_factor>> _func_impl;
};

class elementwise : public op_base {
 public:
  explicit elementwise(xhcl::handle &handle, xhcl::op_t runway,
                       xhcl::tensor &input0_tensor, xhcl::tensor &input1_tensor,
                       xhcl::tensor &output_tensor, void *alpha0 = nullptr,
                       void *alpha1 = nullptr, void *beta = nullptr);

  // explicit elementwise(xhcl::ops::elementwise &other)
  //     : op_base(other),
  //       _desc(other._desc),
  //       _handle(other._handle),
  //       _runway(other._runway),
  //       _input0_tensor(other._input0_tensor),
  //       _input1_tensor(other._input1_tensor),
  //       _output_tensor(other._output_tensor),
  //       _alpha0(other._alpha0),
  //       _alpha1(other._alpha1),
  //       _beta(other._beta),
  //       _op_params(other._op_params),
  //       _func_impl(other._func_impl) {
  //   DEBUG("elementwise 拷贝构造!\n");
  // }

  // has self destructor
  ~elementwise();

  void run() override;

  xhcl::op_t getOpType() override { return _runway; }

 private:
  xhcl::op_base::desc _desc;
  xhcl::handle &_handle;
  xhcl::op_t _runway;
  xhcl::tensor &_input0_tensor;
  xhcl::tensor &_input1_tensor;
  xhcl::tensor &_output_tensor;
  void *_alpha0 = nullptr;
  void *_alpha1 = nullptr;
  void *_beta = nullptr;
  void *_op_params = nullptr;
  std::optional<std::unique_ptr<elementwise_factor>> _func_impl;
};

class scal : public op_base {
 public:
  explicit scal(xhcl::handle &handle, xhcl::op_t runway, int n, void *alpha,
                xhcl::tensor &x, int incx);

  // explicit scal(xhcl::ops::scal &other)
  //     : op_base(other),
  //       _desc(other._desc),
  //       _handle(other._handle),
  //       _runway(other._runway),
  //       _n(other._n),
  //       _alpha(other._alpha),
  //       _x(other._x),
  //       _incx(other._incx),
  //       _func_impl(other._func_impl) {
  //   DEBUG("scal 拷贝构造!\n");
  // }

  ~scal() = default;

  void run() override;

 private:
  xhcl::op_base::desc _desc;
  xhcl::handle &_handle;
  xhcl::op_t _runway;
  int _n;
  void *_alpha = nullptr;
  xhcl::tensor &_x;
  int _incx;
  std::optional<std::unique_ptr<scal_factor>> _func_impl;
};

class axpy : public op_base {
 public:
  explicit axpy(xhcl::handle &handle, xhcl::op_t runway, int n, void *alpha,
                xhcl::tensor &x, int incx, xhcl::tensor &y, int incy);

  // explicit axpy(xhcl::ops::axpy &other)
  //     : op_base(other),
  //       _desc(other._desc),
  //       _handle(other._handle),
  //       _runway(other._runway),
  //       _n(other._n),
  //       _alpha(other._alpha),
  //       _x(other._x),
  //       _incx(other._incx),
  //       _y(other._y),
  //       _incy(other._incy),
  //       _func_impl(other._func_impl) {
  //   DEBUG("axpy 拷贝构造!\n");
  // }

  ~axpy() = default;

  void run() override;

 private:
  xhcl::op_base::desc _desc;
  xhcl::handle &_handle;
  xhcl::op_t _runway;
  int _n;
  void *_alpha = nullptr;
  xhcl::tensor &_x;
  int _incx;
  xhcl::tensor &_y;
  int _incy;
  std::optional<std::unique_ptr<axpy_factor>> _func_impl;
};

class arange : public op_base {
 public:
  explicit arange(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &output,
                  void *start, void *end = nullptr, void *step = nullptr);
  ~arange() = default;
  void run() override;

 private:
  xhcl::op_base::desc _desc;
  xhcl::handle &_handle;
  xhcl::op_t _runway;
  xhcl::tensor &_output;
  void *_start;
  void *_end;
  void *_step;
  std::optional<std::unique_ptr<arange_factor>> _func_impl;
};

class clamp : public op_base {
 public:
  explicit clamp(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
                 xhcl::tensor &output, void *lower_limit, void *upper_limit);

  // explicit clamp(xhcl::ops::clamp &other)
  //     : op_base(other),
  //       _desc(other._desc),
  //       _handle(other._handle),
  //       _tensor(other._tensor),
  //       _runway(other._runway),
  //       _lower_limit(other._lower_limit),
  //       _upper_limit(other._upper_limit),
  //       _func_impl(other._func_impl) {
  //   DEBUG("clamp 拷贝构造!\n");
  // }

  ~clamp() = default;

  void run() override;

 private:
  xhcl::op_base::desc _desc;
  xhcl::handle &_handle;
  xhcl::op_t _runway;
  xhcl::tensor &_input;
  xhcl::tensor &_output;
  void *_lower_limit = nullptr;
  void *_upper_limit = nullptr;
  std::optional<std::unique_ptr<clamp_factor>> _func_impl;
};

class mean : public op_base {
 public:
  explicit mean(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
                xhcl::tensor &output, int dimension = 0);

  // explicit mean(xhcl::ops::mean &other)
  //     : op_base(other),
  //       _desc(other._desc),
  //       _handle(other._handle),
  //       _runway(other._runway),
  //       _input(other._input),
  //       _output(other._output),
  //       _dim(other._dim),
  //       _op_params(other._op_params),
  //       _func_impl(other._func_impl) {
  //   DEBUG("mean 拷贝构造！\n");
  // }

  // has self destructor
  ~mean();

  void run() override;

  xhcl::op_t getRunWay() const { return _runway; }

 private:
  xhcl::op_base::desc _desc;
  xhcl::handle &_handle;
  xhcl::op_t _runway;
  xhcl::tensor &_input;
  xhcl::tensor &_output;
  int _dim = 0;
  void *_op_params = nullptr;
  std::optional<std::unique_ptr<mean_factor>> _func_impl;
};

class reduce : public op_base {
 public:
  reduce(xhcl::handle &handle, xhcl::op_t runway,
             xhcl::tensor &input_tensor, xhcl::tensor &output_tensor);

  // has self destructor
  ~reduce();

  xhcl::op_t getRunWay() const { return _runway; }
  void run() override;

 private:
  xhcl::handle &_handle;
  xhcl::op_base::desc _desc;
  xhcl::op_t _runway;
  xhcl::tensor &_input_tensor;
  xhcl::tensor &_output_tensor;
  void *_op_params;
  std::optional<std::unique_ptr<reduce_factor>> _func_impl;
};

class iamax : public op_base {
 public:
  iamax(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input_tensor,
        xhcl::tensor &output_tensor, int incx = 1);

  // explicit iamax(xhcl::ops::iamax &other)
  //     : op_base(other),
  //       _handle(other._handle),
  //       _desc(other.getDesc()),
  //       _runway(other._runway),
  //       _input_tensor(other._input_tensor),
  //       _output_tensor(other._output_tensor) {
  //   DEBUG("iamax_ts 拷贝构造!\n");
  // }

  xhcl::op_t getRunWay() const { return _runway; }
  void run() override;

 private:
  xhcl::handle &_handle;
  xhcl::op_base::desc _desc;
  xhcl::op_t _runway;
  xhcl::tensor &_input_tensor;
  xhcl::tensor &_output_tensor;
  int _incx;
  void *_temp_mem_device = nullptr;
  std::optional<std::unique_ptr<iamax_factor>> _func_impl;
};

class normalization : public op_base {
 public:
  // batch_normal
  normalization(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
                xhcl::tensor &output, xhcl::tensor &gamma, xhcl::tensor &beta,
                xhcl::tensor &running_mean, xhcl::tensor &running_var,
                float epsilon = 1e-5, float momentum = 0.1f);
  // batch_normal
  normalization(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
                xhcl::tensor &output, xhcl::tensor &gamma, xhcl::tensor &beta,
                float epsilon = 1e-5);

  // rms_normal
  normalization(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
                xhcl::tensor &output, xhcl::tensor &gamma, float epsilon = 1e-5);

  // explicit normalization(xhcl::ops::normalization &other)
  //     : op_base(other),
  //       _desc(other.getDesc()),
  //       _handle(other._handle),
  //       _runway(other._runway),
  //       _input(other._input),
  //       _output(other._output),
  //       _gamma(other._gamma),
  //       _beta(other._beta),
  //       _running_mean(other._running_mean),
  //       _running_var(other._running_var),
  //       _epsilon(other._epsilon) {
  //   DEBUG("normalization 拷贝构造！\n");
  // }

  xhcl::op_t getRunWay() const { return _runway; }

  void run() override;
  ~normalization() = default;

 private:
  xhcl::handle &_handle;
  xhcl::op_base::desc _desc;
  xhcl::op_t _runway;
  xhcl::tensor &_input;
  xhcl::tensor &_output;
  xhcl::tensor &_gamma;
  xhcl::tensor &_beta;
  xhcl::tensor &_running_mean;
  xhcl::tensor &_running_var;
  float _epsilon = 1e-5;
  void *_temp_mem_device = nullptr;
  std::optional<std::unique_ptr<normalization_factor>> _func_impl;
};

class linear : public op_base {
 public:
  linear(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
         xhcl::tensor &output, xhcl::tensor &weight, xhcl::tensor &bias,
         bool aten_linear_option = false);

  // explicit linear(xhcl::ops::linear &other)
  //     : op_base(other),
  //       _desc(other.getDesc()),
  //       _handle(other._handle),
  //       _runway(other._runway),
  //       _input(other._input),
  //       _output(other._output),
  //       _weight(other._weight),
  //       _bias(other._bias) {
  //   DEBUG("linear 拷贝构造！\n");
  // }

  xhcl::op_t getRunWay() const { return _runway; }
  // aten::linear
  void run() override;
  ~linear() = default;

 private:
  xhcl::handle &_handle;
  xhcl::op_base::desc _desc;
  xhcl::op_t _runway;
  xhcl::tensor &_input;
  xhcl::tensor &_output;
  xhcl::tensor &_weight;
  xhcl::tensor &_bias;
  bool _aten_linear_option = false;
  std::optional<std::unique_ptr<linear_factor>> _func_impl;
};

class gemm : public op_base {
 public:
  explicit gemm(xhcl::handle &handle, xhcl::tensor &tensor_l,
                xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
                xhcl::op_t runway = xhcl::op_t::gemm_align,
                void *alpha = nullptr, void *beta = nullptr);

  // explicit gemm(xhcl::ops::gemm &other)
  //     : _handle(other._handle),
  //       _runway(other._runway),
  //       _tensor_l(other._tensor_l),
  //       _tensor_r(other._tensor_r),
  //       _tensor_out(other._tensor_out),
  //       _alpha(other._alpha),
  //       _beta(other._beta) {
  //   DEBUG("gemm 拷贝构造!\n");
  // }

  ~gemm() = default;

  xhcl::op_t getRunWay() { return _runway; }

  void run();

 private:
  xhcl::handle &_handle;
  xhcl::op_base::desc _desc;
  xhcl::op_t _runway;
  xhcl::tensor &_tensor_l;
  xhcl::tensor &_tensor_r;
  xhcl::tensor &_tensor_out;
  void *_alpha = nullptr;
  void *_beta = nullptr;
  std::optional<std::unique_ptr<gemm_factor>> _func_impl;
};

class gemv : public op_base {
 public:
  gemv(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &x_tensor,
       xhcl::tensor &A_tensor, xhcl::tensor &y_tensor);
  // explicit gemv(xhcl::ops::gemv &other)
  //     : op_base(other),
  //       _desc(other.getDesc()),
  //       _handle(other._handle),
  //       _runway(other._runway),
  //       _A_tensor(other._A_tensor),
  //       _x_tensor(other._x_tensor),
  //       _y_tensor(other._y_tensor) {
  //   DEBUG("gemv 拷贝构造！\n");
  // }
  xhcl::op_t getRunWay() const { return _runway; }
  void run() override;
  ~gemv() = default;

 private:
  xhcl::handle &_handle;
  xhcl::op_base::desc _desc;
  xhcl::op_t _runway;
  xhcl::tensor &_A_tensor;
  xhcl::tensor &_x_tensor;
  xhcl::tensor &_y_tensor;
  std::optional<std::unique_ptr<gemv_factor>> _func_impl;
};

class matmul : public op_base {
 public:
  explicit matmul(xhcl::handle &handle, xhcl::tensor &tensor_l,
                  xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
                  xhcl::op_t runway = xhcl::op_t::gemm_align,
                  void *alpha0 = nullptr, void *alpha1 = nullptr,
                  void *beta = nullptr);

  // explicit matmul(xhcl::ops::matmul &other)
  //     : _handle(other._handle),
  //       _runway(other._runway),
  //       _tensor_l(other._tensor_l),
  //       _tensor_r(other._tensor_r),
  //       _tensor_out(other._tensor_out),
  //       _alpha0(other._alpha0),
  //       _alpha1(other._alpha1),
  //       _beta(other._beta) {
  //   DEBUG("matmul 拷贝构造!\n");
  // }

  ~matmul() = default;

  xhcl::op_t getRunWay() { return _runway; }

  void run() override;

 private:
  xhcl::handle &_handle;
  xhcl::op_base::desc _desc;
  xhcl::op_t _runway;
  xhcl::tensor &_tensor_l;
  xhcl::tensor &_tensor_r;
  xhcl::tensor &_tensor_out;
  void *_alpha0 = nullptr;
  void *_alpha1 = nullptr;
  void *_beta = nullptr;
  std::optional<std::unique_ptr<matmul_factor>> _func_impl;
};

class rsub : public op_base {
 public:
  explicit rsub(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input0,
                xhcl::tensor &input1, xhcl::tensor &output,
                void *alpha = nullptr);

  // explicit rsub(xhcl::ops::rsub &other)
  //     : op_base(other),
  //       _desc(other._desc),
  //       _handle(other._handle),
  //       _runway(other._runway),
  //       _input0(other._input0),
  //       _input1(other._input1),
  //       _output(other._output),
  //       _alpha(other._alpha),
  //       _func_impl(other._func_impl) {
  //   DEBUG("rsub 拷贝构造！\n");
  // }

  ~rsub() = default;

  void run() override;

  xhcl::op_t getOpType() override { return _runway; }

 private:
  xhcl::op_base::desc _desc;
  xhcl::handle &_handle;
  xhcl::op_t _runway;
  xhcl::tensor &_input0;
  xhcl::tensor &_input1;
  xhcl::tensor &_output;
  void *_alpha = nullptr;
  std::optional<std::unique_ptr<rsub_factor>> _func_impl;
};

class dropout : public op_base {
 public:
  explicit dropout(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
                   xhcl::tensor &output, float p);

  // explicit dropout(xhcl::ops::dropout &other)
  //     : op_base(other),
  //       _desc(other._desc),
  //       _handle(other._handle),
  //       _runway(other._runway),
  //       _input(other._input),
  //       _output(other._output),
  //       _p(other._p),
  //       _tag(other._tag),
  //       _op_params(other._op_params),
  //       _func_impl(other._func_impl) {
  //   DEBUG("dropout 拷贝构造!\n");
  // }

  // has self destructor
  ~dropout();

  void run() override;

  xhcl::op_t getOpType() override { return _runway; }

 private:
  xhcl::op_base::desc _desc;
  xhcl::handle &_handle;
  xhcl::op_t _runway;
  xhcl::tensor &_input;
  xhcl::tensor &_output;
  xhcl::tensor _tag;
  float _p;
  void *_op_params;
  std::optional<std::unique_ptr<dropout_factor>> _func_impl;
};

// class embedding : public op_base {
//  public:
//   class desc : public op_base::desc {
//    public:
//     desc(xhcl::handle &handle, xhcl::op_t runway,
//          xhcl::buffer::desc &weight_desc,
//          xhcl::buffer::desc &indices_desc, size_t padding_idx,
//          xhcl::buffer::desc &output_desc, bool scale_grad_by_freq,
//          bool sparse);

//     xhcl::op_t getRunWay() const { return _runway; }

//    private:
//     xhcl::handle &_handle;
//     xhcl::op_t _runway;
//     xhcl::buffer::desc &_weight_desc;
//     xhcl::buffer::desc &_indices_desc;
//     xhcl::buffer::desc &_output_desc;
//     size_t _padding_idx;
//     bool _scale_grad_by_freq;
//     bool _sparse;
//   };

//   explicit embedding(xhcl::ops::embedding::desc &desc);

//   virtual void run(const xhcl::handle::stream &stream,
//                    xhcl::buffer &weight, xhcl::buffer &indices,
//                    xhcl::buffer &output);

//  private:
//   xhcl::ops::embedding::desc &_desc;
//   void *impl_func;
// };

class fusion : public op_base {
 public:
  //--------------------------------------------------
  fusion(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input0,
         xhcl::tensor &input1, xhcl::tensor &input2, xhcl::tensor &output,
         void *alpha = nullptr, void *beta = nullptr);
  //
  fusion(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input0,
         xhcl::tensor &input1, xhcl::tensor &output);

  // explicit fusion(xhcl::ops::fusion &other)
  //     : op_base(other),
  //       _desc(other.getDesc()),
  //       _handle(other._handle),
  //       _runway(other._runway),
  //       _input0(other._input0),
  //       _input1(other._input1),
  //       _input2(other._input2),
  //       _output(other._output),
  //       _alpha(other._alpha),
  //       _beta(other._beta) {
  //   DEBUG("fusion 拷贝构造！\n");
  // }

  xhcl::op_t getRunWay() const { return _runway; }
  // aten::addmm
  // aten::_addcdiv
  // aten::addcmul_
  // aten::bmm
  void run() override;

 private:
  xhcl::handle &_handle;
  xhcl::op_base::desc _desc;
  xhcl::op_t _runway;
  xhcl::tensor &_input0;
  xhcl::tensor &_input1;
  xhcl::tensor &_input2;
  xhcl::tensor &_output;
  void *_alpha = nullptr;
  void *_beta = nullptr;
  std::optional<std::unique_ptr<fusion_factor>> _func_impl;
};

class softmax : public op_base {
 public:
  explicit softmax(xhcl::handle &handle, xhcl::op_t runway,
                   xhcl::SoftmaxMode_t mode, xhcl::tensor &input,
                   xhcl::tensor &output, void *alpha, void *beta);

  // explicit softmax(xhcl::ops::softmax &other)
  //     : op_base(other),
  //       _desc(other._desc),
  //       _handle(other._handle),
  //       _runway(other._runway),
  //       _mode(other._mode),
  //       _input_tensor(other._input_tensor),
  //       _output_tensor(other._output_tensor),
  //       _tmp_device(other._tmp_device),
  //       _alpha(other._alpha),
  //       _beta(other._beta),
  //       _op_params(other._op_params),
  //       _func_impl(other._func_impl) {
  //   DEBUG("softmax 拷贝构造!\n");
  // }

  // has self destructor
  ~softmax();

  void run() override;

  xhcl::op_t getOpType() override { return _runway; }

  xhcl::SoftmaxMode_t getSoftmaxMode() { return _mode; }

 private:
  xhcl::op_base::desc _desc;
  xhcl::handle &_handle;
  xhcl::op_t _runway;
  xhcl::SoftmaxMode_t _mode;
  xhcl::tensor &_input_tensor;
  xhcl::tensor &_output_tensor;
  void *_tmp_device = nullptr;
  void *_alpha = nullptr;
  void *_beta = nullptr;
  void *_op_params = nullptr;
  std::optional<std::unique_ptr<softmax_factor>> _func_impl;
};

class remainder : public op_base {
 public:
  explicit remainder(xhcl::handle &handle, xhcl::op_t runway,
                     xhcl::tensor &input0_tensor, xhcl::tensor &input1_tensor,
                     xhcl::tensor &output_tensor);

  // explicit remainder(xhcl::ops::remainder &other)
  //     : op_base(other),
  //       _desc(other._desc),
  //       _handle(other._handle),
  //       _runway(other._runway),
  //       _input0_tensor(other._input0_tensor),
  //       _input1_tensor(other._input1_tensor),
  //       _output_tensor(other._output_tensor),
  //       _func_impl(other._func_impl) {
  //   DEBUG("remainder 拷贝构造!\n");
  // }

  ~remainder() = default;

  void run() override;

  xhcl::op_t getOpType() override { return _runway; }

 private:
  xhcl::op_base::desc _desc;
  xhcl::handle &_handle;
  xhcl::op_t _runway;
  xhcl::tensor &_input0_tensor;
  xhcl::tensor &_input1_tensor;
  xhcl::tensor &_output_tensor;
  std::optional<std::unique_ptr<remainder_factor>> _func_impl;
};

class histgram : public op_base {
 public:

  histgram(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
                xhcl::tensor &output, int num_levels,
                float lower_level, float upper_level);

  xhcl::op_t getRunWay() const { return _runway; }

  void run() override;
  ~histgram() = default;

 private:
  xhcl::handle &_handle;
  xhcl::op_base::desc _desc;
  xhcl::op_t _runway;
  xhcl::tensor &_input;
  xhcl::tensor &_output;
  int _num_levels;
  float _lower_level;
  float _upper_level;
  std::optional<std::unique_ptr<histgram_factor>> _func_impl;
};

class swiglu : public op_base {
 public:

  swiglu(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
          xhcl::tensor &weight,xhcl::tensor &bias, xhcl::tensor &output,
          float beta);

  xhcl::op_t getRunWay() const { return _runway; }

  void run() override;
  ~swiglu() = default;

 private:
  xhcl::handle &_handle;
  xhcl::op_base::desc _desc;
  xhcl::op_t _runway;
  xhcl::tensor &_input;
  xhcl::tensor &_output;
  xhcl::tensor &_weight;
  xhcl::tensor &_bias;
  float _beta;
  std::optional<std::unique_ptr<swiglu_factor>> _func_impl;
};




}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_HPP_
