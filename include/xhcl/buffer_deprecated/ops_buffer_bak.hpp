#ifndef _OPS_HPP_
#define _OPS_HPP_

#include "xhcl/common.hpp"
#include "xhcl/exception.hpp"

namespace xhcl {
namespace ops {

class activation : public op_base {
 public:
  class desc : public op_base::desc {
   public:
    explicit desc(xhcl::handle &handle, xhcl::op_t runway,
                  xhcl::buffer::desc &src_desc,
                  xhcl::buffer::desc &dst_desc, void *alpha = nullptr,
                  void *beta = nullptr);

    explicit desc(const xhcl::ops::activation::desc &other)
        : xhcl::op_base::desc(other._handle, other._runway),
          _handle(other._handle),
          _runway(other._runway),
          _src_desc(other._src_desc),
          _dst_desc(other._dst_desc),
          _alpha(other._alpha),
          _beta(other._beta),
          _cudnn_activation_desc(other._cudnn_activation_desc) {}

    ~desc() { DEBUG("~activation::desc 析构\n"); }

    xhcl::handle getHandle() override {
      DEBUG("activation getHandle()\n");
      return _handle;
    }

    void *getCudnnDesc() const { return _cudnn_activation_desc; }

   private:
    xhcl::handle &_handle;
    xhcl::op_t _runway;
    xhcl::buffer::desc &_src_desc;
    xhcl::buffer::desc &_dst_desc;
    void *_alpha = nullptr;
    void *_beta = nullptr;
    void *_cudnn_activation_desc = nullptr;
  };

  explicit activation(xhcl::ops::activation::desc &desc);

  explicit activation(xhcl::ops::activation &other)
      : op_base(other._desc), _desc(other._desc), impl_func(other.impl_func) {
    DEBUG("activation 拷贝构造!\n");
  }

  explicit activation(xhcl::ops::activation &&other)
      : op_base(other._desc), _desc(other._desc), impl_func(other.impl_func) {
    DEBUG("activation 移动拷贝构造!\n");
  }

  void run(const xhcl::handle::stream &stream, xhcl::buffer &src,
           xhcl::buffer &dst, void *alpha = nullptr,
           void *beta = nullptr) override;

  xhcl::op_base::desc &getDesc() override {
    DEBUG("activation_base getDesc !\n");
    return _desc;
  }

  ~activation() { DEBUG(" activation 析构\n"); }

 private:
  xhcl::ops::activation::desc &_desc;
  void *impl_func;
};

class activation_ts : public op_base {
 public:
  explicit activation_ts(xhcl::handle &handle, xhcl::op_t runway,
                         xhcl::tensor &src_tensor,
                         xhcl::tensor &dst_tensor, void *alpha, void *beta);

  explicit activation_ts(xhcl::ops::activation_ts &other)
      : op_base(other),
        _desc(other._desc),
        _handle(other._handle),
        _runway(other._runway),
        _src_tensor(other._src_tensor),
        _dst_tensor(other._src_tensor),
        _alpha(other._alpha),
        _beta(other._beta) {
    DEBUG("activation_ts 拷贝构造!\n");
  }

  ~activation_ts() {}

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
};

class elementwise : public op_base {
 public:
  /* for 2 input and 1 output */
  explicit elementwise(xhcl::handle &handle, xhcl::op_t runway,
                       xhcl::tensor &input0_tensor,
                       xhcl::tensor &input1_tensor,
                       xhcl::tensor &output_tensor, void *alpha0 = nullptr,
                       void *alpha1 = nullptr, void *beta = nullptr);
  /* for 1 input and 1 output */
  explicit elementwise(xhcl::handle &handle, xhcl::op_t runway,
                       xhcl::tensor &input0_tensor,
                       xhcl::tensor &output_tensor, void *alpha0 = nullptr,
                       void *alpha1 = nullptr, void *beta = nullptr);
  /* for 1 input and self output */
  explicit elementwise(xhcl::handle &handle, xhcl::op_t runway,
                       xhcl::tensor &input0_tensor, void *alpha0,
                       void *alpha1 = nullptr, void *beta = nullptr);

  explicit elementwise(xhcl::ops::elementwise &other)
      : op_base(other),
        _desc(other._desc),
        _handle(other._handle),
        _runway(other._runway),
        _input0_tensor(other._input0_tensor),
        _input1_tensor(other._input1_tensor),
        _output_tensor(other._output_tensor),
        _alpha0(other._alpha0),
        _alpha1(other._alpha1),
        _beta(other._beta) {
    DEBUG("elementwise 拷贝构造!\n");
  }

  ~elementwise() {}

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
};

void elementwise_forward(xhcl::handle &handle, xhcl::op_t runway,
                         xhcl::tensor &input0_tensor,
                         xhcl::tensor &input1_tensor,
                         xhcl::tensor &output0_tensor, void *alpha0,
                         void *alpha1, void *beta);

#ifdef PERF_BUFFER
class elementwise : public op_base {
 public:
  class desc : public op_base::desc {
   public:
    desc(xhcl::handle &handle, xhcl::elementwise_t runway,
         xhcl::buffer::desc &input0_desc, xhcl::buffer::desc &input1_desc,
         xhcl::buffer::desc &output_desc, void *alpha0 = nullptr,
         void *alpha1 = nullptr, void *beta = nullptr);
    desc(xhcl::handle &handle, xhcl::elementwise_t runway,
         xhcl::buffer::desc &input0_desc, xhcl::buffer::desc &output_desc,
         void *alpha0 = nullptr, void *alpha1 = nullptr, void *beta = nullptr);

    xhcl::elementwise_t getRunWay() const { return _runway; }

   private:
    xhcl::handle &_handle;
    xhcl::elementwise_t _runway;
    xhcl::buffer::desc &_input0_desc;
    xhcl::buffer::desc &_input1_desc;
    xhcl::buffer::desc &_output_desc;
    void *_alpha0 = nullptr;
    void *_alpha1 = nullptr;
    void *_beta = nullptr;
  };

  explicit elementwise(xhcl::ops::elementwise::desc &_desc);

  // aten::add
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input0, xhcl::buffer &input1,
                   xhcl::buffer &output, void *alpha0 = nullptr,
                   void *alpha1 = nullptr, void *beta = nullptr);

  // aten::foreach_add
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input0, xhcl::buffer &input1,
                   void *alpha0 = nullptr, void *alpha1 = nullptr,
                   void *beta = nullptr);

 private:
  xhcl::ops::elementwise::desc &_desc;
  void *impl_func;
};
#endif

class clamp : public op_base {
 public:
  class desc : public op_base::desc {
   public:
    desc(xhcl::handle &handle, xhcl::runway runway,
         buffer::desc &tensor_desc);

    xhcl::runway getRunWay() const { return _runway; }

   private:
    xhcl::handle &_handle;
    xhcl::buffer::desc &_tensor_desc;
    xhcl::runway _runway;
  };

  explicit clamp(xhcl::ops::clamp::desc &desc);

  // aten::clamp
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &tensor, void *lower_limit,
                   void *upper_limit);

 private:
  xhcl::ops::clamp::desc &_desc;
  void *impl_func;
};

class mean : public op_base {
 public:
  class desc : public op_base::desc {
   public:
    desc(xhcl::handle &handle, xhcl::op_mean_t runway,
         xhcl::buffer::desc &input_desc, xhcl::buffer::desc &output_desc);

    xhcl::op_mean_t getRunWay() const { return _runway; }

   private:
    xhcl::handle &_handle;
    xhcl::op_mean_t _runway;
    xhcl::buffer::desc &_input_desc;
    xhcl::buffer::desc &_output_desc;
  };

  explicit mean(xhcl::ops::mean::desc &desc);

  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input, xhcl::buffer &output,
                   dim *dimension);
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input, xhcl::buffer &output);

 private:
  xhcl::ops::mean::desc &_desc;
  void *impl_func;
};

class reduce_add : public op_base {
 public:
  reduce_add(xhcl::handle &handle, xhcl::runway runway,
            xhcl::tensor &input_tensor, xhcl::tensor &output_tensor);

  explicit reduce_add(xhcl::ops::reduce_add &other)
      : op_base(other),
        _desc(other.getDesc()),
        _handle(other._handle),
        _runway(other._runway),
        _input_tensor(other._input_tensor),
        _output_tensor(other._output_tensor) {
    DEBUG("reduce_add_ts 拷贝构造!\n");
  }

  xhcl::runway getRunWay() const { return _runway; }

 private:
  xhcl::handle &_handle;
  xhcl::op_base::desc _desc;
  xhcl::runway _runway;
  xhcl::tensor &_input_tensor;
  xhcl::tensor &_output_tensor;

  void run();
};

class iamax : public op_base {
 public:
  iamax(xhcl::handle &handle, xhcl::runway runway,
        xhcl::tensor &input_tensor, xhcl::tensor &output_tensor);

  explicit iamax(xhcl::ops::iamax &other)
      : op_base(other),
        _handle(other._handle),
        _desc(other.getDesc()),
        _runway(other._runway),
        _input_tensor(other._input_tensor),
        _output_tensor(other._output_tensor) {
    DEBUG("iamax_ts 拷贝构造!\n");
  }

  xhcl::runway getRunWay() const { return _runway; }

 private:
  xhcl::handle &_handle;
  xhcl::op_base::desc _desc;
  xhcl::runway _runway;
  xhcl::tensor &_input_tensor;
  xhcl::tensor &_output_tensor;

  void run();
};

class normalization : public op_base {
 public:
  class desc : public op_base::desc {
   public:
    desc(xhcl::handle &handle, xhcl::op_t runway,
         xhcl::buffer::desc &input_desc, xhcl::buffer::desc &output_desc,
         xhcl::buffer::desc &gamma_desc, xhcl::buffer::desc &beta_desc,
         xhcl::buffer::desc &running_mean, /* output */
         xhcl::buffer::desc &running_var,  /* output */
         float epsilon = 1e-5f, float momentum = 0.1f);
    desc(xhcl::handle &handle, xhcl::op_t runway,
         xhcl::buffer::desc &input_desc, xhcl::buffer::desc &output_desc,
         xhcl::buffer::desc &gamma_desc, xhcl::buffer::desc &beta_desc,
         float epsilon = 1e-5f, float momentum = 0.1f);

    xhcl::op_t getRunWay() const { return _runway; }
    xhcl::buffer::desc &getInputDesc() const { return _input_desc; }
    xhcl::handle &getHandle() const { return _handle; }

   private:
    xhcl::handle &_handle;
    xhcl::op_t _runway;
    xhcl::buffer::desc &_input_desc;
    xhcl::buffer::desc &_output_desc;
    xhcl::buffer::desc &_running_mean;
    xhcl::buffer::desc &_running_var;
    xhcl::buffer::desc &_gamma;
    xhcl::buffer::desc &_beta;
  };

  explicit normalization(xhcl::ops::normalization::desc &desc);

  // aten::batch_norm
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input, xhcl::buffer &output,
                   xhcl::buffer &gamma, xhcl::buffer &beta,
                   xhcl::buffer &running_mean, xhcl::buffer &running_var,
                   float epsilon = 1e-5);
  // aten::layer_norm
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input, xhcl::buffer &output,
                   xhcl::buffer &gamma, xhcl::buffer &beta);

 private:
  xhcl::ops::normalization::desc &_desc;
  void *impl_func;
  void *_temp_mem_device = nullptr;
};

class linear : public op_base {
 public:
  class desc : public op_base::desc {
   public:
    desc(xhcl::handle &handle, xhcl::runway runway,
         xhcl::buffer::desc &input_desc, xhcl::buffer::desc &output_desc,
         xhcl::buffer::desc &weight, xhcl::buffer::desc &bias);

    xhcl::runway getRunWay() const { return _runway; }

   private:
    xhcl::handle &_handle;
    xhcl::runway _runway;
    xhcl::buffer::desc &_input_desc;
    xhcl::buffer::desc &_output_desc;
    xhcl::buffer::desc &_weight;
    xhcl::buffer::desc &_bias;
  };

  explicit linear(xhcl::ops::linear::desc &desc);

  // aten::linear
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input, xhcl::buffer &output,
                   xhcl::buffer &weight, xhcl::buffer &bias);

 private:
  xhcl::ops::linear::desc &_desc;
  void *impl_func;
};

class rsub : public op_base {
 public:
  class desc : public op_base::desc {
   public:
    desc(xhcl::handle &handle, xhcl::runway runway,
         xhcl::buffer::desc &input_desc, xhcl::buffer::desc &output_desc,
         xhcl::buffer::desc &other_desc, void *alpha = nullptr);

    xhcl::runway getRunWay() const { return _runway; }

   private:
    xhcl::handle &_handle;
    xhcl::runway _runway;
    xhcl::buffer::desc &_input0_desc;
    xhcl::buffer::desc &_input1_desc;
    xhcl::buffer::desc &_output_desc;
    void *_alpha;
  };

  explicit rsub(xhcl::ops::rsub::desc &desc);

  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input, xhcl::buffer &output,
                   xhcl::buffer &other, void *alpha = nullptr);

 private:
  xhcl::ops::rsub::desc &_desc;
  void *impl_func;
};

/* Dropout USM Version */
// class dropout : public op_base {
//  public:
//   class desc : public op_base::desc {
//    public:
//     desc(xhcl::handle &handle, xhcl::runway runway,
//          xhcl::buffer::desc &input_desc, xhcl::buffer::desc
//          &output_desc, double p = 0.5);

//     xhcl::runway getRunWay() const { return _runway; }

//    private:
//     xhcl::handle &_handle;
//     xhcl::runway _runway;
//     xhcl::buffer::desc &_input_desc;
//     xhcl::buffer::desc &_output_desc;
//     double _p;
//   };

//   explicit dropout(xhcl::ops::dropout::desc &desc);

//   virtual void run(const xhcl::handle::stream &stream,
//                    xhcl::buffer &input, xhcl::buffer &output,
//                    double p = 0.5);

//  private:
//   xhcl::ops::dropout::desc &_desc;
//   void *impl_func;
// };

class dropout : public op_base {
 public:
  explicit dropout(xhcl::handle &handle, xhcl::op_t runway,
                   xhcl::tensor &input_tensor, double p);

  explicit dropout(xhcl::ops::dropout &other)
      : op_base(other),
        _desc(other._desc),
        _handle(other._handle),
        _runway(other._runway),
        _input_tensor(other._input_tensor),
        _p(other._p),
        _tag_tensor(other._tag_tensor) {
    DEBUG("dropout_ts 拷贝构造!\n");
  }

  ~dropout() {}

  void run() override;

  xhcl::op_t getOpType() override { return _runway; }

 private:
  xhcl::op_base::desc _desc;
  xhcl::handle &_handle;
  xhcl::op_t _runway;
  xhcl::tensor &_input_tensor;
  xhcl::tensor _tag_tensor;
  double _p;
};

class embedding : public op_base {
 public:
  class desc : public op_base::desc {
   public:
    desc(xhcl::handle &handle, xhcl::runway runway,
         xhcl::buffer::desc &weight_desc,
         xhcl::buffer::desc &indices_desc, size_t padding_idx,
         xhcl::buffer::desc &output_desc, bool scale_grad_by_freq,
         bool sparse);

    xhcl::runway getRunWay() const { return _runway; }

   private:
    xhcl::handle &_handle;
    xhcl::runway _runway;
    xhcl::buffer::desc &_weight_desc;
    xhcl::buffer::desc &_indices_desc;
    xhcl::buffer::desc &_output_desc;
    size_t _padding_idx;
    bool _scale_grad_by_freq;
    bool _sparse;
  };

  explicit embedding(xhcl::ops::embedding::desc &desc);

  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &weight, xhcl::buffer &indices,
                   xhcl::buffer &output);

 private:
  xhcl::ops::embedding::desc &_desc;
  void *impl_func;
};

class fusion : public op_base {
 public:
  class desc : public op_base::desc {
   public:
    desc(xhcl::handle &handle, xhcl::op_t runway,
         xhcl::buffer::desc &input0_desc, xhcl::buffer::desc &input1_desc,
         xhcl::buffer::desc &input2_desc,
         xhcl::buffer::desc &output_desc);
    desc(xhcl::handle &handle, xhcl::op_t runway,
         xhcl::buffer::desc &input0_desc, xhcl::buffer::desc &input1_desc,
         xhcl::buffer::desc &output_desc);

    xhcl::op_t getRunWay() const { return _runway; }

   private:
    xhcl::handle &_handle;
    xhcl::op_t _runway;
    xhcl::buffer::desc &_input0_desc;
    xhcl::buffer::desc &_input1_desc;
    xhcl::buffer::desc &_input2_desc;
    xhcl::buffer::desc &_output_desc;
  };

  explicit fusion(xhcl::ops::fusion::desc &desc);

  // aten::addmm
  // aten::_addcdiv
  // aten::addcmul_
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input0, xhcl::buffer &input1,
                   xhcl::buffer &input2, xhcl::buffer &output,
                   void *alpha = nullptr, void *beta = nullptr);

  // aten::bmm
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input0, xhcl::buffer &input1,
                   xhcl::buffer &output);

 private:
  xhcl::ops::fusion::desc &_desc;
  void *impl_func;
};

void activation_forward(xhcl::handle &handle, xhcl::op_t activation_type,
                        xhcl::tensor &input_tensor,
                        xhcl::tensor &output_tensor, void *alpha = nullptr,
                        void *beta = nullptr);

void activation_forward(xhcl::handle &handle, xhcl::op_t activation_type,
                        xhcl::buffer::desc &input_desc,
                        xhcl::buffer::desc &output_desc,
                        xhcl::buffer &input, xhcl::buffer &output,
                        void *alpha = nullptr, void *beta = nullptr);

class softmax : public op_base {
 public:
  class desc : public op_base::desc {
   public:
    desc(xhcl::handle &handle, xhcl::op_t runway,
         xhcl::buffer::desc &input_desc, xhcl::buffer::desc &output_desc);

    xhcl::op_t getRunWay() const { return _runway; }
    xhcl::buffer::desc &getInputDesc() const { return _input_desc; }
    xhcl::handle &getHandle() const { return _handle; }

   private:
    xhcl::handle &_handle;
    xhcl::op_t _runway;
    xhcl::buffer::desc &_input_desc;
    xhcl::buffer::desc &_output_desc;
  };

  explicit softmax(xhcl::ops::softmax::desc &desc);

  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::SoftmaxMode_t mode, xhcl::buffer &input,
                   xhcl::buffer &output, void *alpha, void *beta);

  void destroy();

 private:
  xhcl::ops::softmax::desc &_desc;
  void *tmp_device;
  void *impl_func;
};


class remainder_ts : public op_base {
 public:
  explicit remainder_ts(xhcl::handle &handle, xhcl::op_t runway,
                        xhcl::tensor &input0_tensor,
                        xhcl::tensor &input1_tensor,
                        xhcl::tensor &output_tensor);

  explicit remainder_ts(xhcl::ops::remainder_ts &other)
      : op_base(other),
        _desc(other._desc),
        _handle(other._handle),
        _runway(other._runway),
        _input0_tensor(other._input0_tensor),
        _input1_tensor(other._input1_tensor),
        _output_tensor(other._output_tensor) {
    DEBUG("remainder_ts 拷贝构造!\n");
  }

  ~remainder_ts() {}

  void run() override;

  xhcl::op_t getOpType() override { return _runway; }

 private:
  xhcl::op_base::desc _desc;
  xhcl::handle &_handle;
  xhcl::op_t _runway;
  xhcl::tensor &_input0_tensor;
  xhcl::tensor &_input1_tensor;
  xhcl::tensor &_output_tensor;
};

}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_HPP_
