#ifndef _COMMON_BUFFER_HPP_
#define _COMMON_BUFFER_HPP_

#include <random>

#include "xhcl/buffer.hpp"
#include "xhcl/debug.hpp"
#include "xhcl/exception.hpp"
#include "xhcl/export.hpp"
#include "xhcl/tensor.hpp"

#define DEFAULT_RETURN(str) printf("%s %s no impl now\n", __func__, str)

namespace xhcl {

class op_base {
 public:
  class desc {
   public:
    // desc(){};
    explicit desc(xhcl::handle &handle) : handle_(handle) {}
    explicit desc(xhcl::handle &handle, xhcl::op_t op_type)
        : handle_(handle), op_type_(op_type) {}
    explicit desc(xhcl::handle &handle, xhcl::op_mean_t op_type)
        : handle_(handle), op_mean_type_(op_type) {}
    explicit desc(xhcl::handle &handle, xhcl::elementwise_t op_type)
        : handle_(handle), elementwise_type_(op_type) {}
    explicit desc(xhcl::handle &handle, xhcl::runway op_type)
        : handle_(handle), runway_(op_type) {}
    // ~desc() = default;clear

    // explicit desc(xhcl::op_base::desc &other)
    //     : handle_(other.handle_),
    //       runway_(other.runway_),
    //       op_type_(other.op_type_),
    //       op_mean_type_(other.op_mean_type_),
    //       elementwise_type_(other.elementwise_type_) {
    //   printf("op_wait 拷贝构造!\n");
    // }

    // desc &operator=(const xhcl::op_base::desc &other) {
    //   if (this != &other) {
    //     this->handle_ = other.handle_;
    //     this->runway_ = other.runway_;
    //     this->op_type_ = other.op_type_;
    //     this->op_mean_type_ = other.op_mean_type_;
    //     this->elementwise_type_ = other.elementwise_type_;
    //   }
    //   return *this;
    // };

    xhcl::op_t getOpType() { return op_type_; }
    virtual xhcl::handle getHandle() {
      // printf("op_base getHandle()\n");
      return handle_;
    }
    //   // Activation
    //   desc(xhcl::handle &handle, xhcl::activation_t runway,
    //        xhcl::buffer::desc &src_desc, xhcl::buffer::desc &dst_desc,
    //        void *alpha, void *beta)
    //       : _handle(handle), _activation_t(runway) {
    //     printf("op_base::desc 构造!\n");
    //   }

    //   // ElementWise
    //   desc(xhcl::handle &handle, xhcl::elementwise_t runway,
    //        xhcl::buffer::desc &input0_desc, xhcl::buffer::desc
    //        &input1_desc, xhcl::buffer::desc &output_desc, void *alpha0 =
    //        nullptr, void *alpha1 = nullptr, void *beta = nullptr)
    //       : _handle(handle), _elementwise_t(runway) {}

    //   // ElementWise
    //   desc(xhcl::handle &handle, xhcl::elementwise_t runway,
    //        xhcl::buffer::desc &input0_desc, xhcl::buffer::desc
    //        &output_desc, void *alpha0 = nullptr, void *alpha1 = nullptr, void
    //        *beta = nullptr)
    //       : _handle(handle), _elementwise_t(runway) {}

    //   // Clamp
    //   desc(xhcl::handle &handle, xhcl::runway runway,
    //        buffer::desc &tensor_desc)
    //       : _handle(handle), _runway(runway) {}

    //   // Mean
    //   desc(xhcl::handle &handle, xhcl::op_mean_t runway,
    //        xhcl::buffer::desc &input_desc, xhcl::buffer::desc
    //        &output_desc)
    //       : _handle(handle), _op_mean_t(runway) {}

    //   // Rsub
    //   desc(xhcl::handle &handle, xhcl::runway runway,
    //        xhcl::buffer::desc &input_desc, xhcl::buffer::desc
    //        &output_desc, xhcl::buffer::desc &other_desc, void *alpha =
    //        nullptr)
    //       : _handle(handle), _runway(runway) {}

    //   // Dropout
    //   desc(xhcl::handle &handle, xhcl::runway runway,
    //        xhcl::buffer::desc &input_desc, xhcl::buffer::desc
    //        &output_desc, double p)
    //       : _handle(handle), _runway(runway) {}

    //   // Linear
    //   desc(xhcl::handle &handle, xhcl::runway runway,
    //        xhcl::buffer::desc &input_desc, xhcl::buffer::desc
    //        &output_desc, xhcl::buffer::desc &weight, xhcl::buffer::desc
    //        &bias)
    //       : _handle(handle), _runway(runway) {}

    //   desc(const xhcl::op_base::desc &other)
    //       : _handle(other._handle), _activation_t(other._activation_t) {
    //     printf("op_base::desc 拷贝构造!\n");
    //   }
    //   //~desc();

    //   xhcl::handle getHandle() const {
    //     printf("op_base getHandle()!\n");
    //     return _handle;
    //   }
    //   xhcl::runway getRunWay() const { return _runway; }
    //   xhcl::activation_t getActivationWay() const { return _activation_t;
    //   }

   private:
    xhcl::handle &handle_;
    xhcl::op_t op_type_ = {};
    xhcl::op_mean_t op_mean_type_ = {};
    xhcl::elementwise_t elementwise_type_ = {};
    xhcl::op_t softmax_type_ = {};
    xhcl::runway runway_ = {};
  };

  explicit op_base(xhcl::op_base::desc &desc) : _desc(desc) {
    // printf("op_base 构造!\n");
  }

  explicit op_base(const xhcl::op_base &other) : _desc(other._desc) {
    // printf("op_base 拷贝构造!\n");
  }

  explicit op_base(const xhcl::op_base &&other) : _desc(other._desc) {
    // printf("op_base 移动拷贝构造!\n");
  }

  virtual void run() { printf("op_base run()\n"); }
  // Activation
  virtual void run(const xhcl::handle::stream &stream, xhcl::buffer &src,
                   xhcl::buffer &dst, void *alpha = nullptr,
                   void *beta = nullptr) {
    // printf("op_base run enter!\n");
  }
  // ElementWise
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input0, xhcl::buffer &input1,
                   xhcl::buffer &output, void *alpha0, void *alpha1,
                   void *beta) {}

  // ElementWsie
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input0, xhcl::buffer &input1,
                   void *alpha0, void *alpha1, void *beta) {}

  // Clamp
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &tensor, void *lower_limit,
                   void *upper_limit) {}

  // Mean
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input, xhcl::buffer &output,
                   dim *dimension) {}
  // Mean
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input, xhcl::buffer &output) {}

  // Rsub
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input, xhcl::buffer &output,
                   xhcl::buffer &other, void *alpha) {}

  // Dropout
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input, xhcl::buffer &output, double p) {}

  // Linear
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input, xhcl::buffer &output,
                   xhcl::buffer &weight, xhcl::buffer &bias) {}

  // Softmax
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::SoftmaxMode_t mode, xhcl::buffer &input,
                   xhcl::buffer &output, void *alpha, void *beta) {}

  // Normalization
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input, xhcl::buffer &output,
                   xhcl::buffer &gamma, xhcl::buffer &beta,
                   xhcl::buffer &running_mean,
                   xhcl::buffer &running_var) {}
  virtual void run(const xhcl::handle::stream &stream,
                   xhcl::buffer &input0, xhcl::buffer &input1,
                   xhcl::buffer &input2, xhcl::buffer &output,
                   void *value) {}
  // // Normalization
  // virtual void run(const xhcl::handle::stream &stream,
  //                  xhcl::buffer &input, xhcl::buffer &output,
  //                  xhcl::buffer &gamma, xhcl::buffer &beta) {}

  virtual xhcl::op_base::desc &getDesc() { return _desc; }

  virtual xhcl::op_t getOpType() { return _desc.getOpType(); }

 private:
  xhcl::op_base::desc &_desc;
};

}  // namespace xhcl

#endif  // _XHCL_
