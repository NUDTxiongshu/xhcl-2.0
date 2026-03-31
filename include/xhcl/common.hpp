#ifndef _COMMON_HPP_
#define _COMMON_HPP_

// #include "xhcl/buffer.hpp"
#include "xhcl/debug.hpp"
#include "xhcl/device.hpp"
#include "xhcl/exception.hpp"
#include "xhcl/export.hpp"
#include "xhcl/tensor.hpp"

#define DEFAULT_RETURN(str) printf("%s %s no impl now\n", __func__, str)

namespace xhcl
{

  // class algo_combine {
  //  public:
  //   algo_combine(xhcl::algo_t algo, xhcl::device_type type) {
  //     algo_ = algo;
  //     type_ = type;
  //   }

  //  private:
  //   xhcl::algo_t algo_;
  //   xhcl::device_type type_;
  // };

  class op_base
  {
  public:
    class desc
    {
    public:
      // desc(){};
      explicit desc(xhcl::handle &handle) : handle_(handle) {}
      explicit desc(xhcl::handle &handle, xhcl::op_t op_type)
          : handle_(handle), op_type_(op_type) {}

      xhcl::op_t getOpType() { return op_type_; }
      virtual xhcl::handle getHandle() { return handle_; }

    private:
      xhcl::handle &handle_;
      xhcl::op_t op_type_ = {};
      xhcl::op_mean_t op_mean_type_ = {};
      xhcl::elementwise_t elementwise_type_ = {};
      xhcl::op_t softmax_type_ = {};
      xhcl::runway runway_ = {};
    };

    explicit op_base(xhcl::op_base::desc &desc) : _desc(desc)
    {
      DEBUG("op_base 构造!\n");
    }

    explicit op_base(const xhcl::op_base &other) : _desc(other._desc)
    {
      DEBUG("op_base 拷贝构造!\n");
    }

    explicit op_base(const xhcl::op_base &&other) : _desc(other._desc)
    {
      DEBUG("op_base 移动拷贝构造!\n");
    }

    virtual void run() { DEBUG("op_base run()\n"); }

#ifdef TEST
    virtual void run(const xhcl::handle::stream &stream, xhcl::buffer &src,
                     xhcl::buffer &dst, void *alpha = nullptr,
                     void *beta = nullptr)
    {
      // printf("op_base run enter!\n");
    }
    // ElementWise
    virtual void run(const xhcl::handle::stream &stream, xhcl::buffer &input0,
                     xhcl::buffer &input1, xhcl::buffer &output, void *alpha0,
                     void *alpha1, void *beta) {}

    // ElementWsie
    virtual void run(const xhcl::handle::stream &stream, xhcl::buffer &input0,
                     xhcl::buffer &input1, void *alpha0, void *alpha1,
                     void *beta) {}

    // Clamp
    virtual void run(const xhcl::handle::stream &stream, xhcl::buffer &tensor,
                     void *lower_limit, void *upper_limit) {}

    // Mean
    virtual void run(const xhcl::handle::stream &stream, xhcl::buffer &input,
                     xhcl::buffer &output, dim *dimension) {}
    // Mean
    virtual void run(const xhcl::handle::stream &stream, xhcl::buffer &input,
                     xhcl::buffer &output) {}

    // Rsub
    virtual void run(const xhcl::handle::stream &stream, xhcl::buffer &input,
                     xhcl::buffer &output, xhcl::buffer &other, void *alpha) {}

    // Dropout
    virtual void run(const xhcl::handle::stream &stream, xhcl::buffer &input,
                     xhcl::buffer &output, double p) {}

    // Linear
    virtual void run(const xhcl::handle::stream &stream, xhcl::buffer &input,
                     xhcl::buffer &output, xhcl::buffer &weight,
                     xhcl::buffer &bias) {}

    // Softmax
    virtual void run(const xhcl::handle::stream &stream, xhcl::SoftmaxMode_t mode,
                     xhcl::buffer &input, xhcl::buffer &output, void *alpha,
                     void *beta) {}

    // Normalization
    virtual void run(const xhcl::handle::stream &stream, xhcl::buffer &input,
                     xhcl::buffer &output, xhcl::buffer &gamma,
                     xhcl::buffer &beta, xhcl::buffer &running_mean,
                     xhcl::buffer &running_var) {}
    virtual void run(const xhcl::handle::stream &stream, xhcl::buffer &input0,
                     xhcl::buffer &input1, xhcl::buffer &input2,
                     xhcl::buffer &output, void *value) {}
#endif

    virtual xhcl::op_base::desc &getDesc() { return _desc; }

    virtual xhcl::op_t getOpType() { return _desc.getOpType(); }

  private:
    xhcl::op_base::desc &_desc;
  };

  void allocateResourceWay(size_t localmem_max_size /*Byte*/,
                           size_t src_local_size /*elementsize*/,
                           size_t *dst_local_size, int bpe, size_t extra);

} // namespace xhcl

#endif // _XHCL_
