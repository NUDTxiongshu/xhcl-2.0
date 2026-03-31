#ifndef __CNN_CONV_BACKWARD_DATA_BASE_CPP__
#define __CNN_CONV_BACKWARD_DATA_BASE_CPP__

#include "xhcl/cnn.hpp"
#include "xhcl/factor.hpp"

namespace xhcl {
namespace cnn {

convolution_backward_data::convolution_backward_data(xhcl::handle &handle, xhcl::tensor &grad_output,
                         xhcl::tensor &filter, xhcl::tensor &grad_input,
                         xhcl::op_t runway,
                         xhcl::cnn::conv_params &params, void *alpha,
                         void *beta)
    : _desc(op_base::desc(handle)),//绑定handle
      xhcl::op_base(_desc),//调用基类构造函数
      _handle(handle),//保存handle引用
      _runway(runway),//保存操作类型
      _grad_output(grad_output),//保存输出梯度张量引用
      _filter(filter),//保存卷积核张量引用
      _grad_input(grad_input),//保存输入梯度张量引用
      _params(params),//保存卷积参数引用
      _alpha(alpha),//保存alpha指针
      _beta(beta) {//保存beta指针
  DEBUG("convolution_backward_data 构造!\n");
  switch (runway) {//根据操作类型选择具体实现
    case xhcl::op_t::im2col_gemm:
      _func_impl =
          factor<convolution_backward_data_factor>::create("im2col_gemm");
      break;
    default:
      printf("unsupport type!\n");
  }
}

void convolution_backward_data::run() {//执行具体实现
  //func是一个optional，value()返回其中的unique_ptr，如果是空就会抛异常，再使用impl方法,调用具体实现类的impl方法,反向卷积可以有多种实现方法
  _func_impl.value()->impl(_handle, _grad_output, _filter, _grad_input, _params, _alpha,
                           _beta);
}

}  // namespace cnn
}  // namespace xhcl

#endif
