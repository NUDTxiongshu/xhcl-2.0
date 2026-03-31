#ifndef __CNN_IMPL_HPP__
#define __CNN_IMPL_HPP__
#include "xhcl/cnn.hpp"
#include "xhcl/common.hpp"

namespace xhcl {
namespace cnn {

class conv_impl {
 public:
  virtual void direct_conv(xhcl::handle &handle, xhcl::tensor &input,
                           xhcl::tensor &filter, xhcl::tensor &output,
                           xhcl::cnn::conv_params &params, void *alpha,
                           void *beta) {
    DEFAULT_RETURN("");
  }
  virtual void implicit_gemm(xhcl::handle &handle, xhcl::tensor &input,
                             xhcl::tensor &filter, xhcl::tensor &output,
                             xhcl::cnn::conv_params &params, void *alpha,
                             void *beta) {
    DEFAULT_RETURN("");
  }
};

class average_pool_impl {
 public:
  virtual void average_pool2d(xhcl::handle &handle, xhcl::tensor &input,
                              xhcl::tensor &output, xhcl::dims kernel_size,
                              xhcl::dims stride, xhcl::dims padding) {
    DEFAULT_RETURN("");
  }
};

class max_pool_impl {
 public:
  virtual void max_pool2d(xhcl::handle &handle, xhcl::tensor &input,
                          xhcl::tensor &output, xhcl::dims kernel_size,
                          xhcl::dims stride, xhcl::dims dilation,
                          xhcl::dims padding) {
    DEFAULT_RETURN("");
  }
};

class max_pool_indices_impl {
 public:
  virtual void max_pool2d_indices(xhcl::handle &handle, xhcl::tensor &input,
                                  xhcl::tensor &output,
                                  xhcl::tensor &output_indices,
                                  xhcl::dims kernel_size, xhcl::dims stride,
                                  xhcl::dims dilation, xhcl::dims padding) {
    DEFAULT_RETURN("");
  }
};

}  // namespace cnn
}  // namespace xhcl

#endif  // __CNN_IMPL_HPP__
