#ifndef _CNN_HPP_
#define _CNN_HPP_

#include "xhcl/common.hpp"
#include "xhcl/factor.hpp"

namespace xhcl
{
  namespace cnn
  {

    xhcl::cnn::conv_params conv_params_calc(xhcl::tensor &input,
                                            xhcl::tensor &filter, int h_pad = 0,
                                            int w_pad = 0, int h_stride = 1,
                                            int w_stride = 1);

    xhcl::cnn::conv_params conv_backward_data_params_calc(
        xhcl::tensor &grad_output, xhcl::tensor &filter,
        xhcl::tensor &grad_input, int h_pad = 0, int w_pad = 0,
        int h_stride = 1, int w_stride = 1);

    void conv_mem_init(xhcl::cnn::conv_params);

    void conv_mem_release(xhcl::cnn::conv_params);

    class convolution : public op_base
    {
    public:
      explicit convolution(xhcl::handle &handle, xhcl::tensor &input,
                           xhcl::tensor &filter, xhcl::tensor &output,
                           xhcl::op_t runway, xhcl::cnn::conv_params &params,
                           void *alpha = nullptr, void *beta = nullptr);

      // explicit convolution(xhcl::cnn::convolution &other)
      //     : op_base(other),
      //       _desc(other._desc),
      //       _handle(other._handle),
      //       _runway(other._runway),
      //       _input(other._input),
      //       _filter(other._filter),
      //       _output(other._output),
      //       _params(other._params) {
      //   DEBUG("dropout_ts 拷贝构造!\n");
      // }

      xhcl::op_t getRunWay() { return _runway; }

      ~convolution() = default;

      void run() override;

    private:
      xhcl::op_base::desc _desc;
      xhcl::handle &_handle;
      xhcl::op_t _runway;
      xhcl::tensor &_input;
      xhcl::tensor &_filter;
      xhcl::tensor &_output;
      xhcl::cnn::conv_params &_params;
      void *_alpha = nullptr;
      void *_beta = nullptr;
      std::optional<std::unique_ptr<convolution_factor>> _func_impl;
    };

    class convolution_backward_data : public op_base
    {
    public:
      explicit convolution_backward_data(
          xhcl::handle &handle, xhcl::tensor &grad_output, xhcl::tensor &filter,
          xhcl::tensor &grad_input, xhcl::op_t runway,
          xhcl::cnn::conv_params &params, void *alpha = nullptr,
          void *beta = nullptr);

      ~convolution_backward_data() = default;

      void run() override;

    private:
      xhcl::op_base::desc _desc;
      xhcl::handle &_handle;
      xhcl::op_t _runway;
      xhcl::tensor &_grad_output;
      xhcl::tensor &_filter;
      xhcl::tensor &_grad_input;
      xhcl::cnn::conv_params &_params;
      void *_alpha = nullptr;
      void *_beta = nullptr;
      std::optional<std::unique_ptr<convolution_backward_data_factor>> _func_impl;
    };

    // 最大池化
    class max_pool2d
    {
    public:
      max_pool2d(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
                 xhcl::tensor &output, xhcl::dims &kernel_size, xhcl::dims &stride,
                 xhcl::dims dilation = {1, 1, 1, 1}, bool ceil_mode = 0,
                 xhcl::dims paddding = {0, 0, 0, 0});

      xhcl::op_t getRunWay() { return _runway; }
      static xhcl::dims
      getOutputTensor(const xhcl::dims &i_shape, const xhcl::dims &stride_shape,
                      const xhcl::dims &k_shape, xhcl::dims dilation = {1, 1, 1, 1},
                      bool ceil_mode = 0, xhcl::dims padding = {0, 0, 0, 0});
      // aten::max_pool2d
      void run();
      // aten::max_pool2d_with_indices
      // void run(xhcl::handle &handle, xhcl::tensor &input,
      //          xhcl::tensor &output, xhcl::dims kernel_size,
      //          xhcl::dims stride, xhcl::dims dilation, bool ceil_mode);
      // aten::adaptive_avg_pool2d
      // void run(xhcl::handle &handle, xhcl::buffer &input,
      //          xhcl::buffer &output, xhcl::dims output_size);

    private:
      xhcl::handle &_handle;
      xhcl::op_t _runway;
      xhcl::tensor &_input;
      xhcl::tensor &_output;
      xhcl::dims &_kernel_size;
      xhcl::dims &_stride;
      xhcl::dims _padding;
      xhcl::dims _dilation;
      bool _ceil_mode;
      std::optional<std::unique_ptr<maxpool2d_factor>> _func_impl;
    };

    // 最大池化
    class max_pool2d_indices
    {
    public:
      max_pool2d_indices(xhcl::handle &handle, xhcl::op_t runway,
                         xhcl::tensor &input, xhcl::tensor &output,
                         xhcl::tensor &output_indices, xhcl::dims &kernel_size,
                         xhcl::dims &stride, xhcl::dims dilation = {1, 1, 1, 1},
                         bool ceil_mode = 0, xhcl::dims paddding = {0, 0, 0, 0});

      xhcl::op_t getRunWay() { return _runway; }
      static xhcl::dims
      getOutputTensor(const xhcl::dims &i_shape, const xhcl::dims &stride_shape,
                      const xhcl::dims &k_shape, xhcl::dims dilation = {1, 1, 1, 1},
                      bool ceil_mode = 0, xhcl::dims padding = {0, 0, 0, 0});
      // aten::max_pool2d_with_indices
      void run();

    private:
      xhcl::handle &_handle;
      xhcl::op_t _runway;
      xhcl::tensor &_input;
      xhcl::tensor &_output;
      xhcl::tensor &_output_indices;
      xhcl::dims &_kernel_size;
      xhcl::dims &_stride;
      xhcl::dims _padding;
      xhcl::dims _dilation;
      bool _ceil_mode;
      void *impl_func;
    };

    // 最大池化
    class avg_pool2d
    {
    public:
      avg_pool2d(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
                 xhcl::tensor &output, xhcl::dims &kernel_size, xhcl::dims &stride,
                 xhcl::dims paddding = {0, 0, 0, 0});

      xhcl::op_t getRunWay() { return _runway; }
      // aten::average_pool2d
      void run();
      static xhcl::dims getOutputTensor(const xhcl::dims &i_shape,
                                        const xhcl::dims &stride_shape,
                                        const xhcl::dims &k_shape,
                                        xhcl::dims padding = {0, 0, 0, 0});

    private:
      xhcl::handle &_handle;
      xhcl::op_t _runway;
      xhcl::tensor &_input;
      xhcl::tensor &_output;
      xhcl::dims &_kernel_size;
      xhcl::dims &_stride;
      xhcl::dims _padding;
      std::optional<std::unique_ptr<avgpool2d_factor>> _func_impl;
    };

  } // namespace cnn
} // namespace xhcl

#endif // _CNN_HPP_
