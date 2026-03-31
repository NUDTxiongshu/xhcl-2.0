#ifndef __ONEAPI_DIRECT_CONV_IMPL_CPP__
#define __ONEAPI_DIRECT_CONV_IMPL_CPP__

#include "oneapi_conv_impl.hpp"

namespace xhcl {
namespace cnn {

// ONEAPI is the second choice;

void direct_conv_oneapi::impl(xhcl::handle &handle, xhcl::tensor &input,
                            xhcl::tensor &filter, xhcl::tensor &output,
                            xhcl::cnn::conv_params &params, void *alpha,
                            void *beta) {
  DEBUG("oneapi direct_conv use tensor!\n");

  if (alpha != nullptr || beta != nullptr) {
    throw unimplemented("xhcl", "alpha and beta must be default", "not support non-zero!");
  }

  auto sycl_queue =
    static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  dnnl::engine eng = dnnl::sycl_interop::make_engine(sycl_queue->get_device(),
                                                  sycl_queue->get_context());
  dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, *sycl_queue);
  
  dnnl::memory::data_type dt = dnnl::memory::data_type::f32;
  auto input_ts_data = static_cast<tensor_data *>(input.ts_data);
  auto weight_ts_data = static_cast<tensor_data *>(filter.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output.ts_data);
  
  auto itype = input.t_desc->type;

  if (itype == xhcl::type::FP16) {
    dt = dnnl::memory::data_type::f16;
  } else if (itype == xhcl::type::INT8) {
#ifdef INT8_SUP
    dt = dnnl::memory::data_type::s8;
#endif
  }

  dnnl::memory::dims src_dims    = {params.n, params.c_in, params.in_h, params.in_w};
  dnnl::memory::dims weight_dims = {params.c_out, params.c_in, params.k_h, params.k_w};
  dnnl::memory::dims dst_dims    = {params.n, params.c_out, params.out_h, params.out_w};
  dnnl::memory::dims strides     = {params.h_stride, params.w_stride};
  dnnl::memory::dims padding_l   = {params.h_pad, params.w_pad};
  dnnl::memory::dims padding_r   = {params.h_pad, params.w_pad};

  auto src_md    = dnnl::memory::desc(src_dims, dt, dnnl::memory::format_tag::nchw);
  auto weight_md = dnnl::memory::desc(weight_dims, dt, dnnl::memory::format_tag::oihw);
  auto dst_md    = dnnl::memory::desc(dst_dims, dt, dnnl::memory::format_tag::nchw);

  if (itype == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto weight_buffer = sycl_buffer_reinterpret<float>(handle, weight_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    dnnl::memory src_mem = dnnl::sycl_interop::make_memory(src_md, eng, input_buffer);
    dnnl::memory weight_mem = dnnl::sycl_interop::make_memory(src_md, eng, weight_buffer);
    dnnl::memory dst_mem = dnnl::sycl_interop::make_memory(src_md, eng, output_buffer);

    auto conv_pd = dnnl::convolution_forward::primitive_desc(
          eng,
          dnnl::prop_kind::forward_inference,
          dnnl::algorithm::convolution_direct,
          src_md, weight_md, dst_md,
          strides, padding_l, padding_r
    );

    dnnl::convolution_forward(conv_pd).execute(strm, {
        {DNNL_ARG_SRC, src_mem},
        {DNNL_ARG_WEIGHTS, weight_mem},
        {DNNL_ARG_DST, dst_mem}
    });
    strm.wait();
  } else if (itype == xhcl::type::FP16) {
    auto input_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto weight_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, weight_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    dnnl::memory src_mem = dnnl::sycl_interop::make_memory(src_md, eng, input_buffer);
    dnnl::memory weight_mem = dnnl::sycl_interop::make_memory(src_md, eng, weight_buffer);
    dnnl::memory dst_mem = dnnl::sycl_interop::make_memory(src_md, eng, output_buffer);

    auto conv_pd = dnnl::convolution_forward::primitive_desc(
          eng,
          dnnl::prop_kind::forward_inference,
          dnnl::algorithm::convolution_direct,
          src_md, weight_md, dst_md,
          strides, padding_l, padding_r
    );

    dnnl::convolution_forward(conv_pd).execute(strm, {
        {DNNL_ARG_SRC, src_mem},
        {DNNL_ARG_WEIGHTS, weight_mem},
        {DNNL_ARG_DST, dst_mem}
    });
    strm.wait();
    } else if (itype == xhcl::type::INT8) {
#ifdef INT8_SUP
      auto input_buffer = sycl_buffer_reinterpret<int8_t>(handle, input_ts_data);
      auto weight_buffer = sycl_buffer_reinterpret<int8_t>(handle, weight_ts_data);
      auto output_buffer = sycl_buffer_reinterpret<int8_t>(handle, output_ts_data);
      dnnl::memory src_mem = dnnl::sycl_interop::make_memory(src_md, eng, input_buffer);
      dnnl::memory weight_mem = dnnl::sycl_interop::make_memory(src_md, eng, weight_buffer);
      dnnl::memory dst_mem = dnnl::sycl_interop::make_memory(src_md, eng, output_buffer);

      auto conv_pd = dnnl::convolution_forward::primitive_desc(
            eng,
            dnnl::prop_kind::forward_inference,
            dnnl::algorithm::convolution_direct,
            src_md, weight_md, dst_md,
            strides, padding_l, padding_r
      );

      dnnl::convolution_forward(conv_pd).execute(strm, {
          {DNNL_ARG_SRC, src_mem},
          {DNNL_ARG_WEIGHTS, weight_mem},
          {DNNL_ARG_DST, dst_mem}
      });
      strm.wait();
#endif
  }
}

}  // namespace cnn
}  // namespace xhcl

#endif  // __ONEAPI_CONV_IMPL_CPP__
