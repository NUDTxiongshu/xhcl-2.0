#ifndef __ONEAPI_NORMALIZATION_IMPL_CPP__
#define __ONEAPI_NORMALIZATION_IMPL_CPP__

#include "oneapi_normalization_impl.hpp"

namespace xhcl {
namespace ops {

void xhcl::ops::batchnormal_oneapi::impl(
    xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
    xhcl::tensor &gamma, xhcl::tensor &beta,
    xhcl::tensor &running_mean, xhcl::tensor &running_var,
    void *tmp_device, float epsilon) {

  DEBUG("oneapi batchnormal use tensor!\n");

  auto sycl_queue =
    static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  dnnl::engine eng = dnnl::sycl_interop::make_engine(sycl_queue->get_device(),
                                                  sycl_queue->get_context());
  dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, *sycl_queue);
  auto input_ts_data = static_cast<tensor_data *>(input.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output.ts_data);
  auto gamma_ts_data = static_cast<tensor_data *>(gamma.ts_data);
  auto beta_ts_data = static_cast<tensor_data *>(beta.ts_data);
  auto running_mean_ts_data = static_cast<tensor_data *>(running_mean.ts_data);
  auto running_var_ts_data = static_cast<tensor_data *>(running_var.ts_data);

  auto gamma_buffer = sycl_buffer_reinterpret<float>(handle, gamma_ts_data);
  auto beta_buffer = sycl_buffer_reinterpret<float>(handle, beta_ts_data);
  auto running_mean_buffer = sycl_buffer_reinterpret<float>(handle, running_mean_ts_data);
  auto running_var_buffer = sycl_buffer_reinterpret<float>(handle, running_var_ts_data);

  auto data_type = input.t_desc->type;
  auto idims = input.t_desc->dims;
  auto format = input.t_desc->ftag;

  auto oneapi_format = input.t_desc->ftag == xhcl::format_tag::NCHW ? 
                            dnnl::memory::format_tag::nchw: 
                            dnnl::memory::format_tag::nhwc;
  dnnl::memory::dims oneapi_dims = {idims[0], idims[1], idims[2], idims[3]};
  const int C = format == xhcl::format_tag::NCHW ? idims[1] : idims[3];

  dnnl::memory::desc stat_md({C}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::x);
 
  dnnl::memory gamma_mem = dnnl::sycl_interop::make_memory(stat_md, eng, gamma_buffer);
  dnnl::memory beta_mem = dnnl::sycl_interop::make_memory(stat_md, eng, beta_buffer);
  dnnl::memory running_mean_mem = dnnl::sycl_interop::make_memory(stat_md, eng, running_mean_buffer);
  dnnl::memory running_var_mem = dnnl::sycl_interop::make_memory(stat_md, eng, running_var_buffer);

  auto flags = dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift;

  if (data_type == xhcl::type::FP32) {
    auto i_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto o_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    
    dnnl::memory::desc src_md(oneapi_dims, dnnl::memory::data_type::f32, oneapi_format);
    dnnl::memory::desc dst_md(oneapi_dims, dnnl::memory::data_type::f32, oneapi_format);

    dnnl::memory src_mem = dnnl::sycl_interop::make_memory(src_md, eng, i_buffer);
    dnnl::memory dst_mem = dnnl::sycl_interop::make_memory(dst_md, eng, o_buffer);

    dnnl::batch_normalization_forward::primitive_desc bn_pd(
        eng, dnnl::prop_kind::forward_inference, src_md, dst_md, epsilon, flags);

    dnnl::batch_normalization_forward bn_prim(bn_pd);

    bn_prim.execute(strm, {
        {DNNL_ARG_SRC, src_mem},
        {DNNL_ARG_MEAN, running_mean_mem},
        {DNNL_ARG_VARIANCE, running_var_mem},
        {DNNL_ARG_SCALE, gamma_mem},
        {DNNL_ARG_SHIFT, beta_mem},
        {DNNL_ARG_DST, dst_mem}
    });
    strm.wait();

  } else if (data_type == xhcl::type::FP16) {
    auto i_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto o_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    dnnl::memory::desc src_md(oneapi_dims, dnnl::memory::data_type::f16, oneapi_format);
    dnnl::memory::desc dst_md(oneapi_dims, dnnl::memory::data_type::f16, oneapi_format);

    dnnl::memory src_mem = dnnl::sycl_interop::make_memory(src_md, eng, i_buffer);
    dnnl::memory dst_mem = dnnl::sycl_interop::make_memory(dst_md, eng, o_buffer);

    dnnl::batch_normalization_forward::primitive_desc bn_pd(
        eng, dnnl::prop_kind::forward_inference, src_md, dst_md, epsilon, flags);

    dnnl::batch_normalization_forward bn_prim(bn_pd);

    bn_prim.execute(strm, {
        {DNNL_ARG_SRC, src_mem},
        {DNNL_ARG_MEAN, running_mean_mem},
        {DNNL_ARG_VARIANCE, running_var_mem},
        {DNNL_ARG_SCALE, gamma_mem},
        {DNNL_ARG_SHIFT, beta_mem},
        {DNNL_ARG_DST, dst_mem}
    });
    strm.wait();
  }
    
}

void xhcl::ops::layernormal_oneapi::impl(
    xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
    xhcl::tensor &gamma, xhcl::tensor &beta, xhcl::tensor &running_mean,
    xhcl::tensor &running_var, void *tmp_device, float epsilon) {
  DEBUG("oneapi layernormal use tensor!\n");
  auto sycl_queue =
    static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  dnnl::engine eng = dnnl::sycl_interop::make_engine(sycl_queue->get_device(),
                                                  sycl_queue->get_context());
  dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, *sycl_queue);
  auto input_ts_data = static_cast<tensor_data *>(input.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output.ts_data);
  auto gamma_ts_data = static_cast<tensor_data *>(gamma.ts_data);
  auto beta_ts_data = static_cast<tensor_data *>(beta.ts_data);

  auto gamma_buffer = sycl_buffer_reinterpret<float>(handle, gamma_ts_data);
  auto beta_buffer = sycl_buffer_reinterpret<float>(handle, beta_ts_data);

  auto data_type = input.t_desc->type;
  auto idims = input.t_desc->dims;
  auto format = input.t_desc->ftag;

  auto oneapi_format = dnnl::memory::format_tag::nc;
  const int N = idims[0];
  const int C = idims[1] * idims[2] * idims[3];
  dnnl::memory::dims oneapi_dims = {N, C};

  dnnl::memory::desc stat_md({C}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::x);
 
  dnnl::memory gamma_mem = dnnl::sycl_interop::make_memory(stat_md, eng, gamma_buffer);
  dnnl::memory beta_mem = dnnl::sycl_interop::make_memory(stat_md, eng, beta_buffer);

  auto flags = dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift;

  if (data_type == xhcl::type::FP32) {
    auto i_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto o_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    
    dnnl::memory::desc src_md(oneapi_dims, dnnl::memory::data_type::f32, oneapi_format);
    dnnl::memory::desc dst_md(oneapi_dims, dnnl::memory::data_type::f32, oneapi_format);

    dnnl::memory src_mem = dnnl::sycl_interop::make_memory(src_md, eng, i_buffer);
    dnnl::memory dst_mem = dnnl::sycl_interop::make_memory(dst_md, eng, o_buffer);

    dnnl::layer_normalization_forward::primitive_desc ln_pd(
        eng, dnnl::prop_kind::forward_inference, src_md, dst_md, epsilon, flags);

    dnnl::layer_normalization_forward ln_prim(ln_pd);

    ln_prim.execute(strm, {
        {DNNL_ARG_SRC, src_mem},
        {DNNL_ARG_SCALE, gamma_mem},
        {DNNL_ARG_SHIFT, beta_mem},
        {DNNL_ARG_DST, dst_mem}
    });
    strm.wait();

  } else if (data_type == xhcl::type::FP16) {
    auto i_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto o_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    
    dnnl::memory::desc src_md(oneapi_dims, dnnl::memory::data_type::f16, oneapi_format);
    dnnl::memory::desc dst_md(oneapi_dims, dnnl::memory::data_type::f16, oneapi_format);

    dnnl::memory src_mem = dnnl::sycl_interop::make_memory(src_md, eng, i_buffer);
    dnnl::memory dst_mem = dnnl::sycl_interop::make_memory(dst_md, eng, o_buffer);

    dnnl::layer_normalization_forward::primitive_desc ln_pd(
        eng, dnnl::prop_kind::forward_inference, src_md, dst_md, epsilon, flags);

    dnnl::layer_normalization_forward ln_prim(ln_pd);

    ln_prim.execute(strm, {
        {DNNL_ARG_SRC, src_mem},
        {DNNL_ARG_SCALE, gamma_mem},
        {DNNL_ARG_SHIFT, beta_mem},
        {DNNL_ARG_DST, dst_mem}
    });
    strm.wait();
  }    
}
}  // namespace ops
}  // namespace xhcl

#endif  // __ONEAPI_NORMALIZATION_IMPL_CPP__
