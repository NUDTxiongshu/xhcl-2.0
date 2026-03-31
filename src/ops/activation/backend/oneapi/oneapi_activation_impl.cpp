#ifndef __ONEAPI_ACTIVATION_FACTOR_IMPL_CPP__
#define __ONEAPI_ACTIVATION_FACTOR_IMPL_CPP__
#include "oneapi_activation_impl.hpp"

namespace xhcl {
namespace ops {

static void oneapi_activation_forward_test(
  xhcl::handle &handle, xhcl::tensor &input_tensor,
  xhcl::tensor &output_tensor, void* alpha, void* beta,
  dnnl::algorithm algo) {
    auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

    dnnl::engine eng = dnnl::sycl_interop::make_engine(sycl_queue->get_device(),
                                                   sycl_queue->get_context());
    dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, *sycl_queue);

    auto oneapi_format = dnnl::memory::format_tag::nchw;
    if (input_tensor.t_desc->ftag == xhcl::format_tag::NHWC)
      oneapi_format = dnnl::memory::format_tag::nhwc;

    auto input_ts_data = static_cast<tensor_data *>(input_tensor.ts_data);
    auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);

    if (input_tensor.t_desc->type == xhcl::type::FP32) {
      auto oneapi_dtype = dnnl::memory::data_type::f32;
      auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
      auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
      size_t size = input_tensor.t_desc->size;

      dnnl::memory::desc md({1, 1, static_cast<long>(size), 1},
                      oneapi_dtype,
                      oneapi_format);

      dnnl::memory src_mem = dnnl::sycl_interop::make_memory(md, eng, input_buffer);
      dnnl::memory dst_mem = dnnl::sycl_interop::make_memory(md, eng, output_buffer);

      auto act_pd = dnnl::eltwise_forward::primitive_desc(
              eng,
              dnnl::prop_kind::forward_inference,
              algo,
              md, md,
              0.0f, 0.0f);

      auto act_prim = dnnl::eltwise_forward(act_pd);

      act_prim.execute(strm, {{DNNL_ARG_SRC, src_mem},
                              {DNNL_ARG_DST, dst_mem}});

      strm.wait();

    } else if (input_tensor.t_desc->type == xhcl::type::FP16) {
      auto oneapi_dtype = dnnl::memory::data_type::f16;
      auto input_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
      auto output_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
      size_t size = input_tensor.t_desc->size;

      dnnl::memory::desc md({1, 1, static_cast<long>(size), 1},
                      oneapi_dtype,
                      oneapi_format);

      dnnl::memory src_mem = dnnl::sycl_interop::make_memory(md, eng, input_buffer);
      dnnl::memory dst_mem = dnnl::sycl_interop::make_memory(md, eng, output_buffer);

      auto act_pd = dnnl::eltwise_forward::primitive_desc(
              eng,
              dnnl::prop_kind::forward_inference,
              algo,
              md, md,
              0.0f, 0.0f);

      auto act_prim = dnnl::eltwise_forward(act_pd);

      act_prim.execute(strm, {{DNNL_ARG_SRC, src_mem},
                              {DNNL_ARG_DST, dst_mem}});

      strm.wait();
    }
}

void relu_oneapi::impl(xhcl::handle &handle, xhcl::op_t runway,
                     xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                     void *alpha, void *beta) {
  DEBUG("onednn relu impl use tensor!\n");
  oneapi_activation_forward_test(handle, src_tensor, dst_tensor, alpha, beta,
                               dnnl::algorithm::eltwise_relu);
}

void sigmoid_oneapi::impl(xhcl::handle &handle, xhcl::op_t runway,
                     xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                     void *alpha, void *beta) {
  DEBUG("onednn sigmoid_oneapi impl use tensor!\n");
  oneapi_activation_forward_test(handle, src_tensor, dst_tensor, alpha, beta,
                               dnnl::algorithm::eltwise_logistic);
}

void tanh_oneapi::impl(xhcl::handle &handle, xhcl::op_t runway,
                     xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                     void *alpha, void *beta) {
  DEBUG("onednn tanh impl use tensor!\n");        
  oneapi_activation_forward_test(handle, src_tensor, dst_tensor, alpha, beta,
                               dnnl::algorithm::eltwise_tanh);
}
}  // namespace ops
}  // namespace xhcl

#endif  // __ONEAPI_ACTIVATION_FACTOR_IMPL_CPP__
