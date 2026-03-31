#ifndef __ONEAPI_SWIGLU_IMPL_CPP__
#define __ONEAPI_SWIGLU_IMPL_CPP__

#include "oneapi_swiglu_impl.hpp"

namespace xhcl {
namespace ops {

//---------------------- oneapi_buffer-------------------------------
void xhcl::ops::swiglu_oneapi::impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
                                    xhcl::tensor &weight_tensor, xhcl::tensor &bias_tensor,
                                    xhcl::tensor &output_tensor, float beta1) {
  DEBUG("ENTER\n");
  DEBUG("oneapi swiglu use tensor!\n");
  auto data_type = input_tensor.t_desc->type;

  auto sycl_queue =
    static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  dnnl::engine eng = dnnl::sycl_interop::make_engine(sycl_queue->get_device(),
                                                  sycl_queue->get_context());
  dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, *sycl_queue);

  auto i_dims = input_tensor.t_desc->dims;
  auto weight_dims = weight_tensor.t_desc->dims;
  const int M = i_dims[2];
  const int K = i_dims[3];
  const int N = weight_dims[3] / 2;
  auto i_tmp = static_cast<tensor_data *>(input_tensor.ts_data);
  auto o_tmp = static_cast<tensor_data *>(output_tensor.ts_data);
  auto weight_tmp = static_cast<tensor_data *>(weight_tensor.ts_data);
  auto bias_tmp = static_cast<tensor_data *>(bias_tensor.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto oneapi_dtype = dnnl::memory::data_type::f32;
    auto i_data = sycl_buffer_reinterpret<float>(handle, i_tmp);
    auto weight_data = sycl_buffer_reinterpret<float>(handle, weight_tmp);
    auto o_data = sycl_buffer_reinterpret<float>(handle, o_tmp);
    auto bias_data = sycl_buffer_reinterpret<float>(handle, bias_tmp);

    dnnl::memory::desc l_md({static_cast<int>(M), static_cast<long>(K)},
                            oneapi_dtype, dnnl::memory::format_tag::ab);
    dnnl::memory::desc r_md({static_cast<int>(K), static_cast<long>(2*N)},
                            oneapi_dtype, dnnl::memory::format_tag::ab);
    dnnl::memory::desc o_md({static_cast<int>(M), static_cast<long>(2*N)},
                            oneapi_dtype, dnnl::memory::format_tag::ab);
    
    ::sycl::buffer<float> tmp_device(::sycl::range<1>(M*N*2));

    dnnl::memory l_mem = dnnl::sycl_interop::make_memory(l_md, eng, i_data);
    dnnl::memory r_mem = dnnl::sycl_interop::make_memory(r_md, eng, weight_data);
    dnnl::memory o_mem = dnnl::sycl_interop::make_memory(o_md, eng, tmp_device);

    dnnl::matmul::primitive_desc matmul_pd(eng, l_md, r_md, o_md);
    dnnl::matmul matmul_prim(matmul_pd);

    matmul_prim.execute(strm,
                        {{DNNL_ARG_SRC, l_mem},
                        {DNNL_ARG_WEIGHTS, r_mem},
                        {DNNL_ARG_DST, o_mem}});
    strm.wait();

    sycl_queue->submit([&](::sycl::handler &cgh) {
      auto data_device =
          tmp_device.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto bias =
          bias_data.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto output =
          o_data.template get_access<::sycl::access::mode::read_write>(
              cgh);

      cgh.parallel_for<class oneapi_swiglu_fp32>(sycl::range<2>(M, N), [=](sycl::id<2> idx) {
          int i = idx[0], j = idx[1];
          float gate = data_device[i * 2 * N + j], up = data_device[i * 2 * N + j + N];
          gate += bias[j];
          up += bias[N + j];
          float silu = gate / (1.0f + ::sycl::exp(-gate));
          output[i * N + j] = silu * up;
      });
    });
  } else if (data_type == xhcl::type::FP16) {
    auto oneapi_dtype = dnnl::memory::data_type::f16;
    auto i_data = sycl_buffer_reinterpret<::sycl::half>(handle, i_tmp);
    auto weight_data = sycl_buffer_reinterpret<::sycl::half>(handle, weight_tmp);
    auto o_data = sycl_buffer_reinterpret<::sycl::half>(handle, o_tmp);
    auto bias_data = sycl_buffer_reinterpret<::sycl::half>(handle, bias_tmp);

    dnnl::memory::desc l_md({static_cast<int>(M), static_cast<long>(K)},
                            oneapi_dtype, dnnl::memory::format_tag::ab);
    dnnl::memory::desc r_md({static_cast<int>(K), static_cast<long>(2*N)},
                            oneapi_dtype, dnnl::memory::format_tag::ab);
    dnnl::memory::desc o_md({static_cast<int>(M), static_cast<long>(2*N)},
                            oneapi_dtype, dnnl::memory::format_tag::ab);
    
    ::sycl::buffer<::sycl::half> tmp_device(::sycl::range<1>(M*N*2));

    dnnl::memory l_mem = dnnl::sycl_interop::make_memory(l_md, eng, i_data);
    dnnl::memory r_mem = dnnl::sycl_interop::make_memory(r_md, eng, weight_data);
    dnnl::memory o_mem = dnnl::sycl_interop::make_memory(o_md, eng, tmp_device);

    dnnl::matmul::primitive_desc matmul_pd(eng, l_md, r_md, o_md);
    dnnl::matmul matmul_prim(matmul_pd);

    matmul_prim.execute(strm,
                        {{DNNL_ARG_SRC, l_mem},
                        {DNNL_ARG_WEIGHTS, r_mem},
                        {DNNL_ARG_DST, o_mem}});
    strm.wait();

    sycl_queue->submit([&](::sycl::handler &cgh) {
      auto data_device =
          tmp_device.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto bias =
          bias_data.template get_access<::sycl::access::mode::read_write>(
              cgh);
      auto output =
          o_data.template get_access<::sycl::access::mode::read_write>(
              cgh);

      cgh.parallel_for<class oneapi_swiglu_fp16>(sycl::range<2>(M, N), [=](sycl::id<2> idx) {
          int i = idx[0], j = idx[1];
          float gate = static_cast<float>(data_device[i * 2 * N + j]), up = static_cast<float>(data_device[i * 2 * N + j + N]);
          gate += static_cast<float>(bias[j]);
          up += static_cast<float>(bias[N + j]);
          float silu = gate / (1.0f + ::sycl::exp(-gate));
          output[i * N + j] = static_cast<::sycl::half>(silu * up);
      });
    });
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __ONEAPI_SWIGLU_IMPL_CPP__