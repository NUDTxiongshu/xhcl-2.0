#ifndef __ONEAPI_LINEAR_IMPL_CPP__
#define __ONEAPI_LINEAR_IMPL_CPP__

#include "oneapi_linear_impl.hpp"

namespace xhcl {
namespace ops {

void linear_oneapi::impl(xhcl::handle &handle, xhcl::tensor &input,
                       xhcl::tensor &output, xhcl::tensor &weight,
                       xhcl::tensor &bias, bool aten_linear_option) {
  DEBUG("oneapi linear_impl use tensor!\n");
  auto dtype = input.t_desc->type;
  auto sycl_queue =
    static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  dnnl::engine eng = dnnl::sycl_interop::make_engine(sycl_queue->get_device(),
                                                  sycl_queue->get_context());
  dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, *sycl_queue);

  auto l_ts_data = static_cast<tensor_data *>(input.ts_data);
  auto r_ts_data = static_cast<tensor_data *>(weight.ts_data);
  auto o_ts_data = static_cast<tensor_data *>(output.ts_data);
  auto bias_ts_data = static_cast<tensor_data *>(bias.ts_data);

  const size_t inputSize = input.t_desc->size;
  const size_t outputSize = output.t_desc->size;

  auto oneapi_dtype = dtype == xhcl::type::FP32 ? dnnl::memory::data_type::f32 : dnnl::memory::data_type::f16;

  dnnl::memory::desc l_md({static_cast<long>(1), static_cast<long>(inputSize)},
                          oneapi_dtype, dnnl::memory::format_tag::ab);
  dnnl::memory::desc r_md({static_cast<long>(inputSize), static_cast<long>(outputSize)},
                          oneapi_dtype, dnnl::memory::format_tag::ab);
  dnnl::memory::desc o_md({1, static_cast<int>(outputSize)},
                          oneapi_dtype, dnnl::memory::format_tag::ab);
  
  if (dtype == xhcl::type::FP32) {
    auto l_buffer = sycl_buffer_reinterpret<float>(handle, l_ts_data);
    auto r_buffer = sycl_buffer_reinterpret<float>(handle, r_ts_data);
    auto o_buffer = sycl_buffer_reinterpret<float>(handle, o_ts_data);
    auto bias_buffer = sycl_buffer_reinterpret<float>(handle, bias_ts_data);

    dnnl::memory l_mem = dnnl::sycl_interop::make_memory(l_md, eng, l_buffer);
    dnnl::memory r_mem = dnnl::sycl_interop::make_memory(r_md, eng, r_buffer);
    dnnl::memory o_mem = dnnl::sycl_interop::make_memory(o_md, eng, o_buffer);
    dnnl::memory bias_mem = dnnl::sycl_interop::make_memory(o_md, eng, bias_buffer);

    dnnl::matmul::primitive_desc matmul_pd(eng, l_md, r_md, o_md);
    dnnl::matmul matmul_prim(matmul_pd);

    matmul_prim.execute(strm,
                        {{DNNL_ARG_SRC, l_mem},
                        {DNNL_ARG_WEIGHTS, r_mem},
                        {DNNL_ARG_DST, o_mem}});
    strm.wait();

    dnnl::binary::primitive_desc bias_add_pd(
          eng, dnnl::algorithm::binary_add, o_md, o_md, o_md);
    dnnl::binary bias_add_prim(bias_add_pd);

    bias_add_prim.execute(strm, {
        {DNNL_ARG_SRC_0, o_mem},
        {DNNL_ARG_SRC_1, bias_mem},
        {DNNL_ARG_DST, o_mem}
    });

    strm.wait();
  } else if (dtype == xhcl::type::FP16) {
    auto l_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, l_ts_data);
    auto r_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, r_ts_data);
    auto o_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, o_ts_data);
    auto bias_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, bias_ts_data);

    dnnl::memory l_mem = dnnl::sycl_interop::make_memory(l_md, eng, l_buffer);
    dnnl::memory r_mem = dnnl::sycl_interop::make_memory(r_md, eng, r_buffer);
    dnnl::memory o_mem = dnnl::sycl_interop::make_memory(o_md, eng, o_buffer);
    dnnl::memory bias_mem = dnnl::sycl_interop::make_memory(o_md, eng, bias_buffer);

    dnnl::matmul::primitive_desc matmul_pd(eng, l_md, r_md, o_md);
    dnnl::matmul matmul_prim(matmul_pd);

    matmul_prim.execute(strm,
                        {{DNNL_ARG_SRC, l_mem},
                        {DNNL_ARG_WEIGHTS, r_mem},
                        {DNNL_ARG_DST, o_mem}});
    strm.wait();

    dnnl::binary::primitive_desc bias_add_pd(
          eng, dnnl::algorithm::binary_add, o_md, o_md, o_md);
    dnnl::binary bias_add_prim(bias_add_pd);

    bias_add_prim.execute(strm, {
        {DNNL_ARG_SRC_0, o_mem},
        {DNNL_ARG_SRC_1, bias_mem},
        {DNNL_ARG_DST, o_mem}
    });

    strm.wait();
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __ONEAPI_NORMALIZATION_IMPL_CPP__
