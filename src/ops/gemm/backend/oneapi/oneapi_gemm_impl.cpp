#ifndef __ONEAPI_GEMM_IMPL_CPP__
#define __ONEAPI_GEMM_IMPL_CPP__

#include "oneapi_gemm_impl.hpp"

namespace xhcl {
namespace ops {

void gemm_oneapi::impl(xhcl::handle &handle, xhcl::tensor &tensor_l,
                     xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
                     void *alpha, void *beta) {
  DEBUG("oneapi gemm_impl use tensor!\n");
  if (alpha != nullptr || beta != nullptr)
    throw unimplemented("xhcl", "alpha and beta must be default", "not support non-zero!");
  auto data_type = tensor_l.t_desc->type;
  auto sycl_queue =
    static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  dnnl::engine eng = dnnl::sycl_interop::make_engine(sycl_queue->get_device(),
                                                  sycl_queue->get_context());
  dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, *sycl_queue);

  auto l_ts_data = static_cast<tensor_data *>(tensor_l.ts_data);
  auto r_ts_data = static_cast<tensor_data *>(tensor_r.ts_data);
  auto o_ts_data = static_cast<tensor_data *>(tensor_out.ts_data);

  auto l_dims = tensor_l.t_desc->dims;
  auto r_dims = tensor_r.t_desc->dims;
  auto o_dims = tensor_out.t_desc->dims;

  const int M = l_dims[2];
  const int K = l_dims[3];
  const int N = r_dims[3];

  auto oneapi_dtype = data_type == xhcl::type::FP16 ? 
                      dnnl::memory::data_type::f16 : 
                      dnnl::memory::data_type::f32;
  
  dnnl::memory::desc l_md({static_cast<int>(M), static_cast<long>(K)},
                          oneapi_dtype, dnnl::memory::format_tag::ab);
  dnnl::memory::desc r_md({static_cast<int>(K), static_cast<long>(N)},
                          oneapi_dtype, dnnl::memory::format_tag::ab);
  dnnl::memory::desc o_md({static_cast<int>(M), static_cast<long>(N)},
                          oneapi_dtype, dnnl::memory::format_tag::ab);
  
  if (data_type == xhcl::type::FP32) {
    auto l_buffer = sycl_buffer_reinterpret<float>(handle, l_ts_data);
    auto r_buffer = sycl_buffer_reinterpret<float>(handle, r_ts_data);
    auto o_buffer = sycl_buffer_reinterpret<float>(handle, o_ts_data);
    dnnl::memory l_mem = dnnl::sycl_interop::make_memory(l_md, eng, l_buffer);
    dnnl::memory r_mem = dnnl::sycl_interop::make_memory(r_md, eng, r_buffer);
    dnnl::memory o_mem = dnnl::sycl_interop::make_memory(o_md, eng, o_buffer);

      dnnl::matmul::primitive_desc matmul_pd(eng, l_md, r_md, o_md);
      dnnl::matmul matmul_prim(matmul_pd);

      matmul_prim.execute(strm,
                          {{DNNL_ARG_SRC, l_mem},
                          {DNNL_ARG_WEIGHTS, r_mem},
                          {DNNL_ARG_DST, o_mem}});
      strm.wait();
      
    
  } else if (data_type == xhcl::type::FP16) {
    auto l_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, l_ts_data);
    auto r_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, r_ts_data);
    auto o_buffer = sycl_buffer_reinterpret<::sycl::half>(handle, o_ts_data);
    dnnl::memory l_mem = dnnl::sycl_interop::make_memory(l_md, eng, l_buffer);
    dnnl::memory r_mem = dnnl::sycl_interop::make_memory(r_md, eng, r_buffer);
    dnnl::memory o_mem = dnnl::sycl_interop::make_memory(o_md, eng, o_buffer);
    
    dnnl::matmul::primitive_desc matmul_pd(eng, l_md, r_md, o_md);
    dnnl::matmul matmul_prim(matmul_pd);

    matmul_prim.execute(strm,
                        {{DNNL_ARG_SRC, l_mem},
                        {DNNL_ARG_WEIGHTS, r_mem},
                        {DNNL_ARG_DST, o_mem}});
    strm.wait();
      
  }
}
}  // namespace ops
}  // namespace xhcl

#endif  // __ONEAPI_GEMM_IMPL_CPP__
