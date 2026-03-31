#ifndef __VUCA_GEMV_IMPL_CPP__
#define __VUCA_GEMV_IMPL_CPP__

#include "vuca_gemm_impl.hpp"

namespace xhcl {
namespace ops {

void gemm_vuca::impl(xhcl::handle &handle, xhcl::tensor &tensor_l,
                     xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
                     void *alpha, void *beta) {
  DEBUG("vuca gemm_impl use tensor!\n");
  printf("HQ gemm_vuca\n");
  auto data_type = tensor_l.t_desc->type;
  putenv((char*)"VNNL_MODEL_SYNC=1");
  uint32_t dev_id = 0;
  vaccrtInitDevice(dev_id);
  vaccrtSetDevice(dev_id);
  vnnl::engine dlc_eng(vnnl::engine::kind::sv100, dev_id);
  vnnl::stream dlc_stream(dlc_eng);

  auto l_dims = tensor_l.t_desc->dims;
  auto r_dims = tensor_r.t_desc->dims;
  auto o_dims = tensor_out.t_desc->dims;
  const int M = l_dims[2];
  const int K = l_dims[3];
  const int N = r_dims[3];

  auto l_tmp = static_cast<tensor_data *>(tensor_l.ts_data);
  auto r_tmp = static_cast<tensor_data *>(tensor_r.ts_data);
  auto o_tmp = static_cast<tensor_data *>(tensor_out.ts_data);

  auto l_data = static_cast<float *>(l_tmp->getTensorPtr(handle, VUCA_BACKEND));
  auto r_data = static_cast<float *>(r_tmp->getTensorPtr(handle, VUCA_BACKEND));
  auto o_data = static_cast<float *>(o_tmp->getTensorPtr(handle, VUCA_BACKEND));

  auto A_desc = vnnl::memory::desc({(long)M, (long)K}, {(long)K, 1}, 0, vnnl::memory::data_type::f32, vnnl::memory::format_tag::YX);
  auto x_desc = vnnl::memory::desc({(long)K, (long)N}, {(long)N, 1}, 0, vnnl::memory::data_type::f32, vnnl::memory::format_tag::YX);
  auto y_desc = vnnl::memory::desc({(long)M, (long)N}, {(long)N, 1}, 0, vnnl::memory::data_type::f32, vnnl::memory::format_tag::YX);

  vnnl::memory A_mem(A_desc, dlc_eng, l_data);
  vnnl::memory x_mem(x_desc, dlc_eng, r_data);
  vnnl::memory y_mem(y_desc, dlc_eng, o_data);

  std::unordered_map<int, vnnl::memory> args = {
      {VNNL_ARG_SRC_0, A_mem},
      {VNNL_ARG_WEIGHTS, x_mem},
      {VNNL_ARG_DST, y_mem}
  };

  auto op = vnnl::matmul(&dlc_stream, args, A_desc, x_desc, y_desc);
  
  uint64_t workspace_size = op.getWorkspaceSize();
  void* buf_handle = nullptr;
  if (workspace_size > 0) {
    vaccrtMalloc(0, workspace_size, &buf_handle);
    auto buf_desc = vnnl::memory::desc({(long)workspace_size}, {1}, 0, vnnl::memory::data_type::s8, vnnl::memory::format_tag::YX);
    vnnl::memory buf_mem(buf_desc, dlc_eng, buf_handle);
    args.insert({VNNL_ARG_BUFFER_MEMORY, buf_mem});
  }

  op.execute(args);
  dlc_stream.wait();

  if (buf_handle != nullptr)
    vaccrtFree(buf_handle);

  // float default_alpha = 1.0f;
  // float default_beta = 0.0f;

  // float *input_alpha = static_cast<float *>(alpha);
  // float *input_beta = static_cast<float *>(beta);

  // const float *real_alpha = alpha == nullptr ? &default_alpha : input_alpha;
  // const float *real_beta = beta == nullptr ? &default_beta : input_beta;

  unsetenv("VNNL_MODEL_SYNC");
}

}  // namespace ops
}  // namespace xhcl

#endif  // __VUCA_NORMALIZATION_IMPL_CPP__
