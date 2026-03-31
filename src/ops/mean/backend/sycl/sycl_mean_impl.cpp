#ifndef __SYCL_MEAN_IMPL_CPP__
#define __SYCL_MEAN_IMPL_CPP__

#include "sycl_mean_impl.hpp"

namespace xhcl {
namespace ops {

//---------------------- sycl_mean_tensor-------------------------------
void mean_alldims_row_sycl::impl(xhcl::handle &handle, xhcl::tensor &input,
                                 xhcl::tensor &output, int dimension,
                                 void *op_params) {
  DEBUG("ENTER\n");

  int64_t row_dims_size = (input.t_desc->dims)[1];
  int64_t col_dims_size = (input.t_desc->dims)[2];
  const size_t group_size = MEAN_GROUP_SIZE;
  const size_t thread_size = row_dims_size * MEAN_GROUP_SIZE;
  const size_t group_max = row_dims_size;
  const size_t group_element_size = group_size * VEC_SIZE;
  const size_t col_loop_times =
      (col_dims_size + group_element_size - 1) / group_element_size;
  int no_align_size = col_dims_size % VEC_SIZE;

  struct mean_params mean_params;
  mean_params.row_dims_size = row_dims_size;
  mean_params.col_dims_size = col_dims_size;
  mean_params.group_size = group_size;
  mean_params.thread_size = thread_size;
  mean_params.loop_times = col_loop_times;
  mean_params.no_align_size = no_align_size;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  auto data_type = input.t_desc->type;

  auto input_tensor = static_cast<xhcl::tensor_data *>(input.ts_data);
  auto output_tensor = static_cast<xhcl::tensor_data *>(output.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_tensor);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_tensor);
    mean_base::mean_alldims_row_fp32(sycl_queue, &input_buffer, &output_buffer,
                                     mean_params);
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_tensor);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_tensor);
    mean_base::mean_alldims_row_fp16(sycl_queue, &input_buffer, &output_buffer,
                                     mean_params);
  }
}

void mean_alldims_col_sycl::impl(xhcl::handle &handle, xhcl::tensor &input,
                                 xhcl::tensor &output, int dimension,
                                 void *op_params) {
  DEBUG("ENTER\n");

  int64_t row_dims_size = (input.t_desc->dims)[1];
  int64_t col_dims_size = (input.t_desc->dims)[2];
  const size_t group_size = MEAN_GROUP_SIZE;
  const size_t thread_size = col_dims_size * MEAN_GROUP_SIZE;
  const size_t group_max = MAX_THREAD / MEAN_GROUP_SIZE;
  const size_t row_loop_times = (row_dims_size + group_size - 1) / group_size;

  struct mean_params mean_params;
  mean_params.row_dims_size = row_dims_size;
  mean_params.col_dims_size = col_dims_size;
  mean_params.group_size = group_size;
  mean_params.thread_size = thread_size;
  mean_params.loop_times = row_loop_times;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  auto data_type = input.t_desc->type;

  auto input_tensor = static_cast<xhcl::tensor_data *>(input.ts_data);
  auto output_tensor = static_cast<xhcl::tensor_data *>(output.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_tensor);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_tensor);
    mean_base::mean_alldims_col_fp32(sycl_queue, &input_buffer, &output_buffer,
                                     mean_params);
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_tensor);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_tensor);
    mean_base::mean_alldims_col_fp16(sycl_queue, &input_buffer, &output_buffer,
                                     mean_params);
  }
}

void mean_singledim_row_sycl::impl(xhcl::handle &handle, xhcl::tensor &input,
                                   xhcl::tensor &output, int dimension,
                                   void *op_params) {
  DEBUG("ENTER\n");

  int64_t row_dims_size = (input.t_desc->dims)[1];
  int64_t col_dims_size = (input.t_desc->dims)[2];
  const size_t group_size = MEAN_GROUP_SIZE;
  const size_t thread_size = MAX_THREAD;
  const size_t block_size = MAX_THREAD / MEAN_GROUP_SIZE;
  size_t per_thread_size = (col_dims_size + thread_size - 1) / thread_size;
  bool is_odd = col_dims_size % 2 != 0;
  int64_t for_start = dimension * col_dims_size;

  struct mean_params mean_params;
  mean_params.row_dims_size = row_dims_size;
  mean_params.col_dims_size = col_dims_size;
  mean_params.group_size = group_size;
  mean_params.thread_size = thread_size;
  mean_params.is_odd = is_odd;
  mean_params.start_index = for_start;
  mean_params.per_thread_size = per_thread_size;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  auto data_type = input.t_desc->type;

  auto input_tensor = static_cast<xhcl::tensor_data *>(input.ts_data);
  auto output_tensor = static_cast<xhcl::tensor_data *>(output.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_tensor);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_tensor);
    mean_base::mean_singledim_row_fp32(sycl_queue, &input_buffer,
                                       &output_buffer, mean_params);
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_tensor);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_tensor);
    mean_base::mean_singledim_row_fp16(sycl_queue, &input_buffer,
                                       &output_buffer, mean_params);
  }
}

void mean_singledim_col_sycl::impl(xhcl::handle &handle, xhcl::tensor &input,
                                   xhcl::tensor &output, int dimension,
                                   void *op_params) {
  DEBUG("ENTER\n");

  int64_t row_dims_size = (input.t_desc->dims)[1];
  int64_t col_dims_size = (input.t_desc->dims)[2];
  const size_t group_size = MEAN_GROUP_SIZE;
  const size_t thread_size = MAX_THREAD;
  const size_t block_size = MAX_THREAD / MEAN_GROUP_SIZE;
  size_t per_thread_size = (row_dims_size + thread_size - 1) / thread_size;
  bool is_odd = row_dims_size % 2 != 0;
  int64_t for_start = dimension;

  struct mean_params mean_params;
  mean_params.row_dims_size = row_dims_size;
  mean_params.col_dims_size = col_dims_size;
  mean_params.group_size = group_size;
  mean_params.thread_size = thread_size;
  mean_params.is_odd = is_odd;
  mean_params.start_index = for_start;
  mean_params.per_thread_size = per_thread_size;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  auto data_type = input.t_desc->type;

  auto input_tensor = static_cast<xhcl::tensor_data *>(input.ts_data);
  auto output_tensor = static_cast<xhcl::tensor_data *>(output.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_tensor);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_tensor);
    mean_base::mean_singledim_col_fp32(sycl_queue, &input_buffer,
                                       &output_buffer, mean_params);
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_tensor);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_tensor);
    mean_base::mean_singledim_col_fp16(sycl_queue, &input_buffer,
                                       &output_buffer, mean_params);
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_MEAN_IMPL_CPP__
