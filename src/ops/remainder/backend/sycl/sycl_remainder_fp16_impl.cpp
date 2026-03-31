#ifndef __SYCL_REMAINDER_FP32_IMPL_CPP__
#define __SYCL_REMAINDER_FP32_IMPL_CPP__

#include "sycl_remainder_impl.hpp"

#define VEC_HALF 4
#define VEC_HALF 4
#define VEC_INT 4

namespace xhcl {
namespace ops {
namespace remainder_base {

static void remainder_forward_fp16_fp16_less(
    ::sycl::queue *sycl_queue, ::sycl::buffer<::sycl::half> *input0_buffer,
    ::sycl::buffer<::sycl::half> *input1_buffer,
    ::sycl::buffer<::sycl::half> *output_buffer, size_t *dim_tag,
    size_t group_size, size_t thread_size, xhcl::dim *input0_shape,
    xhcl::dim *input1_shape, size_t input0_size) {
  int input0_ts_dim1 = input0_shape[1];
  int input0_ts_dim2 = input0_shape[2];
  int input0_ts_chw = input0_shape[1] * input0_shape[2] * input0_shape[3];
  int input0_ts_hw = input0_shape[2] * input0_shape[3];
  int input0_ts_w = input0_shape[3];
  int input1_ts_chw = input1_shape[1] * input1_shape[2] * input1_shape[3];
  int input1_ts_hw = input1_shape[2] * input1_shape[3];
  int input1_ts_w = input1_shape[3];
  size_t dim0_tag = dim_tag[0];
  size_t dim1_tag = dim_tag[1];
  size_t dim2_tag = dim_tag[2];
  size_t dim3_tag = dim_tag[3];
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class remainder0_fp16_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
          int idx0 = group_id * group_size + local_id;
          int dim0_idx = idx0 / input0_ts_chw;
          int dim1_idx = (idx0 / input0_ts_hw) % input0_ts_dim1;
          int dim2_idx = (idx0 / input0_ts_w) % input0_ts_dim2;
          int dim3_idx = idx0 % input0_ts_w;
          int idx1 = dim0_tag * dim0_idx * input1_ts_chw +
                     dim1_tag * dim1_idx * input1_ts_hw +
                     dim2_tag * dim2_idx * input1_ts_w + dim3_tag * dim3_idx;

          if (idx0 < input0_size) {
            output_data[idx0] =
                static_cast<float>(input0_data[idx0]) -
                static_cast<float>(input1_data[idx1]) *
                    ::sycl::floor(static_cast<float>(input0_data[idx0]) /
                               static_cast<float>(input1_data[idx1]));
          }
        });
  });
}

static void remainder_forward_fp16_fp16_large(
    ::sycl::queue *sycl_queue, ::sycl::buffer<::sycl::half> *input0_buffer,
    ::sycl::buffer<::sycl::half> *input1_buffer,
    ::sycl::buffer<::sycl::half> *output_buffer, size_t *dim_tag,
    size_t group_size, size_t thread_size, xhcl::dim *input0_shape,
    xhcl::dim *input1_shape, size_t input0_size, size_t remain_size) {
  int input0_ts_dim1 = input0_shape[1];
  int input0_ts_dim2 = input0_shape[2];
  int input0_ts_chw = input0_shape[1] * input0_shape[2] * input0_shape[3];
  int input0_ts_hw = input0_shape[2] * input0_shape[3];
  int input0_ts_w = input0_shape[3];
  int input1_ts_chw = input1_shape[1] * input1_shape[2] * input1_shape[3];
  int input1_ts_hw = input1_shape[2] * input1_shape[3];
  int input1_ts_w = input1_shape[3];
  size_t dim0_tag = dim_tag[0];
  size_t dim1_tag = dim_tag[1];
  size_t dim2_tag = dim_tag[2];
  size_t dim3_tag = dim_tag[3];
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class remainder1_fp16_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
          int idx0 = (group_id * group_size + local_id) * VEC_HALF;
          int dim0_idx[VEC_HALF] = {0};
          int dim1_idx[VEC_HALF] = {0};
          int dim2_idx[VEC_HALF] = {0};
          int dim3_idx[VEC_HALF] = {0};
          int idx1[VEC_HALF] = {0};
          for (int i = 0; i < VEC_HALF; i++) {
            dim0_idx[i] = (idx0 + i) / input0_ts_chw;
            dim1_idx[i] = ((idx0 + i) / input0_ts_hw) % input0_ts_dim1;
            dim2_idx[i] = ((idx0 + i) / input0_ts_w) % input0_ts_dim2;
            dim3_idx[i] = (idx0 + i) % input0_ts_w;
            idx1[i] = dim0_tag * dim0_idx[i] * input1_ts_chw +
                      dim1_tag * dim1_idx[i] * input1_ts_hw +
                      dim2_tag * dim2_idx[i] * input1_ts_w +
                      dim3_tag * dim3_idx[i];
          }
          ::sycl::half input0_tmp[VEC_HALF] = {0.0f};
          ::sycl::half output_tmp[VEC_HALF] = {0.0f};

          if (idx0 < input0_size - remain_size) {
            FETCH_HALF4(input0_tmp[0]) = FETCH_HALF4(input0_data[idx0]);

            output_tmp[0] =
                static_cast<float>(input0_tmp[0]) -
                static_cast<float>(input1_data[idx1[0]]) *
                    ::sycl::floor(static_cast<float>(input0_tmp[0]) /
                               static_cast<float>(input1_data[idx1[0]]));
            output_tmp[1] =
                static_cast<float>(input0_tmp[1]) -
                static_cast<float>(input1_data[idx1[1]]) *
                    ::sycl::floor(static_cast<float>(input0_tmp[1]) /
                               static_cast<float>(input1_data[idx1[1]]));
            output_tmp[2] =
                static_cast<float>(input0_tmp[2]) -
                static_cast<float>(input1_data[idx1[2]]) *
                    ::sycl::floor(static_cast<float>(input0_tmp[2]) /
                               static_cast<float>(input1_data[idx1[2]]));
            output_tmp[3] =
                static_cast<float>(input0_tmp[3]) -
                static_cast<float>(input1_data[idx1[3]]) *
                    ::sycl::floor(static_cast<float>(input0_tmp[3]) /
                               static_cast<float>(input1_data[idx1[3]]));

            FETCH_HALF4(output_data[idx0]) = FETCH_HALF4(output_tmp[0]);
          } else if (idx0 < input0_size) {
            for (int i = 0; i < remain_size; i++) {
              output_data[idx0 + i] =
                  static_cast<float>(input0_data[idx0 + i]) -
                  static_cast<float>(input1_data[idx1[i]]) *
                      ::sycl::floor(static_cast<float>(input0_data[idx0 + i]) /
                                 static_cast<float>(input1_data[idx1[i]]));
            }
          }
        });
  });
}

static void remainder_forward_fp16_int32_less(
    ::sycl::queue *sycl_queue, ::sycl::buffer<::sycl::half> *input0_buffer,
    ::sycl::buffer<int> *input1_buffer,
    ::sycl::buffer<::sycl::half> *output_buffer, size_t *dim_tag,
    size_t group_size, size_t thread_size, xhcl::dim *input0_shape,
    xhcl::dim *input1_shape, size_t input0_size) {
  int input0_ts_dim1 = input0_shape[1];
  int input0_ts_dim2 = input0_shape[2];
  int input0_ts_chw = input0_shape[1] * input0_shape[2] * input0_shape[3];
  int input0_ts_hw = input0_shape[2] * input0_shape[3];
  int input0_ts_w = input0_shape[3];
  int input1_ts_chw = input1_shape[1] * input1_shape[2] * input1_shape[3];
  int input1_ts_hw = input1_shape[2] * input1_shape[3];
  int input1_ts_w = input1_shape[3];
  size_t dim0_tag = dim_tag[0];
  size_t dim1_tag = dim_tag[1];
  size_t dim2_tag = dim_tag[2];
  size_t dim3_tag = dim_tag[3];
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class remainder0_fp16_int32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
          int idx0 = group_id * group_size + local_id;
          int dim0_idx = idx0 / input0_ts_chw;
          int dim1_idx = (idx0 / input0_ts_hw) % input0_ts_dim1;
          int dim2_idx = (idx0 / input0_ts_w) % input0_ts_dim2;
          int dim3_idx = idx0 % input0_ts_w;
          int idx1 = dim0_tag * dim0_idx * input1_ts_chw +
                     dim1_tag * dim1_idx * input1_ts_hw +
                     dim2_tag * dim2_idx * input1_ts_w + dim3_tag * dim3_idx;

          if (idx0 < input0_size) {
            float input0_data_f = static_cast<float>(input0_data[idx0]);
            float input1_data_f = static_cast<float>(input1_data[idx1]);
            output_data[idx0] =
                input0_data_f -
                input1_data_f * ::sycl::floor(input0_data_f / input1_data_f);
          }
        });
  });
}

static void remainder_forward_fp16_int32_large(
    ::sycl::queue *sycl_queue, ::sycl::buffer<::sycl::half> *input0_buffer,
    ::sycl::buffer<int> *input1_buffer,
    ::sycl::buffer<::sycl::half> *output_buffer, size_t *dim_tag,
    size_t group_size, size_t thread_size, xhcl::dim *input0_shape,
    xhcl::dim *input1_shape, size_t input0_size, size_t remain_size) {
  int input0_ts_dim1 = input0_shape[1];
  int input0_ts_dim2 = input0_shape[2];
  int input0_ts_chw = input0_shape[1] * input0_shape[2] * input0_shape[3];
  int input0_ts_hw = input0_shape[2] * input0_shape[3];
  int input0_ts_w = input0_shape[3];
  int input1_ts_chw = input1_shape[1] * input1_shape[2] * input1_shape[3];
  int input1_ts_hw = input1_shape[2] * input1_shape[3];
  int input1_ts_w = input1_shape[3];
  size_t dim0_tag = dim_tag[0];
  size_t dim1_tag = dim_tag[1];
  size_t dim2_tag = dim_tag[2];
  size_t dim3_tag = dim_tag[3];
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class remainder1_fp16_int32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
          int idx0 = (group_id * group_size + local_id) * VEC_HALF;
          int dim0_idx[VEC_HALF] = {0};
          int dim1_idx[VEC_HALF] = {0};
          int dim2_idx[VEC_HALF] = {0};
          int dim3_idx[VEC_HALF] = {0};
          int idx1[VEC_HALF] = {0};
          for (int i = 0; i < VEC_HALF; i++) {
            dim0_idx[i] = (idx0 + i) / input0_ts_chw;
            dim1_idx[i] = ((idx0 + i) / input0_ts_hw) % input0_ts_dim1;
            dim2_idx[i] = ((idx0 + i) / input0_ts_w) % input0_ts_dim2;
            dim3_idx[i] = (idx0 + i) % input0_ts_w;
            idx1[i] = dim0_tag * dim0_idx[i] * input1_ts_chw +
                      dim1_tag * dim1_idx[i] * input1_ts_hw +
                      dim2_tag * dim2_idx[i] * input1_ts_w +
                      dim3_tag * dim3_idx[i];
          }
          ::sycl::half input0_tmp[VEC_HALF] = {0.0f};
          ::sycl::half output_tmp[VEC_HALF] = {0.0f};

          if (idx0 < input0_size - remain_size) {
            FETCH_HALF4(input0_tmp[0]) = FETCH_HALF4(input0_data[idx0]);

            output_tmp[0] =
                static_cast<float>(input0_tmp[0]) -
                static_cast<float>(input1_data[idx1[0]]) *
                    ::sycl::floor(static_cast<float>(input0_tmp[0]) /
                                  static_cast<float>(input1_data[idx1[0]]));
            output_tmp[1] =
                static_cast<float>(input0_tmp[1]) -
                static_cast<float>(input1_data[idx1[1]]) *
                    ::sycl::floor(static_cast<float>(input0_tmp[1]) /
                                  static_cast<float>(input1_data[idx1[1]]));
            output_tmp[2] =
                static_cast<float>(input0_tmp[2]) -
                static_cast<float>(input1_data[idx1[2]]) *
                    ::sycl::floor(static_cast<float>(input0_tmp[2]) /
                                  static_cast<float>(input1_data[idx1[2]]));
            output_tmp[3] =
                static_cast<float>(input0_tmp[3]) -
                static_cast<float>(input1_data[idx1[3]]) *
                    ::sycl::floor(static_cast<float>(input0_tmp[3]) /
                                  static_cast<float>(input1_data[idx1[3]]));

            FETCH_HALF4(output_data[idx0]) = FETCH_HALF4(output_tmp[0]);
          } else if (idx0 < input0_size) {
            for (int i = 0; i < remain_size; i++) {
              output_data[idx0 + i] =
                  static_cast<float>(input0_data[idx0 + i]) -
                  static_cast<float>(input1_data[idx1[i]]) *
                      ::sycl::floor(static_cast<float>(input0_data[idx0 + i]) /
                                    static_cast<float>(input1_data[idx1[i]]));
            }
          }
        });
  });
}

static void remainder_forward_int32_fp16_less(
    ::sycl::queue *sycl_queue, ::sycl::buffer<int> *input0_buffer,
    ::sycl::buffer<::sycl::half> *input1_buffer,
    ::sycl::buffer<::sycl::half> *output_buffer, size_t *dim_tag,
    size_t group_size, size_t thread_size, xhcl::dim *input0_shape,
    xhcl::dim *input1_shape, size_t input0_size) {
  int input0_ts_dim1 = input0_shape[1];
  int input0_ts_dim2 = input0_shape[2];
  int input0_ts_chw = input0_shape[1] * input0_shape[2] * input0_shape[3];
  int input0_ts_hw = input0_shape[2] * input0_shape[3];
  int input0_ts_w = input0_shape[3];
  int input1_ts_chw = input1_shape[1] * input1_shape[2] * input1_shape[3];
  int input1_ts_hw = input1_shape[2] * input1_shape[3];
  int input1_ts_w = input1_shape[3];
  size_t dim0_tag = dim_tag[0];
  size_t dim1_tag = dim_tag[1];
  size_t dim2_tag = dim_tag[2];
  size_t dim3_tag = dim_tag[3];
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class remainder0_int32_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
          int idx0 = group_id * group_size + local_id;
          int dim0_idx = idx0 / input0_ts_chw;
          int dim1_idx = (idx0 / input0_ts_hw) % input0_ts_dim1;
          int dim2_idx = (idx0 / input0_ts_w) % input0_ts_dim2;
          int dim3_idx = idx0 % input0_ts_w;
          int idx1 = dim0_tag * dim0_idx * input1_ts_chw +
                     dim1_tag * dim1_idx * input1_ts_hw +
                     dim2_tag * dim2_idx * input1_ts_w + dim3_tag * dim3_idx;

          if (idx0 < input0_size) {
            float input0_data_f = static_cast<float>(input0_data[idx0]);
            float input1_data_f = static_cast<float>(input1_data[idx1]);
            output_data[idx0] =
                input0_data_f -
                input1_data_f * ::sycl::floor(input0_data_f / input1_data_f);
          }
        });
  });
}

static void remainder_forward_int32_fp16_large(
    ::sycl::queue *sycl_queue, ::sycl::buffer<int> *input0_buffer,
    ::sycl::buffer<::sycl::half> *input1_buffer,
    ::sycl::buffer<::sycl::half> *output_buffer, size_t *dim_tag,
    size_t group_size, size_t thread_size, xhcl::dim *input0_shape,
    xhcl::dim *input1_shape, size_t input0_size, size_t remain_size) {
  int input0_ts_dim1 = input0_shape[1];
  int input0_ts_dim2 = input0_shape[2];
  int input0_ts_chw = input0_shape[1] * input0_shape[2] * input0_shape[3];
  int input0_ts_hw = input0_shape[2] * input0_shape[3];
  int input0_ts_w = input0_shape[3];
  int input1_ts_chw = input1_shape[1] * input1_shape[2] * input1_shape[3];
  int input1_ts_hw = input1_shape[2] * input1_shape[3];
  int input1_ts_w = input1_shape[3];
  size_t dim0_tag = dim_tag[0];
  size_t dim1_tag = dim_tag[1];
  size_t dim2_tag = dim_tag[2];
  size_t dim3_tag = dim_tag[3];
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class remainder1_int32_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          const int local_id = item.get_local_id(0);  // local_thread
          const int group_id = item.get_group(0);     // group_id
          int idx0 = (group_id * group_size + local_id) * VEC_INT;
          int dim0_idx[VEC_INT] = {0};
          int dim1_idx[VEC_INT] = {0};
          int dim2_idx[VEC_INT] = {0};
          int dim3_idx[VEC_INT] = {0};
          int idx1[VEC_INT] = {0};
          for (int i = 0; i < VEC_INT; i++) {
            dim0_idx[i] = (idx0 + i) / input0_ts_chw;
            dim1_idx[i] = ((idx0 + i) / input0_ts_hw) % input0_ts_dim1;
            dim2_idx[i] = ((idx0 + i) / input0_ts_w) % input0_ts_dim2;
            dim3_idx[i] = (idx0 + i) % input0_ts_w;
            idx1[i] = dim0_tag * dim0_idx[i] * input1_ts_chw +
                      dim1_tag * dim1_idx[i] * input1_ts_hw +
                      dim2_tag * dim2_idx[i] * input1_ts_w +
                      dim3_tag * dim3_idx[i];
          }
          int input0_tmp[VEC_INT] = {0};
          int output_tmp[VEC_INT] = {0};

          if (idx0 < input0_size - remain_size) {
            FETCH_INT4(input0_tmp[0]) = FETCH_INT4(input0_data[idx0]);

            output_tmp[0] =
                static_cast<float>(input0_tmp[0]) -
                static_cast<float>(input1_data[idx1[0]]) *
                    ::sycl::floor(static_cast<float>(input0_tmp[0]) /
                                  static_cast<float>(input1_data[idx1[0]]));
            output_tmp[1] =
                static_cast<float>(input0_tmp[1]) -
                static_cast<float>(input1_data[idx1[1]]) *
                    ::sycl::floor(static_cast<float>(input0_tmp[1]) /
                                  static_cast<float>(input1_data[idx1[1]]));
            output_tmp[2] =
                static_cast<float>(input0_tmp[2]) -
                static_cast<float>(input1_data[idx1[2]]) *
                    ::sycl::floor(static_cast<float>(input0_tmp[2]) /
                                  static_cast<float>(input1_data[idx1[2]]));
            output_tmp[3] =
                static_cast<float>(input0_tmp[3]) -
                static_cast<float>(input1_data[idx1[3]]) *
                    ::sycl::floor(static_cast<float>(input0_tmp[3]) /
                                  static_cast<float>(input1_data[idx1[3]]));

            FETCH_INT4(output_data[idx0]) = FETCH_INT4(output_tmp[0]);
          } else if (idx0 < input0_size) {
            for (int i = 0; i < remain_size; i++) {
              output_data[idx0 + i] =
                  static_cast<float>(input0_data[idx0 + i]) -
                  static_cast<float>(input1_data[idx1[i]]) *
                      ::sycl::floor(static_cast<float>(input0_data[idx0 + i]) /
                                    static_cast<float>(input1_data[idx1[i]]));
            }
          }
        });
  });
}

void remainder_forward_fp16(::sycl::queue *sycl_queue,
                            ::sycl::buffer<::sycl::half> *input0_buffer,
                            ::sycl::buffer<::sycl::half> *input1_buffer,
                            ::sycl::buffer<::sycl::half> *output_buffer,
                            remainder_params remainder_params) {
  size_t input0_size = remainder_params.input0_size;
  size_t input1_size = remainder_params.input1_size;
  size_t dim_tag[4] = {remainder_params.dim0_tag, remainder_params.dim1_tag,
                       remainder_params.dim2_tag, remainder_params.dim3_tag};
  xhcl::dim *input0_shape = &(remainder_params.input0_ts_shape[0]);
  xhcl::dim *input1_shape = &(remainder_params.input1_ts_shape[0]);
  if (input0_size <= 102400) {
    size_t group_size = 1024;
    size_t thread_size =
        ((input0_size + group_size - 1) / group_size) * group_size;
    remainder_forward_fp16_fp16_less(
        sycl_queue, input0_buffer, input1_buffer, output_buffer, dim_tag,
        group_size, thread_size, input0_shape, input1_shape, input0_size);
  } else {
    size_t size_vec = (input0_size + VEC_HALF - 1) / VEC_HALF;
    size_t remain_size = input0_size % VEC_HALF;
    size_t group_size = 256;
    size_t thread_size =
        ((size_vec + group_size - 1) / group_size) * group_size;
    remainder_forward_fp16_fp16_large(sycl_queue, input0_buffer, input1_buffer,
                                      output_buffer, &(dim_tag[0]), group_size,
                                      thread_size, input0_shape, input1_shape,
                                      input0_size, remain_size);
  }
}

void remainder_forward_fp16(::sycl::queue *sycl_queue,
                            ::sycl::buffer<::sycl::half> *input0_buffer,
                            ::sycl::buffer<int> *input1_buffer,
                            ::sycl::buffer<::sycl::half> *output_buffer,
                            remainder_params remainder_params) {
  size_t input0_size = remainder_params.input0_size;
  size_t input1_size = remainder_params.input1_size;
  size_t dim_tag[4] = {remainder_params.dim0_tag, remainder_params.dim1_tag,
                       remainder_params.dim2_tag, remainder_params.dim3_tag};
  xhcl::dim *input0_shape = &(remainder_params.input0_ts_shape[0]);
  xhcl::dim *input1_shape = &(remainder_params.input1_ts_shape[0]);
  if (input0_size <= 102400) {
    size_t group_size = 1024;
    size_t thread_size =
        ((input0_size + group_size - 1) / group_size) * group_size;
    remainder_forward_fp16_int32_less(
        sycl_queue, input0_buffer, input1_buffer, output_buffer, dim_tag,
        group_size, thread_size, input0_shape, input1_shape, input0_size);
  } else {
    size_t size_vec = (input0_size + VEC_HALF - 1) / VEC_HALF;
    size_t remain_size = input0_size % VEC_HALF;
    size_t group_size = 256;
    size_t thread_size =
        ((size_vec + group_size - 1) / group_size) * group_size;
    remainder_forward_fp16_int32_large(sycl_queue, input0_buffer, input1_buffer,
                                       output_buffer, &(dim_tag[0]), group_size,
                                       thread_size, input0_shape, input1_shape,
                                       input0_size, remain_size);
  }
}

void remainder_forward_fp16(::sycl::queue *sycl_queue,
                            ::sycl::buffer<int> *input0_buffer,
                            ::sycl::buffer<::sycl::half> *input1_buffer,
                            ::sycl::buffer<::sycl::half> *output_buffer,
                            remainder_params remainder_params) {
  size_t input0_size = remainder_params.input0_size;
  size_t input1_size = remainder_params.input1_size;
  size_t dim_tag[4] = {remainder_params.dim0_tag, remainder_params.dim1_tag,
                       remainder_params.dim2_tag, remainder_params.dim3_tag};
  xhcl::dim *input0_shape = &(remainder_params.input0_ts_shape[0]);
  xhcl::dim *input1_shape = &(remainder_params.input1_ts_shape[0]);
  if (input0_size <= 102400) {
    size_t group_size = 1024;
    size_t thread_size =
        ((input0_size + group_size - 1) / group_size) * group_size;
    remainder_forward_int32_fp16_less(
        sycl_queue, input0_buffer, input1_buffer, output_buffer, dim_tag,
        group_size, thread_size, input0_shape, input1_shape, input0_size);
  } else {
    size_t size_vec = (input0_size + VEC_INT - 1) / VEC_INT;
    size_t remain_size = input0_size % VEC_INT;
    size_t group_size = 256;
    size_t thread_size =
        ((size_vec + group_size - 1) / group_size) * group_size;
    remainder_forward_int32_fp16_large(sycl_queue, input0_buffer, input1_buffer,
                                       output_buffer, &(dim_tag[0]), group_size,
                                       thread_size, input0_shape, input1_shape,
                                       input0_size, remain_size);
  }
}

}  // namespace remainder_base
}  // namespace ops
}  // namespace xhcl
#endif  //  __SYCL_REMAINDER_FP32_IMPL_CPP__
