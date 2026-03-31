#ifndef __SYCL_ELEMENTWISE_FP32_IMPL_CPP__
#define __SYCL_ELEMENTWISE_FP32_IMPL_CPP__

#include "sycl_elementwise_impl.hpp"

#define VEC_FLOAT 4
#define MAX_GROUP_SIZE 1024
#define MAX_GROUP_NUM 256
#define DATA_SIZE_LIMIT 13107200

namespace xhcl {
namespace ops {
namespace elementwise_base {

static void add_forward_fp32_less(::sycl::queue *sycl_queue,
                                  ::sycl::buffer<float> *input0_buffer,
                                  ::sycl::buffer<float> *input1_buffer,
                                  ::sycl::buffer<float> *output_buffer,
                                  size_t size, int remain_size,
                                  int max_thread_size, int per_group_loop,
                                  int thread_size, int group_size) {
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class add_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
            output_tmp[0] = input0_tmp[0] + input1_tmp[0];
            output_tmp[1] = input0_tmp[1] + input1_tmp[1];
            output_tmp[2] = input0_tmp[2] + input1_tmp[2];
            output_tmp[3] = input0_tmp[3] + input1_tmp[3];
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
              output_tmp[0] = input0_tmp[0] + input1_tmp[0];
              output_tmp[1] = input0_tmp[1] + input1_tmp[1];
              output_tmp[2] = input0_tmp[2] + input1_tmp[2];
              output_tmp[3] = input0_tmp[3] + input1_tmp[3];
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    input0_data[idx + j] + input1_data[idx + j];
              }
            }
          }
        });
  });
}

static void add_forward_fp32_more(::sycl::queue *sycl_queue,
                                  ::sycl::buffer<float> *input0_buffer,
                                  ::sycl::buffer<float> *input1_buffer,
                                  ::sycl::buffer<float> *output_buffer,
                                  size_t size) {
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class add_kernel_fp32>(size, [=](auto idx) {
      if (idx < size) {
        output_data[idx] = input0_data[idx] + input1_data[idx];
      }
    });
  });
}

void add_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *input1_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size) {
  if (size < DATA_SIZE_LIMIT) {
    int group_size = MAX_GROUP_SIZE;
    int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
    int remain_size = size % VEC_FLOAT;
    int align_thread_size = ALIGNUP(size_vec, group_size);
    int max_thread_size = MAX_GROUP_NUM * group_size;
    int thread_size = align_thread_size > max_thread_size ? max_thread_size
                                                          : align_thread_size;
    int per_group_loop =
        align_thread_size > max_thread_size
            ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
            : 1;
    add_forward_fp32_less(sycl_queue, input0_buffer, input1_buffer,
                          output_buffer, size, remain_size, max_thread_size,
                          per_group_loop, thread_size, group_size);
  } else {
    add_forward_fp32_more(sycl_queue, input0_buffer, input1_buffer,
                          output_buffer, size);
  }
}

void sub_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *input1_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class sub_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
            output_tmp[0] = input0_tmp[0] - input1_tmp[0];
            output_tmp[1] = input0_tmp[1] - input1_tmp[1];
            output_tmp[2] = input0_tmp[2] - input1_tmp[2];
            output_tmp[3] = input0_tmp[3] - input1_tmp[3];
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
              output_tmp[0] = input0_tmp[0] - input1_tmp[0];
              output_tmp[1] = input0_tmp[1] - input1_tmp[1];
              output_tmp[2] = input0_tmp[2] - input1_tmp[2];
              output_tmp[3] = input0_tmp[3] - input1_tmp[3];
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    input0_data[idx + j] - input1_data[idx + j];
              }
            }
          }
        });
  });
}

void mul_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *input1_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class mul_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
            output_tmp[0] = input0_tmp[0] * input1_tmp[0];
            output_tmp[1] = input0_tmp[1] * input1_tmp[1];
            output_tmp[2] = input0_tmp[2] * input1_tmp[2];
            output_tmp[3] = input0_tmp[3] * input1_tmp[3];
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
              output_tmp[0] = input0_tmp[0] * input1_tmp[0];
              output_tmp[1] = input0_tmp[1] * input1_tmp[1];
              output_tmp[2] = input0_tmp[2] * input1_tmp[2];
              output_tmp[3] = input0_tmp[3] * input1_tmp[3];
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    input0_data[idx + j] * input1_data[idx + j];
              }
            }
          }
        });
  });
}

void div_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *input1_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class div_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
            output_tmp[0] = input0_tmp[0] / input1_tmp[0];
            output_tmp[1] = input0_tmp[1] / input1_tmp[1];
            output_tmp[2] = input0_tmp[2] / input1_tmp[2];
            output_tmp[3] = input0_tmp[3] / input1_tmp[3];
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
              output_tmp[0] = input0_tmp[0] / input1_tmp[0];
              output_tmp[1] = input0_tmp[1] / input1_tmp[1];
              output_tmp[2] = input0_tmp[2] / input1_tmp[2];
              output_tmp[3] = input0_tmp[3] / input1_tmp[3];
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    input0_data[idx + j] / input1_data[idx + j];
              }
            }
          }
        });
  });
}

void pow_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *input1_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class pow_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
            output_tmp[0] = ::sycl::pow(input0_tmp[0], input1_tmp[0]);
            output_tmp[1] = ::sycl::pow(input0_tmp[1], input1_tmp[1]);
            output_tmp[2] = ::sycl::pow(input0_tmp[2], input1_tmp[2]);
            output_tmp[3] = ::sycl::pow(input0_tmp[3], input1_tmp[3]);
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
              output_tmp[0] = ::sycl::pow(input0_tmp[0], input1_tmp[0]);
              output_tmp[1] = ::sycl::pow(input0_tmp[1], input1_tmp[1]);
              output_tmp[2] = ::sycl::pow(input0_tmp[2], input1_tmp[2]);
              output_tmp[3] = ::sycl::pow(input0_tmp[3], input1_tmp[3]);
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    ::sycl::pow(input0_data[idx + j], input1_data[idx + j]);
              }
            }
          }
        });
  });
}

void maximum_forward_fp32(::sycl::queue *sycl_queue,
                          ::sycl::buffer<float> *input0_buffer,
                          ::sycl::buffer<float> *input1_buffer,
                          ::sycl::buffer<float> *output_buffer, float *alpha0,
                          float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class maximum_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
            output_tmp[0] =
                input0_tmp[0] > input1_tmp[0] ? input0_tmp[0] : input1_tmp[0];
            output_tmp[1] =
                input0_tmp[1] > input1_tmp[1] ? input0_tmp[1] : input1_tmp[1];
            output_tmp[2] =
                input0_tmp[2] > input1_tmp[2] ? input0_tmp[2] : input1_tmp[2];
            output_tmp[3] =
                input0_tmp[3] > input1_tmp[3] ? input0_tmp[3] : input1_tmp[3];
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
              output_tmp[0] =
                  input0_tmp[0] > input1_tmp[0] ? input0_tmp[0] : input1_tmp[0];
              output_tmp[1] =
                  input0_tmp[1] > input1_tmp[1] ? input0_tmp[1] : input1_tmp[1];
              output_tmp[2] =
                  input0_tmp[2] > input1_tmp[2] ? input0_tmp[2] : input1_tmp[2];
              output_tmp[3] =
                  input0_tmp[3] > input1_tmp[3] ? input0_tmp[3] : input1_tmp[3];
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    input0_data[idx + j] > input1_data[idx + j]
                        ? input0_data[idx + j]
                        : input1_data[idx + j];
              }
            }
          }
        });
  });
}

void minimum_forward_fp32(::sycl::queue *sycl_queue,
                          ::sycl::buffer<float> *input0_buffer,
                          ::sycl::buffer<float> *input1_buffer,
                          ::sycl::buffer<float> *output_buffer, float *alpha0,
                          float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class minimum_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
            output_tmp[0] =
                input0_tmp[0] < input1_tmp[0] ? input0_tmp[0] : input1_tmp[0];
            output_tmp[1] =
                input0_tmp[1] < input1_tmp[1] ? input0_tmp[1] : input1_tmp[1];
            output_tmp[2] =
                input0_tmp[2] < input1_tmp[2] ? input0_tmp[2] : input1_tmp[2];
            output_tmp[3] =
                input0_tmp[3] < input1_tmp[3] ? input0_tmp[3] : input1_tmp[3];
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
              output_tmp[0] =
                  input0_tmp[0] < input1_tmp[0] ? input0_tmp[0] : input1_tmp[0];
              output_tmp[1] =
                  input0_tmp[1] < input1_tmp[1] ? input0_tmp[1] : input1_tmp[1];
              output_tmp[2] =
                  input0_tmp[2] < input1_tmp[2] ? input0_tmp[2] : input1_tmp[2];
              output_tmp[3] =
                  input0_tmp[3] < input1_tmp[3] ? input0_tmp[3] : input1_tmp[3];
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    input0_data[idx + j] < input1_data[idx + j]
                        ? input0_data[idx + j]
                        : input1_data[idx + j];
              }
            }
          }
        });
  });
}

void eq_forward_fp32(::sycl::queue *sycl_queue,
                     ::sycl::buffer<float> *input0_buffer,
                     ::sycl::buffer<float> *input1_buffer,
                     ::sycl::buffer<bool> *output_buffer, float *alpha0,
                     float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class eq_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
            output_tmp[0] = input0_tmp[0] == input1_tmp[0] ? true : false;
            output_tmp[1] = input0_tmp[1] == input1_tmp[1] ? true : false;
            output_tmp[2] = input0_tmp[2] == input1_tmp[2] ? true : false;
            output_tmp[3] = input0_tmp[3] == input1_tmp[3] ? true : false;
            output_data[idx] = output_tmp[0];
            output_data[idx + 1] = output_tmp[1];
            output_data[idx + 2] = output_tmp[2];
            output_data[idx + 3] = output_tmp[3];
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
              output_tmp[0] = input0_tmp[0] == input1_tmp[0] ? true : false;
              output_tmp[1] = input0_tmp[1] == input1_tmp[1] ? true : false;
              output_tmp[2] = input0_tmp[2] == input1_tmp[2] ? true : false;
              output_tmp[3] = input0_tmp[3] == input1_tmp[3] ? true : false;
              output_data[idx] = output_tmp[0];
              output_data[idx + 1] = output_tmp[1];
              output_data[idx + 2] = output_tmp[2];
              output_data[idx + 3] = output_tmp[3];
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    input0_data[idx + j] == input1_data[idx + j] ? true : false;
              }
            }
          }
        });
  });
}

void gt_forward_fp32(::sycl::queue *sycl_queue,
                     ::sycl::buffer<float> *input0_buffer,
                     ::sycl::buffer<float> *input1_buffer,
                     ::sycl::buffer<bool> *output_buffer, float *alpha0,
                     float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class gt_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
            output_tmp[0] = input0_tmp[0] > input1_tmp[0] ? true : false;
            output_tmp[1] = input0_tmp[1] > input1_tmp[1] ? true : false;
            output_tmp[2] = input0_tmp[2] > input1_tmp[2] ? true : false;
            output_tmp[3] = input0_tmp[3] > input1_tmp[3] ? true : false;
            output_data[idx] = output_tmp[0];
            output_data[idx + 1] = output_tmp[1];
            output_data[idx + 2] = output_tmp[2];
            output_data[idx + 3] = output_tmp[3];
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
              output_tmp[0] = input0_tmp[0] > input1_tmp[0] ? true : false;
              output_tmp[1] = input0_tmp[1] > input1_tmp[1] ? true : false;
              output_tmp[2] = input0_tmp[2] > input1_tmp[2] ? true : false;
              output_tmp[3] = input0_tmp[3] > input1_tmp[3] ? true : false;
              output_data[idx] = output_tmp[0];
              output_data[idx + 1] = output_tmp[1];
              output_data[idx + 2] = output_tmp[2];
              output_data[idx + 3] = output_tmp[3];
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    input0_data[idx + j] > input1_data[idx + j] ? true : false;
              }
            }
          }
        });
  });
}

void lt_forward_fp32(::sycl::queue *sycl_queue,
                     ::sycl::buffer<float> *input0_buffer,
                     ::sycl::buffer<float> *input1_buffer,
                     ::sycl::buffer<bool> *output_buffer, float *alpha0,
                     float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class lt_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
            output_tmp[0] = input0_tmp[0] < input1_tmp[0] ? true : false;
            output_tmp[1] = input0_tmp[1] < input1_tmp[1] ? true : false;
            output_tmp[2] = input0_tmp[2] < input1_tmp[2] ? true : false;
            output_tmp[3] = input0_tmp[3] < input1_tmp[3] ? true : false;
            output_data[idx] = output_tmp[0];
            output_data[idx + 1] = output_tmp[1];
            output_data[idx + 2] = output_tmp[2];
            output_data[idx + 3] = output_tmp[3];
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
              output_tmp[0] = input0_tmp[0] < input1_tmp[0] ? true : false;
              output_tmp[1] = input0_tmp[1] < input1_tmp[1] ? true : false;
              output_tmp[2] = input0_tmp[2] < input1_tmp[2] ? true : false;
              output_tmp[3] = input0_tmp[3] < input1_tmp[3] ? true : false;
              output_data[idx] = output_tmp[0];
              output_data[idx + 1] = output_tmp[1];
              output_data[idx + 2] = output_tmp[2];
              output_data[idx + 3] = output_tmp[3];
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    input0_data[idx + j] < input1_data[idx + j] ? true : false;
              }
            }
          }
        });
  });
}

void ge_forward_fp32(::sycl::queue *sycl_queue,
                     ::sycl::buffer<float> *input0_buffer,
                     ::sycl::buffer<float> *input1_buffer,
                     ::sycl::buffer<bool> *output_buffer, float *alpha0,
                     float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto input1_data =
        input1_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class ge_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
            output_tmp[0] = input0_tmp[0] >= input1_tmp[0] ? true : false;
            output_tmp[1] = input0_tmp[1] >= input1_tmp[1] ? true : false;
            output_tmp[2] = input0_tmp[2] >= input1_tmp[2] ? true : false;
            output_tmp[3] = input0_tmp[3] >= input1_tmp[3] ? true : false;
            output_data[idx] = output_tmp[0];
            output_data[idx + 1] = output_tmp[1];
            output_data[idx + 2] = output_tmp[2];
            output_data[idx + 3] = output_tmp[3];
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              FETCH_FLOAT4(input1_tmp[0]) = FETCH_FLOAT4(input1_data[idx]);
              output_tmp[0] = input0_tmp[0] >= input1_tmp[0] ? true : false;
              output_tmp[1] = input0_tmp[1] >= input1_tmp[1] ? true : false;
              output_tmp[2] = input0_tmp[2] >= input1_tmp[2] ? true : false;
              output_tmp[3] = input0_tmp[3] >= input1_tmp[3] ? true : false;
              output_data[idx] = output_tmp[0];
              output_data[idx + 1] = output_tmp[1];
              output_data[idx + 2] = output_tmp[2];
              output_data[idx + 3] = output_tmp[3];
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    input0_data[idx + j] >= input1_data[idx + j] ? true : false;
              }
            }
          }
        });
  });
}

void neg_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class neg_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            output_tmp[0] = input0_tmp[0] * -1.0f;
            output_tmp[1] = input0_tmp[1] * -1.0f;
            output_tmp[2] = input0_tmp[2] * -1.0f;
            output_tmp[3] = input0_tmp[3] * -1.0f;
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              output_tmp[0] = input0_tmp[0] * -1.0f;
              output_tmp[1] = input0_tmp[1] * -1.0f;
              output_tmp[2] = input0_tmp[2] * -1.0f;
              output_tmp[3] = input0_tmp[3] * -1.0f;
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] = input0_data[idx + j] * -1.0f;
              }
            }
          }
        });
  });
}

void reciprocal_forward_fp32(::sycl::queue *sycl_queue,
                             ::sycl::buffer<float> *input0_buffer,
                             ::sycl::buffer<float> *output_buffer,
                             float *alpha0, float *alpha1, float *beta,
                             size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class reciprocal_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            output_tmp[0] = 1.0f / input0_tmp[0];
            output_tmp[1] = 1.0f / input0_tmp[1];
            output_tmp[2] = 1.0f / input0_tmp[2];
            output_tmp[3] = 1.0f / input0_tmp[3];
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              output_tmp[0] = 1.0f / input0_tmp[0];
              output_tmp[1] = 1.0f / input0_tmp[1];
              output_tmp[2] = 1.0f / input0_tmp[2];
              output_tmp[3] = 1.0f / input0_tmp[3];
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] = 1.0f / input0_data[idx + j];
              }
            }
          }
        });
  });
}

void max_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size) {
  float MIN_LIMIT = -1000000.0f;
  int group_size = MAX_GROUP_SIZE / 4;
  int group_num = MAX_GROUP_NUM;
  int thread_size = group_num * group_size;
  int loop_times = (size + thread_size - 1) / thread_size;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    cgh.parallel_for<class max_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */

          float input_max = MIN_LIMIT;
          // #pragma unroll
          for (int loop0 = 0; loop0 < loop_times; loop0++) {
            int col_off =
                loop0 * thread_size + group_id * group_size + local_id;
            if (col_off < size && input0_data[col_off] > input_max) {
              input_max = input0_data[col_off];
            }
          }
          local_mem[local_id] = input_max;
          item.barrier();

          if (local_id < 128) {
            local_mem[local_id] =
                local_mem[local_id + 128] > local_mem[local_id]
                    ? local_mem[local_id + 128]
                    : local_mem[local_id];
          }
          item.barrier();
          if (local_id < 64) {
            local_mem[local_id] = local_mem[local_id + 64] > local_mem[local_id]
                                      ? local_mem[local_id + 64]
                                      : local_mem[local_id];
          }
          item.barrier();
          if (local_id < 32) {
            local_mem[local_id] = local_mem[local_id + 32] > local_mem[local_id]
                                      ? local_mem[local_id + 32]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 16] > local_mem[local_id]
                                      ? local_mem[local_id + 16]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 8] > local_mem[local_id]
                                      ? local_mem[local_id + 8]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 4] > local_mem[local_id]
                                      ? local_mem[local_id + 4]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 2] > local_mem[local_id]
                                      ? local_mem[local_id + 2]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 1] > local_mem[local_id]
                                      ? local_mem[local_id + 1]
                                      : local_mem[local_id];
          }

          if (local_id == 0) {
            ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                               ::sycl::memory_scope::device,
                               ::sycl::access::address_space::global_space>
                atomicAdd(output_data[0]);
            atomicAdd.fetch_max(local_mem[0]);
          }
        });
  });
}

void min_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size) {
  float MAX_LIMIT = 1000000.0f;
  int group_size = MAX_GROUP_SIZE / 4;
  int group_num = MAX_GROUP_NUM;
  int thread_size = group_num * group_size;
  int loop_times = (size + thread_size - 1) / thread_size;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    cgh.parallel_for<class min_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */

          float input_min = MAX_LIMIT;
          // #pragma unroll
          for (int loop0 = 0; loop0 < loop_times; loop0++) {
            int col_off =
                loop0 * thread_size + group_id * group_size + local_id;
            if (col_off < size && input0_data[col_off] < input_min) {
              input_min = input0_data[col_off];
            }
          }
          local_mem[local_id] = input_min;
          item.barrier();

          if (local_id < 128) {
            local_mem[local_id] =
                local_mem[local_id + 128] < local_mem[local_id]
                    ? local_mem[local_id + 128]
                    : local_mem[local_id];
          }
          item.barrier();
          if (local_id < 64) {
            local_mem[local_id] = local_mem[local_id + 64] < local_mem[local_id]
                                      ? local_mem[local_id + 64]
                                      : local_mem[local_id];
          }
          item.barrier();
          if (local_id < 32) {
            local_mem[local_id] = local_mem[local_id + 32] < local_mem[local_id]
                                      ? local_mem[local_id + 32]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 16] < local_mem[local_id]
                                      ? local_mem[local_id + 16]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 8] < local_mem[local_id]
                                      ? local_mem[local_id + 8]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 4] < local_mem[local_id]
                                      ? local_mem[local_id + 4]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 2] < local_mem[local_id]
                                      ? local_mem[local_id + 2]
                                      : local_mem[local_id];
            local_mem[local_id] = local_mem[local_id + 1] < local_mem[local_id]
                                      ? local_mem[local_id + 1]
                                      : local_mem[local_id];
          }

          if (local_id == 0) {
            ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                               ::sycl::memory_scope::device,
                               ::sycl::access::address_space::global_space>
                atomicAdd(output_data[0]);
            atomicAdd.fetch_min(local_mem[0]);
          }
        });
  });
}

void divide_forward_fp32(::sycl::queue *sycl_queue,
                         ::sycl::buffer<float> *input0_buffer,
                         ::sycl::buffer<float> *output_buffer, float *alpha0,
                         float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class divide_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            FETCH_FLOAT4(output_tmp[0]) = FETCH_FLOAT4(output_data[idx]);
            output_tmp[0] = input0_tmp[0] / output_tmp[0];
            output_tmp[1] = input0_tmp[1] / output_tmp[1];
            output_tmp[2] = input0_tmp[2] / output_tmp[2];
            output_tmp[3] = input0_tmp[3] / output_tmp[3];
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float input1_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              FETCH_FLOAT4(output_tmp[0]) = FETCH_FLOAT4(output_data[idx]);
              output_tmp[0] = input0_tmp[0] / output_tmp[0];
              output_tmp[1] = input0_tmp[1] / output_tmp[1];
              output_tmp[2] = input0_tmp[2] / output_tmp[2];
              output_tmp[3] = input0_tmp[3] / output_tmp[3];
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    input0_data[idx + j] / output_data[idx + j];
              }
            }
          }
        });
  });
}

void atan_forward_fp32(::sycl::queue *sycl_queue,
                       ::sycl::buffer<float> *input0_buffer,
                       ::sycl::buffer<float> *output_buffer, float *alpha0,
                       float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class atan_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            output_tmp[0] = ::sycl::atan(input0_tmp[0]);
            output_tmp[1] = ::sycl::atan(input0_tmp[1]);
            output_tmp[2] = ::sycl::atan(input0_tmp[2]);
            output_tmp[3] = ::sycl::atan(input0_tmp[3]);
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              output_tmp[0] = ::sycl::atan(input0_tmp[0]);
              output_tmp[1] = ::sycl::atan(input0_tmp[1]);
              output_tmp[2] = ::sycl::atan(input0_tmp[2]);
              output_tmp[3] = ::sycl::atan(input0_tmp[3]);
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] = ::sycl::atan(input0_data[idx + j]);
              }
            }
          }
        });
  });
}

void exp_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size) {
  float exp_base = 2.718282f;
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class exp_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          float exp_base_ = exp_base;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            output_tmp[0] = ::sycl::pow(exp_base_, input0_tmp[0]);
            output_tmp[1] = ::sycl::pow(exp_base_, input0_tmp[1]);
            output_tmp[2] = ::sycl::pow(exp_base_, input0_tmp[2]);
            output_tmp[3] = ::sycl::pow(exp_base_, input0_tmp[3]);
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              output_tmp[0] = ::sycl::pow(exp_base_, input0_tmp[0]);
              output_tmp[1] = ::sycl::pow(exp_base_, input0_tmp[1]);
              output_tmp[2] = ::sycl::pow(exp_base_, input0_tmp[2]);
              output_tmp[3] = ::sycl::pow(exp_base_, input0_tmp[3]);
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    ::sycl::pow(exp_base_, input0_data[idx + j]);
              }
            }
          }
        });
  });
}

void log_forward_fp32(::sycl::queue *sycl_queue,
                      ::sycl::buffer<float> *input0_buffer,
                      ::sycl::buffer<float> *output_buffer, float *alpha0,
                      float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class log_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            output_tmp[0] = ::sycl::log(input0_tmp[0]);
            output_tmp[1] = ::sycl::log(input0_tmp[1]);
            output_tmp[2] = ::sycl::log(input0_tmp[2]);
            output_tmp[3] = ::sycl::log(input0_tmp[3]);
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              output_tmp[0] = ::sycl::log(input0_tmp[0]);
              output_tmp[1] = ::sycl::log(input0_tmp[1]);
              output_tmp[2] = ::sycl::log(input0_tmp[2]);
              output_tmp[3] = ::sycl::log(input0_tmp[3]);
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] = ::sycl::log(input0_data[idx + j]);
              }
            }
          }
        });
  });
}

void sqrt_forward_fp32(::sycl::queue *sycl_queue,
                       ::sycl::buffer<float> *input0_buffer,
                       ::sycl::buffer<float> *output_buffer, float *alpha0,
                       float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class sqrt_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            output_tmp[0] = ::sycl::sqrt(input0_tmp[0]);
            output_tmp[1] = ::sycl::sqrt(input0_tmp[1]);
            output_tmp[2] = ::sycl::sqrt(input0_tmp[2]);
            output_tmp[3] = ::sycl::sqrt(input0_tmp[3]);
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              output_tmp[0] = ::sycl::sqrt(input0_tmp[0]);
              output_tmp[1] = ::sycl::sqrt(input0_tmp[1]);
              output_tmp[2] = ::sycl::sqrt(input0_tmp[2]);
              output_tmp[3] = ::sycl::sqrt(input0_tmp[3]);
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] = ::sycl::sqrt(input0_data[idx + j]);
              }
            }
          }
        });
  });
}

void axpy_forward_fp32(::sycl::queue *sycl_queue,
                       ::sycl::buffer<float> *input0_buffer,
                       ::sycl::buffer<float> *output_buffer, float *alpha,
                       size_t size) {
  int group_size = MAX_GROUP_SIZE / 2;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  float alpha_f = (*alpha);
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    ::sycl::local_accessor<float> local_mem(
        (::sycl::range<1>(group_size * VEC_FLOAT)), cgh);
    cgh.parallel_for<class axpy_kernel_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          float alpha_ = alpha_f;
          float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
          float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
          int i = 0;
          // #pragma unroll
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            FETCH_FLOAT4(local_mem[local_id * VEC_FLOAT]) =
                FETCH_FLOAT4(output_data[idx]);
            output_tmp[0] =
                local_mem[local_id * VEC_FLOAT] + input0_tmp[0] * alpha_;
            output_tmp[1] =
                local_mem[local_id * VEC_FLOAT + 1] + input0_tmp[1] * alpha_;
            output_tmp[2] =
                local_mem[local_id * VEC_FLOAT + 2] + input0_tmp[2] * alpha_;
            output_tmp[3] =
                local_mem[local_id * VEC_FLOAT + 3] + input0_tmp[3] * alpha_;
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }

          int idx = (i * max_thread_size + group_id * group_size + local_id) *
                    VEC_FLOAT;
          if (idx < size - remain_size) {
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            FETCH_FLOAT4(local_mem[local_id * VEC_FLOAT]) =
                FETCH_FLOAT4(output_data[idx]);
            output_tmp[0] =
                local_mem[local_id * VEC_FLOAT] + input0_tmp[0] * alpha_;
            output_tmp[1] =
                local_mem[local_id * VEC_FLOAT + 1] + input0_tmp[1] * alpha_;
            output_tmp[2] =
                local_mem[local_id * VEC_FLOAT + 2] + input0_tmp[2] * alpha_;
            output_tmp[3] =
                local_mem[local_id * VEC_FLOAT + 3] + input0_tmp[3] * alpha_;
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          } else if (idx < size) {
            // #pragma unroll
            for (int j = 0; j < remain_size; j++) {
              output_data[idx + j] += (input0_data[idx + j]) * alpha_;
            }
          }
        });
  });
}

void cos_forward_fp32(::sycl::queue *sycl_queue,
                       ::sycl::buffer<float> *input0_buffer,
                       ::sycl::buffer<float> *output_buffer, float *alpha0,
                       float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class cos_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            output_tmp[0] = ::sycl::cos(input0_tmp[0]);
            output_tmp[1] = ::sycl::cos(input0_tmp[1]);
            output_tmp[2] = ::sycl::cos(input0_tmp[2]);
            output_tmp[3] = ::sycl::cos(input0_tmp[3]);
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
         }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
             output_tmp[0] = ::sycl::cos(input0_tmp[0]);
              output_tmp[1] = ::sycl::cos(input0_tmp[1]);
              output_tmp[2] = ::sycl::cos(input0_tmp[2]);
              output_tmp[3] = ::sycl::cos(input0_tmp[3]);
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] = ::sycl::cos(input0_data[idx + j]);
             }
            }
          }
        });
  });
}


void sin_forward_fp32(::sycl::queue *sycl_queue,
                       ::sycl::buffer<float> *input0_buffer,
                       ::sycl::buffer<float> *output_buffer, float *alpha0,
                       float *alpha1, float *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_FLOAT - 1) / VEC_FLOAT;
  int remain_size = size % VEC_FLOAT;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input0_buffer->template get_access<::sycl::access::mode::read_write>(
           cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class sin_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
            output_tmp[0] = ::sycl::sin(input0_tmp[0]);
            output_tmp[1] = ::sycl::sin(input0_tmp[1]);
            output_tmp[2] = ::sycl::sin(input0_tmp[2]);
            output_tmp[3] = ::sycl::sin(input0_tmp[3]);
            FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_FLOAT;
            if (idx < size - remain_size) {
              float input0_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              float output_tmp[VEC_FLOAT] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_FLOAT4(input0_tmp[0]) = FETCH_FLOAT4(input0_data[idx]);
              output_tmp[0] = ::sycl::sin(input0_tmp[0]);
              output_tmp[1] = ::sycl::sin(input0_tmp[1]);
              output_tmp[2] = ::sycl::sin(input0_tmp[2]);
              output_tmp[3] = ::sycl::sin(input0_tmp[3]);
              FETCH_FLOAT4(output_data[idx]) = FETCH_FLOAT4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] = ::sycl::sin(input0_data[idx + j]);
              }
            }
          }
        });
  });
}

}  // namespace elementwise_base
}  // namespace ops
}  // namespace xhcl
#endif  //  __SYCL_ELEMENTWISE_FP32_IMPL_CPP__
