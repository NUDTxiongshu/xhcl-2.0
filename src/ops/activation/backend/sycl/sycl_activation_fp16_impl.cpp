#ifndef __SYCL_ACTIVATION_FP16_IMPL_CPP__
#define __SYCL_ACTIVATION_FP16_IMPL_CPP__

#include "sycl_activation_impl.hpp"

namespace xhcl {
namespace ops {
namespace activation_base {

void relu_forward_fp16(::sycl::queue *sycl_queue,
                       ::sycl::buffer<::sycl::half> *input_buffer,
                       ::sycl::buffer<::sycl::half> *output_buffer, void *alpha,
                       void *beta, size_t size) {
  DEBUG("sycl relu fp16 impl use buffer!\n");
  int size_vec = (size + VEC_SIZE - 1) / VEC_SIZE;
  int remain_size = size % VEC_SIZE;
  int group_size = MAX_GROUP_SIZE;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class relu_kernel_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          ::sycl::half zero = static_cast<::sycl::half>(0.0f);
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_SIZE;
            ::sycl::half input_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
            ::sycl::half output_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_HALF4(input_tmp[0]) = FETCH_HALF4(input_data[idx]);
            output_tmp[0] = input_tmp[0] > zero ? input_tmp[0] : zero;
            output_tmp[1] = input_tmp[1] > zero ? input_tmp[1] : zero;
            output_tmp[2] = input_tmp[2] > zero ? input_tmp[2] : zero;
            output_tmp[3] = input_tmp[3] > zero ? input_tmp[3] : zero;
            FETCH_HALF4(output_data[idx]) = FETCH_HALF4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_SIZE;
            if (idx < size - remain_size) {
              ::sycl::half input_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
              ::sycl::half output_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_HALF4(input_tmp[0]) = FETCH_HALF4(input_data[idx]);
              output_tmp[0] = input_tmp[0] > zero ? input_tmp[0] : zero;
              output_tmp[1] = input_tmp[1] > zero ? input_tmp[1] : zero;
              output_tmp[2] = input_tmp[2] > zero ? input_tmp[2] : zero;
              output_tmp[3] = input_tmp[3] > zero ? input_tmp[3] : zero;
              FETCH_HALF4(output_data[idx]) = FETCH_HALF4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    input_data[idx + j] > zero ? input_data[idx + j] : zero;
              }
            }
          }
        });
  });
}

void gelu_forward_fp16(::sycl::queue *sycl_queue,
                       ::sycl::buffer<::sycl::half> *input_buffer,
                       ::sycl::buffer<::sycl::half> *output_buffer, void *alpha,
                       void *beta, size_t size) {
  DEBUG("sycl gelu fp16 impl use buffer!\n");
  int size_vec = (size + VEC_SIZE - 1) / VEC_SIZE;
  int remain_size = size % VEC_SIZE;
  int group_size = MAX_GROUP_SIZE;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class gelu_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_SIZE;
            ::sycl::half input_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
            ::sycl::half output_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_HALF4(input_tmp[0]) = FETCH_HALF4(input_data[idx]);
            output_tmp[0] =
                input_tmp[0] *
                (1.0f / (1.0f + ::sycl::exp(input_tmp[0] * (-1.702f))));
            output_tmp[1] =
                input_tmp[1] *
                (1.0f / (1.0f + ::sycl::exp(input_tmp[1] * (-1.702f))));
            output_tmp[2] =
                input_tmp[2] *
                (1.0f / (1.0f + ::sycl::exp(input_tmp[2] * (-1.702f))));
            output_tmp[3] =
                input_tmp[3] *
                (1.0f / (1.0f + ::sycl::exp(input_tmp[3] * (-1.702f))));
            FETCH_HALF4(output_data[idx]) = FETCH_HALF4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_SIZE;
            if (idx < size - remain_size) {
              ::sycl::half input_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
              ::sycl::half output_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_HALF4(input_tmp[0]) = FETCH_HALF4(input_data[idx]);
              output_tmp[0] =
                  input_tmp[0] *
                  (1.0f / (1.0f + ::sycl::exp(input_tmp[0] * (-1.702f))));
              output_tmp[1] =
                  input_tmp[1] *
                  (1.0f / (1.0f + ::sycl::exp(input_tmp[1] * (-1.702f))));
              output_tmp[2] =
                  input_tmp[2] *
                  (1.0f / (1.0f + ::sycl::exp(input_tmp[2] * (-1.702f))));
              output_tmp[3] =
                  input_tmp[3] *
                  (1.0f / (1.0f + ::sycl::exp(input_tmp[3] * (-1.702f))));
              FETCH_HALF4(output_data[idx]) = FETCH_HALF4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                ::sycl::half input_tmp = input_data[idx + j];
                output_data[idx + j] =
                    input_tmp *
                    (1.0f / (1.0f + ::sycl::exp(input_tmp * (-1.702f))));
              }
            }
          }
        });
  });
}

void sigmoid_forward_fp16(::sycl::queue *sycl_queue,
                          ::sycl::buffer<::sycl::half> *input_buffer,
                          ::sycl::buffer<::sycl::half> *output_buffer,
                          void *alpha, void *beta, size_t size) {
  DEBUG("sycl sigmoid fp16 impl use buffer!\n");
  int size_vec = (size + VEC_SIZE - 1) / VEC_SIZE;
  int remain_size = size % VEC_SIZE;
  int group_size = MAX_GROUP_SIZE;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class sigmoid_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_SIZE;
            ::sycl::half input_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
            ::sycl::half output_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_HALF4(input_tmp[0]) = FETCH_HALF4(input_data[idx]);
            output_tmp[0] =
                1.0f / (1.0f + ::sycl::exp(static_cast<float>(input_tmp[0]) *
                                           (-1.0f)));
            output_tmp[1] =
                1.0f / (1.0f + ::sycl::exp(static_cast<float>(input_tmp[1]) *
                                           (-1.0f)));
            output_tmp[2] =
                1.0f / (1.0f + ::sycl::exp(static_cast<float>(input_tmp[2]) *
                                           (-1.0f)));
            output_tmp[3] =
                1.0f / (1.0f + ::sycl::exp(static_cast<float>(input_tmp[3]) *
                                           (-1.0f)));
            FETCH_HALF4(output_data[idx]) = FETCH_HALF4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_SIZE;
            if (idx < size - remain_size) {
              ::sycl::half input_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
              ::sycl::half output_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_HALF4(input_tmp[0]) = FETCH_HALF4(input_data[idx]);
              output_tmp[0] =
                  1.0f / (1.0f + ::sycl::exp(static_cast<float>(input_tmp[0]) *
                                             (-1.0f)));
              output_tmp[1] =
                  1.0f / (1.0f + ::sycl::exp(static_cast<float>(input_tmp[1]) *
                                             (-1.0f)));
              output_tmp[2] =
                  1.0f / (1.0f + ::sycl::exp(static_cast<float>(input_tmp[2]) *
                                             (-1.0f)));
              output_tmp[3] =
                  1.0f / (1.0f + ::sycl::exp(static_cast<float>(input_tmp[3]) *
                                             (-1.0f)));
              FETCH_HALF4(output_data[idx]) = FETCH_HALF4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    1.0f / (1.0f + ::sycl::exp(
                                       static_cast<float>(input_data[idx + j]) *
                                       (-1.0f)));
              }
            }
          }
        });
  });
}

void silu_forward_fp16(::sycl::queue *sycl_queue,
                       ::sycl::buffer<::sycl::half> *input_buffer,
                       ::sycl::buffer<::sycl::half> *output_buffer, void *alpha,
                       void *beta, size_t size) {
  DEBUG("sycl silu fp16 impl use buffer!\n");
  int size_vec = (size + VEC_SIZE - 1) / VEC_SIZE;
  int remain_size = size % VEC_SIZE;
  int group_size = MAX_GROUP_SIZE;
  int align_thread_size = ALIGNUP(size_vec, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class silu_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_SIZE;
            ::sycl::half input_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
            ::sycl::half output_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_HALF4(input_tmp[0]) = FETCH_HALF4(input_data[idx]);
            output_tmp[0] =
                static_cast<float>(input_tmp[0]) /
                (1.0f +
                 ::sycl::exp(static_cast<float>(input_tmp[0]) * (-1.0f)));
            output_tmp[1] =
                static_cast<float>(input_tmp[1]) /
                (1.0f +
                 ::sycl::exp(static_cast<float>(input_tmp[1]) * (-1.0f)));
            output_tmp[2] =
                static_cast<float>(input_tmp[2]) /
                (1.0f +
                 ::sycl::exp(static_cast<float>(input_tmp[2]) * (-1.0f)));
            output_tmp[3] =
                static_cast<float>(input_tmp[3]) /
                (1.0f +
                 ::sycl::exp(static_cast<float>(input_tmp[3]) * (-1.0f)));
            FETCH_HALF4(output_data[idx]) = FETCH_HALF4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_SIZE;
            if (idx < size - remain_size) {
              ::sycl::half input_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
              ::sycl::half output_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_HALF4(input_tmp[0]) = FETCH_HALF4(input_data[idx]);
              output_tmp[0] =
                  static_cast<float>(input_tmp[0]) /
                  (1.0f +
                   ::sycl::exp(static_cast<float>(input_tmp[0]) * (-1.0f)));
              output_tmp[1] =
                  static_cast<float>(input_tmp[1]) /
                  (1.0f +
                   ::sycl::exp(static_cast<float>(input_tmp[1]) * (-1.0f)));
              output_tmp[2] =
                  static_cast<float>(input_tmp[2]) /
                  (1.0f +
                   ::sycl::exp(static_cast<float>(input_tmp[2]) * (-1.0f)));
              output_tmp[3] =
                  static_cast<float>(input_tmp[3]) /
                  (1.0f +
                   ::sycl::exp(static_cast<float>(input_tmp[3]) * (-1.0f)));
              FETCH_HALF4(output_data[idx]) = FETCH_HALF4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    static_cast<float>(input_data[idx + j]) /
                    (1.0f +
                     ::sycl::exp(static_cast<float>(input_data[idx + j]) *
                                 (-1.0f)));
              }
            }
          }
        });
  });
}

void tanh_forward_fp16(::sycl::queue *sycl_queue,
                       ::sycl::buffer<::sycl::half> *input_buffer,
                       ::sycl::buffer<::sycl::half> *output_buffer, void *alpha,
                       void *beta, size_t size) {
  DEBUG("sycl tanh fp16 impl use buffer!\n");
  int group_size = MAX_GROUP_SIZE;
  int align_thread_size = ALIGNUP(size, group_size);
  int max_thread_size = MAX_GROUP_NUM * group_size;
  int thread_size =
      align_thread_size > max_thread_size ? max_thread_size : align_thread_size;
  int per_group_loop =
      align_thread_size > max_thread_size
          ? ALIGNUP(align_thread_size, max_thread_size) / max_thread_size
          : 1;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class tanh_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          for (int i = 0; i < per_group_loop; i++) {
            int idx = i * max_thread_size + group_id * group_size + local_id;
            if (idx < size) {
              output_data[idx] = ::sycl::tanh(input_data[idx]);
            }
          }
        });
  });
}

}  // namespace activation_base
}  // namespace ops
}  // namespace xhcl
#endif
