#ifndef __SYCL_ELEMENTWISE_BF16_IMPL_CPP__
#define __SYCL_ELEMENTWISE_BF16_IMPL_CPP__

#include "sycl_elementwise_impl.hpp"

#define VEC_SIZE 4
#define MAX_GROUP_SIZE 1024
#define MAX_GROUP_NUM 256

namespace xhcl {
namespace ops {
namespace elementwise_base {

void mul_forward_bf16(::sycl::queue *sycl_queue,
                      ::sycl::buffer<xhcl::bfloat16> *input0_buffer,
                      ::sycl::buffer<xhcl::bfloat16> *input1_buffer,
                      ::sycl::buffer<xhcl::bfloat16> *output_buffer,
                      xhcl::bfloat16 *alpha0, xhcl::bfloat16 *alpha1,
                      xhcl::bfloat16 *beta, size_t size) {
  int group_size = MAX_GROUP_SIZE;
  int size_vec = (size + VEC_SIZE - 1) / VEC_SIZE;
  int remain_size = size % VEC_SIZE;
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
    cgh.parallel_for<class mul_bf16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int i = 0;
          for (; i < per_group_loop - 1; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_SIZE;
            xhcl::bfloat16 input0_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
            xhcl::bfloat16 input1_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
            xhcl::bfloat16 output_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
            FETCH_HALF4(input0_tmp[0]) = FETCH_HALF4(input0_data[idx]);
            FETCH_HALF4(input1_tmp[0]) = FETCH_HALF4(input1_data[idx]);
            output_tmp[0] = static_cast<float>(input0_tmp[0]) *
                            static_cast<float>(input1_tmp[0]);
            output_tmp[1] = static_cast<float>(input0_tmp[1]) *
                            static_cast<float>(input1_tmp[1]);
            output_tmp[2] = static_cast<float>(input0_tmp[2]) *
                            static_cast<float>(input1_tmp[2]);
            output_tmp[3] = static_cast<float>(input0_tmp[3]) *
                            static_cast<float>(input1_tmp[3]);
            FETCH_HALF4(output_data[idx]) = FETCH_HALF4(output_tmp[0]);
          }
          for (; i < per_group_loop; i++) {
            int idx = (i * max_thread_size + group_id * group_size + local_id) *
                      VEC_SIZE;
            if (idx < size - remain_size) {
              xhcl::bfloat16 input0_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
              xhcl::bfloat16 input1_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
              xhcl::bfloat16 output_tmp[VEC_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f};
              FETCH_HALF4(input0_tmp[0]) = FETCH_HALF4(input0_data[idx]);
              FETCH_HALF4(input1_tmp[0]) = FETCH_HALF4(input1_data[idx]);
              output_tmp[0] = static_cast<float>(input0_tmp[0]) *
                              static_cast<float>(input1_tmp[0]);
              output_tmp[1] = static_cast<float>(input0_tmp[1]) *
                              static_cast<float>(input1_tmp[1]);
              output_tmp[2] = static_cast<float>(input0_tmp[2]) *
                              static_cast<float>(input1_tmp[2]);
              output_tmp[3] = static_cast<float>(input0_tmp[3]) *
                              static_cast<float>(input1_tmp[3]);
              FETCH_HALF4(output_data[idx]) = FETCH_HALF4(output_tmp[0]);
            } else if (idx < size) {
              for (int j = 0; j < remain_size; j++) {
                output_data[idx + j] =
                    static_cast<float>(input0_data[idx + j]) *
                    static_cast<float>(input1_data[idx + j]);
              }
            }
          }
        });
  });
}

}  // namespace elementwise_base
}  // namespace ops
}  // namespace xhcl
#endif  //  __SYCL_ELEMENTWISE_INT8_IMPL_CPP__
