#ifndef __SYCL_ADDMUL_FP16_IMPL_CPP__
#define __SYCL_ADDMUL_FP16_IMPL_CPP__

#include "sycl_fusion_impl.hpp"

namespace xhcl {
namespace ops {
namespace fusion_base {

void addcmul_forward_fp16_less(::sycl::queue *queue,
                               ::sycl::buffer<::sycl::half> *input0,
                               ::sycl::buffer<::sycl::half> *input1,
                               ::sycl::buffer<::sycl::half> *input2,
                               ::sycl::buffer<::sycl::half> *output,
                               void *value, int input_size) {
  const size_t group_num = (input_size + 1023) / 1024;
  const float value_t =
      (value == nullptr) ? (1.0f) : *(static_cast<float *>(value));
  const size_t group_size = 1024;
  queue->submit([&](::sycl::handler &cgh) {
    auto input0_device =
        input0->template get_access<::sycl::access::mode::read_write>(cgh);
    auto input1_device =
        input1->template get_access<::sycl::access::mode::read_write>(cgh);
    auto input2_device =
        input2->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_device =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class addcmul_less_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(group_num * group_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          int offset = group_id * 1024 + local_id;
          if (offset < input_size) {
            float input0_data = static_cast<float>(input0_device[offset]);
            float input1_data = static_cast<float>(input1_device[offset]);
            float input2_data = static_cast<float>(input2_device[offset]);
            ::sycl::half output_data = static_cast<::sycl::half>(
                input0_data + value_t * input1_data * input2_data);
            output_device[offset] = output_data;
          }
        });
  });
}

void addcmul_forward_fp16_more(::sycl::queue *queue,
                               ::sycl::buffer<::sycl::half> *input0,
                               ::sycl::buffer<::sycl::half> *input1,
                               ::sycl::buffer<::sycl::half> *input2,
                               ::sycl::buffer<::sycl::half> *output,
                               void *value, int input_size) {
  const size_t group_num = (input_size + 1023) / 1024;
  const float value_t =
      (value == nullptr) ? (1.0f) : *(static_cast<float *>(value));
  const size_t group_size = 256;
  queue->submit([&](::sycl::handler &cgh) {
    auto input0_device =
        input0->template get_access<::sycl::access::mode::read_write>(cgh);
    auto input1_device =
        input1->template get_access<::sycl::access::mode::read_write>(cgh);
    auto input2_device =
        input2->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_device =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class addcmul_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(group_num * group_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          int offset = group_id * 1024 + local_id * 4;
          // ::sycl::half4 value_vec = {value_t, value_t, value_t, value_t};
          // ::sycl::half4 output_vec = {0.0f, 0.0f, 0.0f, 0.0f};
          int extra = input_size & 3;
          if (offset + 4 <= input_size) {
            ::sycl::half4 input0_vec = FETCH_HALF4(input0_device[offset]);
            ::sycl::half4 input1_vec = FETCH_HALF4(input1_device[offset]);
            ::sycl::half4 input2_vec = FETCH_HALF4(input2_device[offset]);
            float input0_arr[4] = {static_cast<float>(input0_vec[0]),
                                   static_cast<float>(input0_vec[1]),
                                   static_cast<float>(input0_vec[2]),
                                   static_cast<float>(input0_vec[3])};
            float input1_arr[4] = {static_cast<float>(input1_vec[0]),
                                   static_cast<float>(input1_vec[1]),
                                   static_cast<float>(input1_vec[2]),
                                   static_cast<float>(input1_vec[3])};
            float input2_arr[4] = {static_cast<float>(input2_vec[0]),
                                   static_cast<float>(input2_vec[1]),
                                   static_cast<float>(input2_vec[2]),
                                   static_cast<float>(input2_vec[3])};
            // ::sycl::half4 output_vec = {0.0f, 0.0f, 0.0f, 0.0f};
            output_device[offset] = static_cast<::sycl::half>(
                input0_arr[0] + value_t * input1_arr[0] * input2_arr[0]);
            output_device[offset + 1] = static_cast<::sycl::half>(
                input0_arr[1] + value_t * input1_arr[1] * input2_arr[1]);
            output_device[offset + 2] = static_cast<::sycl::half>(
                input0_arr[2] + value_t * input1_arr[2] * input2_arr[2]);
            output_device[offset + 3] = static_cast<::sycl::half>(
                input0_arr[3] + value_t * input1_arr[3] * input2_arr[3]);

          } else if (offset < input_size) {
            // ::sycl::half4 value_vec = {value_t, value_t, value_t,
            // value_t};
            if (extra == 3) {
              float input0_arr[4] = {
                  static_cast<float>(input0_device[offset]),
                  static_cast<float>(input0_device[offset + 1]),
                  static_cast<float>(input0_device[offset + 2]), 0.0f};
              float input1_arr[4] = {
                  static_cast<float>(input1_device[offset]),
                  static_cast<float>(input1_device[offset + 1]),
                  static_cast<float>(input1_device[offset + 2]), 0.0f};
              float input2_arr[4] = {
                  static_cast<float>(input2_device[offset]),
                  static_cast<float>(input2_device[offset + 1]),
                  static_cast<float>(input2_device[offset + 2]), 0.0f};
              output_device[offset] = static_cast<::sycl::half>(
                  input0_arr[0] + value_t * input1_arr[0] * input2_arr[0]);
              output_device[offset + 1] = static_cast<::sycl::half>(
                  input0_arr[1] + value_t * input1_arr[1] * input2_arr[1]);
              output_device[offset + 2] = static_cast<::sycl::half>(
                  input0_arr[2] + value_t * input1_arr[2] * input2_arr[2]);
            } else if (extra == 2) {
              float input0_arr[4] = {
                  static_cast<float>(input0_device[offset]),
                  static_cast<float>(input0_device[offset + 1]), 0.0f, 0.0f};
              float input1_arr[4] = {
                  static_cast<float>(input1_device[offset]),
                  static_cast<float>(input1_device[offset + 1]), 0.0f, 0.0f};
              float input2_arr[4] = {
                  static_cast<float>(input2_device[offset]),
                  static_cast<float>(input2_device[offset + 1]), 0.0f, 0.0f};
              output_device[offset] = static_cast<::sycl::half>(
                  input0_arr[0] + value_t * input1_arr[0] * input2_arr[0]);
              output_device[offset + 1] = static_cast<::sycl::half>(
                  input0_arr[1] + value_t * input1_arr[1] * input2_arr[1]);
            } else {
              float input0_arr[4] = {static_cast<float>(input0_device[offset]),
                                     0.0f, 0.0f, 0.0f};
              float input1_arr[4] = {static_cast<float>(input1_device[offset]),
                                     0.0f, 0.0f, 0.0f};
              float input2_arr[4] = {static_cast<float>(input2_device[offset]),
                                     0.0f, 0.0f, 0.0f};
              output_device[offset] = static_cast<::sycl::half>(
                  input0_arr[0] + value_t * input1_arr[0] * input2_arr[0]);
            }
          }
        });
  });
}

void addcmul_forward_fp16(xhcl::handle &handle,
                          ::sycl::buffer<::sycl::half> *input0,
                          ::sycl::buffer<::sycl::half> *input1,
                          ::sycl::buffer<::sycl::half> *input2,
                          ::sycl::buffer<::sycl::half> *output, void *value,
                          int input_size) {
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  //   const size_t input_size = input0.getBufferDesc().getSize();
  if (input_size < 102400) {
    addcmul_forward_fp16_less(queue, input0, input1, input2, output, value,
                              input_size);
  } else {
    addcmul_forward_fp16_more(queue, input0, input1, input2, output, value,
                              input_size);
  }
}
}  // namespace fusion_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ADDMUL_FP16_IMPL_CPP__
