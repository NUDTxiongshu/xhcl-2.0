#ifndef __SYCL_ADDDIV_FP32_IMPL_CPP__
#define __SYCL_ADDDIV_FP32_IMPL_CPP__

#include "sycl_fusion_impl.hpp"

namespace xhcl {
namespace ops {
namespace fusion_base {

void addcdiv_forward_fp32_less(::sycl::queue *queue,
                               ::sycl::buffer<float> *input0,
                               ::sycl::buffer<float> *input1,
                               ::sycl::buffer<float> *input2,
                               ::sycl::buffer<float> *output, void *value,
                               int input_size) {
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
    cgh.parallel_for<class addcdiv_less_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(group_num * group_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          int offset = group_id * 1024 + local_id;
          if (offset < input_size) {
            float input0_data = input0_device[offset];
            float input1_data = input1_device[offset];
            float input2_data = input2_device[offset];
            float output_data =
                input0_data + value_t * (input1_data / input2_data);
            output_device[offset] = output_data;
          }
        });
  });
}

void addcdiv_forward_fp32_more(::sycl::queue *queue,
                               ::sycl::buffer<float> *input0,
                               ::sycl::buffer<float> *input1,
                               ::sycl::buffer<float> *input2,
                               ::sycl::buffer<float> *output, void *value,
                               int input_size) {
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
    cgh.parallel_for<class addcdiv_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(group_num * group_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          int offset = group_id * 1024 + local_id * 4;
          ::sycl::float4 value_vec = {value_t, value_t, value_t, value_t};
          ::sycl::float4 output_vec = {0.0f, 0.0f, 0.0f, 0.0f};
          int extra = input_size & 3;
          if (offset + 4 <= input_size) {
            ::sycl::float4 input0_vec = FETCH_FLOAT4(input0_device[offset]);
            ::sycl::float4 input1_vec = FETCH_FLOAT4(input1_device[offset]);
            ::sycl::float4 input2_vec = FETCH_FLOAT4(input2_device[offset]);
            // ::sycl::float4 output_vec = {0.0f, 0.0f, 0.0f, 0.0f};
            output_vec = input0_vec + value_vec * input1_vec / input2_vec;
            output_device[offset] = output_vec[0];
            output_device[offset + 1] = output_vec[1];
            output_device[offset + 2] = output_vec[2];
            output_device[offset + 3] = output_vec[3];
          } else if (offset < input_size) {
            // ::sycl::float4 value_vec = {value_t, value_t, value_t,
            // value_t};
            if (extra == 3) {
              ::sycl::float4 input0_vec = {input0_device[offset],
                                           input0_device[offset + 1],
                                           input0_device[offset + 2], 0.0f};
              ::sycl::float4 input1_vec = {input1_device[offset],
                                           input1_device[offset + 1],
                                           input1_device[offset + 2], 0.0f};
              ::sycl::float4 input2_vec = {input2_device[offset],
                                           input2_device[offset + 1],
                                           input2_device[offset + 2], 0.0f};
              output_vec = input0_vec + value_vec * input1_vec / input2_vec;
            } else if (extra == 2) {
              ::sycl::float4 input0_vec = {
                  input0_device[offset], input0_device[offset + 1], 0.0f, 0.0f};
              ::sycl::float4 input1_vec = {
                  input1_device[offset], input1_device[offset + 1], 0.0f, 0.0f};
              ::sycl::float4 input2_vec = {
                  input2_device[offset], input2_device[offset + 1], 0.0f, 0.0f};
              output_vec = input0_vec + value_vec * input1_vec / input2_vec;
            } else {
              ::sycl::float4 input0_vec = {input0_device[offset], 0.0f, 0.0f,
                                           0.0f};
              ::sycl::float4 input1_vec = {input1_device[offset], 0.0f, 0.0f,
                                           0.0f};
              ::sycl::float4 input2_vec = {input2_device[offset], 0.0f, 0.0f,
                                           0.0f};
              output_vec = input0_vec + value_vec * (input1_vec / input2_vec);
            }
            output_device[offset] = output_vec[0];
            output_device[offset + 1] = output_vec[1];
            output_device[offset + 2] = output_vec[2];
            output_device[offset + 3] = output_vec[3];
          }
        });
  });
}

void addcdiv_forward_fp32(xhcl::handle &handle,
                          ::sycl::buffer<float> *input0,
                          ::sycl::buffer<float> *input1,
                          ::sycl::buffer<float> *input2,
                          ::sycl::buffer<float> *output, void *value,
                          int input_size) {
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  // const size_t input_size = input0.getBufferDesc().getSize();
  const size_t group_num = (input_size + 1023) / 1024;
  const float value_t =
      (value == nullptr) ? (1.0f) : *(static_cast<float *>(value));
  if (input_size < 102400) {
    addcdiv_forward_fp32_less(queue, input0, input1, input2, output, value,
                              input_size);
  } else {
    addcdiv_forward_fp32_more(queue, input0, input1, input2, output, value,
                              input_size);
  }
}
}  // namespace fusion_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ADDDIV_FP32_IMPL_CPP__
