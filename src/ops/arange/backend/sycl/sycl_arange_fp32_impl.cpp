#ifndef __SYCL_ARANGE_FP32_IMPL_CPP__
#define __SYCL_ARANGE_FP32_IMPL_CPP__

#include "sycl_arange_impl.hpp"
#define VEC_SIZE 4

namespace xhcl {
namespace ops {
namespace arange_base {

void arange_forward_fp32(::sycl::queue *sycl_queue,
                         ::sycl::buffer<float> *output_buffer, float start,
                         float end, float step) {
  DEBUG("arange sycl fp32 enter!\n");
  if ((start < end && step < 0) || (start > end && step > 0) || step == 0) {
    throw invalid_argument("xhcl", "arange", ": step parameter invalid");
  }
  const int n = static_cast<int>((end - start) / step);
  size_t group_size = 256;
  size_t clac_num = group_size * VEC_SIZE;
  size_t group_num = (n + clac_num - 1) / clac_num;
  size_t numSMs = 128;
  group_num = group_num > (numSMs * 4) ? (numSMs * 4) : group_num;
  size_t thread_size = group_num * group_size;
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    cgh.parallel_for<class arange_kernel_f32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          int tid = group_id * group_size + local_id;
          const size_t stride = thread_size;
          const size_t n_vec = n / VEC_SIZE;
          for (int64_t i_vec = tid; i_vec < n_vec; i_vec += stride) {
            ::sycl::float4 val;
#pragma unroll
            for (int j = 0; j < VEC_SIZE; ++j) {
              const int64_t pos = i_vec * VEC_SIZE + j;
              val[j] = start + pos * step;
            }
            FETCH_FLOAT4(output_data[i_vec]) = FETCH_FLOAT4(val);
          }
          // 尾部处理：标量处理剩余元素
          const int64_t remainder_start = (n / VEC_SIZE) * VEC_SIZE;
          for (int64_t i = tid + remainder_start; i < n; i += stride) {
            output_data[i] = start + i * step;
          }
        });
  });
}

}  // namespace arange_base
}  // namespace ops
}  // namespace xhcl
#endif  //  __SYCL_ARANGE_FP32_IMPL_CPP__
