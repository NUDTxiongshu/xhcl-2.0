
#ifndef __SYCL_OTHERS_FP16_IMPL_CPP__
#define __SYCL_OTHERS_FP16_IMPL_CPP__

#include "sycl_others_impl.hpp"

#define MAX_GROUP_SIZE 1024
#define MAX_GROUP_NUM 256

namespace xhcl {
namespace ops {
namespace others_base {
void clamp_forward_fp16(::sycl::queue *sycl_queue,
                        ::sycl::buffer<::sycl::half> *input_buffer,
                        ::sycl::buffer<::sycl::half> *output_buffer,
                        const size_t size, void *lower_limit,
                        void *upper_limit) {
  DEBUG("sycl clamp_forward_fp16 impl use tensor!\n");
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    float low = *reinterpret_cast<float *>(lower_limit);
    float up = *reinterpret_cast<float *>(upper_limit);
    cgh.parallel_for<class clamp_fp16>(size, [=](auto idx) {
      if (low >= up) {
        output_data[idx] = low;
      } else {
        if (input_data[idx] < low) {
          output_data[idx] = low;
        } else if (input_data[idx] > up) {
          output_data[idx] = up;
        } else {
          output_data[idx] = input_data[idx];
        }
      }
    });
  });
}

void rsub_forward_fp16(::sycl::queue *sycl_queue,
                       ::sycl::buffer<::sycl::half> *input_buffer0,
                       ::sycl::buffer<::sycl::half> *input_buffer1,
                       ::sycl::buffer<::sycl::half> *output_buffer,
                       const size_t size, void *alpha) {
  DEBUG("sycl rsub_forward_fp16 impl use tensor!\n");
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input0_data =
        input_buffer0->template get_access<::sycl::access::mode::read>(cgh);
    auto input1_data =
        input_buffer1->template get_access<::sycl::access::mode::read>(cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    cgh.parallel_for<class rsub_fp16>(
        ::sycl::range<1>{size}, [=](::sycl::item<1> item) {
          output_data[item] = input1_data[item] - input0_data[item];
        });
  });
}

void dropout_forward_fp16(::sycl::queue *sycl_queue,
                          ::sycl::buffer<::sycl::half> *input_buffer,
                          ::sycl::buffer<::sycl::half> *output_buffer,
                          ::sycl::buffer<bool> *tag_buffer, const size_t size,
                          float p) {
  DEBUG("sycl dropout forward fp16 impl enter!\n");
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
        output_buffer->template get_access<::sycl::access::mode::write>(cgh);
    auto tag_data =
        tag_buffer->template get_access<::sycl::access::mode::read>(cgh);
    cgh.parallel_for<class dropout_kernel_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0); /* local_thread */
          int group_id = item.get_group(0);    /* group_id */
          ::sycl::half zero = static_cast<::sycl::half>(0.0f);
          for (int i = 0; i < per_group_loop; i++) {
            int idx = i * max_thread_size + group_id * group_size + local_id;
            if (idx < size) {
              output_data[idx] =
                  tag_data[idx] == true
                      ? static_cast<::sycl::half>(input_data[idx] / (1 - p))
                      : zero;
            }
          }
        });
  });
}

}  // namespace others_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_OTHERS_FP16_IMPL_CPP__
