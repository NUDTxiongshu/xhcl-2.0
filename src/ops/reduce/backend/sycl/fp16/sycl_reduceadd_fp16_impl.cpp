
#ifndef __SYCL_REDUCEADD_FP16_IMPL_CPP__
#define __SYCL_REDUCEADD_FP16_IMPL_CPP__

#include "sycl_reduce_impl.hpp"

namespace xhcl {
namespace ops {
namespace reduce_base {

void reduceadd_fp16(xhcl::handle &handle,
                    ::sycl::buffer<::sycl::half> *input,
                    ::sycl::buffer<::sycl::half> *output, int input_size) {
  int group_size = 256;
  int thread_size = 128 * 256;
  int per_thread_size = (input_size + thread_size - 1) / thread_size;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  float *tmp_data = ::sycl::malloc_device<float>(1, *sycl_queue);
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    // auto output_data =
    //     output->template get_access<::sycl::access::mode::read_write>(cgh);
    // 影响性能的原因
    cgh.parallel_for<class reduceadd_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int global_id = item.get_global_id(0);
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          int offset = 0;
          float result = 0.0f;

          // Load data into local memory
          for (int i = 0; i < per_thread_size; i++) {
            offset = i * thread_size + group_id * group_size + local_id;
            result += (offset < input_size)
                          ? static_cast<float>(input_data[offset])
                          : 0.0f;
          }

          local_mem[local_id] = result;

          item.barrier();

          for (int i = 128; i > 0; i /= 2) {
            if (local_id < i) {
              local_mem[local_id] += local_mem[local_id + i];
            }
            item.barrier();
          }
          if (local_id == 0) {
            ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                               ::sycl::memory_scope::device,
                               ::sycl::access::address_space::global_space>
                atomicAdd(tmp_data[0]);
            atomicAdd.fetch_add(local_mem[0]);
          }
        });
  });
  // atomic op not support ::sycl::half
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto output_data =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class reduceadd_f2h_fp16>(
        ::sycl::range<1>{1}, [=](::sycl::item<1> item) {
          output_data[item] = static_cast<::sycl::half>(tmp_data[item]);
        });
  });
  ::sycl::free(tmp_data, *sycl_queue);
}

}  // namespace reduce_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_REDUCEADD_FP16_IMPL_CPP__
