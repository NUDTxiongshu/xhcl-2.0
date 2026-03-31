
#ifndef __SYCL_HISTGRAM_FP16_IMPL_CPP__
#define __SYCL_HISTGRAM_FP16_IMPL_CPP__

#include "sycl_histgram_impl.hpp"

namespace xhcl {
namespace ops {
namespace histgram_base {

void histgram_fp16(xhcl::handle &handle, ::sycl::buffer<::sycl::half> *input_buffer,
                    ::sycl::buffer<int> *output_buffer,
                    int num_levels, float lower_level, float upper_level,
                    int data_size) {
  int group_size = 256;
  int groups = (data_size + group_size - 1) / group_size;
  int thread_size = groups * group_size;
  float bin_width = (upper_level - lower_level) / num_levels;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input_data =
        input_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    auto output_data =
        output_buffer->template get_access<::sycl::access::mode::read_write>(
            cgh);
    ::sycl::local_accessor<int> local_mem((::sycl::range<1>(num_levels)),
                                        cgh);

    cgh.parallel_for<class histgram_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0);
          for (int i = local_id; i < num_levels; i+=group_size)
            local_mem[i] = 0;
          item.barrier();

          int global_id = item.get_global_id(0);
          int idx = -1;
          if (global_id < data_size && input_data[global_id] >= lower_level && input_data[global_id] < upper_level) {
            idx = (static_cast<float>(input_data[global_id]) - lower_level) / bin_width;
            sycl::atomic_ref<int, ::sycl::memory_order::relaxed,
                  ::sycl::memory_scope::work_group,
                  ::sycl::access::address_space::local_space>
            atomicAdd(local_mem[idx]);
            atomicAdd.fetch_add(1);
          }
          item.barrier();

          for (int i = local_id; i < num_levels; i+=group_size) {
            ::sycl::atomic_ref<int, ::sycl::memory_order::relaxed,
            ::sycl::memory_scope::device,
            ::sycl::access::address_space::global_space>
            atomicAdd(output_data[i]);
          
            
            atomicAdd.fetch_add(local_mem[i]);
          }
        });
  });
}

}  // namespace histgram_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_HISTGRAM_FP16_IMPL_CPP__
