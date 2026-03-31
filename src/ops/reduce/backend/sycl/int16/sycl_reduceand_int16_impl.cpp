
#ifndef __SYCL_REDUCEAND_INT16_IMPL_CPP__
#define __SYCL_REDUCEAND_INT16_IMPL_CPP__

#include "sycl_reduce_impl.hpp"

namespace xhcl {
namespace ops {
namespace reduce_base {

void reduceand_int16(xhcl::handle &handle,
                    ::sycl::buffer<int16_t> *input,
                    ::sycl::buffer<int16_t> *output, int input_size) {
  int group_size = 256;
  int groups = 128;
  int thread_size = groups * 256;
  int per_thread_size = (input_size + thread_size - 1) / thread_size;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  int16_t *tmp_data = ::sycl::malloc_device<int16_t>(groups, *sycl_queue);
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<int16_t> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class reduceand_first_int16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int global_id = item.get_global_id(0);
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          int offset = 0;
          int16_t result = 0xffff;
          int idx = 0;

          // Load data into local memory
          for (int i = 0; i < per_thread_size; i++) {
            offset = i * thread_size + group_id * group_size + local_id;
            if (offset < input_size) {
              result = input_data[offset] && result;
            }
          }

          local_mem[local_id] = result;

          item.barrier();         

          if (local_id < 128) {
            local_mem[local_id] = local_mem[local_id] && local_mem[local_id + 128];
          }
          item.barrier();
          if (local_id < 64) {
            local_mem[local_id] = local_mem[local_id] && local_mem[local_id + 64];
          }

          item.barrier();

          for (int i = 32; i > 0; i /= 2) {
            if (local_id < i) {
              local_mem[local_id] = local_mem[local_id] && local_mem[local_id + i];
            }
          }
          
          if (local_id == 0) {
            tmp_data[group_id] = local_mem[0];
          }
        });
  });

  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto output_data =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    ::sycl::local_accessor<int16_t> local_mem((::sycl::range<1>(groups)),
                                            cgh);
    cgh.parallel_for<class reduceand_second_int16>(
        ::sycl::nd_range<1>(::sycl::range<1>(groups),
                            ::sycl::range<1>(groups)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0);
          local_mem[local_id] = tmp_data[local_id];

          item.barrier();

          if (local_id < 64) {
            local_mem[local_id] = local_mem[local_id] && local_mem[local_id + 64];
          }

          item.barrier();
          for (int i = 32; i > 0; i /= 2) {
            if(local_id < i) {
              local_mem[local_id] = local_mem[local_id] && local_mem[local_id + i];
            } 
          }
          
          if (local_id == 0) 
            output_data[0] = local_mem[0];
        });
  });
  ::sycl::free(tmp_data, *sycl_queue);
}

}  // namespace reduce_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_REDUCEAND_INT16_IMPL_CPP__
