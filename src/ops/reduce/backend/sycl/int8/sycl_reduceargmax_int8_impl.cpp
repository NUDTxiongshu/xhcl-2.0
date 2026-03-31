
#ifndef __SYCL_REDUCEARGMAX_INT8_T_IMPL_CPP__
#define __SYCL_REDUCEARGMAX_INT8_T_IMPL_CPP__

#include "sycl_reduce_impl.hpp"

namespace xhcl {
namespace ops {
namespace reduce_base {

void reduceargmax_int8(xhcl::handle &handle,
                    ::sycl::buffer<int8_t> *input,
                    ::sycl::buffer<int> *output, int input_size) {
  int group_size = 256;
  int groups = 1;
  int thread_size = groups * 256;
  int per_thread_size = (input_size + thread_size - 1) / thread_size;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<int8_t> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    ::sycl::local_accessor<int> local_mem_idx((::sycl::range<1>(group_size)),
                                            cgh);
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_data =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class reduceargmax_first_int8>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int global_id = item.get_global_id(0);
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          int offset = 0;
          int8_t result = 0;
          int idx = 0;

          // Load data into local memory
          for (int i = 0; i < per_thread_size; i++) {
            offset = i * thread_size + group_id * group_size + local_id;
            if (offset < input_size && ::sycl::abs(input_data[offset]) > result) {
              result = ::sycl::abs(input_data[offset]);
              idx = offset;
            }
          }

          local_mem[local_id] = result;
          local_mem_idx[local_id] = idx;

          item.barrier();         

          if (local_id < 128 && local_mem[local_id] < local_mem[local_id + 128]) {
            local_mem[local_id] = local_mem[local_id + 128];
            local_mem_idx[local_id] = local_mem_idx[local_id + 128];
          }
          item.barrier();
          if (local_id < 64 && local_mem[local_id] < local_mem[local_id + 64]) {
            local_mem[local_id] = local_mem[local_id + 64];
            local_mem_idx[local_id] = local_mem_idx[local_id + 64];
          }

          item.barrier();

          for (int i = 32; i > 0; i /= 2) {
            bool place = local_mem[local_id] == local_mem[local_id + i] && local_mem_idx[local_id] > local_mem_idx[local_id + i];
            bool compare = local_mem[local_id] < local_mem[local_id + i];
            if(local_id < i && (place || compare)) {
              local_mem[local_id] = local_mem[local_id + i];
              local_mem_idx[local_id] = local_mem_idx[local_id + i];
            }
          }
          
          if (local_id == 0) {
            output_data[0] = local_mem_idx[0];
          }
        });
  });

}

}  // namespace reduce_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_REDUCEARGMAX_INT8_T_IMPL_CPP__
