
#ifndef __SYCL_REDUCEARGMAX_FP16_IMPL_CPP__
#define __SYCL_REDUCEARGMAX_FP16_IMPL_CPP__

#include "sycl_reduce_impl.hpp"

namespace xhcl {
namespace ops {
namespace reduce_base {

void reduceargmax_fp16(xhcl::handle &handle,
                    ::sycl::buffer<::sycl::half> *input,
                    ::sycl::buffer<int> *output, int input_size) {
  int group_size = 256;
  int groups = 128;
  int thread_size = groups * 256;
  int per_thread_size = (input_size + thread_size - 1) / thread_size;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  ::sycl::half *tmp_data = ::sycl::malloc_device<::sycl::half>(groups, *sycl_queue);
  int *tmp_idx = ::sycl::malloc_device<int>(groups, *sycl_queue);
 
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<::sycl::half> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    ::sycl::local_accessor<int> local_mem_idx((::sycl::range<1>(group_size)),
                                            cgh);
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class reduceargmax_first_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int global_id = item.get_global_id(0);
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          int offset = 0;
          ::sycl::half result = 0;
          int idx = 0;

          // Load data into local memory
          for (int i = 0; i < per_thread_size; i++) {
            offset = i * thread_size + group_id * group_size + local_id;

            if (offset < input_size) {
              ::sycl::half in = input_data[offset] < ::sycl::half(0) ? -input_data[offset] : input_data[offset]; 
              if (in > result) {
                result = in;
                idx = offset;
              }
            }
          }
          local_mem[local_id] = result;
          local_mem_idx[local_id] = idx;
          
          item.barrier();

          for (int i = 128; i > 0; i /= 2) {
            if (local_id < i) {
              bool place = local_mem[local_id] == local_mem[local_id + i] && local_mem_idx[local_id] > local_mem_idx[local_id + i];
              bool compare = local_mem[local_id] < local_mem[local_id + i];
              if (place || compare) {
                local_mem[local_id] = local_mem[local_id + i];
                local_mem_idx[local_id] = local_mem_idx[local_id + i];
              }
            }
            item.barrier();
          }

          if (local_id == 0) {
            tmp_data[group_id] = local_mem[0];
            tmp_idx[group_id] = local_mem_idx[0];
          }

        });
  });

  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto output_data =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    ::sycl::local_accessor<::sycl::half> local_mem((::sycl::range<1>(groups)),
                                            cgh);
    ::sycl::local_accessor<int> local_mem_idx((::sycl::range<1>(groups)),
                                            cgh);
    cgh.parallel_for<class reduceargmax_second_fp16>(
        ::sycl::nd_range<1>(::sycl::range<1>(groups),
                            ::sycl::range<1>(groups)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0);
          local_mem[local_id] = tmp_data[local_id];
          local_mem_idx[local_id] = tmp_idx[local_id];

          item.barrier();

          for (int i = 64; i > 0; i /= 2) {
            if (local_id < i) {
              bool place = local_mem[local_id] == local_mem[local_id + i] && local_mem_idx[local_id] > local_mem_idx[local_id + i];
              bool compare = local_mem[local_id] < local_mem[local_id + i];
              if (place || compare) {
                local_mem[local_id] = local_mem[local_id + i];
                local_mem_idx[local_id] = local_mem_idx[local_id + i];
              }
            }
            item.barrier();
          }
          
          if (local_id == 0) 
            output_data[0] = local_mem_idx[0];
        });
  });
  ::sycl::free(tmp_data, *sycl_queue);
  ::sycl::free(tmp_idx, *sycl_queue);

}

}  // namespace reduce_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_REDUCEARGMAX_FP16_IMPL_CPP__
