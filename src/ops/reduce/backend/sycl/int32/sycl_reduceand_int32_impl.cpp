
#ifndef __SYCL_REDUCEAND_INT32_IMPL_CPP__
#define __SYCL_REDUCEAND_INT32_IMPL_CPP__

#include "sycl_reduce_impl.hpp"

namespace xhcl {
namespace ops {
namespace reduce_base {

void reduceand_int32(xhcl::handle &handle,
                    ::sycl::buffer<int> *input,
                    ::sycl::buffer<int> *output, int input_size) {
  int group_size = 256;
  int groups = 128*8;
  int thread_size = groups * 256;
  int per_thread_size = (input_size + thread_size - 1) / thread_size;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto output_data =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class reduceand_pre_int32>(
        ::sycl::nd_range<1>(::sycl::range<1>(1),
                            ::sycl::range<1>(1)),
        [=](::sycl::nd_item<1> item) {
          if (item.get_global_id(0) == 0) 
            output_data[0] = 1;
        });
  });

  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_data =
        output->template get_access<::sycl::access::mode::read_write>(cgh);

    cgh.parallel_for<class reduceand_first_int32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int global_id = item.get_global_id(0);
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          int offset = 0;

          // Load data into local memory
          for (int i = 0; i < per_thread_size; i++) {
            offset = i * thread_size + group_id * group_size + local_id;
            if (offset < input_size && input_data[offset] == 0) {
                output_data[0] = 0;
                return;
            }
          }
        });
  });
}

}  // namespace reduce_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_REDUCEAND_INT32_IMPL_CPP__
