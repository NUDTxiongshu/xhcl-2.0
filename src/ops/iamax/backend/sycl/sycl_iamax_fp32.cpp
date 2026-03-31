
#ifndef __SYCL_IAMAX_FP32_IMPL_CPP__
#define __SYCL_IAMAX_FP32_IMPL_CPP__

#include "sycl_iamax_impl.hpp"

namespace xhcl {
namespace ops {
namespace iamax_base {

void iamax_fp32(xhcl::handle &handle, ::sycl::buffer<float> *input,
                ::sycl::buffer<int> *output, int input_size,
                void *temp_mem_device) {
  int group_size = 256;
  int thread_size = 128 * 256;
  int per_thread_size = (input_size + thread_size - 1) / thread_size;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  // float *tmp_data = ::sycl::malloc_device<float>(128, *sycl_queue);
  // int *tmp_data_idx = ::sycl::malloc_device<int>(128, *sycl_queue);
  float *tmp_data = reinterpret_cast<float *>(temp_mem_device);
  int *tmp_data_idx = reinterpret_cast<int *>(tmp_data + 128);
  // if() {

  // }
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    ::sycl::local_accessor<int> local_mem_index((::sycl::range<1>(group_size)),
                                                cgh);
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    // 影响性能的原因
    cgh.parallel_for<class iamax_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(thread_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          int global_id = item.get_global_id(0);
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          float input_tmp = -100000000.0f;
          int offset = 0;
          float result = -100000000.0f;
          int result_index = -1;

          // Load data into local memory
          for (int i = 0; i < per_thread_size; i++) {
            offset = i * thread_size + group_id * group_size + local_id;
            input_tmp =
                (offset < input_size) ? input_data[offset] : -100000000.0f;
            if (input_tmp > result) {
              result = input_tmp;
              result_index = offset;
            } else {
              result = result;
              result_index = result_index;
            }
          }
          local_mem[local_id] = result;
          local_mem_index[local_id] = result_index;

          item.barrier();

          if (local_id < 128) {
            if (local_mem[local_id] > local_mem[local_id + 128]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 128];
              local_mem_index[local_id] = local_mem_index[local_id + 128];
            }
          }
          item.barrier();
          if (local_id < 64) {
            if (local_mem[local_id] > local_mem[local_id + 64]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 64];
              local_mem_index[local_id] = local_mem_index[local_id + 64];
            }
          }
          item.barrier();
          if (local_id < 32) {
            if (local_mem[local_id] > local_mem[local_id + 32]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 32];
              local_mem_index[local_id] = local_mem_index[local_id + 32];
            }
            if (local_mem[local_id] > local_mem[local_id + 16]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 16];
              local_mem_index[local_id] = local_mem_index[local_id + 16];
            }
            if (local_mem[local_id] > local_mem[local_id + 8]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 8];
              local_mem_index[local_id] = local_mem_index[local_id + 8];
            }
            if (local_mem[local_id] > local_mem[local_id + 4]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 4];
              local_mem_index[local_id] = local_mem_index[local_id + 4];
            }
            if (local_mem[local_id] > local_mem[local_id + 2]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 2];
              local_mem_index[local_id] = local_mem_index[local_id + 2];
            }
            if (local_mem[local_id] > local_mem[local_id + 1]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 1];
              local_mem_index[local_id] = local_mem_index[local_id + 1];
            }
          }

          if (local_id == 0) {
            tmp_data[group_id] = local_mem[0];
            tmp_data_idx[group_id] = local_mem_index[0];
          }
        });
  });
  // atomic op not support ::sycl::half
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto output_data =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(128)), cgh);
    ::sycl::local_accessor<int> local_mem_index((::sycl::range<1>(128)), cgh);
    cgh.parallel_for<class iamax_f2h_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(128), ::sycl::range<1>(128)),
        [=](::sycl::nd_item<1> item) {
          int local_id = item.get_local_id(0);
          local_mem[local_id] = tmp_data[local_id];
          local_mem_index[local_id] = tmp_data_idx[local_id];
          if (local_id < 64) {
            if (local_mem[local_id] > local_mem[local_id + 64]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 64];
              local_mem_index[local_id] = local_mem_index[local_id + 64];
            }
          }
          item.barrier();
          if (local_id < 32) {
            if (local_mem[local_id] > local_mem[local_id + 32]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 32];
              local_mem_index[local_id] = local_mem_index[local_id + 32];
            }
            if (local_mem[local_id] > local_mem[local_id + 16]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 16];
              local_mem_index[local_id] = local_mem_index[local_id + 16];
            }
            if (local_mem[local_id] > local_mem[local_id + 8]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 8];
              local_mem_index[local_id] = local_mem_index[local_id + 8];
            }
            if (local_mem[local_id] > local_mem[local_id + 4]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 4];
              local_mem_index[local_id] = local_mem_index[local_id + 4];
            }
            if (local_mem[local_id] > local_mem[local_id + 2]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 2];
              local_mem_index[local_id] = local_mem_index[local_id + 2];
            }
            if (local_mem[local_id] > local_mem[local_id + 1]) {
              local_mem[local_id] = local_mem[local_id];
              local_mem_index[local_id] = local_mem_index[local_id];
            } else {
              local_mem[local_id] = local_mem[local_id + 1];
              local_mem_index[local_id] = local_mem_index[local_id + 1];
            }
          }
          if (local_id == 0) {
            output_data[0] = local_mem_index[0] + 1;
          }
        });
  });
}

}  // namespace iamax_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_IAMAX_FP32_IMPL_CPP__
