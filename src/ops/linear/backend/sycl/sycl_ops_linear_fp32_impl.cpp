
#ifndef __SYCL_LINEAR_FP32_IMPL_CPP__
#define __SYCL_LINEAR_FP32_IMPL_CPP__

#include "sycl_linear_impl.hpp"

namespace xhcl {
namespace ops {
namespace linear_base {

void linear_forward_fp32_align(xhcl::handle &handle,
                               ::sycl::buffer<float> *input,
                               ::sycl::buffer<float> *output,
                               ::sycl::buffer<float> *weight,
                               ::sycl::buffer<float> *bias, int input_size,
                               int output_size) {
  size_t block_num = 0;
  size_t group_size = 0;
  size_t row_group_num = 0;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  if (output_size <= GROUP_SIZE) {
    group_size = output_size;
    block_num = input_size < MAX_THREAD / group_size ? input_size
                                                     : MAX_THREAD / group_size;
    row_group_num = 1;
  } else {
    group_size = GROUP_SIZE;
    row_group_num = (output_size + GROUP_SIZE - 1) / GROUP_SIZE;
    if (output_size > MAX_THREAD) {
      block_num = 1;
    } else {
      block_num = input_size < MAX_THREAD / (group_size * row_group_num)
                      ? input_size
                      : MAX_THREAD / (group_size * row_group_num);
    }
  }
  size_t group_all_row = input_size / block_num;
  size_t extra = input_size % block_num;
  if (extra != 0) {
    block_num += (extra + group_all_row - 1) / group_all_row;
  }
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem(group_size, cgh);
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_data =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    auto weight_data =
        weight->template get_access<::sycl::access::mode::read_write>(cgh);
    auto bias_data =
        bias->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class linear_forward_impl_true_fp32>(
        ::sycl::nd_range<1>(
            ::sycl::range<1>(row_group_num * group_size * block_num),
            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          // ------group-------
          // 暂时未处理规模为奇数时的正确性
          int global_id = item.get_global_id(0);  // global_thread
          int local_id = item.get_local_id(0);    // local_thread
          int group_id = item.get_group(0);       // group_id
          size_t col_offset = group_id % (row_group_num)*group_size + local_id;

          float sum = 0.0f;
          float mul = 0.0f;
          float weight0;
          // ::sycl::float4 weight1;
          size_t block_id = group_id / (row_group_num);
          if (col_offset < output_size) {
            size_t offset = (block_id)*group_all_row;
            for (size_t row_index = offset; row_index < offset + group_all_row;
                 ++row_index) {
              weight0 = weight_data[row_index * output_size + col_offset];
              mul = input_data[row_index] * weight0;
              sum += mul;
            }
          }

          local_mem[local_id] = sum;
          item.barrier();
          ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                             ::sycl::memory_scope::device,
                             ::sycl::access::address_space::global_space>
              atomicAdd(output_data[col_offset]);
          atomicAdd.fetch_add(local_mem[local_id]);
          if (block_id == 0) {
            atomicAdd.fetch_add(bias_data[col_offset]);
          }
        });
  });
}

void linear_forward_fp32_noalign(xhcl::handle &handle,
                                 ::sycl::buffer<float> *input,
                                 ::sycl::buffer<float> *output,
                                 ::sycl::buffer<float> *weight,
                                 ::sycl::buffer<float> *bias, int input_size,
                                 int output_size) {
  size_t block_num = 0;
  size_t group_size = 0;
  size_t row_group_num = 0;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  if (output_size <= GROUP_SIZE) {
    group_size = output_size;
    block_num = input_size < MAX_THREAD / group_size ? input_size
                                                     : MAX_THREAD / group_size;
    row_group_num = 1;
  } else {
    group_size = GROUP_SIZE;
    row_group_num = (output_size + GROUP_SIZE - 1) / GROUP_SIZE;
    if (output_size > MAX_THREAD) {
      block_num = 1;
    } else {
      block_num = input_size < MAX_THREAD / (group_size * row_group_num)
                      ? input_size
                      : MAX_THREAD / (group_size * row_group_num);
    }
  }
  size_t group_all_row = input_size / block_num;
  size_t extra = input_size % block_num;
  if (extra != 0) {
    block_num += (extra + group_all_row - 1) / group_all_row;
  }
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem(group_size, cgh);
    // ::sycl::stream out(1024,256,cgh);

    // size_t work_group_num =
    //     (((output_size+3) / 4 + GROUP_SIZE - 1) / GROUP_SIZE) ;
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_data =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    auto weight_data =
        weight->template get_access<::sycl::access::mode::read_write>(cgh);
    auto bias_data =
        bias->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class linear_forward_impl_false_fp32>(
        ::sycl::nd_range<1>(
            ::sycl::range<1>(row_group_num * group_size * block_num),
            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          // ------group-------
          // 暂时未处理规模为奇数时的正确性
          int global_id = item.get_global_id(0);  // global_thread
          int local_id = item.get_local_id(0);    // local_thread
          int group_id = item.get_group(0);       // group_id
          size_t col_offset = group_id % (row_group_num)*group_size + local_id;

          float sum = 0.0f;
          float mul = 0.0f;
          float weight0;
          // ::sycl::float4 weight1;
          size_t block_id = group_id / (row_group_num);
          if (col_offset < output_size) {
            size_t offset = (block_id)*group_all_row;
            if (block_id >= block_num - 1) {
              for (size_t row_index = offset;
                   row_index < offset + input_size % group_all_row;
                   ++row_index) {
                weight0 = weight_data[row_index * output_size + col_offset];
                mul = input_data[row_index] * weight0;
                sum += mul;
              }
            } else {
              for (size_t row_index = offset;
                   row_index < offset + group_all_row; ++row_index) {
                weight0 = weight_data[row_index * output_size + col_offset];
                mul = input_data[row_index] * weight0;
                sum += mul;
              }
            }
          }

          local_mem[local_id] = sum;
          item.barrier();
          ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                             ::sycl::memory_scope::device,
                             ::sycl::access::address_space::global_space>
              atomicAdd(output_data[col_offset]);
          atomicAdd.fetch_add(local_mem[local_id]);
          if (block_id == 0) {
            atomicAdd.fetch_add(bias_data[col_offset]);
          }
        });
  });
}

void linear_forward_fp32(xhcl::handle &handle, ::sycl::buffer<float> *input,
                         ::sycl::buffer<float> *output,
                         ::sycl::buffer<float> *weight,
                         ::sycl::buffer<float> *bias, int input_size,
                         int output_size) {
  size_t block_num = 0;
  size_t group_size = 0;
  size_t row_group_num = 0;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  if (output_size <= GROUP_SIZE) {
    group_size = output_size;
    block_num = input_size < MAX_THREAD / group_size ? input_size
                                                     : MAX_THREAD / group_size;
    row_group_num = 1;
  } else {
    group_size = GROUP_SIZE;
    row_group_num = (output_size + GROUP_SIZE - 1) / GROUP_SIZE;
    if (output_size > MAX_THREAD) {
      block_num = 1;
    } else {
      block_num = input_size < MAX_THREAD / (group_size * row_group_num)
                      ? input_size
                      : MAX_THREAD / (group_size * row_group_num);
    }
  }
  size_t group_all_row = input_size / block_num;
  size_t extra = input_size % block_num;
  if (extra != 0) {
    block_num += (extra + group_all_row - 1) / group_all_row;
  }
  if (extra == 0) {
    linear_forward_fp32_align(handle, input, output, weight, bias, input_size,
                              output_size);
  } else {
    linear_forward_fp32_noalign(handle, input, output, weight, bias, input_size,
                                output_size);
  }
}

}  // namespace linear_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_LINEAR_FP32_IMPL_CPP__
