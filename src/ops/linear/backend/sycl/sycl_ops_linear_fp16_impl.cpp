
#ifndef __SYCL_LINEAR_FP16_IMPL_CPP__
#define __SYCL_LINEAR_FP16_IMPL_CPP__

#include "sycl_linear_impl.hpp"

namespace xhcl {
namespace ops {
namespace linear_base {

void linear_forward_fp16_align(xhcl::handle &handle,
                               ::sycl::buffer<::sycl::half> *input,
                               ::sycl::buffer<::sycl::half> *output,
                               ::sycl::buffer<::sycl::half> *weight,
                               ::sycl::buffer<::sycl::half> *bias,
                               int input_size, int output_size) {
  const size_t o_size = output_size;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  float *tmp_output = ::sycl::malloc_device<float>(o_size, *sycl_queue);
  sycl_queue
      ->submit([&](::sycl::handler &cgh) {
        cgh.parallel_for<class tmp_init_col_fp16>(
            ::sycl::range<1>{o_size},
            [=](::sycl::item<1> item) { tmp_output[item] = 0.0f; });
      })
      .wait();

  int block_num = 0;
  int group_size = 0;
  int row_group_num = 0;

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
  int group_all_row = input_size / block_num;
  int extra = input_size % block_num;
  if (extra != 0) {
    block_num += (extra + group_all_row - 1) / group_all_row;
  }
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem(group_size, cgh);
    // ::sycl::stream out(1024,256,cgh);
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_data =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    auto weight_data =
        weight->template get_access<::sycl::access::mode::read_write>(cgh);
    auto bias_data =
        bias->template get_access<::sycl::access::mode::read_write>(cgh);
    // int work_group_num =
    //     (((output_size+3) / 4 + GROUP_SIZE - 1) / GROUP_SIZE) ;

    cgh.parallel_for<class linear_forward_impl_true_fp16>(
        ::sycl::nd_range<1>(
            ::sycl::range<1>(row_group_num * group_size * block_num),
            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          // ------group-------
          // 暂时未处理规模为奇数时的正确性
          int global_id = item.get_global_id(0);  // global_thread
          int local_id = item.get_local_id(0);    // local_thread
          int group_id = item.get_group(0);       // group_id
          int col_offset = group_id % (row_group_num)*group_size + local_id;

          float sum = 0.0f;
          float mul = 0.0f;
          float weight0 = 0.0f;
          // ::sycl::float4 weight1;
          int block_id = group_id / (row_group_num);
          if (col_offset < output_size) {
            int offset = (block_id)*group_all_row;
            for (int row_index = offset; row_index < offset + group_all_row;
                 ++row_index) {
              weight0 = static_cast<float>(weight_data[row_index * output_size + col_offset]);
              mul = static_cast<float>(input_data[row_index]) * weight0;
              sum += mul;
            }
          }
          local_mem[local_id] = sum;
          item.barrier();
          ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                             ::sycl::memory_scope::device,
                             ::sycl::access::address_space::global_space>
              atomicAdd(tmp_output[col_offset]);
          atomicAdd.fetch_add(local_mem[local_id]);
          if (block_id == 0) {
            atomicAdd.fetch_add(static_cast<float>(bias_data[col_offset]));
          }
        });
  });
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto output_data =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class f2h_linear0_fp16>(
        ::sycl::range<1>{o_size}, [=](::sycl::item<1> item) {
          output_data[item] = static_cast<::sycl::half>(tmp_output[item]);
        });
  });

  ::sycl::free(tmp_output, *sycl_queue);
}

void linear_forward_fp16_noalign(xhcl::handle &handle,
                                 ::sycl::buffer<::sycl::half> *input,
                                 ::sycl::buffer<::sycl::half> *output,
                                 ::sycl::buffer<::sycl::half> *weight,
                                 ::sycl::buffer<::sycl::half> *bias,
                                 int input_size, int output_size) {
  const size_t o_size = output_size;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  float *tmp_output = ::sycl::malloc_device<float>(o_size, *sycl_queue);
  sycl_queue
      ->submit([&](::sycl::handler &cgh) {
        cgh.parallel_for<class tmp_init_col_noalign_fp16>(
            ::sycl::range<1>{o_size},
            [=](::sycl::item<1> item) { tmp_output[item] = 0.0f; });
      })
      .wait();

  int block_num = 0;
  int group_size = 0;
  int row_group_num = 0;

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
  int group_all_row = input_size / block_num;
  int extra = input_size % block_num;
  if (extra != 0) {
    block_num += (extra + group_all_row - 1) / group_all_row;
  }
  sycl_queue->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float> local_mem(group_size, cgh);
    // ::sycl::stream out(1024,256,cgh);

    // int work_group_num =
    //     (((output_size+3) / 4 + GROUP_SIZE - 1) / GROUP_SIZE) ;
    auto input_data =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_data =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    auto weight_data =
        weight->template get_access<::sycl::access::mode::read_write>(cgh);
    auto bias_data =
        bias->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class linear_forward_impl_false_fp16>(
        ::sycl::nd_range<1>(
            ::sycl::range<1>(row_group_num * group_size * block_num),
            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          // ------group-------
          // 暂时未处理规模为奇数时的正确性
          int global_id = item.get_global_id(0);  // global_thread
          int local_id = item.get_local_id(0);    // local_thread
          int group_id = item.get_group(0);       // group_id
          int col_offset = group_id % (row_group_num)*group_size + local_id;

          float sum = 0.0f;
          float mul = 0.0f;
          float weight0;
          // ::sycl::float4 weight1;
          int block_id = group_id / (row_group_num);
          if (col_offset < output_size) {
            int offset = (block_id)*group_all_row;
            if (block_id >= block_num - 1) {
              for (int row_index = offset;
                   row_index < offset + input_size % group_all_row;
                   ++row_index) {
                weight0 = static_cast<float>(weight_data[row_index * output_size + col_offset]);
                mul = static_cast<float>(input_data[row_index] * weight0);
                sum += mul;
              }
            } else {
              for (int row_index = offset; row_index < offset + group_all_row;
                   ++row_index) {
                weight0 = static_cast<float>(weight_data[row_index * output_size + col_offset]);
                mul = static_cast<float>(input_data[row_index] * weight0);
                sum += mul;
              }
            }
          }

          local_mem[local_id] = sum;
          item.barrier();
          ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                             ::sycl::memory_scope::device,
                             ::sycl::access::address_space::global_space>
              atomicAdd(tmp_output[col_offset]);
          atomicAdd.fetch_add(local_mem[local_id]);
          if (block_id == 0) {
            atomicAdd.fetch_add(static_cast<float>(bias_data[col_offset]));
          }
        });
  });
  sycl_queue->submit([&](::sycl::handler &cgh) {
    auto output_data =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class f2h_linear0_noalign_fp16>(
        ::sycl::range<1>{o_size}, [=](::sycl::item<1> item) {
          output_data[item] = static_cast<::sycl::half>(tmp_output[item]);
        });
  });

  ::sycl::free(tmp_output, *sycl_queue);
}

void linear_forward_fp16(xhcl::handle &handle,
                         ::sycl::buffer<::sycl::half> *input,
                         ::sycl::buffer<::sycl::half> *output,
                         ::sycl::buffer<::sycl::half> *weight,
                         ::sycl::buffer<::sycl::half> *bias, int input_size,
                         int output_size) {
  const size_t o_size = output_size;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  int block_num = 0;
  int group_size = 0;
  int row_group_num = 0;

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
  int group_all_row = input_size / block_num;
  int extra = input_size % block_num;
  if (extra != 0) {
    block_num += (extra + group_all_row - 1) / group_all_row;
  }
  if (extra == 0) {
    linear_forward_fp16_align(handle, input, output, weight, bias, input_size,
                              output_size);
  } else {
    linear_forward_fp16_noalign(handle, input, output, weight, bias, input_size,
                                output_size);
  }
}
}  // namespace linear_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_LINEAR_FP16_IMPL_CPP__
