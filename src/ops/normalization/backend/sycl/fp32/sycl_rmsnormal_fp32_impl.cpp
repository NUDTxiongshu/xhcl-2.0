#ifndef __STCL_RMSNORMAL_FP32_IMPL_CPP__
#define __STCL_RMSNORMAL_FP32_IMPL_CPP__

#include "sycl_normalization_impl.hpp"

namespace xhcl {
namespace ops {
namespace normal_base {

void rmsnormal_fp32(xhcl::handle &handle, ::sycl::buffer<float> *input,
                    ::sycl::buffer<float> *output, ::sycl::buffer<float> *gamma,
                    xhcl::dims idims, xhcl::format_tag format, float epsilon) {

  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  const size_t N = idims[0];
  const int amount = idims[1] * idims[2] * idims[3];
  const float CHW_fp = static_cast<float>(amount);
  const size_t row_max_group = GROUP_NUM_MAX / N;
  const size_t group_size =
      amount < row_max_group * 1024
          ? (amount < row_max_group * 512
                 ? (amount < row_max_group * 256 ? 128 : 256)
                 : 512)
          : 1024;
  
  auto tmp_buffer = std::make_unique<::sycl::buffer<float>>(::sycl::range<1>(N));
    
  queue->submit([&](sycl::handler& cgh) {
        auto tmp_device = tmp_buffer->template get_access<::sycl::access::mode::read_write>(cgh);
        cgh.parallel_for<class rms_norm_fp32_pre>(N, [=](auto i) {
            if (i < N)
              tmp_device[i] = 0.0f;
        });
    });
  
  const size_t a_CHW_for_groups = amount < row_max_group * 256
                                      ? (amount + group_size - 1) / group_size
                                      : row_max_group;
  const size_t all_group_num = a_CHW_for_groups * N;
  const size_t row_loop_times = (amount + a_CHW_for_groups * group_size - 1) /
                                (a_CHW_for_groups * group_size);
  
  queue->submit([&](::sycl::handler &cgh) {

    auto input_device =
        input->template get_access<::sycl::access::mode::read_write>(cgh);

    ::sycl::local_accessor<float> local_mem((::sycl::range<1>(group_size)),
                                            cgh);
    auto tmp_device = tmp_buffer->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class rms_norm0_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          float double_buffer[2] = {0.0f};
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          float input_reg = 0.0f;
          float Variance = 0.0f;
          int G_num = group_id % a_CHW_for_groups;
          int N_num = group_id / a_CHW_for_groups;
          double_buffer[0] =
              G_num * group_size + local_id < amount
                  ? input_device[N_num * amount + G_num * group_size + local_id]
                  : 0.0f;
          int next_mem = 0;
          // #pragma unroll
          for (int i = 0; i < row_loop_times - 1; ++i) {
            int cur_mem = i & 1;
            next_mem = (i + 1) & 1;
            int col_offset = (i + 1) * (a_CHW_for_groups * group_size) +
                             G_num * group_size + local_id;
            input_reg = double_buffer[cur_mem];
            double_buffer[next_mem] =
                col_offset < amount ? input_device[N_num * amount + col_offset]
                                    : 0.0f;
            Variance += input_reg * input_reg;
          }
          Variance += double_buffer[next_mem] * double_buffer[next_mem];
          local_mem[local_id] = Variance;
          item.barrier();
          for (int stride = group_size / 2; stride > 0; stride >>= 1) {
            if (local_id < stride) {
              local_mem[local_id] += local_mem[local_id + stride];
            }
            item.barrier();
          }

          Variance = local_mem[0];
          if (local_id == 0) {
            ::sycl::atomic_ref<float, ::sycl::memory_order::relaxed,
                               ::sycl::memory_scope::device,
                               ::sycl::access::address_space::global_space>
                atomicAddVariance(tmp_device[N_num]);
            atomicAddVariance.fetch_add(Variance);
          }
        });
  });
  
  queue->submit([&](::sycl::handler &cgh) {
    auto input_device =
        input->template get_access<::sycl::access::mode::read_write>(cgh);
    auto output_device =
        output->template get_access<::sycl::access::mode::read_write>(cgh);
    auto gamma_device =
        gamma->template get_access<::sycl::access::mode::read_write>(cgh);
    auto tmp_device = tmp_buffer->template get_access<::sycl::access::mode::read_write>(cgh);
    cgh.parallel_for<class rms_norm1_fp32>(
        ::sycl::nd_range<1>(::sycl::range<1>(all_group_num * group_size),
                            ::sycl::range<1>(group_size)),
        [=](::sycl::nd_item<1> item) {
          // Normalize input
          int local_id = item.get_local_id(0);
          int group_id = item.get_group(0);
          int G_num = group_id % a_CHW_for_groups;
          int N_num = group_id / a_CHW_for_groups;
          float Variance = tmp_device[N_num] / CHW_fp;
          float double_buffer[2] = {0.0f};
          int a_HW_group_id =
              group_id % a_CHW_for_groups;  // 处理同一个HW中排第几个group
          float tmp1 = 0.0f;
          float tmp2 = ::sycl::sqrt(Variance + epsilon);
          float gamma = G_num * group_size + local_id < amount ? gamma_device[G_num * group_size + local_id] : 0;
          double_buffer[0] = G_num * group_size + local_id < amount
                  ? gamma * ((input_device[N_num * amount + G_num * group_size +
                                           local_id]) /
                             tmp2)
                  : 0.0f;
          int next_mem = 0;
          size_t col_offset_next = G_num * group_size + local_id;
          size_t offset_next = N_num * amount + col_offset_next;
          // #pragma unroll
          for (int i = 0; i < row_loop_times - 1; i++) {
            int cur_mem = i & 1;
            next_mem = (i + 1) & 1;
            size_t col_offset = i * (a_CHW_for_groups * group_size) +
                                G_num * group_size + local_id;
            size_t offset = N_num * amount + col_offset;
            col_offset_next = (i + 1) * (a_CHW_for_groups * group_size) +
                              G_num * group_size + local_id;
            offset_next = N_num * amount + col_offset_next;
            gamma = col_offset_next < amount ? gamma_device[col_offset_next] : 0;
            double_buffer[next_mem] = col_offset_next < amount
                    ? gamma * (input_device[offset_next] / tmp2)
                    : 0.0f;

            if (col_offset < amount) {
              output_device[offset] = double_buffer[cur_mem];
            }
          }
          if (col_offset_next < amount) {
            output_device[offset_next] = double_buffer[next_mem];
          }
        });
  });
  
}

}  // namespace normal_base
}  // namespace ops

}  // namespace xhcl

#endif  //  __STCL_RMSNORMAL_FP32_IMPL_CPP__
