#ifndef __SYCL_AVGPOOL_K7_FP16_CPP__
#define __SYCL_AVGPOOL_K7_FP16_CPP__

#include "sycl_average_pool_impl.hpp"
#define GROUP_SIZE 256
#define SM_H_CALC_TIMES_k2_s1 8
#define EXTRA_SM_MAX 8

namespace xhcl {
namespace cnn {
namespace cnn_base {

// Special optimization for kernel=7x7 stride=1x1
void average_pool2d_k7_fp16(xhcl::handle &handle,
                            ::sycl::buffer<::sycl::half> *input,
                            ::sycl::buffer<::sycl::half> *output,
                            xhcl::dims idims) {
  const int NC = idims[0] * idims[1];
  const int H = idims[2];
  const int W = idims[3];
  const int input_size = NC * H * W;
  if (H < 7 || W < 7) {
    return;
  }

  const int o_size_y = 1;
  const int o_size_x = 1;
  const int o_size = o_size_y * o_size_x * NC;
  auto queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  const int each_group_mat_num = 4;
  int group_num = (NC + each_group_mat_num - 1) / each_group_mat_num;
#ifdef OPTIMIZE
  if (0) {
    group_num = 256;
    const int loop_times = (NC + 256 * 4 - 1) / (256 * 4);
    auto dimBlock = ::sycl::range<1>(GROUP_SIZE);
    auto dimGrid = ::sycl::range<1>(group_num * GROUP_SIZE);
    queue->submit([&](::sycl::handler &cgh) {
      // ::sycl::stream out(1024, 256, cgh);
      auto input_acc =
          input->template get_access<::sycl::access::mode::read_write>(cgh);
      auto output_acc =
          output->template get_access<::sycl::access::mode::read_write>(cgh);
      // shared_mem max size = 99KB,An exception occurs when kernel_y>10
      ::sycl::local_accessor<float> smem(::sycl::range<1>(GROUP_SIZE), cgh);
      // Define kernel
      cgh.parallel_for<class avg_pool2d_kernel_k7>(
          ::sycl::nd_range<1>(dimGrid, dimBlock), [=](::sycl::nd_item<1> item) {
            // Single thread for each output element
            //             const int group_id = item.get_group(0);
            //             const int local_id = item.get_local_id(0);
            //             // load global to sharedmem
            //             // if (local_id < 196) {
            //             int mat_id = local_id / 49;
            //             int mat_lane = local_id % 49;
            // #pragma unroll
            //             for (int loop = 0; loop < loop_times; ++loop) {
            //               int input_offset =
            //                   loop * 256 * 4 * 49 + group_id * 4 * 7 * 7 +
            //                   local_id;
            //               float input_reg = (local_id >= 196 && input_offset
            //               >= input_size)
            //                                     ? 0.0f
            //                                     : input_acc[input_offset];
            //               smem[mat_lane * 4 + mat_id] = input_reg;

            //               // } else {
            //               //   smem[local_id] = 0.0f;
            //               // }
            //               item.barrier();
            //               if (local_id < 128) {
            //                 smem[local_id] += smem[local_id + 128];
            //               }
            //               item.barrier();
            //               if (local_id < 64) {
            //                 smem[local_id] += smem[local_id + 64];
            //               }
            //               item.barrier();
            //               if (local_id < 32) {
            //                 smem[local_id] += smem[local_id + 32];
            //                 smem[local_id] += smem[local_id + 16];
            //                 smem[local_id] += smem[local_id + 8];
            //                 smem[local_id] += smem[local_id + 4];
            //               }
            //               int output_offset = loop * 256 * 4 + group_id * 4 +
            //               local_id; if (local_id < 4 && output_offset <
            //               o_size) {
            //                 output_acc[group_id * 4 + local_id] =
            //                 smem[local_id] / 49;
            //               }
            //             }
          });
    });
  } else {
#endif
    group_num = 256;
    const int loop_times = (NC + 256 * 256 - 1) / (256 * 256);
    auto dimBlock = ::sycl::range<1>(GROUP_SIZE);
    auto dimGrid = ::sycl::range<1>(256 * GROUP_SIZE);
    queue->submit([&](::sycl::handler &cgh) {
      // ::sycl::stream out(1024, 256, cgh);
      auto input_acc =
          input->template get_access<::sycl::access::mode::read_write>(cgh);
      auto output_acc =
          output->template get_access<::sycl::access::mode::read_write>(cgh);
      // shared_mem max size = 99KB,An exception occurs when kernel_y>10
      // ::sycl::local_accessor<float> smem(::sycl::range<1>(GROUP_SIZE), cgh);
      // Define kernel
      cgh.parallel_for<class avg_pool2d_kernel_k7_more_fp16>(
          ::sycl::nd_range<1>(dimGrid, dimBlock), [=](::sycl::nd_item<1> item) {
            // Single thread for each output element
            const int group_id = item.get_group(0);
            const int local_id = item.get_local_id(0);
            // load global to sharedmem
            float result = 0.0f;
            for (int i = 0; i < loop_times; ++i) {
              float result = 0.0f;
              for (int j = 0; j < 49; ++j) {
                int offset = i * 256 * 256 * 49 + group_id * 256 * 49 +
                             local_id * 49 + j;
                result += offset < input_size
                              ? static_cast<float>(input_acc[offset])
                              : 0.0f;
              }
              result /= 49;
              int output_offset = i * 256 * 256 + group_id * 256 + local_id;
              if (output_offset < o_size) {
                output_acc[output_offset] = static_cast<::sycl::half>(result);
              }
            }
          });
    });
#ifdef OPTIMIZE
  }
#endif
}
}  // namespace cnn_base
}  // namespace cnn
}  // namespace xhcl

#endif  //   __SYCL_AVGPOOL_K7_FP16_CPP__
