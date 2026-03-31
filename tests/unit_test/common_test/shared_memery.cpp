#include <CL/sycl.hpp>
#include <ctime>
#include <iostream>
#include <random>
#include <vector>

int main() {
  sycl::queue queue;
  const size_t n = 1024;
  std::vector<float> input;  // Create a vector of all 1's
  std::vector<float> output(1, 0.0f);
  std::vector<float> sum(4, 0.0f);

  std::default_random_engine e;
  std::uniform_real_distribution<double> u(0.0, 2.0);  // 左闭右开
  e.seed(time(0));

  float cmp_result = 0.0f;
  for (size_t i = 0; i < n; i++) {
    input.push_back(u(e));
    cmp_result += input[i];
  }

  {
    sycl::buffer<float, 1> input_buffer(input.data(), sycl::range<1>(n));
    sycl::buffer<float, 1> output_buffer(output.data(), sycl::range<1>(1));
    sycl::buffer<float, 1> sum_buffer(sum.data(), sycl::range<1>(4));

    queue.submit([&](sycl::handler& cgh) {
      auto in = input_buffer.get_access<sycl::access::mode::read>(cgh);
      auto out = output_buffer.get_access<sycl::access::mode::write>(cgh);
      auto sum_acc = sum_buffer.get_access<sycl::access::mode::read_write>(cgh);

      sycl::local_accessor<float> local_mem(sycl::range<1>(256), cgh);

      cgh.parallel_for<class local_memory_reduction>(
          sycl::nd_range<1>(sycl::range<1>(n), sycl::range<1>(256)),
          [=](sycl::nd_item<1> item) {
            int global_id = item.get_global_id(0);
            int local_id = item.get_local_id(0);
            int group_id = item.get_group(0);

            // Load data into local memory
            local_mem[local_id] = in[global_id];
            item.barrier();

            // Perform reduction in local memory
            for (int stride = 1; stride < 256; stride *= 2) {
              if (local_id % (2 * stride) == 0 && local_id + stride < 256) {
                local_mem[local_id] += local_mem[local_id + stride];
              }
              item.barrier();
            }

            // Write the result back to global memory
            // 直接写相同位置存在 bank 冲突导致问题
            if (local_id == 0) {
              sum_acc[group_id] = local_mem[0];
            }
            item.barrier();
            if (group_id == 0) {
              for (int i = 1; i < n / 256; i++) {
                sum_acc[0] += sum_acc[i];
              }
              item.barrier();
              out[0] = sum_acc[0];
            }
          });
    });
  }

  queue.wait_and_throw();

  std::cout << "Cmp sum = " << cmp_result << std::endl;
  std::cout << "Total sum = " << output[0] << std::endl;

  return 0;
}
