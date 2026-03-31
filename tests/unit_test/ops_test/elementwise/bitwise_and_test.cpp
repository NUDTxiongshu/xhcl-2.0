#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 1

void bitwise_and_test(std::vector<int>& input0, std::vector<int>& input1,
                      std::vector<int>& output) {
  xhcl::handle handle;

  size_t size = input0.size();
  auto data_type = xhcl::type::INT32;
  xhcl::tensor input0_tensor =
      xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, data_type,
                      xhcl::format_tag::DEFAULT);
  xhcl::tensor input1_tensor =
      xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, data_type,
                      xhcl::format_tag::DEFAULT);
  xhcl::tensor output_tensor =
      xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, data_type,
                      xhcl::format_tag::DEFAULT);

  xhcl::memcpy_h2d(input0.data(), input0_tensor);
  xhcl::memcpy_h2d(input1.data(), input1_tensor);

  xhcl::ops::elementwise bitwise_and(handle, xhcl::op_t::bitwise_and,
                                        input0_tensor, input1_tensor,
                                        output_tensor);

  bitwise_and.run();
  handle.sync();

  xhcl::memcpy_d2h(output_tensor, output.data());

  handle.destroy();
}

TEST_CASE("-----bitwise_and_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int i = 0; i < testSize.size(); i++) {
      size *= testSize[i];
    }
    float datasize =
        static_cast<float>(size) * sizeof(int) / (1024 * 1024 * 1024);
    printf("-----bitwise_and int32 test[elem_num: %d data_size: %fGB]-----\n",
           size, datasize);

    std::vector<int> input0(size, 0);
    std::vector<int> input1(size, 0);
    std::vector<int> output(size, 0);

    cpu_base::random_vector(input0, 10, -1, cpu_base::random_mode::normal);
    cpu_base::random_vector(input1, 10, -1, cpu_base::random_mode::normal);

    bitwise_and_test(input0, input1, output);

    std::vector<int> expected_result(size, 0);

#ifdef NVIDIA_PLATFORM
    int* d_input0;
    int* d_input1;
    int* d_output;
    cudaMalloc(&d_input0, size * sizeof(int));
    cudaMalloc(&d_input1, size * sizeof(int));
    cudaMalloc(&d_output, size * sizeof(int));
    cudaMemcpy(d_input0, input0.data(), size * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_input1, input1.data(), size * sizeof(int), cudaMemcpyHostToDevice);
    cuda_base::bitwise_and_cuda(d_input0, d_input1, d_output, size);
    cudaMemcpy(expected_result.data(), d_output, size * sizeof(int), cudaMemcpyDeviceToHost);
#else
    cpu_base::bitwise_and(input0, input1, expected_result);
#endif

    CHECK(ApproxEqual<int>(expected_result, output, 0));
  }
}
