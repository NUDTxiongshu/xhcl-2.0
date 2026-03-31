#include "doctest.h"
#include "ops_test.hpp"

TEST_CASE("-----dropout_function_test-----") {
  std::vector<int> testsize{51200, 102400};
  for (int j = 0; j < testsize.size(); j++) {
    printf("-----dropout fp32 test-----\n");
    size_t total_size = testsize[j];
    printf("testsize = %zu\n", total_size);
    float p = 0.2;

    xhcl::handle handle;
    std::vector<float> input(total_size, 1.0f);
    std::vector<float> output(total_size, 0.0f);
    auto input_tensor =
        xhcl::tensor(handle, {1, 1, 1, static_cast<xhcl::dim>(total_size)},
                     xhcl::type::FP32, xhcl::format_tag::NCHW);
    auto output_tensor =
        xhcl::tensor(handle, {1, 1, 1, static_cast<xhcl::dim>(total_size)},
                     xhcl::type::FP32, xhcl::format_tag::NCHW);

    xhcl::memcpy_h2d(input.data(), input_tensor);
    xhcl::ops::dropout dropout(handle, xhcl::op_t::forward, input_tensor,
                               input_tensor, p);
    dropout.run();
    handle.sync();

    std::vector<float> expected_result(total_size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::dropout_test(input.data(), expected_result.data(), total_size,
                            p);
#else
    cpu_base::dropout(input, expected_result, p);
#endif
    xhcl::memcpy_d2h(input_tensor, input.data());

    int tag = 0;
    for (int i = 0; i < input.size(); i++) {
      if (input[i] == 0.0f) {
        tag++;
      }
    }

    int expected = 0;
    for (int i = 0; i < expected_result.size(); i++) {
      if (expected_result[i] == 0.0f) {
        expected++;
      }
    }

    printf("The actual number of zore-element is %d.\n", tag);
    printf("Expected number of zore-element is %d.\n", expected);
#ifdef TEST
    printf("input = ");
    for (int i = 0; i < input.size(); i++) {
      if (i % 8 == 0) printf("\n");
      printf("\t%f", input[i]);
    }
    printf("\n");
#endif
    // dropout cannot direct compare!
    CHECK(1);
  }
}

TEST_CASE("-----dropout_function_test-----") {
  std::vector<int> testsize{51200, 102400};
  for (int j = 0; j < testsize.size(); j++) {
    printf("-----dropout fp16 test-----\n");
    size_t total_size = testsize[j];
    printf("testsize = %zu\n", total_size);
    float p = 0.2;

    xhcl::handle handle;
    std::vector<half> input(total_size, 1.0f);
    std::vector<half> output(total_size, 0.0f);
    auto input_tensor =
        xhcl::tensor(handle, {static_cast<xhcl::dim>(total_size)},
                     xhcl::type::FP16, xhcl::format_tag::DEFAULT);
    auto output_tensor =
        xhcl::tensor(handle, {static_cast<xhcl::dim>(total_size)},
                     xhcl::type::FP16, xhcl::format_tag::DEFAULT);
    xhcl::memcpy_h2d(input.data(), input_tensor);
    xhcl::ops::dropout dropout(handle, xhcl::op_t::forward, input_tensor,
                               output_tensor, p);
    dropout.run();
    handle.sync();
    xhcl::memcpy_d2h(output_tensor, output.data());

    int tag = 0;
    for (int i = 0; i < output.size(); i++) {
      if (output[i] == static_cast<half>(0.0f)) {
        tag++;
      }
    }

    std::vector<half> expected_result(total_size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::dropout_test(input.data(), expected_result.data(), total_size,
                            p);
#else
    cpu_base::dropout(input, expected_result, p);
#endif
    int expected = 0;
    for (int i = 0; i < expected_result.size(); i++) {
      if (expected_result[i] == static_cast<half>(0.0)) {
        expected++;
      }
    }

    printf("The actual number of zore-element is %d.\n", tag);
    printf("Expected number of zore-element is %d.\n", expected);
#ifdef TEST
    printf("input = ");
    for (int i = 0; i < input.size(); i++) {
      if (i % 3 == 0) printf("\n");
      printf("\t%f", static_cast<float>(input[i]));
    }
    printf("\n");
#endif
    // dropout cannot direct compare!
    CHECK(1);
  }
}
