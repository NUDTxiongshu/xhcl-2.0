#include "doctest.h"
#include "ops_test.hpp"

extern std::vector<int64_t> testSize;

TEST_CASE("-----linear_fp32_function_test-----") {
    // int size = 33;
  for (auto size : testSize) {
    xhcl::handle handle;
    printf("-----linear_aten fp32 test size %ldx%ld-----\n", size, 2 * size);
    std::vector<float> input(size, 1.0f);
    std::vector<float> output(2 * size, 0.0f);
    std::vector<float> weight(2 * size * size, 1.0f);
    std::vector<float> bias(2 * size, 0.0f);
    cpu_base::random_vector(input, 1);
    cpu_base::random_vector(weight, 1);
    cpu_base::random_vector(bias, 1);

    int i_size = input.size();
    int o_size = output.size();

    auto i_tensor = xhcl::tensor(handle, input.data(), {1, i_size, 1, 1},
                                 xhcl::type::FP32, xhcl::format_tag::NCHW);
    auto o_tensor = xhcl::tensor(handle, output.data(), {1, o_size, 1, 1},
                                 xhcl::type::FP32, xhcl::format_tag::NCHW);
    auto w_tensor = xhcl::tensor(handle, weight.data(), {1, o_size, i_size, 1},
                                 xhcl::type::FP32, xhcl::format_tag::NCHW);
    auto b_tensor = xhcl::tensor(handle, bias.data(), {1, o_size, 1, 1},
                                 xhcl::type::FP32, xhcl::format_tag::NCHW);

    xhcl::ops::linear linear(handle, xhcl::op_t::forward, i_tensor, o_tensor,
                             w_tensor, b_tensor, true);

    linear.run();
    handle.sync();

    xhcl::memcpy_d2h(o_tensor, output.data());

    std::vector<float> expected_result(2 * size, 0.0f);

    cpu_base::linear_aten(input, expected_result, weight, bias, 1, i_size);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-4));
    handle.destroy();
  }
}
