#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 1

TEST_CASE("-----scal_function_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("-----scal fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    std::vector<float> x(size, 0.0f);
    std::vector<float> expected_x(size, 0.0f);
    cpu_base::random_vector(x);
    for (int j = 0; j < x.size(); j++) {
      expected_x[j] = x[j];
    }

    xhcl::handle handle;
    xhcl::tensor x_tensor =
        xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                        xhcl::type::FP32, xhcl::format_tag::DEFAULT);
    xhcl::memcpy_h2d(x.data(), x_tensor);

    int incx = 1;
    float value = 1.5f;
    void *alpha = static_cast<void *>(&value);
    xhcl::ops::scal scal(handle, xhcl::op_t::forward, size, alpha,
                            x_tensor, incx);

    scal.run();
    handle.sync();

    xhcl::memcpy_d2h(x_tensor, x.data());

    cpu_base::scal(value, expected_x, incx);
    CHECK(ApproxEqual<float>(expected_x, x, 1E-6));
  }
}
