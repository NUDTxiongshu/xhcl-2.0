#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 1

TEST_CASE("-----axpy_function_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("-----axpy fp32 test[elem_num: %d size: %fGB]-----\n", size,
           datasize);

    std::vector<float> x(size, 0.0f);
    std::vector<float> y(size, 0.0f);
    std::vector<float> expected_y(size, 0.0f);
    cpu_base::random_vector(x);
    for (int j = 0; j < x.size(); j++) {
      y[j] = j % 10 + static_cast<float>(j / 10);
      expected_y[j] = y[j];
    }

    xhcl::handle handle;
    auto data_type = xhcl::type::FP32;
    auto data_format = xhcl::format_tag::DEFAULT;
    xhcl::tensor x_tensor = xhcl::tensor(
        handle, {static_cast<xhcl::dim>(size)}, data_type, data_format);
    xhcl::tensor y_tensor = xhcl::tensor(
        handle, {static_cast<xhcl::dim>(size)}, data_type, data_format);
    xhcl::memcpy_h2d(x.data(), x_tensor);
    xhcl::memcpy_h2d(y.data(), y_tensor);

    float value = 1.5f;
    void *alpha = static_cast<void *>(&value);
    int incx = 1;
    int incy = 1;
    xhcl::ops::axpy axpy(handle, xhcl::op_t::forward, size, alpha,
                            x_tensor, incx, y_tensor, incy);

    axpy.run();
    handle.sync();

    xhcl::memcpy_d2h(y_tensor, y.data());

    cpu_base::axpy(value, x, incx, expected_y, incy);
    CHECK(ApproxEqual<float>(expected_y, y, 1E-5));
  }
}
