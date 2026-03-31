#include "data_op_test.hpp"
#include "doctest.h"

#define ITEM_FP32

#ifdef ITEM_FP32
TEST_CASE("-----item_function_test fp32") {
  printf("-----item fp32 test-----\n");
  std::vector<float> input(1, 0.0f);
  cpu_base::random_vector(input);
  std::vector<float> output(1, 0.0f);
  xhcl::handle handle;
  auto input_tensor = xhcl::tensor(handle, {1}, xhcl::type::FP32,
                                      xhcl::format_tag::DEFAULT);
  xhcl::memcpy_h2d(input.data(), input_tensor);
  output[0] = *static_cast<float*>(xhcl::item(input_tensor));

  std::vector<float> expected_result(1, 0.0f);
  expected_result[0] = cpu_base::item(input);

  CHECK(ApproxEqual<float>(expected_result, output));
}
#endif
