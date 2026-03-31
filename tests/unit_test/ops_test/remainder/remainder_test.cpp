#include "doctest.h"
#include "ops_test.hpp"

extern std::vector<std::vector<int64_t>> data_shape;
extern std::vector<xhcl::dims> idx_shape0;
extern std::vector<xhcl::dims> idx_shape1;

#define CPU_COMPARE

#define REMAINDER_FP32
// #define REMAINDER_FP16

template void remainder_test(std::vector<float> &input0,
                             std::vector<int64_t> input_shape0,
                             std::vector<float> &input1,
                             std::vector<int64_t> input_shape1,
                             std::vector<float> &output, bool is_int);
template void remainder_test(std::vector<half> &input0,
                             std::vector<int64_t> input_shape0,
                             std::vector<half> &input1,
                             std::vector<int64_t> input_shape1,
                             std::vector<half> &output, bool is_int);

template <typename T>
void remainder_test(std::vector<T> &input0, std::vector<int64_t> input_shape0,
                    std::vector<T> &input1, std::vector<int64_t> input_shape1,
                    std::vector<T> &output, bool is_int) {
  xhcl::handle handle;
  xhcl::op_t runway = xhcl::op_t::forward;

  size_t size = input0.size();
  auto data_type = xhcl::type::FP32;
  if (!is_int && sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
  } else if (is_int) {
    data_type = xhcl::type::INT32;
  }

  xhcl::tensor input0_tensor = xhcl::tensor(
      handle, input_shape0, data_type, xhcl::format_tag::NCHW);
  xhcl::tensor input1_tensor = xhcl::tensor(
      handle, input_shape1, data_type, xhcl::format_tag::NCHW);
  xhcl::tensor output_tensor = xhcl::tensor(
      handle, input_shape0, data_type, xhcl::format_tag::NCHW);

  xhcl::memcpy_h2d(input0.data(), input0_tensor);
  xhcl::memcpy_h2d(input1.data(), input1_tensor);

  xhcl::ops::remainder remainder(handle, runway, input0_tensor,
                                    input1_tensor, output_tensor);

  remainder.run();
  handle.sync();

  xhcl::memcpy_d2h(output_tensor, output.data());

  handle.destroy();
}

#ifdef REMAINDER_FP32
TEST_CASE("-----remainder_function_test fp32") {
  printf("-----remainder fp32 test-----\n");
  for (int i = 0; i < idx_shape0.size(); i++) {
    // int i = 1;
    std::vector<int64_t> input_shape0 = idx_shape0[i];
    std::vector<int64_t> input_shape1 = idx_shape1[i];
    int64_t total_size0 = 1;
    int64_t total_size1 = 1;
    printf("\tinput_shape0 = [");
    for (int j = 0; j < input_shape0.size() - 1; j++) {
      printf("%zu, ", input_shape0[j]);
      total_size0 *= input_shape0[j];
    }
    printf("%zu]\n ", input_shape0.back());
    total_size0 *= input_shape0.back();
    printf("\tinput_shape1 = [");
    for (int j = 0; j < input_shape1.size() - 1; j++) {
      printf("%zu, ", input_shape1[j]);
      total_size1 *= input_shape1[j];
    }
    printf("%zu]\n ", input_shape1.back());
    total_size1 *= input_shape1.back();

    std::vector<float> input0(total_size0, 2.0f);
    std::vector<float> input1(total_size1, 1.0f);
    std::vector<float> output(total_size0, 0.0f);
    // cpu_base::random_vector(input0, 2);
    // cpu_base::random_vector(input1);
    /* regular input */
    for (int j = 0; j < input0.size(); j++) {
      input0[j] = (j % 10) / 10.;
    }
    for (int j = 0; j < input1.size(); j++) {
      input1[j] = (j % 10 + 1.0f) / 10.;
    }

    remainder_test(input0, input_shape0, input1, input_shape1, output);

    std::vector<float> expected_output(total_size0, 0.0f);
    std::vector<float> input1_rpt(total_size1, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::remainder(input0, input_shape0, input1, input_shape1,
                        expected_output);
#else
    xhcl::handle handle;
    xhcl::tensor input_tensor =
        xhcl::tensor(handle, {static_cast<xhcl::dim>(total_size1)},
                        xhcl::type::FP32, xhcl::format_tag::DEFAULT);
    xhcl::tensor output_tensor =
        xhcl::tensor(handle, {static_cast<xhcl::dim>(total_size1)},
                        xhcl::type::FP32, xhcl::format_tag::DEFAULT);
    xhcl::memcpy_h2d(input1.data(), input_tensor);
    xhcl::ops::elementwise reciprocal(handle, xhcl::op_t::reciprocal,
                                         input_tensor, input_tensor,
                                         output_tensor);
    reciprocal.run();
    handle.sync();
    xhcl::memcpy_d2h(output_tensor, input1_rpt.data());

    cuda_base::remainder_test(input0.data(), input_shape0.data(),
                               input1.data(), input1_rpt.data(),
                               input_shape1.data(), expected_output.data());
#endif
    CHECK(ApproxEqual<float>(expected_output, output, 1e-4));
    // handle.destroy();
#ifdef TEST_DEBUG
    printf("input0 = \n");
    for (int j = 0; j < input0.size(); j++) {
      if (j % 5 == 0) printf("\n");
      printf("%f\t", input0[j]);
    }
    printf("\n");
    printf("input1 = \n");
    for (int j = 0; j < input1.size(); j++) {
      if (j % 5 == 0) printf("\n");
      printf("%f\t", input1[j]);
    }
    printf("\n");
    printf("expected_output = \n");
    for (int j = 15000; j < 15100; j++) {
      if (j % 5 == 0) printf("\n");
      printf("%f\t", expected_output[j]);
    }
    printf("\n");
    printf("output = \n");
    for (int j = 15000; j < 15100; j++) {
      if (j % 5 == 0) printf("\n");
      printf("%f\t", output[j]);
    }
    printf("\n");
#endif
  }
}
#endif

#ifdef REMAINDER_FP16
TEST_CASE("-----remainder_function_test fp16") {
  printf("-----remainder fp16 test-----\n");
  for (int i = 0; i < idx_shape0.size(); i++) {
    // int i = 0;
    std::vector<int64_t> input_shape0 = idx_shape0[i];
    std::vector<int64_t> input_shape1 = idx_shape1[i];
    int64_t total_size0 = 1;
    int64_t total_size1 = 1;
    printf("\tinput_shape0 = [");
    for (int j = 0; j < input_shape0.size() - 1; j++) {
      printf("%zu, ", input_shape0[j]);
      total_size0 *= input_shape0[j];
    }
    printf("%zu]\n ", input_shape0.back());
    total_size0 *= input_shape0.back();
    printf("\tinput_shape1 = [");
    for (int j = 0; j < input_shape1.size() - 1; j++) {
      printf("%zu, ", input_shape1[j]);
      total_size1 *= input_shape1[j];
    }
    printf("%zu]\n ", input_shape1.back());
    total_size1 *= input_shape1.back();

    std::vector<half> input0(total_size0, 2.0f);
    std::vector<half> input1(total_size1, 1.0f);
    std::vector<half> output(total_size0, 0.0f);
    // cpu_base::random_vector(input0, 2);
    // cpu_base::random_vector(input1, 2);
    /* regular input */
    for (int j = 0; j < input0.size(); j++) {
      input0[j] = (j % 10) * 1.0f;
    }
    for (int j = 0; j < input1.size(); j++) {
      input1[j] = (j % 10 + 1.0f) * 1.0f;
    }

    remainder_test(input0, input_shape0, input1, input_shape1, output);

    std::vector<half> expected_output(total_size0, 0.0f);
    std::vector<half> input1_rpt(total_size1, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::remainder(input0, input_shape0, input1, input_shape1,
                        expected_output);
#else
    xhcl::handle handle;
    xhcl::tensor input_tensor =
        xhcl::tensor(handle, {static_cast<xhcl::dim>(total_size1)},
                        xhcl::type::FP16, xhcl::format_tag::DEFAULT);
    xhcl::tensor output_tensor =
        xhcl::tensor(handle, {static_cast<xhcl::dim>(total_size1)},
                        xhcl::type::FP16, xhcl::format_tag::DEFAULT);
    xhcl::memcpy_h2d(input1.data(), input_tensor);
    xhcl::ops::elementwise reciprocal(handle, xhcl::op_t::reciprocal,
                                         input_tensor, input_tensor,
                                         output_tensor);
    reciprocal.run();
    handle.sync();
    xhcl::memcpy_d2h(output_tensor, input1_rpt.data());

    cuda_base::remainder_test(input0.data(), input_shape0.data(),
                               input1.data(), input1_rpt.data(),
                               input_shape1.data(), expected_output.data());
#endif
    CHECK(ApproxEqual<half>(expected_output, output, 1e-4));
    // handle.destroy();
#ifdef TEST_DEBUG
    printf("input0 = \n");
    for (int j = 0; j < input0.size(); j++) {
      if (j % 5 == 0) printf("\n");
      printf("%f\t", static_cast<float>(input0[j]));
    }
    printf("\n");
    printf("input1 = \n");
    for (int j = 0; j < input1.size(); j++) {
      if (j % 5 == 0) printf("\n");
      printf("%f\t", static_cast<float>(input1[j]));
    }
    printf("\n");
    printf("expected_output = \n");
    for (int j = 0; j < 50; j++) {
      if (j % 5 == 0) printf("\n");
      printf("%f\t", static_cast<float>(expected_output[j]));
    }
    printf("\n");
    printf("output = \n");
    for (int j = 0; j < 50; j++) {
      if (j % 5 == 0) printf("\n");
      printf("%f\t", static_cast<float>(output[j]));
    }
    printf("\n");
#endif
  }
}
#endif
