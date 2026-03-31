#include "cnn_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> input_shape;
extern std::vector<std::vector<int64_t>> kernel_shape;
extern std::vector<std::vector<int64_t>> stride_shape;

#define AVGPOOL_TEST_TIMES 1

// #define AUTO_RADNOM_TEST
// #define FP16_TEST
#define FP32_TEST
// #define INT8_TEST
// #define BF16_TEST

void avgpool_test(std::vector<float>& input, std::vector<float>& output,
                  xhcl::dims i_shape, xhcl::dims kernel_size,
                  xhcl::dims stride) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < K; j++) {
      std::cout << "before gemm, l_input[" << i << "][" << j
                << "] = " << l_input[i * K + j] << std::endl;
    }
  }
  for (int i = 0; i < K; i++) {
    for (int j = 0; j < N; j++) {
      std::cout << "before gemm, r_input[" << i << "][" << j
                << "] = " << r_input[i * N + j] << std::endl;
    }
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif
  // xhcl::dims padding = {1, 1, 2, 2};
  xhcl::dims o_shape =
      xhcl::cnn::avg_pool2d::getOutputTensor(i_shape, stride, kernel_size);
  int i_size = 1;
  int o_size = 1;
  for (int i = 0; i < i_shape.size(); i++) {
    i_size *= i_shape[i];
    o_size *= o_shape[i];
  }
  std::vector<float> output_full(o_size, 0.0f);
  auto i_tensor = xhcl::tensor(handle, input.data(), i_shape, xhcl::type::FP32,
                               xhcl::format_tag::NCHW);
  auto o_tensor = xhcl::tensor(handle, output_full.data(), o_shape,
                               xhcl::type::FP32, xhcl::format_tag::NCHW);

  // xhcl::memcpy_h2d(l_input.data(), l_tensor);
  // xhcl::memcpy_h2d(r_input.data(), r_tensor);
  xhcl::cnn::avg_pool2d avgpool(handle, xhcl::op_t::avg_pool2d, i_tensor,
                                o_tensor, kernel_size, stride);
  avgpool.run();
  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output_full.data());
  output = output_full;

#ifdef TEST_DEBUG
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
      std::cout << "after gemm, output[" << i << "][" << j
                << "] = " << output[i * N + j] << std::endl;
    }
  }
#endif

  return;
}

void avgpool_test(std::vector<half>& input, std::vector<half>& output,
                  xhcl::dims i_shape, xhcl::dims kernel_size,
                  xhcl::dims stride) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < K; j++) {
      std::cout << "before gemm, l_input[" << i << "][" << j
                << "] = " << l_input[i * K + j] << std::endl;
    }
  }
  for (int i = 0; i < K; i++) {
    for (int j = 0; j < N; j++) {
      std::cout << "before gemm, r_input[" << i << "][" << j
                << "] = " << r_input[i * N + j] << std::endl;
    }
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif
  xhcl::dims o_shape =
      xhcl::cnn::avg_pool2d::getOutputTensor(i_shape, stride, kernel_size);
  int i_size = 1;
  int o_size = 1;
  for (int i = 0; i < i_shape.size(); i++) {
    i_size *= i_shape[i];
    o_size *= o_shape[i];
  }
  std::vector<half> output_full(o_size, 0.0f);
  auto i_tensor = xhcl::tensor(handle, input.data(), i_shape, xhcl::type::FP16,
                               xhcl::format_tag::NCHW);
  auto o_tensor = xhcl::tensor(handle, output_full.data(), o_shape,
                               xhcl::type::FP16, xhcl::format_tag::NCHW);

  // xhcl::memcpy_h2d(l_input.data(), l_tensor);
  // xhcl::memcpy_h2d(r_input.data(), r_tensor);
  xhcl::cnn::avg_pool2d avgpool(handle, xhcl::op_t::avg_pool2d, i_tensor,
                                o_tensor, kernel_size, stride);
  avgpool.run();
  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output_full.data());
  output = output_full;

#ifdef TEST_DEBUG
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
      std::cout << "after gemm, output[" << i << "][" << j
                << "] = " << output[i * N + j] << std::endl;
    }
  }
#endif

  return;
}

void avgpool_test(std::vector<int8_t>& input, std::vector<int8_t>& output,
                  xhcl::dims i_shape, xhcl::dims kernel_size,
                  xhcl::dims stride) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < K; j++) {
      std::cout << "before gemm, l_input[" << i << "][" << j
                << "] = " << l_input[i * K + j] << std::endl;
    }
  }
  for (int i = 0; i < K; i++) {
    for (int j = 0; j < N; j++) {
      std::cout << "before gemm, r_input[" << i << "][" << j
                << "] = " << r_input[i * N + j] << std::endl;
    }
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif
  xhcl::dims o_shape =
      xhcl::cnn::avg_pool2d::getOutputTensor(i_shape, stride, kernel_size);
  int i_size = 1;
  int o_size = 1;
  for (int i = 0; i < i_shape.size(); i++) {
    i_size *= i_shape[i];
    o_size *= o_shape[i];
  }
  std::vector<int8_t> output_full(o_size, 0.0f);
  auto i_tensor = xhcl::tensor(handle, input.data(), i_shape, xhcl::type::INT8,
                               xhcl::format_tag::NCHW);
  auto o_tensor = xhcl::tensor(handle, output_full.data(), o_shape,
                               xhcl::type::INT8, xhcl::format_tag::NCHW);

  // xhcl::memcpy_h2d(l_input.data(), l_tensor);
  // xhcl::memcpy_h2d(r_input.data(), r_tensor);
  xhcl::cnn::avg_pool2d avgpool(handle, xhcl::op_t::avg_pool2d, i_tensor,
                                o_tensor, kernel_size, stride);
  avgpool.run();
  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output_full.data());
  output = output_full;

#ifdef TEST_DEBUG
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
      std::cout << "after gemm, output[" << i << "][" << j
                << "] = " << output[i * N + j] << std::endl;
    }
  }
#endif

  return;
}
void avgpool_test(std::vector<xhcl::bfloat16>& input,
                  std::vector<xhcl::bfloat16>& output, xhcl::dims i_shape,
                  xhcl::dims kernel_size, xhcl::dims stride) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < K; j++) {
      std::cout << "before gemm, l_input[" << i << "][" << j
                << "] = " << l_input[i * K + j] << std::endl;
    }
  }
  for (int i = 0; i < K; i++) {
    for (int j = 0; j < N; j++) {
      std::cout << "before gemm, r_input[" << i << "][" << j
                << "] = " << r_input[i * N + j] << std::endl;
    }
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif
  xhcl::dims o_shape =
      xhcl::cnn::avg_pool2d::getOutputTensor(i_shape, stride, kernel_size);
  int i_size = 1;
  int o_size = 1;
  for (int i = 0; i < i_shape.size(); i++) {
    i_size *= i_shape[i];
    o_size *= o_shape[i];
  }
  std::vector<xhcl::bfloat16> output_full(o_size, 0.0f);
  auto i_tensor = xhcl::tensor(handle, input.data(), i_shape, xhcl::type::BF16,
                               xhcl::format_tag::NCHW);
  auto o_tensor = xhcl::tensor(handle, output_full.data(), o_shape,
                               xhcl::type::BF16, xhcl::format_tag::NCHW);

  // xhcl::memcpy_h2d(l_input.data(), l_tensor);
  // xhcl::memcpy_h2d(r_input.data(), r_tensor);
  xhcl::cnn::avg_pool2d avgpool(handle, xhcl::op_t::avg_pool2d, i_tensor,
                                o_tensor, kernel_size, stride);
  avgpool.run();
  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output_full.data());
  output = output_full;

#ifdef TEST_DEBUG
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
      std::cout << "after gemm, output[" << i << "][" << j
                << "] = " << output[i * N + j] << std::endl;
    }
  }
#endif

  return;
}

#ifndef AUTO_RADNOM_TEST
TEST_CASE("-----avgpool_fp32_function_test") {
  printf("-----avgpool float test-----\n");
  for (int i = 0; i < kernel_shape.size(); i++) {
    for (int j = 0; j < input_shape.size(); j++) {
      xhcl::dims i_shape = input_shape[j];
      xhcl::dims k_shape = kernel_shape[i];
      xhcl::dims s_shape = stride_shape[i];
      xhcl::dims padding = {0, 0, 0, 0};
      xhcl::dims o_shape = xhcl::cnn::avg_pool2d::getOutputTensor(
          i_shape, s_shape, k_shape, padding);
      printf(
          "-----avgpool_fp32_test input_shape={%ld,%ld,%ld,%ld}   "
          "\tkernel_shape={%ld,%ld,%ld,%ld}"
          " \tstride_shape="
          "{%ld,%ld,%ld,%ld} \toutput_shape={%ld,%ld,%ld,%ld}-----\n",
          i_shape[0], i_shape[1], i_shape[2], i_shape[3], k_shape[0],
          k_shape[1], k_shape[2], k_shape[3], s_shape[0], s_shape[1],
          s_shape[2], s_shape[3], o_shape[0], o_shape[1], o_shape[2],
          o_shape[3]);
      int i_size = 1;
      int o_size = 1;
      for (int i = 0; i < i_shape.size(); i++) {
        i_size *= i_shape[i];
        o_size *= o_shape[i];
      }
      if (i_shape[2] < k_shape[2] || i_shape[3] < k_shape[3]) {
        return;
      }

      std::vector<float> input(i_size, 2.0f);
      std::vector<float> output(o_size, 0.0f);
      std::vector<float> expected_output(o_size, 0.0f);
      // for (int ii = 0; ii < i_size; ii++) {
      //   input[ii] = static_cast<float>(ii);
      // }

      cpu_base::random_vector(input, 100, 1);
      avgpool_test(input, output, i_shape, k_shape, s_shape);
#ifdef NVIDIA_PLATFORM
      cuda_base::average_pool2d(input.data(), expected_output.data(), i_shape,
                                k_shape, s_shape, 0, 0);
#else
      cpu_base::avgpool2d(input, expected_output, k_shape, s_shape, padding,
                          i_shape);
#endif

      CHECK(ApproxEqual<float>(expected_output, output, 1E-5));
    }
  }
}
#endif

std::vector<int> C_shape = {3, 32, 64, 128, 256, 512, 1024};

#ifdef AUTO_RADNOM_TEST
#ifdef FP32_TEST
TEST_CASE("-----avgpool_fp32_function_test") {
  printf("-----avgpool float test-----\n");
  for (int i = 0; i < AVGPOOL_TEST_TIMES; i++) {
    int64_t input_rd, kernel_rd, stride_rd, N_rd, C_rd, C_rd_id;
    int64_t total_size;
    do {
      input_rd = cpu_base::random_1d_testsize(7, 2048);
      N_rd = cpu_base::random_1d_testsize(1, 32);
      C_rd_id = cpu_base::random_1d_testsize(0, 6);
      C_rd = C_shape[C_rd_id];
      total_size = input_rd * input_rd * N_rd * C_rd;
    } while (total_size > 1024 * 1024 * 1024);
    do {
      kernel_rd = cpu_base::random_1d_testsize(2, 7);
      stride_rd = cpu_base::random_1d_testsize(1, 3);
    } while (kernel_rd < stride_rd);
    // kernel_rd = 2;
    // stride_rd = 1;
    xhcl::dims i_shape = {N_rd, C_rd, input_rd, input_rd};
    xhcl::dims k_shape = {1, 1, kernel_rd, kernel_rd};
    xhcl::dims s_shape = {1, 1, stride_rd, stride_rd};
    xhcl::dims padding = {1, 1, 1, 1};
    xhcl::dims o_shape =
        xhcl::cnn::avg_pool2d::getOutputTensor(i_shape, s_shape, k_shape);
    printf(
        "-----avgpool_fp32_test input_shape={%ld,%ld,%ld,%ld}   "
        "\tkernel_shape={%ld,%ld,%ld,%ld}"
        " \tstride_shape="
        "{%ld,%ld,%ld,%ld} \toutput_shape={%ld,%ld,%ld,%ld}-----\n",
        i_shape[0], i_shape[1], i_shape[2], i_shape[3], k_shape[0], k_shape[1],
        k_shape[2], k_shape[3], s_shape[0], s_shape[1], s_shape[2], s_shape[3],
        o_shape[0], o_shape[1], o_shape[2], o_shape[3]);
    int i_size = 1;
    int o_size = 1;
    for (int i = 0; i < i_shape.size(); i++) {
      i_size *= i_shape[i];
      o_size *= o_shape[i];
    }
    if (i_shape[2] < k_shape[2] || i_shape[3] < k_shape[3]) {
      return;
    }

    std::vector<float> input(i_size, 1.0f);
    std::vector<float> output(o_size, 0.0f);
    std::vector<float> expected_output(o_size, 0.0f);
    // for (int ii = 0; ii < i_size; ii++) {
    //   input[ii] = static_cast<float>(ii);
    // }

    cpu_base::random_vector(input, 10, 1);
    avgpool_test(input, output, i_shape, k_shape, s_shape);

#ifdef NVIDIA_PLATFORM
    cuda_base::average_pool2d(input.data(), expected_output.data(), i_shape,
                              k_shape, s_shape);
#else
    cpu_base::avgpool2d(input, expected_output, k_shape, s_shape, padding,
                        i_shape);
#endif

    CHECK(ApproxEqual<float>(expected_output, output, 1E-5));
  }
}
#endif

#ifdef FP16_TEST
TEST_CASE("-----avgpool_fp16_function_test") {
  printf("-----avgpool float test-----\n");
  for (int i = 0; i < AVGPOOL_TEST_TIMES; i++) {
    int64_t input_rd, kernel_rd, stride_rd, N_rd, C_rd, C_rd_id;
    int64_t total_size;
    do {
      input_rd = cpu_base::random_1d_testsize(7, 2048);
      N_rd = cpu_base::random_1d_testsize(1, 32);
      C_rd_id = cpu_base::random_1d_testsize(0, 6);
      C_rd = C_shape[C_rd_id];
      total_size = input_rd * input_rd * N_rd * C_rd;
    } while (total_size > 1024 * 1024 * 1024);
    do {
      kernel_rd = cpu_base::random_1d_testsize(2, 7);
      stride_rd = cpu_base::random_1d_testsize(1, 3);
      // kernel_rd = 2;
      // stride_rd = 1;
    } while (kernel_rd < stride_rd);
    xhcl::dims i_shape = {N_rd, C_rd, input_rd, input_rd};
    xhcl::dims k_shape = {1, 1, kernel_rd, kernel_rd};
    xhcl::dims s_shape = {1, 1, stride_rd, stride_rd};
    xhcl::dims o_shape =
        xhcl::cnn::avg_pool2d::getOutputTensor(i_shape, s_shape, k_shape);
    printf(
        "-----avgpool_fp16_test input_shape={%ld,%ld,%ld,%ld}   "
        "\tkernel_shape={%ld,%ld,%ld,%ld}"
        " \tstride_shape="
        "{%ld,%ld,%ld,%ld} \toutput_shape={%ld,%ld,%ld,%ld}-----\n",
        i_shape[0], i_shape[1], i_shape[2], i_shape[3], k_shape[0], k_shape[1],
        k_shape[2], k_shape[3], s_shape[0], s_shape[1], s_shape[2], s_shape[3],
        o_shape[0], o_shape[1], o_shape[2], o_shape[3]);
    int i_size = 1;
    int o_size = 1;
    for (int i = 0; i < i_shape.size(); i++) {
      i_size *= i_shape[i];
      o_size *= o_shape[i];
    }
    if (i_shape[2] < k_shape[2] || i_shape[3] < k_shape[3]) {
      return;
    }

    std::vector<half> input(i_size, 1.0f);
    std::vector<half> output(o_size, 0.0f);
    std::vector<half> expected_output(o_size, 0.0f);
    // for (int ii = 0; ii < i_size; ii++) {
    //   input[ii] = static_cast<float>(ii);
    // }

    cpu_base::random_vector(input, 10, 1);
    avgpool_test(input, output, i_shape, k_shape, s_shape);

#ifdef NVIDIA_PLATFORM
    cuda_base::average_pool2d(input.data(), expected_output.data(), i_shape,
                              k_shape, s_shape);
#else
    cpu_base::avgpool2d(input, expected_output, k_shape, s_shape, padding,
                        i_shape);
#endif

    CHECK(ApproxEqual<half>(expected_output, output, 1E-2));
  }
}
#endif

#ifdef INT8_TEST
TEST_CASE("-----avgpool_int8_function_test") {
  printf("-----avgpool int8 test-----\n");
  for (int i = 0; i < AVGPOOL_TEST_TIMES; i++) {
    int64_t input_rd, kernel_rd, stride_rd, N_rd, C_rd, C_rd_id;
    int64_t total_size;
    do {
      input_rd = cpu_base::random_1d_testsize(7, 2048);
      N_rd = cpu_base::random_1d_testsize(1, 32);
      C_rd_id = cpu_base::random_1d_testsize(0, 6);
      C_rd = C_shape[C_rd_id];
      total_size = input_rd * input_rd * N_rd * C_rd;
    } while (total_size > 1024 * 1024 * 1024);
    do {
      kernel_rd = cpu_base::random_1d_testsize(2, 7);
      stride_rd = cpu_base::random_1d_testsize(1, 3);
      // kernel_rd = 2;
      // stride_rd = 1;
    } while (kernel_rd < stride_rd);
    xhcl::dims i_shape = {N_rd, C_rd, input_rd, input_rd};
    xhcl::dims k_shape = {1, 1, kernel_rd, kernel_rd};
    xhcl::dims s_shape = {1, 1, stride_rd, stride_rd};
    xhcl::dims o_shape =
        xhcl::cnn::avg_pool2d::getOutputTensor(i_shape, s_shape, k_shape);
    printf(
        "-----avgpool_int8_test input_shape={%ld,%ld,%ld,%ld}   "
        "\tkernel_shape={%ld,%ld,%ld,%ld}"
        " \tstride_shape="
        "{%ld,%ld,%ld,%ld} \toutput_shape={%ld,%ld,%ld,%ld}-----\n",
        i_shape[0], i_shape[1], i_shape[2], i_shape[3], k_shape[0], k_shape[1],
        k_shape[2], k_shape[3], s_shape[0], s_shape[1], s_shape[2], s_shape[3],
        o_shape[0], o_shape[1], o_shape[2], o_shape[3]);
    int i_size = 1;
    int o_size = 1;
    for (int i = 0; i < i_shape.size(); i++) {
      i_size *= i_shape[i];
      o_size *= o_shape[i];
    }
    if (i_shape[2] < k_shape[2] || i_shape[3] < k_shape[3]) {
      return;
    }

    std::vector<int8_t> input(i_size, 1.0f);
    std::vector<int8_t> output(o_size, 0.0f);
    std::vector<int8_t> expected_output(o_size, 0.0f);
    // for (int ii = 0; ii < i_size; ii++) {
    //   input[ii] = static_cast<float>(ii);
    // }

    cpu_base::random_vector(input, 10, 1);
    avgpool_test(input, output, i_shape, k_shape, s_shape);

    cuda_base::average_pool2d(input.data(), expected_output.data(), i_shape,
                              k_shape, s_shape);

    CHECK(ApproxEqual<int8_t>(expected_output, output));
  }
}
#endif
#ifdef BF16_TEST
TEST_CASE("-----avgpool_bf16_function_test") {
  printf("-----avgpool bf16 test-----\n");
  for (int i = 0; i < AVGPOOL_TEST_TIMES; i++) {
    int64_t input_rd, kernel_rd, stride_rd, N_rd, C_rd, C_rd_id;
    int64_t total_size;
    do {
      input_rd = cpu_base::random_1d_testsize(7, 2048);
      N_rd = cpu_base::random_1d_testsize(1, 32);
      C_rd_id = cpu_base::random_1d_testsize(0, 6);
      C_rd = C_shape[C_rd_id];
      total_size = input_rd * input_rd * N_rd * C_rd;
    } while (total_size > 1024 * 1024 * 1024);
    do {
      kernel_rd = cpu_base::random_1d_testsize(2, 7);
      stride_rd = cpu_base::random_1d_testsize(1, 3);
      // kernel_rd = 2;
      // stride_rd = 1;
    } while (kernel_rd < stride_rd);
    xhcl::dims i_shape = {N_rd, C_rd, input_rd, input_rd};
    xhcl::dims k_shape = {1, 1, kernel_rd, kernel_rd};
    xhcl::dims s_shape = {1, 1, stride_rd, stride_rd};
    xhcl::dims o_shape =
        xhcl::cnn::avg_pool2d::getOutputTensor(i_shape, s_shape, k_shape);
    printf(
        "-----avgpool_bf16_test input_shape={%ld,%ld,%ld,%ld}   "
        "\tkernel_shape={%ld,%ld,%ld,%ld}"
        " \tstride_shape="
        "{%ld,%ld,%ld,%ld} \toutput_shape={%ld,%ld,%ld,%ld}-----\n",
        i_shape[0], i_shape[1], i_shape[2], i_shape[3], k_shape[0], k_shape[1],
        k_shape[2], k_shape[3], s_shape[0], s_shape[1], s_shape[2], s_shape[3],
        o_shape[0], o_shape[1], o_shape[2], o_shape[3]);
    int i_size = 1;
    int o_size = 1;
    for (int i = 0; i < i_shape.size(); i++) {
      i_size *= i_shape[i];
      o_size *= o_shape[i];
    }
    if (i_shape[2] < k_shape[2] || i_shape[3] < k_shape[3]) {
      return;
    }

    std::vector<xhcl::bfloat16> input(i_size, 1.0f);
    std::vector<xhcl::bfloat16> output(o_size, 0.0f);
    std::vector<xhcl::bfloat16> expected_output(o_size, 0.0f);
    // for (int ii = 0; ii < i_size; ii++) {
    //   input[ii] = static_cast<float>(ii);
    // }

    cpu_base::random_vector(input, 10, 1);
    avgpool_test(input, output, i_shape, k_shape, s_shape);

    cuda_base::average_pool2d(input.data(), expected_output.data(), i_shape,
                              k_shape, s_shape);

    CHECK(ApproxEqual<xhcl::bfloat16>(expected_output, output, 1e-2));
  }
}
#endif

#endif
