#include "cnn_test.hpp"
#include "doctest.h"

#define AUTO_RADNOM_TEST
#define MAXPOOL_TEST_TIMES 3

extern std::vector<std::vector<int64_t>> input_shape;
extern std::vector<std::vector<int64_t>> kernel_shape;
extern std::vector<std::vector<int64_t>> stride_shape;

#ifdef AMD_PLATFORM
#define __HIP_PLATFORM_AMD__
#include "hip/hip_runtime.h"
#include "miopen/miopen.h"
template <typename T>
void max_pool2d(T* input, T* output, xhcl::dims i_shape,
                    xhcl::dims k_shape, xhcl::dims s_shape, int padding_y,
                    int padding_x) {
  int batch = i_shape[0];
  int channels = i_shape[1];
  int height = i_shape[2];
  int width = i_shape[3];
  int pool_height = k_shape[2];
  int pool_width = k_shape[3];
  int stride_y = s_shape[2];
  int stride_x = s_shape[3];
  int i_size = 1;
  int o_size = 1;
  int out_height = (height + 2 * padding_y - pool_height) / stride_y + 1;
  int out_width = (width + 2 * padding_x - pool_width) / stride_x + 1;
  xhcl::dims o_shape(4, 0);
  o_shape[0] = i_shape[0];
  o_shape[1] = i_shape[1];
  o_shape[2] = out_height;
  o_shape[3] = out_width;
  for (int i = 0; i < i_shape.size(); i++) {
    i_size *= i_shape[i];
    o_size *= o_shape[i];
  }
  miopenHandle_t handle;
  miopenCreate(&handle);
  // Create tensor descriptors
  miopenTensorDescriptor_t input_descriptor, output_descriptor;

  miopenCreateTensorDescriptor(&input_descriptor);
  // Set tensor descriptor for input
  miopenSet4dTensorDescriptor(input_descriptor, miopenFloat, batch, channels,
                                        height, width);

  T *d_input, *d_output;
  hipMalloc(&d_input, i_size * sizeof(T));
  hipMalloc(&d_output, o_size * sizeof(T));
  hipMemcpy(d_input, input, i_size * sizeof(T), hipMemcpyHostToDevice);

  // Calculate output dimensions

  // Set tensor descriptor for output
  miopenCreateTensorDescriptor(&output_descriptor);
  miopenSet4dTensorDescriptor(output_descriptor, miopenFloat, batch, channels,
                                        out_height, out_width);

  // Set pooling descriptor for average pooling
  miopenPoolingDescriptor_t pooling_descriptor;
  miopenCreatePoolingDescriptor(&pooling_descriptor);
  miopenSet2dPoolingDescriptor(pooling_descriptor,
                              miopenPoolingMax,
                              pool_height, pool_width,
                              padding_y, padding_x, stride_y, stride_x);

  // Perform pooling
  float alpha = 1.0f;
  float beta = 0.0f;
  miopenPoolingForward(handle, pooling_descriptor, &alpha, input_descriptor,
                      d_input, &beta, output_descriptor, d_output, false, nullptr, 0);
  hipMemcpy(output, d_output, o_size * sizeof(T), hipMemcpyDeviceToHost);
  
  miopenDestroyPoolingDescriptor(pooling_descriptor);
  miopenDestroyTensorDescriptor(input_descriptor);
  miopenDestroyTensorDescriptor(output_descriptor);
  miopenDestroy(handle);
  hipFree(d_input);
  hipFree(d_output);
}
#endif

// template <>
void maxpool_test(std::vector<float>& input, std::vector<float>& output,
                  xhcl::dims i_shape, xhcl::dims kernel_size,
                  xhcl::dims stride, xhcl::dims dilation,
                  xhcl::dims padding) {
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
  // xhcl::dims padding = {1, 1, 1, 1};
  xhcl::dims o_shape = xhcl::cnn::max_pool2d::getOutputTensor(
      i_shape, stride, kernel_size, dilation, false, padding);
  int i_size = 1;
  int o_size = 1;
  for (int i = 0; i < i_shape.size(); i++) {
    i_size *= i_shape[i];
    o_size *= o_shape[i];
  }
  std::vector<float> output_full(o_size, 0.0f);
  auto i_tensor =
      xhcl::tensor(handle, input.data(), i_shape, xhcl::type::FP32,
                      xhcl::format_tag::NCHW);
  auto o_tensor =
      xhcl::tensor(handle, output_full.data(), o_shape, xhcl::type::FP32,
                      xhcl::format_tag::NCHW);

  // xhcl::memcpy_h2d(l_input.data(), l_tensor);
  // xhcl::memcpy_h2d(r_input.data(), r_tensor);
  xhcl::cnn::max_pool2d maxpool(handle, xhcl::op_t::max_pool2d_origin,
                                   i_tensor, o_tensor, kernel_size, stride,
                                   dilation, false, padding);
  maxpool.run();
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
TEST_CASE("-----maxpool_fp32_function_test") {
  printf("-----maxpool float test-----\n");
  for (int i = 0; i < kernel_shape.size(); i++) {
    for (int j = 0; j < input_shape.size(); j++) {
      xhcl::dims i_shape = input_shape[j];
      xhcl::dims k_shape = kernel_shape[i];
      xhcl::dims s_shape = stride_shape[i];
      xhcl::dims dilation = {1, 1, 1, 1};
      xhcl::dims padding = {1, 1, 1, 1};
      xhcl::dims o_shape = xhcl::cnn::max_pool2d::getOutputTensor(
          i_shape, s_shape, k_shape, dilation, false, padding);
      printf(
          "-----maxpool_fp32_test input_shape={%ld,%ld,%ld,%ld}   "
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

      std::vector<float> input(i_size, 1.0f);
      std::vector<float> output(o_size, 0.0f);
      std::vector<float> expected_output(o_size, 0.0f);
      // for (int ii = 0; ii < i_size; ii++) {
      //   input[ii] = static_cast<float>(ii);
      // }

      cpu_base::random_vector(input, 10, 1);
      maxpool_test(input, output, i_shape, k_shape, s_shape, dilation, padding);
#ifdef NVIDIA_PLATFORM
      cuda_base::max_pool2d(input.data(), expected_output.data(), i_shape,
                             k_shape, s_shape, 1, 1);
#endif

#ifdef AMD_PLATFORM
      max_pool2d(input.data(), expected_output.data(), i_shape,
                             k_shape, s_shape, 1, 1);
#endif

      CHECK(ApproxEqual<float>(expected_output, output, 1E-5));
    }
  }
}
#endif

std::vector<int> C_shape = {3, 32, 64, 128, 256, 512, 1024};

#ifdef AUTO_RADNOM_TEST
TEST_CASE("-----maxpool_fp32_function_test") {
  printf("-----maxpool float test-----\n");
  for (int i = 0; i < MAXPOOL_TEST_TIMES; i++) {
    int64_t input_rd, kernel_rd, stride_rd, N_rd, C_rd, C_rd_id;
    int64_t dilation_rd = 1, padding_rd = 0;
    int64_t total_size;
    // padding_size must less than kernel_size
    do {
      input_rd = cpu_base::random_1d_testsize(7, 2048);
      N_rd = cpu_base::random_1d_testsize(1, 32);
      C_rd_id = cpu_base::random_1d_testsize(0, 6);
      // dilation_rd = cpu_base::random_1d_testsize(1, 3);
      // padding_rd = cpu_base::random_1d_testsize(0, 2);
      C_rd = C_shape[C_rd_id];
      total_size = input_rd * input_rd * N_rd * C_rd;
    } while (total_size > 1024 * 1024 * 1024);
    do {
      kernel_rd = cpu_base::random_1d_testsize(2, 7);
      stride_rd = cpu_base::random_1d_testsize(1, 3);
    } while (kernel_rd < stride_rd || N_rd * C_rd * input_rd * input_rd > 26*32*781*781);
    // 26, 32, 781, 781
    // kernel_rd = 2;
    // stride_rd = 1;
    xhcl::dims i_shape = {N_rd, C_rd, input_rd, input_rd};
    xhcl::dims k_shape = {1, 1, kernel_rd, kernel_rd};
    xhcl::dims s_shape = {1, 1, stride_rd, stride_rd};
    xhcl::dims d_shape = {1, 1, dilation_rd, dilation_rd};
    xhcl::dims padding = {1, 1, padding_rd, padding_rd};
    xhcl::dims o_shape = xhcl::cnn::max_pool2d::getOutputTensor(
        i_shape, s_shape, k_shape, d_shape, false, padding);
    printf(
        "-----maxpool_fp32_test input_shape={%ld,%ld,%ld,%ld}   "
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

    cpu_base::random_vector(input, 10, 1);
    maxpool_test(input, output, i_shape, k_shape, s_shape, d_shape, padding);

#ifdef NVIDIA_PLATFORM
      cuda_base::max_pool2d(input.data(), expected_output.data(), i_shape,
                           k_shape, s_shape, padding[2], padding[3]);
#endif

#ifdef AMD_PLATFORM
      max_pool2d(input.data(), expected_output.data(), i_shape,
                             k_shape, s_shape, padding[2], padding[3]);
#endif
    

    CHECK(ApproxEqual<float>(expected_output, output, 1E-5));
  }
}
#endif
