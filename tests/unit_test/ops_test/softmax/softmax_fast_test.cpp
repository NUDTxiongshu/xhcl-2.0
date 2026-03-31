#include <stdexcept>

#include "doctest.h"
#include "ops_test.hpp"

// #define TEST_DEBUG
#define CPU_COMPARE
#define TEST_TIME 1

#define NHWC_CHANNEL_FP32
#define NHWC_CHANNEL_FP16
#define NHWC_CHANNEL_MINI_FP32
#define NHWC_CHANNEL_MINI_FP16
#define NHWC_INSTANCE_FP32
#define NHWC_INSTANCE_FP16
#define NCHW_INSTANCE_FP32
#define NCHW_INSTANCE_FP16
#define NCHW_CHANNEL_FP32
#define NCHW_CHANNEL_FP16

template void softmax_fast_test(std::vector<float> &input,
                                std::vector<float> &output,
                                xhcl::format_tag format,
                                xhcl::SoftmaxMode_t mode, xhcl::dims dims,
                                bool is_int);
template void softmax_fast_test(std::vector<half> &input,
                                std::vector<half> &output,
                                xhcl::format_tag format,
                                xhcl::SoftmaxMode_t mode, xhcl::dims dims,
                                bool is_int);

template <typename T>
void softmax_fast_test(std::vector<T> &input, std::vector<T> &output,
                       xhcl::format_tag format, xhcl::SoftmaxMode_t mode,
                       xhcl::dims dims, bool is_int) {
  xhcl::handle handle;

  size_t size = input.size();
  auto data_type = xhcl::type::FP32;
  if (!is_int && sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
  }

#ifdef TEST_DEBUG
  for (int i = 0; i < input.vec_data.size(); i++) {
    std::cout << "before softmax, input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif

  xhcl::tensor input_tensor = xhcl::tensor(handle, dims, data_type, format);

  xhcl::tensor output_tensor = xhcl::tensor(handle, dims, data_type, format);

  xhcl::memcpy_h2d(input.data(), input_tensor);

  // now use cuda_impl
  float alpha = 1.0f;
  float beta = 0.0f;
  xhcl::ops::softmax softmax(handle, xhcl::op_t::softmax_fast, mode,
                             input_tensor, output_tensor, &alpha, &beta);

  softmax.run();

  handle.sync();

  xhcl::memcpy_d2h(output_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after softmax, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif
}

#ifdef NHWC_CHANNEL_FP32
TEST_CASE("-----[NHWC CHANNEL(C > 64)]softmax_fast_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize);
    } while (testSize[1] <= 64 || testSize[1] > 1024);
    // testSize = {2, 128, 32, 4};
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::type datatype = xhcl::type::FP32;
    xhcl::op_t runway = xhcl::op_t::softmax_fast;
    xhcl::SoftmaxMode_t mode = xhcl::SoftmaxMode_t::channel;
    xhcl::dims adims{N, H, W, C};
    printf("-----[NHWC CHANNEL(C > 64)] softmax fast FP32 test-----\n");
    printf("N: %d\t C: %d\t H: %d\t W: %d\n", N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("DATA SIZE = %fGB\n", datasize);
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    cpu_base::random_vector(vec_src, 2);

    softmax_fast_test(vec_src, vec_dst, format, mode, adims);
    std::vector<float> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::softmax_test(runway, mode, format, datatype, vec_src.data(),
                            expected_result.data(), N, C, H, W);
#else
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#endif
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-4));
  }
}
#endif

#ifdef NHWC_CHANNEL_FP16
TEST_CASE("-----[NHWC CHANNEL(C > 64)]softmax_fast_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize);
    } while (testSize[1] <= 64 || testSize[1] > 1024);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::type datatype = xhcl::type::FP16;
    xhcl::op_t runway = xhcl::op_t::softmax_fast;
    xhcl::SoftmaxMode_t mode = xhcl::SoftmaxMode_t::channel;
    xhcl::dims adims{N, H, W, C};
    printf("-----[NHWC CHANNEL(C > 64)] softmax fast FP16 test-----\n");
    printf("N: %d\t C: %d\t H: %d\t W: %d\n", N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("DATA SIZE = %fGB\n", datasize);
    std::vector<half> vec_src(size, static_cast<half>(1.0f));
    std::vector<half> vec_dst(size, static_cast<half>(0.0f));
    cpu_base::random_vector(vec_src, 2);

    softmax_fast_test(vec_src, vec_dst, format, mode, adims);

    std::vector<half> expected_result(size, static_cast<half>(0.0f));
#ifdef NVIDIA_PLATFORM
    cuda_base::softmax_test(runway, mode, format, datatype, vec_src.data(),
                            expected_result.data(), N, C, H, W);
#else
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#endif
    CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-3));
  }
}
#endif

#ifdef NHWC_CHANNEL_MINI_FP32
TEST_CASE("-----[NHWC CHANNEL(C <= 64)]softmax_fast_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize);
    } while (testSize[1] > 64);
    // testSize = {2, 128, 32, 4};
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::type datatype = xhcl::type::FP32;
    xhcl::op_t runway = xhcl::op_t::softmax_fast;
    xhcl::SoftmaxMode_t mode = xhcl::SoftmaxMode_t::channel;
    xhcl::dims adims{N, H, W, C};
    printf(
        "-----[NHWC CHANNEL(C <= 64)] softmax fast FP32 "
        "test-----\n");
    printf("N: %d\t C: %d\t H: %d\t W: %d\n", N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("DATA SIZE = %fGB\n", datasize);
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    cpu_base::random_vector(vec_src, 2);

    softmax_fast_test(vec_src, vec_dst, format, mode, adims);

    std::vector<float> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::softmax_test(runway, mode, format, datatype, vec_src.data(),
                            expected_result.data(), N, C, H, W);
#else
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#endif
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-4));
  }
}
#endif

#ifdef NHWC_CHANNEL_MINI_FP16
TEST_CASE("-----[NHWC CHANNEL(C <= 64)]softmax_fast_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize);
    } while (testSize[1] > 64);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::type datatype = xhcl::type::FP16;
    xhcl::op_t runway = xhcl::op_t::softmax_fast;
    xhcl::SoftmaxMode_t mode = xhcl::SoftmaxMode_t::channel;
    xhcl::dims adims{N, H, W, C};
    printf(
        "-----[NHWC CHANNEL(C <= 64)] softmax fast FP16 "
        "test-----\n");
    printf("N: %d\t C: %d\t H: %d\t W: %d\n", N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("DATA SIZE = %fGB\n", datasize);
    std::vector<half> vec_src(size, static_cast<half>(1.0f));
    std::vector<half> vec_dst(size, static_cast<half>(0.0f));
    cpu_base::random_vector(vec_src, 2);

    softmax_fast_test(vec_src, vec_dst, format, mode, adims);

    std::vector<half> expected_result(size, static_cast<half>(0.0f));
#ifdef NVIDIA_PLATFORM
    cuda_base::softmax_test(runway, mode, format, datatype, vec_src.data(),
                            expected_result.data(), N, C, H, W);
#else
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#endif
    CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-3));
  }
}
#endif

#ifdef NHWC_INSTANCE_FP32
TEST_CASE(
    "-----[NHWC INSTANCE(C * H * W < 256 * 256)]softmax_fast_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    int N = 0;
    int C = 0;
    int H = 0;
    int W = 0;
    do {
      cpu_base::random_testsize(testSize);
      N = testSize[0];
      C = testSize[1];
      H = testSize[2];
      W = testSize[3];
    } while (C * H * W >= 256 * 256);
    // testSize = {6, 512, 512, 1};
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::type datatype = xhcl::type::FP32;
    xhcl::op_t runway = xhcl::op_t::softmax_fast;
    xhcl::SoftmaxMode_t mode = xhcl::SoftmaxMode_t::instance;
    xhcl::dims adims{N, H, W, C};
    printf(
        "-----[NHWC INSTANCE(C * H * W < 256 * 256)] softmax fast FP32 "
        "test-----\n");
    printf("N: %d\t C: %d\t H: %d\t W: %d\n", N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("DATA SIZE = %fGB\n", datasize);
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    cpu_base::random_vector(vec_src, 2);

    softmax_fast_test(vec_src, vec_dst, format, mode, adims);

    std::vector<float> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::softmax_test(runway, mode, format, datatype, vec_src.data(),
                            expected_result.data(), N, C, H, W);
#else
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#endif
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-4));
  }
}
#endif

#ifdef NHWC_INSTANCE_FP16
TEST_CASE(
    "-----[NHWC INSTANCE(C * H * W < 256 * 256)]softmax_fast_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    int N = 0;
    int C = 0;
    int H = 0;
    int W = 0;
    do {
      cpu_base::random_testsize(testSize);
      N = testSize[0];
      C = testSize[1];
      H = testSize[2];
      W = testSize[3];
    } while (C * H * W >= 256 * 256);
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::type datatype = xhcl::type::FP16;
    xhcl::op_t runway = xhcl::op_t::softmax_fast;
    xhcl::SoftmaxMode_t mode = xhcl::SoftmaxMode_t::instance;
    xhcl::dims adims{N, H, W, C};
    printf(
        "-----[NHWC INSTANCE(C * H * W < 256 * 256)] softmax fast FP16 "
        "test-----\n");
    printf("N: %d\t C: %d\t H: %d\t W: %d\n", N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("DATA SIZE = %fGB\n", datasize);
    std::vector<half> vec_src(size, static_cast<half>(1.0f));
    std::vector<half> vec_dst(size, static_cast<half>(0.0f));
    cpu_base::random_vector(vec_src, 2);

    softmax_fast_test(vec_src, vec_dst, format, mode, adims);

    std::vector<half> expected_result(size, static_cast<half>(0.0f));
#ifdef NVIDIA_PLATFORM
    cuda_base::softmax_test(runway, mode, format, datatype, vec_src.data(),
                            expected_result.data(), N, C, H, W);
#else
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#endif
    CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-3));
  }
}
#endif

#ifdef NCHW_INSTANCE_FP32
TEST_CASE(
    "-----[NCHW INSTANCE(C * H * W >= 256 * 256)]softmax_fast_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    int N = 0;
    int C = 0;
    int H = 0;
    int W = 0;
    do {
      cpu_base::random_testsize(testSize);
      N = testSize[0];
      C = testSize[1];
      H = testSize[2];
      W = testSize[3];
    } while (C * H * W < 256 * 256);
    // testSize = {6, 1024, 512, 2};
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::type datatype = xhcl::type::FP32;
    xhcl::op_t runway = xhcl::op_t::softmax_fast;
    xhcl::SoftmaxMode_t mode = xhcl::SoftmaxMode_t::instance;
    xhcl::dims adims{N, C, H, W};
    printf(
        "-----[NCHW INSTANCE(C * H * W >= 256 * 256)] softmax fast FP32 "
        "test-----\n");
    printf("N: %d\t C: %d\t H: %d\t W: %d\n", N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("DATA SIZE = %fGB\n", datasize);
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    cpu_base::random_vector(vec_src, 2);

    softmax_fast_test(vec_src, vec_dst, format, mode, adims);

    std::vector<float> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::softmax_test(runway, mode, format, datatype, vec_src.data(),
                            expected_result.data(), N, C, H, W);
#else
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#endif
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-4));
  }
}
#endif

#ifdef NCHW_INSTANCE_FP16
TEST_CASE(
    "-----[NCHW INSTANCE(C * H * W >= 256 * 256)]softmax_fast_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    int N = 0;
    int C = 0;
    int H = 0;
    int W = 0;
    do {
      cpu_base::random_testsize(testSize);
      N = testSize[0];
      C = testSize[1];
      H = testSize[2];
      W = testSize[3];
    } while (C * H * W < 256 * 256);
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::type datatype = xhcl::type::FP16;
    xhcl::op_t runway = xhcl::op_t::softmax_fast;
    xhcl::SoftmaxMode_t mode = xhcl::SoftmaxMode_t::instance;
    xhcl::dims adims{N, C, H, W};
    printf(
        "-----[NCHW INSTANCE(C * H * W >= 256 * 256)] softmax fast FP16 "
        "test-----\n");
    printf("N: %d\t C: %d\t H: %d\t W: %d\n", N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("DATA SIZE = %fGB\n", datasize);
    std::vector<half> vec_src(size, 1.0f);
    std::vector<half> vec_dst(size, 0.0f);
    cpu_base::random_vector(vec_src, 2);

    softmax_fast_test(vec_src, vec_dst, format, mode, adims);

    std::vector<half> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::softmax_test(runway, mode, format, datatype, vec_src.data(),
                            expected_result.data(), N, C, H, W);
#else
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#endif
    CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-3));
  }
}
#endif

#ifdef NCHW_CHANNEL_FP32
TEST_CASE("-----[NCHW CHANNEL]softmax_fast_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    cpu_base::random_testsize(testSize);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::type datatype = xhcl::type::FP32;
    xhcl::op_t runway = xhcl::op_t::softmax_fast;
    xhcl::SoftmaxMode_t mode = xhcl::SoftmaxMode_t::channel;
    xhcl::dims adims{N, C, H, W};
    printf("-----[NCHW CHANNEL] softmax fast FP32 test-----\n");
    printf("N: %d\t C: %d\t H: %d\t W: %d\n", N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("DATA SIZE = %fGB\n", datasize);
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    cpu_base::random_vector(vec_src, 2);

    softmax_fast_test(vec_src, vec_dst, format, mode, adims);

    std::vector<float> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::softmax_test(runway, mode, format, datatype, vec_src.data(),
                            expected_result.data(), N, C, H, W);
#else
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#endif
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-4));
  }
}
#endif

#ifdef NCHW_CHANNEL_FP16
TEST_CASE("-----[NCHW CHANNEL]softmax_fast_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    cpu_base::random_testsize(testSize);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::type datatype = xhcl::type::FP16;
    xhcl::op_t runway = xhcl::op_t::softmax_fast;
    xhcl::SoftmaxMode_t mode = xhcl::SoftmaxMode_t::channel;
    xhcl::dims adims{N, C, H, W};
    printf("-----[NCHW CHANNEL] softmax fast FP16 test-----\n");
    printf("N: %d\t C: %d\t H: %d\t W: %d\n", N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("DATA SIZE = %fGB\n", datasize);
    std::vector<half> vec_src(size, static_cast<half>(0.01f));
    std::vector<half> vec_dst(size, static_cast<half>(0.0f));
    cpu_base::random_vector(vec_src, 2);

    softmax_fast_test(vec_src, vec_dst, format, mode, adims);

    std::vector<half> expected_result(size, static_cast<half>(0.0f));
#ifdef NVIDIA_PLATFORM
    cuda_base::softmax_test(runway, mode, format, datatype, vec_src.data(),
                            expected_result.data(), N, C, H, W);
#else
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#endif
    CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-3));
  }
}
#endif
