#include <stdexcept>

#include "doctest.h"
#include "ops_test.hpp"

// #define TEST_DEBUG
// #define CPU_COMPARE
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

template void softmax_fast_test(test_data<float> &input,
                                test_data<float> &output,
                                xhcl::SoftmaxMode_t mode);
template void softmax_fast_test(test_data<half> &input, test_data<half> &output,
                                xhcl::SoftmaxMode_t mode);

template <typename T>
void softmax_fast_test(test_data<T> &input, test_data<T> &output,
                       xhcl::SoftmaxMode_t mode) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.vec_data.size(); i++) {
    std::cout << "before softmax, input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif

  auto input_mem = xhcl::buffer(handle, input.vec_data.data(), input.desc);
  auto output_mem =
      xhcl::buffer(handle, output.vec_data.data(), output.desc);

  xhcl::ops::softmax::desc softmax_fast_desc(
      handle, xhcl::op_t::softmax_fast, input.desc, output.desc);

  xhcl::ops::softmax softmax_fast_forward(softmax_fast_desc);

  // now use cuda_impl
  float alpha = 1.0f;
  float beta = 0.0f;
  softmax_fast_forward.run(handle.getStream(), mode, input_mem, output_mem,
                           &alpha, &beta);

  handle.sync();

  xhcl::memcpy_d2h(output_mem, output.vec_data.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after softmax, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif

  input_mem.free();
  output_mem.free();

  softmax_fast_forward.destroy();
  handle.destroy();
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
    xhcl::dims adims{N, C, H, W};
    printf("-----[NHWC CHANNEL(C > 64)] softmax fast FP32 test-----\n");
    printf("N: %d\t C: %d\t H: %d\t W: %d\n", N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("DATA SIZE = %fGB\n", datasize);
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    cpu_base::random_vector(vec_src, 2);
    auto input_desc = xhcl::buffer::desc(adims, xhcl::type::FP32, format);
    auto output_desc =
        xhcl::buffer::desc(adims, xhcl::type::FP32, format);
    auto input_test = test_data<float>(input_desc, vec_src);
    auto output_test = test_data<float>(output_desc, vec_dst);
    softmax_fast_test(input_test, output_test, mode);
    std::vector<float> expected_result(size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#else
    cuda_base::softmax_test(runway, mode, format, datatype, &vec_src[0],
                             &expected_result[0], N, C, H, W);
#endif
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-6));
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
    xhcl::dims adims{N, C, H, W};
    printf("-----[NHWC CHANNEL(C > 64)] softmax fast FP16 test-----\n");
    printf("N: %d\t C: %d\t H: %d\t W: %d\n", N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("DATA SIZE = %fGB\n", datasize);
    std::vector<half> vec_src(size, static_cast<half>(1.0f));
    std::vector<half> vec_dst(size, static_cast<half>(0.0f));
    cpu_base::random_vector(vec_src, 2);
    auto input_desc = xhcl::buffer::desc(adims, xhcl::type::FP16, format);
    auto output_desc =
        xhcl::buffer::desc(adims, xhcl::type::FP16, format);
    auto input_test = test_data<half>(input_desc, vec_src);
    auto output_test = test_data<half>(output_desc, vec_dst);
    softmax_fast_test(input_test, output_test, mode);

    std::vector<half> expected_result(size, static_cast<half>(0.0f));
#ifdef CPU_COMPARE
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#else
    cuda_base::softmax_test(runway, mode, format, datatype, &vec_src[0],
                             &expected_result[0], N, C, H, W);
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
    xhcl::dims adims{N, C, H, W};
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
    auto input_desc = xhcl::buffer::desc(adims, xhcl::type::FP32, format);
    auto output_desc =
        xhcl::buffer::desc(adims, xhcl::type::FP32, format);
    auto input_test = test_data<float>(input_desc, vec_src);
    auto output_test = test_data<float>(output_desc, vec_dst);
    softmax_fast_test(input_test, output_test, mode);

    std::vector<float> expected_result(size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#else
    cuda_base::softmax_test(runway, mode, format, datatype, &vec_src[0],
                             &expected_result[0], N, C, H, W);
#endif
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-6));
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
    xhcl::dims adims{N, C, H, W};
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
    auto input_desc = xhcl::buffer::desc(adims, xhcl::type::FP16, format);
    auto output_desc =
        xhcl::buffer::desc(adims, xhcl::type::FP16, format);
    auto input_test = test_data<half>(input_desc, vec_src);
    auto output_test = test_data<half>(output_desc, vec_dst);
    softmax_fast_test(input_test, output_test, mode);

    std::vector<half> expected_result(size, static_cast<half>(0.0f));
#ifdef CPU_COMPARE
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#else
    cuda_base::softmax_test(runway, mode, format, datatype, &vec_src[0],
                             &expected_result[0], N, C, H, W);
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
    xhcl::dims adims{N, C, H, W};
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
    auto input_desc = xhcl::buffer::desc(adims, xhcl::type::FP32, format);
    auto output_desc =
        xhcl::buffer::desc(adims, xhcl::type::FP32, format);
    auto input_test = test_data<float>(input_desc, vec_src);
    auto output_test = test_data<float>(output_desc, vec_dst);
    softmax_fast_test(input_test, output_test, mode);

    std::vector<float> expected_result(size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#else
    cuda_base::softmax_test(runway, mode, format, datatype, &vec_src[0],
                             &expected_result[0], N, C, H, W);
#endif
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-5));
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
    xhcl::dims adims{N, C, H, W};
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
    auto input_desc = xhcl::buffer::desc(adims, xhcl::type::FP16, format);
    auto output_desc =
        xhcl::buffer::desc(adims, xhcl::type::FP16, format);
    auto input_test = test_data<half>(input_desc, vec_src);
    auto output_test = test_data<half>(output_desc, vec_dst);
    softmax_fast_test(input_test, output_test, mode);

    std::vector<half> expected_result(size, static_cast<half>(0.0f));
#ifdef CPU_COMPARE
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#else
    cuda_base::softmax_test(runway, mode, format, datatype, &vec_src[0],
                             &expected_result[0], N, C, H, W);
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
    auto input_desc = xhcl::buffer::desc(adims, xhcl::type::FP32, format);
    auto output_desc =
        xhcl::buffer::desc(adims, xhcl::type::FP32, format);
    auto input_test = test_data<float>(input_desc, vec_src);
    auto output_test = test_data<float>(output_desc, vec_dst);
    softmax_fast_test(input_test, output_test, mode);

    std::vector<float> expected_result(size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#else
    cuda_base::softmax_test(runway, mode, format, datatype, &vec_src[0],
                             &expected_result[0], N, C, H, W);
#endif
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-5));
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
    std::vector<half> vec_src(size, 0.01f);
    std::vector<half> vec_dst(size, 0.0f);
    cpu_base::random_vector(vec_src, 2, -1, cpu_base::random_mode::normal);
    auto input_desc = xhcl::buffer::desc(adims, xhcl::type::FP16, format);
    auto output_desc =
        xhcl::buffer::desc(adims, xhcl::type::FP16, format);
    auto input_test = test_data<half>(input_desc, vec_src);
    auto output_test = test_data<half>(output_desc, vec_dst);
    softmax_fast_test(input_test, output_test, mode);

    std::vector<half> expected_result(size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#else
    cuda_base::softmax_test(runway, mode, format, datatype, &vec_src[0],
                             &expected_result[0], N, C, H, W);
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
    auto input_desc = xhcl::buffer::desc(adims, xhcl::type::FP32, format);
    auto output_desc =
        xhcl::buffer::desc(adims, xhcl::type::FP32, format);
    auto input_test = test_data<float>(input_desc, vec_src);
    auto output_test = test_data<float>(output_desc, vec_dst);
    softmax_fast_test(input_test, output_test, mode);

    std::vector<float> expected_result(size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#else
    cuda_base::softmax_test(runway, mode, format, datatype, &vec_src[0],
                             &expected_result[0], N, C, H, W);
#endif
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-5));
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
    auto input_desc = xhcl::buffer::desc(adims, xhcl::type::FP16, format);
    auto output_desc =
        xhcl::buffer::desc(adims, xhcl::type::FP16, format);
    auto input_test = test_data<half>(input_desc, vec_src);
    auto output_test = test_data<half>(output_desc, vec_dst);
    softmax_fast_test(input_test, output_test, mode);

    std::vector<half> expected_result(size, static_cast<half>(0.0f));
#ifdef CPU_COMPARE
    cpu_base::softmax(runway, vec_src, expected_result, format, adims, mode);
#else
    cuda_base::softmax_test(runway, mode, format, datatype, &vec_src[0],
                             &expected_result[0], N, C, H, W);
#endif
    CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-3));
  }
}
#endif
