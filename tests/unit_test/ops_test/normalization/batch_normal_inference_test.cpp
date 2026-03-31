#include "doctest.h"
#include "ops_test.hpp"

// #define TEST_DEBUG

#define TEST_TIME 19

#define NCHW_BN_inference_FP32_LESS_C
#define NCHW_BN_inference_FP32_MORE_C

// #define NHWC_BN_inference_FP32_LESS_C
// #define NHWC_BN_inference_FP32_MORE_C

#define NCHW_BN_inference_FP16_LESS_C
#define NCHW_BN_inference_FP16_MORE_C

// #define NHWC_BN_inference_FP16_LESS_C
// #define NHWC_BN_inference_FP16_MORE_C

// #define NCHW_BN_inference_INT8
// #define NHWC_BN_inference_INT8

// #define NCHW_BN_inference_BF16
// #define NHWC_BN_inference_BF16

extern std::vector<std::vector<int>> testVecSize;

template void batch_normal_inference_test(
    std::vector<float> &input, std::vector<float> &output,
    std::vector<float> &gamma, std::vector<float> &beta,
    std::vector<float> &running_mean, std::vector<float> &running_var,
    xhcl::dims i_shape, xhcl::format_tag i_format, xhcl::type data_type);

template void batch_normal_inference_test(
    std::vector<half> &input, std::vector<half> &output,
    std::vector<float> &gamma, std::vector<float> &beta,
    std::vector<float> &running_mean, std::vector<float> &running_var,
    xhcl::dims i_shape, xhcl::format_tag i_format, xhcl::type data_type);

template void batch_normal_inference_test(
    std::vector<int8_t> &input, std::vector<int8_t> &output,
    std::vector<float> &gamma, std::vector<float> &beta,
    std::vector<float> &running_mean, std::vector<float> &running_var,
    xhcl::dims i_shape, xhcl::format_tag i_format, xhcl::type data_type);
template void batch_normal_inference_test(
    std::vector<xhcl::bfloat16> &input, std::vector<xhcl::bfloat16> &output,
    std::vector<float> &gamma, std::vector<float> &beta,
    std::vector<float> &running_mean, std::vector<float> &running_var,
    xhcl::dims i_shape, xhcl::format_tag i_format, xhcl::type data_type);

template <typename T>
void batch_normal_inference_test(std::vector<T> &input, std::vector<T> &output,
                                 std::vector<float> &gamma,
                                 std::vector<float> &beta,
                                 std::vector<float> &running_mean,
                                 std::vector<float> &running_var,
                                 xhcl::dims i_shape, xhcl::format_tag i_format,
                                 xhcl::type data_type) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.size(); i++) {
    std::cout << "before batch_normal, input[" << i << "] = " << input[i]
              << std::endl;
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif
  //   auto i_shape = input.desc.getDims();
  //   auto i_format = input.desc.getFormat();

  int C = (i_format == xhcl::format_tag::NCHW) ? i_shape[1] : i_shape[3];
  xhcl::dims other_shape = {1, 1, 1, 1};
  if (i_format == xhcl::format_tag::NCHW) {
    other_shape[1] = C;
  } else {
    other_shape[3] = C;
  }
  auto i_tensor =
      xhcl::tensor(handle, input.data(), i_shape, data_type, i_format);
  auto o_tensor =
      xhcl::tensor(handle, output.data(), i_shape, data_type, i_format);
  auto g_tensor = xhcl::tensor(handle, gamma.data(), other_shape,
                               xhcl::type::FP32, i_format);
  auto b_tensor = xhcl::tensor(handle, beta.data(), other_shape,
                               xhcl::type::FP32, i_format);
  auto m_tensor = xhcl::tensor(handle, running_mean.data(), other_shape,
                               xhcl::type::FP32, i_format);
  auto v_tensor = xhcl::tensor(handle, running_var.data(), other_shape,
                               xhcl::type::FP32, i_format);

  xhcl::ops::normalization batch_normal(
      handle, xhcl::op_t::batch_norm_inference, i_tensor, o_tensor, g_tensor,
      b_tensor, m_tensor, v_tensor);

  // now use cuda_impl
  batch_normal.run();

  handle.sync();
  xhcl::memcpy_d2h(o_tensor, output.data());
  xhcl::memcpy_d2h(m_tensor, running_mean.data());
  xhcl::memcpy_d2h(v_tensor, running_var.data());
  // xhcl::memcpy_d2h(dst_mem, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.size(); i++) {
    std::cout << "after batch_normal, output[" << i << "] = " << output[i]
              << std::endl;
  }
#endif

  handle.destroy();
}

#ifdef NCHW_BN_inference_FP32_LESS_C
TEST_CASE("-----[Format : NCHW] FP32 (C<128) BatchNormal_inference_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize = testVecSize[i];
    // do {
    //   cpu_base::random_testsize(testSize);
    // } while (testSize[1] >= 128);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::type data_type = xhcl::type::FP32;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, C, 1, 1};
    printf(
        "-----[Format : NCHW] BatchNormal_inference_test (C<128) float test "
        "size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 2.0f);
    std::vector<float> vec_var(C, 4.0f);
    std::vector<float> cpu_mean(C, 2.0f);
    std::vector<float> cpu_var(C, 4.0f);
    cpu_base::random_vector(vec_src, 100);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<float>(i % 255) / 25.0f;
    // }
    batch_normal_inference_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean,
                                vec_var, adims, format, data_type);

    std::vector<float> expected_result(size, 0.0f);

#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_inference_test<float>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal_inference(vec_src, expected_result, vec_gamma,
                                     vec_beta, vec_mean, vec_var, format,
                                     adims);
#endif

    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-3));
  }
}
#endif

#ifdef NCHW_BN_inference_FP32_MORE_C
TEST_CASE(
    "-----[Format : NCHW] FP32 (C>=128) BatchNormal_inference_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize = testVecSize[i];
    // std::vector<int> testSize(4, 0);
    // do {
    //   cpu_base::random_testsize(testSize);
    // } while (testSize[1] < 128);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    // int N = 20;
    // int C = 150;
    // int H = 100;
    // int W = 408;
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::type data_type = xhcl::type::FP32;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, C, 1, 1};
    printf(
        "-----[Format : NCHW] BatchNormal_inference_test (C>=128) float test "
        "size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 2.0f);
    std::vector<float> vec_var(C, 4.0f);
    std::vector<float> cpu_mean(C, 2.0f);
    std::vector<float> cpu_var(C, 4.0f);
    cpu_base::random_vector(vec_src, 100);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<float>(i % 255) / 25.0f;
    // }
    batch_normal_inference_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean,
                                vec_var, adims, format, data_type);

    std::vector<float> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_inference_test<float>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal_inference(vec_src, expected_result, vec_gamma,
                                     vec_beta, vec_mean, vec_var, format,
                                     adims);
#endif

    // CHECK(ApproxEqual1<float>(expected_result, vec_dst, cpu_mean,
    // vec_mean,
    //                           cpu_var, vec_var, vec_src, adims, 1E-4));
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-3));
  }
}
#endif

#ifdef NHWC_BN_inference_FP32_LESS_C
TEST_CASE("-----[Format : NHWC] FP32 (C<128) BatchNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize);
    } while (testSize[1] >= 128);
    // testSize = {94, 2, 865, 1268};
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::type data_type = xhcl::type::FP32;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NHWC] BatchNormal (C<128) float test size N:%d  "
        "C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 2.0f);
    std::vector<float> vec_var(C, 4.0f);
    std::vector<float> cpu_mean(C, 2.0f);
    std::vector<float> cpu_var(C, 4.0f);
    cpu_base::random_vector(vec_src);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<float>(i % 255) / 25.0f;
    // }

    batch_normal_inference_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean,
                                vec_var, adims, format, data_type);

    std::vector<float> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_inference_test<float>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal_inference(vec_src, expected_result, vec_gamma,
                                     vec_beta, vec_mean, vec_var, format,
                                     adims);
#endif
    // std::cout << "input[206202154] = " << vec_src[206202154] <<
    // std::endl; std::cout << "sycl_mean[0]=" << vec_mean[0]
    //           << "\tsycl_mean[1]=" << vec_mean[1]
    //           << "sycl_var[0]=" << vec_var[0] << "\tsycl_var[1]=" <<
    //           vec_var[1]
    //           << std::endl;
    // std::cout << "cudnn_mean[0]=" << cpu_mean[0]
    //           << "\tcudnn_mean[1]=" << cpu_mean[1]
    //           << "cudnn_var[0]=" << cpu_var[0]
    //           << "\tcudnn_var[1]=" << cpu_var[1] << std::endl;
    // CHECK(ApproxEqual1<float>(expected_result, vec_dst, cpu_mean,
    // vec_mean,
    //                          cpu_var, vec_var, vec_src, adims, 1E-4));
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-3));
  }
}
#endif

#ifdef NHWC_BN_inference_FP32_MORE_C
TEST_CASE(
    "-----[Format : NHWC] FP32 (C>=128) BatchNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize);
    } while (testSize[1] < 128);
    // testSize = {94, 2, 865, 1268};
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::type data_type = xhcl::type::FP32;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NHWC] BatchNormal (C>=128) float test size N:%d  "
        "C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 2.0f);
    std::vector<float> vec_var(C, 4.0f);
    std::vector<float> cpu_mean(C, 2.0f);
    std::vector<float> cpu_var(C, 4.0f);
    cpu_base::random_vector(vec_src);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<float>(i % 255) / 25.0f;
    // }

    batch_normal_inference_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean,
                                vec_var, adims, format, data_type);
    std::vector<float> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_inference_test<float>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal_inference(vec_src, expected_result, vec_gamma,
                                     vec_beta, vec_mean, vec_var, format,
                                     adims);
#endif

    // CHECK(ApproxEqual1<float>(expected_result, vec_dst, cpu_mean,
    // vec_mean,
    //                          cpu_var, vec_var, vec_src, adims, 1E-4));
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-3));
  }
}
#endif

#ifdef NCHW_BN_inference_FP16_LESS_C
TEST_CASE("-----[Format : NCHW] FP16 (C<128) BatchNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize);
    } while (testSize[1] >= 128);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    // int N = 1;
    // int C = 98;
    // int H = 2099;
    // int W = 341;
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::type data_type = xhcl::type::FP16;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NCHW] BatchNormal (C<128) half test size N:%d  "
        "C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<half> vec_src(size, 1.0f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 2.0f);
    std::vector<float> vec_var(C, 4.0f);
    std::vector<float> cpu_mean(C, 2.0f);
    std::vector<float> cpu_var(C, 4.0f);
    cpu_base::random_vector(vec_src, 1);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<half>(i % 255 / 25.0f);
    // }
    batch_normal_inference_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean,
                                vec_var, adims, format, data_type);

    std::vector<half> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_inference_test<half>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal_fp16_inference(vec_src, expected_result, vec_gamma,
                                     vec_beta, vec_mean, vec_var, format,
                                     adims);
#endif
    // for (int i=0;i<10;i++) {
    //   std::cout << expected_result[i] << "\t" << vec_dst[i] <<
    // std::endl;
    // }
    CHECK(ApproxEqual2<half>(expected_result, vec_dst, cpu_mean, vec_mean,
                             cpu_var, vec_var, vec_src, adims, 1e-2));
    // CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-2));
  }
}
#endif

#ifdef NCHW_BN_inference_FP16_MORE_C
TEST_CASE(
    "-----[Format : NCHW] FP16 (C>=128) BatchNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize);
    } while (testSize[1] < 128);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::type data_type = xhcl::type::FP16;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NCHW] BatchNormal (C>=128) half test size N:%d  "
        "C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<half> vec_src(size, 1.0f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 2.0f);
    std::vector<float> vec_var(C, 4.0f);
    std::vector<float> cpu_mean(C, 2.0f);
    std::vector<float> cpu_var(C, 4.0f);
    cpu_base::random_vector(vec_src, 1);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<half>(i % 255 / 25.0f);
    // }
    batch_normal_inference_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean,
                                vec_var, adims, format, data_type);

    std::vector<half> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_inference_test<half>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal_fp16_inference(vec_src, expected_result, vec_gamma,
                                     vec_beta, vec_mean, vec_var, format,
                                     adims);
#endif
    // for (int i=0;i<10;i++) {
    //   std::cout << expected_result[i] << "\t" << vec_dst[i] <<
    // std::endl;
    // }
    CHECK(ApproxEqual2<half>(expected_result, vec_dst, cpu_mean, vec_mean,
                             cpu_var, vec_var, vec_src, adims, 1e-2));
    // CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-2));
  }
}
#endif

#ifdef NHWC_BN_inference_FP16_LESS_C
TEST_CASE("-----[Format : NHWC] FP16 (C<128) BatchNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize);
    } while (testSize[1] >= 128);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::type data_type = xhcl::type::FP16;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NHWC] BatchNormal (C<128) half test size N:%d  "
        "C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    std::vector<half> vec_src(size, 0.23f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 2.0f);
    std::vector<float> vec_var(C, 4.0f);
    std::vector<float> cpu_mean(C, 2.0f);
    std::vector<float> cpu_var(C, 4.0f);
    cpu_base::random_vector(vec_src, 1);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<float>(i % 255) / 25.0f;
    // }
    batch_normal_inference_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean,
                                vec_var, adims, format, data_type);

    std::vector<half> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_inference_test<half>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal_fp16_inference(vec_src, expected_result, vec_gamma,
                                     vec_beta, vec_mean, vec_var, format,
                                     adims);
#endif

    // CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-2));
    CHECK(ApproxEqual2<half>(expected_result, vec_dst, cpu_mean, vec_mean,
                             cpu_var, vec_var, vec_src, adims, 1e-2));
  }
}
#endif

#ifdef NHWC_BN_inference_FP16_MORE_C
TEST_CASE(
    "-----[Format : NHWC] FP16 (C>=128) BatchNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize);
    } while (testSize[1] < 128);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::type data_type = xhcl::type::FP16;
    xhcl::dims adims{N, H, W, C};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NHWC] BatchNormal (C>=128) half test size N:%d  "
        "C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    std::vector<half> vec_src(size, 0.0f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 2.0f);
    std::vector<float> vec_var(C, 4.0f);
    std::vector<float> cpu_mean(C, 2.0f);
    std::vector<float> cpu_var(C, 4.0f);
    cpu_base::random_vector(vec_src, 1);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<float>(i % 255) / 25.0f;
    // }
    batch_normal_inference_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean,
                                vec_var, adims, format, data_type);

    std::vector<half> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_inference_test<half>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal_fp16_inference(vec_src, expected_result, vec_gamma,
                                     vec_beta, vec_mean, vec_var, format,
                                     adims);
#endif

    // CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-2));
    CHECK(ApproxEqual2<half>(expected_result, vec_dst, cpu_mean, vec_mean,
                             cpu_var, vec_var, vec_src, adims, 1e-2));
  }
}
#endif

// INT8_T TEST
#ifdef NCHW_BN_inference_INT8
TEST_CASE("-----[Format : NCHW] INT8 BatchNormal_inference_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    cpu_base::random_testsize(testSize);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::type data_type = xhcl::type::INT8;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NCHW] BatchNormal_inference int8 test size N:%d  "
        "C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<int8_t> vec_src(size, 5);
    std::vector<int8_t> vec_dst(size, 0);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 2.0f);
    std::vector<float> vec_var(C, 4.0f);
    std::vector<float> cpu_mean(C, 2.0f);
    std::vector<float> cpu_var(C, 4.0f);
    cpu_base::random_vector(vec_src, 10);
    batch_normal_inference_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean,
                                vec_var, adims, format, data_type);

    std::vector<int8_t> expected_result(size, 0.0f);
    cuda_base::batchnormal_inference_test<int8_t>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
    // for (int i=0;i<10;i++) {
    //   std::cout << expected_result[i] << "\t" << vec_dst[i] <<
    // std::endl;
    // }
    // CHECK(ApproxEqual2<half>(expected_result, vec_dst, cpu_mean,
    // vec_mean,
    //                          cpu_var, vec_var, vec_src, adims, 1e-2));
    CHECK(ApproxEqual<int8_t>(expected_result, vec_dst));
  }
}
#endif

#ifdef NHWC_BN_inference_INT8
TEST_CASE("-----[Format : NHWC] INT8 BatchNormal_inference_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    cpu_base::random_testsize(testSize);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::type data_type = xhcl::type::INT8;
    xhcl::dims adims{N, H, W, C};
    xhcl::dims adims_cudnn{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NHWC] BatchNormal_inference int8 test size N:%d  "
        "C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<int8_t> vec_src(size, 5);
    std::vector<int8_t> vec_dst(size, 0);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 2.0f);
    std::vector<float> vec_var(C, 4.0f);
    std::vector<float> cpu_mean(C, 2.0f);
    std::vector<float> cpu_var(C, 4.0f);
    cpu_base::random_vector(vec_src, 10);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<half>(i % 255 / 25.0f);
    // }
    batch_normal_inference_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean,
                                vec_var, adims, format, data_type);

    std::vector<int8_t> expected_result(size, 0.0f);
    cuda_base::batchnormal_inference_test<int8_t>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims_cudnn);
    // for (int i=0;i<10;i++) {
    //   std::cout << expected_result[i] << "\t" << vec_dst[i] <<
    // std::endl;
    // }
    // CHECK(ApproxEqual2<half>(expected_result, vec_dst, cpu_mean,
    // vec_mean,
    //                          cpu_var, vec_var, vec_src, adims, 1e-2));
    CHECK(ApproxEqual<int8_t>(expected_result, vec_dst));
  }
}
#endif

#ifdef NCHW_BN_inference_BF16
TEST_CASE("-----[Format : NCHW] BF16 BatchNormal_inference_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    cpu_base::random_testsize(testSize);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::type data_type = xhcl::type::BF16;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NCHW] BatchNormal_inference BF16 test size N:%d  "
        "C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<xhcl::bfloat16> vec_src(size, 4.001f);
    std::vector<xhcl::bfloat16> vec_dst(size, 4.001f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 2.0f);
    std::vector<float> vec_var(C, 1.0f);
    std::vector<float> cpu_mean(C, 2.0f);
    std::vector<float> cpu_var(C, 1.0f);
    // cpu_base::random_vector(vec_src, 10);
    batch_normal_inference_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean,
                                vec_var, adims, format, data_type);

    std::vector<xhcl::bfloat16> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_inference_test<xhcl::bfloat16>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal_bf16_inference(vec_src, expected_result, vec_gamma,
                                     vec_beta, vec_mean, vec_var, format,
                                     adims);
#endif
    // for (int i = 0; i < 1; i++) {
    //   std::cout << expected_result[i] << "\t" << vec_dst[i] << std::endl;
    // }
    // CHECK(ApproxEqual2<half>(expected_result, vec_dst, cpu_mean,
    // vec_mean,
    //                          cpu_var, vec_var, vec_src, adims, 1e-2));
    CHECK(ApproxEqual<xhcl::bfloat16>(expected_result, vec_dst, 1e-2));
  }
}
#endif

#ifdef NHWC_BN_inference_BF16
TEST_CASE("-----[Format : NHWC] BF16 BatchNormal_inference_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    cpu_base::random_testsize(testSize);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::type data_type = xhcl::type::BF16;
    xhcl::dims adims{N, H, W, C};
    xhcl::dims adims_cudnn{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NHWC] BatchNormal_inference BF16 test size N:%d  "
        "C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<xhcl::bfloat16> vec_src(size, 8.0f);
    std::vector<xhcl::bfloat16> vec_dst(size, 8.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 2.0f);
    std::vector<float> vec_var(C, 4.0f);
    std::vector<float> cpu_mean(C, 2.0f);
    std::vector<float> cpu_var(C, 4.0f);
    // cpu_base::random_vector(vec_src, 10);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<half>(i % 255 / 25.0f);
    // }
    batch_normal_inference_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean,
                                vec_var, adims, format, data_type);

    std::vector<xhcl::bfloat16> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_inference_test<xhcl::bfloat16>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal_bf16_inference(vec_src, expected_result, vec_gamma,
                                     vec_beta, vec_mean, vec_var, format,
                                     adims);
#endif
    // for (int i=0;i<10;i++) {
    //   std::cout << expected_result[i] << "\t" << vec_dst[i] <<
    // std::endl;
    // }
    // CHECK(ApproxEqual2<half>(expected_result, vec_dst, cpu_mean,
    // vec_mean,
    //                          cpu_var, vec_var, vec_src, adims, 1e-2));
    CHECK(ApproxEqual<xhcl::bfloat16>(expected_result, vec_dst, 1e-2));
  }
}
#endif

// TEST_CASE("-----[Format : NCHW] BF16 test-----") {
//   for (int i = 0; i < TEST_TIME; i++) {
//     std::vector<int> testSize(4, 0);
//     std::vector<xhcl::bfloat16> input_vec(1, 1.0f);
//     std::vector<xhcl::bfloat16> vec_dst(1, 2.0f);
//     std::vector<xhcl::bfloat16> expected_result(1, 3.0f);
//     // input_vec[0] = 1.23f;
//     float a = static_cast<float>(input_vec[0]);
//     float b = static_cast<float>(vec_dst[0]);
//     float c = static_cast<float>(expected_result[0]);
//     // float d = 2.99999642f;
//     float d = 1.25678f;
//     float d2 = 2.98437500f;
//     xhcl::bfloat16 dt = static_cast<xhcl::bfloat16>(d);
//     xhcl::bfloat16 dt2 = d;

//     uint32_t d_x, d2_x = 0;
//     std::memcpy(&d_x, &d, sizeof(d));
//     std::memcpy(&d2_x, &d2, sizeof(d));

//     vec_dst[0] = (a + b);
//     printf("d_x = %x\n", d_x);
//     printf("d2_x = %x\n", d2_x);
//     std::cout << "dt = " << std::setprecision(8) << dt << std::endl;
//     std::cout << "dt2 = " << std::setprecision(8) << dt2 << std::endl;
//     // printf("input = %f, actual = %f, expected_result = %f\n",a,b,c);
//     // std::cout << "act = " << vec_dst[0] << "result = " <<
//     // expected_result[0]
//     // << std::endl;

//     // CHECK(ApproxEqual<xhcl::bfloat16>(expected_result, vec_dst));
//   }
// }
