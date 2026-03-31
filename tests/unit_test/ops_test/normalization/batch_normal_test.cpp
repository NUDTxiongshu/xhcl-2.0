#include "doctest.h"
#include "ops_test.hpp"

// #define TEST_DEBUG

#define TEST_TIME 1

#define NCHW_BATCHNORMAL_FP32_LESS_C
#define NCHW_BATCHNORMAL_FP32_MORE_C
#define NHWC_BATCHNORMAL_FP32_LESS_C
#define NHWC_BATCHNORMAL_FP32_MORE_C
#define NCHW_BATCHNORMAL_FP16_LESS_C
#define NCHW_BATCHNORMAL_FP16_MORE_C
#define NHWC_BATCHNORMAL_FP16_LESS_C
#define NHWC_BATCHNORMAL_FP16_MORE_C

template void batch_normal_test(
    std::vector<float> &input, std::vector<float> &output,
    std::vector<float> &gamma, std::vector<float> &beta,
    std::vector<float> &running_mean, std::vector<float> &running_var,
    xhcl::dims i_shape, xhcl::format_tag i_format);

template void batch_normal_test(
    std::vector<half> &input, std::vector<half> &output,
    std::vector<float> &gamma, std::vector<float> &beta,
    std::vector<float> &running_mean, std::vector<float> &running_var,
    xhcl::dims i_shape, xhcl::format_tag i_format);

template <typename T>
void batch_normal_test(std::vector<T> &input, std::vector<T> &output,
                       std::vector<float> &gamma, std::vector<float> &beta,
                       std::vector<float> &running_mean,
                       std::vector<float> &running_var, xhcl::dims i_shape,
                       xhcl::format_tag i_format) {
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
  int C = i_shape[1];
  auto i_tensor = xhcl::tensor(
      handle, input.data(), {i_shape[0], C, i_shape[2], i_shape[3]},
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32, i_format);
  auto o_tensor = xhcl::tensor(
      handle, output.data(), {i_shape[0], C, i_shape[2], i_shape[3]},
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32, i_format);
  auto g_tensor = xhcl::tensor(handle, gamma.data(), {1, C, 1, 1},
                                  xhcl::type::FP32, i_format);
  auto b_tensor = xhcl::tensor(handle, beta.data(), {1, C, 1, 1},
                                  xhcl::type::FP32, i_format);
  auto m_tensor = xhcl::tensor(handle, running_mean.data(), {1, C, 1, 1},
                                  xhcl::type::FP32, i_format);
  auto v_tensor = xhcl::tensor(handle, running_var.data(), {1, C, 1, 1},
                                  xhcl::type::FP32, i_format);

  xhcl::ops::normalization batch_normal(handle, xhcl::op_t::batch_norm,
                                           i_tensor, o_tensor, g_tensor,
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

#ifdef NCHW_BATCHNORMAL_FP32_LESS_C
TEST_CASE("-----[Format : NCHW] FP32 (C<128) BatchNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize);
    } while (testSize[1] >= 128);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, C, 1, 1};
    printf(
        "-----[Format : NCHW] BatchNormal (C<128) float test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 0.0f);
    std::vector<float> vec_var(C, 0.0f);
    std::vector<float> cpu_mean(C, 0.0f);
    std::vector<float> cpu_var(C, 0.0f);
    cpu_base::random_vector(vec_src, 100);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<float>(i % 255) / 25.0f;
    // }
    batch_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean, vec_var,
                      adims, format);

    std::vector<float> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_test<float>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal(vec_src, expected_result, vec_gamma,
        vec_beta, cpu_mean, cpu_var, format, adims);
#endif
    // CHECK(ApproxEqual1<float>(expected_result, vec_dst, cpu_mean,
    // vec_mean,
    //                           cpu_var, vec_var, vec_src, adims, 1E-4));
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-3));
  }
}
#endif

#ifdef NCHW_BATCHNORMAL_FP32_MORE_C
TEST_CASE(
    "-----[Format : NCHW] FP32 (C>=128) BatchNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize);
    } while (testSize[1] < 128);
    // int N = testSize[0];
    // int C = testSize[1];
    // int H = testSize[2];
    // int W = testSize[3];
    int N = 20;
    int C = 150;
    int H = 100;
    int W = 408;
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, C, 1, 1};
    printf(
        "-----[Format : NCHW] BatchNormal (C>=128) float test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    std::vector<float> vec_src(size, 1.2f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 0.0f);
    std::vector<float> vec_var(C, 0.0f);
    std::vector<float> cpu_mean(C, 0.0f);
    std::vector<float> cpu_var(C, 0.0f);
    cpu_base::random_vector(vec_src, 100);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<float>(i % 255) / 25.0f;
    // }
    batch_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean, vec_var,
                      adims, format);

    std::vector<float> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_test<float>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal(vec_src, expected_result, vec_gamma,
        vec_beta, cpu_mean, cpu_var, format, adims);
#endif
    // CHECK(ApproxEqual1<float>(expected_result, vec_dst, cpu_mean,
    // vec_mean,
    //                           cpu_var, vec_var, vec_src, adims, 1E-4));
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-3));
  }
}
#endif

#ifdef NHWC_BATCHNORMAL_FP32_LESS_C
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
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NHWC] BatchNormal (C<128) float test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 0.0f);
    std::vector<float> vec_var(C, 0.0f);
    std::vector<float> cpu_mean(C, 0.0f);
    std::vector<float> cpu_var(C, 0.0f);
    cpu_base::random_vector(vec_src);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<float>(i % 255) / 25.0f;
    // }

    batch_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean, vec_var,
                      adims, format);

    std::vector<float> expected_result(size, 0.0f);

#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_test<float>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal(vec_src, expected_result, vec_gamma,
        vec_beta, cpu_mean, cpu_var, format, adims);
#endif
    // std::cout << "input[206202154] = " << vec_src[206202154] << std::endl;
    // std::cout << "sycl_mean[0]=" << vec_mean[0]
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

#ifdef NHWC_BATCHNORMAL_FP32_MORE_C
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
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NHWC] BatchNormal (C>=128) float test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 0.0f);
    std::vector<float> vec_var(C, 0.0f);
    std::vector<float> cpu_mean(C, 0.0f);
    std::vector<float> cpu_var(C, 0.0f);
    cpu_base::random_vector(vec_src);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<float>(i % 255) / 25.0f;
    // }

    batch_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean, vec_var,
                      adims, format);
    std::vector<float> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_test<float>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal(vec_src, expected_result, vec_gamma,
        vec_beta, cpu_mean, cpu_var, format, adims);
#endif
    // CHECK(ApproxEqual1<float>(expected_result, vec_dst, cpu_mean,
    // vec_mean,
    //                          cpu_var, vec_var, vec_src, adims, 1E-4));
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-3));
  }
}
#endif

#ifdef NCHW_BATCHNORMAL_FP16_LESS_C
TEST_CASE("-----[Format : NCHW] FP16 (C<128) BatchNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize);
    } while (testSize[1] >= 128);
    // int N = testSize[0];
    // int C = testSize[1];
    // int H = testSize[2];
    // int W = testSize[3];
    int N = 1;
    int C = 98;
    int H = 2099;
    int W = 341;
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NCHW] BatchNormal (C<128) half test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<half> vec_src(size, 1.0f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 0.0f);
    std::vector<float> vec_var(C, 0.0f);
    std::vector<float> cpu_mean(C, 0.0f);
    std::vector<float> cpu_var(C, 0.0f);
    cpu_base::random_vector(vec_src, 1);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<half>(i % 255 / 25.0f);
    // }
    batch_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean, vec_var,
                      adims, format);

    std::vector<half> expected_result(size, 0.0f);
  
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_test<half>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal_fp16(vec_src, expected_result, vec_gamma,
        vec_beta, cpu_mean, cpu_var, format, adims);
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

#ifdef NCHW_BATCHNORMAL_FP16_MORE_C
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
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NCHW] BatchNormal (C>=128) half test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<half> vec_src(size, 1.0f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 0.0f);
    std::vector<float> vec_var(C, 0.0f);
    std::vector<float> cpu_mean(C, 0.0f);
    std::vector<float> cpu_var(C, 0.0f);
    cpu_base::random_vector(vec_src, 1);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<half>(i % 255 / 25.0f);
    // }
    batch_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean, vec_var,
                      adims, format);

    std::vector<half> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_test<half>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal_fp16(vec_src, expected_result, vec_gamma,
        vec_beta, cpu_mean, cpu_var, format, adims);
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

#ifdef NHWC_BATCHNORMAL_FP16_LESS_C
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
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NHWC] BatchNormal (C<128) half test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    std::vector<half> vec_src(size, 0.23f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 0.0f);
    std::vector<float> vec_var(C, 0.0f);
    std::vector<float> cpu_mean(C, 0.0f);
    std::vector<float> cpu_var(C, 0.0f);
    cpu_base::random_vector(vec_src, 1);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<float>(i % 255) / 25.0f;
    // }
    batch_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean, vec_var,
                      adims, format);

    std::vector<half> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_test<half>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal_fp16(vec_src, expected_result, vec_gamma,
        vec_beta, cpu_mean, cpu_var, format, adims);
#endif

    // CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-2));
    CHECK(ApproxEqual2<half>(expected_result, vec_dst, cpu_mean, vec_mean,
                             cpu_var, vec_var, vec_src, adims, 1e-2));
  }
}
#endif

#ifdef NHWC_BATCHNORMAL_FP16_MORE_C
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
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, C};
    printf(
        "-----[Format : NHWC] BatchNormal (C>=128) half test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    size_t size = static_cast<size_t>(N) * C * H * W;
    std::vector<half> vec_src(size, 0.23f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(C, 1.0f);
    std::vector<float> vec_beta(C, 0.0f);
    std::vector<float> vec_mean(C, 0.0f);
    std::vector<float> vec_var(C, 0.0f);
    std::vector<float> cpu_mean(C, 0.0f);
    std::vector<float> cpu_var(C, 0.0f);
    cpu_base::random_vector(vec_src, 1);
    // for (size_t i = 0; i < size; ++i) {
    //   vec_src[i] = static_cast<float>(i % 255) / 25.0f;
    // }
    batch_normal_test(vec_src, vec_dst, vec_gamma, vec_beta, vec_mean, vec_var,
                      adims, format);

    std::vector<half> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::batchnormal_test<half>(
        vec_src.data(), expected_result.data(), vec_gamma.data(),
        vec_beta.data(), cpu_mean.data(), cpu_var.data(), format, adims);
#else
    cpu_base::batch_normal_fp16(vec_src, expected_result, vec_gamma,
        vec_beta, cpu_mean, cpu_var, format, adims);
#endif

    // CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-2));
    CHECK(ApproxEqual2<half>(expected_result, vec_dst, cpu_mean, vec_mean,
                             cpu_var, vec_var, vec_src, adims, 1e-2));
  }
}
#endif
