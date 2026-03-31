#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 1

#define FP32_DEMO
// #define FP16_DEMO

const float epsilon = 1e-4;

template void rms_normal_test(std::vector<float> &input, std::vector<float> &output,
                      std::vector<float> &gamma, xhcl::dims i_shape, float epsilon);
template void rms_normal_test(std::vector<half> &input, std::vector<half> &output,
                      std::vector<float> &gamma, xhcl::dims i_shape, float epsilon);
                
template <typename T>
void rms_normal_test(std::vector<T> &input, std::vector<T> &output,
                      std::vector<float> &gamma, xhcl::dims i_shape, float epsilon) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.size(); i++) {
    std::cout << "before batch_normal, input[" << i
              << "] = " << input[i] << std::endl;
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif
  // std::cout << "--gamma=" << gamma.vec_data[1] << std::endl;
  int N = i_shape[0];

  auto i_tensor = xhcl::tensor(
      handle, input.data(), {N, i_shape[1], i_shape[2], i_shape[3]},
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32,
      xhcl::format_tag::NHWC);
  auto o_tensor = xhcl::tensor(
      handle, output.data(), {N, i_shape[1], i_shape[2], i_shape[3]},
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32,
      xhcl::format_tag::NHWC);
  auto g_tensor =
      xhcl::tensor(handle, gamma.data(), {i_shape[1]*i_shape[2]*i_shape[3], 1, 1, 1},
                      xhcl::type::FP32, xhcl::format_tag::NHWC);

  xhcl::ops::normalization rms_normal(handle, xhcl::op_t::rms_norm,
                                      i_tensor, o_tensor, g_tensor, epsilon);

  rms_normal.run();

  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.size(); i++) {
    std::cout << "after batch_normal, output[" << i
              << "] = " << output[i] << std::endl;
  }
#endif

  handle.destroy();

}

#ifdef FP32_DEMO
TEST_CASE("-----[Format : NCHW] rmsNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP32, 1, 100, 512);
    } while (testSize[0] > 16 || testSize[1] * testSize[2] * testSize[3] >= 8 * 512 * 512);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NCHW] rmsNormal float test size N:%d  C:%d "
        " "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(size/N, 1.0f);
    std::vector<float> cpu_var(N, 0.0f);
    
    cpu_base::random_vector(vec_src, 1);

    rms_normal_test(vec_src, vec_dst, vec_gamma, adims, epsilon);

    std::vector<float> expected_result(size, 0.0f);

#ifdef NVIDIA_PLATFORM
      float* d_src=nullptr, *d_dst=nullptr, *d_gamma=nullptr;
      cudaMalloc(&d_src, size * sizeof(float));
      cudaMalloc(&d_dst, size * sizeof(float));
      cudaMalloc(&d_gamma, size/N * sizeof(float));
      cudaMemcpy(d_src, vec_src.data(),
                      size * sizeof(float),
                      cudaMemcpyHostToDevice);
      cudaMemcpy(d_gamma, vec_gamma.data(),
                      size/N * sizeof(float),
                      cudaMemcpyHostToDevice);
      cuda_base::rmsnorm_cuda(d_src, d_gamma, d_dst, epsilon, N, C * H * W);
      cudaMemcpy(expected_result.data(), d_dst, size * sizeof(float), cudaMemcpyDeviceToHost);
#elif defined(AMD_PLATFORM)
      float* d_src=nullptr, *d_dst=nullptr, *d_gamma=nullptr;
      hipMalloc(&d_src, size * sizeof(float));
      hipMalloc(&d_dst, size * sizeof(float));
      hipMalloc(&d_gamma, size/N * sizeof(float));
      hipMemcpy(d_src, vec_src.data(),
                      size * sizeof(float),
                      hipMemcpyHostToDevice);
      hipMemcpy(d_gamma, vec_gamma.data(),
                      size/N * sizeof(float),
                      hipMemcpyHostToDevice);
      rocm_base::rmsnorm_rocm(d_src, d_gamma, d_dst, epsilon, N, C * H * W);
      hipMemcpy(expected_result.data(), d_dst, size * sizeof(float), hipMemcpyDeviceToHost);
#elif defined(INTEL_PLATFORM)
      oneapi_base::rmsnorm_oneapi(vec_src.data(), vec_gamma.data(), expected_result.data(),
                epsilon, N, C * H * W);
#else
    cpu_base::rms_normal(vec_src, expected_result, vec_gamma, cpu_var, format, adims, epsilon);
#endif
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-3));
  }
}

TEST_CASE("-----[Format : NCHW] rmsNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP32, 1, 100, 512);
    } while (testSize[0] <= 16 || testSize[1] * testSize[2] * testSize[3] >= 8 * 512 * 512);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NCHW] rmsNormal float test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(size/N, 1.0f);
    std::vector<float> cpu_var(N, 0.0f);

    cpu_base::random_vector(vec_src, 1);

    rms_normal_test(vec_src, vec_dst, vec_gamma, adims, epsilon);

    std::vector<float> expected_result(size, 0.0f);

    cpu_base::rms_normal(vec_src, expected_result, vec_gamma, cpu_var, format, adims, epsilon);
    
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-3));
  }
}

TEST_CASE("-----[Format : NHWC] rmsNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP32, 1, 100, 512);
    } while (testSize[0] > 16 || testSize[1] * testSize[2] * testSize[3] >= 8 * 512 * 512);

    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::dims adims{N, H, W, C};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NHWC] rmsNormal float test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(size/N, 1.0f);
    std::vector<float> cpu_var(N, 0.0f);

    cpu_base::random_vector(vec_src, 1);

    rms_normal_test(vec_src, vec_dst, vec_gamma, adims, epsilon);

    std::vector<float> expected_result(size, 0.0f);

    cpu_base::rms_normal(vec_src, expected_result, vec_gamma, cpu_var, format, adims, epsilon);
    
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-3));
  }
}

TEST_CASE("-----[Format : NHWC] rmsNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP32, 1, 100, 512);
    } while (testSize[0] <= 16 || testSize[1] * testSize[2] * testSize[3] >= 8 * 512 * 512);

    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::dims adims{N, H, W, C};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NHWC] rmsNormal float test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<float> vec_src(size, 1.0f);
    std::vector<float> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(size/N, 1.0f);
    std::vector<float> cpu_var(N, 0.0f);

    cpu_base::random_vector(vec_src, 1);

    rms_normal_test(vec_src, vec_dst, vec_gamma, adims, epsilon);

    std::vector<float> expected_result(size, 0.0f);

    cpu_base::rms_normal(vec_src, expected_result, vec_gamma, cpu_var, format, adims, epsilon);
   
    CHECK(ApproxEqual<float>(expected_result, vec_dst, 1E-3));
  }
}
#endif

#ifdef FP16_DEMO
TEST_CASE("-----[Format : NCHW] rmsNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP16, 1, 100, 512);
    } while (testSize[0] > 16 || testSize[1] * testSize[2] * testSize[3] >= 32 * 512 * 512);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NCHW] rmsNormal half test size N:%d  C:%d "
        " "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<half> vec_src(size, 1.0f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(size/N, 1.0f);
    std::vector<float> cpu_var(N, 0.0f);

    cpu_base::random_vector(vec_src, 1);

    rms_normal_test(vec_src, vec_dst, vec_gamma, adims, epsilon);

    std::vector<half> expected_result(size, 0.0f);

    cpu_base::rms_normal_fp16(vec_src, expected_result, vec_gamma, cpu_var, format, adims, epsilon);

    CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-2));
  }
}

TEST_CASE("-----[Format : NCHW] rmsNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP16, 1, 100, 512);
    } while (testSize[0] <= 16 || testSize[1] * testSize[2] * testSize[3] >= 32 * 512 * 512);
    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NCHW;
    xhcl::dims adims{N, C, H, W};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NCHW] rmsNormal half test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<half> vec_src(size, 1.0f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(size/N, 1.0f);
    std::vector<float> cpu_var(N, 0.0f);

    cpu_base::random_vector(vec_src, 1);

    rms_normal_test(vec_src, vec_dst, vec_gamma, adims, epsilon);

    std::vector<half> expected_result(size, 0.0f);

    cpu_base::rms_normal_fp16(vec_src, expected_result, vec_gamma, cpu_var, format, adims, epsilon);
    
    CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-2));
  }
}

TEST_CASE("-----[Format : NHWC] rmsNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP16, 1, 100, 512);
    } while (testSize[0] > 16 || testSize[1] * testSize[2] * testSize[3] >= 32 * 512 * 512);

    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::dims adims{N, H, W, C};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NHWC] rmsNormal half test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<half> vec_src(size, 1.0f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(size/N, 1.0f);
    std::vector<float> cpu_var(N, 0.0f);

    cpu_base::random_vector(vec_src, 1);

    rms_normal_test(vec_src, vec_dst, vec_gamma, adims, epsilon);

    std::vector<half> expected_result(size, 0.0f);

    cpu_base::rms_normal_fp16(vec_src, expected_result, vec_gamma, cpu_var, format, adims, epsilon);
    
    CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-2));
  }
}

TEST_CASE("-----[Format : NHWC] rmsNormal_Trainning_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    do {
      cpu_base::random_testsize(testSize, xhcl::type::FP16, 1, 100, 512);
    } while (testSize[0] <= 16 || testSize[1] * testSize[2] * testSize[3] >= 32 * 512 * 512);

    int N = testSize[0];
    int C = testSize[1];
    int H = testSize[2];
    int W = testSize[3];
    xhcl::format_tag format = xhcl::format_tag::NHWC;
    xhcl::dims adims{N, H, W, C};
    xhcl::dims batchg_adims{1, 1, 1, N};
    printf(
        "-----[Format : NHWC] rmsNormal half test size N:%d  C:%d  "
        "H:%d  W:%d-----\n",
        N, C, H, W);
    auto size = N * C * H * W;
    std::vector<half> vec_src(size, 1.0f);
    std::vector<half> vec_dst(size, 0.0f);
    std::vector<float> vec_gamma(size/N, 1.0f);
    std::vector<float> cpu_var(N, 0.0f);

    cpu_base::random_vector(vec_src, 1);

    rms_normal_test(vec_src, vec_dst, vec_gamma, adims, epsilon);

    std::vector<half> expected_result(size, 0.0f);

    cpu_base::rms_normal_fp16(vec_src, expected_result, vec_gamma, cpu_var, format, adims, epsilon);
   
    CHECK(ApproxEqual<half>(expected_result, vec_dst, 1E-2));
  }
}
#endif

